import os
import hydra
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader, IterableDataset
import copy
import numpy as np
import wandb
import tqdm

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.model.common.lr_scheduler import get_scheduler

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainCFMWorkspace(BaseWorkspace):
    include_keys = ["global_step", "epoch"]

    def __init__(self, cfg, from_cli=False, accelerator=None):
        self.accelerator = accelerator or Accelerator()
        self.is_master = self.accelerator.is_main_process

        if not from_cli:
            # checkpoint-load path (create_from_checkpoint): skip the dataset build;
            # the real output_dir is restored from the checkpoint payload afterwards.
            output_dir = "logs/trash"
        else:
            # obs/action fields are named once in dataset_kwargs; data_path reaches
            # the nested spot via the yaml's ${data_path} interpolation. Prefetch/
            # build_dataset configs nest the kwargs under cfg_dataset.dataset_kwargs;
            # flat configs expose them on cfg.dataset directly.
            if "cfg_dataset" in cfg.dataset:
                dataset_kwargs = cfg.dataset.cfg_dataset.dataset_kwargs
            else:
                dataset_kwargs = cfg.dataset
            action_key = dataset_kwargs.action_key

            output_dir = f"{cfg.log_dir}/state_cfm/horizon_{cfg.horizon}_nobs_{cfg.n_obs_steps}_action_{action_key}"

            # build the dataset first, then derive dims from the loaded data
            # (sampler.state_dim / action_dim) instead of hardcoded shape_meta.
            self.dataset = hydra.utils.instantiate(cfg.dataset)
            cfg.obs_dim = self.dataset.state_dim
            cfg.action_dim = self.dataset.action_dim

            # auto-resume: a previous run into this same output_dir left a checkpoint,
            # so continue it instead of silently starting over and clobbering it.
            latest_ckpt_path = pathlib.Path(output_dir, "checkpoints", "latest.ckpt")
            if latest_ckpt_path.is_file() and not cfg.get("force_restart", False):
                cfg.training.resume = True
                print(f"Found existing checkpoint at {latest_ckpt_path}, auto-resuming.")

        os.makedirs(output_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(output_dir, "config.yaml"))

        super().__init__(cfg, output_dir=output_dir)

        # set seed (accelerate-aware: consistent across ranks)
        set_seed(cfg.training.seed)

        # configure model
        self.model = hydra.utils.instantiate(cfg.policy)

        self.ema_model = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        # configure training state
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=self.model.parameters())

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # IterableDataset (use_prefetch: true) shuffles in its producer processes
        # and forbids DataLoader workers — strip the map-style-only kwargs.
        train_dl_kwargs = OmegaConf.to_container(cfg.dataloader, resolve=True)
        if isinstance(self.dataset, IterableDataset):
            train_dl_kwargs.pop("shuffle", None)
            train_dl_kwargs.pop("persistent_workers", None)
            train_dl_kwargs["num_workers"] = 0
        train_dataloader = DataLoader(self.dataset, **train_dl_kwargs)

        normalizer = self.dataset.get_normalizer()

        # configure validation dataset
        val_dataset = self.dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        # accelerator handles device placement and DDP wrapping.
        # Prepare BEFORE building the lr scheduler so len(train_dataloader)
        # reflects the per-rank shard under multi-GPU.
        accelerator = self.accelerator
        train_model, self.optimizer, train_dataloader, val_dataloader = accelerator.prepare(
            self.model, self.optimizer, train_dataloader, val_dataloader
        )
        device = accelerator.device
        if self.ema_model is not None:
            self.ema_model.to(device)

        # configure lr scheduler — stepped manually on update steps; not passed
        # through accelerator.prepare (AcceleratedScheduler would step it
        # num_processes times per call).
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(len(train_dataloader) * cfg.training.num_epochs)
            // cfg.training.gradient_accumulate_every,
            # pytorch assumes stepping LRScheduler every epoch
            # however huggingface diffusers steps it every batch
            last_epoch=self.global_step - 1,
        )

        # configure ema
        ema = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model)

        # configure logging (only on master rank); best-effort — offline boxes train without wandb
        self.log_wandb = False
        if self.is_master:
            try:
                wandb_run = wandb.init(
                    dir=str(self.output_dir), config=OmegaConf.to_container(cfg, resolve=True), **cfg.logging
                )
                wandb.config.update(
                    {
                        "output_dir": self.output_dir,
                    }
                )
                self.log_wandb = True
            except Exception:
                pass

        # save batch for sampling
        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.rollout_every = 1
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        # training loop
        best_val_loss = float("inf")
        log_path = os.path.join(self.output_dir, "logs.json.txt")
        with JsonLogger(log_path) as json_logger:
            for _ in range(cfg.training.num_epochs):
                step_log = dict()
                # ========= train for this epoch ==========
                train_losses = list()
                with tqdm.tqdm(
                    train_dataloader,
                    total=len(train_dataloader),
                    desc=f"Training epoch {self.epoch}",
                    leave=False,
                    mininterval=cfg.training.tqdm_interval_sec,
                ) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # compute loss — enter through __call__ so DDP's
                        # gradient-sync hooks fire (forward → compute_loss)
                        raw_loss = train_model(batch)
                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        accelerator.backward(loss)

                        # step optimizer
                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()

                        # update ema
                        if cfg.training.use_ema:
                            ema.step(accelerator.unwrap_model(train_model))

                        # logging
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            "train_loss": raw_loss_cpu,
                            "global_step": self.global_step,
                            "epoch": self.epoch,
                            "lr": lr_scheduler.get_last_lr()[0],
                        }

                        is_last_batch = batch_idx == (len(train_dataloader) - 1)
                        if not is_last_batch:
                            if self.is_master:
                                if self.log_wandb:
                                    wandb_run.log(step_log, step=self.global_step)
                                json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) and batch_idx >= (
                            cfg.training.max_train_steps - 1
                        ):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.mean(train_losses)
                step_log["train_loss"] = train_loss

                # ========= eval for this epoch ==========
                policy = accelerator.unwrap_model(train_model)
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()

                # run validation
                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()

                        with tqdm.tqdm(
                            val_dataloader,
                            total=len(val_dataloader),
                            desc=f"Validation epoch {self.epoch}",
                            leave=False,
                            mininterval=cfg.training.tqdm_interval_sec,
                        ) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                                loss = accelerator.unwrap_model(train_model).compute_loss(batch)
                                # gather is a collective — every rank must call it
                                val_losses.append(accelerator.gather(loss.reshape(1)).mean().item())

                                gt_action = batch["action"]

                                result = policy.predict_action(batch["obs"])

                                pred_action = result["action_pred"]

                                mse = torch.nn.functional.mse_loss(pred_action, gt_action.to(pred_action.device))
                                mse_item = accelerator.gather(mse.reshape(1)).mean().item()
                                # log
                                step_log["val_action_mse_error"] = mse_item

                                if self.is_master and best_val_loss > mse_item:
                                    best_val_loss = mse_item
                                    self.save_checkpoint(
                                        path=os.path.join(self.output_dir, "checkpoints", "best_val_loss.ckpt")
                                    )
                                if (cfg.training.max_val_steps is not None) and batch_idx >= (
                                    cfg.training.max_val_steps - 1
                                ):
                                    break
                        if len(val_losses) > 0:
                            val_loss = float(np.mean(val_losses))
                            # log epoch average validation loss
                            step_log["val_loss"] = val_loss

                # run diffusion sampling on a training batch
                if (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        # sample trajectory from training set, and evaluate difference
                        batch = train_sampling_batch

                        gt_action = batch["action"]

                        result = policy.predict_action(batch["obs"])

                        if cfg.pred_action_steps_only:
                            pred_action = result["action"]
                            start = cfg.n_obs_steps - 1
                            end = start + cfg.n_action_steps
                            gt_action = gt_action[:, start:end]
                        else:
                            pred_action = result["action_pred"]

                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        # log
                        step_log["train_action_mse_error"] = mse.item()
                        if self.is_master and best_val_loss > mse.item():
                            best_val_loss = mse.item()
                            self.save_checkpoint(
                                path=os.path.join(self.output_dir, "checkpoints", "best_val_loss.ckpt")
                            )
                        # release RAM
                        del batch

                        del gt_action
                        del result
                        del pred_action
                        del mse

                # checkpoint
                accelerator.wait_for_everyone()  # all ranks finish the epoch before rank 0 snapshots
                if self.is_master and (self.epoch % cfg.training.rollout_every) == 0:
                    # checkpointing
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    if (self.epoch % cfg.training.checkpoint_every) == 0:
                        self.save_checkpoint(
                            path=os.path.join(self.output_dir, "checkpoints", f"checkpoint_{self.epoch}.ckpt")
                        )

                # ========= eval end for this epoch ==========
                policy.train()

                # end of epoch
                if self.is_master:
                    if self.log_wandb:
                        wandb_run.log(step_log, step=self.global_step)
                    json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1


@hydra.main(
    config_name="train_lowdim_cfm",
    config_path=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../cfg")),
    version_base=None,
)
def main(cfg):
    # everything (data_path, log_dir, horizon, force_restart, ...) is a config key;
    # override on the CLI hydra-style, e.g.:
    #   train_cfm_policy.py data_path=/path/to/zarrs horizon=16 n_obs_steps=1 \
    #       dataset.cfg_dataset.dataset_kwargs.action_key=delta_ee training.num_epochs=2000
    workspace = TrainCFMWorkspace(cfg, from_cli=True, accelerator=Accelerator())
    workspace.run()


if __name__ == "__main__":
    main()
