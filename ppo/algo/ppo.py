# --------------------------------------------------------
# Based on: RLGames
# Copyright (c) 2019 Denys88
# Licence under MIT License
# https://github.com/Denys88/rl_games/
# --------------------------------------------------------

import glob
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .experience_buffer.experience import ExperienceBuffer
from ..models.models import ActorCritic, upgrade_legacy_critic
from ..models.running_mean_std import RunningMeanStd

from .misc import AverageScalarMeter

from tensorboardX import SummaryWriter
from .utils import AdaptiveScheduler, policy_kl


class PPO(object):
    """Base PPO trainer.

    Imitation variants (DAgger, behavioral cloning) subclass this and override the
    auxiliary hooks below; the core collection/optimization loops live here and stay
    untouched. The hooks are no-ops in the base class:

      _init_aux(full_config)        -- build extra storage/state at the end of __init__
      _collect_pre_step(n, res_dict)-- in play_steps, before the env step
      _collect_post_step(rewards)   -- in play_steps, after the env step
      _aux_loss_term(i)             -- in train_epoch, returns (loss_term, log_value) or None
      _extra_stats()                -- in write_stats, returns a dict of extra scalars to log

    Subclasses set ``self.aux_loss_name`` so the auxiliary loss is logged/printed under
    the right key (e.g. ``"dagger_loss"`` or ``"bc_loss"``).
    """

    # Name used to log/print the auxiliary loss returned by ``_aux_loss_term``.
    # None in the base class (no auxiliary loss).
    aux_loss_name = None

    def __init__(self, env, output_dir, full_config, use_expert=False, use_dagger=False):
        self.device = full_config["rl_device"]
        # ---- Multi-GPU setup (single-GPU if WORLD_SIZE not set) ----
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.is_multi_gpu = self.world_size > 1
        self.is_rank0 = self.rank == 0
        # Multi-GPU: rl_device is set PER RANK by the train scripts before PPO is
        # built (masked state trainers: cuda:{local_rank}; unmasked vision split
        # pairs: the rank's own RL GPU, e.g. cuda:3) — trust it. The old
        # cuda:{local_rank} override here breaks unmasked layouts where the model
        # lives on a different GPU than the rank index.
        self.network_config = full_config.train.network
        self.ppo_config = full_config.train.ppo
        # ---- build environment ----
        self.env = env
        self.num_actors = self.ppo_config["num_actors"]
        self.num_rewards = getattr(self.env, "num_rewards", self.ppo_config.get("num_rewards", 1))
        action_space = self.env.action_space

        self.actions_num = action_space.shape[0]
        self.actions_low = torch.from_numpy(action_space.low.copy()).float().to(self.device)
        self.actions_high = torch.from_numpy(action_space.high.copy()).float().to(self.device)
        self.observation_space = self.env.observation_space
        self.obs_shape = self.observation_space.shape
        # ---- Model ----
        net_config = {
            "actor_units": self.network_config.mlp.units,
            "actions_num": self.actions_num,
            "input_shape": self.obs_shape,
            "num_rewards": self.num_rewards,
            "critic_units": self.network_config.mlp.get("critic_units", None),
        }

        self.model = ActorCritic(net_config)
        self.model.to(self.device)
        if self.is_multi_gpu:
            # device_ids must match the module's device, not the rank: in symmetric
            # DDP self.device == cuda:{local_rank} (same value as before), but in
            # split-pair mode (sim/RL on different GPUs per rank) the model lives on
            # rl_device == cuda:1 while local_rank is 0.
            dev_idx = torch.device(self.device).index
            self.model = DDP(self.model, device_ids=[local_rank if dev_idx is None else dev_idx])
        self.running_mean_std = RunningMeanStd(self.obs_shape).to(self.device)

        self.value_mean_std = RunningMeanStd((self.num_rewards,)).to(self.device)
        # ---- Output Dir ----
        # allows us to specify a folder where all experiments will reside
        self.output_dir = output_dir
        self.full_config = full_config
        # re-stamped on every save() so a relaunch/eval rebuilding the env from this
        # file picks up the curriculum where training actually left off
        self.config_path = os.path.join(self.output_dir, "config.yaml")
        self._saved_curriculum_step = None
        self.nn_dir = os.path.join(self.output_dir, "ckpt")
        self.tb_dif = os.path.join(self.output_dir, "env_logs")
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.tb_dif, exist_ok=True)
        # ---- Optim ----
        self.last_lr = float(self.ppo_config["learning_rate"])
        self.weight_decay = self.ppo_config.get("weight_decay", 0.0)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), self.last_lr, eps=1e-5, weight_decay=self.weight_decay
        )
        # ---- PPO Train Param ----
        self.e_clip = self.ppo_config["e_clip"]
        self.clip_value = self.ppo_config["clip_value"]
        self.entropy_coef = self.ppo_config["entropy_coef"]
        self.critic_coef = self.ppo_config["critic_coef"]
        self.bounds_loss_coef = self.ppo_config["bounds_loss_coef"]
        self.gamma = self.ppo_config["gamma"]
        self.tau = self.ppo_config["tau"]
        self.truncate_grads = self.ppo_config["truncate_grads"]
        self.grad_norm = self.ppo_config["grad_norm"]
        self.value_bootstrap = self.ppo_config["value_bootstrap"]
        self.normalize_advantage = self.ppo_config["normalize_advantage"]
        self.normalize_input = self.ppo_config["normalize_input"]
        self.normalize_value = self.ppo_config["normalize_value"]
        self.reward_scale_value = self.ppo_config.get("reward_scale_value", 1.0)
        self.use_clipped_value_loss = self.ppo_config.get("use_clipped_value_loss", False)
        # ---- PPO Collect Param ----
        self.horizon_length = self.ppo_config["horizon_length"]
        self.batch_size = self.horizon_length * self.num_actors
        configured_mb = min(self.ppo_config["minibatch_size"], self.batch_size)
        n_mb = max(1, -(-self.batch_size // configured_mb))  # ceil div
        self.minibatch_size = self.batch_size // n_mb
        self.mini_epochs_num = self.ppo_config["mini_epochs"]
        self.ppo_loss_ratio = self.ppo_config.get("ppo_loss_ratio", 1.0)

        # ---- scheduler ----
        self.kl_threshold = self.ppo_config["kl_threshold"]
        self.scheduler = AdaptiveScheduler(self.kl_threshold)
        # ---- Snapshot
        self.save_freq = self.ppo_config["save_frequency"]
        self.save_best_after = self.ppo_config["save_best_after"]
        # ---- Tensorboard Logger ----
        self.extra_info = {}
        self.writer = SummaryWriter(self.tb_dif) if self.is_rank0 else None

        # ---- Weights & Biases (metrics only, no checkpoint upload) ----
        # Opt-in via train.wandb.enabled=True; rank-0 only, mirroring the TB writer.
        # Lazy import so disabled runs don't need the wandb package at all.
        wandb_cfg = full_config.train.get("wandb", None)
        self.wandb_run = None
        if self.is_rank0 and wandb_cfg is not None and wandb_cfg.get("enabled", False):
            import wandb
            from omegaconf import OmegaConf

            run_name = wandb_cfg.get("name", None)
            if not run_name:
                # e.g. logs/exp_a/run_b -> "exp_a-run_b"
                parts = os.path.normpath(self.output_dir).split(os.sep)
                run_name = "-".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
            self.wandb_run = wandb.init(
                project=wandb_cfg.get("project", "ppo"),
                entity=wandb_cfg.get("entity", None),
                name=run_name,
                tags=list(wandb_cfg.get("tags", []) or []),
                mode=wandb_cfg.get("mode", "online"),
                dir=self.output_dir,
                config=OmegaConf.to_container(full_config, resolve=True),
            )

        self.episode_rewards = AverageScalarMeter(100)
        self.episode_lengths = AverageScalarMeter(100)
        self.obs = None
        self.epoch_num = 0
        self.storage = ExperienceBuffer(
            self.num_actors,
            self.horizon_length,
            self.batch_size,
            self.minibatch_size,
            self.obs_shape[0],
            self.actions_num,
            num_rewards=self.num_rewards,
            device=self.device,
            normalize_advantage=self.normalize_advantage,
        )
        # ---- imitation flags (set/honored by subclasses; base trains pure PPO) ----
        self.use_expert = use_expert
        self.use_dagger = use_dagger

        batch_size = self.num_actors
        current_rewards_shape = (batch_size, 1)
        self.current_rewards = torch.zeros(current_rewards_shape, dtype=torch.float32, device=self.device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        self.dones = torch.ones((batch_size,), dtype=torch.uint8, device=self.device)
        self.agent_steps = 0
        self.max_agent_steps = self.ppo_config["max_agent_steps"]
        self.best_rewards = -10000
        self.total_successes_sum = 0
        self.success_record = []
        # ---- Timing
        self.data_collect_time = 0
        self.rl_train_time = 0
        self.all_time = 0

        # ---- Auxiliary (imitation) setup; no-op for the base PPO ----
        self._init_aux(full_config)

    # ------------------------------------------------------------------
    # Auxiliary hooks -- overridden by imitation subclasses (DAgger, BC).
    # ------------------------------------------------------------------
    def _init_aux(self, full_config):
        """Build extra storage/state at the end of __init__. No-op in base PPO."""
        pass

    def _collect_pre_step(self, n, res_dict):
        """Called in play_steps after standard data is stored, before the env step."""
        pass

    def _collect_post_step(self, rewards):
        """Called in play_steps after the env step (rewards already unsqueezed)."""
        pass

    def _aux_loss_term(self, i):
        """Return (loss_term_for_backward, log_value) to add to the PPO loss, or None."""
        return None

    def _extra_stats(self):
        """Return a dict of extra scalars to log in write_stats. Empty in base PPO."""
        return {}

    def _sync_running_stats(self):
        if not self.is_multi_gpu:
            return
        for buf in self.running_mean_std.buffers():
            dist.broadcast(buf, src=0)

    def write_stats(
        self,
        a_losses,
        c_losses,
        b_losses,
        entropies,
        kls,
        mean_rewards=None,
        mean_lengths=None,
        aux_losses=None,
    ):
        if not self.is_rank0:
            return
        if mean_rewards is None:
            mean_rewards = self.episode_rewards.get_mean()
        if mean_lengths is None:
            mean_lengths = self.episode_lengths.get_mean()
        train_fps = self.agent_steps / self.rl_train_time
        env_fps = self.agent_steps / self.data_collect_time
        actor_loss = torch.mean(torch.stack(a_losses)).item()
        bounds_loss = torch.mean(torch.stack(b_losses)).item()
        critic_loss = torch.mean(torch.stack(c_losses)).item()
        entropy = torch.mean(torch.stack(entropies)).item()
        kl = torch.mean(torch.stack(kls)).item()

        self.writer.add_scalar("performance/RLTrainFPS", train_fps, self.agent_steps)
        self.writer.add_scalar("performance/EnvStepFPS", env_fps, self.agent_steps)
        self.writer.add_scalar("losses/actor_loss", actor_loss, self.agent_steps)
        self.writer.add_scalar("losses/bounds_loss", bounds_loss, self.agent_steps)
        self.writer.add_scalar("losses/critic_loss", critic_loss, self.agent_steps)
        self.writer.add_scalar("losses/entropy", entropy, self.agent_steps)
        self.writer.add_scalar("info/last_lr", self.last_lr, self.agent_steps)
        self.writer.add_scalar("info/e_clip", self.e_clip, self.agent_steps)
        self.writer.add_scalar("info/kl", kl, self.agent_steps)

        for k, v in self.extra_info.items():
            self.writer.add_scalar(f"{k}", v, self.agent_steps)

        mean_noise_std = self._actor.sigma.exp().mean().item()
        self.writer.add_scalar("Policy/mean_noise_std", mean_noise_std, self.agent_steps)

        log_dict = {
            "performance/RLTrainFPS": train_fps,
            "performance/EnvStepFPS": env_fps,
            "losses/actor_loss": actor_loss,
            "losses/bounds_loss": bounds_loss,
            "losses/critic_loss": critic_loss,
            "losses/entropy": entropy,
            "info/last_lr": self.last_lr,
            "info/kl": kl,
            "Policy/mean_noise_std": mean_noise_std,
            "Train/mean_reward": mean_rewards,
            "Train/mean_episode_length": mean_lengths,
            "Episode/total_success_num": self.total_successes_sum,
            "Episode/mean_success_num": np.mean(self.success_record) if self.success_record else 0.0,
        }
        # ---- auxiliary (imitation) loss, logged under the subclass-provided name ----
        if self.aux_loss_name and aux_losses:
            aux_loss = torch.mean(torch.stack(aux_losses)).item()
            self.writer.add_scalar(f"losses/{self.aux_loss_name}", aux_loss, self.agent_steps)
            log_dict[f"losses/{self.aux_loss_name}"] = aux_loss
        for k, v in self._extra_stats().items():
            self.writer.add_scalar(k, v, self.agent_steps)
            log_dict[k] = v
        log_dict.update({k: float(v) for k, v in self.extra_info.items()})
        if self.wandb_run is not None:
            self.wandb_run.log(log_dict, step=self.agent_steps)

    def predict(self, obs, deterministic=True):
        self.set_eval()
        with torch.no_grad():
            processed = self.running_mean_std(obs)
            input_dict = {"obs": processed}
            if deterministic:
                action, _ = self._actor.act_inference(input_dict)
            else:
                res = self._actor.act(input_dict)
                action = res["actions"]
        action = torch.clamp(action, -1.0, 1.0)
        return action, None

    @property
    def _actor(self):
        return self.model.module if self.is_multi_gpu else self.model

    def set_eval(self):
        self.model.eval()
        if self.normalize_input:
            self.running_mean_std.eval()
        if self.normalize_value:
            self.value_mean_std.eval()

    def set_train(self):
        self.model.train()
        if self.normalize_input:
            self.running_mean_std.train()
        if self.normalize_value:
            self.value_mean_std.train()

    def model_act(self, obs_dict):

        processed_obs = self.running_mean_std(obs_dict)
        input_dict = {
            "obs": processed_obs,
        }
        res_dict = self._actor.act(input_dict)
        res_dict["values"] = self.value_mean_std(res_dict["values"], True)
        return res_dict

    def train(self, num_epoch=None, best_rewards=None):
        if best_rewards is not None:
            self.best_rewards = best_rewards
        if num_epoch is not None:
            self.epoch_num = num_epoch
        _t = time.time()
        self.obs, _ = self.env.reset()

        if self.agent_steps == 0:  # restore_train() may have carried the budget over
            self.agent_steps = self.batch_size * self.world_size
        log_interval = self.ppo_config.get("log_interval", 50)

        while self.agent_steps < self.max_agent_steps:
            a_losses, c_losses, b_losses, entropies, kls, aux_losses = self.train_epoch()
            self.storage.data_dict = None
            if self.epoch_num % 20 == 0:
                # a co-resident GPU simulator shares this process's GPU: hand cached-but-free
                # blocks back to CUDA so its allocations can't starve.
                torch.cuda.empty_cache()

            all_fps = self.agent_steps / (time.time() - _t)

            mean_rewards = self.episode_rewards.get_mean()
            mean_lengths = self.episode_lengths.get_mean()
            if self.is_multi_gpu:
                stats = torch.tensor([mean_rewards, mean_lengths], dtype=torch.float32, device=self.device)
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                mean_rewards, mean_lengths = (stats / self.world_size).tolist()
            if self.is_rank0:
                self.writer.add_scalar("Train/mean_reward", mean_rewards, self.agent_steps)
                self.writer.add_scalar("Train/mean_episode_length", mean_lengths, self.agent_steps)

            if self.epoch_num % log_interval == 0:
                if self.is_rank0:
                    info_string = (
                        f"Agent Steps: {int(self.epoch_num):04}M | "
                        f"FPS: {all_fps:.1f} | "
                        f"Collect: {self.data_collect_time / 60:.1f} min | "
                        f"Train: {self.rl_train_time / 60:.1f} min | "
                        f"Reward: {mean_rewards:.3f} | "
                        f"EpLen: {mean_lengths:.1f} | "
                        f"Best: {self.best_rewards:.3f}"
                    )
                    if self.aux_loss_name and aux_losses:
                        aux_val = torch.mean(torch.stack(aux_losses)).item()
                        info_string += f" | {self.aux_loss_name}: {aux_val:.4f}"
                    print(info_string)
                self.write_stats(a_losses, c_losses, b_losses, entropies, kls, mean_rewards, mean_lengths, aux_losses)

            checkpoint_name = f"ep_{self.epoch_num}_step_{int(self.agent_steps // 1e6):04}M_reward_{mean_rewards:.2f}"

            if self.save_freq > 0:
                if self.epoch_num % self.save_freq == 0:
                    self.save(os.path.join(self.nn_dir, checkpoint_name))
                    self.save(os.path.join(self.nn_dir, "last"))

            # len(...) > 0: right after a (re)start the episode meter is empty and reports 0.0,
            # which would beat any negative best and clobber best.pth with a bogus record
            if mean_rewards > self.best_rewards and self.epoch_num >= self.save_best_after and len(self.episode_rewards) > 0:
                if self.is_rank0:
                    print(f"save current best reward: {mean_rewards:.3f}")
                self.best_rewards = mean_rewards
                self.save(os.path.join(self.nn_dir, "best"))
            self.epoch_num += 1

        print("max steps achieved")
        if self.wandb_run is not None:
            self.wandb_run.finish()

    # Curricula do not all hang off the env itself: the robot / object / reward
    # managers each own one, and they all advance on the same reset tick, so a
    # single step covers the set. Missing one here means it silently restarts at
    # resetStep on resume.
    _CURRICULUM_OWNERS = (None, "robot", "objects", "rewards")
    _CURRICULUM_ATTRS = ("curriculum", "env_curriculum")

    def _iter_curricula(self):
        """Yield every Curriculum object reachable from the env (a multi-task host has
        one set per sub-task; a plain env has them directly)."""
        tasks = getattr(self.env, "tasks", None)
        envs = [getattr(t, "env", None) for t in tasks] if tasks is not None else [self.env]
        seen = set()
        for env in envs:
            if env is None:
                continue
            for owner_attr in self._CURRICULUM_OWNERS:
                owner = env if owner_attr is None else getattr(env, owner_attr, None)
                if owner is None:
                    continue
                for attr in self._CURRICULUM_ATTRS:
                    cur = getattr(owner, attr, None)
                    if cur is not None and id(cur) not in seen:
                        seen.add(id(cur))
                        yield cur

    def _curriculum_step(self):
        steps = [c.step for c in self._iter_curricula()]
        return max(steps) if steps else None

    def _set_curriculum_step(self, step):
        for c in self._iter_curricula():
            # seed() also rebuilds the step-phase value cache and clears the pending
            # reset tally; setting .step by hand leaves both stale until the next tick
            if hasattr(c, "seed"):
                c.seed(step)
            else:
                c.step = step
                for s in c._schedulers.values():
                    s.update(step)

    @staticmethod
    def _iter_reset_step_cfgs(node):
        """Yield every mapping under `node` that already defines a resetStep key."""
        if isinstance(node, dict):
            if "resetStep" in node:
                yield node
            for value in node.values():
                yield from PPO._iter_reset_step_cfgs(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                yield from PPO._iter_reset_step_cfgs(value)

    def _save_config(self):
        """Overwrite output_dir/config.yaml with the live curriculum step baked into
        resetStep. Best-effort: a dump failure must never take down a training run."""
        if not self.is_rank0 or not self.config_path:
            return
        step = self._curriculum_step()
        if step is None or step == self._saved_curriculum_step:
            return
        try:
            from omegaconf import OmegaConf

            # resolve=False keeps ${...} interpolations intact and hands back plain
            # containers, so mutating below cannot touch the live config
            raw = OmegaConf.to_container(self.full_config, resolve=False)
            if not isinstance(raw, dict):
                return
            for env_cfg in self._iter_reset_step_cfgs(raw.get("task", {})):
                env_cfg["resetStep"] = int(step)
            text = OmegaConf.to_yaml(OmegaConf.create(raw))
            tmp = f"{self.config_path}.tmp"
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, self.config_path)  # eval scripts read this concurrently
            self._saved_curriculum_step = step
        except Exception as e:
            print(f"[save] could not re-stamp {self.config_path}: {e}")

    def save(self, name):
        if not self.is_rank0:
            return
        weights = {
            "model": self.model.module.state_dict() if self.is_multi_gpu else self.model.state_dict(),
            # ---- full-state resume: keep the warm start from collapsing ----
            "optimizer": self.optimizer.state_dict(),
            "epoch_num": self.epoch_num,
            "agent_steps": self.agent_steps,
            "last_lr": self.last_lr,
            "best_rewards": self.best_rewards,
        }
        if self.running_mean_std:
            weights["running_mean_std"] = self.running_mean_std.state_dict()
        if self.value_mean_std:
            weights["value_mean_std"] = self.value_mean_std.state_dict()
        cur_step = self._curriculum_step()
        if cur_step is not None:
            weights["curriculum_step"] = cur_step
        # write-then-rename: a crash mid-save must not leave a truncated last.pth that
        # auto_resume() then chokes on at every relaunch
        tmp = f"{name}.pth.tmp"
        torch.save(weights, tmp)
        os.replace(tmp, f"{name}.pth")
        self._save_config()

    def find_latest_checkpoint(self):
        """Newest resumable checkpoint in nn_dir, or None. last.pth is written next to
        every ep_* checkpoint, so it is never older; best.pth is the legacy fallback."""

        def epoch_of(path):
            try:
                return int(os.path.basename(path).split("_")[1])
            except (IndexError, ValueError):
                return -1

        last = os.path.join(self.nn_dir, "last.pth")
        if os.path.isfile(last):
            return last
        epoch_ckpts = [p for p in glob.glob(os.path.join(self.nn_dir, "ep_*.pth")) if epoch_of(p) >= 0]
        if epoch_ckpts:
            return max(epoch_ckpts, key=epoch_of)
        best = os.path.join(self.nn_dir, "best.pth")
        return best if os.path.isfile(best) else None

    def auto_resume(self, checkpoint=None):
        """Restore `checkpoint`, else the newest one already in the log dir. Returns the
        epoch to start at (0 = nothing to resume from). Disable with train.ppo.auto_resume=False."""
        if not checkpoint and self.ppo_config.get("auto_resume", True):
            if self.is_multi_gpu:
                dist.barrier()  # no rank scans the dir while rank 0 is mid-save
            checkpoint = self.find_latest_checkpoint()
            if checkpoint:
                print(f"[resume] auto-resuming from {checkpoint}")
        elif checkpoint:
            print(f"[resume] restoring from {checkpoint}")
        if not checkpoint:
            return 0
        self.restore_train(checkpoint)
        self.epoch_num += 1  # restore_train stores the epoch that was SAVED, not the next one
        return self.epoch_num

    def restore_train(self, fn):
        """Restore for continued training. Returns the epoch to resume at (or None
        for legacy checkpoints that never stored one). Loads optimizer / LR /
        curriculum step when present so a warm start continues instead of taking
        destructive first updates with a fresh Adam at full LR."""
        if not fn:
            return None
        checkpoint = torch.load(fn, map_location=self.device)
        target = self.model.module if self.is_multi_gpu else self.model

        # ---- load_actor_only mode: extract only actor weights ----
        load_actor_only = self.ppo_config.get("load_actor_only", False)
        if load_actor_only:
            print("[resume] loading actor weights only (critic/optimizer/LR start fresh)")
            full_state = upgrade_legacy_critic(checkpoint["model"])

            actor_state = {k: v for k, v in full_state.items() if k.startswith(("actor_mlp", "mu", "sigma"))}
            # load into the target (unwrapped if DDP)
            for k, v in actor_state.items():
                target.state_dict()[k].copy_(v)
        else:
            target.load_state_dict(upgrade_legacy_critic(checkpoint["model"]))

        # ---- input normalization always restored (decoupled from actor/critic) ----
        self.running_mean_std.load_state_dict(checkpoint["running_mean_std"])

        # ---- critic normalization skipped if load_actor_only ----
        if not load_actor_only and self.normalize_value and "value_mean_std" in checkpoint:
            self.value_mean_std.load_state_dict(checkpoint["value_mean_std"])

        # ---- optional full-state keys (backward compatible with old checkpoints) ----
        # optimizer/curriculum_step/best_rewards skipped if load_actor_only
        if not load_actor_only:
            if "optimizer" in checkpoint:
                try:
                    self.optimizer.load_state_dict(checkpoint["optimizer"])
                    print("[resume] restored optimizer (Adam) state")
                except (ValueError, KeyError) as e:
                    print(f"[resume] optimizer state incompatible, keeping fresh Adam: {e}")
            else:
                print("[resume] legacy checkpoint: no optimizer state — consider lowering learning_rate")
        else:
            print("[resume] load_actor_only: starting fresh optimizer")

        override_lr = self.ppo_config.get("override_lr", None)
        if override_lr is not None:  # config LR wins over both the Adam state and the stored last_lr
            self.last_lr = float(override_lr)
            print(f"[resume] overriding checkpoint LR -> {self.last_lr}")
        elif not load_actor_only and "last_lr" in checkpoint:
            self.last_lr = float(checkpoint["last_lr"])

        for pg in self.optimizer.param_groups:  # applied after optimizer.load_state_dict so it wins
            pg["lr"] = self.last_lr

        if "best_rewards" in checkpoint:
            self.best_rewards = float(checkpoint["best_rewards"])

        # continue the step budget instead of restarting it; opt out with
        # train.ppo.resume_agent_steps=False (train() then re-starts from one batch)
        if not load_actor_only and self.ppo_config.get("resume_agent_steps", True) and "agent_steps" in checkpoint:
            self.agent_steps = int(checkpoint["agent_steps"])
            if self.agent_steps >= self.max_agent_steps:
                print(
                    f"[resume] restored agent_steps {self.agent_steps} >= max_agent_steps "
                    f"{self.max_agent_steps}: training will exit immediately — raise "
                    f"train.ppo.max_agent_steps or set train.ppo.resume_agent_steps=False"
                )

        # curriculum_step NOT restored if load_actor_only (restart curriculum)
        if not load_actor_only and "curriculum_step" in checkpoint:
            self._set_curriculum_step(int(checkpoint["curriculum_step"]))
            print(f"[resume] restored curriculum step to {int(checkpoint['curriculum_step'])}")
        elif load_actor_only:
            print("[resume] load_actor_only: curriculum step starts fresh")

        if "epoch_num" in checkpoint:
            self.epoch_num = int(checkpoint["epoch_num"])
            return self.epoch_num

        return None

    def restore_test(self, fn):
        if not fn:
            raise FileNotFoundError(
                "No checkpoint found. Pass --checkpoint explicitly or ensure last.pth exists in the log dir."
            )
        checkpoint = torch.load(fn, map_location=self.device)
        target = self.model.module if self.is_multi_gpu else self.model
        target.load_state_dict(upgrade_legacy_critic(checkpoint["model"]))
        if self.normalize_input:
            self.running_mean_std.load_state_dict(checkpoint["running_mean_std"])

    def test(self):
        self.set_eval()
        obs, _ = self.env.reset()
        episode_rewards = torch.zeros(self.num_actors, device=self.device)
        completed_rewards = []
        with torch.no_grad():
            while True:
                input_dict = {"obs": self.running_mean_std(obs)}
                mu, _ = self._actor.act_inference(input_dict)
                mu = torch.clamp(mu, -1.0, 1.0)
                obs, rewards, terminated, time_outs, _ = self.env.step(mu)

                dones = terminated | time_outs
                episode_rewards += rewards
                done_indices = dones.nonzero(as_tuple=False)
                if len(done_indices) > 0:
                    completed_rewards.extend(episode_rewards[done_indices].squeeze(-1).cpu().tolist())
                    episode_rewards[done_indices] = 0
                    mean_r = sum(completed_rewards) / len(completed_rewards)
                    print(f"episodes: {len(completed_rewards)} | mean_reward: {mean_r:.3f}")

    def evaluate_policy(self, num_episodes=50):
        """Deterministic rollout of the currently-loaded policy WITHOUT training or
        updating the input normalization. Used as a restore sanity-gate: confirms
        the checkpoint reproduces good behavior BEFORE the optimizer touches it, so
        a warm-start collapse is visible as (good baseline) -> (bad epoch-0 reward)
        rather than an invisible regression. Returns the mean episode reward.

        Generic across tasks: reports only reward / length / termination cause (no
        env-specific math). Restores train-mode afterwards so the caller's
        training loop is unaffected."""
        self.set_eval()
        obs, _ = self.env.reset()
        ep_reward = torch.zeros(self.num_actors, device=self.device)
        ep_len = torch.zeros(self.num_actors, device=self.device)
        rewards_done, lens_done, timeout_done = [], [], []
        with torch.no_grad():
            while len(rewards_done) < num_episodes:
                mu, _ = self._actor.act_inference({"obs": self.running_mean_std(obs)})
                mu = torch.clamp(mu, -1.0, 1.0)
                obs, rewards, terminated, time_outs, _ = self.env.step(mu)
                dones = terminated | time_outs
                ep_reward += rewards
                ep_len += 1
                idx = dones.nonzero(as_tuple=False).squeeze(-1)
                if len(idx) > 0:
                    rewards_done.extend(ep_reward[idx].cpu().tolist())
                    lens_done.extend(ep_len[idx].cpu().tolist())
                    timeout_done.extend(time_outs[idx].bool().cpu().tolist())
                    ep_reward[idx] = 0.0
                    ep_len[idx] = 0
        r = np.asarray(rewards_done)
        lens = np.asarray(lens_done, dtype=np.float64)
        survived = np.asarray(timeout_done, dtype=bool)
        print(
            f"[eval-on-restore] baseline over {len(r)} eps | "
            f"mean_reward={r.mean():.2f} median={np.median(r):.2f} | "
            f"mean_len={lens.mean():.0f} | survived={survived.mean():.1%} dropped={(~survived).mean():.1%}"
        )
        self.set_train()
        return float(r.mean())

    def train_epoch(self):
        # collect minibatch data
        _t = time.time()
        self.model.eval()
        if self.normalize_input:
            self.running_mean_std.train()  # update stats from real env obs
        if self.normalize_value:
            self.value_mean_std.eval()

        self.play_steps()
        self._sync_running_stats()

        self.data_collect_time += time.time() - _t
        # update network — freeze normalization stats during optimization
        _t = time.time()
        self.set_train()
        if self.normalize_input:
            self.running_mean_std.eval()
        a_losses, b_losses, c_losses = [], [], []
        entropies, kls, aux_losses = [], [], []
        for _ in range(0, self.mini_epochs_num):
            ep_kls = []
            for i in range(len(self.storage)):
                value_preds, old_action_log_probs, advantage, old_mu, old_sigma, returns, actions, obs = self.storage[i]

                # ---- auxiliary (imitation) loss; no-op in base PPO ----
                aux = self._aux_loss_term(i)
                # When an aux term fully replaces the PPO loss (ppo_loss_ratio == 0,
                # pure distillation) the PPO forward is dead weight: skip building its
                # autograd graph entirely so it neither costs memory nor leaks. Still
                # run the PPO branch whenever it contributes (aux is None, or ratio > 0)
                # so mu/sigma stay grad-connected for the actor update.
                ppo_active = aux is None or self.ppo_loss_ratio > 0.0

                with torch.set_grad_enabled(ppo_active):
                    obs = self.running_mean_std(obs)
                    batch_dict = {
                        "prev_actions": actions,
                        "obs": obs,
                    }
                    res_dict = self.model(batch_dict)
                    action_log_probs = res_dict["prev_neglogp"]
                    values = res_dict["values"]
                    entropy = res_dict["entropy"]
                    mu = res_dict["mus"]
                    sigma = res_dict["sigmas"]

                    # actor loss
                    ratio = torch.exp(old_action_log_probs - action_log_probs)
                    surr1 = advantage * ratio
                    surr2 = advantage * torch.clamp(ratio, 1.0 - self.e_clip, 1.0 + self.e_clip)
                    a_loss = torch.max(-surr1, -surr2)
                    # critic loss: per-head MSE summed over the num_rewards critics -> (mb,)
                    if self.use_clipped_value_loss:
                        value_pred_clipped = value_preds + (values - value_preds).clamp(-self.e_clip, self.e_clip)
                        value_losses = (values - returns) ** 2
                        value_losses_clipped = (value_pred_clipped - returns) ** 2
                        c_loss = torch.max(value_losses, value_losses_clipped).sum(dim=-1)
                    else:
                        c_loss = ((returns - values) ** 2).sum(dim=-1)
                    # bounded loss
                    if self.bounds_loss_coef > 0:
                        soft_bound = 1.1
                        mu_loss_high = torch.clamp_min(mu - soft_bound, 0.0) ** 2
                        mu_loss_low = torch.clamp_max(mu + soft_bound, 0.0) ** 2
                        b_loss = (mu_loss_low + mu_loss_high).sum(axis=-1)
                    else:
                        b_loss = torch.tensor(0.0, device=self.device)
                    a_loss, c_loss, entropy, b_loss = [torch.mean(loss) for loss in [a_loss, c_loss, entropy, b_loss]]

                    ppo_loss = (
                        a_loss
                        + 0.5 * c_loss * self.critic_coef
                        - entropy * self.entropy_coef
                        + b_loss * self.bounds_loss_coef
                    )

                if aux is not None:
                    aux_term, aux_log = aux
                    loss = ppo_loss * self.ppo_loss_ratio + aux_term if ppo_active else aux_term
                    aux_losses.append(aux_log)
                else:
                    loss = ppo_loss

                if not torch.isfinite(loss):
                    # exp(ratio) overflow etc. — skip instead of poisoning the weights
                    print(
                        f"[nan-probe] non-finite loss at epoch {self.epoch_num} mb {i} "
                        f"(a={a_loss.item():.3e} c={c_loss.item():.3e} b={b_loss.item():.3e}); skipping update"
                    )
                    continue
                self.optimizer.zero_grad()
                loss.backward()
                if self.truncate_grads:
                    total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
                    if not torch.isfinite(total_norm):
                        # inf grad norm makes clip_grad_norm_ scale grads to NaN;
                        # stepping now would corrupt the actor permanently.
                        print(f"[nan-probe] non-finite grad norm at epoch {self.epoch_num} mb {i}; skipping update")
                        self.optimizer.zero_grad()
                        continue
                self.optimizer.step()

                with torch.no_grad():
                    kl_dist = policy_kl(mu.detach(), sigma.detach(), old_mu, old_sigma)

                kl = kl_dist
                a_losses.append(a_loss)
                c_losses.append(c_loss)
                ep_kls.append(kl)
                entropies.append(entropy)
                if self.bounds_loss_coef is not None:
                    b_losses.append(b_loss)

                self.storage.update_mu_sigma(mu.detach(), sigma.detach())

            av_kls = torch.mean(torch.stack(ep_kls))
            self.last_lr = self.scheduler.update(self.last_lr, av_kls.item())
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.last_lr
            kls.append(av_kls)

        self.rl_train_time += time.time() - _t
        return a_losses, c_losses, b_losses, entropies, kls, aux_losses

    def play_steps(self):
        for n in range(self.horizon_length):
            res_dict = self.model_act(self.obs)
            # collect o_t
            self.storage.update_data("obses", n, self.obs)

            for k in ["actions", "neglogpacs", "values", "mus", "sigmas"]:
                self.storage.update_data(k, n, res_dict[k])
            # ---- auxiliary pre-step collection (expert query etc.); no-op in base ----
            self._collect_pre_step(n, res_dict)

            # do env step
            actions = torch.clamp(res_dict["actions"], -1.0, 1.0)

            self.obs, rewards, terminated, time_outs, infos = self.env.step(actions)

            self.dones = terminated | time_outs
            if rewards.ndim == 1:
                rewards = rewards.unsqueeze(1)  # single-reward env -> (N,1); multi-reward already (N,R)

            # ---- auxiliary post-step collection; no-op in base ----
            self._collect_post_step(rewards)
            # update dones and rewards after env step
            self.storage.update_data("dones", n, self.dones)
            shaped_rewards = rewards.clone()
            if self.value_bootstrap and "time_outs" in infos:
                shaped_rewards += self.gamma * res_dict["values"] * infos["time_outs"].unsqueeze(1).float()

            self.storage.update_data("rewards", n, shaped_rewards)

            self.current_rewards += rewards.sum(dim=-1, keepdim=True)  # (N,1) meter over per-head rewards
            self.current_lengths += 1
            done_indices = self.dones.nonzero(as_tuple=False)
            self.episode_rewards.update(self.current_rewards[done_indices])
            self.episode_lengths.update(self.current_lengths[done_indices])

            assert isinstance(infos, dict), "Info Should be a Dict"
            if "success_num" in infos:
                self.total_successes_sum += infos["success_num"].sum().item()
                self.success_record.append(self.total_successes_sum)
            self.extra_info = {}
            for k, v in infos.items():
                # only log scalars
                if isinstance(v, float) or isinstance(v, int) or (isinstance(v, torch.Tensor) and len(v.shape) == 0):
                    self.extra_info[k] = v

            not_dones = 1.0 - self.dones.float()

            self.current_rewards = self.current_rewards * not_dones.unsqueeze(1)
            self.current_lengths = self.current_lengths * not_dones

        res_dict = self.model_act(self.obs)
        last_values = res_dict["values"]

        self.agent_steps += self.batch_size * self.world_size
        self.storage.computer_return(last_values, self.gamma, self.tau)
        self.storage.prepare_training()

        returns = self.storage.data_dict["returns"]
        values = self.storage.data_dict["values"]
        if self.normalize_value:
            self.value_mean_std.train()
            values = self.value_mean_std(values)
            returns = self.value_mean_std(returns)
            self.value_mean_std.eval()
        self.storage.data_dict["values"] = values
        self.storage.data_dict["returns"] = returns
