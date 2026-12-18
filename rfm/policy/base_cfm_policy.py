import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from torchcfm.conditional_flow_matching import *
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from rfm.utils.inference_utils import RK2


class BaseCFMPolicy(nn.Module):
    def __init__(
        self,
        model,
        noise_scheduler,
        horizon,
        action_dim,
        n_action_steps,
        n_obs_steps,
        num_inference_steps=5,
        obs_as_global_cond=False,
        obs_as_local_cond=False,
        pred_action_steps_only=False,
        obs_encoder=None,
        obs_dim=None,
        **kwargs,
    ):
        super().__init__()

        self.noise_scheduler = noise_scheduler
        self.horizon = horizon
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.obs_as_local_cond = obs_as_local_cond
        self.pred_action_steps_only = pred_action_steps_only

        self.obs_encoder = obs_encoder
        self.obs_dim = obs_dim if obs_dim is not None else self.obs_encoder.output_shape()[-1]

        if isinstance(model, nn.Module):
            self.model = model
        else:
            self.model = model(
                local_cond_dim=self.obs_dim if obs_as_local_cond else None,
                global_cond_dim=self.obs_dim * n_obs_steps if obs_as_global_cond else None,
            )
        self.normalizer = LinearNormalizer()
        self.inference_method = kwargs.get("inference_method", RK2)
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if (obs_as_global_cond or obs_as_local_cond) else obs_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False,
        )
        # ModuleAttrMixin's device-tracking dummy param never gets a gradient;
        # leaving it trainable makes DDP hang waiting for its all-reduce.
        self.mask_generator._dummy_variable.requires_grad_(False)

        self.num_inference_steps = num_inference_steps

    def forward(self, batch):
        # DDP only syncs gradients through forward/__call__ and doesn't proxy
        # custom methods, so training must enter through here.
        return self.compute_loss(batch)

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        local_cond=None,
        global_cond=None,
        generator=None,
        noise=None,
        infer_steps=None,
        **kwargs,
    ):
        model = self.model

        if noise is not None:
            # if noise is provided, we use it as the initial trajectory
            noise_trajectory = noise.clone()
        else:
            noise_trajectory = torch.randn(
                size=condition_data.shape, dtype=condition_data.dtype, device=condition_data.device, generator=generator
            )

        trajectory = self.inference_method(
            model,
            self.num_inference_steps if infer_steps is None else infer_steps,
            local_cond=local_cond,
            global_cond=global_cond,
            trajectory=noise_trajectory,
        )

        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory, noise_trajectory

    def encode_obs(self, obs_dict):
        raise NotImplementedError

    def predict_action(self, obs_dict, infer_steps=None, noise=None):
        nobs = self.encode_obs(obs_dict)
        B, _, Do = nobs.shape
        To = self.n_obs_steps
        assert Do == self.obs_dim
        T = self.horizon
        Da = self.action_dim

        # build input
        device = nobs.device
        dtype = nobs.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_local_cond:
            # condition through local feature
            # all zero except first To timesteps
            local_cond = torch.zeros(size=(B, T, Do), device=device, dtype=dtype)
            local_cond[:, :To] = nobs[:, :To]
            shape = (B, T, Da)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        elif self.obs_as_global_cond:
            # condition throught global feature
            global_cond = nobs[:, :To].reshape(nobs.shape[0], -1)
            shape = (B, T, Da)
            if self.pred_action_steps_only:
                shape = (B, self.n_action_steps, Da)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # condition through impainting
            shape = (B, T, Da + Do)
            cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :To, Da:] = nobs[:, :To]
            cond_mask[:, :To, Da:] = True

        # run sampling

        nsample, noise_trajectory = self.conditional_sample(
            cond_data,
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            noise=noise,
            infer_steps=infer_steps,
        )

        # unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer["action"].unnormalize(naction_pred.clip(-1, 1))

        # the full predicted horizon is returned; slice n_action_steps outside if needed
        action = action_pred

        result = {"action": action, "action_pred": action_pred, "noise": noise_trajectory}
        if not (self.obs_as_local_cond or self.obs_as_global_cond):
            nobs_pred = nsample[..., Da:]
            obs_pred = self.normalizer["obs"].unnormalize(nobs_pred)
            result["obs_pred"] = obs_pred

        return result

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_policy_loss(
        self,
        action,
        obs,
    ):

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        trajectory = action

        if self.obs_as_local_cond:
            # zero out observations after n_obs_steps
            local_cond = obs
            local_cond[:, self.n_obs_steps :, :] = 0
        elif self.obs_as_global_cond:
            global_cond = obs[:, : self.n_obs_steps, :].reshape(obs.shape[0], -1)

            if self.pred_action_steps_only:
                To = self.n_obs_steps
                start = To
                if self.oa_step_convention:
                    start = To - 1
                end = start + self.n_action_steps
                trajectory = action[:, start:end]
        else:
            trajectory = torch.cat([action, obs], dim=-1)

        # generate impainting mask

        if self.pred_action_steps_only:
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        else:
            condition_mask = self.mask_generator(trajectory.shape)

        timesteps, noisy_trajectory, ut = self.noise_scheduler.sample_location_and_conditional_flow(
            torch.randn(trajectory.shape).to(device=trajectory.device), trajectory
        )

        loss_mask = ~condition_mask

        # Predict the noise residual
        pred = self.model(
            noisy_trajectory.cuda(),
            timesteps.reshape(-1).cuda(),
            local_cond=local_cond,
            global_cond=global_cond.clone(),
        )

        target = ut.clone().cuda()

        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss
