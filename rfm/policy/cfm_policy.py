"""Lowdim CFM policy: normalizes state obs/actions and defers to ``BaseCFMPolicy``
(which holds ``compute_loss``/``predict_action``) for flow-matching training/inference."""

from rfm.policy.base_cfm_policy import BaseCFMPolicy


class CFMLowdimPolicy(BaseCFMPolicy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def encode_obs(self, obs_dict):
        try:
            nobs = self.normalizer["agent_pos"].normalize(obs_dict["agent_pos"])
        except Exception:
            nobs = self.normalizer["obs"].normalize(obs_dict["agent_pos"])
        return nobs

    def compute_loss(self, batch):
        assert "valid_mask" not in batch

        obs = self.normalizer.normalize({"agent_pos": batch["obs"]["agent_pos"]})["agent_pos"]
        action = self.normalizer.normalize({"action": batch["action"]})["action"]

        loss = self.compute_policy_loss(action, obs)
        return loss
