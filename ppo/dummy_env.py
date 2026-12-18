import gym
import numpy as np
import torch


class DummyEnv:
    """Minimal PPO-compatible toy env (no simulator).

    Mirrors the interface the PPO trainer expects from a vectorized env:
      reset()      -> (obs (N, obs_dim) tensor, info dict)
      step(action) -> (obs, rewards (N,), terminated (N,) bool, time_outs (N,) bool,
                       infos dict with a "time_outs" tensor for value bootstrapping)

    The task is learnable so a smoke run shows reward actually improving: each
    episode draws a fixed target action per env and rewards -||action - target||^2,
    so the optimal policy reads the target back out of the observation.
    """

    def __init__(self, num_envs: int = 512, obs_dim: int = 32, act_dim: int = 16, device: str = "cpu"):
        assert obs_dim >= act_dim, "the target action is embedded in the first act_dim obs dims"
        self.num_envs = num_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.device = device

        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)

        self._max_steps = 32
        self._steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._target = torch.zeros(num_envs, act_dim, device=device)

    def _sample_targets(self, env_mask):
        self._target[env_mask] = torch.rand(int(env_mask.sum()), self.act_dim, device=self.device) * 1.6 - 0.8

    def _obs(self):
        obs = torch.randn(self.num_envs, self.obs_dim, device=self.device) * 0.05
        obs[:, : self.act_dim] += self._target
        return obs

    def reset(self):
        self._steps[:] = 0
        self._sample_targets(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
        return self._obs(), {}

    def step(self, actions):
        self._steps += 1
        rewards = -((actions - self._target) ** 2).sum(dim=-1)

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = self._steps >= self._max_steps
        done = terminated | time_outs
        if done.any():
            self._steps[done] = 0
            self._sample_targets(done)

        infos = {"time_outs": time_outs}
        return self._obs(), rewards, terminated, time_outs, infos
