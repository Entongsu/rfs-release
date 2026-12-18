from typing import Dict

import torch
import numpy as np
import copy

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset

from rfm.dataset.zarr_buffer import ZarrBuffer


class CFMDataset(BaseLowdimDataset):
    def __init__(
        self,
        data_path,
        shuffle=True,
        state_key=None,
        visual_key=None,
        num_demo=500000,
        horizon=1,
        device="cuda",  # IMPORTANT: dataset must stay on CPU
        state_kwargs=dict(),
        pad_before=0,
        pad_after=0,
        val_ratio=0.0,
        seed=42,
        max_train_episodes=None,
        max_data_horizon=200,
        action_key=None,
        **kwargs,
    ):
        super().__init__()

        # dataset must run on CPU for multiprocessing
        self.device = device
        self.sampler = ZarrBuffer(
            data_path,
            shuffle=shuffle,
            state_key=state_key,
            action_key=action_key,
            visual_key=visual_key,
            num_demo=num_demo,
            horizon=horizon,
            state_kwargs=state_kwargs,
            pad_before=pad_before,
            pad_after=pad_after,
            val_ratio=val_ratio,
            seed=seed,
            max_train_episodes=max_train_episodes,
            max_data_horizon=max_data_horizon,
            **kwargs,
        )

        self.action_dim = self.sampler.action_dim
        self.state_dim = self.sampler.state_dim
        self.sampler.share_memory()

    # ------------------------------------------------
    # validation dataset
    # ------------------------------------------------

    def get_validation_dataset(self):
        val_set = CFMDataset.__new__(CFMDataset)
        val_set.__dict__ = self.__dict__.copy()
        # Own shallow copy of the sampler so flipping is_val doesn't also flip this (train)
        # dataset's sampler -- the two copies still share the underlying data arrays.
        val_set.sampler = copy.copy(self.sampler)
        val_set.sampler.is_val = True
        return val_set

    # ------------------------------------------------
    # normalizer
    # ------------------------------------------------

    def get_normalizer(self, mode="limits", **kwargs):

        data = {
            "agent_pos": self.sampler.root["data"]["agent_pos"],
            "action": self.sampler.root["data"]["action"],
        }

        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)

        return normalizer

    # ------------------------------------------------
    # actions
    # ------------------------------------------------

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.sampler.root["data"]["action"])

    # ------------------------------------------------
    # length
    # ------------------------------------------------

    def __len__(self) -> int:
        return len(self.sampler)

    # ------------------------------------------------
    # sampling
    # ------------------------------------------------

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:

        sample = self.sampler.sample_sequence(idx)

        # fast numpy -> torch conversion
        sample = dict_apply(
            sample, lambda x: torch.from_numpy(x) if isinstance(x, np.ndarray) else x
        )

        return sample
