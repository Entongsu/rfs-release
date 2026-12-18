from functools import cached_property

import os
import re

import numpy as np
import torch
import zarr
from tqdm import tqdm

from rfm.utils.file_utils import walk_files
from rfm.dataset.dataset_utils import *
from concurrent.futures import ThreadPoolExecutor


class ZarrBuffer:
    """
    Lowdim (state-only) zarr episode buffer:
    - states/actions are concatenated once
    - per-process cache for zarr roots
    - no GPU work inside dataset
    """

    def __init__(
        self,
        zarr_dir,
        shuffle=True,
        action_key=None,
        state_key=None,
        visual_key=None,
        num_demo=500000,
        horizon=1000,
        state_kwargs=None,
        pad_before=0,
        pad_after=0,
        val_ratio=0.0,
        seed=42,
        max_train_episodes=None,
        max_data_horizon=200,
        **kwargs,
    ):
        super().__init__()

        # this release is state-only; visual (rgb/pcd) pipelines are not included
        assert visual_key is None, "ZarrBuffer is lowdim-only: visual_key must be null"

        self.num_demo = num_demo
        self.sequence_length = horizon
        self.max_data_horizon = max_data_horizon

        self.state_kwargs = state_kwargs or {}

        self.shuffle = shuffle
        self.state_key = state_key or []
        self.visual_key = None
        self.action_key = action_key
        self.zarr_dir = zarr_dir

        self.root = {"data": {}, "meta": {}}

        # One entry per EPISODE: (store_path, demo_name_or_None). Handles both save layouts.
        self.episode_units = self._list_episode_units(zarr_dir)[: self.num_demo]

        assert len(self.episode_units) > 0, f"No zarr episodes found in {zarr_dir}"
        print(f"✅ Found {len(self.episode_units)} zarr episodes")

        self.load_data()

        val_mask = get_val_mask(
            n_episodes=self.n_episodes,
            val_ratio=val_ratio,
            seed=seed,
        )
        train_mask = ~val_mask
        self.train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed,
        )
        self.val_mask = val_mask

        def _build_indices(episode_mask):
            if not np.any(episode_mask):
                return np.zeros((0, 4), dtype=np.int64)
            return create_indices(
                self.episode_ends,
                sequence_length=self.sequence_length,
                pad_before=pad_before,
                pad_after=pad_after,
                episode_mask=episode_mask,
            )

        # is_val selects which split `.indices` (below) resolves to; a val-split copy of this
        # buffer (see CFMDataset.get_validation_dataset) flips it on its own shallow copy only.
        self.is_val = False
        self.train_indices = _build_indices(self.train_mask)
        self.val_indices = _build_indices(self.val_mask)

        self.obs_keys = list(self.root["data"].keys())

    def _to_shared(self, obj):
        """
        Recursively convert numpy arrays to torch shared-memory tensors.
        Leave lists/strings/refs untouched.
        """

        # numpy array -> shared torch tensor
        if isinstance(obj, np.ndarray):
            tensor = torch.from_numpy(np.ascontiguousarray(obj))
            if not tensor.is_shared():
                tensor = tensor.share_memory_()
            return tensor

        # torch tensor -> ensure shared
        if isinstance(obj, torch.Tensor):
            if not obj.is_shared():
                obj = obj.contiguous().share_memory_()
            return obj

        # dict -> recurse
        if isinstance(obj, dict):
            return {k: self._to_shared(v) for k, v in obj.items()}

        # list -> recurse but keep structure
        if isinstance(obj, list):
            return [self._to_shared(v) for v in obj]

        # tuple (like zarr references) -> keep unchanged
        if isinstance(obj, tuple):
            return obj

        # strings / numbers / None -> unchanged
        return obj

    def share_memory(self):
        """
        Move numeric arrays to shared CPU memory so all workers
        reuse the same dataset instead of duplicating it.
        """

        print("Moving dataset to shared CPU memory...")

        self.root["data"] = self._to_shared(self.root["data"])
        self.root["meta"] = self._to_shared(self.root["meta"])

        # optional fields
        if hasattr(self, "state_min"):
            self.state_min = self._to_shared(self.state_min)

        if hasattr(self, "state_max"):
            self.state_max = self._to_shared(self.state_max)

        if hasattr(self, "train_indices"):
            self.train_indices = self._to_shared(self.train_indices)

        if hasattr(self, "val_indices"):
            self.val_indices = self._to_shared(self.val_indices)

        if hasattr(self, "train_mask"):
            self.train_mask = self._to_shared(self.train_mask)

        if hasattr(self, "val_mask"):
            self.val_mask = self._to_shared(self.val_mask)

        print("✓ Dataset moved to shared memory")

    # ------------------------------------------------
    # basic
    # ------------------------------------------------

    def __len__(self):
        return len(self.indices)

    @property
    def indices(self):
        return self.val_indices if self.is_val else self.train_indices

    @property
    def episode_ends(self):
        return self.root["meta"]["episode_ends"]

    @property
    def n_steps(self):
        return 0 if len(self.episode_ends) == 0 else int(self.episode_ends[-1])

    @property
    def n_episodes(self):
        return len(self.episode_ends)

    @property
    def backend(self):
        return "numpy"

    # ------------------------------------------------
    # episode discovery
    # ------------------------------------------------

    def _list_episode_units(self, zarr_dir):
        """One (store_path, demo_name_or_None) per EPISODE, detected by filename:

        - ``replay_buffer*.zarr`` -> grouped shard: one unit per complete ``demo_<id>`` subgroup.
        - anything else (``demo_*.zarr``) -> per-episode file: the whole store is one episode.
        """
        units = []
        for p in sorted(walk_files(zarr_dir)):
            try:
                if os.path.basename(p).startswith("replay_buffer"):  # grouped shard
                    root = zarr.open(p, mode="r")
                    for name in sorted(root.keys()):
                        try:
                            if re.match(r"demo_\d+$", name) and bool(root[name].attrs.get("complete", False)):
                                units.append((p, name))
                        except Exception as e:  # one corrupt subgroup shouldn't drop the whole shard
                            print(f"⚠️ skipping unreadable demo '{p}::{name}': {e}")
                else:  # per-episode file
                    zarr.open(p, mode="r")  # cheap validity check; skip broken stores
                    units.append((p, None))
            except Exception as e:
                print(f"⚠️ skipping unreadable zarr store '{p}': {e}")
        return units

    def _load_single_zarr(self, unit):
        path, demo_name = unit

        try:
            store = zarr.open(path, mode="r")
            root = store if demo_name is None else store[demo_name]  # per-episode root vs grouped subgroup

            try:
                per_state = [
                    np.asarray(root[f"data/{k}"], dtype=np.float32)[: self.max_data_horizon] for k in self.state_key
                ]
            except:
                per_state = [
                    np.asarray(root[f"{k}"], dtype=np.float32)[: self.max_data_horizon] for k in self.state_key
                ]

            self.state_key_dims = [s.shape[-1] for s in per_state]
            state_info = np.concatenate(per_state, axis=-1)
            if self.action_key is not None:
                try:
                    action = np.asarray(root[f"data/actions/{self.action_key}"], dtype=np.float32)[
                        : self.max_data_horizon
                    ]
                except:
                    action = np.asarray(root[f"actions/{self.action_key}"], dtype=np.float32)[: self.max_data_horizon]
            else:
                action = np.asarray(root[f"data/actions"], dtype=np.float32)[: self.max_data_horizon]

            T_ep = action.shape[0]

            return state_info[:T_ep], action[:T_ep], T_ep

        except Exception as e:
            # A store can open fine but fail on a corrupt chunk during the actual read;
            # skip the broken episode (load_data drops None results).
            label = path if demo_name is None else f"{path}::{demo_name}"
            print(f"⚠️ skipping unreadable zarr episode '{label}': {e}")
            return None

    # ------------------------------------------------
    # load metadata once
    # ------------------------------------------------

    def load_data(self):

        states = []
        actions = []
        episode_ends = []

        episode_count = 0

        with ThreadPoolExecutor(max_workers=16) as executor:
            results = list(
                tqdm(
                    executor.map(self._load_single_zarr, self.episode_units),
                    total=len(self.episode_units),
                )
            )

        for result in results:
            if result is None:
                continue

            state_info, action, T_ep = result

            states.append(state_info.astype(np.float32, copy=False))
            actions.append(action)

            episode_count += T_ep
            episode_ends.append(episode_count)
            self.action_dim = action.shape[-1]
            self.state_dim = state_info.shape[-1]

        self.root["data"]["agent_pos"] = np.concatenate(states, axis=0)
        self.root["data"]["action"] = np.concatenate(actions, axis=0)
        self.root["meta"]["episode_ends"] = np.asarray(episode_ends, dtype=np.int64)
        self.state_max = np.max(self.root["data"]["agent_pos"], axis=0)
        self.state_min = np.min(self.root["data"]["agent_pos"], axis=0)

    # ------------------------------------------------
    # padding
    # ------------------------------------------------

    def _pad_sequence_tensor(self, x, sample_start_idx, sample_end_idx):
        if sample_start_idx == 0 and sample_end_idx == self.sequence_length:
            return x

        out_shape = (self.sequence_length,) + tuple(x.shape[1:])
        out = torch.empty(out_shape, dtype=x.dtype)

        if sample_start_idx > 0:
            out[:sample_start_idx] = x[0]

        out[sample_start_idx:sample_end_idx] = x

        if sample_end_idx < self.sequence_length:
            out[sample_end_idx:] = x[-1]

        return out

    def sample_data(self, data, sample_start_idx, sample_end_idx):
        if sample_start_idx == 0 and sample_end_idx == self.sequence_length:
            return data

        out = {}
        for key, value in data.items():
            if isinstance(value, dict):
                out[key] = {
                    subkey: self._pad_sequence_tensor(subval, sample_start_idx, sample_end_idx)
                    for subkey, subval in value.items()
                }
            else:
                out[key] = self._pad_sequence_tensor(value, sample_start_idx, sample_end_idx)
        return out

    # ------------------------------------------------
    # sample
    # ------------------------------------------------

    def _noise_scale(self):
        """noise_scale as a scalar, or a (state_dim,) tensor when configured per state_key
        (e.g. {hand_joint_pos: 0.05, object_pose: 0.0}); None when no noise is requested."""
        if not hasattr(self, "_noise_scale_cache"):
            ns = self.state_kwargs.get("noise_scale", 0)
            if isinstance(ns, (int, float)):
                out = float(ns) if ns > 0 else None
            else:
                per_key = [torch.full((d,), float(ns.get(k, 0.0))) for k, d in zip(self.state_key, self.state_key_dims)]
                vec = torch.cat(per_key)
                out = vec if bool((vec > 0).any()) else None
            self._noise_scale_cache = out
        return self._noise_scale_cache

    def sample_sequence(self, idx):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = self.indices[idx]

        raw_state = torch.as_tensor(self.root["data"]["agent_pos"][buffer_start_idx:buffer_end_idx]).to(torch.float32)

        noise_scale = self._noise_scale()
        if noise_scale is not None:
            noise = (torch.rand_like(raw_state) * 2 - 1) * noise_scale
            raw_state = raw_state + torch.as_tensor((self.state_max - self.state_min)).to(torch.float32) * noise

        action = torch.as_tensor(self.root["data"]["action"][buffer_start_idx:buffer_end_idx]).to(torch.float32)

        obs = {"agent_pos": raw_state}

        return self.sample_data(
            {
                "obs": obs,
                "action": action,
            },
            sample_start_idx,
            sample_end_idx,
        )

    # ------------------------------------------------
    # dict-like API
    # ------------------------------------------------

    def keys(self):
        return self.root["data"].keys()

    def values(self):
        return self.root["data"].values()

    def items(self):
        return self.root["data"].items()

    def __getitem__(self, key):
        return self.root["data"][key]

    def __contains__(self, key):
        return key in self.root["data"]

    @property
    def episode_lengths(self):
        ends = self.episode_ends[:]
        ends = np.insert(ends, 0, 0)
        return np.diff(ends)

    @cached_property
    def data(self):
        return self.root["data"]

    @cached_property
    def meta(self):
        return self.root["meta"]
