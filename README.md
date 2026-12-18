# rfs — RL expert training (PPO) + flow-matching behavior cloning (rfm)

Two self-contained training components:

- **`ppo/`** — vectorized PPO trainer used to train the RL experts / steering policies.
  Works with any torch vectorized env (a no-simulator toy env is included for smoke
  testing). See [ppo/README.md](ppo/README.md).
- **`rfm/`** — conditional-flow-matching (CFM) behavior-cloning trainer that distills
  recorded demonstration trajectories (zarr) into a lowdim state policy.
  See [rfm/README.md](rfm/README.md).
- **`diffusion_policy/`** — minimal vendored subset of
  [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy)
  (MIT) used by `rfm/` (UNet backbone, normalizer, EMA, workspace utilities).

Typical pipeline: train an expert with `ppo/` in your simulator, roll it out to record
demonstration trajectories, then train the BC policy on them with `rfm/`.

## Quickstart

```bash
export PYTHONPATH=$PWD   # release root: holds ppo/, rfm/, diffusion_policy/

# PPO smoke test on the built-in toy env (no simulator needed):
python ppo/train_dummy.py --device cpu

# CFM BC training from recorded zarr demos:
bash rfm/scripts/train_lowdim_cfm.sh 0 data_path=/path/to/zarrs horizon=16 n_obs_steps=1
```

## Dependencies

python ≥ 3.8 with: `torch`, `gym`, `numpy`, `omegaconf`, `hydra-core`, `accelerate`,
`diffusers`, `torchcfm`, `zarr`, `numba`, `einops`, `tensorboardX`, `wandb`, `tqdm`, `dill`.
(`ppo/` alone only needs torch, gym, numpy, omegaconf, tensorboardX.)

## Acknowledgements

`ppo/` builds on [rl_games](https://github.com/Denys88/rl_games) (MIT).
`diffusion_policy/` is a trimmed copy of
[real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) (MIT);
flow-matching utilities come from
[torchcfm](https://github.com/atong01/conditional-flow-matching).
# rfs-release
