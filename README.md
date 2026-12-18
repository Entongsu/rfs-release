<div align="center">

# RFS: Reinforcement Learning with Residual Flow Steering for Dexterous Manipulation

**ICLR 2026**

[Entong Su](https://entongsu.github.io/)<sup>1</sup>,
[Tyler Westenbroek](https://tyler-westenbroek.github.io/)<sup>1</sup>,
[Anusha Nagabandi](https://scholar.google.com/citations?user=DkUUhXEAAAAJ&hl=en)<sup>2</sup>,
[Abhishek Gupta](https://homes.cs.washington.edu/~abhgupta/)<sup>1</sup>

<sup>1</sup>University of Washington &nbsp;&nbsp; <sup>2</sup>Amazon

[![arXiv](https://img.shields.io/badge/arXiv-2602.01789-b31b1b.svg)](https://arxiv.org/abs/2602.01789)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://weirdlabuw.github.io/rfs/)

<img src="assets/sim_rollouts.gif" width="660" alt="RFS policies rolling out on six simulated dexterous manipulation tasks">

<em>RFS rollouts in simulation: grasping, stacking, pouring, pick &amp; place, packing, and push-to-grasp.</em>

</div>

## Overview

**Residual Flow Steering (RFS)** is a reinforcement-learning framework for quickly adapting a
pretrained flow-matching policy. Instead of fine-tuning the base policy's weights, an RL policy
π<sub>RFS</sub> steers the frozen base policy π<sub>FM</sub> in two complementary ways:

- **Input modulation:** it chooses the initial noise *w*<sub>0</sub> that π<sub>FM</sub> integrates
  from, which shifts the policy's global behavior.
- **Output modulation:** it adds a residual action *a*<sub>r</sub> to the base action
  *a*<sub>b</sub> for fine-grained local correction.

The robot executes *a*<sub>b</sub> + *a*<sub>r</sub>. Combining global latent-noise exploration with
local residual correction lets the policy move beyond the demonstration data manifold while staying
data-efficient. That makes it useful both for pretraining behaviors in simulation and for
fine-tuning them on a real robot.

<p align="center">
  <img src="assets/method.png" width="720" alt="RFS method: the RL policy outputs the initial noise w0 for the frozen flow-matching policy and a residual action a_r added to its output a_b">
</p>

### Sim-to-real pipeline

<p align="center">
  <img src="assets/pipeline.png" width="860" alt="Sim-to-real pipeline: VR data collection and base policy training, RFS online fine-tuning in simulation and distillation, corrective action collection, real-world deployment">
</p>

### Real-robot results

<p align="center">
  <img src="assets/real_rollouts.gif" width="880" alt="RFS on a real robot arm with a dexterous hand: pick &amp; place of two toys into a basket, then grasping a toy and a plush">
  <br>
  <em>Real-world RFS rollouts (2× speed): pick &amp; place (left two) and grasping (right two).</em>
</p>

The [project page](https://weirdlabuw.github.io/rfs/) has more rollouts for every task, baseline
comparisons, zero-shot sim-to-real results, and a narrated explainer video.

## What's in this repository

Two self-contained training components:

- **`ppo/`** — vectorized PPO trainer used to train the RL experts / steering policies.
  Works with any torch vectorized env (a no-simulator toy env is included for smoke
  testing). See [ppo/README.md](ppo/README.md).
- **`rfm/`** — conditional-flow-matching (CFM) behavior-cloning trainer that distills
  recorded demonstration trajectories (zarr) into a lowdim state policy.
  See [rfm/README.md](rfm/README.md). The policy's `predict_action(obs_dict, noise=...)`
  takes the initial noise explicitly; that noise is the input RFS steers.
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

## Citation

If you find this work useful, please cite:

```bibtex
@misc{su2026rfsreinforcementlearningresidual,
      title={RFS: Reinforcement learning with Residual flow steering for dexterous manipulation},
      author={Entong Su and Tyler Westenbroek and Anusha Nagabandi and Abhishek Gupta},
      year={2026},
      eprint={2602.01789},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2602.01789},
}
```

## Acknowledgements

`ppo/` builds on [rl_games](https://github.com/Denys88/rl_games) (MIT).
`diffusion_policy/` is a trimmed copy of
[real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) (MIT);
flow-matching utilities come from
[torchcfm](https://github.com/atong01/conditional-flow-matching).
