# rfm — lowdim CFM behavior-cloning training

Trains a behavior-cloning policy with conditional flow matching (CFM) on low-dimensional
(state) observations from recorded demonstration trajectories stored as zarr.

The repo is self-contained: `rfm/` holds the trainer, dataset, and policy; `diffusion_policy/`
is a minimal vendored subset of [diffusion_policy](https://github.com/real-stanford/diffusion_policy)
(Chi et al., MIT license) providing the UNet backbone, normalizer, EMA, and workspace utilities.

## Layout

```
├── rfm/
│   ├── cfg/train_lowdim_cfm.yaml     # base config (Hydra, package _global_)
│   ├── scripts/train_lowdim_cfm.sh   # launcher (PYTHONPATH, accelerate, multi-GPU)
│   ├── training/train_cfm_policy.py  # entry point (@hydra.main → TrainCFMWorkspace)
│   ├── dataset/                      # ZarrBuffer / CFMDataset / prefetch loader
│   ├── policy/                       # CFMLowdimPolicy (flow-matching UNet policy)
│   └── utils/                        # RK2 ODE integrator, file walker
└── diffusion_policy/                 # vendored subset (MIT, real-stanford/diffusion_policy)
```

## Dependencies

python ≥ 3.8 with: `torch`, `hydra-core`, `omegaconf`, `accelerate`, `diffusers`,
`torchcfm`, `zarr`, `numba`, `einops`, `wandb`, `tqdm`, `numpy`, `dill`.

## Quickstart

```bash
bash rfm/scripts/train_lowdim_cfm.sh 0 data_path=/path/to/zarrs horizon=16 n_obs_steps=1
```

- First arg is the GPU id (or comma list for multi-GPU, e.g. `0,1` — one process
  per GPU via `accelerate launch`; `dataloader.batch_size` is *per GPU*).
- `data_path` is **mandatory** (`???` in the yaml) — forgetting it fails immediately
  with `Missing mandatory value`.
- Everything after the GPU id is a Hydra override, passed straight through.

## Data format

`data_path` points at a directory scanned recursively for `.zarr` stores. Two layouts
are supported:

- **Per-episode stores** (e.g. `demo_0.zarr`, `demo_1.zarr`, …): each store is one episode.
- **Grouped shards** (`replay_buffer*.zarr`): one store holding many `demo_<id>` subgroups;
  only subgroups with attr `complete: true` are loaded.

Inside each episode, arrays are indexed `[t, dim]`:

- Every name in `state_key` is read from `data/<key>` (fallback: `<key>` at the root).
  The keys are concatenated along the feature axis into the policy's state vector.
- Actions are read from `data/actions/<action_key>` (fallback: `actions/<action_key>`);
  with `action_key: null`, `data/actions` is read directly.

The default config expects `state_key: [palm_ee_pose, arm_joint_pos, hand_joint_pos,
object_pose]` and `action_key: abs_ee` — override both to match your own recordings.
`obs_dim`/`action_dim` are **not** set from the yaml: they're read back from the built
dataset and injected into the config at runtime, so don't bother overriding them.

## Config & overrides (Hydra)

The entry point is a real `@hydra.main` (config root `rfm/cfg`, config name
`train_lowdim_cfm`, `version_base=None`). The yaml starts with `# @package _global_`
so its keys sit at the top level. Overrides use Hydra CLI syntax:

```bash
bash rfm/scripts/train_lowdim_cfm.sh 0 \
  data_path=/path/to/zarrs \
  horizon=16 n_obs_steps=1 \
  dataset.cfg_dataset.dataset_kwargs.action_key=delta_ee \
  dataset.cfg_dataset.dataset_kwargs.val_ratio=0.1 \
  training.num_epochs=2000 optimizer.lr=5e-5
```

Common keys:

| purpose               | config key                                        |
|-----------------------|---------------------------------------------------|
| data directory        | `data_path` (interpolated into `dataset_kwargs`)  |
| output root           | `log_dir` (default `logs/debug`)                  |
| action horizon        | `horizon`                                         |
| obs steps             | `n_obs_steps`                                     |
| action steps          | `n_action_steps`                                  |
| ODE steps at inference| `policy.num_inference_steps`                      |
| episode cap           | `dataset.cfg_dataset.dataset_kwargs.num_demo`     |
| resume                | `training.resume=True`                            |
| fresh start           | `force_restart=True`                              |

Syntax notes:
- Duplicate keys: **last occurrence wins** — the launcher puts your extra args after
  its own defaults.
- List values: `"dataset.cfg_dataset.dataset_kwargs.state_key=[key_a,key_b]"` (quote it in bash).
- Nested dict leaves: `dataset.cfg_dataset.dataset_kwargs.state_kwargs.noise_scale.object_pose=0.1`.
- Alternate config yaml: `-cn <name>` (relative to `rfm/cfg`).
- Multirun sweeps come free: `-m optimizer.lr=1e-4,5e-5`.
- `hydra.job.chdir=False` and `hydra.output_subdir=null` are set in the yaml:
  cwd stays put and no `.hydra/` dirs are written (the run saves its own
  `output_dir/config.yaml`; also keeps multi-rank accelerate launches clean).

## State noise augmentation

`dataset_kwargs.state_kwargs.noise_scale` adds uniform noise at sample time, scaled by
each dimension's data range. It accepts a scalar or a per-`state_key` mapping. **Mapping
keys must match `state_key` exactly** — an unmatched key is silently ignored and those
dims train without noise.

## Auto-resume

`output_dir` is derived deterministically from config
(`{log_dir}/state_cfm/horizon_{h}_nobs_{n}_action_{action_key}`).
On startup, the workspace checks `output_dir/checkpoints/latest.ckpt`: if it exists,
`training.resume` is auto-set to `True` and training continues (model/optimizer/EMA
state + `global_step`/`epoch`). Pass `force_restart=True` to ignore an existing
checkpoint and start clean in the same directory. `action_key` is part of the path,
so e.g. `abs_ee` and `delta_ee` runs never collide — but relaunching the *same*
horizon/nobs/action_key/log_dir combo always lands in the same directory and picks up
its checkpoint; change `log_dir` when starting an unrelated run.

## Outputs

```
{output_dir}/
├── config.yaml                 # resolved config, written at startup
├── logs.json.txt               # per-epoch JsonLogger
└── checkpoints/
    ├── latest.ckpt              # resumed from this (checkpoint.save_last_ckpt)
    ├── checkpoint_{epoch}.ckpt  # periodic (training.checkpoint_every)
    └── best_val_loss.ckpt       # lowest val/train action MSE seen
```

Wandb logging is best-effort — `logging.project`/`name`/`tags` come from the yaml;
if `wandb.init()` fails (e.g. offline box) training continues without it.
`logging.mode=disabled` turns it off explicitly.

## Gotchas

- The launcher puts the repo root on `PYTHONPATH` (for `rfm.*` and `diffusion_policy.*`);
  if invoking `rfm/training/train_cfm_policy.py` directly, export it yourself.
- `training.debug=True` truncates epochs/steps for a smoke test (2 epochs,
  3 train/val steps, checkpoint every epoch) — useful for validating a new
  override set before a full run. `--cfg job` prints the composed config and
  exits without training.
- Only `obs_as_global_cond=True` (the default) is the supported conditioning mode;
  the local-cond and inpainting paths are inherited but untested.
- Training requires a CUDA GPU (the flow-matching loss runs on `cuda`).
- Checkpoint loading for eval (`BaseWorkspace.create_from_checkpoint`) calls
  `TrainCFMWorkspace(cfg)` with the default `from_cli=False`, which skips the
  dataset build — keep that default if you construct the workspace manually.

## Acknowledgements

`diffusion_policy/` is a trimmed vendored copy of
[real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy)
(MIT license). The flow-matching utilities come from
[torchcfm](https://github.com/atong01/conditional-flow-matching).
