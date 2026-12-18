# ppo — vectorized PPO trainer

A single-file-core PPO implementation for massively vectorized (GPU simulator) envs,
used to train the RL experts in this project. Builds on
[rl_games](https://github.com/Denys88/rl_games) (MIT).

## Layout

```
ppo/
├── algo/
│   ├── ppo.py                     # PPO trainer (collect / GAE / clipped update / ckpt / resume)
│   ├── experience_buffer/experience.py  # rollout storage + GAE + minibatch slicing
│   ├── utils.py                   # AdaptiveScheduler (KL-adaptive LR), policy_kl
│   └── misc.py                    # AverageScalarMeter, set_seed, set_np_formatting
├── models/
│   ├── models.py                  # ActorCritic (MLP actor + per-reward critics), upgrade_legacy_critic
│   └── running_mean_std.py        # online obs/value normalization
├── dummy_env.py                   # toy vectorized env (no simulator) for smoke tests
├── train_dummy.py                 # smoke entry point
└── cfg/train_ppo_dummy.yaml       # full train.network / train.ppo key set
```

## Quick smoke test (no simulator)

```bash
PYTHONPATH=. python ppo/train_dummy.py --device cpu
```

The DummyEnv rewards matching a target action embedded in the observation, so mean
episode reward climbs steadily (roughly -190 at the start, past -60 within ~100 epochs
on CPU, approaching 0 as sigma anneals). Checkpoints go to
`logs/ppo_dummy/ckpt/{best,last,ep_*}.pth`; relaunching the same command auto-resumes
from `last.pth` (disable with `train.ppo.auto_resume=False`, or start clean by deleting
the run dir).

## Using it with your own env

```python
from ppo.algo.ppo import PPO
agent = PPO(vec_env, output_dir, full_config=cfg)
start_epoch = agent.auto_resume(checkpoint_or_none)
agent.train(start_epoch)
```

`vec_env` must be a vectorized torch env exposing:

- `observation_space` / `action_space` (gym Box spaces; actions are clamped to [-1, 1])
- `reset() -> (obs (N, obs_dim) tensor, info)`
- `step(actions) -> (obs, rewards (N,), terminated (N,) bool, time_outs (N,) bool, infos)`
  where `infos["time_outs"]` enables value bootstrapping on timeout; scalar entries in
  `infos` are logged to tensorboard automatically, and an optional `infos["success_num"]`
  tensor feeds the success meters.
- optional `num_rewards` attribute: one independent critic per reward head is built and
  the per-head advantages are normalized then summed (single-reward envs just omit it).

`full_config` needs `rl_device`, `test`, and the `train.network` / `train.ppo` keys shown
in `cfg/train_ppo_dummy.yaml` (`train.ppo.num_actors` must equal the env's batch size).
Optional blocks: `train.wandb.enabled=True` mirrors tensorboard scalars to Weights &
Biases; `train.ppo.load_actor_only=True` warm-starts only the actor from a checkpoint;
`train.ppo.override_lr` pins the LR on resume.

## Checkpoints & resume

`save()` writes model + optimizer + normalizers + epoch/step counters atomically
(`.tmp` + rename). `auto_resume()` picks `last.pth`, else the newest `ep_*.pth`, else
`best.pth` from the run dir. `upgrade_legacy_critic` transparently loads older
single-critic checkpoints into the per-reward-critic layout. If the env (or any of its
sub-managers) exposes curriculum objects, their step is saved/restored and re-stamped
into the run dir's `config.yaml` on every save — envs without curricula are unaffected.

## Multi-GPU

Launch with `torchrun`; one env instance per rank (`WORLD_SIZE`/`RANK`/`LOCAL_RANK` are
read from the environment), gradients sync via DDP, running statistics broadcast from
rank 0, and only rank 0 writes logs/checkpoints. Split `numEnvs` / `minibatch_size` by
world size in your launcher so totals stay unchanged.
