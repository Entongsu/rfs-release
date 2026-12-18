"""Smoke-train PPO on the DummyEnv (no simulator needed).

Run from the release root:
    PYTHONPATH=. python ppo/train_dummy.py [--device cpu|cuda:0] [--output-dir logs/ppo_dummy]

Reward should climb from about -4 toward 0 within a couple hundred epochs; checkpoints
land in <output-dir>/ckpt/ and a relaunch auto-resumes from last.pth.
"""

import argparse
import os

from omegaconf import OmegaConf

from ppo.algo.ppo import PPO
from ppo.algo.misc import set_np_formatting, set_seed
from ppo.dummy_env import DummyEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="logs/ppo_dummy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-agent-steps", type=int, default=None, help="override train.ppo.max_agent_steps")
    args = parser.parse_args()

    set_np_formatting()
    set_seed(args.seed)

    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "train_ppo_dummy.yaml")
    config = OmegaConf.load(config_path)
    config.rl_device = args.device
    if args.max_agent_steps is not None:
        config.train.ppo.max_agent_steps = args.max_agent_steps

    env = DummyEnv(num_envs=config.train.ppo.num_actors, obs_dim=32, act_dim=16, device=args.device)
    agent = PPO(env, args.output_dir, full_config=config)

    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        f.write(OmegaConf.to_yaml(config))

    start_epoch = agent.auto_resume(None)
    agent.train(start_epoch)


if __name__ == "__main__":
    main()
