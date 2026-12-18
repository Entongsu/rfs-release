#!/bin/bash
# Train the lowdim CFM (conditional flow matching) BC policy from recorded demo zarrs.
#
# Entry:  rfm/training/train_cfm_policy.py   (@hydra.main, config root rfm/cfg)
# Config: rfm/cfg/train_lowdim_cfm.yaml
#
# Usage:
#   bash rfm/scripts/train_lowdim_cfm.sh [GPU_ID[,GPU_ID...]] data_path=/path/to/zarrs [HYDRA_OVERRIDES...]
#
# All extra args are Hydra overrides (key=value). Hydra keeps the LAST occurrence
# of a key, so later args override earlier ones.
#
# Examples:
#   # single GPU:
#   bash rfm/scripts/train_lowdim_cfm.sh 0 data_path=/path/to/zarrs
#   # multi-GPU (one process per GPU; dataloader.batch_size is PER GPU):
#   bash rfm/scripts/train_lowdim_cfm.sh 0,1 data_path=/path/to/zarrs
#   # different horizon + delta_ee actions:
#   bash rfm/scripts/train_lowdim_cfm.sh 0 data_path=/path/to/zarrs horizon=4 \
#       dataset.cfg_dataset.dataset_kwargs.action_key=delta_ee
#   # alternate config yaml (path relative to rfm/cfg): append `-cn <name>`

GPUS=${1:-0}
EXTRA_ARGS=("${@:2}")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# rfm/scripts -> rfm -> release root (holds both rfm/ and diffusion_policy/)
REPO_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$REPO_DIR"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH}"

# One process per GPU; GPUS accepts a comma list (e.g. 0,1).
N_GPUS=$(awk -F',' '{print NF}' <<< "${GPUS}")
# Ask the OS for a free port instead of hardcoding 29500, so concurrent runs
# (same user, same node, any server) never collide on the rendezvous port.
# Set MAIN_PORT explicitly to override (e.g. to pin a port through a firewall).
MAIN_PORT=${MAIN_PORT:-$(python3 -c '
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
')}

export CUDA_VISIBLE_DEVICES=${GPUS}

accelerate launch --num_processes="${N_GPUS}" --main_process_port="${MAIN_PORT}" \
    rfm/training/train_cfm_policy.py \
    horizon=1 n_obs_steps=1 \
    "${EXTRA_ARGS[@]}"
