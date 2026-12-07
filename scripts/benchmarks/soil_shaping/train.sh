#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail
[[ $LAB_REV =~ ^[0-9a-f]{40}$ ]]
work=/osmo/run/workspace/soil
mkdir -p "$work" "$TRAIN_OUTPUT"
cd "$work"
fetch_training_asset() {
    local url=$1 checksum=$2 filename=$3
    if [[ -z $url && -z $checksum ]]; then return; fi
    if [[ $url != https://* || ! $checksum =~ ^[[:xdigit:]]{64}$ ]]; then
        echo "$filename requires both an HTTPS URL and its SHA-256." >&2
        return 2
    fi
    curl --proto '=https' --proto-redir '=https' -fsSL --retry 4 --output "$filename" --url "$url"
    printf '%s  %s\n' "$checksum" "$filename" | sha256sum -c
    sha256sum "$filename" > "$TRAIN_OUTPUT/$filename.sha256"
}
fetch_training_asset "${CHECKPOINT_URL:-}" "${CHECKPOINT_SHA256:-}" warm-start.pt
fetch_training_asset "${TRAINING_GOALS_URL:-}" "${TRAINING_GOALS_SHA256:-}" training-goals.npz
checkpoint_args=()
config_args=()
agent_args=()
if [[ -n ${CONTACT_BANK_INPUT:-} ]]; then
    [[ $TASK_ID == IsaacContrib-Franka-SandShape-HeightField && $CONTACT_BANK_SHA256 =~ ^[0-9a-f]{64}$ ]]
    bank=$CONTACT_BANK_INPUT/contact-starts.npz
    printf '%s  %s\n' "$CONTACT_BANK_SHA256" "$bank" | sha256sum -c
    printf '%s  contact-starts.npz\n' "$CONTACT_BANK_SHA256" > "$TRAIN_OUTPUT/contact-bank.sha256"
    agent_args=(--agent rsl_rl_joint_ppo_cfg_entry_point)
    config_args+=("env.contact_reset_file=$bank" "env.reset_bank_probability=$CONTACT_RESET_PROBABILITY"
                  env.absolute_joint_positions=true env.decimation=8 'env.overhead_camera_position=[0.51,0.0,0.85]')
fi
case ${MPM_PROFILE:-default} in
    default) ;;
    compact|headroom)
        [[ $TASK_ID == IsaacContrib-Franka-SandShape-MPM ]] || { echo "The $MPM_PROFILE profile requires the MPM task." >&2; exit 2; }
        slots=75000
        if [[ $MPM_PROFILE == headroom ]]; then slots=140000; fi
        config_args+=("env.window_particle_capacity=$slots" env.footprint_capacity=66000
                      'env.sparse_reserve_per_world=[16384,1024,32,16]' env.rigid_contact_nodes_per_tray=16384)
        ;;
    *) echo "Unknown mpm_profile: $MPM_PROFILE" >&2; exit 2 ;;
esac
if [[ -n ${CHECKPOINT_URL:-} ]]; then checkpoint_args=(--checkpoint "$work/warm-start.pt" --no-resume_optimizer_state); fi
if [[ -n ${TRAINING_GOALS_URL:-} ]]; then config_args+=("env.training_goals_file=$work/training-goals.npz"); fi
if [[ -n ${JOINT_GOAL_INPUT:-} ]]; then
    [[ $TASK_ID == IsaacContrib-Franka-SandShape-HeightField ]]
    [[ -z ${CONTACT_BANK_INPUT:-}${CHECKPOINT_URL:-}${TRAINING_GOALS_URL:-} ]]
    (cd "$JOINT_GOAL_INPUT" && sha256sum -c SHA256SUMS)
    checkpoint_args=(--checkpoint "$JOINT_GOAL_INPUT/policy.pt" --no-resume_optimizer_state)
    agent_args=(--agent rsl_rl_joint_ppo_cfg_entry_point)
    config_args+=("env.contact_reset_file=$JOINT_GOAL_INPUT/contact-starts.npz"
                  "env.reset_bank_probability=$CONTACT_RESET_PROBABILITY"
                  "env.episode_length_s=$JOINT_GOAL_HORIZON" env.decimation=8
                  env.absolute_joint_positions=true env.observe_episode_time=false env.shaping_discount=0.997
                  'agent.actor.hidden_dims=[384,256,128]' agent.num_steps_per_env=64
                  agent.algorithm.gamma=0.997 agent.algorithm.lam=0.97
                  agent.algorithm.learning_rate=1e-5 agent.algorithm.schedule=fixed)
    cp "$JOINT_GOAL_INPUT/SHA256SUMS" "$TRAIN_OUTPUT/joint-goal-input.sha256"
fi
add_positive_override() {
    local key=$1 value=$2 normalized
    if [[ -z $value ]]; then return; fi
    normalized=$(python3 -c 'import math, sys
value = float(sys.argv[2])
if not (math.isfinite(value) and value > 0):
    sys.exit(f"{sys.argv[1]} must be a finite positive number")
print(repr(value))' "$key" "$value")
    config_args+=("agent.algorithm.$key=$normalized")
}
add_positive_override actor_learning_rate "${ACTOR_LR:-}"
add_positive_override target_entropy_std "${TARGET_ENTROPY_STD:-}"
add_positive_override init_alpha "${INIT_ALPHA:-}"
(cd "$RUNTIME_INPUT" && sha256sum -c SHA256SUMS)
tar -xzf "$RUNTIME_INPUT/runtime.tar.gz"
git init -q IsaacLab
git -C IsaacLab fetch -q --depth=1 https://github.com/maxkra15/IsaacLab.git "$LAB_REV"
git -C IsaacLab checkout -q --detach FETCH_HEAD
test "$(git -C IsaacLab rev-parse HEAD)" = "$LAB_REV"
if [[ -n ${JOINT_GOAL_INPUT:-} ]]; then
    git -C IsaacLab apply "$JOINT_GOAL_INPUT/source.patch"
fi
cd IsaacLab
export UV_PYTHON_PREFERENCE=only-system UV_PYTHON=/usr/bin/python3.12 UV_PROJECT_ENVIRONMENT="$PWD/.venv"
curl -fsSL --retry 4 https://astral.sh/uv/0.12.9/install.sh -o "$work/install-uv.sh"
env UV_INSTALL_DIR="$work/bin" sh "$work/install-uv.sh"
uv="$work/bin/uv"
"$uv" sync --frozen --extra rsl-rl --extra wandb
export PYTHONPATH="$work/newton:$work/warp"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export WANDB_API_KEY="${WANDB_API_KEY//[[:space:]]/}"
export WANDB_DISABLE_CODE=true WANDB_DISABLE_GIT=true
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$TRAIN_OUTPUT/gpus.csv"
cat "$work/revisions.txt" > "$TRAIN_OUTPUT/revisions.txt"
printf 'Lab %s\n' "$LAB_REV" >> "$TRAIN_OUTPUT/revisions.txt"
cp "$RUNTIME_INPUT/SHA256SUMS" "$TRAIN_OUTPUT/runtime.sha256"
mkdir -p "$TRAIN_OUTPUT/logs"
ln -s "$TRAIN_OUTPUT/logs" logs
"$uv" run --no-sync python - <<'PY'
import importlib.metadata, os
import gymnasium as gym
import isaaclab_tasks
import torch
import warp
import newton
from pathlib import Path
from rsl_rl.runners import OffPolicyRunner
root = Path(os.environ["PYTHONPATH"].split(":")[0]).parent
assert Path(newton.__file__).resolve().is_relative_to(root / "newton")
assert Path(warp.__file__).resolve().is_relative_to(root / "warp")
assert gym.spec(os.environ["TASK_ID"]) and torch.cuda.device_count() == int(os.environ["GPUS_PER_NODE"])
print("Resolved RSL RL", importlib.metadata.version("rsl-rl-lib-extras"), "rank", os.environ["NODE_RANK"])
PY
if (( NUM_NODES * GPUS_PER_NODE > 1 )); then
    rendezvous=$HOST_ADDR
    if (( NUM_NODES == 1 )); then rendezvous=127.0.0.1; fi
    launch=(train_multigpu --num_gpus "$GPUS_PER_NODE" --nnodes "$NUM_NODES"
            --node_rank "$NODE_RANK" --master_addr "$rendezvous" --master_port 29500)
else
    launch=(train)
fi
"$uv" run --no-sync python -u -m isaaclab "${launch[@]}" --rl_library rsl_rl --task "$TASK_ID" \
    --num_envs "$NUM_ENVS" --max_iterations "$ITERATIONS" --seed "$TRAIN_SEED" --viz none \
    "${agent_args[@]}" "${checkpoint_args[@]}" --logger wandb --log_project_name franka_sandshape --run_timestamp "$WANDB_RUN_ID" \
    "env.flat_state_file=$work/flat.npz" agent.save_interval="$SAVE_INTERVAL" "${config_args[@]}"
