#!/usr/bin/env bash
#SBATCH --job-name=cond_dplm2_abl
#SBATCH --account=p201437
#SBATCH --partition=gpu
#SBATCH --qos=long
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/slurm/cond_dplm2_abl_%j.out
#SBATCH --error=logs/slurm/cond_dplm2_abl_%j.err
#
# Standalone Meluxina training launcher for Stage B/C ablation configs
# (leaves scripts/meluxina/cond_dplm2_train.sbatch 100% untouched).
#
# Examples (after `git checkout exp/sota-conditioning-extensions && git pull`):
#
# 1) 20-step smoke test of Stage B1+C2 (CrossAttn-LQ + KL anchor + Aux Func):
#    EXPERIMENT=dplm2/ablations/cond_dplm2_650m_cross_attn_lq_meluxina MAX_STEPS=20 \
#      sbatch --qos=test --time=00:30:00 scripts/meluxina/cond_dplm2_ablation_train.sbatch
#
# 2) Full Stage B1+C2 run (CrossAttn-LQ):
#    EXPERIMENT=dplm2/ablations/cond_dplm2_650m_cross_attn_lq_meluxina \
#      sbatch scripts/meluxina/cond_dplm2_ablation_train.sbatch
#
# 3) Full Stage B2+C2 run (Track-Decoupled ProCALM):
#    EXPERIMENT=dplm2/ablations/cond_dplm2_650m_track_decoupled_meluxina \
#      sbatch scripts/meluxina/cond_dplm2_ablation_train.sbatch
#
# 4) Resume from a checkpoint:
#    EXPERIMENT=dplm2/ablations/cond_dplm2_650m_cross_attn_lq_meluxina \
#      sbatch scripts/meluxina/cond_dplm2_ablation_train.sbatch -- train.ckpt_path=<PATH>

set -Eeuo pipefail

ROOT_DIR="${ROOT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${ROOT_DIR}"
mkdir -p logs/slurm
source "${ROOT_DIR}/scripts/meluxina/common.sh"

EXPERIMENT="${EXPERIMENT:-dplm2/ablations/cond_dplm2_650m_cross_attn_lq_meluxina}"
NUM_NODES="${SLURM_NNODES:-${NUM_NODES:-1}}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"

echo "[meluxina-abl] SLURM_JOB_ID=${SLURM_JOB_ID:-unknown}"
echo "[meluxina-abl] EXPERIMENT=${EXPERIMENT}"
echo "[meluxina-abl] nodes=${NUM_NODES}  gpus/node=${GPUS_PER_NODE}"

export WANDB_MODE="${WANDB_MODE:-offline}"

HYDRA_ARGS=(
  "experiment=${EXPERIMENT}"
  "trainer=meluxina_ddp_bf16"
  "trainer.num_nodes=${NUM_NODES}"
  "trainer.devices=${GPUS_PER_NODE}"
  "logger=wandb"
)

[[ -n "${MAX_STEPS:-}" ]] && HYDRA_ARGS+=("trainer.max_steps=${MAX_STEPS}")
[[ -n "${LR:-}" ]]        && HYDRA_ARGS+=("train.lr=${LR}")
if [[ "${WANDB_MODE:-online}" == "offline" ]]; then
  HYDRA_ARGS+=("logger.wandb.offline=True")
fi

HYDRA_OVERRIDES=()
if [[ $# -gt 0 ]]; then
  HYDRA_OVERRIDES+=("$@")
fi

echo "[meluxina-abl] (in container) python train.py ${HYDRA_ARGS[*]} ${HYDRA_OVERRIDES[*]:-}"
run_in_container "${DPLM_PY}" train.py "${HYDRA_ARGS[@]}" ${HYDRA_OVERRIDES[@]+"${HYDRA_OVERRIDES[@]}"}
