#!/bin/bash
# =============================================================================
# scripts/_slurm_fp.sh  --  generic SLURM wrapper for the four-pipeline rerun.
#
# Submitted by scripts/submit_fp.sh; do not sbatch by hand unless you set:
#   FP_CMD      the python command to run from the repo root, e.g.
#               "-m experiments.fp_generate --subset all --seeds 42 123"
#   FP_ENV      conda env (default prompt-pipeline; pp-bw on the Blackwell nodes)
#   FP_OLLAMA   1 to start Ollama first (text stage, decomposition, coverage)
#
# Sharding: if the job has several tasks (--ntasks) the command runs under
# srun, one copy per task; if it is a job array each array task runs one copy.
# The fp_* scripts read SLURM_PROCID/SLURM_NTASKS or SLURM_ARRAY_TASK_ID/COUNT
# and take a disjoint slice of the work, and every one of them is resumable,
# so a timed-out job can simply be resubmitted.
# =============================================================================
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?submit from the repo root via scripts/submit_fp.sh}"
cd "$REPO_ROOT"
: "${FP_CMD:?FP_CMD not set}"
FP_ENV="${FP_ENV:-prompt-pipeline}"

source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null || source ~/.bashrc
conda activate "$FP_ENV"
set -a; [[ -f "${REPO_ROOT}/.env" ]] && source "${REPO_ROOT}/.env"; set +a

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
export OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 PYTHONFAULTHANDLER=1
# SLURM_ARRAY_TASK_COUNT is only set on newer SLURM; derive it for the shard helper.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${SLURM_ARRAY_TASK_COUNT:-}" ]]; then
    export SLURM_ARRAY_TASK_COUNT=$(( SLURM_ARRAY_TASK_MAX - SLURM_ARRAY_TASK_MIN + 1 ))
fi

echo "job ${SLURM_JOB_ID:-?} array ${SLURM_ARRAY_TASK_ID:--} on $(hostname) | env $FP_ENV"
echo "cmd: python $FP_CMD"
nvidia-smi --query-gpu=name,memory.free --format=csv,noheader 2>/dev/null | head -2 || true

OLLAMA_PID=""
if [[ "${FP_OLLAMA:-0}" == "1" ]]; then
    OLLAMA_BIN="${OLLAMA_BIN:-$HOME/ollama-dist/bin/ollama}"
    [[ -x "$OLLAMA_BIN" ]] || { echo "FATAL: Ollama not found at $OLLAMA_BIN" >&2; exit 1; }
    "$OLLAMA_BIN" serve & OLLAMA_PID=$!
    for _ in $(seq 1 30); do
        curl -sf http://localhost:11434/api/tags >/dev/null 2>&1 && break
        kill -0 "$OLLAMA_PID" 2>/dev/null || { echo "FATAL: Ollama died on startup" >&2; exit 1; }
        sleep 2
    done
    echo "Ollama ready (PID $OLLAMA_PID)"
fi
trap '[[ -n "$OLLAMA_PID" ]] && kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

# shellcheck disable=SC2086  # FP_CMD is a deliberately word-split argument list
if [[ "${SLURM_NTASKS:-1}" -gt 1 ]]; then
    srun --kill-on-bad-exit=1 python $FP_CMD
else
    python $FP_CMD
fi
echo "done: python $FP_CMD"
