#!/bin/bash
# =============================================================================
# scripts/submit_fp.sh  --  submit the four-pipeline rerun, one wave at a time.
#
# raw (control) -> Llama -> LLaDA -> LLaDA PoE on the 600-prompt set
# (100 compositional + 500 COCO val2017 captions), five seeds, SDXL.
#
# The cluster caps submitted jobs (~6), so submit one wave, let it finish, then
# the next. Within a wave, jobs that depend on each other are chained with
# --dependency=afterok. Every step is resumable: resubmitting a wave skips
# work already on disk.
#
#   bash scripts/submit_fp.sh --wave 0      # build prompts (needs COCO_ANN) + smoke test
#   bash scripts/submit_fp.sh --wave 1      # text stage for all four (Ollama + LLaDA), then merge
#   bash scripts/submit_fp.sh --wave 2      # text metrics: BLEU, perplexity, BERTScore, tokens, coverage
#   bash scripts/submit_fp.sh --wave 3      # main images: 600 x 4 x 5 seeds (RQ5 seed-42 images reused)
#   bash scripts/submit_fp.sh --wave 4      # image scores (6 metric jobs) + FID
#   bash scripts/submit_fp.sh --wave 5a     # sweeps, image side: CFG sweep + RQ6 steps x CFG + trajectory
#   bash scripts/submit_fp.sh --wave 5b     # sweeps, LLaDA axis (LLaDA + PoE texts per setting)
#   bash scripts/submit_fp.sh --wave 5c     # score the sweeps + FID vs CFG + RQ1 on fp_all
#   bash scripts/submit_fp.sh --wave 6      # stats, then plots; image grids
#   add --dry-run to print the sbatch commands without submitting
#
# Environment:
#   COCO_ANN   folder holding captions_val2017.json and instances_val2017.json
#              (wave 0). Default /datasets/onailana/coco/annotations
#   PARTITION  default biggpu
#   SHARDS     parallel GPU jobs for the big image waves (default 4)
# =============================================================================
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p logs/slurm

WAVE=""; DRY=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --wave) WAVE="$2"; shift 2 ;;
        --dry-run) DRY=true; shift ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done
[[ -n "$WAVE" ]] || { sed -n 2,32p "$0"; exit 1; }

PARTITION="${PARTITION:-biggpu}"
SHARDS="${SHARDS:-4}"
COCO_ANN="${COCO_ANN:-/datasets/onailana/coco/annotations}"
ROOT="outputs/sdxl/fp"
SEEDS="42 123 456 789 1024"
SWEEP_CFGS="1 3 5 7.5 10 12.5 15 20 25 30 40 50"
SWEEP_SEEDS="42 123"
RQ6_STEPS="10 25 50 100"
RQ6_CFGS="2 5 7.5 12"
POE4="pipelines=['raw','ar','llada','llada_poe']"

# sub NAME TIME MEM [extra sbatch args...] -- FP_CMD...
# Prints the job id (or a placeholder in dry-run) so waves can chain.
sub() {
    local name="$1" time="$2" mem="$3"; shift 3
    local extra=()
    while [[ "$1" != "--" ]]; do extra+=("$1"); shift; done; shift
    local cmd="$*"
    local args=(--parsable --job-name="fp_${name}" --partition="$PARTITION" --time="$time" --mem="$mem"
                --output="logs/slurm/fp_${name}_%A_%a.out" --error="logs/slurm/fp_${name}_%A_%a.err"
                "${extra[@]}")
    if $DRY; then
        echo "sbatch ${args[*]} --export=ALL,FP_CMD=\"$cmd\" scripts/_slurm_fp.sh" >&2
        echo "DRY_${name}"
    else
        FP_CMD="$cmd" sbatch "${args[@]}" --export=ALL scripts/_slurm_fp.sh
    fi
}
after() { echo "--dependency=afterok:$1"; }

case "$WAVE" in
0)
    # Prompt manifest: CPU-only, quick. Then a 3-prompt smoke test of the whole
    # chain (text -> metrics -> images -> score), timed so later waves can be sized.
    [[ -f "$COCO_ANN/captions_val2017.json" ]] || {
        echo "Missing $COCO_ANN/captions_val2017.json. Download annotations_trainval2017.zip from"
        echo "cocodataset.org (Download > 2017 Train/Val annotations), unzip, and set COCO_ANN."; exit 1; }
    j0=$(sub prompts 00:20:00 8G -- -m experiments.fp_build_prompts \
         --captions "$COCO_ANN/captions_val2017.json" --instances "$COCO_ANN/instances_val2017.json")
    j1=$(FP_OLLAMA=1 sub smoke_text 01:00:00 40G "$(after "$j0")" -- -m experiments.fp_text --limit 3 --root "$ROOT")
    j2=$(sub smoke_gen 01:00:00 32G "$(after "$j1")" -- \
         -m experiments.fp_generate --limit 3 --seeds 42 --no-reuse-rq5 --images images_smoke --root "$ROOT")
    sub smoke_score 01:00:00 32G "$(after "$j2")" -- \
         -m experiments.fp_score --metric clip --limit 3 --seeds 42 --images images_smoke --root "$ROOT" >/dev/null
    ;;
1)
    # Array tasks, not srun tasks: each array task is its own job with its own
    # Ollama on its own node. Shards write separate files; the merge folds them.
    j=$(FP_OLLAMA=1 sub text 24:00:00 40G --array=0-$((SHARDS-1)) -- -m experiments.fp_text --root "$ROOT")
    sub text_merge 00:30:00 8G "$(after "$j")" -- -m experiments.fp_text --merge --root "$ROOT" >/dev/null
    ;;
2)
    FP_OLLAMA=1 sub text_metrics 12:00:00 48G -- -m experiments.fp_text_metrics --coverage --root "$ROOT" >/dev/null
    ;;
3)
    sub gen_main 48:00:00 32G --array=0-$((SHARDS-1)) -- \
        -m experiments.fp_generate --subset all --cfgs 7.5 --steps 100 --seeds $SEEDS --root "$ROOT" >/dev/null
    ;;
4)
    for m in clip binding relation spatial perceptual; do
        sub "score_$m" 24:00:00 32G -- -m experiments.fp_score --metric "$m" --cfgs 7.5 --steps 100 --seeds $SEEDS --root "$ROOT" >/dev/null
    done
    # VQAScore with CLIP-FlanT5-XXL needs a large GPU; split it across shards.
    sub score_vqascore 24:00:00 64G --array=0-$((SHARDS-1)) -- \
        -m experiments.fp_score --metric vqascore --cfgs 7.5 --steps 100 --seeds $SEEDS --root "$ROOT" >/dev/null
    ;;
5a)
    sub gen_cfgsweep 48:00:00 32G --array=0-$((SHARDS-1)) -- \
        -m experiments.fp_generate --subset sweep --cfgs $SWEEP_CFGS --steps 50 --seeds $SWEEP_SEEDS --root "$ROOT" >/dev/null
    sub gen_rq6 48:00:00 32G --array=0-$((SHARDS-1)) -- \
        -m experiments.fp_generate --subset sweep --cfgs $RQ6_CFGS --steps $RQ6_STEPS --seeds 42 --root "$ROOT" >/dev/null
    sub trajectory 24:00:00 32G -- -m experiments.fp_trajectory --subset sweep --root "$ROOT" >/dev/null
    ;;
5b)
    # LLaDA axis: 4 x 4 (steps x gen_length) settings, LLaDA + PoE only (raw and
    # Llama have no such setting). Each setting: texts, then images at CFG 7.5.
    for s in 32 64 96 128; do for g in 32 64 96 128; do
        tag="s${s}_g${g}"
        jt=$(FP_OLLAMA=0 sub "lt_${tag}" 12:00:00 40G -- -m experiments.fp_text --subset sweep \
             --llada-steps "$s" --llada-gen-length "$g" --tag "$tag" --root "$ROOT")
        sub "lg_${tag}" 12:00:00 32G "$(after "$jt")" -- -m experiments.fp_generate --subset sweep \
             --texts "texts_${tag}.jsonl" --images "images_${tag}" --pipelines llada llada_poe \
             --cfgs 7.5 --steps 50 --seeds 42 --root "$ROOT" >/dev/null
    done; done
    echo "Note: 32 jobs. If the job cap refuses them, run one steps value at a time." >&2
    ;;
5c)
    for m in clip vqascore; do
        sub "sweep_$m" 24:00:00 64G -- -m experiments.fp_score --metric "$m" --subset sweep \
            --cfgs $SWEEP_CFGS --steps 50 --seeds $SWEEP_SEEDS --root "$ROOT" >/dev/null
        sub "rq6_$m" 24:00:00 64G -- -m experiments.fp_score --metric "$m" --subset sweep \
            --cfgs $RQ6_CFGS --steps $RQ6_STEPS --seeds 42 --root "$ROOT" >/dev/null
    done
    sub fid 12:00:00 64G -- -m experiments.fp_fid --root "$ROOT" >/dev/null
    # RQ1 conditioning-structure analysis on the 600 prompts, all four pipelines
    # (reads the rewrite + PoE caches filled in wave 1; no image generation).
    # output_dir is redirected so the T2I-CompBench RQ1 results are not overwritten:
    # results land in outputs/fp_rq1/sdxl/rq1/.
    sub rq1 02:00:00 16G -- experiments/run_experiment.py --rq 1 --no-wandb \
        --config "$POE4" "eval_prompt_sets.rq1=['fp_all']" "output_dir=outputs/fp_rq1" >/dev/null
    ;;
6)
    js=$(sub stats 04:00:00 16G -- -m experiments.fp_stats --root "$ROOT")
    sub plots 01:00:00 16G "$(after "$js")" -- -m evaluation.fp_plots --root "$ROOT" >/dev/null
    for s in all compositional coco; do
        sub "grid_$s" 01:00:00 16G -- -m evaluation.fp_grid --subset "$s" --root "$ROOT" >/dev/null
    done
    ;;
*) echo "Unknown wave $WAVE"; exit 1 ;;
esac
echo "Wave $WAVE submitted. Monitor: squeue -u \$USER ; tail -f logs/slurm/fp_*.out"
