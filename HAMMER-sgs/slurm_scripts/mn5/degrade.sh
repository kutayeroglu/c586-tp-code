#!/bin/bash
#SBATCH --job-name=hammer-degrade
#SBATCH --qos=acc_debug
#SBATCH --account=etur166
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j_hammer-degrade.out
#SBATCH --error=%j_hammer-degrade.err

# Degradation grid for one captioner on MareNostrum5 (see PLAN.md, "Degradations" and "Captioners").
# Submit it by running it (not with sbatch) from anywhere on a login node:
#   CAPTIONER=C0 bash <path to>/HAMMER-sgs/slurm_scripts/mn5/degrade.sh [extra sbatch options]
# Settings (environment variables):
#   CAPTIONER  C0 | C1 | C2 | C2f | C2b | C2fp | C2fs (required; presets below, as in PLAN.md)
#   DATASETS   crop sets to run, default "all dgm4_pristine" (DGM4plus positives, DGM4 pristine negatives)
#   DEGS       degradation x level sets, default all 9: "blur1 blur2 blur3 noise1 noise2 noise3 warp1 warp2 warp3";
#              "none" = clean crops only
#   IDS_TAG    optional: only the ids in hammer-sgs/ids/<dataset>_<IDS_TAG>.txt (e.g. the pilot sample)
# For each dataset, the job:
#   1. unpacks crops/<dataset>.tar (clean crops + masks) into $TMPDIR;
#   2. makes each degraded set (FG and BG degraded inside their masks) in $TMPDIR with degrade_crops.py,
#      in parallel; degraded crops are never stored (PLAN.md: "Degraded crops live only in $TMPDIR");
#   3. scores 1 + 9 x 3 conditions with semantic_fg_bg_blip.py: clean, and for each set FG only, BG only
#      and both. Each crop set is captioned once (caption caches); the other conditions reuse them.
# Results: /gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/
#   manifest.json                     captioner settings, datasets, conditions, git commit, ids
#   <dataset>/<condition>.csv (+.json) one CSV per condition, semantic_fg_bg_blip.py's columns;
#                                     condition = clean | <deg><level>_<fg|bg|both>, e.g. blur2_fg
#   <dataset>/degraded_sha256.txt     one sha256 per degraded crop (<set>/<side>/<id>.png), for checking reruns
#   captions/<dataset>/<set>_<side>.csv (+.json) the caption caches (set = clean | blur2 | ...)
# Logs:    /gpfs/scratch/etur166/boga222803/hammer-sgs/logs/<jobid>_hammer-degrade.{out,err}

set -e

SCRATCH_BASE="/gpfs/scratch/etur166/boga222803/hammer-sgs"
LOG_DIR="$SCRATCH_BASE/logs"

# -- Submission (login node): --chdir must exist before the job starts --
if [ -z "$SLURM_JOB_ID" ]; then
    SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
    GIT_COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
    if [ -n "$(git -C "$SRC_DIR" status --porcelain 2>/dev/null)" ]; then GIT_COMMIT="$GIT_COMMIT-dirty"; fi
    mkdir -p "$LOG_DIR"
    exec sbatch --chdir="$LOG_DIR" --export=ALL,SRC_DIR="$SRC_DIR",GIT_COMMIT="$GIT_COMMIT" "$@" "$0"
fi

# -- Job (compute node) --
if [ -z "$SRC_DIR" ] || [ ! -f "$SRC_DIR/scripts/degrade_crops.py" ]; then
    echo "SRC_DIR not set or has no scripts/degrade_crops.py; submit with 'bash slurm_scripts/mn5/degrade.sh', not sbatch" >&2
    exit 1
fi

DATASETS="${DATASETS:-all dgm4_pristine}"
DEGS="${DEGS:-blur1 blur2 blur3 noise1 noise2 noise3 warp1 warp2 warp3}"
if [ "$DEGS" = none ]; then DEGS=""; fi
IDS_TAG="${IDS_TAG:-}"

# -- Captioner presets (PLAN.md, "Captioners"); BLIP-base on GPU batch 32 = CPU results (RESULTS.md) --
BLIP2="Salesforce/blip2-flan-t5-xl"
NOQ="Do not mention image quality, blur, noise or distortion."
FG_PROMPT=""; BG_PROMPT=""
case "${CAPTIONER:-}" in
    C0)  CAP_ARGS=(--caption_model Salesforce/blip-image-captioning-base --caption_dtype fp32) ;;
    C1)  CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16) ;;
    C2)  CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16)
         FG_PROMPT="Question: Describe the person or people in this image. $NOQ Answer:"
         BG_PROMPT="Question: Describe the place in this image. $NOQ Answer:" ;;
    C2f) CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16 --min_new_tokens 8)
         FG_PROMPT="Question: Describe the person or people in this image in one full sentence. $NOQ Answer:"
         BG_PROMPT="Question: Describe the place in this image in one full sentence. $NOQ Answer:" ;;
    C2b) CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16)
         FG_PROMPT="Question: Describe what is in this image. $NOQ Answer:"
         BG_PROMPT="$FG_PROMPT" ;;
    # C2f with a BG instruction that keeps the masked person out of the BG caption (PLAN.md, item 17)
    C2fp) CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16 --min_new_tokens 8)
         FG_PROMPT="Question: Describe the person or people in this image in one full sentence. $NOQ Answer:"
         BG_PROMPT="Question: Describe the place in this image in one full sentence. Do not mention any people, figures or silhouettes. $NOQ Answer:" ;;
    C2fs) CAP_ARGS=(--caption_model "$BLIP2" --caption_dtype fp16 --min_new_tokens 8)
         FG_PROMPT="Question: Describe the person or people in this image in one full sentence. $NOQ Answer:"
         BG_PROMPT="Question: What kind of place is this, judging only from the surroundings? Answer in one full sentence. $NOQ Answer:" ;;
    *) echo "ERROR: set CAPTIONER to C0, C1, C2, C2f, C2b, C2fp or C2fs" >&2; exit 1 ;;
esac
CAP_ARGS+=(--caption_device cuda --batch_size 32 --max_new_tokens 16 --threshold 0.55)
if [ -n "$FG_PROMPT" ]; then CAP_ARGS+=(--fg_prompt "$FG_PROMPT" --bg_prompt "$BG_PROMPT"); fi

# -- Paths --
PROJECTS_BASE="/gpfs/projects/etur166/boga222803"
SIF_IMAGE="$PROJECTS_BASE/hammer-sgs.sif"
HF_CACHE="$PROJECTS_BASE/hf_cache"
CROPS_BASE="$PROJECTS_BASE/hammer-sgs/crops"     # <dataset>.tar
IDS_BASE="$PROJECTS_BASE/hammer-sgs/ids"          # <dataset>_<IDS_TAG>.txt
OUT_DIR="$PROJECTS_BASE/hammer-sgs/results/$SLURM_JOB_ID"
RUN_DIR="$SCRATCH_BASE/$SLURM_JOB_ID"

echo "--- Job $SLURM_JOB_ID on $(hostname), GPU(s): $CUDA_VISIBLE_DEVICES ---"
echo "Captioner: $CAPTIONER; datasets: $DATASETS; sets: $DEGS; ids: ${IDS_TAG:-all}; commit: $GIT_COMMIT"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# Check inputs before doing any work
for ds in $DATASETS; do
    [ -f "$CROPS_BASE/$ds.tar" ] || { echo "ERROR: no crops tar $CROPS_BASE/$ds.tar" >&2; exit 1; }
    if [ -n "$IDS_TAG" ]; then
        [ -f "$IDS_BASE/${ds}_$IDS_TAG.txt" ] || { echo "ERROR: no ids file $IDS_BASE/${ds}_$IDS_TAG.txt" >&2; exit 1; }
    fi
done

# -- Run folder on scratch; only the code the job runs --
mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"
cd "$RUN_DIR"
mkdir -p results

module purge
module load singularity/4.1.5
run() {
    singularity exec --nv --bind /gpfs --bind "$TMPDIR" \
        --env HF_HOME="$HF_CACHE" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
        "$SIF_IMAGE" "$@"
}

CONDITIONS=(clean)
for d in $DEGS; do CONDITIONS+=("${d}_fg" "${d}_bg" "${d}_both"); done

for ds in $DATASETS; do
    echo "=== Dataset $ds ==="
    CLEAN="$TMPDIR/crops/$ds"
    DEG_BASE="$TMPDIR/degraded/$ds"
    CACHE="results/captions/$ds"
    mkdir -p "$CLEAN" "$DEG_BASE" "$CACHE" "results/$ds"
    tar -xf "$CROPS_BASE/$ds.tar" -C "$CLEAN"
    echo "Extracted $(ls "$CLEAN/fg" | wc -l) clean crop pairs from $CROPS_BASE/$ds.tar"

    IDS_ARGS=()
    if [ -n "$IDS_TAG" ]; then IDS_ARGS=(--ids_file "$IDS_BASE/${ds}_$IDS_TAG.txt"); fi

    # Degraded sets, in parallel on CPU (each set: FG and BG, with its own seeds)
    pids=()
    for d in $DEGS; do
        deg="${d%[0-9]}"; lvl="${d##*[a-z]}"
        run python scripts/degrade_crops.py --crops_dir "$CLEAN" --out_dir "$DEG_BASE/$d" \
            --degradation "$deg" --level "$lvl" "${IDS_ARGS[@]}" > "results/$ds/degrade_$d.log" 2>&1 &
        pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || { echo "ERROR: degrade_crops.py failed, see results/$ds/degrade_*.log" >&2; exit 1; }; done
    if [ -n "$DEGS" ]; then cat results/"$ds"/degrade_*.log; fi
    # One sha256 per degraded crop (and warped mask), so a rerun can be checked byte for byte
    # (condition.json is left out: it holds this job's $TMPDIR path)
    (cd "$DEG_BASE" && find . -name '*.png' -type f | sort | xargs -r sha256sum) > "results/$ds/degraded_sha256.txt"
    echo "Checksums of $(wc -l < "results/$ds/degraded_sha256.txt") degraded files: results/$ds/degraded_sha256.txt"

    # Conditions. The order captions each crop set once: clean first, then "both" (degraded FG and BG),
    # after which FG-only and BG-only find all their captions in the caches.
    score() {  # condition fg_set bg_set
        local cond=$1 fgs=$2 bgs=$3 fgd bgd
        if [ "$fgs" = clean ]; then fgd="$CLEAN/fg"; else fgd="$DEG_BASE/$fgs/fg"; fi
        if [ "$bgs" = clean ]; then bgd="$CLEAN/bg"; else bgd="$DEG_BASE/$bgs/bg"; fi
        echo "--- $ds / $cond (FG: $fgs, BG: $bgs) ---"
        run python scripts/semantic_fg_bg_blip.py --fg_dir "$fgd" --bg_dir "$bgd" \
            --out_csv "results/$ds/$cond.csv" --fg_cache "$CACHE/${fgs}_fg.csv" --bg_cache "$CACHE/${bgs}_bg.csv" \
            --git_commit "$GIT_COMMIT" "${CAP_ARGS[@]}" "${IDS_ARGS[@]}"
    }
    score clean clean clean
    for d in $DEGS; do
        score "${d}_both" "$d" "$d"
        score "${d}_fg" "$d" clean
        score "${d}_bg" clean "$d"
    done
    rm -rf "$DEG_BASE" "$CLEAN"
done

# -- Manifest: what this job ran, for eval_degradation.py --
run python - "$CAPTIONER" "$GIT_COMMIT" "${IDS_TAG:-}" "$DATASETS" "${CONDITIONS[*]}" "${CAP_ARGS[@]}" <<'EOF'
import json, sys
captioner, commit, ids_tag, datasets, conditions, *cap_args = sys.argv[1:]
json.dump({"captioner": captioner, "git_commit": commit, "ids_tag": ids_tag or None,
           "datasets": datasets.split(), "conditions": conditions.split(), "caption_args": cap_args},
          open("results/manifest.json", "w"), indent=2)
EOF

mkdir -p "$OUT_DIR"
cp -r results/. "$OUT_DIR/"
echo "--- Results copied to $OUT_DIR ($(find "$OUT_DIR" -name '*.csv' | wc -l) CSVs) ---"

cd "$SCRATCH_BASE"
rm -rf "$RUN_DIR"
echo "--- Job finished; removed $RUN_DIR ---"
