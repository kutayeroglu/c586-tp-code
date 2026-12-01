#!/bin/bash
#SBATCH --job-name=hammer-sgs
#SBATCH --qos=acc_debug
#SBATCH --account=etur166
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j_hammer-sgs.out
#SBATCH --error=%j_hammer-sgs.err

# HAMMER-SGS pipeline on MareNostrum5: YOLOv8-seg FG/BG crops, then BLIP + MiniLM semantic check.
# Submit it by running it (not with sbatch) from anywhere on a login node:
#   bash <path to>/HAMMER-sgs/slurm_scripts/mn5/sgs.sh [extra sbatch options, e.g. --qos=acc_ehpc]
# Settings are passed as environment variables:
#   STAGE=crops    bash .../sgs.sh         # YOLOv8-seg crops only (uses the GPU)
#   STAGE=semantic bash .../sgs.sh         # BLIP + MiniLM only (CPU by default), needs the crops tar of that split
#   SPLIT=train    bash .../sgs.sh         # train (3500) | val (750, default) | test (750) | all (5000)
#   SPLIT=all      bash .../sgs.sh --qos=acc_ehpc   # the paper's setup: whole DGM4plus in one run
# SPLIT=all matches the SGS paper's "Extended DGM4" evaluation (N=4632): the three splits are merged
# (train, val, test order) into one JSON and one crops folder. Crops are named by id, and 368 ids are
# shared by two images, so the second image of each is skipped as upstream does: 5000 - 368 = 4632.
#   SPLIT=dgm4_pool     STAGE=crops CROPS_ARGS="--save_masks" bash .../sgs.sh   # DGM4 pristine candidate pool
#   SPLIT=dgm4_pristine bash .../sgs.sh                                         # DGM4 pristine negatives
# The DGM4 sets come from datasets/<split>.tar, laid out as <split>/<split>.json + <split>/images/
# (built by scripts/build_dgm4_pristine.py; see PLAN.md, "Negatives").
#   SEMANTIC_ARGS="--max_images 200" bash .../sgs.sh   # quick smoke test
#   CROPS_ARGS="--conf 0.3" bash .../sgs.sh            # extra options for make_fg_bg_crops_yolo.py
# SEMANTIC_ARGS and CROPS_ARGS are split on spaces; pass captioner prompts (which contain spaces) as
#   FG_PROMPT="Question: ... Answer:" BG_PROMPT="..." bash .../sgs.sh
# Crops:   /gpfs/projects/etur166/boga222803/hammer-sgs/crops/<split>.tar (fg/, bg/, and masks/ with --save_masks)
#          One tar per split instead of ~18.5k small files on GPFS. The crops stage writes the crops to
#          $TMPDIR and replaces the tar; STAGE=semantic unpacks the tar into $TMPDIR.
#          CROPS_SAVE=0 (with STAGE=all) skips the tar: the crops live only in $TMPDIR for this job, e.g. for
#          captioning the DGM4 pool, where only the caption CSV is needed.
# Results: /gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/
#          semantic_blip_<split>.csv and scores_<split>.txt (scripts/score_sgs.py, also printed in the log)
# Logs:    /gpfs/scratch/etur166/boga222803/hammer-sgs/logs/<jobid>_hammer-sgs.{out,err}

set -e

SCRATCH_BASE="/gpfs/scratch/etur166/boga222803/hammer-sgs"
LOG_DIR="$SCRATCH_BASE/logs"

# -- Submission (login node): --chdir must exist before the job starts --
if [ -z "$SLURM_JOB_ID" ]; then
    SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
    mkdir -p "$LOG_DIR"
    exec sbatch --chdir="$LOG_DIR" --export=ALL,SRC_DIR="$SRC_DIR" "$@" "$0"
fi

# -- Job (compute node) --
if [ -z "$SRC_DIR" ] || [ ! -f "$SRC_DIR/scripts/make_fg_bg_crops_yolo.py" ]; then
    echo "SRC_DIR not set or has no scripts/make_fg_bg_crops_yolo.py; submit with 'bash slurm_scripts/mn5/sgs.sh', not sbatch" >&2
    exit 1
fi

STAGE="${STAGE:-all}"   # crops | semantic | all
if [ "${CROPS_SAVE:-1}" = "0" ] && [ "$STAGE" != "all" ]; then
    echo "ERROR: CROPS_SAVE=0 needs STAGE=all (the crops would be lost before any stage used them)" >&2; exit 1
fi
SPLIT="${SPLIT:-val}"   # train | val | test | all | dgm4_pool | dgm4_pristine

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# -- Paths --
PROJECTS_BASE="/gpfs/projects/etur166/boga222803"
SIF_IMAGE="$PROJECTS_BASE/hammer-sgs.sif"
DATASET_TAR="$PROJECTS_BASE/datasets/dgm4plus.tar"   # top-level folders: train/ val/ test/
YOLO_WEIGHTS="$PROJECTS_BASE/models/yolov8s-seg.pt"
HF_CACHE="$PROJECTS_BASE/hf_cache"                    # BLIP and MiniLM, see CLAUDE.md
CROPS_TAR="$PROJECTS_BASE/hammer-sgs/crops/$SPLIT.tar"   # one per split: crops are named by id
CROPS_DIR="$TMPDIR/crops/$SPLIT"                          # the crops while the job runs
OUT_DIR="$PROJECTS_BASE/hammer-sgs/results/$SLURM_JOB_ID"
RUN_DIR="$SCRATCH_BASE/$SLURM_JOB_ID"
DATA_ROOT="$TMPDIR/dgm4plus"

# Layout: <split>/<split>.json (test: test_public.json) with bare file names under <split>/images/
SPLIT_JSONS=("$DATA_ROOT/train/train.json" "$DATA_ROOT/val/val.json" "$DATA_ROOT/test/test_public.json")
IMG_ROOT="$DATA_ROOT/$SPLIT/images"
case "$SPLIT" in
    train|val) DATA_JSON="$DATA_ROOT/$SPLIT/$SPLIT.json" ;;
    test)      DATA_JSON="$DATA_ROOT/test/test_public.json" ;;
    all)       DATA_JSON="$DATA_ROOT/all/all.json" ;;   # built below from SPLIT_JSONS, in that order
    dgm4_pool|dgm4_pristine)
        # DGM4 sets: datasets/<split>.tar holds <split>/<split>.json and <split>/images/
        DATASET_TAR="$PROJECTS_BASE/datasets/$SPLIT.tar"
        DATA_ROOT="$TMPDIR"
        DATA_JSON="$DATA_ROOT/$SPLIT/$SPLIT.json"
        IMG_ROOT="$DATA_ROOT/$SPLIT/images" ;;
    *) echo "ERROR: unknown SPLIT '$SPLIT' (expected train, val, test, all, dgm4_pool or dgm4_pristine)" >&2; exit 1 ;;
esac

echo "--- Job $SLURM_JOB_ID on $(hostname), GPU(s): $CUDA_VISIBLE_DEVICES (stage: $STAGE, split: $SPLIT) ---"
echo "Source: $SRC_DIR"
echo "Run dir: $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

# -- Run folder on scratch; only the code the job runs --
mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"
cd "$RUN_DIR"

# -- Container execution; nodes have no internet, so models come from project storage --
module purge
module load singularity/4.1.5
run() {
    singularity exec --nv --bind /gpfs --bind "$TMPDIR" \
        --env HF_HOME="$HF_CACHE" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
        --env YOLO_OFFLINE=1 --env YOLO_CONFIG_DIR="$RUN_DIR/.ultralytics" \
        "$SIF_IMAGE" "$@"
}

run python -c "import torch; print(f'torch {torch.__version__}, cuda available: {torch.cuda.is_available()}')"

# -- Data: extract to local SSD (only needed for the crops stage) --
if [ "$STAGE" = "crops" ] || [ "$STAGE" = "all" ]; then
    mkdir -p "$DATA_ROOT"
    tar -xf "$DATASET_TAR" -C "$DATA_ROOT"
    if [ "$SPLIT" = "all" ]; then
        # One image folder (file names are unique across splits) and one JSON, like upstream's metadata.json
        mkdir -p "$IMG_ROOT"
        for s in train val test; do
            find "$DATA_ROOT/$s/images" -type f -exec mv -n -t "$IMG_ROOT" {} +
        done
        run python -c '
import json, sys
out, recs = sys.argv[1], []
for p in sys.argv[2:]:
    recs += json.load(open(p))
json.dump(recs, open(out, "w"))
print(f"Merged {len(recs)} records from {len(sys.argv) - 2} JSON files into {out}")
' "$DATA_JSON" "${SPLIT_JSONS[@]}"
    fi
    echo "Extracted $(ls "$IMG_ROOT" | wc -l) images to $IMG_ROOT"
fi

# Split an args string by spaces and append it to the named array
append_args() {
    local -n arr=$1
    if [ -n "${2:-}" ]; then
        read -ra EXTRA_ARRAY <<< "$2"
        arr+=("${EXTRA_ARRAY[@]}")
    fi
}

if [ "$STAGE" = "crops" ] || [ "$STAGE" = "all" ]; then
    echo "--- Stage 1: FG/BG crops (YOLOv8-seg) ---"
    # Always start from an empty crops folder, so every run keeps the same image for each shared id
    # (the first one in the JSON; the script skips ids whose crops exist). Without this, crops left by
    # an earlier run would be reused, and --overwrite would keep the last image of each shared id instead.
    # Crops take ~2 minutes for all 5000 images, so resuming a timed-out crops job isn't needed.
    rm -rf "${CROPS_DIR:?}"
    mkdir -p "$CROPS_DIR"
    CROPS_CMD=(
        --data "$DATA_JSON"
        --img_root "$IMG_ROOT"
        --out_dir "$CROPS_DIR"
        --model "$YOLO_WEIGHTS"
        --imgsz 896
    )
    append_args CROPS_CMD "${CROPS_ARGS:-}"
    run python scripts/make_fg_bg_crops_yolo.py "${CROPS_CMD[@]}"

    if [ "${CROPS_SAVE:-1}" = "0" ]; then
        echo "CROPS_SAVE=0: crops kept in $CROPS_DIR for this job only, no tar written"
    else
        # Keep the crops as one tar (written next to it, then renamed, so a failed job leaves the old tar intact)
        PARTS=(fg bg)
        if [ -d "$CROPS_DIR/masks" ]; then PARTS+=(masks); fi
        mkdir -p "$(dirname "$CROPS_TAR")"
        tar --sort=name -cf "$CROPS_TAR.tmp" -C "$CROPS_DIR" "${PARTS[@]}"
        mv "$CROPS_TAR.tmp" "$CROPS_TAR"
        echo "Crops saved to $CROPS_TAR ($(tar -tf "$CROPS_TAR" | grep -vc '/$') files)"
    fi
fi

if [ "$STAGE" = "semantic" ] || [ "$STAGE" = "all" ]; then
    echo "--- Stage 2: semantic FG-BG check (BLIP + MiniLM) ---"
    if [ ! -d "$CROPS_DIR/fg" ]; then   # STAGE=semantic: crops come from the tar
        [ -f "$CROPS_TAR" ] || { echo "ERROR: no crops for SPLIT=$SPLIT ($CROPS_TAR); run STAGE=crops first" >&2; exit 1; }
        mkdir -p "$CROPS_DIR"
        tar -xf "$CROPS_TAR" -C "$CROPS_DIR"
        echo "Extracted $(ls "$CROPS_DIR/fg" | wc -l) crop pairs from $CROPS_TAR"
    fi
    # Note: the CSV is only written at the end, so a timeout loses all progress of this stage
    SEMANTIC_CMD=(
        --fg_dir "$CROPS_DIR/fg"
        --bg_dir "$CROPS_DIR/bg"
        --out_csv "results/semantic_blip_${SPLIT}.csv"
        --threshold 0.55
    )
    append_args SEMANTIC_CMD "${SEMANTIC_ARGS:-}"
    if [ -n "${FG_PROMPT:-}" ]; then SEMANTIC_CMD+=(--fg_prompt "$FG_PROMPT"); fi
    if [ -n "${BG_PROMPT:-}" ]; then SEMANTIC_CMD+=(--bg_prompt "$BG_PROMPT"); fi
    run python scripts/semantic_fg_bg_blip.py "${SEMANTIC_CMD[@]}"

    echo "--- Scores (paper's Table 1 format) ---"
    run python scripts/score_sgs.py "results/semantic_blip_${SPLIT}.csv" --out "results/scores_${SPLIT}.txt"

    # -- Keep results in project storage (scratch is purged) --
    mkdir -p "$OUT_DIR"
    cp -r results/. "$OUT_DIR/"
    echo "--- Results copied to $OUT_DIR ---"
fi

# -- Remove the run folder; only reached on success, failed runs keep it for debugging --
cd "$SCRATCH_BASE"
rm -rf "$RUN_DIR"
echo "--- Job finished; removed $RUN_DIR ---"
