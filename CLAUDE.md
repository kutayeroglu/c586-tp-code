# Information about the HPC server

I am working on a remote HPC server called MareNostrum5.

To access the server I use `ssh mn5`.
For data transfer tasks I need to use another node: `mn5_data_transfer1`.
Nodes don't have internet access.

The project code is `etur166` (use it for `--account` and for `/gpfs/projects/...` and `/gpfs/scratch/...` paths).

## Paths
The DGM4plus dataset is stored as one tar file at `/gpfs/projects/etur166/boga222803/datasets/dgm4plus.tar` (train 3500, val 750, test 750 images; see "Large files" below).

Datasets must always be extracted to `$TMPDIR` inside the job, never next to the source code:
```bash
mkdir -p "$TMPDIR/dgm4plus"
tar -xf /gpfs/projects/etur166/boga222803/datasets/dgm4plus.tar -C "$TMPDIR/dgm4plus"
```

The repo is cloned at `/gpfs/home/boga/boga222803/c586-tp-code`, so this project is at `/gpfs/home/boga/boga222803/c586-tp-code/HAMMER-sgs`.
This is storage only: never execute jobs there or use it as a job's working directory (see "Where jobs run").

### Getting the source code onto MN5
MN5 can't reach GitHub, so the repo is cloned locally into an `sshfs` mount of the MN5 home directory (git runs locally, the files land on MN5):
```bash
mkdir -p ~/mn5_mount/home
sshfs -o workaround=rename boga222803@transfer1.bsc.es:/gpfs/home/boga/boga222803/ ~/mn5_mount/home
git clone git@github.com:kutayeroglu/c586-tp-code.git ~/mn5_mount/home/c586-tp-code   # first time
git -C ~/mn5_mount/home/c586-tp-code pull                                               # later updates
fusermount -u ~/mn5_mount/home                                                          # unmount when done
```
Only the source goes through git; large files are uploaded separately with `rsync -a --partial` through `mn5_data_transfer1` (see "Large files" below).
Server rules require all large files (weights, images, datasets) to stay in `/gpfs/projects/etur166/boga222803`, never in the source code directory.

Large files in `/gpfs/projects/etur166/boga222803`:
```
├── hammer-sgs.sif              # Apptainer image (see "Running the container")
├── hammer-sgs-nlp.sif          # hammer-sgs.sif + spaCy 3.8.18 + en_core_web_sm 3.8.0, for the noun analysis
│                               #   (HAMMER-sgs/containers/hammer-sgs-nlp.def); sha256 9f18ceb3…4505
├── datasets/dgm4plus.tar       # DGM4plus: train/ val/ test/, each <split>.json (test: test_public.json) + images/
├── datasets/dgm4_origin.tar    # DGM4 pristine images + all metadata: DGM4/origin/<source>/<dir>/<n>.jpg, DGM4/metadata/{train,val,test}.json
│                               #   (image paths in the metadata resolve when extracted to the same folder); 4.5 GB, sha256 fbc10129…bd8e
├── datasets/dgm4_pool.tar      # DGM4 pristine candidate pool: dgm4_pool/dgm4_pool.json + dgm4_pool/images/ (60,931 at 400x256,
│                               #   scripts/build_dgm4_pristine.py); 2.5 GB, sha256 21b50ae8…e7d1
├── datasets/dgm4_pristine.tar  # DGM4 pristine negatives: dgm4_pristine/dgm4_pristine.json + images/ (4632, sampled from the pool by
│                               #   scripts/sample_dgm4_pristine.py to match DGM4plus's person mix); 192 MB, sha256 181a5d52…18f9
├── models/yolov8s-seg.pt       # YOLOv8-seg weights for the crops stage
├── hf_cache/hub/               # HF cache (HF_HOME): Salesforce/blip-image-captioning-base, sentence-transformers/all-MiniLM-L6-v2,
│                               #   Salesforce/blip2-flan-t5-xl (revision 0eb0d3b, safetensors only)
└── hammer-sgs/                 # job outputs: crops/<split>.tar (fg/ bg/, masks/ with --save_masks), results/<jobid>/
```
They were staged locally and uploaded through the transfer node:
```bash
tar -cf dgm4plus.tar -C ~/datasets/dgm4_plus train val test   # one file instead of ~5000 on GPFS
# DGM4: public on Hugging Face (rshaojimmy/DGM4, revision 9efd3f1); only origin/*.zip and metadata/*.json are downloaded
# (manipulation/*.zip isn't needed). The zips are unpacked and repacked as one tar under DGM4/, local copy in ~/datasets/dgm4:
tar -cf dgm4_origin.tar DGM4   # DGM4/origin/... + DGM4/metadata/*.json
mkdir -p hf_cache/hub && cp -a ~/.cache/huggingface/hub/models--Salesforce--blip-image-captioning-base \
    ~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2 hf_cache/hub/   # relative symlinks survive
# yolov8s-seg.pt: downloaded with ultralytics' attempt_download_asset('yolov8s-seg.pt') inside the image
# Newer HF downloads (e.g. blip2-flan-t5-xl) keep large files in a shared store, hub/blobs/<xx>/<sha>, outside the
# model folder; plain rsync -a/cp -a then copies dangling links. Upload such a model folder with --copy-unsafe-links
# and a trailing slash on both paths, so the model folder is the transfer root and links leaving it count as unsafe
# (without the slash the root is hub/, the shared store is inside it, and the links are copied as links):
M=models--Salesforce--blip2-flan-t5-xl
rsync -a --copy-unsafe-links --partial ~/.cache/huggingface/hub/$M/ \
    mn5_data_transfer1:/gpfs/projects/etur166/boga222803/hf_cache/hub/$M/
rsync -a --partial <file or folder> mn5_data_transfer1:/gpfs/projects/etur166/boga222803/<target>/
```
Keep datasets as a single archive on GPFS (many small files are slow there) and extract them to `$TMPDIR` in the job.

## Where jobs run
The server maintainers recommend: "Executing your jobs in your group's /gpfs/projects or /gpfs/scratch directories is recommended."
So jobs run in `/gpfs/scratch/etur166/boga222803/`, never in `/gpfs/home`: both the job's working directory (`--chdir`, where the SLURM `.out`/`.err` logs go) and the folder the code runs in are on scratch.
`/gpfs/scratch/etur166/` is shared with the group; keep everything under `boga222803/`. Scripts create the folders they need with `mkdir -p`; don't leave folder creation as a manual step.

Each job copies only the code it needs from home into its own run folder on scratch and runs there:
```bash
RUN_DIR=/gpfs/scratch/etur166/boga222803/hammer-sgs/$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
rsync -a "$SRC_DIR/scripts" "$RUN_DIR/"   # SRC_DIR = the HAMMER-sgs/ source folder on home
cd "$RUN_DIR"
```
After the job, copy the results to `/gpfs/projects/etur166/boga222803/hammer-sgs/results/$SLURM_JOB_ID/` so they are kept, then delete the run folder. A failed job keeps its run folder for debugging.

The code gets its models by absolute paths and env vars, all on `/gpfs/projects` (so `/gpfs` must be visible inside the container, `--bind /gpfs`, see below):
- YOLO: `--model /gpfs/projects/etur166/boga222803/models/yolov8s-seg.pt`, with `YOLO_CONFIG_DIR` pointing into the run folder for Ultralytics' settings file.
- BLIP and MiniLM: `HF_HOME=/gpfs/projects/etur166/boga222803/hf_cache`.

## Running the container
MN5 has SingularityCE, not Apptainer. Load it in the job:
```bash
module purge
module load singularity/4.1.5
```
`singularity exec --nv` works on compute nodes but fails on the login node (session directory permission error), so test containers inside a job.

The image is `/gpfs/projects/etur166/boga222803/hammer-sgs.sif`. MN5 has no internet, so it is built locally with Apptainer 1.5.3 from the local Docker image `hammer-sgs:latest` (built from `HAMMER-sgs/Dockerfile`, the same Dockerfile CI pushes to `ghcr.io/kutayeroglu/hammer-sgs`), without downloading anything, then uploaded through the transfer node:
```bash
apptainer build ~/containers/hammer-sgs.sif docker-daemon://hammer-sgs:latest
rsync -a --partial ~/containers/hammer-sgs.sif mn5_data_transfer1:/gpfs/projects/etur166/boga222803/hammer-sgs.sif
```
If the local Docker image is missing, `docker pull ghcr.io/kutayeroglu/hammer-sgs:latest` first (the ~3.7 GB torch layer is slow to pull on the home network), or rebuild it from the Dockerfile.
Current image: torch 2.14.1+cu126, transformers 5.21.0, ultralytics 8.4.190 (Python 3.11).
torch 2.14 in this image routes some GPU ops to Triton kernels even outside `torch.compile`, and Triton needs a C compiler, which the image doesn't have ("Failed to find C compiler"). Set `TORCH_DISABLE_NATIVE_JIT=1` (before importing torch) for GPU work; `semantic_fg_bg_blip.py` does this itself. YOLO crops aren't affected.
For small additions, prefer layering on top of an existing verified image (`Bootstrap: localimage`) over a full rebuild: a full rebuild re-resolves every unpinned package and could change results.

Run the pipeline from the run folder, offline, with the dataset in `$TMPDIR` (see `slurm_scripts/mn5/sgs.sh` for the full commands):
```bash
singularity exec --nv --bind /gpfs --bind "$TMPDIR" \
  --env HF_HOME=/gpfs/projects/etur166/boga222803/hf_cache --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env YOLO_OFFLINE=1 --env YOLO_CONFIG_DIR="$RUN_DIR/.ultralytics" \
  /gpfs/projects/etur166/boga222803/hammer-sgs.sif python scripts/make_fg_bg_crops_yolo.py ...
```

## GPU selection
Don't hardcode GPU IDs. SLURM sets `CUDA_VISIBLE_DEVICES` for the job; use it.

# Preparing SLURM scripts
The SLURM script for this project is `HAMMER-sgs/slurm_scripts/mn5/sgs.sh` (adapted from the bounhpc one, `slurm_scripts/bounhpc/sgs.sh`); start from it for new jobs.
It is submitted by running it (not with `sbatch`) from anywhere on a login node. It creates the scratch folders, then submits itself with `--chdir` on scratch and passes extra args to `sbatch`:
```bash
bash /gpfs/home/boga/boga222803/c586-tp-code/HAMMER-sgs/slurm_scripts/mn5/sgs.sh                  # debug run (acc_debug)
bash /gpfs/home/boga/boga222803/c586-tp-code/HAMMER-sgs/slurm_scripts/mn5/sgs.sh --qos=acc_ehpc   # full run
STAGE=crops SPLIT=train bash .../sgs.sh   # STAGE: crops | semantic | all; SPLIT: train | val | test | all
```
Use `SPLIT=all` when comparing with the SGS paper. It merges train, val and test (in that order) into one JSON and one crops folder, and should report `OK:4632 Skipped:368` (368 ids are shared by two images; see `HAMMER-sgs/RESULTS.md`).

Run results, the comparison with the paper, and findings about the dataset are in `HAMMER-sgs/RESULTS.md`. Add new runs there, not here.
The planned degradation experiments (blur, noise and warp on FG, BG or both, with BLIP-base vs BLIP2 captioners) are described in `HAMMER-sgs/PLAN.md`. Follow it when implementing them, and update it when decisions change.

`--chdir` must exist before the job starts, so it can't be created inside the job.
Compute nodes are offline, so the job runs with `HF_HUB_OFFLINE=1` and `YOLO_OFFLINE=1`, reading models from project storage.

Logs: `/gpfs/scratch/etur166/boga222803/hammer-sgs/logs/<jobid>_hammer-sgs.{out,err}`.
Crops: one tar per split, `/gpfs/projects/etur166/boga222803/hammer-sgs/crops/<split>.tar` (`fg/`, `bg/`, and `masks/` when made with `--save_masks`), not folders: each set is ~18.5k small files, which GPFS handles badly. The crops stage writes the crops to `$TMPDIR`, starting from an empty folder so each run keeps the same image for each shared id (the first in the JSON), and replaces the tar; `STAGE=semantic` unpacks the tar into `$TMPDIR`. Don't pass `--overwrite` in `CROPS_ARGS`: it would keep the last image of each shared id instead.
Make crops (and masks, `CROPS_ARGS="--save_masks"`) on MN5 only: reruns on its H100s give byte-identical crops, while a laptop GPU gave different masks for most images (see `HAMMER-sgs/RESULTS.md`).
Results: `/gpfs/projects/etur166/boga222803/hammer-sgs/results/<jobid>/semantic_blip_<split>.csv`.
Each job scores the CSV with `HAMMER-sgs/scripts/score_sgs.py` in the paper's Table 1 format and saves it as `scores_<split>.txt` in the same folder (also printed in the `.out` log). The upstream repo has no scoring code; the script follows the paper's one-class definitions (every sample is inconsistent, so Acc = fraction labelled Mismatch and F1 = 2·Acc/(1+Acc)). `--threshold` recomputes the labels at another τ from the CSV's `sts01` column.

## QoS
- Debug and test jobs: `--qos=acc_debug`. Only one job per user can be queued or running on it at a time; a second `sbatch` fails with `QOSMaxSubmitJobPerUserLimit`, so submit the next job only after the previous one ends.
- Full runs: `--qos=acc_ehpc`.

Don't use `--chdir=.` in new scripts: it would run the job wherever it was submitted from.
