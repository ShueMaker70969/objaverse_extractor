# Lab Server Batch Scripts

Use this folder on the lab server for bandwidth-heavy acquisition and
extraction. The local machine should handle DINO scoring, manual review, DINO
training, and generator training.

## Files

```text
prepare_lab_10k_batch.py
  Creates a fixed Stage 1 request JSONL for one 10k batch.
  For the first new batch, exclude only the old gold 10k selected UIDs.

stage1_pull_extract_objaverse.py
  Downloads GLBs into a batch-local Objaverse cache and extracts texture /
  normal / UV-mask image pairs. Writes `processed_uids.jsonl` after each UID
  record so interrupted extraction can resume.

finalize_lab_batch.py
  Verifies extracted images, writes per-UID status, writes checksums, and can
  optionally delete copied GLBs after verification.

summarize_pair_manifest.py
  Prints extraction coverage stats from pair_manifest.jsonl.

pair_quality_common.py
  Shared helper code used by the scripts above.
```

## Required Inputs

Bundled immutable Stage 0 candidate source:

```text
essential_scripts/lab_server/stage0_reference/broad_candidate_uid.jsonl
```

`prepare_lab_10k_batch.py` uses this file by default, so `--candidate-jsonl`
can be omitted unless you deliberately want to use another Stage 0 source.

Old gold 10k exclusion source:

```text
essential_scripts/lab_server/gold10k_reference/selected_uids.txt
```

Use the old gold `selected_uids.txt` when possible, not the compact v1
`GoldData` manifest, because compact gold data contains only retained extracted
pairs and may not include every originally selected gold UID.

## First New 10k Batch

From the project root on the lab server:

```bash
cd /path/to/NormalMapResearch
export V1_ROOT=/path/to/NormalMapResearch/Versions/v1
export BATCH_ID=batch_0001_lab10k_YYYYMMDD
export BATCH_DIR=$V1_ROOT/batches/$BATCH_ID
```

Prepare the fixed request list:

```bash
python "$V1_ROOT/essential_scripts/lab_server/prepare_lab_10k_batch.py" \
  --batch-dir "$BATCH_DIR" \
  --exclude-uids "$V1_ROOT/essential_scripts/lab_server/gold10k_reference/selected_uids.txt" \
  --sample-size 10000 \
  --seed 1001 \
  --uid-download-workers 4 \
  --download-processes 1 \
  --extract-processes 16 \
  --asset-batch-size 200
```

By default, `prepare_lab_10k_batch.py` also scans existing sibling batch
directories under `dirname("$BATCH_DIR")` and excludes UIDs found in:

```text
<previous_batch>/source/requested_uids.txt
<previous_batch>/processed_uids.jsonl
<previous_batch>/pair_manifest.jsonl
```

This keeps later batches from reusing previously assigned or processed UIDs
without manually listing every old batch. Use `--existing-batches-dir` to scan a
different batch root, or `--no-auto-exclude-existing-batches` to disable this.

Run Stage 1 using the generated command:

```bash
bash "$BATCH_DIR/source/run_stage1_download_extract.sh"
```

The generated command passes `--asset-batch-size 200`,
`--objaverse-cache-dir "$BATCH_DIR/objaverse_cache"`, and keeps
`--download-processes 1`. This avoids writing GLBs into the default Objaverse
user cache. Stage 1 extracts directly from the batch-local scratch cache and
deletes each cached GLB after that UID is extracted and recorded in
`processed_uids.jsonl`.

Summarize:

```bash
python "$V1_ROOT/essential_scripts/lab_server/summarize_pair_manifest.py" \
  --manifest "$BATCH_DIR/pair_manifest.jsonl" \
  --output-json "$BATCH_DIR/source/pair_manifest_summary.json"
```

Finalize and checksum:

```bash
python "$V1_ROOT/essential_scripts/lab_server/finalize_lab_batch.py" \
  --batch-dir "$BATCH_DIR" \
  --workspace /path/to/NormalMapResearch
```

Optionally delete copied GLBs after verification:

```bash
python "$V1_ROOT/essential_scripts/lab_server/finalize_lab_batch.py" \
  --batch-dir "$BATCH_DIR" \
  --workspace /path/to/NormalMapResearch \
  --delete-assets \
  --confirm-delete-assets DELETE_ASSETS
```

## Transfer To Local

Transfer these files/directories:

```text
README.md
pair_manifest.jsonl
summary.json
selected_metadata.jsonl
selected_uids.txt
downloaded_assets.json
failed_downloads.json
asset_copy_delete_errors.json
processed_uids.jsonl
checksums.sha256
source/
extracted/
```

The `assets/` directory is not used by the generated command. The extracted
images are the durable data; downloaded 3D assets in `objaverse_cache/` are
temporary unless needed for debugging.

## Later Batches

For later batches, pass additional `--exclude-uids` files for previous batch
`source/requested_uids.txt` files only if they are outside the automatically
scanned batch root. Sibling batches are excluded automatically:

```bash
python "$V1_ROOT/essential_scripts/lab_server/prepare_lab_10k_batch.py" \
  --batch-dir "$V1_ROOT/batches/batch_0002_lab10k_YYYYMMDD" \
  --exclude-uids "$V1_ROOT/essential_scripts/lab_server/gold10k_reference/selected_uids.txt" \
  --sample-size 10000 \
  --seed 1002 \
  --uid-download-workers 4 \
  --download-processes 1 \
  --extract-processes 16 \
  --asset-batch-size 200
```

For the current first-new-batch goal, manually exclude only the old gold 10k.
