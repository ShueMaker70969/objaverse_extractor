# Gold 10k Reference

This folder contains the old gold 10k UID selection used as the exclusion
source for the first new v1 lab-server batch.

Files:

```text
selected_uids.txt
  One UID per line. Use this with prepare_lab_10k_batch.py --exclude-uids.

selected_metadata.jsonl
  The matching Stage 0 metadata rows for the same 10k selected UIDs.
```

Use `selected_uids.txt` for exclusion because it contains all originally
selected gold assets, including assets that produced no extracted pairs.

Example:

```bash
python "$V1_ROOT/essential_scripts/lab_server/prepare_lab_10k_batch.py" \
  --candidate-jsonl "$V1_ROOT/source/stage0_score2/broad_candidate_uid.jsonl" \
  --batch-dir "$V1_ROOT/batches/batch_0001_lab10k_YYYYMMDD" \
  --exclude-uids "$V1_ROOT/essential_scripts/lab_server/gold10k_reference/selected_uids.txt" \
  --sample-size 10000 \
  --seed 1001
```

Source copied from:

```text
E:\Codex\objaverse_10000\stage1_objaversepp_10000\selected_uids.txt
E:\Codex\objaverse_10000\stage1_objaversepp_10000\selected_metadata.jsonl
```
