"""Prepare a v1 lab-server 10k download/extraction batch.

This script derives a fixed Stage 1 candidate JSONL from the immutable Stage 0
candidate source. For the first new v1 batch, pass only the old gold 10k UID
file as an exclusion source.

Typical use:

python prepare_lab_10k_batch.py \
  --batch-dir Versions/v1/batches/batch_0001_lab10k_YYYYMMDD \
  --exclude-uids /path/to/gold10k/selected_uids.txt \
  --sample-size 10000 \
  --seed 1001
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pair_quality_common import read_jsonl, write_jsonl


DEFAULT_REJECT_FLAGS = (
    "is_scene",
    "is_multi_object",
    "is_transparent",
    "is_single_color",
)
DEFAULT_STAGE0_REFERENCE = Path(__file__).resolve().parent / "stage0_reference" / "broad_candidate_uid.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a fixed v1 lab-server 10k batch.")
    parser.add_argument(
        "--candidate-jsonl",
        type=Path,
        default=None,
        help=(
            "Immutable Stage 0 quality>=2 candidate JSONL. "
            f"Default: bundled lab-server reference at {DEFAULT_STAGE0_REFERENCE}."
        ),
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        required=True,
        help="Output batch directory, e.g. Versions/v1/batches/batch_0001_lab10k_YYYYMMDD.",
    )
    parser.add_argument("--batch-id", default=None, help="Defaults to the batch directory name.")
    parser.add_argument("--sample-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--min-score", type=int, default=2)
    parser.add_argument(
        "--uid-download-workers",
        type=int,
        default=4,
        help="Number of UIDs Stage 1 should download concurrently.",
    )
    parser.add_argument(
        "--download-processes",
        type=int,
        default=1,
        help="Objaverse internal download processes per UID. Keep this at 1 unless deliberately testing otherwise.",
    )
    parser.add_argument(
        "--download-retries",
        type=int,
        default=2,
        help="Retry count per UID for Stage 1 downloads.",
    )
    parser.add_argument(
        "--download-timeout-seconds",
        type=float,
        default=600.0,
        help="Per-UID Objaverse download timeout passed to Stage 1. Use 0 to disable.",
    )
    parser.add_argument(
        "--extract-processes",
        type=int,
        default=16,
        help="CPU worker processes for Stage 1 extraction.",
    )
    parser.add_argument(
        "--asset-batch-size",
        type=int,
        default=200,
        help="Number of selected UIDs to download/extract/delete per Stage 1 chunk.",
    )
    parser.add_argument(
        "--exclude-uids",
        type=Path,
        action="append",
        default=[],
        help=(
            "UID source to exclude. Supports .txt, .jsonl, and .json. "
            "For the first new batch, pass only the old gold 10k selected_uids.txt "
            "or original gold pair_manifest.jsonl."
        ),
    )
    parser.add_argument(
        "--existing-batches-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing previous batch directories to auto-exclude. "
            "Default: parent directory of --batch-dir."
        ),
    )
    parser.add_argument(
        "--no-auto-exclude-existing-batches",
        action="store_true",
        help="Disable automatic exclusion from previous sibling batch directories.",
    )
    parser.add_argument(
        "--allow-smaller",
        action="store_true",
        help="Write a smaller batch instead of failing when fewer than sample-size candidates remain.",
    )
    parser.add_argument(
        "--stage1-script-dir",
        type=Path,
        default=None,
        help="Directory containing stage1_pull_extract_objaverse.py. Defaults to this script directory.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def row_uid(row: Dict[str, Any]) -> Optional[str]:
    for key in ("UID", "uid"):
        value = row.get(key)
        if value:
            return str(value)
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        for key in ("UID", "uid"):
            value = metadata.get(key)
            if value:
                return str(value)
    return None


def passes_stage1_gate(row: Dict[str, Any], min_score: int) -> bool:
    if as_int(row.get("score")) < min_score:
        return False
    return not any(as_bool(row.get(flag)) for flag in DEFAULT_REJECT_FLAGS)


def read_text_uids(path: Path) -> Set[str]:
    uids: Set[str] = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        uids.add(text.split()[0].strip(","))
    return uids


def uids_from_json_value(value: Any) -> Set[str]:
    uids: Set[str] = set()
    if isinstance(value, dict):
        possible_uid = row_uid(value)
        if possible_uid:
            uids.add(possible_uid)
        else:
            for key, item in value.items():
                if isinstance(key, str) and key:
                    uids.add(key)
                if isinstance(item, dict):
                    nested = row_uid(item)
                    if nested:
                        uids.add(nested)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                uids.add(item)
            elif isinstance(item, dict):
                uid = row_uid(item)
                if uid:
                    uids.add(uid)
    return uids


def load_uids(path: Path) -> Set[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".txt", ".csv", ".tsv"}:
        return read_text_uids(path)
    if suffix == ".jsonl":
        uids: Set[str] = set()
        for row in read_jsonl(path):
            uid = row_uid(row)
            if uid:
                uids.add(uid)
        return uids
    if suffix == ".json":
        return uids_from_json_value(json.loads(path.read_text(encoding="utf-8-sig")))
    # Fall back to text because selected UID files often have no special schema.
    return read_text_uids(path)


def discover_existing_batch_uid_sources(batch_root: Path, current_batch_dir: Path) -> List[Path]:
    if not batch_root.exists():
        return []
    current_resolved = current_batch_dir.resolve()
    sources: List[Path] = []
    seen: Set[str] = set()
    for batch_dir in sorted(path for path in batch_root.iterdir() if path.is_dir()):
        try:
            if batch_dir.resolve() == current_resolved:
                continue
        except OSError:
            continue
        for relative_path in (
            "source/requested_uids.txt",
            "processed_uids.jsonl",
            "pair_manifest.jsonl",
        ):
            source = batch_dir / relative_path
            if not source.exists() or not source.is_file():
                continue
            key = str(source.resolve())
            if key in seen:
                continue
            seen.add(key)
            sources.append(source)
    return sources


def load_candidate_rows(path: Path, min_score: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    counts = {
        "candidate_rows_read": 0,
        "rows_without_uid": 0,
        "duplicate_candidate_uids": 0,
        "rejected_by_stage1_gate": 0,
        "eligible_after_gate": 0,
    }
    for row in read_jsonl(path):
        counts["candidate_rows_read"] += 1
        uid = row_uid(row)
        if not uid:
            counts["rows_without_uid"] += 1
            continue
        if uid in seen:
            counts["duplicate_candidate_uids"] += 1
            continue
        seen.add(uid)
        if not passes_stage1_gate(row, min_score):
            counts["rejected_by_stage1_gate"] += 1
            continue
        rows.append(row)
    counts["eligible_after_gate"] = len(rows)
    return rows, counts


def write_text_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_stage1_command(
    batch_dir: Path,
    source_dir: Path,
    selected_count: int,
    stage1_script_dir: Path,
    uid_download_workers: int,
    download_processes: int,
    download_retries: int,
    download_timeout_seconds: float,
    extract_processes: int,
    asset_batch_size: int,
) -> str:
    stage1_script = stage1_script_dir / "stage1_pull_extract_objaverse.py"
    candidate_jsonl = source_dir / "stage1_candidate_uid.jsonl"
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'python -u "{stage1_script.as_posix()}" \\',
            f'  --candidate-jsonl "{candidate_jsonl.as_posix()}" \\',
            f'  --output-dir "{batch_dir.as_posix()}" \\',
            f"  --sample-size {selected_count} \\",
            "  --seed 0 \\",
            "  --download \\",
            "  --extract \\",
            f"  --uid-download-workers {uid_download_workers} \\",
            f"  --download-processes {download_processes} \\",
            f"  --download-retries {download_retries} \\",
            f"  --download-timeout-seconds {download_timeout_seconds:g} \\",
            f"  --extract-processes {extract_processes} \\",
            f"  --asset-batch-size {asset_batch_size} \\",
            f'  --objaverse-cache-dir "{(batch_dir / "objaverse_cache").as_posix()}" \\',
            "  --delete-assets-after-extract",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    if args.sample_size <= 0:
        raise SystemExit("--sample-size must be positive")
    if args.uid_download_workers <= 0:
        raise SystemExit("--uid-download-workers must be positive")
    if args.download_processes <= 0:
        raise SystemExit("--download-processes must be positive")
    if args.download_retries < 0:
        raise SystemExit("--download-retries must be >= 0")
    if args.download_timeout_seconds < 0:
        raise SystemExit("--download-timeout-seconds must be >= 0")
    if args.extract_processes <= 0:
        raise SystemExit("--extract-processes must be positive")
    if args.asset_batch_size <= 0:
        raise SystemExit("--asset-batch-size must be positive")

    batch_dir = args.batch_dir
    source_dir = batch_dir / "source"
    batch_id = args.batch_id or batch_dir.name
    stage1_script_dir = args.stage1_script_dir or Path(__file__).resolve().parent
    candidate_jsonl = args.candidate_jsonl or DEFAULT_STAGE0_REFERENCE
    if not candidate_jsonl.exists():
        raise SystemExit(f"Stage 0 candidate JSONL not found: {candidate_jsonl}")

    candidates, candidate_counts = load_candidate_rows(candidate_jsonl, args.min_score)

    exclude_sources: List[Dict[str, Any]] = []
    excluded_uids: Set[str] = set()
    seen_exclude_paths: Set[str] = set()
    existing_batches_dir = args.existing_batches_dir or batch_dir.parent
    auto_exclude_paths: List[Path] = []
    if not args.no_auto_exclude_existing_batches:
        auto_exclude_paths = discover_existing_batch_uid_sources(existing_batches_dir, batch_dir)

    def add_exclusion_source(path: Path, source_kind: str) -> None:
        resolved_key = str(path.resolve())
        if resolved_key in seen_exclude_paths:
            return
        seen_exclude_paths.add(resolved_key)
        source_uids = load_uids(path)
        exclude_sources.append({"path": str(path), "kind": source_kind, "uid_count": len(source_uids)})
        excluded_uids.update(source_uids)

    for path in args.exclude_uids:
        add_exclusion_source(path, "manual")
    for path in auto_exclude_paths:
        add_exclusion_source(path, "existing_batch")

    available = [row for row in candidates if row_uid(row) not in excluded_uids]
    if len(available) < args.sample_size and not args.allow_smaller:
        raise SystemExit(
            f"Only {len(available)} candidates remain after exclusion, "
            f"but --sample-size is {args.sample_size}. Use --allow-smaller to continue."
        )

    rng = random.Random(args.seed)
    selected_count = min(args.sample_size, len(available))
    selected = rng.sample(available, selected_count)
    selected.sort(key=lambda row: str(row_uid(row)))

    requested_rows = []
    for index, row in enumerate(selected, start=1):
        uid = row_uid(row)
        requested_rows.append(
            {
                "batch_id": batch_id,
                "selection_index": index,
                "uid": uid,
                "metadata": row,
            }
        )

    source_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(source_dir / "stage1_candidate_uid.jsonl", selected)
    write_jsonl(source_dir / "requested_uids.jsonl", requested_rows)
    write_text_lines(source_dir / "requested_uids.txt", [str(row_uid(row)) for row in selected])
    write_text_lines(source_dir / "excluded_uids.txt", sorted(excluded_uids))

    command_text = build_stage1_command(
        batch_dir,
        source_dir,
        selected_count,
        stage1_script_dir,
        args.uid_download_workers,
        args.download_processes,
        args.download_retries,
        args.download_timeout_seconds,
        args.extract_processes,
        args.asset_batch_size,
    )
    command_path = source_dir / "run_stage1_download_extract.sh"
    command_path.write_text(command_text, encoding="utf-8")

    summary = {
        "created_at_utc": utc_now(),
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "candidate_jsonl": str(candidate_jsonl),
        "sample_size_requested": args.sample_size,
        "selected_count": selected_count,
        "seed": args.seed,
        "min_score": args.min_score,
        "reject_flags": list(DEFAULT_REJECT_FLAGS),
        "stage1_command_config": {
            "uid_download_workers": args.uid_download_workers,
            "download_processes": args.download_processes,
            "download_retries": args.download_retries,
            "download_timeout_seconds": args.download_timeout_seconds,
            "extract_processes": args.extract_processes,
            "asset_batch_size": args.asset_batch_size,
            "delete_assets_after_extract": True,
        },
        "candidate_counts": candidate_counts,
        "auto_exclude_existing_batches": not args.no_auto_exclude_existing_batches,
        "existing_batches_dir": str(existing_batches_dir),
        "auto_exclude_source_count": len(auto_exclude_paths),
        "exclude_sources": exclude_sources,
        "excluded_uid_count": len(excluded_uids),
        "available_after_exclusion": len(available),
        "outputs": {
            "stage1_candidate_jsonl": str(source_dir / "stage1_candidate_uid.jsonl"),
            "requested_uids_jsonl": str(source_dir / "requested_uids.jsonl"),
            "requested_uids_txt": str(source_dir / "requested_uids.txt"),
            "excluded_uids_txt": str(source_dir / "excluded_uids.txt"),
            "stage1_run_command": str(command_path),
        },
    }
    write_json(source_dir / "batch_selection_summary.json", summary)

    batch_readme = (
        f"# {batch_id}\n\n"
        "This batch was prepared by `prepare_lab_10k_batch.py`.\n\n"
        "Run Stage 1 on the lab server with:\n\n"
        "```bash\n"
        f"bash {command_path.as_posix()}\n"
        "```\n\n"
        "The generated command writes Objaverse cache files under `objaverse_cache/`,\n"
        "extracts directly from those scratch GLBs, and deletes each GLB after that\n"
        "UID is extracted and checkpointed. It processes 200 UIDs at a time.\n\n"
        "After extraction, run `finalize_lab_batch.py` before transfer.\n"
    )
    (batch_dir / "README.md").write_text(batch_readme, encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
