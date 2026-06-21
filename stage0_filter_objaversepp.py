"""Stage 0 metadata filtering for Objaverse++ curation.

This script only reads metadata and writes candidate UID lists. It does not
download or inspect 3D asset files.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


DEFAULT_DATASET = "cindyxl/ObjaversePlusPlus"
DEFAULT_REJECT_FLAGS = (
    "is_transparent",
    "is_scene",
    "is_multi_object",
    "is_single_color",
)
DEFAULT_STRICT_STYLES: tuple[str, ...] = ()
BASE_REQUIRED_FIELDS = ("UID", "score")
KEEP_FIELDS = (
    "UID",
    "score",
    "style",
    "density",
    "is_transparent",
    "is_scene",
    "is_multi_object",
    "is_single_color",
    "is_figure",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter Objaverse++ metadata into strict and broad UID lists."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--no-streaming",
        action="store_true",
        help=(
            "Disable Hugging Face streaming mode. By default streaming is used so "
            "--limit does not materialize the full split before filtering."
        ),
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Optional local JSON/JSONL metadata file. If omitted, loads from Hugging Face.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/curation/stage0"),
    )
    parser.add_argument("--strict-min-score", type=int, default=2)
    parser.add_argument("--broad-min-score", type=int, default=1)
    parser.add_argument(
        "--strict-styles",
        default=",".join(DEFAULT_STRICT_STYLES),
        help=(
            "Comma-separated style names for the strict seed list. "
            "Default is empty, which means no style filter."
        ),
    )
    parser.add_argument(
        "--reject-figure",
        action="store_true",
        help="Also reject rows where is_figure is true.",
    )
    parser.add_argument(
        "--allow-missing-filter-fields",
        action="store_true",
        help=(
            "Allow rows with missing filter fields. By default, missing UID, score, "
            "reject flags, and strict style fields are excluded."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional row limit for a quick smoke test.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10000,
        help="Print progress every N metadata rows. Set 0 to disable.",
    )
    return parser.parse_args()


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def style_set(raw: str) -> Optional[set[str]]:
    values = {item.strip().lower() for item in raw.split(",") if item.strip()}
    return values or None


def load_from_huggingface(
    dataset_name: str,
    split: str,
    streaming: bool,
) -> Iterable[Dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: datasets. Install it with `pip install datasets` "
            "or pass --input-json to use a local metadata file."
        ) from exc

    return load_dataset(dataset_name, split=split, streaming=streaming)


def load_from_json(path: Path) -> Iterable[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return iter_jsonl(path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        rows: List[Dict[str, Any]] = []
        for key, value in data.items():
            if isinstance(value, dict):
                row = dict(value)
                row.setdefault("UID", key)
                rows.append(row)
        return rows
    raise ValueError(f"Unsupported JSON structure in {path}")


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def compact_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {field: row.get(field) for field in KEEP_FIELDS if field in row}


def missing_fields(row: Dict[str, Any], fields: Iterable[str]) -> List[str]:
    return [field for field in fields if field not in row or row.get(field) is None]


def pass_base_filter(
    row: Dict[str, Any],
    min_score: int,
    reject_flags: Iterable[str],
    required_fields: Iterable[str],
    allow_missing: bool,
) -> bool:
    if not allow_missing and missing_fields(row, required_fields):
        return False
    if as_int(row.get("score")) < min_score:
        return False
    return not any(as_bool(row.get(flag)) for flag in reject_flags)


def pass_strict_filter(
    row: Dict[str, Any],
    min_score: int,
    reject_flags: Iterable[str],
    allowed_styles: Optional[set[str]],
    required_fields: Iterable[str],
    allow_missing: bool,
) -> bool:
    if not pass_base_filter(row, min_score, reject_flags, required_fields, allow_missing):
        return False
    if not allow_missing and allowed_styles is not None and missing_fields(row, ("style",)):
        return False
    if allowed_styles is None:
        return True
    return str(row.get("style", "")).strip().lower() in allowed_styles


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_uids(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            uid = row.get("UID")
            if uid:
                handle.write(str(uid) + "\n")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    reject_flags = list(DEFAULT_REJECT_FLAGS)
    if args.reject_figure:
        reject_flags.append("is_figure")

    strict_styles = style_set(args.strict_styles)
    required_fields = tuple(dict.fromkeys((*BASE_REQUIRED_FIELDS, *reject_flags)))
    streaming = not args.no_streaming
    rows = (
        load_from_json(args.input_json)
        if args.input_json is not None
        else load_from_huggingface(args.dataset, args.split, streaming)
    )

    total_count = 0
    score_counts: Counter[str] = Counter()
    style_counts: Counter[str] = Counter()
    rejected_by_flag: Counter[str] = Counter()
    missing_field_counts: Counter[str] = Counter()
    strict_rows: List[Dict[str, Any]] = []
    broad_rows: List[Dict[str, Any]] = []

    for row in rows:
        if args.limit is not None and total_count >= args.limit:
            break
        total_count += 1
        if args.progress_every and total_count % args.progress_every == 0:
            print(f"Processed {total_count} metadata rows...", file=sys.stderr)
        score_counts[str(row.get("score"))] += 1
        style_counts[str(row.get("style"))] += 1
        for flag in reject_flags:
            if as_bool(row.get(flag)):
                rejected_by_flag[flag] += 1
        for field in missing_fields(row, (*required_fields, "style")):
            missing_field_counts[field] += 1

        compact = compact_row(row)
        if pass_base_filter(
            row,
            args.broad_min_score,
            reject_flags,
            required_fields,
            args.allow_missing_filter_fields,
        ):
            broad_rows.append(compact)
        if pass_strict_filter(
            row,
            args.strict_min_score,
            reject_flags,
            strict_styles,
            required_fields,
            args.allow_missing_filter_fields,
        ):
            strict_rows.append(compact)

    write_jsonl(output_dir / "broad_candidate_uid.jsonl", broad_rows)
    write_jsonl(output_dir / "strict_seed_uid.jsonl", strict_rows)
    write_uids(output_dir / "broad_candidate_uids.txt", broad_rows)
    write_uids(output_dir / "strict_seed_uids.txt", strict_rows)

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(args.input_json) if args.input_json else args.dataset,
        "split": args.split,
        "streaming": None if args.input_json else streaming,
        "strict_min_score": args.strict_min_score,
        "broad_min_score": args.broad_min_score,
        "strict_styles": sorted(strict_styles) if strict_styles else None,
        "reject_flags": reject_flags,
        "required_fields": list(required_fields),
        "allow_missing_filter_fields": args.allow_missing_filter_fields,
        "limit": args.limit,
    }
    summary = {
        "config": config,
        "counts": {
            "total_seen": total_count,
            "broad_candidate": len(broad_rows),
            "strict_seed": len(strict_rows),
        },
        "score_counts": dict(score_counts),
        "top_styles": dict(style_counts.most_common(25)),
        "rejected_by_flag": dict(rejected_by_flag),
        "missing_field_counts": dict(missing_field_counts),
        "outputs": {
            "broad_jsonl": str(output_dir / "broad_candidate_uid.jsonl"),
            "broad_txt": str(output_dir / "broad_candidate_uids.txt"),
            "strict_jsonl": str(output_dir / "strict_seed_uid.jsonl"),
            "strict_txt": str(output_dir / "strict_seed_uids.txt"),
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"Wrote Stage 0 outputs to: {output_dir}")


if __name__ == "__main__":
    main()
