"""Summarize Stage 1 texture-normal pair extraction coverage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from pair_quality_common import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a Stage 1 pair manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assets = list(read_jsonl(args.manifest))
    extraction_status = Counter(str(row.get("extraction_status")) for row in assets)
    score_counts = Counter(str((row.get("metadata") or {}).get("score")) for row in assets)
    style_counts = Counter(str((row.get("metadata") or {}).get("style")) for row in assets)
    pair_count = sum(len(row.get("pairs") or []) for row in assets)
    summary: Dict[str, Any] = {
        "manifest": str(args.manifest),
        "asset_count": len(assets),
        "assets_with_downloaded_path": sum(1 for row in assets if row.get("asset_path")),
        "assets_with_pairs": sum(1 for row in assets if row.get("pairs")),
        "pair_count": pair_count,
        "embedded_pair_asset_rate": (sum(1 for row in assets if row.get("pairs")) / len(assets)) if assets else 0.0,
        "extraction_status": dict(extraction_status),
        "score_counts": dict(score_counts),
        "style_counts": dict(style_counts.most_common(25)),
    }
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

