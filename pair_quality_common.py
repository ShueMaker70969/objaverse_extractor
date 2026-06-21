"""Shared helpers for Objaverse++ texture-normal pair curation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List


CHOICES = {"left", "right", "tie", "reject_both"}
DEFECT_TAGS = {
    "missing_invalid_normal",
    "weak_texture_normal_relation",
    "baked_lighting",
    "uv_seam_artifact",
    "noisy_compressed_texture",
    "non_material_pattern",
    "other",
}


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL line") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield value


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_manifest_pairs(manifest_path: Path) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    for asset in read_jsonl(manifest_path):
        uid = str(asset.get("uid", ""))
        metadata = asset.get("metadata") or {}
        for pair in asset.get("pairs") or []:
            pair_id = pair.get("pair_id")
            texture_path = pair.get("texture_path")
            normal_path = pair.get("normal_path")
            if pair_id and texture_path and normal_path:
                pairs.append(
                    {
                        **pair,
                        "uid": uid,
                        "metadata": metadata,
                        "asset_path": asset.get("asset_path"),
                    }
                )
    return pairs


def pair_lookup(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(pair["pair_id"]): pair for pair in load_manifest_pairs(manifest_path)}


def slugify(value: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip()).strip("._-")
    return slug[:80] or fallback


def workspace_relative(path: Path, workspace: Path) -> str:
    try:
        return path.resolve().relative_to(workspace.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())
