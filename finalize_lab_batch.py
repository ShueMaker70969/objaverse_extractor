"""Verify and package a v1 lab-server extracted batch for local transfer.

This script checks that pair images referenced by Stage 1 exist, writes
transfer checksums, writes per-UID status JSONL, and can optionally delete copied
GLB files after image verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pair_quality_common import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Finalize a v1 lab-server extracted batch.")
    parser.add_argument(
        "--batch-dir",
        type=Path,
        required=True,
        help="Batch directory produced by prepare_lab_10k_batch.py and Stage 1.",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Defaults to batch-dir/pair_manifest.jsonl.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Workspace root used to resolve relative Stage 1 paths. Defaults to current directory.",
    )
    parser.add_argument(
        "--delete-assets",
        action="store_true",
        help="Delete copied GLB files after image verification. Requires --confirm-delete-assets DELETE_ASSETS.",
    )
    parser.add_argument(
        "--confirm-delete-assets",
        default="",
        help="Must be DELETE_ASSETS when --delete-assets is used.",
    )
    parser.add_argument(
        "--allow-delete-with-missing-images",
        action="store_true",
        help="Allow GLB deletion even if referenced pair images are missing. Not recommended.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def resolve_existing_path(path_text: Optional[str], batch_dir: Path, workspace: Path) -> Optional[Path]:
    if not path_text:
        return None
    raw = Path(path_text)
    if raw.is_absolute():
        return raw
    candidates = [
        workspace / raw,
        batch_dir / raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def relative_to_batch(path: Path, batch_dir: Path) -> str:
    try:
        return path.resolve().relative_to(batch_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def batch_files_for_checksum(batch_dir: Path) -> List[Path]:
    files: List[Path] = []
    for name in (
        "pair_manifest.jsonl",
        "summary.json",
        "processed_uids.jsonl",
        "selected_metadata.jsonl",
        "selected_uids.txt",
        "README.md",
    ):
        path = batch_dir / name
        if path.exists() and path.is_file():
            files.append(path)
    source_dir = batch_dir / "source"
    if source_dir.exists():
        for path in sorted(source_dir.rglob("*")):
            if path.is_file():
                files.append(path)
    extracted_dir = batch_dir / "extracted"
    if extracted_dir.exists():
        for path in sorted(extracted_dir.rglob("*")):
            if path.is_file():
                files.append(path)
    return files


def write_checksums(batch_dir: Path) -> Dict[str, Any]:
    checksum_path = batch_dir / "checksums.sha256"
    rows = []
    files = batch_files_for_checksum(batch_dir)
    with checksum_path.open("w", encoding="utf-8") as handle:
        for path in files:
            digest = sha256_file(path)
            relative = relative_to_batch(path, batch_dir)
            handle.write(f"{digest}  {relative}\n")
            rows.append({"path": relative, "sha256": digest})
    return {"path": str(checksum_path), "file_count": len(rows)}


def asset_file_for_record(record: Dict[str, Any], batch_dir: Path, workspace: Path) -> Optional[Path]:
    path = resolve_existing_path(record.get("asset_path"), batch_dir, workspace)
    if path and path.exists() and path.is_file():
        return path
    uid = str(record.get("uid") or "")
    if uid:
        asset_dir = batch_dir / "assets"
        for suffix in (".glb", ".gltf"):
            candidate = asset_dir / f"{uid}{suffix}"
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def inspect_manifest(
    manifest: Path,
    batch_dir: Path,
    workspace: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    status_rows: List[Dict[str, Any]] = []
    counts: Dict[str, Any] = {
        "asset_count": 0,
        "assets_with_pairs": 0,
        "pair_count": 0,
        "missing_image_path_count": 0,
        "assets_with_missing_images": 0,
        "asset_files_present": 0,
    }

    for record in read_jsonl(manifest):
        counts["asset_count"] += 1
        uid = str(record.get("uid") or "")
        pairs = record.get("pairs") or []
        if pairs:
            counts["assets_with_pairs"] += 1
        missing_paths: List[str] = []
        for pair in pairs:
            counts["pair_count"] += 1
            for key in ("texture_path", "normal_path", "mask_path"):
                path = resolve_existing_path(pair.get(key), batch_dir, workspace)
                if path is None or not path.exists():
                    missing_paths.append(str(pair.get(key)))
        if missing_paths:
            counts["assets_with_missing_images"] += 1
            counts["missing_image_path_count"] += len(missing_paths)

        asset_file = asset_file_for_record(record, batch_dir, workspace)
        if asset_file is not None:
            counts["asset_files_present"] += 1

        status_rows.append(
            {
                "uid": uid,
                "download_status": record.get("download_status"),
                "download_error": record.get("download_error"),
                "asset_path": record.get("asset_path"),
                "asset_file_present": asset_file is not None,
                "extraction_status": record.get("extraction_status"),
                "pair_count": len(pairs),
                "missing_image_paths": missing_paths,
            }
        )
    return status_rows, counts


def delete_assets(
    manifest_rows: Sequence[Dict[str, Any]],
    batch_dir: Path,
    workspace: Path,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    deleted_rows: List[Dict[str, Any]] = []
    seen_paths = set()
    counts = {"deleted": 0, "missing": 0, "errors": 0}

    for record in manifest_rows:
        uid = str(record.get("uid") or "")
        asset_file = asset_file_for_record(record, batch_dir, workspace)
        if asset_file is None:
            counts["missing"] += 1
            continue
        resolved = asset_file.resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        row = {
            "uid": uid,
            "asset_path": relative_to_batch(asset_file, batch_dir),
            "deleted_at_utc": utc_now(),
            "deleted": False,
            "error": None,
        }
        try:
            asset_file.unlink()
            row["deleted"] = True
            counts["deleted"] += 1
        except OSError as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            counts["errors"] += 1
        deleted_rows.append(row)
    return deleted_rows, counts


def main() -> None:
    args = parse_args()
    batch_dir = args.batch_dir
    manifest = args.manifest or (batch_dir / "pair_manifest.jsonl")
    if not manifest.exists():
        raise SystemExit(f"Manifest does not exist: {manifest}")
    if args.delete_assets and args.confirm_delete_assets != "DELETE_ASSETS":
        raise SystemExit("--delete-assets requires --confirm-delete-assets DELETE_ASSETS")

    source_dir = batch_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = list(read_jsonl(manifest))
    status_rows, counts = inspect_manifest(manifest, batch_dir, args.workspace)
    write_jsonl(source_dir / "download_status.jsonl", status_rows)

    delete_summary: Dict[str, Any] = {"requested": args.delete_assets}
    if args.delete_assets:
        if counts["missing_image_path_count"] and not args.allow_delete_with_missing_images:
            raise SystemExit(
                "Refusing to delete assets because referenced images are missing. "
                "Use --allow-delete-with-missing-images only if this is intentional."
            )
        deleted_rows, deleted_counts = delete_assets(manifest_rows, batch_dir, args.workspace)
        write_jsonl(source_dir / "deleted_assets.jsonl", deleted_rows)
        delete_summary.update(deleted_counts)
    else:
        if not (source_dir / "deleted_assets.jsonl").exists():
            write_jsonl(source_dir / "deleted_assets.jsonl", [])

    checksums = write_checksums(batch_dir)

    summary = {
        "created_at_utc": utc_now(),
        "batch_dir": str(batch_dir),
        "manifest": str(manifest),
        "workspace": str(args.workspace),
        "counts": counts,
        "checksums": checksums,
        "delete_assets": delete_summary,
        "outputs": {
            "download_status": str(source_dir / "download_status.jsonl"),
            "deleted_assets": str(source_dir / "deleted_assets.jsonl"),
            "checksums": str(batch_dir / "checksums.sha256"),
            "summary": str(source_dir / "finalize_summary.json"),
        },
    }
    write_json(source_dir / "finalize_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
