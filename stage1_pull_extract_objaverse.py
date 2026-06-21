"""Stage 1 Objaverse++ asset pull and embedded texture-normal extraction.

This script turns a Stage 0 metadata candidate list into a reproducible first
pull manifest. Objaverse++ metadata is used only as a coarse quality gate; the
training target is restricted to embedded material normal-map textures.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import queue
import random
import shutil
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import unquote, urlparse

from pair_quality_common import read_jsonl, slugify, workspace_relative, write_jsonl


DEFAULT_REJECT_FLAGS = (
    "is_scene",
    "is_multi_object",
    "is_transparent",
    "is_single_color",
)
DEFAULT_STAGE0_REFERENCE = Path(__file__).resolve().parent / "stage0_reference" / "broad_candidate_uid.jsonl"
BASE_COLOR_ATTRS = (
    "baseColorTexture",
    "base_color_texture",
    "diffuseTexture",
    "diffuse_texture",
    "image",
)
NORMAL_ATTRS = ("normalTexture", "normal_texture")
GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
GLB_JSON_CHUNK = 0x4E4F534A
GLB_BIN_CHUNK = 0x004E4942
STANDARD_BASE_COLOR_SLOT = "pbrMetallicRoughness.baseColorTexture"
SPECGLOSS_DIFFUSE_SLOT = "extensions.KHR_materials_pbrSpecularGlossiness.diffuseTexture"
NORMAL_TEXTURE_SLOT = "normalTexture"


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select Objaverse++ UIDs, optionally download GLBs, and extract embedded normal-map pairs."
    )
    parser.add_argument(
        "--candidate-jsonl",
        type=Path,
        default=DEFAULT_STAGE0_REFERENCE,
        help="Stage 0 JSONL metadata rows. Defaults to the bundled lab-server stage0_reference file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/curation/stage1_objaversepp_200"),
    )
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-score", type=int, default=2)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument(
        "--download-processes",
        type=int,
        default=1,
        help=(
            "Worker processes passed to objaverse.load_objects for each UID. "
            "Use 1 by default; Objaverse multiprocessing can fail noisily on partial downloads."
        ),
    )
    parser.add_argument(
        "--uid-download-workers",
        type=int,
        default=1,
        help=(
            "Number of UIDs to download concurrently. Start with 4 on the lab server and keep "
            "--download-processes 1 unless you deliberately want nested Objaverse workers."
        ),
    )
    parser.add_argument(
        "--extract-processes",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help=(
            "CPU worker processes for asset extraction and UV mask rasterization. "
            "Set 1 for sequential extraction."
        ),
    )
    parser.add_argument(
        "--asset-batch-size",
        type=int,
        default=200,
        help="Number of selected UIDs to download and extract before moving to the next chunk.",
    )
    parser.add_argument(
        "--download-retries",
        type=int,
        default=2,
        help="Retry count per UID. Downloads continue when one UID fails.",
    )
    parser.add_argument(
        "--download-timeout-seconds",
        type=float,
        default=600.0,
        help=(
            "Maximum seconds to wait for one objaverse.load_objects UID attempt. "
            "Use 0 to disable the timeout and keep the previous blocking behavior."
        ),
    )
    parser.add_argument(
        "--objaverse-cache-dir",
        type=Path,
        default=None,
        help=(
            "Override Objaverse 0.1.x cache root before calling load_objects. "
            "The script sets objaverse.BASE_PATH to this directory and "
            "objaverse._VERSIONED_PATH to <dir>/hf-objaverse-v1 inside every download worker."
        ),
    )
    parser.add_argument(
        "--fail-on-download-error",
        action="store_true",
        help="Abort the run if any UID cannot be downloaded after retries.",
    )
    parser.add_argument(
        "--asset-map-json",
        type=Path,
        default=None,
        help="Optional JSON mapping UID to existing local GLB path. Used before objaverse download results.",
    )
    parser.add_argument(
        "--download-cache-json",
        type=Path,
        default=None,
        help="Persistent UID-to-local-asset-path cache. Default: output-dir/downloaded_assets.json.",
    )
    parser.add_argument(
        "--failed-download-json",
        type=Path,
        default=None,
        help="Persistent UID-to-error cache for failed downloads. Default: output-dir/failed_downloads.json.",
    )
    parser.add_argument(
        "--copy-delete-error-json",
        type=Path,
        default=None,
        help="Persistent UID-to-error cache for failed deletion after copy. Default: output-dir/asset_copy_delete_errors.json.",
    )
    parser.add_argument(
        "--retry-failed-downloads",
        action="store_true",
        help="Retry UIDs listed in failed_downloads.json. By default they are skipped.",
    )
    parser.add_argument(
        "--processed-uids-jsonl",
        type=Path,
        default=None,
        help=(
            "Append-only per-UID extraction checkpoint. Default: output-dir/processed_uids.jsonl. "
            "Used to resume interrupted extraction runs."
        ),
    )
    parser.add_argument(
        "--no-resume-processed-uids",
        action="store_true",
        help="Ignore processed_uids.jsonl and reprocess every selected UID.",
    )
    parser.add_argument(
        "--keep-downloaded-copy",
        action="store_true",
        help="Copy downloaded GLBs into output-dir/assets instead of referencing the objaverse cache path.",
    )
    parser.add_argument(
        "--delete-original-after-copy",
        action="store_true",
        help=(
            "After --keep-downloaded-copy succeeds, delete the original cached asset file. "
            "Only the file itself is removed; cache directories are not recursively deleted."
        ),
    )
    parser.add_argument(
        "--delete-assets-after-extract",
        action="store_true",
        help=(
            "After a UID has been extracted and checkpointed, delete its copied file under "
            "output-dir/assets. This keeps at most --asset-batch-size copied GLBs on disk."
        ),
    )
    return parser.parse_args()


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def passes_stage1_gate(row: Dict[str, Any], min_score: int) -> bool:
    if as_int(row.get("score")) < min_score:
        return False
    return not any(as_bool(row.get(flag)) for flag in DEFAULT_REJECT_FLAGS)


def select_rows(rows: Iterable[Dict[str, Any]], sample_size: int, seed: int, min_score: int) -> List[Dict[str, Any]]:
    eligible = [row for row in rows if row.get("UID") and passes_stage1_gate(row, min_score)]
    eligible.sort(key=lambda row: str(row["UID"]))
    rng = random.Random(seed)
    if len(eligible) <= sample_size:
        return eligible
    return rng.sample(eligible, sample_size)


def load_asset_map(path: Optional[Path]) -> Dict[str, str]:
    if path is None:
        return {}
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("--asset-map-json must contain a JSON object mapping UID to path")
    return {str(uid): str(asset_path) for uid, asset_path in data.items()}


def write_json_map(path: Path, data: Dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    temp_path = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        handle.write(serialized)
    last_error: Optional[PermissionError] = None
    for _ in range(5):
        try:
            temp_path.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.1)
    try:
        temp_path.unlink()
    except OSError:
        pass
    try:
        path.write_text(serialized, encoding="utf-8")
    except OSError:
        if last_error is not None:
            raise last_error
        raise


def append_processed_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {**record, "processed_at_utc": datetime.now(timezone.utc).isoformat()}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_processed_records(path: Path, workspace: Path) -> Tuple[Dict[str, Dict[str, Any]], int, int]:
    records: Dict[str, Dict[str, Any]] = {}
    bad_lines = 0
    invalid_records = 0
    if not path.exists():
        return records, bad_lines, invalid_records
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            if not isinstance(record, dict) or not record.get("uid"):
                bad_lines += 1
                continue
            uid = str(record["uid"])
            if processed_record_files_exist(record, workspace):
                records[uid] = record
            else:
                invalid_records += 1
    return records, bad_lines, invalid_records


def resolve_manifest_path(value: Optional[str], workspace: Path) -> Optional[Path]:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = workspace / path
    return path


def manifest_path_exists(value: Optional[str], workspace: Path) -> bool:
    path = resolve_manifest_path(value, workspace)
    return bool(path and path.exists())


def processed_record_files_exist(record: Dict[str, Any], workspace: Path) -> bool:
    pairs = record.get("pairs") or []
    if not pairs:
        return True
    for pair in pairs:
        if not manifest_path_exists(pair.get("texture_path"), workspace):
            return False
        if not manifest_path_exists(pair.get("normal_path"), workspace):
            return False
        mask_path = pair.get("mask_path")
        if mask_path and not manifest_path_exists(mask_path, workspace):
            return False
    return True


def delete_asset_after_extract(
    record: Dict[str, Any],
    output_dir: Path,
    workspace: Path,
    objaverse_cache_dir: Optional[Path],
) -> None:
    record["asset_deleted_after_extract"] = False
    asset_path = resolve_manifest_path(record.get("asset_path"), workspace)
    if asset_path is None:
        return
    allowed_roots = [(output_dir / "assets").resolve()]
    if objaverse_cache_dir is not None:
        allowed_roots.append(objaverse_cache_dir.resolve())
    try:
        resolved_asset = asset_path.resolve()
    except OSError as exc:
        record["asset_delete_after_extract_error"] = f"resolve_failed: {type(exc).__name__}: {exc}"
        return
    allowed = False
    for root in allowed_roots:
        try:
            resolved_asset.relative_to(root)
            allowed = True
            break
        except ValueError:
            continue
    if not allowed:
        record["asset_delete_after_extract_error"] = (
            f"refusing_to_delete_asset_outside_allowed_roots: {resolved_asset}"
        )
        return
    if not resolved_asset.exists():
        record["asset_deleted_after_extract"] = True
        return
    try:
        resolved_asset.unlink()
        record["asset_deleted_after_extract"] = True
    except OSError as exc:
        record["asset_delete_after_extract_error"] = f"{type(exc).__name__}: {exc}"


def existing_asset_map(asset_map: Dict[str, str]) -> Dict[str, str]:
    existing: Dict[str, str] = {}
    for uid, asset_path in asset_map.items():
        if Path(asset_path).exists():
            existing[str(uid)] = str(asset_path)
    return existing


def configure_objaverse_cache(objaverse_module: Any, cache_dir: Optional[str]) -> None:
    if not cache_dir:
        return
    base_path = Path(cache_dir).expanduser().resolve()
    versioned_path = base_path / "hf-objaverse-v1"
    base_path.mkdir(parents=True, exist_ok=True)
    versioned_path.mkdir(parents=True, exist_ok=True)
    objaverse_module.BASE_PATH = str(base_path)
    objaverse_module._VERSIONED_PATH = str(versioned_path)


def load_object_worker(uid: str, processes: int, result_queue: Any, objaverse_cache_dir: Optional[str]) -> None:
    try:
        import objaverse

        configure_objaverse_cache(objaverse, objaverse_cache_dir)
        assets = objaverse.load_objects(uids=[uid], download_processes=processes)
        result_queue.put(
            {
                "ok": True,
                "assets": {str(asset_uid): str(asset_path) for asset_uid, asset_path in assets.items()},
            }
        )
    except Exception as exc:
        result_queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def load_object_with_timeout(
    uid: str,
    processes: int,
    timeout_seconds: float,
    objaverse_cache_dir: Optional[str],
) -> Dict[str, str]:
    if timeout_seconds <= 0:
        import objaverse

        configure_objaverse_cache(objaverse, objaverse_cache_dir)
        assets = objaverse.load_objects(uids=[uid], download_processes=processes)
        return {str(asset_uid): str(asset_path) for asset_uid, asset_path in assets.items()}

    context = mp.get_context("spawn")
    result_queue = context.Queue(maxsize=1)
    worker = context.Process(target=load_object_worker, args=(uid, processes, result_queue, objaverse_cache_dir))
    worker.start()
    try:
        worker.join(timeout_seconds)
    except KeyboardInterrupt:
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        raise
    if worker.is_alive():
        worker.terminate()
        worker.join(5)
        if worker.is_alive() and hasattr(worker, "kill"):
            worker.kill()
            worker.join(5)
        raise TimeoutError(f"objaverse.load_objects exceeded {timeout_seconds:g}s for UID={uid}")

    try:
        result = result_queue.get(timeout=5)
    except queue.Empty as exc:
        raise RuntimeError(f"download worker exited without result; exitcode={worker.exitcode}")

    if not result.get("ok"):
        raise RuntimeError(str(result.get("error") or "unknown objaverse download error"))
    assets = result.get("assets")
    if not isinstance(assets, dict):
        raise RuntimeError("download worker returned malformed assets")
    return {str(asset_uid): str(asset_path) for asset_uid, asset_path in assets.items()}


def download_one_asset(
    uid: str,
    index: int,
    total: int,
    processes: int,
    retries: int,
    timeout_seconds: float,
    objaverse_cache_dir: Optional[str],
) -> Tuple[str, Optional[str], str]:
    last_error = ""
    for attempt in range(1, retries + 2):
        try:
            log(f"Downloading {index}/{total} UID={uid} attempt={attempt}/{retries + 1}")
            assets = load_object_with_timeout(uid, processes, timeout_seconds, objaverse_cache_dir)
            if uid in assets:
                return uid, str(assets[uid]), ""
            last_error = "objaverse.load_objects returned no path"
        except Exception as exc:  # Network and remote cache errors should not lose the whole batch.
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt <= retries:
            log(f"Retrying {index}/{total} UID={uid} after error: {last_error}")
    return uid, None, last_error


def download_assets(
    uids: List[str],
    processes: int,
    uid_download_workers: int,
    retries: int,
    timeout_seconds: float,
    fail_on_error: bool,
    downloaded_cache: Dict[str, str],
    failed_cache: Dict[str, str],
    copy_delete_errors: Dict[str, str],
    downloaded_cache_path: Path,
    failed_cache_path: Path,
    copy_delete_error_path: Path,
    output_dir: Path,
    workspace: Path,
    keep_downloaded_copy: bool,
    delete_original_after_copy: bool,
    objaverse_cache_dir: Optional[Path],
) -> Tuple[Dict[str, str], Dict[str, str]]:
    if importlib.util.find_spec("objaverse") is None:
        raise SystemExit(
            "Missing dependency: objaverse. Install it with `pip install objaverse`, "
            "or pass --asset-map-json to use already downloaded GLBs."
        )
    downloaded: Dict[str, str] = {}
    failed: Dict[str, str] = {}
    uid_download_workers = max(1, int(uid_download_workers))
    log(
        f"Downloading {len(uids)} Objaverse assets "
        f"(uid workers={uid_download_workers}, per-UID processes={processes}, "
        f"retries={retries}, timeout={timeout_seconds:g}s, "
        f"objaverse_cache_dir={str(objaverse_cache_dir) if objaverse_cache_dir else 'default'})..."
    )
    objaverse_cache_dir_str = str(objaverse_cache_dir) if objaverse_cache_dir else None

    def record_result(uid: str, asset_path: Optional[str], last_error: str) -> None:
        if asset_path:
            final_asset_path = asset_path
            if keep_downloaded_copy:
                final_asset_path, delete_error = copy_asset_if_requested(
                    str(uid),
                    final_asset_path,
                    output_dir,
                    True,
                    delete_original_after_copy,
                )
                final_asset_path = workspace_relative(Path(final_asset_path), workspace)
                if delete_error:
                    copy_delete_errors[str(uid)] = delete_error
                else:
                    copy_delete_errors.pop(str(uid), None)
                write_json_map(copy_delete_error_path, copy_delete_errors)
            downloaded[str(uid)] = final_asset_path
            downloaded_cache[str(uid)] = final_asset_path
            failed_cache.pop(str(uid), None)
            write_json_map(downloaded_cache_path, downloaded_cache)
            write_json_map(failed_cache_path, failed_cache)
            log(f"Downloaded UID={uid}")
            return

        failed[str(uid)] = last_error
        failed_cache[str(uid)] = last_error
        write_json_map(failed_cache_path, failed_cache)
        log(f"FAILED UID={uid}: {last_error}")
        if fail_on_error:
            raise RuntimeError(f"Failed to download UID={uid}: {last_error}")

    if uid_download_workers == 1:
        for index, uid in enumerate(uids, start=1):
            result_uid, asset_path, last_error = download_one_asset(
                uid,
                index,
                len(uids),
                processes,
                retries,
                timeout_seconds,
                objaverse_cache_dir_str,
            )
            record_result(result_uid, asset_path, last_error)
    else:
        with ThreadPoolExecutor(max_workers=uid_download_workers) as executor:
            future_to_uid = {
                executor.submit(
                    download_one_asset,
                    uid,
                    index,
                    len(uids),
                    processes,
                    retries,
                    timeout_seconds,
                    objaverse_cache_dir_str,
                ): uid
                for index, uid in enumerate(uids, start=1)
            }
            for future in as_completed(future_to_uid):
                result_uid, asset_path, last_error = future.result()
                record_result(result_uid, asset_path, last_error)

    log(f"Download complete: {len(downloaded)} succeeded, {len(failed)} failed.")
    return downloaded, failed


def copy_asset_if_requested(
    uid: str,
    asset_path: str,
    output_dir: Path,
    keep_copy: bool,
    delete_original_after_copy: bool,
) -> Tuple[str, Optional[str]]:
    if not keep_copy:
        if delete_original_after_copy:
            raise ValueError("--delete-original-after-copy requires --keep-downloaded-copy")
        return asset_path, None
    source = Path(asset_path)
    suffix = source.suffix or ".glb"
    destination = output_dir / "assets" / f"{uid}{suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    delete_error = None
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)
        if delete_original_after_copy:
            source_size = source.stat().st_size
            destination_size = destination.stat().st_size
            if source_size != destination_size:
                raise IOError(
                    f"Refusing to delete {source}: copied file size mismatch "
                    f"({source_size} != {destination_size})"
                )
            try:
                source.unlink()
            except OSError as exc:
                delete_error = f"{type(exc).__name__}: {exc}"
    return str(destination), delete_error


def iter_scene_materials(asset_path: Path) -> List[Tuple[str, Any, Any]]:
    try:
        import trimesh
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: trimesh. Install it with `pip install trimesh pillow`, "
            "or run without --extract to create a download-only manifest."
        ) from exc

    loaded = trimesh.load(asset_path, force="scene")
    materials: List[Tuple[str, Any, Any]] = []
    if hasattr(loaded, "geometry"):
        for geometry_name, geometry in loaded.geometry.items():
            material = getattr(getattr(geometry, "visual", None), "material", None)
            if material is not None:
                materials.append((str(geometry_name), geometry, material))
    else:
        material = getattr(getattr(loaded, "visual", None), "material", None)
        if material is not None:
            materials.append((asset_path.stem, loaded, material))
    return materials


def texture_from_attrs(material: Any, attrs: Tuple[str, ...]) -> Optional[Any]:
    for attr in attrs:
        if hasattr(material, attr):
            value = getattr(material, attr)
            if value is not None:
                return value
    return None


def texture_from_attrs_with_name(material: Any, attrs: Tuple[str, ...]) -> Tuple[Optional[Any], Optional[str]]:
    for attr in attrs:
        if hasattr(material, attr):
            value = getattr(material, attr)
            if value is not None:
                return value, attr
    return None, None


def texture_to_image(texture: Any) -> Optional[Any]:
    from PIL import Image
    import numpy as np

    if isinstance(texture, Image.Image):
        return texture.convert("RGB")
    elif isinstance(texture, np.ndarray):
        return Image.fromarray(texture).convert("RGB")
    elif isinstance(texture, (str, Path)) and Path(texture).exists():
        with Image.open(texture) as image:
            return image.convert("RGB")
    return None


def read_data_uri(uri: str) -> Optional[bytes]:
    if not uri.startswith("data:"):
        return None
    header, separator, payload = uri.partition(",")
    if not separator:
        return None
    if ";base64" in header:
        return base64.b64decode(payload)
    return unquote(payload).encode("utf-8")


def read_gltf_uri_bytes(uri: str, base_dir: Path) -> Optional[bytes]:
    data_uri = read_data_uri(uri)
    if data_uri is not None:
        return data_uri
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme not in {"file"}:
        return None
    path_text = unquote(parsed.path if parsed.scheme == "file" else uri)
    path = Path(path_text)
    if not path.is_absolute():
        path = base_dir / path
    return path.read_bytes()


def load_gltf_document(asset_path: Path) -> Tuple[Dict[str, Any], Optional[bytes], Path]:
    base_dir = asset_path.parent
    if asset_path.suffix.lower() == ".gltf":
        with asset_path.open("r", encoding="utf-8-sig") as handle:
            document = json.load(handle)
        return document, None, base_dir

    data = asset_path.read_bytes()
    if len(data) < 12:
        raise ValueError("GLB file is too short")
    magic, version, declared_length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError("not a glTF 2.0 GLB")
    if declared_length > len(data):
        raise ValueError("GLB declared length exceeds file size")

    offset = 12
    json_chunk: Optional[bytes] = None
    bin_chunk: Optional[bytes] = None
    while offset + 8 <= min(declared_length, len(data)):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_length]
        offset += chunk_length
        if chunk_type == GLB_JSON_CHUNK:
            json_chunk = chunk_data
        elif chunk_type == GLB_BIN_CHUNK:
            bin_chunk = chunk_data
    if json_chunk is None:
        raise ValueError("GLB has no JSON chunk")
    return json.loads(json_chunk.decode("utf-8").rstrip("\x00 \t\r\n")), bin_chunk, base_dir


def gltf_buffer_bytes(document: Dict[str, Any], bin_chunk: Optional[bytes], base_dir: Path) -> List[Optional[bytes]]:
    buffers: List[Optional[bytes]] = []
    for buffer_index, buffer_info in enumerate(document.get("buffers") or []):
        uri = buffer_info.get("uri") if isinstance(buffer_info, dict) else None
        if uri:
            try:
                buffers.append(read_gltf_uri_bytes(str(uri), base_dir))
            except OSError:
                buffers.append(None)
        elif buffer_index == 0 and bin_chunk is not None:
            buffers.append(bin_chunk)
        else:
            buffers.append(None)
    return buffers


def texture_slot_info(material_json: Dict[str, Any], slot_path: str) -> Optional[Dict[str, Any]]:
    current: Any = material_json
    for part in slot_path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    if not isinstance(current, dict) or current.get("index") is None:
        return None
    try:
        return {"slot": slot_path, "texture_index": int(current["index"])}
    except (TypeError, ValueError):
        return None


def base_color_slot_info(material_json: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return texture_slot_info(material_json, STANDARD_BASE_COLOR_SLOT) or texture_slot_info(
        material_json,
        SPECGLOSS_DIFFUSE_SLOT,
    )


def normal_slot_info(material_json: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return texture_slot_info(material_json, NORMAL_TEXTURE_SLOT)


def resolve_texture_image(
    document: Dict[str, Any],
    buffers: List[Optional[bytes]],
    base_dir: Path,
    slot: Dict[str, Any],
) -> Tuple[Optional[Any], Dict[str, Any]]:
    from PIL import Image

    source = dict(slot)
    textures = document.get("textures") or []
    images = document.get("images") or []
    buffer_views = document.get("bufferViews") or []
    texture_index = source.get("texture_index")
    if not isinstance(texture_index, int) or texture_index < 0 or texture_index >= len(textures):
        return None, source
    texture_json = textures[texture_index]
    if not isinstance(texture_json, dict) or texture_json.get("source") is None:
        return None, source
    try:
        image_index = int(texture_json["source"])
    except (TypeError, ValueError):
        return None, source
    source["image_index"] = image_index
    if image_index < 0 or image_index >= len(images):
        return None, source
    image_json = images[image_index]
    if not isinstance(image_json, dict):
        return None, source

    image_bytes: Optional[bytes] = None
    uri = image_json.get("uri")
    if uri:
        image_bytes = read_gltf_uri_bytes(str(uri), base_dir)
    elif image_json.get("bufferView") is not None:
        buffer_view_index = int(image_json["bufferView"])
        if 0 <= buffer_view_index < len(buffer_views):
            view = buffer_views[buffer_view_index]
            if isinstance(view, dict):
                buffer_index = int(view.get("buffer", 0))
                byte_offset = int(view.get("byteOffset", 0))
                byte_length = int(view.get("byteLength", 0))
                if 0 <= buffer_index < len(buffers) and buffers[buffer_index] is not None:
                    image_bytes = buffers[buffer_index][byte_offset : byte_offset + byte_length]

    if not image_bytes:
        return None, source
    with Image.open(BytesIO(image_bytes)) as image:
        return image.convert("RGB"), source


def load_raw_material_texture_lookup(asset_path: Path) -> Dict[str, Any]:
    lookup: Dict[str, Any] = {"by_name": {}, "by_index": [], "errors": []}
    try:
        document, bin_chunk, base_dir = load_gltf_document(asset_path)
        buffers = gltf_buffer_bytes(document, bin_chunk, base_dir)
    except Exception as exc:
        lookup["errors"].append(f"raw_gltf_load_failed: {type(exc).__name__}: {exc}")
        return lookup

    for material_index, material_json in enumerate(document.get("materials") or []):
        if not isinstance(material_json, dict):
            continue
        entry: Dict[str, Any] = {
            "material_index": material_index,
            "material_name": str(material_json.get("name") or ""),
            "base_image": None,
            "normal_image": None,
            "base_source": None,
            "normal_source": None,
        }
        for key, slot in (("base", base_color_slot_info(material_json)), ("normal", normal_slot_info(material_json))):
            if slot is None:
                continue
            try:
                image, source = resolve_texture_image(document, buffers, base_dir, slot)
            except Exception as exc:
                lookup["errors"].append(
                    f"raw_gltf_texture_failed: material={entry['material_name'] or material_index} "
                    f"slot={slot.get('slot')}: {type(exc).__name__}: {exc}"
                )
                continue
            entry[f"{key}_image"] = image
            entry[f"{key}_source"] = source
        lookup["by_index"].append(entry)
        lookup["by_name"].setdefault(entry["material_name"], []).append(entry)
    return lookup


def raw_material_entry_for(lookup: Dict[str, Any], material_name: str, material_index: int) -> Optional[Dict[str, Any]]:
    by_name = lookup.get("by_name") or {}
    candidates = by_name.get(material_name) or []
    if len(candidates) == 1:
        return candidates[0]
    by_index = lookup.get("by_index") or []
    if 0 <= material_index < len(by_index):
        indexed = by_index[material_index]
        if indexed.get("material_name") == material_name:
            return indexed
    return None


def source_info_from_trimesh(attr: Optional[str]) -> Dict[str, Any]:
    return {"reader": "trimesh", "slot": "material_attribute", "attribute": attr}


def source_info_from_raw(source: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if source is None:
        return None
    info = dict(source)
    info["reader"] = "raw_gltf_json"
    return info


def add_texture_source_fields(pair_record: Dict[str, Any], prefix: str, source: Optional[Dict[str, Any]]) -> None:
    if not source:
        return
    pair_record[f"{prefix}_source_reader"] = source.get("reader")
    pair_record[f"{prefix}_source_slot"] = source.get("slot")
    if source.get("attribute") is not None:
        pair_record[f"{prefix}_source_attribute"] = source.get("attribute")
    if source.get("texture_index") is not None:
        pair_record[f"{prefix}_texture_index"] = source.get("texture_index")
    if source.get("image_index") is not None:
        pair_record[f"{prefix}_image_index"] = source.get("image_index")


def image_digest(image: Any) -> str:
    rgb = image.convert("RGB")
    digest = hashlib.sha256()
    digest.update(f"RGB:{rgb.size[0]}x{rgb.size[1]}".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def save_image(image: Any, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return str(destination)


def save_texture(texture: Any, destination: Path) -> Optional[str]:
    image = texture_to_image(texture)
    if image is None:
        return None
    return save_image(image, destination)


def image_size(path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def uv_mask_image_with_method(geometry: Any, size: Tuple[int, int]) -> Tuple[Optional[Any], Optional[str]]:
    """Rasterize UV faces into texture space and report the method used.

    Some Objaverse assets store a valid UV island shifted into another integer
    tile while preserving scale. We try raw UVs first, then shift the whole UV
    set back into the base tile, and finally try modulo wrapping.
    """

    from PIL import Image, ImageDraw
    import numpy as np

    uv = getattr(getattr(geometry, "visual", None), "uv", None)
    faces = getattr(geometry, "faces", None)
    if uv is None or faces is None:
        return None, None
    uv_array = np.asarray(uv, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if uv_array.ndim != 2 or uv_array.shape[1] < 2 or face_array.ndim != 2 or face_array.shape[1] < 3:
        return None, None
    if not np.isfinite(uv_array[:, :2]).all():
        return None, None

    width, height = size
    if width <= 0 or height <= 0:
        return None, None
    max_index = len(uv_array) - 1

    def draw_uv_mask(candidate_uv: Any) -> Optional[Any]:
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        drawn_faces = 0
        for face in face_array:
            if np.any(face[:3] < 0) or np.any(face[:3] > max_index):
                continue
            points = []
            for vertex_index in face[:3]:
                u, v = candidate_uv[int(vertex_index), :2]
                x = float(u) * (width - 1)
                y = (1.0 - float(v)) * (height - 1)
                points.append((x, y))
            draw.polygon(points, fill=255)
            drawn_faces += 1
        if drawn_faces == 0 or mask.getbbox() is None:
            return None
        return mask

    candidates: List[Tuple[str, Any]] = [("raw_uv", uv_array)]

    shifted_uv = uv_array.copy()
    shifted_uv[:, 0] = shifted_uv[:, 0] - np.floor(np.nanmin(shifted_uv[:, 0]))
    shifted_uv[:, 1] = shifted_uv[:, 1] - np.floor(np.nanmin(shifted_uv[:, 1]))
    candidates.append(("shifted_uv_tile", shifted_uv))

    wrapped_uv = uv_array.copy()
    wrapped_uv[:, 0] = np.mod(wrapped_uv[:, 0], 1.0)
    wrapped_uv[:, 1] = np.mod(wrapped_uv[:, 1], 1.0)
    candidates.append(("wrapped_uv_tile", wrapped_uv))

    for method, candidate_uv in candidates:
        mask = draw_uv_mask(candidate_uv)
        if mask is not None:
            return mask, method
    return None, None


def uv_mask_image(geometry: Any, size: Tuple[int, int]) -> Optional[Any]:
    mask, _ = uv_mask_image_with_method(geometry, size)
    return mask


def save_uv_mask(geometry: Any, destination: Path, size: Tuple[int, int]) -> Optional[str]:
    mask, _ = uv_mask_image_with_method(geometry, size)
    if mask is None:
        return None
    return save_image(mask, destination)


def clear_asset_extraction_dir(output_dir: Path, uid: str) -> Optional[str]:
    extraction_root = (output_dir / "extracted").resolve()
    asset_dir = (extraction_root / uid).resolve()
    if not asset_dir.exists():
        return None
    if asset_dir == extraction_root or extraction_root not in asset_dir.parents:
        return f"refusing_to_clear_unexpected_path: {asset_dir}"
    try:
        shutil.rmtree(asset_dir)
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def extract_pairs(uid: str, asset_path: Path, output_dir: Path, workspace: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    stats = {
        "materials_seen": 0,
        "materials_with_normal": 0,
        "materials_with_base_color": 0,
        "materials_with_texture_normal_pair": 0,
        "materials_with_uv_mask": 0,
        "uv_mask_methods": Counter(),
        "duplicate_texture_normal_instances": 0,
        "unique_texture_normal_pairs": 0,
        "pairs_written": 0,
        "errors": [],
    }
    try:
        materials = iter_scene_materials(asset_path)
    except Exception as exc:  # Keep one bad GLB from aborting the first-pull report.
        stats["errors"].append(f"load_failed: {type(exc).__name__}: {exc}")
        return pairs, stats

    from PIL import ImageChops

    raw_texture_lookup = load_raw_material_texture_lookup(asset_path)
    stats["errors"].extend(raw_texture_lookup.get("errors") or [])
    grouped_pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for index, (geometry_name, geometry, material) in enumerate(materials):
        stats["materials_seen"] += 1
        material_name = str(getattr(material, "name", "") or geometry_name or f"material_{index}")
        raw_entry = raw_material_entry_for(raw_texture_lookup, material_name, index)

        texture_image = None
        normal_image = None
        texture_source = None
        normal_source = None

        if raw_entry and raw_entry.get("base_image") is not None:
            texture_image = raw_entry["base_image"].copy()
            texture_source = source_info_from_raw(raw_entry.get("base_source"))
        else:
            texture, texture_attr = texture_from_attrs_with_name(material, BASE_COLOR_ATTRS)
            texture_image = texture_to_image(texture) if texture is not None else None
            if texture_image is not None:
                texture_source = source_info_from_trimesh(texture_attr)

        if raw_entry and raw_entry.get("normal_image") is not None:
            normal_image = raw_entry["normal_image"].copy()
            normal_source = source_info_from_raw(raw_entry.get("normal_source"))
        else:
            normal, normal_attr = texture_from_attrs_with_name(material, NORMAL_ATTRS)
            normal_image = texture_to_image(normal) if normal is not None else None
            if normal_image is not None:
                normal_source = source_info_from_trimesh(normal_attr)

        if normal_image is not None:
            stats["materials_with_normal"] += 1
        if texture_image is not None:
            stats["materials_with_base_color"] += 1
        if texture_image is None or normal_image is None:
            continue

        stats["materials_with_texture_normal_pair"] += 1
        texture_hash = image_digest(texture_image)
        normal_hash = image_digest(normal_image)
        key = (texture_hash, normal_hash)
        if key not in grouped_pairs:
            grouped_pairs[key] = {
                "order": len(grouped_pairs),
                "first_material_index": index,
                "first_material_name": material_name,
                "first_geometry_name": geometry_name,
                "material_indices": [],
                "material_names": set(),
                "geometry_names": set(),
                "texture_image": texture_image,
                "normal_image": normal_image,
                "texture_hash": texture_hash,
                "normal_hash": normal_hash,
                "texture_source": texture_source,
                "normal_source": normal_source,
                "uv_mask": None,
                "uv_mask_methods": set(),
            }
        else:
            stats["duplicate_texture_normal_instances"] += 1

        group = grouped_pairs[key]
        group["material_indices"].append(index)
        group["material_names"].add(material_name)
        group["geometry_names"].add(geometry_name)
        mask, mask_method = uv_mask_image_with_method(geometry, texture_image.size)
        if mask is None:
            stats["errors"].append(f"uv_mask_failed: {material_name}")
        else:
            stats["materials_with_uv_mask"] += 1
            stats["uv_mask_methods"][str(mask_method)] += 1
            group["uv_mask_methods"].add(str(mask_method))
            if group["uv_mask"] is None:
                group["uv_mask"] = mask
            else:
                group["uv_mask"] = ImageChops.lighter(group["uv_mask"], mask)

    stats["unique_texture_normal_pairs"] = len(grouped_pairs)
    if grouped_pairs:
        cleanup_error = clear_asset_extraction_dir(output_dir, uid)
        if cleanup_error:
            stats["errors"].append(f"stale_extracted_cleanup_failed: {cleanup_error}")
    for pair_index, group in enumerate(sorted(grouped_pairs.values(), key=lambda item: item["order"])):
        material_name = str(group["first_material_name"])
        safe_name = slugify(f"{pair_index}_{material_name}", fallback=f"material_{pair_index}")
        texture_path = output_dir / "extracted" / uid / f"{safe_name}_basecolor.png"
        normal_path = output_dir / "extracted" / uid / f"{safe_name}_normal.png"
        mask_path = output_dir / "extracted" / uid / f"{safe_name}_uvmask.png"
        saved_texture = save_image(group["texture_image"], texture_path)
        saved_normal = save_image(group["normal_image"], normal_path)
        saved_mask = save_image(group["uv_mask"], mask_path) if group["uv_mask"] is not None else None

        pair_id = f"{uid}:{pair_index}:{safe_name}"
        pair_record = {
            "pair_id": pair_id,
            "material_index": group["first_material_index"],
            "material_indices": group["material_indices"],
            "material_name": material_name,
            "material_names": sorted(group["material_names"]),
            "geometry_name": group["first_geometry_name"],
            "geometry_names": sorted(group["geometry_names"]),
            "source_material_count": len(group["material_indices"]),
            "texture_hash": group["texture_hash"],
            "normal_hash": group["normal_hash"],
            "texture_path": workspace_relative(Path(saved_texture), workspace),
            "normal_path": workspace_relative(Path(saved_normal), workspace),
            "target_type": "embedded_material_normal_map",
        }
        add_texture_source_fields(pair_record, "texture", group.get("texture_source"))
        add_texture_source_fields(pair_record, "normal", group.get("normal_source"))
        if saved_mask is not None:
            pair_record["mask_path"] = workspace_relative(Path(saved_mask), workspace)
            pair_record["mask_methods"] = sorted(group.get("uv_mask_methods") or [])
        pairs.append(pair_record)
    stats["uv_mask_methods"] = dict(stats["uv_mask_methods"])
    stats["pairs_written"] = len(pairs)
    return pairs, stats


def build_asset_record(
    asset_index: int,
    total_assets: int,
    row: Dict[str, Any],
    asset_path: Optional[str],
    download_error: Optional[str],
    copy_delete_error: Optional[str],
    output_dir: str,
    workspace: str,
    keep_downloaded_copy: bool,
    delete_original_after_copy: bool,
    do_extract: bool,
) -> Tuple[int, Dict[str, Any]]:
    uid = str(row["UID"])
    output_dir_path = Path(output_dir)
    workspace_path = Path(workspace)
    record: Dict[str, Any] = {
        "asset_index": asset_index,
        "total_assets": total_assets,
        "uid": uid,
        "metadata": row,
        "asset_path": asset_path,
        "download_status": "available" if asset_path else ("failed" if download_error else "not_downloaded"),
        "download_error": download_error,
        "asset_copy_delete_error": copy_delete_error,
        "extraction_status": "not_requested",
        "pairs": [],
        "extraction": {},
    }

    local_asset_path = asset_path
    if local_asset_path:
        local_asset_path, delete_error = copy_asset_if_requested(
            uid,
            local_asset_path,
            output_dir_path,
            keep_downloaded_copy,
            delete_original_after_copy,
        )
        record["asset_path"] = workspace_relative(Path(local_asset_path), workspace_path)
        record["asset_copy_delete_error"] = delete_error or copy_delete_error

    if do_extract and local_asset_path:
        pairs, stats = extract_pairs(uid, Path(local_asset_path), output_dir_path, workspace_path)
        record["pairs"] = pairs
        record["extraction"] = stats
        if pairs:
            record["extraction_status"] = "pairs_extracted"
        elif stats.get("materials_with_normal"):
            record["extraction_status"] = "normal_without_basecolor_pair"
        elif stats.get("errors"):
            record["extraction_status"] = "failed"
        else:
            record["extraction_status"] = "no_embedded_normal"
    elif do_extract and not local_asset_path:
        record["extraction_status"] = "missing_asset"

    return asset_index, record


def write_uids(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(str(row["UID"]) + "\n")


def main() -> None:
    args = parse_args()
    workspace = Path.cwd()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.delete_original_after_copy and not args.keep_downloaded_copy:
        raise SystemExit("--delete-original-after-copy requires --keep-downloaded-copy")
    if args.download_timeout_seconds < 0:
        raise SystemExit("--download-timeout-seconds must be >= 0")
    if args.download_processes <= 0:
        raise SystemExit("--download-processes must be positive")
    if args.uid_download_workers <= 0:
        raise SystemExit("--uid-download-workers must be positive")
    if args.asset_batch_size <= 0:
        raise SystemExit("--asset-batch-size must be positive")
    if args.uid_download_workers > 1 and args.download_processes > 1:
        log(
            "Warning: --uid-download-workers and --download-processes multiply together. "
            "For high-throughput runs, prefer --uid-download-workers > 1 with --download-processes 1."
        )
    objaverse_cache_dir = args.objaverse_cache_dir.expanduser().resolve() if args.objaverse_cache_dir else None
    if objaverse_cache_dir is not None:
        objaverse_cache_dir.mkdir(parents=True, exist_ok=True)

    selected = select_rows(read_jsonl(args.candidate_jsonl), args.sample_size, args.seed, args.min_score)
    selected_uids = [str(row["UID"]) for row in selected]
    log(f"Selected {len(selected)} UIDs from {args.candidate_jsonl}.")
    write_jsonl(args.output_dir / "selected_metadata.jsonl", selected)
    write_uids(args.output_dir / "selected_uids.txt", selected)

    downloaded_cache_path = args.download_cache_json or (args.output_dir / "downloaded_assets.json")
    failed_cache_path = args.failed_download_json or (args.output_dir / "failed_downloads.json")
    copy_delete_error_path = args.copy_delete_error_json or (args.output_dir / "asset_copy_delete_errors.json")
    processed_uids_path = args.processed_uids_jsonl or (args.output_dir / "processed_uids.jsonl")
    supplied_asset_map = existing_asset_map(load_asset_map(args.asset_map_json))
    downloaded_cache = existing_asset_map(load_asset_map(downloaded_cache_path))
    failed_cache = load_asset_map(failed_cache_path)
    copy_delete_errors = load_asset_map(copy_delete_error_path)
    if len(downloaded_cache) != len(load_asset_map(downloaded_cache_path)):
        write_json_map(downloaded_cache_path, downloaded_cache)

    resume_processed = args.extract and not args.no_resume_processed_uids
    processed_records: Dict[str, Dict[str, Any]] = {}
    processed_bad_lines = 0
    processed_invalid_records = 0
    resumed_processed_count = 0
    if resume_processed:
        processed_records, processed_bad_lines, processed_invalid_records = load_processed_records(
            processed_uids_path,
            workspace,
        )
        if processed_records:
            log(f"Loaded {len(processed_records)} reusable processed UID records from {processed_uids_path}.")
        if processed_bad_lines or processed_invalid_records:
            log(
                f"Ignored processed checkpoint entries: "
                f"bad_lines={processed_bad_lines}, missing_files={processed_invalid_records}."
            )

    manifest_by_index: Dict[int, Dict[str, Any]] = {}
    extraction_counts: Counter[str] = Counter()
    extract_processes_effective = args.extract_processes if args.extract else 0
    extract_parallel_fallback = False
    processed_asset_delete_errors: Dict[str, str] = {}

    def finish_record(asset_index: int, record: Dict[str, Any]) -> None:
        manifest_by_index[asset_index] = record
        extraction_counts[str(record.get("extraction_status", "unknown"))] += 1
        append_processed_record(processed_uids_path, record)
        if args.delete_assets_after_extract:
            delete_asset_after_extract(record, args.output_dir, workspace, objaverse_cache_dir)
            if record.get("asset_delete_after_extract_error"):
                processed_asset_delete_errors[str(record["uid"])] = str(record["asset_delete_after_extract_error"])
            else:
                processed_asset_delete_errors.pop(str(record["uid"]), None)
            manifest_by_index[asset_index] = record
            append_processed_record(processed_uids_path, record)

    total_chunks = max(1, (len(selected) + args.asset_batch_size - 1) // args.asset_batch_size)
    for chunk_number, chunk_start in enumerate(range(0, len(selected), args.asset_batch_size), start=1):
        chunk_rows = selected[chunk_start : chunk_start + args.asset_batch_size]
        chunk_indices = range(chunk_start + 1, chunk_start + 1 + len(chunk_rows))
        chunk_uids = [str(row["UID"]) for row in chunk_rows]
        asset_map = {**downloaded_cache, **supplied_asset_map}
        chunk_asset_map = {uid: asset_map[uid] for uid in chunk_uids if uid in asset_map}
        download_failures: Dict[str, str] = {
            uid: error for uid, error in failed_cache.items() if uid in chunk_uids and uid not in chunk_asset_map
        }
        if args.download:
            missing = [uid for uid in chunk_uids if uid not in chunk_asset_map]
            if not args.retry_failed_downloads:
                missing = [uid for uid in missing if uid not in failed_cache]
            skipped_failed = [
                uid for uid in chunk_uids if uid not in chunk_asset_map and uid in failed_cache and not args.retry_failed_downloads
            ]
            log(
                f"Chunk {chunk_number}/{total_chunks}: "
                f"{len(chunk_rows)} selected, {len(chunk_asset_map)} cached/supplied, "
                f"{len(skipped_failed)} known failed skipped, {len(missing)} queued for download."
            )
            if missing:
                downloaded_assets, _ = download_assets(
                    missing,
                    args.download_processes,
                    args.uid_download_workers,
                    args.download_retries,
                    args.download_timeout_seconds,
                    args.fail_on_download_error,
                    downloaded_cache,
                    failed_cache,
                    copy_delete_errors,
                    downloaded_cache_path,
                    failed_cache_path,
                    copy_delete_error_path,
                    args.output_dir,
                    workspace,
                    args.keep_downloaded_copy,
                    args.delete_original_after_copy,
                    objaverse_cache_dir,
                )
                chunk_asset_map.update({uid: path for uid, path in downloaded_assets.items() if uid in chunk_uids})
                download_failures = {
                    uid: error for uid, error in failed_cache.items() if uid in chunk_uids and uid not in chunk_asset_map
                }

        tasks = []
        for asset_index, row in zip(chunk_indices, chunk_rows):
            uid = str(row["UID"])
            current_asset_path = chunk_asset_map.get(uid)
            processed_record = processed_records.get(uid) if resume_processed else None
            if processed_record and not (current_asset_path and processed_record.get("extraction_status") == "missing_asset"):
                processed_record["asset_index"] = asset_index
                processed_record["total_assets"] = len(selected)
                manifest_by_index[asset_index] = processed_record
                extraction_counts[str(processed_record.get("extraction_status", "unknown"))] += 1
                resumed_processed_count += 1
                continue
            tasks.append(
                (
                    asset_index,
                    len(selected),
                    row,
                    current_asset_path,
                    download_failures.get(uid),
                    copy_delete_errors.get(uid),
                    str(args.output_dir),
                    str(workspace),
                    args.keep_downloaded_copy,
                    args.delete_original_after_copy,
                    args.extract,
                )
            )
        if not tasks:
            log(f"Chunk {chunk_number}/{total_chunks}: all {len(chunk_rows)} UIDs already processed.")
            continue
        if resumed_processed_count:
            log(f"Resumed {resumed_processed_count} processed UIDs so far; {len(tasks)} UIDs remain in this chunk.")

        if args.extract and tasks and args.extract_processes > 1:
            log(f"Chunk {chunk_number}/{total_chunks}: extracting with {args.extract_processes} CPU worker processes...")
            try:
                with ProcessPoolExecutor(max_workers=args.extract_processes) as executor:
                    future_to_index = {executor.submit(build_asset_record, *task): task[0] for task in tasks}
                    for future in as_completed(future_to_index):
                        asset_index, record = future.result()
                        finish_record(asset_index, record)
                        stats = record.get("extraction") or {}
                        log(
                            f"Extracted {asset_index}/{len(selected)} UID={record['uid']} "
                            f"-> {record['extraction_status']} pairs={len(record.get('pairs') or [])} "
                            f"materials={stats.get('materials_seen', 0)} "
                            f"normals={stats.get('materials_with_normal', 0)} "
                            f"unique_pairs={stats.get('unique_texture_normal_pairs', 0)} "
                            f"duplicates={stats.get('duplicate_texture_normal_instances', 0)} "
                            f"masks={stats.get('materials_with_uv_mask', 0)}"
                        )
            except Exception as exc:
                log(
                    f"Parallel extraction failed before completion "
                    f"({type(exc).__name__}: {exc}). Falling back to sequential extraction."
                )
                extract_processes_effective = 1
                extract_parallel_fallback = True
                completed_indices = set(manifest_by_index)
                tasks = [task for task in tasks if task[0] not in completed_indices]
            else:
                tasks = [task for task in tasks if task[0] not in manifest_by_index]

        if tasks:
            if args.extract:
                log(
                    f"Chunk {chunk_number}/{total_chunks}: "
                    f"extracting {len(tasks)} remaining UIDs sequentially with 1 CPU worker process..."
                )
            for task in tasks:
                asset_index, _, row, asset_path, _, _, _, _, _, _, _ = task
                uid = str(row["UID"])
                if args.extract:
                    log(
                        f"Extracting {asset_index}/{len(selected)} UID={uid} "
                        f"status={'available' if asset_path else 'missing_asset'}"
                    )
                asset_index, record = build_asset_record(*task)
                finish_record(asset_index, record)
                if args.extract:
                    stats = record.get("extraction") or {}
                    log(
                        f"  -> {record['extraction_status']} "
                        f"pairs={len(record.get('pairs') or [])} "
                        f"materials={stats.get('materials_seen', 0)} "
                        f"normals={stats.get('materials_with_normal', 0)} "
                        f"unique_pairs={stats.get('unique_texture_normal_pairs', 0)} "
                        f"duplicates={stats.get('duplicate_texture_normal_instances', 0)} "
                        f"masks={stats.get('materials_with_uv_mask', 0)}"
                    )

    manifest_rows = [manifest_by_index[index] for index in sorted(manifest_by_index)]
    write_json_map(downloaded_cache_path, downloaded_cache)
    final_available_uids = {
        str(row.get("uid")) for row in manifest_rows if row.get("download_status") == "available"
    }
    final_download_failures = {
        uid: error for uid, error in failed_cache.items() if uid in selected_uids and uid not in final_available_uids
    }

    manifest_path = args.output_dir / "pair_manifest.jsonl"
    write_jsonl(manifest_path, manifest_rows)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_jsonl": str(args.candidate_jsonl),
        "sample_size_requested": args.sample_size,
        "selected_count": len(selected),
        "seed": args.seed,
        "min_score": args.min_score,
        "reject_flags": list(DEFAULT_REJECT_FLAGS),
        "download_requested": args.download,
        "uid_download_workers": args.uid_download_workers if args.download else 0,
        "download_processes": args.download_processes if args.download else 0,
        "download_timeout_seconds": args.download_timeout_seconds,
        "objaverse_cache_dir": str(objaverse_cache_dir) if objaverse_cache_dir else None,
        "asset_batch_size": args.asset_batch_size,
        "asset_batch_count": total_chunks,
        "extract_requested": args.extract,
        "keep_downloaded_copy": args.keep_downloaded_copy,
        "delete_original_after_copy": args.delete_original_after_copy,
        "delete_assets_after_extract": args.delete_assets_after_extract,
        "extract_processes_requested": args.extract_processes if args.extract else 0,
        "extract_processes_effective": extract_processes_effective,
        "extract_parallel_fallback": extract_parallel_fallback,
        "download_cache_json": str(downloaded_cache_path),
        "failed_download_json": str(failed_cache_path),
        "copy_delete_error_json": str(copy_delete_error_path),
        "processed_uids_jsonl": str(processed_uids_path),
        "resume_processed_uids": resume_processed,
        "resumed_processed_uids": resumed_processed_count,
        "processed_checkpoint_bad_lines": processed_bad_lines,
        "processed_checkpoint_missing_files": processed_invalid_records,
        "retry_failed_downloads": args.retry_failed_downloads,
        "counts": {
            "assets_with_local_path": sum(1 for row in manifest_rows if row.get("asset_path")),
            "known_downloaded_assets": len(final_available_uids),
            "download_failed": sum(1 for row in manifest_rows if row.get("download_status") == "failed"),
            "asset_copy_delete_failed": sum(1 for row in manifest_rows if row.get("asset_copy_delete_error")),
            "assets_deleted_after_extract": sum(1 for row in manifest_rows if row.get("asset_deleted_after_extract")),
            "asset_delete_after_extract_failed": sum(
                1 for row in manifest_rows if row.get("asset_delete_after_extract_error")
            ),
            "assets_with_pairs": sum(1 for row in manifest_rows if row.get("pairs")),
            "pair_count": sum(len(row.get("pairs") or []) for row in manifest_rows),
            "extraction_status": dict(extraction_counts),
        },
        "download_failures": final_download_failures,
        "asset_copy_delete_errors": {
            uid: error for uid, error in copy_delete_errors.items() if uid in selected_uids
        },
        "asset_delete_after_extract_errors": processed_asset_delete_errors,
        "outputs": {
            "selected_metadata": str(args.output_dir / "selected_metadata.jsonl"),
            "selected_uids": str(args.output_dir / "selected_uids.txt"),
            "pair_manifest": str(manifest_path),
            "processed_uids": str(processed_uids_path),
        },
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"Wrote Stage 1 outputs to: {args.output_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
