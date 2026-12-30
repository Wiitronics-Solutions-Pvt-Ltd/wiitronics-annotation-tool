from __future__ import annotations

import base64
import json
import logging
import os
import random
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from sqlalchemy import text
from ultralytics import YOLO

from app.db.session import engine
from app.services.drive_storage import (
    ROOT_FOLDER_ID,
    create_trained_model_version_folder,
    download_drive_file_bytes,
    find_or_create_folder,
    get_drive_service,
    list_folder_files,
    make_drive_file_public_readonly,
    safe_name,
    upsert_bytes,
)
from app.services.trainers.apache_yolox_trainer import (
    evaluate_yolox_on_pairs,
    predict_yolox_on_image,
    train_yolox_cpu,
    train_yolox_gpu,
)
from app.services.trainers.excel_reporter import build_benchmark_excel_bytes
from app.services.trainers.kaggle_trainer import (
    has_kaggle_credentials,
    resolve_kaggle_credentials,
    run_kaggle_cloud_training,
)
from app.services.trainers.remote_cuda_trainer import (
    build_remote_cuda_dataset_zip,
    launch_remote_cuda_nohup,
    monitor_remote_cuda_nohup,
    restart_remote_cuda_from_last,
    stop_remote_cuda_nohup,
)
from app.services.trainers.ultralytics_trainer import (
    extract_ultralytics_val_metrics,
    measure_ultralytics_latency,
    train_ultralytics_cpu,
    train_ultralytics_gpu,
)

logger = logging.getLogger(__name__)

# Disable PyTorch NNPACK on CPUs without AVX2 (e.g., Intel Celeron J4125) to prevent log spam
if hasattr(torch.backends, "nnpack") and hasattr(torch.backends.nnpack, "set_flags"):
    try:
        torch.backends.nnpack.set_flags(False)
    except Exception as exc:
        logger.debug("Could not disable NNPACK flags: %s", exc)

APP_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_ROOT = BASE_DIR / "storage" / "training_studio"
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)

_active_training_ids: set[int] = set()
_active_training_lock = threading.Lock()

ALLOWED_ENGINES = {"ultralytics", "apache_yolox"}
ALLOWED_TRAINING_MODES = {"baseline", "incremental"}
ALLOWED_DEVICES = {"cpu", "gpu", "cloud", "remote_cuda", "kaggle"}
ALLOWED_PRECISIONS = {"fp32", "fp16"}
ALLOWED_OUTPUT_FORMATS = {"pt", "onnx", "both"}
ALLOWED_COLOR_MODES = {"rgb", "grayscale"}
ALLOWED_VARIANTS = {
    "nano",
    "tiny",
    "small",
    "medium",
    "large",
    "xlarge",
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo11l",
    "yolo11x",
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _append_live_log(version_id: int, line: str) -> None:
    """Append a timestamped log line into live_log for the frontend terminal."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{stamp}] {line}"
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE admin_training_version_table
                    SET live_log = CASE
                        WHEN live_log IS NULL OR live_log = '' THEN :entry
                        ELSE CONCAT(live_log, '\n', :entry)
                    END
                    WHERE version_id = :vid
                    """
                ),
                {"entry": entry, "vid": version_id},
            )
    except Exception as exc:
        logger.debug("Could not append live_log for version %s: %s", version_id, exc)


def _sync_remote_live_log(version_id: int, backend_header: str, remote_tail: str) -> None:
    """Store combined backend setup header + live Jetson train.log tail in live_log."""
    combined = f"{backend_header}\n\n--- Jetson CUDA Terminal (train.log) ---\n{remote_tail}".strip()
    try:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE admin_training_version_table SET live_log = :log WHERE version_id = :vid"),
                {"log": combined, "vid": version_id},
            )
    except Exception as exc:
        logger.debug("Could not sync remote live_log for version %s: %s", version_id, exc)


def recover_interrupted_training_jobs() -> None:
    """Mark stale local jobs as failed on startup, while preserving remote CUDA nohup jobs."""
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE admin_training_version_table
                    SET status = 'failed',
                        progress_pct = 0,
                        status_message = 'Training interrupted by server restart or crash.',
                        error_message = COALESCE(error_message, 'Training process was interrupted before completion.')
                    WHERE status IN ('queued', 'running')
                      AND (device_mode <> 'remote_cuda' OR remote_pid IS NULL)
                    """
                )
            )
            remote_rows = (
                conn.execute(
                    text(
                        """
                        SELECT version_id, remote_cuda_host
                        FROM admin_training_version_table
                        WHERE status IN ('queued', 'running')
                          AND device_mode = 'remote_cuda'
                          AND remote_pid IS NOT NULL
                        """
                    )
                )
                .mappings()
                .all()
            )
            for rr in remote_rows:
                vid = int(rr["version_id"])
                conn.execute(
                    text(
                        """
                        UPDATE admin_training_version_table
                        SET status = 'running',
                            status_message = 'Backend restarted; CUDA nohup job still running on Jetson. Click Reconnect if logs stop updating.'
                        WHERE version_id = :vid
                        """
                    ),
                    {"vid": vid},
                )
        # Auto-reconnect if env credentials are available
        env_user = os.getenv("REMOTE_CUDA_USER", "").strip()
        env_pass = os.getenv("REMOTE_CUDA_PASSWORD", "").strip()
        if env_user and env_pass:
            for rr in remote_rows:
                host = (rr.get("remote_cuda_host") or os.getenv("REMOTE_CUDA_HOST", "")).strip()
                if host:
                    try:
                        reconnect_remote_cuda_job(int(rr["version_id"]), host, env_user, env_pass)
                    except Exception as rec_exc:
                        logger.warning("Auto-reconnect skipped for version %s: %s", rr["version_id"], rec_exc)
    except Exception as exc:
        logger.warning("Could not check interrupted training jobs at startup: %s", exc)


def get_hardware_info() -> dict[str, Any]:
    """Return host PyTorch CPU/GPU/Cloud capability details."""
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = None
    if cuda_ok:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception as exc:
            logger.debug("Could not query CUDA device name: %s", exc)
            gpu_name = "CUDA GPU (cuda:0)"
    return {
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "cpu_count": os.cpu_count() or 1,
        "cloud_supported": True,
        "kaggle_configured": has_kaggle_credentials(),
    }


def _normalize_class_key(value: str | None) -> str:
    return safe_name((value or "plates").strip().lower()) or "plates"


def _parse_project_classes_json(raw: Any, fallback_name: str) -> list[dict]:
    if raw:
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(parsed, list) and parsed:
                items = [
                    {
                        "class_index": int(c.get("class_index", c.get("class_id", i))),
                        "class_name": str(c.get("class_name", "")).strip() or f"class_{i}",
                    }
                    for i, c in enumerate(parsed)
                ]
                return sorted(items, key=lambda x: x["class_index"])
        except Exception as exc:
            logger.warning("Could not parse project_classes JSON: %s", exc)
    return [{"class_index": 0, "class_name": fallback_name}]


def _inspect_final_drive_folder(class_name: str) -> dict[str, Any]:
    """Read live image/label counts and matched pairs inside Drive admin/{class_name}/."""
    norm_class = _normalize_class_key(class_name)
    try:
        service = get_drive_service()
        admin_folder_id = find_or_create_folder(service, "admin", ROOT_FOLDER_ID)
        class_folders = (
            service.files()
            .list(
                q=(
                    f"name = '{norm_class}' and '{admin_folder_id}' in parents "
                    "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
                ),
                spaces="drive",
                pageSize=5,
                fields="files(id,name)",
            )
            .execute()
            .get("files", [])
        )

        if not class_folders:
            return {
                "folder_found": False,
                "folder_path": f"admin/{norm_class}",
                "images_count": 0,
                "labels_count": 0,
                "paired_count": 0,
                "pairs": [],
                "drive_classes": [],
            }

        class_folder_id = class_folders[0]["id"]
        subfolders = (
            service.files()
            .list(
                q=(
                    f"'{class_folder_id}' in parents "
                    "and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
                ),
                spaces="drive",
                pageSize=20,
                fields="files(id,name)",
            )
            .execute()
            .get("files", [])
        )
        sub_map = {sf["name"].lower(): sf["id"] for sf in subfolders if sf.get("name")}
        images_folder_id = sub_map.get("images")
        labels_folder_id = sub_map.get("labels")

        img_files = list_folder_files(service, images_folder_id) if images_folder_id else []
        lbl_files = list_folder_files(service, labels_folder_id) if labels_folder_id else []

        valid_imgs = [f for f in img_files if Path(f.get("name", "")).suffix.lower() in IMAGE_EXTS]
        valid_lbls = {
            Path(f.get("name", "")).stem: f
            for f in lbl_files
            if f.get("name", "").lower().endswith(".txt")
        }

        pairs = []
        for img_f in valid_imgs:
            stem = Path(img_f["name"]).stem
            lbl_f = valid_lbls.get(stem)
            if lbl_f:
                pairs.append(
                    {
                        "drive_file_id": img_f["id"],
                        "filename": img_f["name"],
                        "label_drive_file_id": lbl_f["id"],
                        "label_filename": lbl_f["name"],
                    }
                )

        drive_classes: list[dict] = []
        for rf in list_folder_files(service, class_folder_id):
            if rf.get("name") == "classes.json":
                try:
                    raw = download_drive_file_bytes(service, rf["id"])
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, list):
                        drive_classes = [
                            {
                                "class_index": int(item.get("class_index", idx)),
                                "class_name": str(item.get("class_name", "")),
                            }
                            for idx, item in enumerate(parsed)
                            if item.get("class_name")
                        ]
                except Exception as exc:
                    logger.debug("Could not read classes.json in admin/%s: %s", norm_class, exc)
                break

        return {
            "folder_found": True,
            "folder_path": f"admin/{norm_class}",
            "images_count": len(valid_imgs),
            "labels_count": len(valid_lbls),
            "paired_count": len(pairs),
            "pairs": pairs,
            "drive_classes": drive_classes,
        }
    except Exception as exc:
        logger.warning("Could not inspect Drive admin/%s folder: %s", norm_class, exc)
        return {
            "folder_found": False,
            "folder_path": f"admin/{norm_class}",
            "images_count": 0,
            "labels_count": 0,
            "paired_count": 0,
            "pairs": [],
            "drive_classes": [],
            "error": str(exc),
        }


def _collect_seen_drive_ids(class_name: str, before_version_number: int | None = None) -> set[str]:
    """Return all Drive image file IDs already covered by completed training versions."""
    query = """
        SELECT image_manifest_json
        FROM admin_training_version_table
        WHERE class_name = :cname AND status = 'completed'
    """
    params: dict[str, Any] = {"cname": class_name}
    if before_version_number is not None:
        query += " AND version_number < :vnum"
        params["vnum"] = before_version_number

    with engine.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()

    seen: set[str] = set()
    for pr in rows:
        if not pr.get("image_manifest_json"):
            continue
        try:
            manifest = json.loads(pr["image_manifest_json"])
            for item in manifest:
                if item.get("drive_file_id"):
                    seen.add(str(item["drive_file_id"]))
        except Exception as exc:
            logger.debug("Could not parse previous image manifest: %s", exc)
    return seen


def _serialize_version_row(vr: dict[str, Any]) -> dict[str, Any]:
    v = dict(vr)
    for dt_key in ("created_at", "completed_at"):
        if v.get(dt_key) and hasattr(v[dt_key], "isoformat"):
            v[dt_key] = v[dt_key].isoformat()
    for json_key in ("classes_json", "metrics_json", "project_ids_json"):
        if isinstance(v.get(json_key), str):
            try:
                v[json_key] = json.loads(v[json_key])
            except Exception as exc:
                logger.debug("JSON parse fallback for %s: %s", json_key, exc)
    v.pop("image_manifest_json", None)
    return v


def _pick_best_version(versions: list[dict[str, Any]]) -> dict[str, Any] | None:
    completed = [v for v in versions if v.get("status") == "completed" and v.get("map50") is not None]
    if not completed:
        return None
    best = max(
        completed,
        key=lambda v: (
            float(v.get("map50") or -1.0),
            float(v.get("accuracy") or -1.0),
            int(v.get("version_number") or 0),
        ),
    )
    return {
        "version_id": int(best["version_id"]),
        "version_number": int(best["version_number"]),
        "version_tag": best["version_tag"],
        "engine_type": best.get("engine_type", "ultralytics"),
        "training_mode": best.get("training_mode", "baseline"),
        "model_variant": best.get("model_variant"),
        "device_mode": best.get("device_mode"),
        "map50": best.get("map50"),
        "map50_95": best.get("map50_95"),
        "accuracy": best.get("accuracy"),
        "latency_ms": best.get("latency_ms"),
        "total_images": best.get("total_images"),
        "cumulative_images": best.get("cumulative_images") or best.get("total_images"),
        "completed_at": best.get("completed_at") or best.get("created_at"),
    }


def list_training_classes() -> list[dict[str, Any]]:
    """Aggregate all unique annotation classes with project counts, image totals, and best/latest versions."""
    with engine.connect() as conn:
        proj_rows = (
            conn.execute(
                text(
                    """
                    SELECT
                        p.admin_project_id,
                        p.class_type,
                        p.total_images,
                        p.project_classes,
                        (
                            SELECT COUNT(DISTINCT ia.image_id)
                            FROM admin_image_annotation_table ia
                            WHERE ia.admin_project_id = p.admin_project_id
                        ) AS annotated_images
                    FROM admin_project_table p
                    ORDER BY p.admin_project_id ASC
                    """
                )
            )
            .mappings()
            .all()
        )

        version_rows = (
            conn.execute(
                text(
                    """
                    SELECT *
                    FROM admin_training_version_table
                    ORDER BY class_name, version_number DESC
                    """
                )
            )
            .mappings()
            .all()
        )

        pool_rows = (
            conn.execute(
                text(
                    """
                    SELECT class_name, COUNT(*) AS pool_count
                    FROM admin_regression_pool_table
                    GROUP BY class_name
                    """
                )
            )
            .mappings()
            .all()
        )

    pool_by_class = {r["class_name"]: int(r["pool_count"]) for r in pool_rows}
    versions_by_class: dict[str, list[dict[str, Any]]] = {}
    for vr in version_rows:
        key = _normalize_class_key(vr["class_name"])
        versions_by_class.setdefault(key, []).append(_serialize_version_row(dict(vr)))

    grouped: dict[str, dict[str, Any]] = {}
    for pr in proj_rows:
        cname = _normalize_class_key(pr["class_type"])
        if cname not in grouped:
            grouped[cname] = {
                "class_name": cname,
                "class_schema": _parse_project_classes_json(pr.get("project_classes"), cname),
                "project_count": 0,
                "total_project_images": 0,
                "annotated_project_images": 0,
            }
        entry = grouped[cname]
        entry["project_count"] += 1
        entry["total_project_images"] += int(pr["total_images"] or 0)
        entry["annotated_project_images"] += int(pr["annotated_images"] or 0)

    for cname in versions_by_class:
        if cname not in grouped:
            grouped[cname] = {
                "class_name": cname,
                "class_schema": [{"class_index": 0, "class_name": cname}],
                "project_count": 0,
                "total_project_images": 0,
                "annotated_project_images": 0,
            }

    result = []
    for cname, item in sorted(grouped.items(), key=lambda kv: kv[0]):
        vlist = versions_by_class.get(cname, [])
        latest = None
        if vlist:
            v0 = vlist[0]
            latest = {
                "version_id": int(v0["version_id"]),
                "version_number": int(v0["version_number"]),
                "version_tag": v0["version_tag"],
                "engine_type": v0.get("engine_type", "ultralytics"),
                "training_mode": v0.get("training_mode", "baseline"),
                "total_images": int(v0["total_images"]),
                "cumulative_images": int(v0.get("cumulative_images") or v0["total_images"]),
                "map50": v0["map50"],
                "accuracy": v0["accuracy"],
                "latency_ms": v0["latency_ms"],
                "status": v0["status"],
                "created_at": v0.get("created_at"),
            }
        result.append(
            {
                **item,
                "version_count": len(vlist),
                "latest_version": latest,
                "best_version": _pick_best_version(vlist),
                "regression_pool_count": pool_by_class.get(cname, 0),
            }
        )

    return result


def get_class_training_detail(class_name: str, include_drive_stats: bool = True) -> dict[str, Any]:
    """Return full class metadata, Drive admin/{class_name} counts, version benchmarks, and regression pool."""
    norm_class = _normalize_class_key(class_name)

    with engine.connect() as conn:
        proj_rows = (
            conn.execute(
                text(
                    """
                    SELECT
                        p.admin_project_id AS project_id,
                        p.project_code,
                        p.project_name,
                        p.class_type,
                        p.total_images,
                        p.status,
                        p.project_classes,
                        (
                            SELECT COUNT(DISTINCT ia.image_id)
                            FROM admin_image_annotation_table ia
                            WHERE ia.admin_project_id = p.admin_project_id
                        ) AS annotated_images
                    FROM admin_project_table p
                    WHERE LOWER(TRIM(p.class_type)) = :cname
                    ORDER BY p.admin_project_id ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

        version_rows = (
            conn.execute(
                text(
                    """
                    SELECT *
                    FROM admin_training_version_table
                    WHERE class_name = :cname
                    ORDER BY version_number ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

        pool_slices = (
            conn.execute(
                text(
                    """
                    SELECT
                        source_version_id,
                        source_version_number,
                        COUNT(*) AS sample_count
                    FROM admin_regression_pool_table
                    WHERE class_name = :cname
                    GROUP BY source_version_id, source_version_number
                    ORDER BY source_version_number ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

        reg_runs = (
            conn.execute(
                text(
                    """
                    SELECT *
                    FROM admin_regression_run_table
                    WHERE class_name = :cname
                    ORDER BY run_id DESC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

    drive_info = (
        _inspect_final_drive_folder(norm_class)
        if include_drive_stats
        else {
            "folder_found": False,
            "folder_path": f"admin/{norm_class}",
            "images_count": 0,
            "labels_count": 0,
            "paired_count": 0,
            "pairs": [],
            "drive_classes": [],
        }
    )

    class_schema = drive_info.get("drive_classes") or (
        _parse_project_classes_json(proj_rows[0].get("project_classes"), norm_class)
        if proj_rows
        else [{"class_index": 0, "class_name": norm_class}]
    )

    projects = [
        {
            "project_id": int(r["project_id"]),
            "project_code": r["project_code"],
            "project_name": r["project_name"],
            "total_images": int(r["total_images"] or 0),
            "annotated_images": int(r["annotated_images"] or 0),
            "status": r["status"],
        }
        for r in proj_rows
    ]

    versions = [_serialize_version_row(dict(vr)) for vr in version_rows]
    best_version = _pick_best_version(versions)

    seen_ids = _collect_seen_drive_ids(norm_class) if include_drive_stats else set()
    new_untrained = (
        sum(1 for p in drive_info.get("pairs", []) if str(p["drive_file_id"]) not in seen_ids)
        if include_drive_stats
        else 0
    )

    latest_reg_by_ver: dict[int, dict[str, Any]] = {}
    for rr in reg_runs:
        vid = int(rr["version_id"])
        if vid in latest_reg_by_ver:
            continue
        item = dict(rr)
        if item.get("created_at") and hasattr(item["created_at"], "isoformat"):
            item["created_at"] = item["created_at"].isoformat()
        if isinstance(item.get("slice_breakdown_json"), str):
            try:
                item["slice_breakdown_json"] = json.loads(item["slice_breakdown_json"])
            except Exception as exc:
                logger.debug("Slice breakdown JSON fallback: %s", exc)
        item.pop("per_image_results_json", None)
        latest_reg_by_ver[vid] = item

    regression_runs_ordered = sorted(latest_reg_by_ver.values(), key=lambda x: x.get("version_tag", ""))
    total_pool = sum(int(s["sample_count"]) for s in pool_slices)

    return {
        "class_name": norm_class,
        "classes": class_schema,
        "project_count": len(projects),
        "total_project_images": sum(p["total_images"] for p in projects),
        "annotated_project_images": sum(p["annotated_images"] for p in projects),
        "projects": projects,
        "drive_stats": {
            "folder_found": drive_info["folder_found"],
            "folder_path": drive_info["folder_path"],
            "images_count": drive_info["images_count"],
            "labels_count": drive_info["labels_count"],
            "paired_count": drive_info["paired_count"],
            "new_untrained_count": new_untrained,
        },
        "hardware": get_hardware_info(),
        "versions": versions,
        "best_version": best_version,
        "regression_pool": {
            "total_samples": total_pool,
            "slices": [
                {
                    "source_version_id": int(s["source_version_id"]),
                    "source_version_number": int(s["source_version_number"]),
                    "version_tag": f"version_{int(s['source_version_number'])}",
                    "sample_count": int(s["sample_count"]),
                }
                for s in pool_slices
            ],
        },
        "regression_runs": regression_runs_ordered,
    }


def _update_version_row(version_id: int, fields: dict[str, Any]) -> None:
    if not fields:
        return
    assignments = ", ".join(f"{k} = :{k}" for k in fields)
    params = dict(fields)
    params["version_id"] = version_id
    with engine.begin() as conn:
        conn.execute(
            text(f"UPDATE admin_training_version_table SET {assignments} WHERE version_id = :version_id"),
            params,
        )


def _download_paired_dataset_to_cache(
    service: Any,
    class_name: str,
    pairs: list[dict],
) -> list[dict]:
    """Download Drive images (cached by file ID) and fresh YOLO .txt labels into local cache."""
    cache_dir = STORAGE_ROOT / "_cache" / class_name
    img_cache = cache_dir / "images"
    lbl_cache = cache_dir / "labels"
    img_cache.mkdir(parents=True, exist_ok=True)
    lbl_cache.mkdir(parents=True, exist_ok=True)

    resolved: list[dict] = []
    for p in pairs:
        fid = p["drive_file_id"]
        ext = Path(p["filename"]).suffix.lower() or ".jpg"
        local_img = img_cache / f"{fid}{ext}"
        if not local_img.exists() or local_img.stat().st_size == 0:
            raw_img = download_drive_file_bytes(service, fid)
            local_img.write_bytes(raw_img)

        local_lbl = lbl_cache / f"{fid}.txt"
        raw_lbl = download_drive_file_bytes(service, p["label_drive_file_id"])
        local_lbl.write_bytes(raw_lbl)

        resolved.append(
            {
                **p,
                "local_image_path": str(local_img),
                "local_label_path": str(local_lbl),
            }
        )
    return resolved


def _split_dataset_grouped(
    items: list[dict],
    train_pct: int,
    val_pct: int,
    test_pct: int,
    seed: int,
) -> dict[str, list[dict]]:
    """Split items keeping `_aug_` variants grouped with their original image."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        base_stem = Path(item["filename"]).stem.split("_aug_")[0]
        groups.setdefault(base_stem, []).append(item)

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    total = len(items)
    train_target = max(1, int(round(total * (train_pct / 100.0))))
    val_target = max(1 if val_pct > 0 else 0, int(round(total * (val_pct / 100.0))))
    if train_target + val_target >= total:
        val_target = max(1, min(val_target, total - 2)) if total >= 3 else 1
        train_target = max(1, total - val_target - (1 if test_pct > 0 and total >= 3 else 0))

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for key in keys:
        if len(splits["train"]) < train_target:
            splits["train"].extend(groups[key])
        elif len(splits["train"]) + len(splits["val"]) < train_target + val_target:
            splits["val"].extend(groups[key])
        else:
            splits["test"].extend(groups[key])

    if not splits["val"] and len(splits["train"]) > 1:
        splits["val"].append(splits["train"].pop())
    if test_pct > 0 and not splits["test"]:
        if len(splits["train"]) > 2:
            splits["test"].append(splits["train"].pop())
        elif splits["val"]:
            splits["test"] = list(splits["val"])
    if not splits["test"]:
        splits["test"] = list(splits["val"] or splits["train"])
    return splits


def _write_yolo_split_dir(
    dataset_dir: Path,
    splits: dict[str, list[dict]],
    class_schema: list[dict],
) -> tuple[Path, str, list[str]]:
    """Materialize local YOLO dataset folders + data.yaml for training/eval."""
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir, ignore_errors=True)
    for split_name in ("train", "val", "test"):
        (dataset_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(splits[split_name]):
            ext = Path(item["filename"]).suffix.lower() or ".jpg"
            stem = f"img_{idx:05d}_{item['drive_file_id'][:8]}"
            shutil.copy2(item["local_image_path"], dataset_dir / "images" / split_name / f"{stem}{ext}")
            shutil.copy2(item["local_label_path"], dataset_dir / "labels" / split_name / f"{stem}.txt")

    data_yaml_path = dataset_dir / "data.yaml"
    yaml_payload = {
        "path": str(dataset_dir),
        "train": "images/train",
        "val": "images/val" if splits["val"] else "images/train",
        "test": "images/test" if splits["test"] else ("images/val" if splits["val"] else "images/train"),
        "names": {int(c["class_index"]): str(c["class_name"]) for c in class_schema},
    }
    data_yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    eval_split = "test" if splits["test"] else ("val" if splits["val"] else "train")
    eval_paths = [item["local_image_path"] for item in (splits["test"] or splits["val"] or splits["train"])]
    return data_yaml_path, eval_split, eval_paths


def _prepare_yolo_eval_dir(eval_dir: Path, items: list[dict], class_schema: list[dict]) -> Path:
    if eval_dir.exists():
        shutil.rmtree(eval_dir, ignore_errors=True)
    img_dir = eval_dir / "images" / "val"
    lbl_dir = eval_dir / "labels" / "val"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(items):
        ext = Path(item["filename"]).suffix.lower() or ".jpg"
        stem = f"sample_{idx:05d}_{item['drive_file_id'][:8]}"
        shutil.copy2(item["local_image_path"], img_dir / f"{stem}{ext}")
        shutil.copy2(item["local_label_path"], lbl_dir / f"{stem}.txt")

    yaml_path = eval_dir / "data.yaml"
    yaml_payload = {
        "path": str(eval_dir),
        "train": "images/val",
        "val": "images/val",
        "names": {int(c["class_index"]): str(c["class_name"]) for c in class_schema},
    }
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def _ensure_local_version_weights(version_row: dict, artifact_col: str = "local_weights_path", drive_col: str = "drive_model_file_id", default_filename: str = "best.pt") -> str:
    local_p = version_row.get(artifact_col)
    if local_p and Path(local_p).is_file():
        return str(local_p)
    fid = version_row.get(drive_col)
    if not fid:
        raise ValueError(f"No {default_filename} found for {version_row.get('version_tag')}.")
    service = get_drive_service()
    target = STORAGE_ROOT / version_row["class_name"] / version_row["version_tag"] / default_filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(download_drive_file_bytes(service, fid))
    _update_version_row(int(version_row["version_id"]), {artifact_col: str(target)})
    return str(target)


def _evaluate_weights_on_pool(
    version_id: int,
    version_tag: str,
    class_name: str,
    weights_path: str,
    class_schema: list[dict],
    imgsz: int,
    device_arg: str,
    engine_type: str = "ultralytics",
    model_variant: str = "medium",
) -> dict[str, Any]:
    """Evaluate a trained Ultralytics or Apache-YOLOX model on the cumulative CTO regression pool."""
    with engine.connect() as conn:
        pool_rows = (
            conn.execute(
                text(
                    """
                    SELECT source_version_id, source_version_number, drive_file_id, label_drive_file_id, filename
                    FROM admin_regression_pool_table
                    WHERE class_name = :cname
                    ORDER BY source_version_number ASC, sample_id ASC
                    """
                ),
                {"cname": class_name},
            )
            .mappings()
            .all()
        )

    if not pool_rows:
        return {}

    service = get_drive_service()
    drive_info = _inspect_final_drive_folder(class_name)
    pair_by_fid = {p["drive_file_id"]: p for p in drive_info.get("pairs", [])}

    pool_pairs: list[dict] = []
    slice_map: dict[int, list[dict]] = {}
    for row in pool_rows:
        fid = row["drive_file_id"]
        matched = pair_by_fid.get(fid)
        lbl_fid = matched["label_drive_file_id"] if matched else row.get("label_drive_file_id")
        if not lbl_fid:
            continue
        pool_pairs.append(
            {
                "drive_file_id": fid,
                "filename": row["filename"],
                "label_drive_file_id": lbl_fid,
                "label_filename": f"{Path(row['filename']).stem}.txt",
                "source_version_number": int(row["source_version_number"]),
            }
        )

    if not pool_pairs:
        return {}

    cached_items = _download_paired_dataset_to_cache(service, class_name, pool_pairs)
    for item in cached_items:
        slice_map.setdefault(int(item["source_version_number"]), []).append(item)

    class_names = [str(c["class_name"]) for c in sorted(class_schema, key=lambda x: int(x["class_index"]))]
    eval_root = STORAGE_ROOT / class_name / "_eval" / f"{version_tag}_{int(time.time())}"
    try:
        if engine_type == "apache_yolox":
            res_all = evaluate_yolox_on_pairs(weights_path, cached_items, class_names, model_variant, imgsz)
            overall = res_all["metrics"]
            latency_ms = res_all["latency_ms"]
            avg_conf = res_all["avg_confidence"]
            total_dets = res_all["total_detections"]
            slice_breakdown = []
            for sv_num, s_items in sorted(slice_map.items()):
                s_eval = evaluate_yolox_on_pairs(weights_path, s_items, class_names, model_variant, imgsz)
                slice_breakdown.append(
                    {
                        "source_version_number": sv_num,
                        "version_tag": f"version_{sv_num}",
                        "sample_count": len(s_items),
                        **s_eval["metrics"],
                    }
                )
        else:
            full_yaml = _prepare_yolo_eval_dir(eval_root / "all", cached_items, class_schema)
            model = YOLO(weights_path)
            full_res = model.val(
                data=str(full_yaml),
                split="val",
                imgsz=imgsz,
                device=device_arg,
                workers=0,
                plots=False,
                verbose=False,
            )
            overall = extract_ultralytics_val_metrics(full_res)
            latency_ms = measure_ultralytics_latency(
                weights_path,
                [i["local_image_path"] for i in cached_items[:25]],
                imgsz,
                device_arg,
            )

            confs: list[float] = []
            total_dets = 0
            for p in [i["local_image_path"] for i in cached_items[:50]]:
                preds = model.predict(source=p, imgsz=imgsz, conf=0.25, device=device_arg, verbose=False)
                for r in preds:
                    if r.boxes is not None:
                        for b in r.boxes:
                            total_dets += 1
                            confs.append(float(b.conf[0].item()))
            avg_conf = round((sum(confs) / len(confs)) * 100.0, 2) if confs else 0.0

            slice_breakdown = []
            for sv_num, s_items in sorted(slice_map.items()):
                s_yaml = _prepare_yolo_eval_dir(eval_root / f"slice_v{sv_num}", s_items, class_schema)
                s_res = model.val(
                    data=str(s_yaml),
                    split="val",
                    imgsz=imgsz,
                    device=device_arg,
                    workers=0,
                    plots=False,
                    verbose=False,
                )
                s_metrics = extract_ultralytics_val_metrics(s_res)
                slice_breakdown.append(
                    {
                        "source_version_number": sv_num,
                        "version_tag": f"version_{sv_num}",
                        "sample_count": len(s_items),
                        **s_metrics,
                    }
                )

        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO admin_regression_run_table (
                        class_name, version_id, version_tag, pool_total_images,
                        slice_breakdown_json, accuracy, precision_score, recall_score,
                        map50, map50_95, latency_ms, avg_confidence, total_detections
                    ) VALUES (
                        :class_name, :version_id, :version_tag, :pool_total_images,
                        :slice_breakdown_json, :accuracy, :precision_score, :recall_score,
                        :map50, :map50_95, :latency_ms, :avg_confidence, :total_detections
                    )
                    """
                ),
                {
                    "class_name": class_name,
                    "version_id": version_id,
                    "version_tag": version_tag,
                    "pool_total_images": len(cached_items),
                    "slice_breakdown_json": json.dumps(slice_breakdown),
                    "accuracy": overall["accuracy"],
                    "precision_score": overall["precision_score"],
                    "recall_score": overall["recall_score"],
                    "map50": overall["map50"],
                    "map50_95": overall["map50_95"],
                    "latency_ms": latency_ms,
                    "avg_confidence": avg_conf,
                    "total_detections": total_dets,
                },
            )

        return {
            "version_id": version_id,
            "version_tag": version_tag,
            "pool_total_images": len(cached_items),
            "slice_breakdown": slice_breakdown,
            **overall,
            "latency_ms": latency_ms,
            "avg_confidence": avg_conf,
            "total_detections": total_dets,
        }
    finally:
        shutil.rmtree(eval_root, ignore_errors=True)


def _finalize_completed_version(
    *,
    service: Any,
    version_id: int,
    class_name: str,
    version_number: int,
    version_tag: str,
    engine_type: str,
    training_mode: str,
    parent_version_tag: str | None,
    model_variant: str,
    precision_mode: str,
    device_mode: str,
    epochs: int,
    imgsz: int,
    class_schema: list[dict],
    sample_source_pairs: list[dict],
    cumulative_manifest_pairs: list[dict],
    train_count: int,
    val_count: int,
    test_count: int,
    total_images_trained: int,
    new_images_count: int,
    cumulative_images: int,
    regression_sample_count: int,
    run_dir: Path,
    best_pt_path: Path,
    last_pt_path: Path | None,
    log_path: Path | None,
    onnx_path: Path | None,
    metrics: dict[str, float],
    latency_ms: float,
    epoch_history: list[dict[str, Any]] | None,
    eval_device_arg: str,
) -> dict[str, Any]:
    """Sample CTO regression pool, generate Excel benchmark, upload all artifacts to Drive, and mark completed."""
    _update_version_row(
        version_id,
        {
            "progress_pct": 88,
            "status_message": "Sampling CTO regression images & generating Excel benchmark...",
        },
    )

    if regression_sample_count > 0 and sample_source_pairs:
        with engine.connect() as conn:
            existing_pool_rows = (
                conn.execute(
                    text("SELECT drive_file_id FROM admin_regression_pool_table WHERE class_name = :cname"),
                    {"cname": class_name},
                )
                .scalars()
                .all()
            )
        existing_pool_ids = {str(x) for x in existing_pool_rows}
        pool_candidates = [p for p in sample_source_pairs if str(p["drive_file_id"]) not in existing_pool_ids]
        if not pool_candidates:
            pool_candidates = list(sample_source_pairs)
        take_n = min(regression_sample_count, len(pool_candidates))
        chosen = random.Random(100 + version_number).sample(pool_candidates, take_n) if take_n > 0 else []
        with engine.begin() as conn:
            for item in chosen:
                conn.execute(
                    text(
                        """
                        INSERT IGNORE INTO admin_regression_pool_table (
                            class_name, source_version_id, source_version_number,
                            drive_file_id, label_drive_file_id, filename
                        ) VALUES (
                            :class_name, :source_version_id, :source_version_number,
                            :drive_file_id, :label_drive_file_id, :filename
                        )
                        """
                    ),
                    {
                        "class_name": class_name,
                        "source_version_id": version_id,
                        "source_version_number": version_number,
                        "drive_file_id": item["drive_file_id"],
                        "label_drive_file_id": item["label_drive_file_id"],
                        "filename": item["filename"],
                    },
                )

    completed_iso = datetime.now(timezone.utc).isoformat()
    ordered_classes = sorted(class_schema, key=lambda x: int(x["class_index"]))
    classes_txt = "\n".join(str(c["class_name"]) for c in ordered_classes) + "\n"
    classes_json_bytes = json.dumps(ordered_classes, indent=2).encode("utf-8")

    # Query prior completed versions so Sheet 2 (All_Versions_History) shows complete timeline + ★ BEST
    with engine.connect() as conn:
        prior_rows = (
            conn.execute(
                text(
                    """
                    SELECT * FROM admin_training_version_table
                    WHERE class_name = :cname AND status = 'completed' AND version_id != :vid
                    ORDER BY version_number ASC
                    """
                ),
                {"cname": class_name, "vid": version_id},
            )
            .mappings()
            .all()
        )
    all_versions = [_serialize_version_row(dict(r)) for r in prior_rows]

    drive_folder_id, drive_folder_path = create_trained_model_version_folder(service, class_name, version_tag)
    current_summary = {
        "class_name": class_name,
        "version_id": version_id,
        "version_number": version_number,
        "version_tag": version_tag,
        "engine_type": engine_type,
        "engine_label": "Apache-2.0 (YOLOX)" if engine_type == "apache_yolox" else "Ultralytics",
        "training_mode": training_mode,
        "training_mode_label": "Incremental (+prev best.pt)" if training_mode == "incremental" else "Baseline (Full)",
        "parent_version_tag": parent_version_tag,
        "device_mode": device_mode,
        "model_variant": model_variant,
        "imgsz": imgsz,
        "precision_mode": precision_mode,
        "epochs": epochs,
        "total_images": total_images_trained,
        "new_images_count": new_images_count,
        "cumulative_images": cumulative_images,
        "train_count": train_count,
        "val_count": val_count,
        "test_count": test_count,
        "status": "completed",
        "drive_folder_path": drive_folder_path,
        "completed_at": completed_iso,
        "latency_ms": latency_ms,
        **metrics,
    }
    all_versions_for_excel = all_versions + [current_summary]
    excel_bytes = build_benchmark_excel_bytes(current_summary, all_versions_for_excel, epoch_history)
    excel_filename = f"{class_name}_{version_tag}_benchmark.xlsx"
    excel_path = run_dir / excel_filename
    excel_path.write_bytes(excel_bytes)

    metrics_payload = {
        **current_summary,
        "classes": ordered_classes,
        "epoch_history": epoch_history or [],
    }
    metrics_json_bytes = json.dumps(metrics_payload, indent=2).encode("utf-8")

    _update_version_row(
        version_id,
        {
            "progress_pct": 93,
            "status_message": f"Uploading weights, logs & Excel benchmark to Drive {drive_folder_path}...",
        },
    )

    drive_model_id = upsert_bytes(service, "best.pt", best_pt_path.read_bytes(), drive_folder_id)
    drive_last_id = (
        upsert_bytes(service, "last.pt", last_pt_path.read_bytes(), drive_folder_id)
        if last_pt_path and last_pt_path.is_file()
        else None
    )
    drive_log_id = (
        upsert_bytes(service, "train.log", log_path.read_bytes(), drive_folder_id, mime_type="text/plain")
        if log_path and log_path.is_file()
        else None
    )
    drive_classes_id = upsert_bytes(
        service,
        "classes.txt",
        classes_txt.encode("utf-8"),
        drive_folder_id,
        mime_type="text/plain",
    )
    upsert_bytes(service, "classes.json", classes_json_bytes, drive_folder_id, mime_type="application/json")
    drive_excel_id = upsert_bytes(
        service,
        excel_filename,
        excel_bytes,
        drive_folder_id,
        mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    drive_metrics_id = upsert_bytes(
        service,
        "metrics.json",
        metrics_json_bytes,
        drive_folder_id,
        mime_type="application/json",
    )
    drive_onnx_id = (
        upsert_bytes(service, "best.onnx", onnx_path.read_bytes(), drive_folder_id)
        if onnx_path and onnx_path.is_file()
        else None
    )

    manifest_compact = [
        {"drive_file_id": p["drive_file_id"], "filename": p["filename"]}
        for p in cumulative_manifest_pairs
    ]

    _update_version_row(
        version_id,
        {
            "status": "completed",
            "progress_pct": 100,
            "status_message": f"{version_tag} completed & saved to Drive {drive_folder_path}.",
            "new_images_count": new_images_count,
            "cumulative_images": cumulative_images,
            "train_count": train_count,
            "val_count": val_count,
            "test_count": test_count,
            "accuracy": metrics["accuracy"],
            "precision_score": metrics["precision_score"],
            "recall_score": metrics["recall_score"],
            "map50": metrics["map50"],
            "map50_95": metrics["map50_95"],
            "latency_ms": latency_ms,
            "drive_folder_id": drive_folder_id,
            "drive_folder_path": drive_folder_path,
            "drive_model_file_id": drive_model_id,
            "drive_last_model_file_id": drive_last_id,
            "drive_log_file_id": drive_log_id,
            "drive_classes_file_id": drive_classes_id,
            "drive_excel_file_id": drive_excel_id,
            "drive_metrics_file_id": drive_metrics_id,
            "drive_onnx_file_id": drive_onnx_id,
            "local_weights_path": str(best_pt_path),
            "local_last_weights_path": str(last_pt_path) if last_pt_path and last_pt_path.is_file() else None,
            "local_log_path": str(log_path) if log_path and log_path.is_file() else None,
            "local_excel_path": str(excel_path),
            "image_manifest_json": json.dumps(manifest_compact),
            "metrics_json": json.dumps(metrics_payload),
            "completed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        },
    )

    try:
        _evaluate_weights_on_pool(
            version_id=version_id,
            version_tag=version_tag,
            class_name=class_name,
            weights_path=str(best_pt_path),
            class_schema=class_schema,
            imgsz=imgsz,
            device_arg=eval_device_arg,
            engine_type=engine_type,
            model_variant=model_variant,
        )
    except Exception as reg_exc:
        logger.warning("Auto regression evaluation after training failed for %s: %s", version_tag, reg_exc)

    return get_training_job_status(version_id)


def _run_training_worker(
    version_id: int,
    class_name: str,
    version_number: int,
    version_tag: str,
    engine_type: str,
    training_mode: str,
    parent_version_tag: str | None,
    resume_weights_path: str | None,
    class_schema: list[dict],
    active_pairs: list[dict],
    all_pairs: list[dict],
    seen_drive_ids: set[str],
    train_pct: int,
    val_pct: int,
    test_pct: int,
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    output_format: str,
    color_mode: str,
    resume_from_last: bool,
    device_mode: str,
    regression_sample_count: int,
    cuda_host: str | None = None,
    cuda_username: str | None = None,
    cuda_password: str | None = None,
    kaggle_username: str | None = None,
    kaggle_key: str | None = None,
) -> None:
    """Background worker dispatching CPU/GPU/Remote-CUDA training to Ultralytics or Apache-2.0 YOLOX."""
    run_dir = STORAGE_ROOT / class_name / version_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = run_dir / "dataset"

    strategy_label = "Fine Tuning (prev best.pt + new images)" if training_mode == "incremental" else "Baseline (Full Dataset)"
    _append_live_log(version_id, f"Started Training {version_tag} for class '{class_name}'")
    _append_live_log(
        version_id,
        f"Config | Engine={engine_type} | Strategy={strategy_label} | Device={device_mode.upper()} | "
        f"Arch={model_variant} | Epochs={epochs} | ImgSz={imgsz} | Precision={precision_mode.upper()} | "
        f"Color={color_mode} | Output={output_format} | Split={train_pct}/{val_pct}/{test_pct}%",
    )

    try:
        _update_version_row(
            version_id,
            {
                "status": "running",
                "progress_pct": 5,
                "status_message": f"Downloading {len(active_pairs)} paired images & labels from Drive...",
            },
        )
        _append_live_log(version_id, f"Fetching {len(active_pairs)} paired images & labels from Google Drive...")
        service = get_drive_service()
        cached_pairs = _download_paired_dataset_to_cache(service, class_name, active_pairs)
        new_pairs = [p for p in cached_pairs if str(p["drive_file_id"]) not in seen_drive_ids]
        splits = _split_dataset_grouped(cached_pairs, train_pct, val_pct, test_pct, seed=42 + version_number)

        ordered_classes = sorted(class_schema, key=lambda x: int(x["class_index"]))
        class_names = [str(c["class_name"]) for c in ordered_classes]
        train_count = len(splits["train"])
        val_count = len(splits["val"])
        test_count = len(splits["test"])

        _update_version_row(
            version_id,
            {
                "progress_pct": 12,
                "train_count": train_count,
                "val_count": val_count,
                "test_count": test_count,
                "status_message": f"Starting {engine_type} on {device_mode.upper()} ({train_count}/{val_count}/{test_count} split)...",
            },
        )
        _append_live_log(version_id, f"Dataset split ready: {train_count} train / {val_count} val / {test_count} test")

        def _progress_cb(pct: int, msg: str) -> None:
            _update_version_row(version_id, {"progress_pct": pct, "status_message": msg[:500]})

        if device_mode == "kaggle":
            _progress_cb(15, "Preparing dataset bundle & train_cuda.py for Kaggle Cloud GPU...")
            _append_live_log(version_id, "Bundling dataset & train_cuda.py for Kaggle Cloud GPU...")
            zip_path, script_path = build_remote_cuda_dataset_zip(
                run_dir=run_dir,
                class_name=class_name,
                version_tag=version_tag,
                engine_type=engine_type,
                training_mode=training_mode,
                model_variant=model_variant,
                precision_mode=precision_mode,
                output_format=output_format,
                color_mode=color_mode,
                epochs=epochs,
                imgsz=imgsz,
                class_names=class_names,
                splits=splits,
                resume_weights_path=resume_weights_path,
                resume_from_last=resume_from_last,
            )
            ku, kk = resolve_kaggle_credentials(kaggle_username, kaggle_key)
            result = run_kaggle_cloud_training(
                kaggle_username=ku,
                kaggle_key=kk,
                class_name=class_name,
                version_tag=version_tag,
                engine_type=engine_type,
                zip_path=zip_path,
                script_path=script_path,
                run_dir=run_dir,
                progress_cb=_progress_cb,
                log_cb=lambda m: _append_live_log(version_id, m),
            )
            if engine_type == "ultralytics":
                _write_yolo_split_dir(dataset_dir, splits, ordered_classes)
            eval_device_arg = "cpu"
        elif device_mode == "remote_cuda":
            _progress_cb(15, "Bundling dataset & config.json for Remote CUDA...")
            _append_live_log(version_id, "Bundling dataset & creating config.json + train_cuda.py...")
            zip_path, script_path = build_remote_cuda_dataset_zip(
                run_dir=run_dir,
                class_name=class_name,
                version_tag=version_tag,
                engine_type=engine_type,
                training_mode=training_mode,
                model_variant=model_variant,
                precision_mode=precision_mode,
                output_format=output_format,
                color_mode=color_mode,
                epochs=epochs,
                imgsz=imgsz,
                class_names=class_names,
                splits=splits,
                resume_weights_path=resume_weights_path,
                resume_from_last=resume_from_last,
            )
            _append_live_log(version_id, f"Uploading {zip_path.name} and {script_path.name} to Google Drive...")
            ver_folder_id, _ = create_trained_model_version_folder(service, class_name, version_tag)
            bundle_drive_id = upsert_bytes(
                service,
                zip_path.name,
                zip_path.read_bytes(),
                ver_folder_id,
                "application/zip",
            )
            script_drive_id = upsert_bytes(
                service,
                script_path.name,
                script_path.read_bytes(),
                ver_folder_id,
                "text/x-python",
            )
            make_drive_file_public_readonly(service, bundle_drive_id)
            make_drive_file_public_readonly(service, script_drive_id)
            _update_version_row(
                version_id,
                {
                    "drive_bundle_file_id": bundle_drive_id,
                    "drive_script_file_id": script_drive_id,
                    "remote_cuda_host": cuda_host,
                },
            )
            _append_live_log(
                version_id,
                f"Drive IDs saved | script={script_drive_id} | bundle={bundle_drive_id}",
            )
            _append_live_log(version_id, f"Connecting via SSH to {cuda_username}@{cuda_host}...")
            remote_pid = launch_remote_cuda_nohup(
                host=str(cuda_host),
                username=str(cuda_username),
                password=str(cuda_password),
                class_name=class_name,
                script_drive_id=script_drive_id,
                bundle_drive_id=bundle_drive_id,
                log_cb=lambda m: _append_live_log(version_id, m),
                local_script_path=script_path,
                local_zip_path=zip_path,
                resume_from_last=resume_from_last,
            )
            _update_version_row(version_id, {"remote_pid": remote_pid})

            with engine.connect() as conn:
                hdr_row = conn.execute(
                    text("SELECT live_log FROM admin_training_version_table WHERE version_id = :vid"),
                    {"vid": version_id},
                ).scalar()
            backend_header = str(hdr_row or "")

            result = monitor_remote_cuda_nohup(
                host=str(cuda_host),
                username=str(cuda_username),
                password=str(cuda_password),
                class_name=class_name,
                remote_pid=remote_pid,
                run_dir=run_dir,
                progress_cb=_progress_cb,
                log_sync_cb=lambda tail: _sync_remote_live_log(version_id, backend_header, tail),
            )
            if engine_type == "ultralytics":
                _write_yolo_split_dir(dataset_dir, splits, ordered_classes)
            eval_device_arg = "cpu"
        elif engine_type == "apache_yolox":
            runner = train_yolox_gpu if device_mode == "gpu" else train_yolox_cpu
            result = runner(
                run_dir=run_dir,
                splits=splits,
                class_names=class_names,
                epochs=epochs,
                imgsz=imgsz,
                model_variant=model_variant,
                precision_mode=precision_mode,
                training_mode=training_mode,
                resume_weights_path=resume_weights_path,
                progress_cb=_progress_cb,
            )
            eval_device_arg = "0" if (device_mode == "gpu" and torch.cuda.is_available()) else "cpu"
        else:
            data_yaml_path, eval_split, eval_paths = _write_yolo_split_dir(dataset_dir, splits, ordered_classes)
            runner = train_ultralytics_gpu if device_mode == "gpu" else train_ultralytics_cpu
            result = runner(
                run_dir=run_dir,
                data_yaml=data_yaml_path,
                eval_split=eval_split,
                eval_image_paths=eval_paths,
                train_count=train_count,
                epochs=epochs,
                imgsz=imgsz,
                model_variant=model_variant,
                precision_mode=precision_mode,
                training_mode=training_mode,
                models_dir=APP_DIR / "models",
                resume_weights_path=resume_weights_path,
                progress_cb=_progress_cb,
            )
            eval_device_arg = "0" if (device_mode == "gpu" and torch.cuda.is_available()) else "cpu"

        active_ids = {str(p["drive_file_id"]) for p in cached_pairs}
        cumulative_ids = seen_drive_ids | active_ids
        all_by_id = {str(p["drive_file_id"]): p for p in all_pairs}
        cumulative_manifest = [
            all_by_id.get(fid, {"drive_file_id": fid, "filename": fid})
            for fid in sorted(cumulative_ids)
        ]

        _finalize_completed_version(
            service=service,
            version_id=version_id,
            class_name=class_name,
            version_number=version_number,
            version_tag=version_tag,
            engine_type=engine_type,
            training_mode=training_mode,
            parent_version_tag=parent_version_tag,
            model_variant=model_variant,
            precision_mode=precision_mode,
            device_mode=device_mode,
            epochs=epochs,
            imgsz=imgsz,
            class_schema=ordered_classes,
            sample_source_pairs=new_pairs if new_pairs else cached_pairs,
            cumulative_manifest_pairs=cumulative_manifest,
            train_count=train_count,
            val_count=val_count,
            test_count=test_count,
            total_images_trained=len(cached_pairs),
            new_images_count=len(new_pairs),
            cumulative_images=len(cumulative_ids),
            regression_sample_count=regression_sample_count,
            run_dir=run_dir,
            best_pt_path=result["best_pt_path"],
            last_pt_path=result.get("last_pt_path"),
            log_path=result.get("log_path"),
            onnx_path=result.get("onnx_path"),
            metrics=result["metrics"],
            latency_ms=result["latency_ms"],
            epoch_history=result.get("epoch_history"),
            eval_device_arg=eval_device_arg,
        )
    except Exception as exc:
        logger.exception("Training worker failed for %s (%s)", class_name, version_tag)
        _append_live_log(version_id, f"ERROR: {exc}")
        _update_version_row(
            version_id,
            {
                "status": "failed",
                "status_message": f"Training failed: {str(exc)[:420]}",
                "error_message": str(exc),
            },
        )
    finally:
        with _active_training_lock:
            _active_training_ids.discard(version_id)


def start_training_job(
    class_name: str,
    admin_id: int | None,
    train_pct: int,
    val_pct: int,
    test_pct: int,
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    device_mode: str,
    device_confirmed: bool,
    regression_sample_count: int,
    engine_type: str = "ultralytics",
    training_mode: str = "baseline",
    output_format: str = "pt",
    color_mode: str = "rgb",
    resume_from_last: bool = True,
    cuda_host: str | None = None,
    cuda_username: str | None = None,
    cuda_password: str | None = None,
    kaggle_username: str | None = None,
    kaggle_key: str | None = None,
) -> dict[str, Any]:
    """Validate training configuration, handle baseline vs fine-tuning & CPU/GPU/Cloud/Remote-CUDA dispatch."""
    norm_class = _normalize_class_key(class_name)
    engine_norm = (engine_type or "ultralytics").strip().lower()
    mode_norm = (training_mode or "baseline").strip().lower()
    device_norm = (device_mode or "cpu").strip().lower()
    prec_norm = (precision_mode or "fp32").strip().lower()
    out_fmt_norm = (output_format or "pt").strip().lower()
    color_norm = (color_mode or "rgb").strip().lower()
    variant_norm = (model_variant or "medium").strip().lower()

    if engine_norm not in ALLOWED_ENGINES:
        raise ValueError(f"Unsupported engine_type '{engine_type}'. Choose 'ultralytics' or 'apache_yolox'.")
    if mode_norm not in ALLOWED_TRAINING_MODES:
        raise ValueError(f"Unsupported training_mode '{training_mode}'. Choose 'baseline' or 'incremental'.")
    if device_norm not in ALLOWED_DEVICES:
        raise ValueError("Compute device must be 'cpu', 'gpu', 'cloud', 'remote_cuda', or 'kaggle'.")
    if device_norm == "kaggle":
        resolve_kaggle_credentials(kaggle_username, kaggle_key)
    if out_fmt_norm not in ALLOWED_OUTPUT_FORMATS:
        raise ValueError("Output format must be 'pt', 'onnx', or 'both'.")
    if color_norm not in ALLOWED_COLOR_MODES:
        raise ValueError("Color mode must be 'rgb' or 'grayscale'.")
    resolved_cuda_host = (cuda_host or os.getenv("REMOTE_CUDA_HOST", "")).strip()
    resolved_cuda_user = (cuda_username or os.getenv("REMOTE_CUDA_USER", "")).strip()
    resolved_cuda_pass = (cuda_password or os.getenv("REMOTE_CUDA_PASSWORD", "")).strip()
    if device_norm == "remote_cuda" and (not resolved_cuda_host or not resolved_cuda_user or not resolved_cuda_pass):
        raise ValueError("Remote CUDA requires IP host, SSH username, and SSH password.")
    if prec_norm not in ALLOWED_PRECISIONS:
        raise ValueError("Precision mode must be 'fp32' or 'fp16'.")
    if variant_norm not in ALLOWED_VARIANTS:
        raise ValueError(f"Unsupported model variant: {model_variant}")
    if train_pct + val_pct + test_pct != 100:
        raise ValueError("Train + Validation + Test split percentages must equal 100%.")
    if not device_confirmed:
        raise ValueError("Please explicitly confirm your CPU, GPU, or Cloud selection before training.")
    if device_norm == "gpu" and not torch.cuda.is_available():
        raise ValueError("CUDA GPU was selected, but no GPU is available on this host. Switch to CPU or Cloud.")

    with engine.connect() as conn:
        running = (
            conn.execute(
                text(
                    """
                    SELECT version_tag FROM admin_training_version_table
                    WHERE class_name = :cname AND status IN ('queued', 'running')
                    LIMIT 1
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .first()
        )
        if running:
            raise ValueError(f"{running['version_tag']} is already running for '{norm_class}'. Wait for it to finish.")

        proj_rows = (
            conn.execute(
                text(
                    """
                    SELECT admin_project_id, project_classes
                    FROM admin_project_table
                    WHERE LOWER(TRIM(class_type)) = :cname
                    ORDER BY admin_project_id ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

        max_ver_row = conn.execute(
            text("SELECT COALESCE(MAX(version_number), 0) AS max_ver FROM admin_training_version_table WHERE class_name = :cname"),
            {"cname": norm_class},
        ).mappings().first()

        completed_same_engine = (
            conn.execute(
                text(
                    """
                    SELECT * FROM admin_training_version_table
                    WHERE class_name = :cname AND status = 'completed' AND engine_type = :etype
                    ORDER BY version_number DESC
                    LIMIT 1
                    """
                ),
                {"cname": norm_class, "etype": engine_norm},
            )
            .mappings()
            .first()
        )

    drive_info = _inspect_final_drive_folder(norm_class)
    all_pairs = drive_info.get("pairs", [])
    if len(all_pairs) < 2:
        raise ValueError(
            f"Need at least 2 paired (image + label) files in Drive admin/{norm_class}/. "
            f"Found {len(all_pairs)}. Use Move to final from Admin Dashboard first."
        )

    seen_drive_ids = _collect_seen_drive_ids(norm_class)
    new_pairs = [p for p in all_pairs if str(p["drive_file_id"]) not in seen_drive_ids]

    parent_version_id: int | None = None
    parent_version_tag: str | None = None
    resume_weights_path: str | None = None

    if mode_norm == "incremental":
        if not completed_same_engine:
            raise ValueError(
                f"No prior completed '{engine_norm}' baseline version found for '{norm_class}'. "
                "Train a Baseline version with this engine first before running Incremental fine-tuning."
            )
        if not new_pairs:
            raise ValueError(
                f"No new paired images found in Drive admin/{norm_class}/ since previous versions "
                f"({len(all_pairs)} already trained). Move new annotated images to Final or choose Baseline (Full Retrain)."
            )
        parent_dict = dict(completed_same_engine)
        parent_version_id = int(parent_dict["version_id"])
        parent_version_tag = str(parent_dict["version_tag"])
        resume_weights_path = _ensure_local_version_weights(parent_dict)
        active_pairs = new_pairs
    else:
        active_pairs = all_pairs

    if len(active_pairs) < 2:
        raise ValueError(
            f"At least 2 paired images are required to split and train (found {len(active_pairs)})."
        )

    next_num = int((max_ver_row or {}).get("max_ver") or 0) + 1
    version_tag = f"version_{next_num}"
    class_schema = drive_info.get("drive_classes") or (
        _parse_project_classes_json(proj_rows[0].get("project_classes"), norm_class)
        if proj_rows
        else [{"class_index": 0, "class_name": norm_class}]
    )
    project_ids = [int(r["admin_project_id"]) for r in proj_rows]

    active_ids = {str(p["drive_file_id"]) for p in active_pairs}
    cumulative_count = len(seen_drive_ids | active_ids) if mode_norm == "incremental" else len(active_pairs)
    new_count = len(new_pairs)

    if device_norm == "cloud":
        run_dir = STORAGE_ROOT / norm_class / version_tag
        run_dir.mkdir(parents=True, exist_ok=True)
        service = get_drive_service()
        cached_pairs = _download_paired_dataset_to_cache(service, norm_class, active_pairs)
        splits = _split_dataset_grouped(cached_pairs, train_pct, val_pct, test_pct, seed=42 + next_num)
        ordered_classes = sorted(class_schema, key=lambda x: int(x["class_index"]))
        class_names = [str(c["class_name"]) for c in ordered_classes]
        _write_yolo_split_dir(run_dir / "dataset", splits, ordered_classes)
        zip_path, script_path = build_remote_cuda_dataset_zip(
            run_dir=run_dir,
            class_name=norm_class,
            version_tag=version_tag,
            engine_type=engine_norm,
            training_mode=mode_norm,
            model_variant=variant_norm,
            precision_mode=prec_norm,
            output_format=out_fmt_norm,
            color_mode=color_norm,
            epochs=epochs,
            imgsz=imgsz,
            class_names=class_names,
            splits=splits,
            resume_weights_path=resume_weights_path,
            resume_from_last=bool(resume_from_last),
        )
        ver_folder_id, _ = create_trained_model_version_folder(service, norm_class, version_tag)
        bundle_drive_id = upsert_bytes(
            service,
            zip_path.name,
            zip_path.read_bytes(),
            ver_folder_id,
            "application/zip",
        )
        script_drive_id = upsert_bytes(
            service,
            script_path.name,
            script_path.read_bytes(),
            ver_folder_id,
            "text/x-python",
        )
        make_drive_file_public_readonly(service, bundle_drive_id)
        make_drive_file_public_readonly(service, script_drive_id)

        cloud_log = (
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Prepared Colab Drive package for {version_tag} ({norm_class})\n"
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Config | Engine={engine_norm} | Strategy={'Fine Tuning' if mode_norm=='incremental' else 'Baseline'} | "
            f"Arch={variant_norm} | Epochs={epochs} | ImgSz={imgsz} | Precision={prec_norm.upper()} | Color={color_norm} | Output={out_fmt_norm}\n"
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Uploaded to Drive | script={script_drive_id} | bundle={bundle_drive_id}\n"
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Run the Colab snippet in the UI below, then click 'Sync Results from Drive'."
        )
        manifest_compact = [
            {"drive_file_id": p["drive_file_id"], "filename": p["filename"]}
            for p in cached_pairs
        ]
        with engine.begin() as conn:
            res = conn.execute(
                text(
                    """
                    INSERT INTO admin_training_version_table (
                        class_name, version_number, version_tag,
                        engine_type, training_mode, parent_version_id,
                        project_ids_json, classes_json,
                        total_images, new_images_count, cumulative_images,
                        train_count, val_count, test_count,
                        train_pct, val_pct, test_pct, epochs, imgsz,
                        model_variant, precision_mode, output_format, color_mode, device_mode,
                        regression_sample_count,
                        status, progress_pct, status_message, live_log,
                        cloud_bundle_path, drive_bundle_file_id, drive_script_file_id,
                        image_manifest_json, created_by_admin_id
                    ) VALUES (
                        :class_name, :version_number, :version_tag,
                        :engine_type, :training_mode, :parent_version_id,
                        :project_ids_json, :classes_json,
                        :total_images, :new_images_count, :cumulative_images,
                        :train_count, :val_count, :test_count,
                        :train_pct, :val_pct, :test_pct, :epochs, :imgsz,
                        :model_variant, :precision_mode, :output_format, :color_mode, 'cloud',
                        :regression_sample_count,
                        'awaiting_cloud_upload', 50,
                        'Bundle & train_cuda.py uploaded to Drive. Run the Colab cell and click Sync Results from Drive.',
                        :live_log,
                        :cloud_bundle_path, :drive_bundle_file_id, :drive_script_file_id,
                        :image_manifest_json, :created_by_admin_id
                    )
                    """
                ),
                {
                    "class_name": norm_class,
                    "version_number": next_num,
                    "version_tag": version_tag,
                    "engine_type": engine_norm,
                    "training_mode": mode_norm,
                    "parent_version_id": parent_version_id,
                    "project_ids_json": json.dumps(project_ids),
                    "classes_json": json.dumps(ordered_classes),
                    "total_images": len(cached_pairs),
                    "new_images_count": new_count,
                    "cumulative_images": cumulative_count,
                    "train_count": len(splits["train"]),
                    "val_count": len(splits["val"]),
                    "test_count": len(splits["test"]),
                    "train_pct": train_pct,
                    "val_pct": val_pct,
                    "test_pct": test_pct,
                    "epochs": epochs,
                    "imgsz": imgsz,
                    "model_variant": variant_norm,
                    "precision_mode": prec_norm,
                    "output_format": out_fmt_norm,
                    "color_mode": color_norm,
                    "regression_sample_count": regression_sample_count,
                    "live_log": cloud_log,
                    "cloud_bundle_path": str(zip_path),
                    "drive_bundle_file_id": bundle_drive_id,
                    "drive_script_file_id": script_drive_id,
                    "image_manifest_json": json.dumps(manifest_compact),
                    "created_by_admin_id": admin_id,
                },
            )
            version_id = int(res.lastrowid)

        return {
            "version_id": version_id,
            "version_number": next_num,
            "version_tag": version_tag,
            "class_name": norm_class,
            "status": "awaiting_cloud_upload",
            "cloud_bundle_ready": True,
            "drive_bundle_file_id": bundle_drive_id,
            "drive_script_file_id": script_drive_id,
        }

    with engine.begin() as conn:
        res = conn.execute(
            text(
                """
                INSERT INTO admin_training_version_table (
                    class_name, version_number, version_tag,
                    engine_type, training_mode, parent_version_id,
                    project_ids_json, classes_json,
                    total_images, new_images_count, cumulative_images,
                    train_pct, val_pct, test_pct, epochs, imgsz,
                    model_variant, precision_mode, output_format, color_mode, device_mode,
                    regression_sample_count,
                    status, progress_pct, status_message, created_by_admin_id
                ) VALUES (
                    :class_name, :version_number, :version_tag,
                    :engine_type, :training_mode, :parent_version_id,
                    :project_ids_json, :classes_json,
                    :total_images, :new_images_count, :cumulative_images,
                    :train_pct, :val_pct, :test_pct, :epochs, :imgsz,
                    :model_variant, :precision_mode, :output_format, :color_mode, :device_mode,
                    :regression_sample_count,
                    'queued', 1, 'Queued training job...', :created_by_admin_id
                )
                """
            ),
            {
                "class_name": norm_class,
                "version_number": next_num,
                "version_tag": version_tag,
                "engine_type": engine_norm,
                "training_mode": mode_norm,
                "parent_version_id": parent_version_id,
                "project_ids_json": json.dumps(project_ids),
                "classes_json": json.dumps(class_schema),
                "total_images": len(active_pairs),
                "new_images_count": new_count,
                "cumulative_images": cumulative_count,
                "train_pct": train_pct,
                "val_pct": val_pct,
                "test_pct": test_pct,
                "epochs": epochs,
                "imgsz": imgsz,
                "model_variant": variant_norm,
                "precision_mode": prec_norm,
                "output_format": out_fmt_norm,
                "color_mode": color_norm,
                "device_mode": device_norm,
                "regression_sample_count": regression_sample_count,
                "created_by_admin_id": admin_id,
            },
        )
        version_id = int(res.lastrowid)

    with _active_training_lock:
        _active_training_ids.add(version_id)

    worker = threading.Thread(
        target=_run_training_worker,
        args=(
            version_id,
            norm_class,
            next_num,
            version_tag,
            engine_norm,
            mode_norm,
            parent_version_tag,
            resume_weights_path,
            class_schema,
            active_pairs,
            all_pairs,
            seen_drive_ids,
            train_pct,
            val_pct,
            test_pct,
            epochs,
            imgsz,
            variant_norm,
            prec_norm,
            out_fmt_norm,
            color_norm,
            bool(resume_from_last),
            device_norm,
            regression_sample_count,
            resolved_cuda_host or None,
            resolved_cuda_user or None,
            resolved_cuda_pass or None,
            (kaggle_username or "").strip() or None,
            (kaggle_key or "").strip() or None,
        ),
        daemon=True,
    )
    worker.start()

    return {
        "version_id": version_id,
        "version_number": next_num,
        "version_tag": version_tag,
        "class_name": norm_class,
        "status": "queued",
        "cloud_bundle_ready": False,
    }


def get_cloud_bundle_file(version_id: int) -> tuple[bytes, str, str]:
    """Return prepared cloud training .zip bytes for a cloud job."""
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT class_name, version_tag, cloud_bundle_path FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not row or not row.get("cloud_bundle_path"):
        raise ValueError("Cloud training bundle not found.")
    bundle_p = Path(row["cloud_bundle_path"])
    if not bundle_p.is_file():
        raise ValueError("Cloud bundle zip no longer exists on disk.")
    return bundle_p.read_bytes(), bundle_p.name, "application/zip"


def import_cloud_training_results(
    version_id: int,
    best_model_bytes: bytes,
    last_model_bytes: bytes | None = None,
    train_log_bytes: bytes | None = None,
    metrics_json_bytes: bytes | None = None,
    onnx_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Evaluate uploaded cloud training artifacts, generate Excel & Drive upload, and mark version completed."""
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not row:
        raise ValueError("Training version not found.")
    vrow = dict(row)
    if vrow.get("device_mode") != "cloud":
        raise ValueError("Only 'cloud' training versions support cloud result import.")

    class_name = str(vrow["class_name"])
    version_number = int(vrow["version_number"])
    version_tag = str(vrow["version_tag"])
    engine_type = str(vrow.get("engine_type") or "ultralytics")
    training_mode = str(vrow.get("training_mode") or "baseline")
    model_variant = str(vrow.get("model_variant") or "medium")
    imgsz = int(vrow.get("imgsz") or 640)
    class_schema = _parse_project_classes_json(vrow.get("classes_json"), class_name)
    class_names = [str(c["class_name"]) for c in class_schema]

    run_dir = STORAGE_ROOT / class_name / version_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    best_pt_path = run_dir / "best.pt"
    best_pt_path.write_bytes(best_model_bytes)

    last_pt_path: Path | None = None
    if last_model_bytes:
        last_pt_path = run_dir / "last.pt"
        last_pt_path.write_bytes(last_model_bytes)

    log_path = run_dir / "train.log"
    if train_log_bytes:
        log_path.write_bytes(train_log_bytes)
    else:
        log_path.write_text(f"Cloud training results imported at {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")

    onnx_path: Path | None = None
    if onnx_bytes:
        onnx_path = run_dir / "best.onnx"
        onnx_path.write_bytes(onnx_bytes)

    service = get_drive_service()
    drive_info = _inspect_final_drive_folder(class_name)
    all_pairs = drive_info.get("pairs", [])
    seen_ids = _collect_seen_drive_ids(class_name, before_version_number=version_number)

    manifest_raw = vrow.get("image_manifest_json")
    manifest_ids: set[str] = set()
    if manifest_raw:
        try:
            manifest_ids = {str(x["drive_file_id"]) for x in json.loads(manifest_raw) if x.get("drive_file_id")}
        except Exception as exc:
            logger.debug("Could not parse cloud manifest JSON: %s", exc)
    active_pairs = [p for p in all_pairs if str(p["drive_file_id"]) in manifest_ids] if manifest_ids else all_pairs

    # Evaluate uploaded best.pt on local val/test split or fallback to uploaded metrics.json
    metrics = {"accuracy": 0.0, "precision_score": 0.0, "recall_score": 0.0, "map50": 0.0, "map50_95": 0.0}
    latency_ms = 0.0
    if metrics_json_bytes:
        try:
            parsed_m = json.loads(metrics_json_bytes.decode("utf-8"))
            for k in ("accuracy", "precision_score", "recall_score", "map50", "map50_95"):
                if parsed_m.get(k) is not None:
                    metrics[k] = round(float(parsed_m[k]), 2)
            if parsed_m.get("latency_ms") is not None:
                latency_ms = round(float(parsed_m["latency_ms"]), 2)
        except Exception as exc:
            logger.warning("Could not parse uploaded cloud metrics.json: %s", exc)

    cached_pairs = _download_paired_dataset_to_cache(service, class_name, active_pairs) if active_pairs else []
    eval_device_arg = "0" if torch.cuda.is_available() else "cpu"
    if cached_pairs:
        try:
            if engine_type == "apache_yolox":
                eval_res = evaluate_yolox_on_pairs(str(best_pt_path), cached_pairs[:50], class_names, model_variant, imgsz)
                metrics = eval_res["metrics"]
                latency_ms = eval_res["latency_ms"]
            else:
                eval_yaml = run_dir / "dataset" / "data.yaml"
                if eval_yaml.is_file():
                    ymodel = YOLO(str(best_pt_path))
                    vres = ymodel.val(data=str(eval_yaml), split="val", imgsz=imgsz, device=eval_device_arg, workers=0, plots=False, verbose=False)
                    metrics = extract_ultralytics_val_metrics(vres)
                    latency_ms = measure_ultralytics_latency(
                        str(best_pt_path),
                        [p["local_image_path"] for p in cached_pairs[:20]],
                        imgsz,
                        eval_device_arg,
                    )
        except Exception as eval_exc:
            logger.warning("Local post-import evaluation fell back to cloud metrics for %s: %s", version_tag, eval_exc)

    cumulative_ids = seen_ids | {str(p["drive_file_id"]) for p in active_pairs}
    all_by_id = {str(p["drive_file_id"]): p for p in all_pairs}
    cumulative_manifest = [all_by_id.get(fid, {"drive_file_id": fid, "filename": fid}) for fid in sorted(cumulative_ids)]

    parent_tag = None
    if vrow.get("parent_version_id"):
        with engine.connect() as conn:
            pt = conn.execute(
                text("SELECT version_tag FROM admin_training_version_table WHERE version_id = :pid"),
                {"pid": int(vrow["parent_version_id"])},
            ).scalar()
            if pt:
                parent_tag = str(pt)

    return _finalize_completed_version(
        service=service,
        version_id=version_id,
        class_name=class_name,
        version_number=version_number,
        version_tag=version_tag,
        engine_type=engine_type,
        training_mode=training_mode,
        parent_version_tag=parent_tag,
        model_variant=model_variant,
        precision_mode=str(vrow.get("precision_mode") or "fp32"),
        device_mode="cloud",
        epochs=int(vrow.get("epochs") or 25),
        imgsz=imgsz,
        class_schema=class_schema,
        sample_source_pairs=cached_pairs,
        cumulative_manifest_pairs=cumulative_manifest,
        train_count=int(vrow.get("train_count") or 0),
        val_count=int(vrow.get("val_count") or 0),
        test_count=int(vrow.get("test_count") or 0),
        total_images_trained=int(vrow.get("total_images") or len(cached_pairs)),
        new_images_count=int(vrow.get("new_images_count") or len(cached_pairs)),
        cumulative_images=len(cumulative_ids),
        regression_sample_count=int(vrow.get("regression_sample_count") or 0),
        run_dir=run_dir,
        best_pt_path=best_pt_path,
        last_pt_path=last_pt_path,
        log_path=log_path,
        onnx_path=onnx_path,
        metrics=metrics,
        latency_ms=latency_ms,
        epoch_history=[],
        eval_device_arg=eval_device_arg,
    )


def sync_cloud_results_from_drive(version_id: int) -> dict[str, Any]:
    """Read trained Colab outputs directly from MyDrive/wiitronics_cloud_outputs/<class>/<version>/ and finalize."""
    with engine.connect() as conn:
        vrow = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not vrow:
        raise ValueError("Cloud training job not found.")

    class_name = str(vrow["class_name"])
    version_tag = str(vrow["version_tag"])
    service = get_drive_service()

    root_out_id = find_or_create_folder(service, "wiitronics_cloud_outputs", "root")
    class_out_id = find_or_create_folder(service, class_name, root_out_id)
    ver_out_id = find_or_create_folder(service, version_tag, class_out_id)
    files = list_folder_files(service, ver_out_id)
    by_name = {str(f["name"]).lower(): str(f["id"]) for f in files}

    if "best.pt" not in by_name:
        raise ValueError(
            f"best.pt not found in Google Drive folder 'MyDrive/wiitronics_cloud_outputs/{class_name}/{version_tag}/'. "
            "Make sure the Colab cell finished running and saved outputs to Drive."
        )

    best_bytes = download_drive_file_bytes(service, by_name["best.pt"])
    last_bytes = download_drive_file_bytes(service, by_name["last.pt"]) if "last.pt" in by_name else None
    log_bytes = download_drive_file_bytes(service, by_name["train.log"]) if "train.log" in by_name else None
    metrics_bytes = download_drive_file_bytes(service, by_name["metrics.json"]) if "metrics.json" in by_name else None
    onnx_bytes = download_drive_file_bytes(service, by_name["best.onnx"]) if "best.onnx" in by_name else None

    if log_bytes:
        _sync_remote_live_log(version_id, str(vrow.get("live_log") or ""), log_bytes.decode("utf-8", errors="replace"))

    return import_cloud_training_results(
        version_id=version_id,
        best_model_bytes=best_bytes,
        last_model_bytes=last_bytes,
        train_log_bytes=log_bytes,
        metrics_json_bytes=metrics_bytes,
        onnx_bytes=onnx_bytes,
    )


def get_training_job_status(version_id: int) -> dict[str, Any]:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not row:
        raise ValueError("Training job not found.")
    return _serialize_version_row(dict(row))


def reconnect_remote_cuda_job(
    version_id: int,
    cuda_host: str,
    cuda_username: str,
    cuda_password: str,
) -> dict[str, Any]:
    """Re-attach a background monitor thread to an active nohup Remote CUDA job after backend restart/disconnect."""
    with engine.connect() as conn:
        vrow = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not vrow:
        raise ValueError("Training job not found.")
    vdict = dict(vrow)
    if vdict.get("device_mode") != "remote_cuda":
        raise ValueError("Only Remote CUDA jobs support SSH reconnect.")
    if vdict.get("status") == "completed":
        return _serialize_version_row(vdict)

    with _active_training_lock:
        if version_id in _active_training_ids:
            return _serialize_version_row(vdict)
        _active_training_ids.add(version_id)

    def _reconnect_worker() -> None:
        try:
            class_name = str(vdict["class_name"])
            version_tag = str(vdict["version_tag"])
            run_dir = STORAGE_ROOT / class_name / version_tag
            run_dir.mkdir(parents=True, exist_ok=True)
            _append_live_log(version_id, f"Reconnecting SSH monitor to {cuda_username}@{cuda_host} (PID {vdict.get('remote_pid')})...")
            backend_header = str(vdict.get("live_log") or "")
            res = monitor_remote_cuda_nohup(
                host=cuda_host.strip(),
                username=cuda_username.strip(),
                password=cuda_password,
                class_name=class_name,
                remote_pid=vdict.get("remote_pid"),
                run_dir=run_dir,
                progress_cb=lambda p, m: _update_version_row(version_id, {"progress_pct": p, "status_message": m[:500]}),
                log_sync_cb=lambda tail: _sync_remote_live_log(version_id, backend_header, tail),
            )
            service = get_drive_service()
            class_schema = _parse_project_classes_json(vdict.get("classes_json"), class_name)
            drive_info = _inspect_final_drive_folder(class_name)
            all_pairs = drive_info.get("pairs", [])
            _finalize_completed_version(
                service=service,
                version_id=version_id,
                class_name=class_name,
                version_number=int(vdict["version_number"]),
                version_tag=version_tag,
                engine_type=str(vdict.get("engine_type", "ultralytics")),
                training_mode=str(vdict.get("training_mode", "baseline")),
                parent_version_tag=None,
                model_variant=str(vdict.get("model_variant", "medium")),
                precision_mode=str(vdict.get("precision_mode", "fp32")),
                device_mode="remote_cuda",
                epochs=int(vdict.get("epochs", 25)),
                imgsz=int(vdict.get("imgsz", 640)),
                class_schema=class_schema,
                sample_source_pairs=all_pairs,
                cumulative_manifest_pairs=all_pairs,
                train_count=int(vdict.get("train_count", 0)),
                val_count=int(vdict.get("val_count", 0)),
                test_count=int(vdict.get("test_count", 0)),
                total_images_trained=int(vdict.get("total_images", 0)),
                new_images_count=int(vdict.get("new_images_count", 0)),
                cumulative_images=int(vdict.get("cumulative_images", 0)),
                regression_sample_count=int(vdict.get("regression_sample_count", 0)),
                run_dir=run_dir,
                best_pt_path=res["best_pt_path"],
                last_pt_path=res.get("last_pt_path"),
                log_path=res.get("log_path"),
                onnx_path=res.get("onnx_path"),
                metrics=res["metrics"],
                latency_ms=res["latency_ms"],
                epoch_history=[],
                eval_device_arg="cpu",
            )
        except Exception as exc:
            logger.exception("Reconnect monitor failed for version %s", version_id)
            _append_live_log(version_id, f"ERROR during reconnect: {exc}")
            _update_version_row(
                version_id,
                {"status": "failed", "status_message": f"Remote CUDA failed: {str(exc)[:400]}", "error_message": str(exc)},
            )
        finally:
            with _active_training_lock:
                _active_training_ids.discard(version_id)

    threading.Thread(target=_reconnect_worker, daemon=True).start()
    return get_training_job_status(version_id)


def stop_training_job(
    version_id: int,
    cuda_host: str | None = None,
    cuda_username: str | None = None,
    cuda_password: str | None = None,
    kaggle_username: str | None = None,
    kaggle_key: str | None = None,
) -> dict[str, Any]:
    """Stop an active training job (including detached Remote CUDA process on Jetson)."""
    with engine.connect() as conn:
        vrow = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not vrow:
        raise ValueError("Training job not found.")
    vdict = dict(vrow)

    host = (cuda_host or vdict.get("remote_cuda_host") or os.getenv("REMOTE_CUDA_HOST", "")).strip()
    user = (cuda_username or os.getenv("REMOTE_CUDA_USER", "")).strip()
    pw = (cuda_password or os.getenv("REMOTE_CUDA_PASSWORD", "")).strip()

    if vdict.get("device_mode") == "remote_cuda" and host and user and pw:
        try:
            stop_remote_cuda_nohup(
                host=host,
                username=user,
                password=pw,
                class_name=str(vdict["class_name"]),
                remote_pid=vdict.get("remote_pid"),
            )
        except Exception as exc:
            logger.warning("Could not stop remote CUDA process for version %s: %s", version_id, exc)

    _append_live_log(version_id, "Training stopped by admin. You can Restart to resume from last.pt.")
    _update_version_row(
        version_id,
        {
            "status": "failed",
            "status_message": "Stopped by admin. Click Restart to resume from last.pt.",
            "error_message": "Stopped by admin.",
        },
    )
    with _active_training_lock:
        _active_training_ids.discard(version_id)
    return get_training_job_status(version_id)


def restart_training_job_from_last(
    version_id: int,
    cuda_host: str,
    cuda_username: str,
    cuda_password: str,
) -> dict[str, Any]:
    """Restart a stopped/failed Remote CUDA job from last.pt / latest_ckpt.pth on the Jetson."""
    with engine.connect() as conn:
        vrow = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not vrow:
        raise ValueError("Training job not found.")
    vdict = dict(vrow)
    if vdict.get("device_mode") != "remote_cuda":
        raise ValueError("Restart from last.pt is supported for Remote CUDA jobs.")
    if vdict.get("status") == "completed":
        raise ValueError("This version is already completed.")

    host = (cuda_host or vdict.get("remote_cuda_host") or os.getenv("REMOTE_CUDA_HOST", "")).strip()
    user = (cuda_username or os.getenv("REMOTE_CUDA_USER", "")).strip()
    pw = (cuda_password or os.getenv("REMOTE_CUDA_PASSWORD", "")).strip()
    if not host or not user or not pw:
        raise ValueError("Remote CUDA host, SSH username, and SSH password are required to restart.")

    with _active_training_lock:
        if version_id in _active_training_ids:
            raise ValueError("This training job is already active.")
        _active_training_ids.add(version_id)

    _update_version_row(
        version_id,
        {
            "status": "running",
            "progress_pct": 35,
            "status_message": f"Restarting {vdict['version_tag']} from last.pt on {host}...",
            "error_message": None,
            "remote_cuda_host": host,
        },
    )
    _append_live_log(version_id, f"Restarting {vdict['version_tag']} from last.pt on {user}@{host}...")

    def _restart_worker() -> None:
        try:
            class_name = str(vdict["class_name"])
            version_tag = str(vdict["version_tag"])
            run_dir = STORAGE_ROOT / class_name / version_tag
            run_dir.mkdir(parents=True, exist_ok=True)
            pid = restart_remote_cuda_from_last(
                host=host,
                username=user,
                password=pw,
                class_name=class_name,
                log_cb=lambda m: _append_live_log(version_id, m),
            )
            _update_version_row(version_id, {"remote_pid": pid})

            with engine.connect() as conn:
                hdr_row = conn.execute(
                    text("SELECT live_log FROM admin_training_version_table WHERE version_id = :vid"),
                    {"vid": version_id},
                ).scalar()
            backend_header = str(hdr_row or "")

            res = monitor_remote_cuda_nohup(
                host=host,
                username=user,
                password=pw,
                class_name=class_name,
                remote_pid=pid,
                run_dir=run_dir,
                progress_cb=lambda p, m: _update_version_row(version_id, {"progress_pct": p, "status_message": m[:500]}),
                log_sync_cb=lambda tail: _sync_remote_live_log(version_id, backend_header, tail),
            )
            service = get_drive_service()
            class_schema = _parse_project_classes_json(vdict.get("classes_json"), class_name)
            drive_info = _inspect_final_drive_folder(class_name)
            all_pairs = drive_info.get("pairs", [])
            _finalize_completed_version(
                service=service,
                version_id=version_id,
                class_name=class_name,
                version_number=int(vdict["version_number"]),
                version_tag=version_tag,
                engine_type=str(vdict.get("engine_type", "ultralytics")),
                training_mode=str(vdict.get("training_mode", "baseline")),
                parent_version_tag=None,
                model_variant=str(vdict.get("model_variant", "medium")),
                precision_mode=str(vdict.get("precision_mode", "fp32")),
                device_mode="remote_cuda",
                epochs=int(vdict.get("epochs", 25)),
                imgsz=int(vdict.get("imgsz", 640)),
                class_schema=class_schema,
                sample_source_pairs=all_pairs,
                cumulative_manifest_pairs=all_pairs,
                train_count=int(vdict.get("train_count", 0)),
                val_count=int(vdict.get("val_count", 0)),
                test_count=int(vdict.get("test_count", 0)),
                total_images_trained=int(vdict.get("total_images", 0)),
                new_images_count=int(vdict.get("new_images_count", 0)),
                cumulative_images=int(vdict.get("cumulative_images", 0)),
                regression_sample_count=int(vdict.get("regression_sample_count", 0)),
                run_dir=run_dir,
                best_pt_path=res["best_pt_path"],
                last_pt_path=res.get("last_pt_path"),
                log_path=res.get("log_path"),
                onnx_path=res.get("onnx_path"),
                metrics=res["metrics"],
                latency_ms=res["latency_ms"],
                epoch_history=[],
                eval_device_arg="cpu",
            )
        except Exception as exc:
            logger.exception("Restart from last.pt failed for version %s", version_id)
            _append_live_log(version_id, f"ERROR during restart: {exc}")
            _update_version_row(
                version_id,
                {"status": "failed", "status_message": f"Remote CUDA failed: {str(exc)[:400]}", "error_message": str(exc)},
            )
        finally:
            with _active_training_lock:
                _active_training_ids.discard(version_id)

    threading.Thread(target=_restart_worker, daemon=True).start()
    return get_training_job_status(version_id)


def run_regression_benchmark(class_name: str, version_ids: list[int]) -> list[dict[str, Any]]:
    """Run apples-to-apples regression evaluation across selected trained versions on the cumulative pool."""
    norm_class = _normalize_class_key(class_name)
    if not version_ids:
        raise ValueError("Select at least one completed version to benchmark.")

    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT * FROM admin_training_version_table
                    WHERE class_name = :cname AND status = 'completed'
                    ORDER BY version_number ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )

    by_id = {int(r["version_id"]): dict(r) for r in rows}
    selected = [by_id[vid] for vid in version_ids if vid in by_id]
    if not selected:
        raise ValueError("No completed versions matched the selected version IDs.")

    device_arg = "0" if torch.cuda.is_available() else "cpu"
    results: list[dict[str, Any]] = []
    for vr in selected:
        weights_p = _ensure_local_version_weights(vr)
        class_schema = _parse_project_classes_json(vr.get("classes_json"), norm_class)
        summary = _evaluate_weights_on_pool(
            version_id=int(vr["version_id"]),
            version_tag=vr["version_tag"],
            class_name=norm_class,
            weights_path=weights_p,
            class_schema=class_schema,
            imgsz=int(vr.get("imgsz") or 640),
            device_arg=device_arg,
            engine_type=str(vr.get("engine_type") or "ultralytics"),
            model_variant=str(vr.get("model_variant") or "medium"),
        )
        if summary:
            results.append(summary)

    if not results:
        raise ValueError("Regression pool has no images yet. Train a version first.")
    return results


def run_regression_visual_test(
    class_name: str,
    version_ids: list[int],
    uploaded_images: list[tuple[str, bytes]],
    use_pool_sample: bool = False,
    pool_sample_limit: int = 8,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Run side-by-side predictions across selected versions (Ultralytics or Apache YOLOX)."""
    norm_class = _normalize_class_key(class_name)
    if not version_ids:
        raise ValueError("Select at least one completed version to test.")

    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT * FROM admin_training_version_table
                    WHERE class_name = :cname AND status = 'completed'
                    ORDER BY version_number ASC
                    """
                ),
                {"cname": norm_class},
            )
            .mappings()
            .all()
        )
        by_id = {int(r["version_id"]): dict(r) for r in rows}
        selected = [by_id[vid] for vid in version_ids if vid in by_id]
        if not selected:
            raise ValueError("No completed versions found to test.")

        test_images: list[tuple[str, np.ndarray, int, int, str]] = []
        if use_pool_sample and not uploaded_images:
            pool_rows = (
                conn.execute(
                    text(
                        """
                        SELECT source_version_number, drive_file_id, filename
                        FROM admin_regression_pool_table
                        WHERE class_name = :cname
                        """
                    ),
                    {"cname": norm_class},
                )
                .mappings()
                .all()
            )
            if not pool_rows:
                raise ValueError("No images in the regression pool yet.")
            sampled = random.sample(list(pool_rows), min(max(1, pool_sample_limit), len(pool_rows)))
            service = get_drive_service()
            cache_img_dir = STORAGE_ROOT / "_cache" / norm_class / "images"
            cache_img_dir.mkdir(parents=True, exist_ok=True)
            for pr in sampled:
                fid = pr["drive_file_id"]
                ext = Path(pr["filename"]).suffix.lower() or ".jpg"
                local_img = cache_img_dir / f"{fid}{ext}"
                raw = local_img.read_bytes() if local_img.is_file() else download_drive_file_bytes(service, fid)
                if not local_img.is_file():
                    local_img.write_bytes(raw)
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    h, w = bgr.shape[:2]
                    max_d = max(h, w)
                    prev = cv2.resize(bgr, (int(w * (1600 / max_d)), int(h * (1600 / max_d)))) if max_d > 1600 else bgr
                    _, enc = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 86])
                    b64 = f"data:image/jpeg;base64,{base64.b64encode(enc).decode('utf-8')}"
                    test_images.append((f"[v{pr['source_version_number']}] {pr['filename']}", bgr, w, h, b64))
        else:
            for fname, raw in uploaded_images:
                bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                h, w = bgr.shape[:2]
                max_d = max(h, w)
                prev = cv2.resize(bgr, (int(w * (1600 / max_d)), int(h * (1600 / max_d)))) if max_d > 1600 else bgr
                _, enc = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 86])
                b64 = f"data:image/jpeg;base64,{base64.b64encode(enc).decode('utf-8')}"
                test_images.append((Path(fname).name, bgr, w, h, b64))

    if not test_images:
        raise ValueError("No valid test images provided.")

    device_arg: int | str = 0 if torch.cuda.is_available() else "cpu"
    per_image = [
        {"filename": fn, "width": w, "height": h, "image_base64": b64, "results_by_version": []}
        for fn, _bgr, w, h, b64 in test_images
    ]
    summaries = []

    for vr in selected:
        weights_p = _ensure_local_version_weights(vr)
        imgsz = int(vr.get("imgsz") or 640)
        engine_type = str(vr.get("engine_type") or "ultralytics")
        model_variant = str(vr.get("model_variant") or "medium")
        class_schema = _parse_project_classes_json(vr.get("classes_json"), norm_class)
        class_names = [str(c["class_name"]) for c in class_schema]
        inf_times: list[float] = []
        confs: list[float] = []
        total_dets = 0

        if engine_type == "apache_yolox":
            for idx, (_fn, bgr, _w, _h, _b64) in enumerate(test_images):
                dets, inf_ms = predict_yolox_on_image(weights_p, bgr, class_names, model_variant, imgsz, conf)
                inf_times.append(inf_ms)
                total_dets += len(dets)
                confs.extend(float(d["confidence"]) for d in dets)
                per_image[idx]["results_by_version"].append(
                    {
                        "version_id": int(vr["version_id"]),
                        "version_tag": vr["version_tag"],
                        "inference_ms": inf_ms,
                        "detection_count": len(dets),
                        "avg_confidence": round(sum(d["confidence"] for d in dets) / len(dets), 4) if dets else 0.0,
                        "detections": dets,
                    }
                )
        else:
            model = YOLO(weights_p)
            names_map = getattr(model, "names", {}) or {}
            for idx, (_fn, bgr, w, h, _b64) in enumerate(test_images):
                t0 = time.perf_counter()
                preds = model.predict(source=bgr, imgsz=imgsz, conf=conf, device=device_arg, verbose=False)
                inf_ms = round((time.perf_counter() - t0) * 1000, 2)
                inf_times.append(inf_ms)

                dets = []
                for r in preds:
                    if r.boxes is None:
                        continue
                    for b in r.boxes:
                        cidx = int(b.cls[0].item())
                        cname = str(names_map.get(cidx, f"class_{cidx}")) if isinstance(names_map, dict) else f"class_{cidx}"
                        sc = float(b.conf[0].item())
                        x1, y1, x2, y2 = b.xyxy[0].cpu().tolist()
                        x1, y1 = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
                        x2, y2 = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        dets.append(
                            {
                                "class_id": cidx,
                                "class_name": cname,
                                "confidence": round(sc, 4),
                                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                                "yolo": [
                                    round(((x1 + x2) / 2.0) / max(1, w), 6),
                                    round(((y1 + y2) / 2.0) / max(1, h), 6),
                                    round((x2 - x1) / max(1, w), 6),
                                    round((y2 - y1) / max(1, h), 6),
                                ],
                            }
                        )
                        confs.append(sc)
                        total_dets += 1

                per_image[idx]["results_by_version"].append(
                    {
                        "version_id": int(vr["version_id"]),
                        "version_tag": vr["version_tag"],
                        "inference_ms": inf_ms,
                        "detection_count": len(dets),
                        "avg_confidence": round(sum(d["confidence"] for d in dets) / len(dets), 4) if dets else 0.0,
                        "detections": dets,
                    }
                )

        summaries.append(
            {
                "version_id": int(vr["version_id"]),
                "version_tag": vr["version_tag"],
                "engine_type": engine_type,
                "total_detections": total_dets,
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
                "avg_inference_ms": round(sum(inf_times) / len(inf_times), 2) if inf_times else 0.0,
            }
        )

    return {
        "class_name": norm_class,
        "total_images": len(test_images),
        "versions": summaries,
        "images": per_image,
    }


def get_version_artifact(version_id: int, artifact: str) -> tuple[bytes, str, str]:
    """Return (bytes, filename, media_type) for model, last_model, log, excel, onnx, metrics, or classes."""
    allowed = {"model", "last_model", "log", "excel", "onnx", "metrics", "classes"}
    if artifact not in allowed:
        raise ValueError(f"Artifact must be one of {sorted(allowed)}.")

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT * FROM admin_training_version_table WHERE version_id = :vid"),
            {"vid": version_id},
        ).mappings().first()
    if not row:
        raise ValueError("Trained version not found.")

    vrow = dict(row)
    cname = str(vrow["class_name"])
    vtag = str(vrow["version_tag"])

    if artifact == "model":
        weights_p = _ensure_local_version_weights(vrow, "local_weights_path", "drive_model_file_id", "best.pt")
        return Path(weights_p).read_bytes(), f"{cname}_{vtag}_best.pt", "application/octet-stream"

    if artifact == "last_model":
        last_p = _ensure_local_version_weights(vrow, "local_last_weights_path", "drive_last_model_file_id", "last.pt")
        return Path(last_p).read_bytes(), f"{cname}_{vtag}_last.pt", "application/octet-stream"

    if artifact == "log":
        local_p = vrow.get("local_log_path")
        if local_p and Path(local_p).is_file():
            return Path(local_p).read_bytes(), f"{cname}_{vtag}_train.log", "text/plain"
        fid = vrow.get("drive_log_file_id")
        if not fid:
            raise ValueError(f"No training log available for {vtag}.")
        data = download_drive_file_bytes(get_drive_service(), fid)
        return data, f"{cname}_{vtag}_train.log", "text/plain"

    if artifact == "excel":
        local_p = vrow.get("local_excel_path")
        if local_p and Path(local_p).is_file():
            return (
                Path(local_p).read_bytes(),
                f"{cname}_{vtag}_benchmark.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        fid = vrow.get("drive_excel_file_id")
        if not fid:
            raise ValueError(f"No Excel benchmark available for {vtag}.")
        data = download_drive_file_bytes(get_drive_service(), fid)
        return (
            data,
            f"{cname}_{vtag}_benchmark.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    if artifact == "onnx":
        local_onnx = STORAGE_ROOT / cname / vtag / "best.onnx"
        if local_onnx.is_file():
            return local_onnx.read_bytes(), f"{cname}_{vtag}_best.onnx", "application/octet-stream"
        fid = vrow.get("drive_onnx_file_id")
        if not fid:
            raise ValueError(f"No ONNX export available for {vtag}.")
        return download_drive_file_bytes(get_drive_service(), fid), f"{cname}_{vtag}_best.onnx", "application/octet-stream"

    if artifact == "classes":
        class_schema = _parse_project_classes_json(vrow.get("classes_json"), cname)
        txt = "\n".join(str(c["class_name"]) for c in class_schema) + "\n"
        return txt.encode("utf-8"), f"{cname}_{vtag}_classes.txt", "text/plain"

    raw_metrics = vrow.get("metrics_json")
    if isinstance(raw_metrics, str):
        return raw_metrics.encode("utf-8"), f"{cname}_{vtag}_metrics.json", "application/json"
    return json.dumps(raw_metrics or {}, indent=2).encode("utf-8"), f"{cname}_{vtag}_metrics.json", "application/json"
