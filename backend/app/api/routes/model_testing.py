import base64
import io
import json
import logging
import os
import tempfile
import time
import zipfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel
from ultralytics import YOLO

from app.services.model_studio import (
    SUPPORTED_MODEL_EXTENSIONS,
    convert_model_bytes,
    inspect_model_bytes,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/model-test",
    tags=["Model Testing & Verification"],
)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = 1280


class DetectionItem(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    box: List[float]
    yolo: List[float]


class ImageResult(BaseModel):
    filename: str
    width: int
    height: int
    detections: List[DetectionItem]
    yolo_txt: str
    image_base64: str
    inference_ms: Optional[float] = None


class ExportRequest(BaseModel):
    format: str
    results: List[ImageResult]


def is_plate_class(name: str) -> bool:
    if not name:
        return False
    clean = str(name).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if "plate" in clean:
        return True
    if "licence" in clean or "license" in clean:
        return True
    if clean in {"lp", "np", "anpr", "alpr"}:
        return True
    return False


def get_plate_class_indices(model: YOLO) -> list[int]:
    if not hasattr(model, "names") or not model.names:
        return [0]
    if len(model.names) == 1:
        return [int(list(model.names.keys())[0])]
    return [int(idx) for idx, name in model.names.items() if is_plate_class(name)]


def _extract_images_from_uploads(uploads: List[UploadFile], raw_pairs: List[tuple[str, bytes]]) -> List[tuple[str, bytes]]:
    extracted: List[tuple[str, bytes]] = []
    for fname, fbytes in raw_pairs:
        if not fbytes:
            continue
        if fname.lower().endswith(".zip") or (fbytes[:4] == b"PK\x03\x04"):
            try:
                with zipfile.ZipFile(io.BytesIO(fbytes), "r") as zf:
                    for inner_name in zf.namelist():
                        if inner_name.startswith("__MACOSX/") or inner_name.endswith("/"):
                            continue
                        if Path(inner_name).suffix.lower() in VALID_IMAGE_EXTS:
                            extracted.append((Path(inner_name).name, zf.read(inner_name)))
            except Exception as exc:
                logger.warning("Error reading zip %s: %s", fname, exc)
        elif Path(fname).suffix.lower() in VALID_IMAGE_EXTS:
            extracted.append((Path(fname).name, fbytes))
    return extracted


def run_yolo_on_image(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float,
    allowed_indices: Optional[list[int]],
    is_onnx: bool = False,
) -> tuple[List[DetectionItem], str, float]:
   
    if allowed_indices is not None and len(getattr(model, "names", {}) or {}) > 1 and not allowed_indices:
        return [], "", 0.0

    h, w = img_bgr.shape[:2]
    device = 0 if (torch.cuda.is_available() and not is_onnx) else "cpu"

    predict_kwargs: dict = {
        "source": img_bgr,
        "conf": conf,
        "device": device,
        "verbose": False,
    }
    if not is_onnx:
        predict_kwargs["imgsz"] = IMAGE_SIZE

    t0 = time.perf_counter()
    results = model.predict(**predict_kwargs)
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    detections: List[DetectionItem] = []
    yolo_lines: List[str] = []

    names_map = getattr(model, "names", {}) or {}

    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls_idx = int(b.cls[0].item())
            if isinstance(names_map, dict):
                cls_name = str(names_map.get(cls_idx, f"class_{cls_idx}"))
            elif isinstance(names_map, (list, tuple)) and 0 <= cls_idx < len(names_map):
                cls_name = str(names_map[cls_idx])
            else:
                cls_name = f"class_{cls_idx}"

            if allowed_indices is not None and len(names_map) > 1 and cls_idx not in allowed_indices:
                continue

            score = float(b.conf[0].item())
            x1, y1, x2, y2 = b.xyxy[0].cpu().tolist()
            x1 = max(0.0, min(float(w), x1))
            y1 = max(0.0, min(float(h), y1))
            x2 = max(0.0, min(float(w), x2))
            y2 = max(0.0, min(float(h), y2))
            if x2 <= x1 or y2 <= y1:
                continue

            xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
            yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
            bw = max(0.0, min(1.0, (x2 - x1) / w))
            bh = max(0.0, min(1.0, (y2 - y1) / h))

            yolo_class_id = 0 if (allowed_indices is not None and len(allowed_indices) <= 1) else cls_idx

            detections.append(
                DetectionItem(
                    class_id=yolo_class_id,
                    class_name=cls_name,
                    confidence=round(score, 4),
                    box=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    yolo=[round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
                )
            )
            yolo_lines.append(f"{yolo_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return detections, "\n".join(yolo_lines), inference_ms


def _load_yolo_from_bytes(model_bytes: bytes, filename: str) -> tuple[YOLO, str, float, bool]:
    ext = Path(filename).suffix.lower()
    if ext not in {".pt", ".onnx"}:
        raise HTTPException(
            status_code=400,
            detail=f"Inference supports .pt and .onnx models (got '{filename}').",
        )
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(model_bytes)
        tmp_path = tmp.name

    t0 = time.perf_counter()
    try:
        is_onnx = ext == ".onnx"
        model = YOLO(tmp_path, task="detect") if is_onnx else YOLO(tmp_path)
        load_ms = round((time.perf_counter() - t0) * 1000, 2)
        return model, tmp_path, load_ms, is_onnx
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(status_code=400, detail=f"Failed to load '{filename}': {exc}") from exc


@router.post("/inspect")
async def inspect_model_endpoint(
    model_file: Optional[UploadFile] = File(None),
    use_system_model: bool = Form(False),
):
    if use_system_model:
        if not DEFAULT_MODEL_PATH.exists():
            raise HTTPException(status_code=404, detail="System best.pt was not found.")
        file_bytes = DEFAULT_MODEL_PATH.read_bytes()
        filename = "best.pt"
    elif model_file and model_file.filename:
        ext = Path(model_file.filename).suffix.lower()
        if ext not in SUPPORTED_MODEL_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported model format. Upload .pt, .onnx, .pth, or .safetensors.",
            )
        file_bytes = await model_file.read()
        filename = model_file.filename
    else:
        raise HTTPException(status_code=400, detail="Please upload a model file to inspect.")

    try:
        details = inspect_model_bytes(file_bytes, filename)
        return {"success": True, "details": details}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inspection failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"Inspection failed: {exc}") from exc


@router.post("/convert")
async def convert_model_endpoint(
    model_file: Optional[UploadFile] = File(None),
    use_system_model: bool = Form(False),
    target_format: str = Form("onnx"),
    precision: str = Form("fp32"),
    opset: int = Form(17),
):
    if use_system_model:
        if not DEFAULT_MODEL_PATH.exists():
            raise HTTPException(status_code=404, detail="System best.pt was not found.")
        file_bytes = DEFAULT_MODEL_PATH.read_bytes()
        filename = "best.pt"
    elif model_file and model_file.filename:
        file_bytes = await model_file.read()
        filename = model_file.filename
    else:
        raise HTTPException(status_code=400, detail="Please upload a model file to convert.")

    try:
        out_bytes, out_filename, info = convert_model_bytes(
            file_bytes=file_bytes,
            filename=filename,
            target_format=target_format,
            precision=precision,
            opset=opset,
        )
        return Response(
            content=out_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{out_filename}"',
                "Access-Control-Expose-Headers": "Content-Disposition, X-Conversion-Info",
                "X-Conversion-Info": json.dumps(info),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model conversion failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"Conversion failed: {exc}") from exc


@router.post("/run")
async def run_model_test(
    model_file: Optional[UploadFile] = File(None),
    files: List[UploadFile] = File(...),
    confidence: float = Form(0.25),
    scope: str = Form("plates_only"),
):
    temp_model_path: Optional[str] = None
    model: Optional[YOLO] = None
    is_onnx = False

    try:
        t0 = time.perf_counter()
        if model_file and model_file.filename:
            model_bytes = await model_file.read()
            model, temp_model_path, load_ms, is_onnx = _load_yolo_from_bytes(
                model_bytes, model_file.filename
            )
        else:
            if not DEFAULT_MODEL_PATH.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Default model not found at {DEFAULT_MODEL_PATH}.",
                )
            model = YOLO(str(DEFAULT_MODEL_PATH))
            load_ms = round((time.perf_counter() - t0) * 1000, 2)

        names_map = getattr(model, "names", {}) or {}
        all_model_classes = list(names_map.values()) if isinstance(names_map, dict) else list(names_map)
        plate_indices = get_plate_class_indices(model)
        allowed_indices = plate_indices if scope == "plates_only" else None
        matched_class_names = [
            names_map[i] for i in plate_indices if isinstance(names_map, dict) and i in names_map
        ]

        warning_message: Optional[str] = None
        if scope == "plates_only" and len(all_model_classes) > 1 and not plate_indices:
            warning_message = (
                f"Active model '{model_file.filename if model_file else 'System best.pt'}' does not contain "
                f"a 'plate' or 'licence-plate' class (model classes: {', '.join(all_model_classes[:8])}{'...' if len(all_model_classes) > 8 else ''}). "
                f"Switch Scope to 'All Model Classes' to view all detections."
            )

        raw_pairs = [(u.filename or "image.jpg", await u.read()) for u in files]
        extracted_images = _extract_images_from_uploads(files, raw_pairs)

        if not extracted_images:
            raise HTTPException(
                status_code=400,
                detail="No valid images found in the upload. Please upload .jpg, .png, .webp files or a ZIP archive.",
            )

        results: List[ImageResult] = []
        total_detections = 0
        all_confidences: List[float] = []
        all_inf_times: List[float] = []

        for img_name, img_bytes in extracted_images:
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue

            h, w = img_bgr.shape[:2]
            detections, yolo_txt, inf_ms = run_yolo_on_image(
                model, img_bgr, confidence, allowed_indices, is_onnx=is_onnx
            )
            all_inf_times.append(inf_ms)

            for d in detections:
                total_detections += 1
                all_confidences.append(d.confidence)

            max_dim = max(h, w)
            preview_img = (
                cv2.resize(img_bgr, (int(w * (1920 / max_dim)), int(h * (1920 / max_dim))))
                if max_dim > 1920
                else img_bgr
            )
            _, enc = cv2.imencode(".jpg", preview_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            b64_str = f"data:image/jpeg;base64,{base64.b64encode(enc).decode('utf-8')}"

            results.append(
                ImageResult(
                    filename=img_name,
                    width=w,
                    height=h,
                    detections=detections,
                    yolo_txt=yolo_txt,
                    image_base64=b64_str,
                    inference_ms=inf_ms,
                )
            )

        avg_conf = round(sum(all_confidences) / len(all_confidences), 4) if all_confidences else 0.0
        avg_inf_ms = round(sum(all_inf_times) / len(all_inf_times), 2) if all_inf_times else 0.0

        return {
            "success": True,
            "total_images": len(results),
            "total_detections": total_detections,
            "avg_confidence": avg_conf,
            "load_time_ms": load_ms,
            "avg_inference_ms": avg_inf_ms,
            "model_name": model_file.filename if model_file and model_file.filename else "System best.pt",
            "model_classes": all_model_classes,
            "plate_classes": matched_class_names if scope == "plates_only" else all_model_classes,
            "scope": scope,
            "warning": warning_message,
            "results": results,
        }
    finally:
        if temp_model_path and os.path.exists(temp_model_path):
            try:
                os.remove(temp_model_path)
            except OSError as exc:
                logger.warning("Could not remove temp model file %s: %s", temp_model_path, exc)


@router.post("/compare")
async def compare_models_endpoint(
    files: List[UploadFile] = File(...),
    model_files: List[UploadFile] = File(default=[]),
    include_system_model: bool = Form(False),
    confidence: float = Form(0.25),
    scope: str = Form("all"),
):
    raw_pairs = [(u.filename or "image.jpg", await u.read()) for u in files]
    extracted_images = _extract_images_from_uploads(files, raw_pairs)
    if not extracted_images:
        raise HTTPException(status_code=400, detail="Please upload at least one valid image or ZIP.")

    models_to_run: List[tuple[str, bytes | None]] = []
    if include_system_model:
        models_to_run.append(("System best.pt", None))
    for mf in model_files:
        if mf.filename:
            models_to_run.append((mf.filename, await mf.read()))

    if len(models_to_run) < 2:
        raise HTTPException(
            status_code=400,
            detail="Please select at least 2 models to compare (e.g. two uploaded .pt/.onnx files, or System best.pt + one uploaded model).",
        )

    decoded_images: List[tuple[str, np.ndarray, int, int, str]] = []
    for img_name, img_bytes in extracted_images:
        np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        max_dim = max(h, w)
        preview_img = (
            cv2.resize(img_bgr, (int(w * (1920 / max_dim)), int(h * (1920 / max_dim))))
            if max_dim > 1920
            else img_bgr
        )
        _, enc = cv2.imencode(".jpg", preview_img, [cv2.IMWRITE_JPEG_QUALITY, 86])
        b64_str = f"data:image/jpeg;base64,{base64.b64encode(enc).decode('utf-8')}"
        decoded_images.append((img_name, img_bgr, w, h, b64_str))

    if not decoded_images:
        raise HTTPException(status_code=400, detail="Could not decode any uploaded images.")

    model_summaries = []
    per_image_map: List[dict] = [
        {
            "filename": img_name,
            "width": w,
            "height": h,
            "image_base64": b64_str,
            "results_by_model": [],
        }
        for img_name, _bgr, w, h, b64_str in decoded_images
    ]

    for m_name, m_bytes in models_to_run:
        temp_path: Optional[str] = None
        try:
            t0 = time.perf_counter()
            if m_bytes is None:
                if not DEFAULT_MODEL_PATH.exists():
                    raise HTTPException(status_code=404, detail="System best.pt not found.")
                yolo_model = YOLO(str(DEFAULT_MODEL_PATH))
                load_ms = round((time.perf_counter() - t0) * 1000, 2)
                is_onnx = False
                fmt = "PT (System)"
            else:
                yolo_model, temp_path, load_ms, is_onnx = _load_yolo_from_bytes(m_bytes, m_name)
                fmt = Path(m_name).suffix.lstrip(".").upper()

            names_map = getattr(yolo_model, "names", {}) or {}
            model_classes = list(names_map.values()) if isinstance(names_map, dict) else list(names_map)
            allowed_indices = get_plate_class_indices(yolo_model) if scope == "plates_only" else None

            total_det = 0
            confs: List[float] = []
            inf_times: List[float] = []
            detected_class_set: set[str] = set()

            for idx, (_img_name, img_bgr, _w, _h, _b64) in enumerate(decoded_images):
                dets, yolo_txt, inf_ms = run_yolo_on_image(
                    yolo_model, img_bgr, confidence, allowed_indices, is_onnx=is_onnx
                )
                inf_times.append(inf_ms)
                img_confs = [d.confidence for d in dets]
                total_det += len(dets)
                confs.extend(img_confs)
                for d in dets:
                    detected_class_set.add(d.class_name)

                per_image_map[idx]["results_by_model"].append({
                    "model_name": m_name,
                    "format": fmt,
                    "inference_ms": inf_ms,
                    "detection_count": len(dets),
                    "avg_confidence": round(sum(img_confs) / len(img_confs), 4) if img_confs else 0.0,
                    "detections": dets,
                    "yolo_txt": yolo_txt,
                })

            model_summaries.append({
                "model_name": m_name,
                "format": fmt,
                "load_time_ms": load_ms,
                "avg_inference_ms": round(sum(inf_times) / len(inf_times), 2) if inf_times else 0.0,
                "total_detections": total_det,
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
                "max_confidence": round(max(confs), 4) if confs else 0.0,
                "model_classes": model_classes,
                "detected_classes": sorted(detected_class_set),
            })
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError as exc:
                    logger.warning("Could not remove temp comparison model %s: %s", temp_path, exc)

    return {
        "success": True,
        "total_images": len(decoded_images),
        "confidence": confidence,
        "scope": scope,
        "models": model_summaries,
        "images": per_image_map,
    }


@router.post("/export")
async def export_model_test_results(req: ExportRequest):
    if not req.results:
        raise HTTPException(status_code=400, detail="No detection results to export.")

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in req.results:
            base_stem = Path(item.filename).stem
            txt_path = f"labels/{base_stem}.txt" if req.format == "images_labels" else f"{base_stem}.txt"
            zf.writestr(txt_path, item.yolo_txt or "")

            if req.format == "images_labels" and item.image_base64:
                try:
                    _header, data = item.image_base64.split(",", 1)
                    raw_bytes = base64.b64decode(data)
                    zf.writestr(f"images/{item.filename}", raw_bytes)
                except Exception as err:
                    logger.warning("Error encoding image for zip: %s", err)

    zip_buffer.seek(0)
    zip_filename = "yolo_labels_only.zip" if req.format == "labels_only" else "yolo_dataset_images_labels.zip"

    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f"attachment; filename={zip_filename}",
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )
