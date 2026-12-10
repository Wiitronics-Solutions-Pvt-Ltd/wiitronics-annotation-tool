import base64
import io
import json
import logging
import zipfile
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel

from app.services.model_studio import (
    SUPPORTED_MODEL_EXTENSIONS,
    convert_model_bytes,
    extract_model_and_companions,
    inspect_model_bytes,
)
from app.services.universal_detector import (
    LoadedDetectorModel,
    VALID_PREPROCESS_MODES,
    get_plate_class_indices,
    load_detector_from_bytes,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/model-test",
    tags=["Model Testing & Verification"],
)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best.pt"

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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


def _extract_images_from_uploads(raw_pairs: List[tuple[str, bytes]]) -> List[tuple[str, bytes]]:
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


async def _resolve_model_payload(
    use_system_model: bool,
    model_file: Optional[UploadFile],
    model_folder_files: List[UploadFile],
) -> tuple[Optional[bytes], str, dict[str, bytes]]:
    if use_system_model:
        if not DEFAULT_MODEL_PATH.exists():
            raise HTTPException(status_code=404, detail="System best.pt was not found.")
        return DEFAULT_MODEL_PATH.read_bytes(), "best.pt", {}

    if model_folder_files:
        pairs = [(f.filename or "file", await f.read()) for f in model_folder_files if f.filename]
        try:
            primary_name, primary_bytes, companions = extract_model_and_companions(pairs)
            return primary_bytes, primary_name, companions
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if model_file and model_file.filename:
        ext = Path(model_file.filename).suffix.lower()
        if ext not in SUPPORTED_MODEL_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported model format. Upload .pt, .onnx, .pth, or .safetensors.",
            )
        return await model_file.read(), model_file.filename, {}

    raise HTTPException(status_code=400, detail="Please upload a model file or model folder.")


@router.post("/inspect")
async def inspect_model_endpoint(
    model_file: Optional[UploadFile] = File(None),
    model_folder_files: List[UploadFile] = File(default=[]),
    use_system_model: bool = Form(False),
):
    file_bytes, filename, companions = await _resolve_model_payload(
        use_system_model, model_file, model_folder_files
    )

    try:
        details = inspect_model_bytes(file_bytes or b"", filename, companion_files=companions)
        return {"success": True, "details": details}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inspection failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"Inspection failed: {exc}") from exc


@router.post("/convert")
async def convert_model_endpoint(
    model_file: Optional[UploadFile] = File(None),
    model_folder_files: List[UploadFile] = File(default=[]),
    use_system_model: bool = Form(False),
    target_format: str = Form("onnx"),
    precision: str = Form("fp32"),
    opset: int = Form(17),
):
    file_bytes, filename, companions = await _resolve_model_payload(
        use_system_model, model_file, model_folder_files
    )

    try:
        out_bytes, out_filename, info = convert_model_bytes(
            file_bytes=file_bytes or b"",
            filename=filename,
            target_format=target_format,
            precision=precision,
            opset=opset,
            companion_files=companions,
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
    model_folder_files: List[UploadFile] = File(default=[]),
    files: List[UploadFile] = File(...),
    confidence: float = Form(0.25),
    scope: str = Form("plates_only"),
    preprocess_mode: str = Form("auto"),
):
    detector: Optional[LoadedDetectorModel] = None
    norm_mode = preprocess_mode if preprocess_mode in VALID_PREPROCESS_MODES else "auto"

    try:
        if model_folder_files:
            pairs = [(f.filename or "file", await f.read()) for f in model_folder_files if f.filename]
            primary_name, primary_bytes, companions = extract_model_and_companions(pairs)
            detector = load_detector_from_bytes(
                primary_bytes, primary_name, companion_files=companions
            )
        elif model_file and model_file.filename:
            model_bytes = await model_file.read()
            detector = load_detector_from_bytes(model_bytes, model_file.filename)
        else:
            detector = load_detector_from_bytes(
                None, "best.pt", default_model_path=DEFAULT_MODEL_PATH
            )

        names_map = detector.names_map
        all_model_classes = [names_map[k] for k in sorted(names_map.keys())]
        plate_indices = get_plate_class_indices(names_map)
        allowed_indices = plate_indices if scope == "plates_only" else None
        matched_class_names = [names_map[i] for i in plate_indices if i in names_map]

        warning_message: Optional[str] = None
        if scope == "plates_only" and len(all_model_classes) > 1 and not plate_indices:
            warning_message = (
                f"Active model '{detector.model_name}' does not contain "
                f"a 'plate' or 'licence-plate' class (model classes: {', '.join(all_model_classes[:8])}{'...' if len(all_model_classes) > 8 else ''}). "
                f"Switch Scope to 'All Classes' to view all detections."
            )

        raw_pairs = [(u.filename or "image.jpg", await u.read()) for u in files]
        extracted_images = _extract_images_from_uploads(raw_pairs)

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
            raw_dets, yolo_txt, inf_ms = detector.run_image(
                img_bgr, confidence, allowed_indices, preprocess_mode=norm_mode
            )
            detections = [DetectionItem(**d) for d in raw_dets]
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
            "load_time_ms": detector.load_time_ms,
            "avg_inference_ms": avg_inf_ms,
            "model_name": detector.model_name,
            "architecture": detector.architecture,
            "model_classes": all_model_classes,
            "plate_classes": matched_class_names if scope == "plates_only" else all_model_classes,
            "scope": scope,
            "warning": warning_message,
            "results": results,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    finally:
        if detector is not None:
            detector.cleanup()


@router.post("/compare")
async def compare_models_endpoint(
    files: List[UploadFile] = File(...),
    model_files: List[UploadFile] = File(default=[]),
    include_system_model: bool = Form(False),
    confidence: float = Form(0.25),
    scope: str = Form("all"),
    preprocess_mode: str = Form("auto"),
):
    norm_mode = preprocess_mode if preprocess_mode in VALID_PREPROCESS_MODES else "auto"
    raw_pairs = [(u.filename or "image.jpg", await u.read()) for u in files]
    extracted_images = _extract_images_from_uploads(raw_pairs)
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
            detail="Please select at least 2 models to compare (.pt, .onnx, .pth, .safetensors, or System best.pt).",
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
        detector: Optional[LoadedDetectorModel] = None
        try:
            detector = load_detector_from_bytes(
                m_bytes,
                m_name,
                default_model_path=DEFAULT_MODEL_PATH if m_bytes is None else None,
            )

            names_map = detector.names_map
            model_classes = [names_map[k] for k in sorted(names_map.keys())]
            allowed_indices = get_plate_class_indices(names_map) if scope == "plates_only" else None

            total_det = 0
            confs: List[float] = []
            inf_times: List[float] = []
            detected_class_set: set[str] = set()

            for idx, (_img_name, img_bgr, _w, _h, _b64) in enumerate(decoded_images):
                raw_dets, yolo_txt, inf_ms = detector.run_image(
                    img_bgr, confidence, allowed_indices, preprocess_mode=norm_mode
                )
                dets = [DetectionItem(**d) for d in raw_dets]
                inf_times.append(inf_ms)
                img_confs = [d.confidence for d in dets]
                total_det += len(dets)
                confs.extend(img_confs)
                for d in dets:
                    detected_class_set.add(d.class_name)

                per_image_map[idx]["results_by_model"].append({
                    "model_name": detector.model_name,
                    "format": detector.file_format,
                    "architecture": detector.architecture,
                    "inference_ms": inf_ms,
                    "detection_count": len(dets),
                    "avg_confidence": round(sum(img_confs) / len(img_confs), 4) if img_confs else 0.0,
                    "detections": dets,
                    "yolo_txt": yolo_txt,
                })

            model_summaries.append({
                "model_name": detector.model_name,
                "format": detector.file_format,
                "architecture": detector.architecture,
                "load_time_ms": detector.load_time_ms,
                "avg_inference_ms": round(sum(inf_times) / len(inf_times), 2) if inf_times else 0.0,
                "total_detections": total_det,
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
                "max_confidence": round(max(confs), 4) if confs else 0.0,
                "model_classes": model_classes,
                "detected_classes": sorted(detected_class_set),
            })
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"{m_name}: {exc}") from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Comparison failed on model %s", m_name)
            raise HTTPException(status_code=500, detail=f"Comparison failed on '{m_name}': {exc}") from exc
        finally:
            if detector is not None:
                detector.cleanup()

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
