import io
import os
import tempfile
import zipfile
import base64
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel
from ultralytics import YOLO

router = APIRouter(
    prefix="/api/model-test",
    tags=["Model Testing & Verification"]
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


class ExportRequest(BaseModel):
    format: str 
    results: List[ImageResult]


def is_plate_class(name: str) -> bool:
    """
    Check if a class name strictly represents a license plate / number plate.
    Filters out vehicles, pedestrians, traffic items, and arbitrary COCO classes.
    """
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
    """
    Find all class indices in the model that correspond to license plates or number plates.
    """
    if not hasattr(model, "names") or not model.names:
        return [0]

    if len(model.names) == 1:
        return [int(list(model.names.keys())[0])]

    matched = []
    for idx, name in model.names.items():
        if is_plate_class(name):
            matched.append(int(idx))

    return matched


def run_yolo_on_image(
    model: YOLO,
    img_bgr: np.ndarray,
    conf: float,
    plate_indices: list[int]
) -> tuple[List[DetectionItem], str]:
    """
    Runs YOLO detection using imgsz=1280 and GPU/CPU device matching app/services/ai_detector.py.
    """
  
    if len(model.names) > 1 and not plate_indices:
        return [], ""

    h, w = img_bgr.shape[:2]
    device = 0 if torch.cuda.is_available() else "cpu"

    results = model.predict(
        source=img_bgr,
        conf=conf,
        imgsz=IMAGE_SIZE,
        device=device,
        verbose=False,
    )

    detections: List[DetectionItem] = []
    yolo_lines: List[str] = []

    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls_idx = int(b.cls[0].item())
            cls_name = model.names.get(cls_idx, f"class_{cls_idx}") if hasattr(model, "names") else "license_plate"

            if len(model.names) > 1 and cls_idx not in plate_indices:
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

            yolo_class_id = 0 if len(plate_indices) <= 1 else cls_idx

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

    return detections, "\n".join(yolo_lines)


@router.post("/run")
async def run_model_test(
    model_file: Optional[UploadFile] = File(None),
    files: List[UploadFile] = File(...),
    confidence: float = Form(0.25),
):
    temp_model_path: Optional[str] = None
    model: Optional[YOLO] = None

    try:
        if model_file and model_file.filename and model_file.filename.endswith(".pt"):
            model_bytes = await model_file.read()
            if len(model_bytes) > 0:
                with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                    tmp.write(model_bytes)
                    temp_model_path = tmp.name
                model = YOLO(temp_model_path)

        if model is None:
            if not DEFAULT_MODEL_PATH.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Default model not found at {DEFAULT_MODEL_PATH}. Please upload a best.pt model.",
                )
            model = YOLO(str(DEFAULT_MODEL_PATH))
        plate_indices = get_plate_class_indices(model)
        all_model_classes = list(model.names.values()) if hasattr(model, "names") else ["license_plate"]
        matched_class_names = [model.names[i] for i in plate_indices if hasattr(model, "names") and i in model.names]

        warning_message: Optional[str] = None
        if len(model.names) > 1 and not plate_indices:
            warning_message = (
                f"Active model '{model_file.filename if model_file else 'System model'}' does not contain "
                f"a 'plate' or 'licence-plate' class (model classes: {', '.join(all_model_classes[:8])}{'...' if len(all_model_classes) > 8 else ''}). "
                f"Only number plate objects are tracked, so non-plate classes were filtered out and 0 plates were returned. "
                f"Please upload weights trained specifically for number plates or use the System best.pt."
            )

        extracted_images: List[tuple[str, bytes]] = []

        for upload in files:
            fname = upload.filename or "image.jpg"
            fbytes = await upload.read()
            if not fbytes:
                continue

            if fname.lower().endswith(".zip") or (fbytes[:4] == b"PK\x03\x04"):
                try:
                    with zipfile.ZipFile(io.BytesIO(fbytes), "r") as zf:
                        for inner_name in zf.namelist():
                            if inner_name.startswith("__MACOSX/") or inner_name.endswith("/"):
                                continue
                            ext = Path(inner_name).suffix.lower()
                            if ext in VALID_IMAGE_EXTS:
                                extracted_images.append((Path(inner_name).name, zf.read(inner_name)))
                except Exception as e:
                    logger.warning("Error reading zip %s: %s", fname, e)
            else:
                ext = Path(fname).suffix.lower()
                if ext in VALID_IMAGE_EXTS:
                    extracted_images.append((Path(fname).name, fbytes))

        if not extracted_images:
            raise HTTPException(
                status_code=400,
                detail="No valid images found in the upload. Please upload .jpg, .png, .webp files or a ZIP archive.",
            )

        results: List[ImageResult] = []
        total_detections = 0
        all_confidences: List[float] = []

        for img_name, img_bytes in extracted_images:
            np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue

            h, w = img_bgr.shape[:2]
            detections, yolo_txt = run_yolo_on_image(model, img_bgr, confidence, plate_indices)

            for d in detections:
                total_detections += 1
                all_confidences.append(d.confidence)

            max_dim = max(h, w)
            if max_dim > 1920:
                scale = 1920 / max_dim
                preview_img = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
            else:
                preview_img = img_bgr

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
                )
            )

        avg_conf = round(sum(all_confidences) / len(all_confidences), 3) if all_confidences else 0.0

        return {
            "success": True,
            "total_images": len(results),
            "total_detections": total_detections,
            "avg_confidence": avg_conf,
            "model_name": model_file.filename if model_file and model_file.filename else "System best.pt",
            "model_classes": all_model_classes,
            "plate_classes": matched_class_names,
            "warning": warning_message,
            "results": results,
        }

    finally:
        if temp_model_path and os.path.exists(temp_model_path):
            try:
                os.remove(temp_model_path)
            except Exception:
                pass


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
                    header, data = item.image_base64.split(",", 1)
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
