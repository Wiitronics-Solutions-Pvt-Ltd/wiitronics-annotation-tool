import logging
import os
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best.pt"
DEBUG_DIR = BASE_DIR.parent / "debug_predictions"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

CONFIDENCE_THRESHOLD = 0.50
CUSTOM_CONFIDENCE_THRESHOLD = 0.25
IMAGE_SIZE = 1280
ALLOWED_MODEL_EXTENSIONS = {".pt", ".onnx"}


@dataclass
class CustomModelEntry:
    model_id: str
    filename: str
    file_path: str
    classes: list[dict]
    model: YOLO


_custom_models: dict[str, CustomModelEntry] = {}
_custom_models_lock = threading.Lock()


def _extract_model_classes(model: YOLO) -> list[dict]:
    """Extract ordered class_index and class_name entries from a YOLO model."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return [
            {"class_index": int(idx), "class_name": str(name)}
            for idx, name in sorted(names.items(), key=lambda item: int(item[0]))
        ]
    if isinstance(names, (list, tuple)):
        return [
            {"class_index": idx, "class_name": str(name)}
            for idx, name in enumerate(names)
        ]
    return []


def _run_yolo_detection(
    model: YOLO,
    image_bytes: bytes,
    conf: float,
    device: int | str,
    imgsz: int | None = None,
) -> list[dict]:
    """Run YOLO prediction on raw image bytes and return normalized bounding boxes."""
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image received")

    height, width = image.shape[:2]
    debug_image = image.copy()

    predict_kwargs: dict = {
        "source": image,
        "conf": conf,
        "device": device,
        "verbose": False,
    }
    if imgsz is not None:
        predict_kwargs["imgsz"] = imgsz

    results = model.predict(**predict_kwargs)
    detections: list[dict] = []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_index = int(box.cls[0].item())
            names = getattr(model, "names", {}) or {}
            if isinstance(names, dict):
                class_name = str(names.get(class_index, f"class_{class_index}"))
            elif isinstance(names, (list, tuple)) and 0 <= class_index < len(names):
                class_name = str(names[class_index])
            else:
                class_name = f"class_{class_index}"

            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))

            if x2 <= x1 or y2 <= y1:
                continue

            label = f"{class_name} {confidence:.1%}"
            label_y = max(25, int(y1) - 10)
            cv2.rectangle(debug_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
            cv2.putText(
                debug_image,
                label,
                (int(x1), label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

            detections.append({
                "class_index": class_index,
                "class_name": class_name,
                "confidence": confidence,
                "x1": x1 / width,
                "y1": y1 / height,
                "x2": x2 / width,
                "y2": y2 / height,
            })

    debug_path = DEBUG_DIR / "latest_detection.jpg"
    if not cv2.imwrite(str(debug_path), debug_image):
        logger.warning("Could not save debug image to %s", debug_path)

    return detections


class PlateDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(MODEL_PATH))

    def detect(self, image_bytes: bytes):
        return _run_yolo_detection(
            self.model,
            image_bytes,
            conf=CONFIDENCE_THRESHOLD,
            device=self.device,
            imgsz=IMAGE_SIZE,
        )


plate_detector = PlateDetector()


def detect_number_plates(image_bytes: bytes):
    return plate_detector.detect(image_bytes)


def load_custom_model(file_bytes: bytes, filename: str) -> dict:
    """Validate and load an uploaded .pt or .onnx model and return its metadata + classes."""
    clean_name = Path(filename or "model.pt").name
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_MODEL_EXTENSIONS:
        raise ValueError("Unsupported model format. Upload a .pt or .onnx file.")

    if not file_bytes:
        raise ValueError("Uploaded model file is empty.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        model = YOLO(tmp_path, task="detect") if ext == ".onnx" else YOLO(tmp_path)
        classes = _extract_model_classes(model)
        if not classes:
            raise ValueError(
                "Could not read class names from this model. Export your model with class names embedded."
            )

        model_id = uuid.uuid4().hex
        entry = CustomModelEntry(
            model_id=model_id,
            filename=clean_name,
            file_path=tmp_path,
            classes=classes,
            model=model,
        )
        with _custom_models_lock:
            _custom_models[model_id] = entry

        return {
            "model_id": model_id,
            "filename": clean_name,
            "classes": classes,
        }
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as cleanup_err:
                logger.warning("Could not clean up temporary custom model file %s: %s", tmp_path, cleanup_err)
        raise


def detect_with_custom_model(image_bytes: bytes, model_id: str) -> list[dict]:
    """Run inference using a previously uploaded custom .pt/.onnx model."""
    with _custom_models_lock:
        entry = _custom_models.get(model_id)

    if not entry:
        raise KeyError("Uploaded model was not found or has been removed. Please upload it again.")

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    return _run_yolo_detection(
        entry.model,
        image_bytes,
        conf=CUSTOM_CONFIDENCE_THRESHOLD,
        device=device,
        imgsz=None,
    )


def delete_custom_model(model_id: str) -> bool:
    """Unload a custom model and delete its temporary file."""
    with _custom_models_lock:
        entry = _custom_models.pop(model_id, None)

    if not entry:
        return False

    if entry.file_path and os.path.exists(entry.file_path):
        try:
            os.remove(entry.file_path)
        except OSError as exc:
            logger.warning("Could not remove temp model file %s: %s", entry.file_path, exc)
    return True
