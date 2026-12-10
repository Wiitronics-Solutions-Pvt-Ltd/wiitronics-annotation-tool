import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision.ops as tv_ops
from onnx import numpy_helper
from ultralytics import YOLO

try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

from app.services.model_studio import (
    SUPPORTED_MODEL_EXTENSIONS,
    _extract_weights_classes_and_meta,
    _parse_classes_metadata,
    parse_companion_files,
)

logger = logging.getLogger(__name__)

VALID_PREPROCESS_MODES = {"auto", "yolo", "imagenet", "raw_255"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def is_plate_class(name: str) -> bool:
    """Return True if a class label refers to a number/license plate."""
    if not name:
        return False
    clean = str(name).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if "plate" in clean or "licence" in clean or "license" in clean:
        return True
    return clean in {"lp", "np", "anpr", "alpr"}


def get_plate_class_indices(names_map: dict[int, str]) -> list[int]:
    """Return class indices matching plate labels, or [0] for single/unnamed detectors."""
    if not names_map:
        return [0]
    if len(names_map) == 1:
        return [int(next(iter(names_map.keys())))]
    return [int(idx) for idx, name in names_map.items() if is_plate_class(name)]


def _classes_list_to_map(classes: list[dict]) -> dict[int, str]:
    return {int(c["class_id"]): str(c["class_name"]) for c in classes}


def _letterbox(img_rgb: np.ndarray, target_h: int, target_w: int) -> tuple[np.ndarray, float, float, float]:
    """Resize RGB image preserving aspect ratio with 114-gray padding."""
    orig_h, orig_w = img_rgb.shape[:2]
    scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    pad_x = float((target_w - new_w) // 2)
    pad_y = float((target_h - new_h) // 2)
    canvas[int(pad_y):int(pad_y) + new_h, int(pad_x):int(pad_x) + new_w] = resized
    return canvas, float(scale), pad_x, pad_y


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(x - x_max, -60.0, 60.0))
    return e / np.sum(e, axis=axis, keepdims=True)


def _apply_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_thresh: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if boxes_xyxy.shape[0] == 0:
        return boxes_xyxy, scores, class_ids
    keep = tv_ops.batched_nms(
        torch.from_numpy(boxes_xyxy.astype(np.float32)),
        torch.from_numpy(scores.astype(np.float32)),
        torch.from_numpy(class_ids.astype(np.int64)),
        iou_threshold=iou_thresh,
    ).cpu().numpy()
    return boxes_xyxy[keep], scores[keep], class_ids[keep]


def _unletterbox_boxes(
    boxes_xyxy: np.ndarray,
    in_w: int,
    in_h: int,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
) -> np.ndarray:
    """Map boxes from model input space (normalized 0..1 or pixels) back to original image pixels."""
    if boxes_xyxy.size == 0:
        return boxes_xyxy
    out = boxes_xyxy.astype(np.float32).copy()
    max_val = float(np.max(np.abs(out)))
    if max_val <= 1.5:
        out[:, [0, 2]] *= float(in_w)
        out[:, [1, 3]] *= float(in_h)
    out[:, [0, 2]] = (out[:, [0, 2]] - pad_x) / max(scale, 1e-6)
    out[:, [1, 3]] = (out[:, [1, 3]] - pad_y) / max(scale, 1e-6)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(orig_h))
    return out


def _format_detections(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    orig_w: int,
    orig_h: int,
    names_map: dict[int, str],
    allowed_indices: list[int] | None,
) -> tuple[list[dict], str]:
    detections: list[dict] = []
    yolo_lines: list[str] = []

    for i in range(len(scores)):
        cls_idx = int(class_ids[i])
        if allowed_indices is not None and len(names_map) > 1 and cls_idx not in allowed_indices:
            continue

        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        x1 = max(0.0, min(float(orig_w), x1))
        y1 = max(0.0, min(float(orig_h), y1))
        x2 = max(0.0, min(float(orig_w), x2))
        y2 = max(0.0, min(float(orig_h), y2))
        if x2 <= x1 or y2 <= y1:
            continue

        cls_name = names_map.get(cls_idx, f"class_{cls_idx}")
        score = float(scores[i])

        xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max(1, orig_w)))
        yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max(1, orig_h)))
        bw = max(0.0, min(1.0, (x2 - x1) / max(1, orig_w)))
        bh = max(0.0, min(1.0, (y2 - y1) / max(1, orig_h)))

        yolo_class_id = 0 if (allowed_indices is not None and len(allowed_indices) <= 1) else cls_idx
        detections.append({
            "class_id": yolo_class_id,
            "class_name": cls_name,
            "confidence": round(score, 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "yolo": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
        })
        yolo_lines.append(f"{yolo_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return detections, "\n".join(yolo_lines)


def _decode_cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    cx, cy, bw, bh = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    return np.stack([x1, y1, x2, y2], axis=-1)


def _decode_universal_outputs(
    raw_outputs: list[np.ndarray],
    output_names: list[str],
    conf: float,
    in_w: int,
    in_h: int,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    names_map: dict[int, str],
    arch_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode object detection tensors across YOLO, YOLOX, DETR, RF-DETR, RT-DETR, TorchVision, TF & NMS."""
    if not raw_outputs:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

    # Case 1: 3 or 4 outputs (TorchVision / TF OD API / MMDetection / ONNX-NMS)
    if len(raw_outputs) >= 3:
        boxes_arr = None
        scores_arr = None
        labels_arr = None
        num_det = None
        boxes_name = ""

        for name, arr in zip(output_names, raw_outputs):
            a = np.asarray(arr)
            lname = name.lower()
            if a.size == 1 and ("num" in lname or a.ndim <= 1):
                num_det = int(a.reshape(-1)[0])
                continue
            if a.ndim >= 2 and a.shape[-1] == 4:
                boxes_arr = a
                boxes_name = lname
                continue
            if np.issubdtype(a.dtype, np.integer) or "label" in lname or "class" in lname:
                if labels_arr is None:
                    labels_arr = a
                continue
            scores_arr = a

        # Disambiguate if both scores & labels are float arrays (common in TF OD API)
        if scores_arr is not None and labels_arr is None:
            cand_vectors = [
                (name, np.asarray(arr))
                for name, arr in zip(output_names, raw_outputs)
                if np.asarray(arr).shape[-1] != 4 and np.asarray(arr).size > 1
            ]
            if len(cand_vectors) >= 2:
                for name, arr in cand_vectors:
                    flat = arr.reshape(-1)
                    if np.all(np.isclose(flat, np.round(flat))):
                        labels_arr = arr
                    else:
                        scores_arr = arr

        if boxes_arr is not None and scores_arr is not None:
            b = boxes_arr.reshape(-1, 4).astype(np.float32)
            s = scores_arr.reshape(-1).astype(np.float32)
            l = labels_arr.reshape(-1).astype(np.int64) if labels_arr is not None else np.zeros(len(s), dtype=np.int64)
            limit = min(len(b), len(s), len(l))
            if num_det is not None and 0 <= num_det <= limit:
                limit = num_det
            b, s, l = b[:limit], s[:limit], l[:limit]
            if "detection_boxes" in boxes_name:
                b = b[:, [1, 0, 3, 2]]
            keep = s >= conf
            b, s, l = b[keep], s[keep], l[keep]
            b = _unletterbox_boxes(b, in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
            return b, s, l

    # Case 2: 2 outputs — DETR / RF-DETR / RT-DETR / YOLOS / Paddle
    if len(raw_outputs) == 2:
        a0, a1 = np.asarray(raw_outputs[0]), np.asarray(raw_outputs[1])

        # Paddle [N, 6] + num_detections [1]
        if (a0.ndim == 2 and a0.shape[-1] == 6 and a1.size == 1) or (a1.ndim == 2 and a1.shape[-1] == 6 and a0.size == 1):
            det_arr = a0 if a0.shape[-1] == 6 else a1
            n_val = int((a1 if a0.shape[-1] == 6 else a0).reshape(-1)[0])
            det_arr = det_arr[: max(0, min(len(det_arr), n_val))]
            raw_outputs = [det_arr]
        else:
            boxes_cand = a0 if (a0.ndim >= 2 and a0.shape[-1] == 4) else a1 if (a1.ndim >= 2 and a1.shape[-1] == 4) else None
            logits_cand = a1 if boxes_cand is a0 else a0
            if boxes_cand is not None and logits_cand.ndim >= 2:
                boxes = boxes_cand.reshape(-1, 4).astype(np.float32)
                logits = logits_cand.reshape(-1, logits_cand.shape[-1]).astype(np.float32)
                q = min(len(boxes), len(logits))
                boxes, logits = boxes[:q], logits[:q]

                if logits.min() < 0.0 or logits.max() > 1.0:
                    c_dim = logits.shape[1]
                    use_softmax = False
                    if c_dim >= 2:
                        if names_map and c_dim == len(names_map) + 1 and "rf-detr" not in arch_label.lower():
                            use_softmax = True
                        elif np.mean(logits[:, -1] - np.max(logits[:, :-1], axis=1)) > 1.0:
                            use_softmax = True
                    probs = _softmax(logits, axis=-1)[:, :-1] if use_softmax else _sigmoid(logits)
                else:
                    probs = logits

                if probs.shape[1] == 0:
                    return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

                class_ids = np.argmax(probs, axis=-1)
                scores = np.max(probs, axis=-1)
                mask = scores >= conf
                boxes, scores, class_ids = boxes[mask], scores[mask], class_ids[mask]
                if len(boxes) > 0:
                    is_cxcywh = bool(
                        np.any(boxes[:, 2] < boxes[:, 0])
                        or np.any(boxes[:, 3] < boxes[:, 1])
                        or "detr" in arch_label.lower()
                    )
                    if is_cxcywh:
                        boxes = _decode_cxcywh_to_xyxy(boxes)
                    boxes, scores, class_ids = _apply_nms(boxes, scores, class_ids, iou_thresh=0.55)
                    boxes = _unletterbox_boxes(boxes, in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
                return boxes, scores, class_ids

    # Case 3: Single output — End-to-End NMS or Raw YOLO / YOLOX
    arr = np.asarray(raw_outputs[0]).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        # Distinguish channels-first YOLO [1, 4+nc, N] (N >> 4+nc) from NMS [1, N, 6]
        if arr.shape[-1] in (6, 7) and arr.shape[1] <= 1000 and not (arr.shape[1] > arr.shape[2]):
            arr = arr[0]
        elif arr.shape[1] < arr.shape[2]:
            arr = arr[0].T
        else:
            arr = arr[0]
    elif arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    elif arr.ndim != 2:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

    if arr.shape[0] == 0 or arr.shape[1] < 5:
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

    # Check End-to-End NMS layout: [N, 6] or [N, 7]
    if arr.shape[1] in (6, 7) and arr.shape[0] <= 1000:
        sample = arr[: min(50, len(arr))]
        active_xyxy = sample[sample[:, 4] > 0.01]
        is_xyxy_nms = bool(
            len(active_xyxy) > 0
            and np.all(active_xyxy[:, 2] > active_xyxy[:, 0] + 1e-4)
            and np.all(active_xyxy[:, 3] > active_xyxy[:, 1] + 1e-4)
            and np.all((active_xyxy[:, 4] >= 0.0) & (active_xyxy[:, 4] <= 1.0))
            and np.all(np.isclose(active_xyxy[:, 5], np.round(active_xyxy[:, 5]), atol=1e-3))
        )
        if is_xyxy_nms:
            scores = arr[:, 4]
            mask = scores >= conf
            boxes = _unletterbox_boxes(arr[mask, :4], in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
            return boxes, scores[mask], arr[mask, 5].astype(np.int64)

        active_paddle = sample[sample[:, 1] > 0.01]
        is_paddle_nms = bool(
            len(active_paddle) > 0
            and np.all(np.isclose(active_paddle[:, 0], np.round(active_paddle[:, 0]), atol=1e-3))
            and np.all((active_paddle[:, 1] >= 0.0) & (active_paddle[:, 1] <= 1.0))
            and np.all(active_paddle[:, 4] > active_paddle[:, 2] + 1e-4)
            and np.all(active_paddle[:, 5] > active_paddle[:, 3] + 1e-4)
        )
        if is_paddle_nms:
            scores = arr[:, 1]
            mask = scores >= conf
            boxes = _unletterbox_boxes(arr[mask, 2:6], in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
            return boxes, scores[mask], arr[mask, 0].astype(np.int64)

        # Batch NMS [batch_id, x1, y1, x2, y2, cls, score]
        if arr.shape[1] == 7:
            active_batch = sample[sample[:, 6] > 0.01]
            if (
                len(active_batch) > 0
                and np.all(active_batch[:, 3] > active_batch[:, 1] + 1e-4)
                and np.all(active_batch[:, 4] > active_batch[:, 2] + 1e-4)
                and np.all(np.isclose(active_batch[:, 5], np.round(active_batch[:, 5]), atol=1e-3))
            ):
                scores = arr[:, 6]
                mask = scores >= conf
                boxes = _unletterbox_boxes(arr[mask, 1:5], in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
                return boxes, scores[mask], arr[mask, 5].astype(np.int64)

    # Raw YOLO / YOLOX: [N, 4+nc] or [N, 5+nc]
    ncols = arr.shape[1]
    nc = len(names_map)
    has_objectness = False
    if nc > 0 and ncols == 5 + nc:
        has_objectness = True
    elif nc > 0 and ncols == 4 + nc:
        has_objectness = False
    elif ncols >= 6 and ("yolox" in arch_label.lower() or "yolov5" in arch_label.lower()):
        has_objectness = True

    if has_objectness and ncols > 5:
        obj = arr[:, 4:5]
        cls_raw = arr[:, 5:]
        if obj.min() < 0.0 or obj.max() > 1.0:
            obj = _sigmoid(obj)
        if cls_raw.min() < 0.0 or cls_raw.max() > 1.0:
            cls_raw = _sigmoid(cls_raw)
        scores_mat = obj * cls_raw
    else:
        scores_mat = arr[:, 4:]
        if scores_mat.min() < 0.0 or scores_mat.max() > 1.0:
            scores_mat = _sigmoid(scores_mat)

    class_ids = np.argmax(scores_mat, axis=1)
    scores = np.max(scores_mat, axis=1)
    mask = scores >= conf
    if not np.any(mask):
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

    boxes = _decode_cxcywh_to_xyxy(arr[mask, :4])
    scores = scores[mask]
    class_ids = class_ids[mask]
    boxes, scores, class_ids = _apply_nms(boxes, scores, class_ids, iou_thresh=0.45)
    boxes = _unletterbox_boxes(boxes, in_w, in_h, orig_w, orig_h, scale, pad_x, pad_y)
    return boxes, scores, class_ids


@dataclass
class LoadedDetectorModel:
    model_name: str
    file_format: str
    architecture: str
    names_map: dict[int, str]
    load_time_ms: float
    temp_path: str | None
    predict_fn: Callable[[np.ndarray, float, list[int] | None, str], tuple[list[dict], str, float]]

    def run_image(
        self,
        img_bgr: np.ndarray,
        conf: float,
        allowed_indices: list[int] | None,
        preprocess_mode: str = "auto",
    ) -> tuple[list[dict], str, float]:
        return self.predict_fn(img_bgr, conf, allowed_indices, preprocess_mode)

    def cleanup(self) -> None:
        if self.temp_path and os.path.exists(self.temp_path):
            try:
                os.remove(self.temp_path)
            except OSError as exc:
                logger.warning("Could not remove temp model %s: %s", self.temp_path, exc)
            self.temp_path = None


def _build_ultralytics_runner(
    ultra_model: Any,
    model_name: str,
    file_format: str,
    arch_label: str,
    load_ms: float,
    temp_path: str | None,
    imgsz_default: int | None = 1280,
    is_onnx: bool = False,
) -> LoadedDetectorModel:
    raw_names = getattr(ultra_model, "names", {}) or {}
    names_map = _classes_list_to_map(_parse_classes_metadata(raw_names))

    def _predict(img_bgr: np.ndarray, conf: float, allowed_indices: list[int] | None, preprocess_mode: str) -> tuple[list[dict], str, float]:
        if allowed_indices is not None and len(names_map) > 1 and not allowed_indices:
            return [], "", 0.0

        h, w = img_bgr.shape[:2]
        device: int | str = 0 if (torch.cuda.is_available() and not is_onnx) else "cpu"
        kwargs: dict[str, Any] = {
            "source": img_bgr,
            "conf": conf,
            "device": device,
            "verbose": False,
        }
        if not is_onnx and imgsz_default:
            kwargs["imgsz"] = imgsz_default

        t0 = time.perf_counter()
        results = ultra_model.predict(**kwargs)
        inf_ms = round((time.perf_counter() - t0) * 1000, 2)

        boxes_list = []
        scores_list = []
        cls_list = []
        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                boxes_list.append(b.xyxy[0].cpu().numpy())
                scores_list.append(float(b.conf[0].item()))
                cls_list.append(int(b.cls[0].item()))

        if not boxes_list:
            return [], "", inf_ms

        detections, yolo_txt = _format_detections(
            np.asarray(boxes_list, dtype=np.float32),
            np.asarray(scores_list, dtype=np.float32),
            np.asarray(cls_list, dtype=np.int64),
            w,
            h,
            names_map,
            allowed_indices,
        )
        return detections, yolo_txt, inf_ms

    return LoadedDetectorModel(
        model_name=model_name,
        file_format=file_format,
        architecture=arch_label,
        names_map=names_map,
        load_time_ms=load_ms,
        temp_path=temp_path,
        predict_fn=_predict,
    )


def _detect_onnx_auto_normalization(onnx_model: onnx.ModelProto, outputs: list[dict], meta: dict[str, str], companion: dict[str, Any]) -> str:
    """Inspect ONNX initial graph nodes and metadata to pick default input normalization."""
    if companion.get("image_mean"):
        return "imagenet"

    # Check if early graph nodes already divide/multiply by 255 or subtract Pixel Means (103..128)
    first_input = onnx_model.graph.input[0].name if onnx_model.graph.input else ""
    init_map = {init.name: init for init in onnx_model.graph.initializer}
    frontier = {first_input}
    for node in onnx_model.graph.node[:20]:
        if any(inp in frontier for inp in node.input):
            for out in node.output:
                frontier.add(out)
            if node.op_type in ("Div", "Mul", "Sub"):
                for inp in node.input:
                    init = init_map.get(inp)
                    if init is not None:
                        try:
                            val = np.asarray(numpy_helper.to_array(init), dtype=np.float32)
                            if val.size == 1 and (np.isclose(val.item(), 255.0, atol=1.0) or np.isclose(val.item(), 1.0 / 255.0, atol=1e-4)):
                                return "raw_255"
                            if np.any(val > 50.0):
                                return "raw_255"
                        except Exception as exc:
                            logger.debug("Graph normalization check skip: %s", exc)

    meta_str = " ".join(f"{k}:{v}".lower() for k, v in meta.items())
    if "ultralytics" in meta_str:
        return "yolo"

    if len(outputs) == 2:
        has_box = any(o.get("shape") and len(o["shape"]) >= 2 and o["shape"][-1] == 4 for o in outputs)
        if has_box:
            return "imagenet"

    return "yolo"


def _build_onnx_runner(
    tmp_path: str,
    model_name: str,
    load_ms_start: float,
    companion: dict[str, Any],
) -> LoadedDetectorModel:
    onnx_model = onnx.load(tmp_path)
    meta = {p.key: p.value for p in onnx_model.metadata_props}

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
    session = ort.InferenceSession(tmp_path, providers=providers)
    load_ms = round((time.perf_counter() - load_ms_start) * 1000, 2)

    inputs = session.get_inputs()
    outputs = session.get_outputs()
    output_names = [o.name for o in outputs]
    out_meta = [{"name": o.name, "shape": list(o.shape)} for o in outputs]

    classes = (
        _parse_classes_metadata(
            meta.get("names") or meta.get("classes") or meta.get("class_names") or meta.get("id2label") or meta.get("labels")
        )
        or companion["classes"]
    )
    names_map = _classes_list_to_map(classes)

    from app.services.model_studio import _detect_onnx_architecture
    in_meta = [{"name": i.name, "shape": list(i.shape)} for i in inputs]
    arch_label = _detect_onnx_architecture(onnx_model, in_meta, out_meta, meta)
    auto_norm = _detect_onnx_auto_normalization(onnx_model, out_meta, meta, companion)

    # Determine primary image input layout & spatial resolution
    img_inp = next((i for i in inputs if len(i.shape) in (3, 4)), inputs[0])
    shp = list(img_inp.shape)
    is_nhwc = len(shp) == 4 and shp[3] == 3 and shp[1] != 3

    default_sz = 640
    comp_sz = companion.get("input_size")
    if isinstance(comp_sz, int) and comp_sz > 0:
        default_sz = comp_sz
    elif isinstance(comp_sz, list) and len(comp_sz) == 2 and all(isinstance(x, int) and x > 0 for x in comp_sz):
        default_sz = int(comp_sz[0])

    if len(shp) == 4:
        raw_h = shp[1] if is_nhwc else shp[2]
        raw_w = shp[2] if is_nhwc else shp[3]
    elif len(shp) == 3:
        is_nhwc = shp[2] == 3
        raw_h = shp[0] if is_nhwc else shp[1]
        raw_w = shp[1] if is_nhwc else shp[2]
    else:
        raw_h, raw_w = default_sz, default_sz

    in_h = int(raw_h) if isinstance(raw_h, int) and raw_h > 0 else default_sz
    in_w = int(raw_w) if isinstance(raw_w, int) and raw_w > 0 else default_sz

    def _predict(img_bgr: np.ndarray, conf: float, allowed_indices: list[int] | None, preprocess_mode: str) -> tuple[list[dict], str, float]:
        if allowed_indices is not None and len(names_map) > 1 and not allowed_indices:
            return [], "", 0.0

        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        letterboxed, scale, pad_x, pad_y = _letterbox(img_rgb, in_h, in_w)

        mode = auto_norm if preprocess_mode == "auto" else preprocess_mode
        inp_type = str(img_inp.type).lower()
        if "uint8" in inp_type:
            img_arr = letterboxed.astype(np.uint8)
        elif mode == "imagenet":
            mean = np.asarray(companion.get("image_mean") or IMAGENET_MEAN, dtype=np.float32)
            std = np.asarray(companion.get("image_std") or IMAGENET_STD, dtype=np.float32)
            img_arr = ((letterboxed.astype(np.float32) / 255.0) - mean) / std
        elif mode == "raw_255":
            img_arr = letterboxed.astype(np.float32)
        else:
            img_arr = letterboxed.astype(np.float32) / 255.0

        if not is_nhwc:
            img_arr = np.transpose(img_arr, (2, 0, 1))
        if len(shp) == 4:
            img_arr = np.expand_dims(img_arr, axis=0)
        if "float16" in inp_type:
            img_arr = img_arr.astype(np.float16)

        feed: dict[str, np.ndarray] = {}
        for inp in inputs:
            if inp.name == img_inp.name:
                feed[inp.name] = np.ascontiguousarray(img_arr)
                continue
            lname = inp.name.lower()
            it = str(inp.type).lower()
            np_dt = np.int64 if "int64" in it else np.int32 if "int32" in it else np.float32
            if "size" in lname or "im_shape" in lname:
                feed[inp.name] = np.array([[in_h, in_w]], dtype=np_dt)
            elif "scale_factor" in lname:
                feed[inp.name] = np.array([[1.0, 1.0]], dtype=np.float32)
            elif "mask" in lname:
                feed[inp.name] = np.ones((1, in_h, in_w), dtype=np.bool_ if "bool" in it else np_dt)
            else:
                concrete_shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
                feed[inp.name] = np.ones(concrete_shape, dtype=np_dt)

        t0 = time.perf_counter()
        raw_outs = session.run(output_names, feed)
        inf_ms = round((time.perf_counter() - t0) * 1000, 2)

        boxes, scores, class_ids = _decode_universal_outputs(
            raw_outs,
            output_names,
            conf,
            in_w,
            in_h,
            orig_w,
            orig_h,
            scale,
            pad_x,
            pad_y,
            names_map,
            arch_label,
        )
        detections, yolo_txt = _format_detections(
            boxes,
            scores,
            class_ids,
            orig_w,
            orig_h,
            names_map,
            allowed_indices,
        )
        return detections, yolo_txt, inf_ms

    return LoadedDetectorModel(
        model_name=model_name,
        file_format="ONNX",
        architecture=arch_label,
        names_map=names_map,
        load_time_ms=load_ms,
        temp_path=tmp_path,
        predict_fn=_predict,
    )


def _flatten_torch_outputs(output: Any) -> tuple[list[np.ndarray], list[str]]:
    """Convert TorchVision dicts, HF/DETR ModelOutput dicts, tuples, or raw Tensors into numpy arrays."""
    if isinstance(output, torch.Tensor):
        return [output.detach().cpu().numpy()], ["output0"]
    if isinstance(output, (list, tuple)):
        if len(output) == 1 and isinstance(output[0], dict):
            return _flatten_torch_outputs(output[0])
        arrays: list[np.ndarray] = []
        names: list[str] = []
        for idx, item in enumerate(output):
            if isinstance(item, torch.Tensor):
                arrays.append(item.detach().cpu().numpy())
                names.append(f"output{idx}")
        return arrays, names
    if isinstance(output, dict):
        arrays = []
        names = []
        for k, v in output.items():
            if isinstance(v, torch.Tensor):
                arrays.append(v.detach().cpu().numpy())
                names.append(str(k))
        return arrays, names
    if hasattr(output, "__dict__"):
        return _flatten_torch_outputs({k: v for k, v in vars(output).items() if isinstance(v, torch.Tensor)})
    return [], []


def _build_pytorch_module_runner(
    module: torch.nn.Module,
    model_name: str,
    file_format: str,
    arch_label: str,
    classes: list[dict],
    load_ms: float,
    temp_path: str | None,
    is_torchvision_list_api: bool = False,
) -> LoadedDetectorModel:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    module = module.float().to(device).eval()
    names_map = _classes_list_to_map(classes)

    def _predict(img_bgr: np.ndarray, conf: float, allowed_indices: list[int] | None, preprocess_mode: str) -> tuple[list[dict], str, float]:
        if allowed_indices is not None and len(names_map) > 1 and not allowed_indices:
            return [], "", 0.0

        orig_h, orig_w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if is_torchvision_list_api:
            t_in = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = module([t_in])
            inf_ms = round((time.perf_counter() - t0) * 1000, 2)
            raw_outs, out_names = _flatten_torch_outputs(out)
            boxes, scores, class_ids = _decode_universal_outputs(
                raw_outs,
                out_names,
                conf,
                orig_w,
                orig_h,
                orig_w,
                orig_h,
                1.0,
                0.0,
                0.0,
                names_map,
                arch_label,
            )
        else:
            in_h, in_w = 640, 640
            letterboxed, scale, pad_x, pad_y = _letterbox(img_rgb, in_h, in_w)
            mode = (
                "imagenet"
                if (preprocess_mode == "auto" and "detr" in arch_label.lower())
                else ("yolo" if preprocess_mode == "auto" else preprocess_mode)
            )
            if mode == "imagenet":
                arr = ((letterboxed.astype(np.float32) / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
            elif mode == "raw_255":
                arr = letterboxed.astype(np.float32)
            else:
                arr = letterboxed.astype(np.float32) / 255.0

            batch = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                try:
                    out = module(batch)
                except Exception as direct_err:
                    # Fallback for TorchVision list-based nn.Module/TorchScript detectors
                    if "list" in str(direct_err).lower() or "expected 3d" in str(direct_err).lower():
                        out = module([batch[0]])
                    else:
                        raise
            inf_ms = round((time.perf_counter() - t0) * 1000, 2)
            raw_outs, out_names = _flatten_torch_outputs(out)
            boxes, scores, class_ids = _decode_universal_outputs(
                raw_outs,
                out_names,
                conf,
                in_w,
                in_h,
                orig_w,
                orig_h,
                scale,
                pad_x,
                pad_y,
                names_map,
                arch_label,
            )

        detections, yolo_txt = _format_detections(
            boxes,
            scores,
            class_ids,
            orig_w,
            orig_h,
            names_map,
            allowed_indices,
        )
        return detections, yolo_txt, inf_ms

    return LoadedDetectorModel(
        model_name=model_name,
        file_format=file_format,
        architecture=arch_label,
        names_map=names_map,
        load_time_ms=load_ms,
        temp_path=temp_path,
        predict_fn=_predict,
    )


def load_detector_from_bytes(
    model_bytes: bytes | None,
    filename: str,
    default_model_path: Path | None = None,
    companion_files: dict[str, bytes] | None = None,
) -> LoadedDetectorModel:
    """Load any supported model (.pt, .onnx, .pth, .safetensors) across architectures for detection."""
    companion = parse_companion_files(companion_files)

    if model_bytes is None:
        if not default_model_path or not default_model_path.exists():
            raise ValueError(f"Default system model not found at {default_model_path}.")
        t0 = time.perf_counter()
        yolo = YOLO(str(default_model_path))
        load_ms = round((time.perf_counter() - t0) * 1000, 2)
        return _build_ultralytics_runner(
            yolo,
            model_name="System best.pt",
            file_format="PT (System)",
            arch_label="Ultralytics YOLO",
            load_ms=load_ms,
            temp_path=None,
            imgsz_default=1280,
            is_onnx=False,
        )

    clean_name = Path(filename or "model.pt").name
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ValueError(
            f"Unsupported model format '{clean_name}'. Supported: .pt, .onnx, .pth, .safetensors."
        )
    if not model_bytes:
        raise ValueError("Uploaded model file is empty.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(model_bytes)
        tmp_path = tmp.name

    t0 = time.perf_counter()
    fmt_label = ext.lstrip(".").upper()

    try:
        if ext == ".onnx":
            return _build_onnx_runner(tmp_path, clean_name, t0, companion)

        if ext == ".pt":
            for loader_cls, arch_label in (
                (YOLO, "Ultralytics YOLO"),
                *(([(RTDETR, "Ultralytics RT-DETR")] if RTDETR is not None else [])),
            ):
                try:
                    ultra = loader_cls(tmp_path)
                    load_ms = round((time.perf_counter() - t0) * 1000, 2)
                    return _build_ultralytics_runner(
                        ultra,
                        model_name=clean_name,
                        file_format=fmt_label,
                        arch_label=arch_label,
                        load_ms=load_ms,
                        temp_path=tmp_path,
                        imgsz_default=1280 if loader_cls is YOLO else 640,
                        is_onnx=False,
                    )
                except Exception as exc:
                    logger.debug("%s runner fallback for %s: %s", arch_label, clean_name, exc)

        # Fallback: TorchScript, pickled nn.Module, or reconstructed checkpoint (.pt / .pth / .safetensors)
        _sd, classes, executable, extra_meta = _extract_weights_classes_and_meta(
            tmp_path, ext, companion=companion
        )
        load_ms = round((time.perf_counter() - t0) * 1000, 2)

        if executable is None:
            class_summary = ", ".join(c["class_name"] for c in classes[:8]) or "none embedded"
            raise ValueError(
                f"'{clean_name}' is a weights-only state_dict without a bundled execution graph "
                f"(classes: {class_summary}). To run inference on this architecture, upload its exported .onnx / TorchScript .pt, "
                f"or upload it inside a folder with its YOLO .yaml / config.json."
            )

        arch_hint = str(extra_meta.get("architecture") or "PyTorch Detector")
        is_tv_list = arch_hint == "torchvision_detection"
        readable_arch = {
            "yolo": "Ultralytics YOLO (Reconstructed)",
            "rtdetr": "Ultralytics RT-DETR (Reconstructed)",
            "torchvision_detection": "TorchVision Detector",
            "torchscript": "TorchScript Executable",
        }.get(arch_hint, arch_hint)

        return _build_pytorch_module_runner(
            executable,
            model_name=clean_name,
            file_format=fmt_label,
            arch_label=readable_arch,
            classes=classes,
            load_ms=load_ms,
            temp_path=tmp_path,
            is_torchvision_list_api=is_tv_list,
        )
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as cleanup_err:
                logger.warning("Could not remove temp detector %s: %s", tmp_path, cleanup_err)
        raise
