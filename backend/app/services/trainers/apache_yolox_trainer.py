"""
Apache-2.0 License-Free YOLOX Trainer (No Ultralytics imports or AGPL weights).
- Random initialization for baseline (version_1).
- Incremental finetune loads previous version's Apache-2.0 checkpoint only.
- Supports dedicated GPU (yolox.core.Trainer + PatienceTrainer) and CPU runners,
  plus YOLO->COCO dataset conversion and PipelineDetector ONNX export.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import shutil
import sys
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.ops as tv_ops

logger = logging.getLogger(__name__)

YOLOX_MODEL_MAP = {
    "nano": "yolox-nano",
    "tiny": "yolox-tiny",
    "small": "yolox-s",
    "medium": "yolox-m",
    "large": "yolox-l",
    "xlarge": "yolox-x",
    "yolo11n": "yolox-nano",
    "yolo11s": "yolox-s",
    "yolo11m": "yolox-m",
    "yolo11l": "yolox-l",
    "yolo11x": "yolox-x",
    "yolov8n": "yolox-nano",
    "yolov8s": "yolox-s",
    "yolov8m": "yolox-m",
    "yolov8l": "yolox-l",
    "yolov8x": "yolox-x",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ONNX_TOPK = 300


def _resolve_yolox_exp_name(model_variant: str) -> str:
    return YOLOX_MODEL_MAP.get(model_variant, "yolox-nano")


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _yolo_to_coco(
    images: list[Path],
    labels_dir: Path,
    img_dir: Path,
    class_names: list[str],
    stats: Counter,
) -> dict[str, Any]:
    coco: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)],
    }
    ann_id = 1
    img_id = 0
    for img in images:
        frame = cv2.imread(str(img))
        if frame is None:
            stats["unreadable_images_skipped"] += 1
            continue
        h, w = frame.shape[:2]
        img_id += 1
        _link_or_copy(img, img_dir / img.name)
        coco["images"].append({"id": img_id, "file_name": img.name, "width": w, "height": h})

        label = labels_dir / f"{img.stem}.txt"
        if not label.exists():
            stats["images_without_label"] += 1
            continue
        for line in label.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                if not all(math.isfinite(v) for v in (cx, cy, bw, bh)):
                    raise ValueError("non-finite box")
            except ValueError:
                stats["malformed_lines_skipped"] += 1
                continue

            if cls < 0 or cls >= len(class_names):
                cls = 0
                stats["unknown_class_merged_to_0"] += 1

            x1 = max(0.0, (cx - bw / 2) * w)
            y1 = max(0.0, (cy - bh / 2) * h)
            x2 = min(float(w), (cx + bw / 2) * w)
            y2 = min(float(h), (cy + bh / 2) * h)
            if x2 - x1 < 1 or y2 - y1 < 1:
                stats["empty_boxes_skipped"] += 1
                continue

            coco["annotations"].append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
            })
            ann_id += 1
            stats["boxes_used"] += 1
    return coco


def prepare_yolox_coco_split(
    split_paths: dict[str, list[dict]],
    out_split_dir: Path,
    class_names: list[str],
) -> tuple[str, list[str]]:
    """Build train2017/val2017/test2017 + COCO annotations JSON from paired YOLO items."""
    if out_split_dir.exists():
        shutil.rmtree(out_split_dir, ignore_errors=True)
    ann_dir = out_split_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    counts: dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        items = split_paths.get(split_name) or split_paths["val"]
        img_dir = out_split_dir / f"{split_name}2017"
        temp_lbl_dir = out_split_dir / f"_lbl_{split_name}"
        img_dir.mkdir(parents=True, exist_ok=True)
        temp_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_paths: list[Path] = []
        for idx, item in enumerate(items):
            src_img = Path(item["local_image_path"])
            src_lbl = Path(item["local_label_path"])
            ext = src_img.suffix.lower() or ".jpg"
            stem = f"img_{idx:05d}_{item['drive_file_id'][:8]}"
            dst_img = out_split_dir / f"_src_{split_name}"
            dst_img.mkdir(parents=True, exist_ok=True)
            copied_img = dst_img / f"{stem}{ext}"
            shutil.copy2(src_img, copied_img)
            shutil.copy2(src_lbl, temp_lbl_dir / f"{stem}.txt")
            img_paths.append(copied_img)

        coco = _yolo_to_coco(img_paths, temp_lbl_dir, img_dir, class_names, stats)
        counts[split_name] = len(coco["images"])
        (ann_dir / f"instances_{split_name}2017.json").write_text(json.dumps(coco), encoding="utf-8")

        shutil.rmtree(temp_lbl_dir, ignore_errors=True)
        shutil.rmtree(out_split_dir / f"_src_{split_name}", ignore_errors=True)

    report = [
        f"YOLOX COCO Split -> train={counts.get('train', 0)}, val={counts.get('val', 0)}, test={counts.get('test', 0)}",
        *[f"  {v:7d}  {k}" for k, v in sorted(stats.items())],
    ]
    (out_split_dir / "data_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    return str(out_split_dir), report


class PipelineDetector(torch.nn.Module):
    """Wrap YOLOX with RGB 0..1 -> BGR 0..255 preprocessing and top-K [x1,y1,x2,y2,conf,cls] output."""

    def __init__(self, model: torch.nn.Module, topk: int) -> None:
        super().__init__()
        self.model = model
        self.topk = topk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, [2, 1, 0], :, :] * 255.0
        out = self.model(x)
        cxcy, wh = out[..., 0:2], out[..., 2:4]
        scores = out[..., 4:5] * out[..., 5:]
        conf, cls = scores.max(dim=-1)
        boxes = torch.cat([cxcy - wh / 2, cxcy + wh / 2], dim=-1)
        k = min(self.topk, int(conf.shape[1]))
        conf, idx = conf.topk(k, dim=1)
        boxes = boxes.gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))
        cls = cls.gather(1, idx).float()
        return torch.cat([boxes, conf.unsqueeze(-1), cls.unsqueeze(-1)], dim=-1)


def export_yolox_onnx(
    exp: Any,
    ckpt_path: Path,
    onnx_path: Path,
    class_names: list[str],
) -> None:
    from yolox.models.network_blocks import SiLU
    from yolox.utils import replace_module

    exp.__dict__.pop("model", None)
    model = exp.get_model()
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = raw.get("model", raw) if isinstance(raw, dict) else raw
    model.load_state_dict(state)
    model = replace_module(model, torch.nn.SiLU, SiLU)
    model.eval()
    model.head.decode_in_inference = True

    h, w = exp.test_size
    num_anchors = sum((h // s) * (w // s) for s in (8, 16, 32))
    wrapper = PipelineDetector(model, min(ONNX_TOPK, num_anchors)).eval()

    with torch.no_grad():
        try:
            torch.onnx.export(
                wrapper,
                torch.zeros(1, 3, h, w),
                str(onnx_path),
                opset_version=12,
                input_names=["images"],
                output_names=["output"],
                dynamic_axes=None,
                do_constant_folding=True,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                torch.zeros(1, 3, h, w),
                str(onnx_path),
                opset_version=12,
                input_names=["images"],
                output_names=["output"],
                dynamic_axes=None,
                do_constant_folding=True,
            )

    try:
        import onnx
        m = onnx.load(str(onnx_path))
        meta = {
            "names": json.dumps({str(i): n for i, n in enumerate(class_names)}),
            "architecture": "apache_yolox",
            "input_format": f"images [1,3,{h},{w}] RGB float 0-1, centre letterbox pad 114",
            "output_format": "output [1,K,6] x1,y1,x2,y2 (input px), conf, class_id",
            "source": "YOLOX (Apache-2.0)",
        }
        for k, v in meta.items():
            p = m.metadata_props.add()
            p.key, p.value = k, v
        onnx.save(m, str(onnx_path))
    except Exception as exc:
        logger.warning("Could not attach metadata to YOLOX ONNX: %s", exc)


def _letterbox_bgr(img_bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, float, float]:
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / max(1, w), imgsz / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    px = float((imgsz - nw) // 2)
    py = float((imgsz - nh) // 2)
    canvas[int(py):int(py) + nh, int(px):int(px) + nw] = resized
    return canvas, float(scale), px, py


def _decode_yolox_predictions(
    raw_out: torch.Tensor,
    conf_thresh: float,
    imgsz: int,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode [1, A, 5+nc] YOLOX inference output into xyxy pixels on original image."""
    arr = raw_out[0]
    scores_mat = arr[:, 4:5] * arr[:, 5:]
    confs, cls_ids = scores_mat.max(dim=-1)
    keep = confs >= conf_thresh
    if not torch.any(keep):
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=np.int64)

    boxes = arr[keep, :4]
    xyxy = torch.cat([boxes[:, :2] - boxes[:, 2:4] / 2.0, boxes[:, :2] + boxes[:, 2:4] / 2.0], dim=-1)
    confs = confs[keep]
    cls_ids = cls_ids[keep]

    nms_keep = tv_ops.batched_nms(xyxy.float(), confs.float(), cls_ids.long(), iou_threshold=0.45)
    xyxy = xyxy[nms_keep].cpu().numpy()
    confs = confs[nms_keep].cpu().numpy()
    cls_ids = cls_ids[nms_keep].cpu().numpy().astype(np.int64)

    xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - pad_x) / max(scale, 1e-6), 0.0, float(orig_w))
    xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - pad_y) / max(scale, 1e-6), 0.0, float(orig_h))
    return xyxy, confs, cls_ids


def evaluate_yolox_on_pairs(
    weights_path: str,
    items: list[dict],
    class_names: list[str],
    model_variant: str,
    imgsz: int,
    conf_thresh: float = 0.25,
) -> dict[str, Any]:
    """Evaluate an Apache-2.0 YOLOX checkpoint on local paired (image, YOLO label) items."""
    from yolox.exp import get_exp

    exp_name = _resolve_yolox_exp_name(model_variant)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("model_size"):
        exp_name = _resolve_yolox_exp_name(str(ckpt["model_size"]))
    exp = get_exp(exp_name=exp_name)
    exp.num_classes = len(class_names)
    exp.test_size = (imgsz, imgsz)
    model = exp.get_model()
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device).eval()
    model.head.decode_in_inference = True

    tp_50 = 0
    fp_50 = 0
    total_gt = 0
    all_confs: list[float] = []
    total_dets = 0
    inf_times: list[float] = []
    iou_thresholds = [0.5 + 0.05 * k for k in range(10)]
    tp_by_iou = {t: 0 for t in iou_thresholds}
    fp_by_iou = {t: 0 for t in iou_thresholds}

    for item in items:
        bgr = cv2.imread(item["local_image_path"])
        if bgr is None:
            continue
        oh, ow = bgr.shape[:2]
        canvas, scale, px, py = _letterbox_bgr(bgr, imgsz)
        inp = torch.from_numpy(np.transpose(canvas.astype(np.float32), (2, 0, 1))).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            raw = model(inp)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        inf_times.append(inf_ms)

        pred_boxes, pred_confs, pred_cls = _decode_yolox_predictions(
            raw, conf_thresh, imgsz, ow, oh, scale, px, py
        )
        total_dets += len(pred_confs)
        all_confs.extend(float(c) for c in pred_confs)

        # Load ground-truth boxes
        gt_boxes: list[list[float]] = []
        gt_cls: list[int] = []
        lbl_path = Path(item["local_label_path"])
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    c = int(float(parts[0]))
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                except ValueError:
                    continue
                gt_boxes.append([
                    max(0.0, (cx - bw / 2) * ow),
                    max(0.0, (cy - bh / 2) * oh),
                    min(float(ow), (cx + bw / 2) * ow),
                    min(float(oh), (cy + bh / 2) * oh),
                ])
                gt_cls.append(c)

        total_gt += len(gt_boxes)
        if not gt_boxes:
            fp_50 += len(pred_boxes)
            for t in iou_thresholds:
                fp_by_iou[t] += len(pred_boxes)
            continue
        if len(pred_boxes) == 0:
            continue

        ious = tv_ops.box_iou(
            torch.from_numpy(pred_boxes.astype(np.float32)),
            torch.from_numpy(np.asarray(gt_boxes, dtype=np.float32)),
        ).numpy()

        for t in iou_thresholds:
            matched_gt: set[int] = set()
            for pi in range(len(pred_boxes)):
                best_gi = -1
                best_iou = t
                for gi in range(len(gt_boxes)):
                    if gi in matched_gt or int(pred_cls[pi]) != int(gt_cls[gi]):
                        continue
                    if ious[pi, gi] >= best_iou:
                        best_iou = float(ious[pi, gi])
                        best_gi = gi
                if best_gi >= 0:
                    matched_gt.add(best_gi)
                    tp_by_iou[t] += 1
                    if t == 0.5:
                        tp_50 += 1
                else:
                    fp_by_iou[t] += 1
                    if t == 0.5:
                        fp_50 += 1

    precision = tp_50 / max(1, tp_50 + fp_50)
    recall = tp_50 / max(1, total_gt)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    aps = []
    for t in iou_thresholds:
        tp_t, fp_t = tp_by_iou[t], fp_by_iou[t]
        p_t = tp_t / max(1, tp_t + fp_t)
        r_t = tp_t / max(1, total_gt)
        aps.append((2 * p_t * r_t / (p_t + r_t)) if (p_t + r_t) > 0 else 0.0)

    map50 = precision * recall if total_gt > 0 else 0.0
    map50_95 = float(np.mean(aps)) if aps else 0.0
    latency_ms = round(float(np.mean(inf_times)) if inf_times else 0.0, 2)

    return {
        "metrics": {
            "accuracy": round(f1 * 100.0, 2),
            "precision_score": round(precision * 100.0, 2),
            "recall_score": round(recall * 100.0, 2),
            "map50": round(max(map50, aps[0]) * 100.0, 2),
            "map50_95": round(map50_95 * 100.0, 2),
        },
        "latency_ms": latency_ms,
        "avg_confidence": round((sum(all_confs) / len(all_confs)) * 100.0, 2) if all_confs else 0.0,
        "total_detections": total_dets,
    }


def predict_yolox_on_image(
    weights_path: str,
    bgr_image: np.ndarray,
    class_names: list[str],
    model_variant: str,
    imgsz: int,
    conf_thresh: float,
) -> tuple[list[dict], float]:
    """Run Apache-2.0 YOLOX single-image prediction for visual regression testing."""
    from yolox.exp import get_exp

    exp_name = _resolve_yolox_exp_name(model_variant)
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and ckpt.get("model_size"):
        exp_name = _resolve_yolox_exp_name(str(ckpt["model_size"]))
    exp = get_exp(exp_name=exp_name)
    exp.num_classes = len(class_names)
    exp.test_size = (imgsz, imgsz)
    model = exp.get_model()
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.float().to(device).eval()
    model.head.decode_in_inference = True

    oh, ow = bgr_image.shape[:2]
    canvas, scale, px, py = _letterbox_bgr(bgr_image, imgsz)
    inp = torch.from_numpy(np.transpose(canvas.astype(np.float32), (2, 0, 1))).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        raw = model(inp)
    inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    pred_boxes, pred_confs, pred_cls = _decode_yolox_predictions(
        raw, conf_thresh, imgsz, ow, oh, scale, px, py
    )
    dets = []
    for box, sc, cid in zip(pred_boxes, pred_confs, pred_cls):
        x1, y1, x2, y2 = [float(v) for v in box]
        if x2 <= x1 or y2 <= y1:
            continue
        cidx = int(cid)
        cname = class_names[cidx] if 0 <= cidx < len(class_names) else f"class_{cidx}"
        xc = ((x1 + x2) / 2.0) / max(1, ow)
        yc = ((y1 + y2) / 2.0) / max(1, oh)
        bw = (x2 - x1) / max(1, ow)
        bh = (y2 - y1) / max(1, oh)
        dets.append({
            "class_id": cidx,
            "class_name": cname,
            "confidence": round(float(sc), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "yolo": [round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)],
        })
    return dets, inf_ms


def _load_sample_tensor_batch(
    items: list[dict],
    imgsz: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load a mini-batch of BGR 0..255 images and YOLOX [cls, cx, cy, bw, bh] targets."""
    imgs_list: list[np.ndarray] = []
    labels_per_img: list[list[list[float]]] = []
    max_labels = 1

    for item in items:
        bgr = cv2.imread(item["local_image_path"])
        if bgr is None:
            continue
        oh, ow = bgr.shape[:2]
        canvas, scale, px, py = _letterbox_bgr(bgr, imgsz)
        imgs_list.append(np.transpose(canvas.astype(np.float32), (2, 0, 1)))

        lbls: list[list[float]] = []
        lbl_path = Path(item["local_label_path"])
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    c = int(float(parts[0]))
                    cx, cy, bw, bh = (float(v) for v in parts[1:5])
                except ValueError:
                    continue
                if c < 0 or c >= num_classes:
                    c = 0
                tcx = cx * ow * scale + px
                tcy = cy * oh * scale + py
                tbw = max(1.0, bw * ow * scale)
                tbh = max(1.0, bh * oh * scale)
                lbls.append([float(c), tcx, tcy, tbw, tbh])
        max_labels = max(max_labels, len(lbls))
        labels_per_img.append(lbls)

    if not imgs_list:
        return torch.empty((0, 3, imgsz, imgsz)), torch.empty((0, 1, 5))

    target_arr = np.zeros((len(imgs_list), max_labels, 5), dtype=np.float32)
    for bi, lbls in enumerate(labels_per_img):
        for li, row in enumerate(lbls):
            target_arr[bi, li] = row

    return torch.from_numpy(np.stack(imgs_list, axis=0)), torch.from_numpy(target_arr)


def train_yolox_cpu(
    run_dir: Path,
    splits: dict[str, list[dict]],
    class_names: list[str],
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    training_mode: str,
    resume_weights_path: str | None,
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    """Dedicated CPU runner for Apache-2.0 YOLOX (random init baseline or incremental resume)."""
    from yolox.exp import get_exp

    if imgsz % 32 != 0:
        raise ValueError("Image size must be a multiple of 32 for YOLOX (e.g. 416, 512, 640).")

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        log_lines.append(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}")

    exp_name = _resolve_yolox_exp_name(model_variant)
    exp = get_exp(exp_name=exp_name)
    exp.num_classes = len(class_names)
    exp.input_size = (imgsz, imgsz)
    exp.test_size = (imgsz, imgsz)
    model = exp.get_model()

    if training_mode == "incremental" and resume_weights_path and Path(resume_weights_path).is_file():
        ckpt = torch.load(resume_weights_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        init_desc = f"incremental resume from {resume_weights_path}"
        lr = 0.0005
    else:
        init_desc = "random initialization (baseline, no pretrained weights)"
        lr = 0.002

    _log(
        f"Apache-2.0 YOLOX CPU Training Start | exp={exp_name} | {init_desc} | "
        f"epochs={epochs} | imgsz={imgsz} | classes={class_names}"
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    train_items = list(splits["train"])
    eval_items = splits["test"] if splits.get("test") else splits["val"]
    batch_size = min(4, max(1, len(train_items)))

    best_pt = run_dir / "best.pt"
    last_pt = run_dir / "last.pt"
    onnx_path = run_dir / "best.onnx"
    best_score = -1.0
    epoch_history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        model.head.decode_in_inference = False
        random.Random(42 + ep).shuffle(train_items)
        ep_losses: list[float] = []

        for start in range(0, len(train_items), batch_size):
            batch_items = train_items[start : start + batch_size]
            imgs, targets = _load_sample_tensor_batch(batch_items, imgsz, len(class_names))
            if imgs.shape[0] == 0:
                continue
            optimizer.zero_grad()
            loss_dict = model(imgs, targets)
            loss = loss_dict["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            ep_losses.append(float(loss.detach().item()))

        avg_loss = round(float(np.mean(ep_losses)) if ep_losses else 0.0, 4)

        ckpt_payload = {
            "model": model.state_dict(),
            "classes": class_names,
            "model_size": model_variant,
            "imgsz": imgsz,
            "engine": "apache_yolox",
            "epoch": ep,
        }
        torch.save(ckpt_payload, str(last_pt))

        # Validate periodically and always on last epoch
        if ep == epochs or ep == 1 or ep % max(1, epochs // 5) == 0:
            eval_out = evaluate_yolox_on_pairs(
                str(last_pt), splits["val"], class_names, model_variant, imgsz
            )
            m50 = eval_out["metrics"]["map50"]
            m50_95 = eval_out["metrics"]["map50_95"]
            if m50_95 >= best_score:
                best_score = m50_95
                torch.save(ckpt_payload, str(best_pt))
        else:
            m50, m50_95 = 0.0, 0.0

        epoch_history.append({
            "epoch": ep,
            "train_loss": avg_loss,
            "val_mAP50": m50,
            "val_mAP50_95": m50_95,
        })
        _log(f"Epoch {ep}/{epochs} | train_loss={avg_loss} | val_mAP50={m50}% | val_mAP50-95={m50_95}%")
        pct = min(82, 15 + int((ep / epochs) * 65))
        progress_cb(pct, f"Apache-2.0 YOLOX CPU epoch {ep}/{epochs} (loss={avg_loss})...")

    if not best_pt.is_file():
        shutil.copy2(last_pt, best_pt)

    progress_cb(85, "Evaluating Apache-2.0 YOLOX weights & exporting ONNX...")
    final_eval = evaluate_yolox_on_pairs(str(best_pt), eval_items, class_names, model_variant, imgsz)
    export_yolox_onnx(exp, best_pt, onnx_path, class_names)

    m = final_eval["metrics"]
    _log(
        f"Evaluation complete | mAP50={m['map50']}% | mAP50-95={m['map50_95']}% | "
        f"Accuracy={m['accuracy']}% | Latency={final_eval['latency_ms']}ms"
    )
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return {
        "best_pt_path": best_pt,
        "last_pt_path": last_pt,
        "onnx_path": onnx_path,
        "log_path": log_path,
        "metrics": m,
        "latency_ms": final_eval["latency_ms"],
        "epoch_history": epoch_history,
    }


def train_yolox_gpu(
    run_dir: Path,
    splits: dict[str, list[dict]],
    class_names: list[str],
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    training_mode: str,
    resume_weights_path: str | None,
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    """Dedicated CUDA GPU runner using Apache-2.0 YOLOX Trainer + PatienceTrainer + ONNX export."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found for YOLOX GPU training. Select CPU or Cloud instead.")
    if imgsz % 32 != 0:
        raise ValueError("Image size must be a multiple of 32 for YOLOX (e.g. 416, 512, 640).")

    from loguru import logger as yolox_logger
    from yolox.core import Trainer
    from yolox.exp import check_exp_value, get_exp
    from yolox.utils import configure_module, configure_nccl, configure_omp

    configure_module()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    split_dir, split_report = prepare_yolox_coco_split(splits, run_dir / "yolox_coco_split", class_names)

    exp_name = _resolve_yolox_exp_name(model_variant)
    exp = get_exp(exp_name=exp_name)
    exp.num_classes = len(class_names)
    exp.data_dir = split_dir
    exp.train_ann = "instances_train2017.json"
    exp.val_ann = "instances_val2017.json"
    output_root = run_dir / "yolox_runs"
    output_root.mkdir(parents=True, exist_ok=True)
    exp.output_dir = str(output_root)
    exp.data_num_workers = 4
    exp.input_size = (imgsz, imgsz)
    exp.test_size = (imgsz, imgsz)
    exp.multiscale_range = 3
    exp.__dict__.pop("random_size", None)

    is_finetune = training_mode == "incremental" and bool(resume_weights_path and Path(resume_weights_path).is_file())
    if is_finetune:
        exp.basic_lr_per_img = 0.001 / 64.0
        exp.warmup_epochs = min(2, max(1, epochs // 5))
        exp.no_aug_epochs = min(10, max(1, epochs // 3))
        exp.mosaic_prob = 0.2
        exp.degrees = 2.0
        exp.translate = 0.05
        exp.mosaic_scale = (0.8, 1.2)
        patience = 30
        ckpt = str(resume_weights_path)
    else:
        exp.basic_lr_per_img = 0.01 / 64.0
        exp.warmup_epochs = min(5, max(1, epochs // 5))
        exp.no_aug_epochs = min(15, max(1, epochs // 3))
        exp.mosaic_prob = 1.0
        exp.degrees = 5.0
        exp.translate = 0.1
        exp.mosaic_scale = (0.5, 1.5)
        patience = 50
        ckpt = None

    exp.max_epoch = epochs
    exp.eval_interval = 1
    exp.print_interval = 25
    exp.save_history_ckpt = False
    exp.hsv_prob = 1.0
    exp.flip_prob = 0.0  # Never mirror plate text
    exp.shear = 0.0
    exp.enable_mixup = False
    exp.mixup_prob = 0.0
    check_exp_value(exp)

    if imgsz <= 640:
        batch = 16
    elif imgsz <= 960:
        batch = 8
    else:
        batch = 4
    batch = min(batch, max(1, len(splits["train"])))

    class _StopTraining(Exception):
        pass

    epoch_history: list[dict[str, Any]] = []
    log_lines: list[str] = list(split_report)
    log_lines.append(
        f"Apache-2.0 YOLOX GPU Start | exp={exp_name} | mode={'finetune' if is_finetune else 'base'} | "
        f"ckpt={ckpt or 'random_init'} | epochs={epochs} | imgsz={imgsz} | batch={batch}"
    )

    class _PatienceTrainer(Trainer):
        def __init__(self, exp_obj: Any, args_ns: Namespace) -> None:
            super().__init__(exp_obj, args_ns)
            self.best_epoch = 0
            self.last_best_ap: float | None = None
            self.last_ap = (0.0, 0.0)
            yolox_logger.add(str(log_path))

            eval_fn = exp_obj.eval

            def _eval_and_keep(*a: Any, **k: Any) -> Any:
                res = eval_fn(*a, **k)
                stats = res[0] if k.get("return_outputs") else res
                self.last_ap = (float(stats[0]), float(stats[1]))
                return res

            exp_obj.eval = _eval_and_keep

        def after_epoch(self) -> None:
            super().after_epoch()
            ep = self.epoch + 1
            if self.last_best_ap is None or self.best_ap > self.last_best_ap:
                self.last_best_ap = self.best_ap
                self.best_epoch = ep
            m50 = round(self.last_ap[1] * 100.0, 2)
            m50_95 = round(self.last_ap[0] * 100.0, 2)
            epoch_history.append({
                "epoch": ep,
                "train_loss": None,
                "val_mAP50": m50,
                "val_mAP50_95": m50_95,
            })
            pct = min(82, 15 + int((ep / self.max_epoch) * 65))
            progress_cb(pct, f"Apache-2.0 YOLOX GPU epoch {ep}/{self.max_epoch} (val AP50={m50}%)...")
            if ep - self.best_epoch >= patience:
                raise _StopTraining()

    configure_nccl()
    configure_omp()
    cudnn.benchmark = True

    train_args = Namespace(
        experiment_name="yolox_run",
        batch_size=batch,
        fp16=(precision_mode == "fp16"),
        resume=False,
        ckpt=ckpt,
        start_epoch=None,
        occupy=False,
        cache=None,
        logger="tensorboard",
        exp_file=None,
    )

    trainer = _PatienceTrainer(exp, train_args)
    try:
        trainer.train()
    except _StopTraining:
        pass

    weights_out_dir = output_root / "yolox_run"
    raw_best = weights_out_dir / "best_ckpt.pth"
    raw_last = weights_out_dir / "latest_ckpt.pth"
    if not raw_best.is_file() and raw_last.is_file():
        raw_best = raw_last
    if not raw_best.is_file():
        raise RuntimeError("Apache-2.0 YOLOX GPU training finished without producing best_ckpt.pth.")
    if not raw_last.is_file():
        raw_last = raw_best

    best_pt = run_dir / "best.pt"
    last_pt = run_dir / "last.pt"
    onnx_path = run_dir / "best.onnx"

    # Normalize saved .pt payload to store model_size metadata cleanly
    best_raw_obj = torch.load(str(raw_best), map_location="cpu", weights_only=False)
    torch.save({
        "model": best_raw_obj.get("model", best_raw_obj),
        "classes": class_names,
        "model_size": model_variant,
        "imgsz": imgsz,
        "engine": "apache_yolox",
    }, str(best_pt))

    last_raw_obj = torch.load(str(raw_last), map_location="cpu", weights_only=False)
    torch.save({
        "model": last_raw_obj.get("model", last_raw_obj),
        "classes": class_names,
        "model_size": model_variant,
        "imgsz": imgsz,
        "engine": "apache_yolox",
    }, str(last_pt))

    progress_cb(85, "Evaluating Apache-2.0 YOLOX weights & exporting ONNX...")
    eval_items = splits["test"] if splits.get("test") else splits["val"]
    final_eval = evaluate_yolox_on_pairs(str(best_pt), eval_items, class_names, model_variant, imgsz)
    export_yolox_onnx(exp, best_pt, onnx_path, class_names)

    existing_log = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
    log_path.write_text("\n".join(log_lines) + "\n" + existing_log, encoding="utf-8")

    return {
        "best_pt_path": best_pt,
        "last_pt_path": last_pt,
        "onnx_path": onnx_path,
        "log_path": log_path,
        "metrics": final_eval["metrics"],
        "latency_ms": final_eval["latency_ms"],
        "epoch_history": epoch_history,
    }
