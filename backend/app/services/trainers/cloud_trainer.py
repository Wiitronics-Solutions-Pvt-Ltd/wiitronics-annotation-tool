from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

from app.services.trainers.apache_yolox_trainer import YOLOX_MODEL_MAP, prepare_yolox_coco_split


def _build_apache_cloud_script() -> str:
    """Return a standalone Apache-2.0 YOLOX cloud training script with zero ultralytics code."""
    return '''#!/usr/bin/env python3
"""Standalone Apache-2.0 YOLOX Cloud Training Script (Wiitronics)."""
from __future__ import annotations

import json
import os
import random
import shutil
import time
from argparse import Namespace
from pathlib import Path

import cv2
import onnx
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
from loguru import logger
from yolox.core import Trainer
from yolox.exp import check_exp_value, get_exp
from yolox.utils import configure_module, configure_nccl, configure_omp

MODEL_MAP = {
    "nano": "yolox-nano",
    "tiny": "yolox-tiny",
    "small": "yolox-s",
    "medium": "yolox-m",
    "large": "yolox-l",
    "xlarge": "yolox-x",
}


class PipelineDetector(nn.Module):
    """Export wrapper embedding image resize, pad, and YOLOX post-processing in ONNX."""

    def __init__(self, core_model: nn.Module, input_h: int, input_w: int, num_classes: int, conf_thresh: float = 0.05, nms_thresh: float = 0.45):
        super().__init__()
        self.core_model = core_model
        self.input_h = input_h
        self.input_w = input_w
        self.num_classes = num_classes
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh

    def forward(self, image_bgr: torch.Tensor) -> torch.Tensor:
        from torchvision.ops import batched_nms
        from yolox.utils import meshgrid

        _, _, h0, w0 = image_bgr.shape
        scale = torch.min(
            torch.tensor(self.input_h, dtype=torch.float32, device=image_bgr.device) / h0.float(),
            torch.tensor(self.input_w, dtype=torch.float32, device=image_bgr.device) / w0.float(),
        )
        nh = torch.clamp((h0.float() * scale).round().to(torch.int64), min=1)
        nw = torch.clamp((w0.float() * scale).round().to(torch.int64), min=1)
        resized = torch.nn.functional.interpolate(image_bgr.float(), size=(nh, nw), mode="bilinear", align_corners=False)
        padded = torch.full((1, 3, self.input_h, self.input_w), 114.0, dtype=torch.float32, device=image_bgr.device)
        padded[:, :, :nh, :nw] = resized
        raw = self.core_model(padded)
        strides = self.core_model.head.strides
        hw = [(self.input_h // s, self.input_w // s) for s in strides]
        grids, expanded_strides = [], []
        for (fh, fw), stride in zip(hw, strides):
            yv, xv = meshgrid([torch.arange(fh, device=raw.device), torch.arange(fw, device=raw.device)])
            grid = torch.stack((xv, yv), 2).view(1, -1, 2)
            grids.append(grid)
            expanded_strides.append(torch.full((*grid.shape[:2], 1), stride, device=raw.device, dtype=raw.dtype))
        outputs = raw.clone()
        outputs[..., :2] = (outputs[..., :2] + torch.cat(grids, dim=1)) * torch.cat(expanded_strides, dim=1)
        outputs[..., 2:4] = torch.exp(outputs[..., 2:4]) * torch.cat(expanded_strides, dim=1)

        pred = outputs[0]
        obj_conf = pred[:, 4:5]
        cls_conf, cls_pred = torch.max(pred[:, 5:], 1, keepdim=True)
        scores = (obj_conf * cls_conf).squeeze(1)
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1) / scale
        keep = scores >= self.conf_thresh
        boxes, scores, cls_ids = boxes[keep], scores[keep], cls_pred.squeeze(1)[keep]
        if boxes.shape[0] > 0:
            nms_keep = batched_nms(boxes, scores, cls_ids, self.nms_thresh)[:300]
            boxes, scores, cls_ids = boxes[nms_keep], scores[nms_keep], cls_ids[nms_keep].float()
            dets = torch.cat([boxes, scores.unsqueeze(1), cls_ids.unsqueeze(1)], dim=1)
        else:
            dets = torch.zeros((0, 6), dtype=torch.float32, device=raw.device)
        out = torch.zeros((1, 300, 6), dtype=torch.float32, device=raw.device)
        if dets.shape[0] > 0:
            out[0, : dets.shape[0]] = dets
        return out


def main() -> None:
    root = Path(__file__).resolve().parent
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    out_dir = root / "cloud_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    logger.add(str(log_path), level="INFO")

    variant = config["model_variant"]
    yolox_name = MODEL_MAP.get(variant, "yolox-m")
    imgsz = int(config["imgsz"])
    epochs = int(config["epochs"])
    num_classes = len(config["class_names"])
    fp16 = str(config["precision_mode"]).upper() == "FP16" and torch.cuda.is_available()
    prev_ckpt = root / "previous_best.pt"
    is_incremental = bool(config["training_mode"] == "incremental" and prev_ckpt.exists())

    exp = get_exp(None, yolox_name)
    exp.num_classes = num_classes
    exp.data_dir = str((root / "dataset_coco" / "split").resolve())
    exp.train_ann = "instances_train2017.json"
    exp.val_ann = "instances_val2017.json"
    exp.max_epoch = epochs
    exp.input_size = (imgsz, imgsz)
    exp.test_size = (imgsz, imgsz)
    exp.output_dir = str(out_dir.resolve())
    exp.exp_name = "yolox_cloud"
    exp.data_num_workers = 2 if torch.cuda.is_available() else 0
    exp.eval_interval = 1
    exp.basic_lr_per_img = (0.002 if is_incremental else 0.01) / 64.0
    if is_incremental:
        exp.warmup_epochs = 1
        exp.no_aug_epochs = min(3, max(1, epochs // 4))
    else:
        exp.warmup_epochs = min(3, max(1, epochs // 5))
        exp.no_aug_epochs = min(5, max(1, epochs // 4))

    check_exp_value(exp)
    configure_nccl()
    configure_omp()
    configure_module()
    cudnn.benchmark = bool(torch.cuda.is_available())
    random.seed(42)
    torch.manual_seed(42)

    args = Namespace(
        experiment_name=exp.exp_name,
        name=yolox_name,
        batch_size=8 if torch.cuda.is_available() else 4,
        devices=1 if torch.cuda.is_available() else 0,
        ckpt=str(prev_ckpt) if is_incremental else None,
        resume=False,
        start_epoch=0,
        fp16=fp16,
        occupy=False,
        cache=None,
        logger="tensorboard",
        opts=[],
    )

    trainer = Trainer(exp, args)
    start_ts = time.perf_counter()
    trainer.train()
    elapsed_s = time.perf_counter() - start_ts

    exp_dir = out_dir / exp.exp_name
    best_src = exp_dir / "best_ckpt.pth"
    last_src = exp_dir / "last_epoch_ckpt.pth"
    if not best_src.exists():
        best_src = last_src
    best_raw = torch.load(str(best_src), map_location="cpu", weights_only=False)
    torch.save({
        "model": best_raw.get("model", best_raw) if isinstance(best_raw, dict) else best_raw,
        "classes": config["class_names"],
        "model_size": variant,
        "imgsz": imgsz,
        "engine": "apache_yolox",
    }, str(best_pt))

    last_raw = torch.load(str(last_src if last_src.exists() else best_src), map_location="cpu", weights_only=False)
    torch.save({
        "model": last_raw.get("model", last_raw) if isinstance(last_raw, dict) else last_raw,
        "classes": config["class_names"],
        "model_size": variant,
        "imgsz": imgsz,
        "engine": "apache_yolox",
    }, str(last_pt))

    model = exp.get_model()
    state = best_raw.get("model", best_raw) if isinstance(best_raw, dict) else best_raw
    model.load_state_dict(state, strict=False)
    model.eval()
    model.head.decode_in_inference = True
    wrapper = PipelineDetector(model, imgsz, imgsz, num_classes).eval()
    dummy = torch.zeros((1, 3, imgsz, imgsz), dtype=torch.float32)
    onnx_path = out_dir / "best.onnx"
    try:
        torch.onnx.export(wrapper, dummy, str(onnx_path), input_names=["image"], output_names=["detections"], dynamic_axes={"image": {2: "height", 3: "width"}}, opset_version=14, dynamo=False)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(onnx_path), input_names=["image"], output_names=["detections"], dynamic_axes={"image": {2: "height", 3: "width"}}, opset_version=14)
    onnx.checker.check_model(str(onnx_path))

    metrics = {
        "engine_type": "apache_yolox",
        "training_mode": config["training_mode"],
        "best_ap": float(getattr(trainer, "best_ap", 0.0) or 0.0),
        "elapsed_seconds": round(elapsed_s, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Cloud training finished! Download cloud_outputs/best.pt, last.pt, train.log, metrics.json, best.onnx and upload them in Wiitronics Admin Training Studio.")


if __name__ == "__main__":
    main()
'''


def _build_ultralytics_cloud_script() -> str:
    """Return a standalone Ultralytics YOLO cloud training script."""
    return '''#!/usr/bin/env python3
"""Standalone Ultralytics YOLO Cloud Training Script (Wiitronics)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

YOLO_VARIANTS = {
    "nano": "yolo11n.pt",
    "tiny": "yolo11n.pt",
    "small": "yolo11s.pt",
    "medium": "yolo11m.pt",
    "large": "yolo11l.pt",
    "xlarge": "yolo11x.pt",
}


def main() -> None:
    root = Path(__file__).resolve().parent
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    out_dir = root / "cloud_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    prev_ckpt = root / "previous_best.pt"
    is_incremental = bool(config["training_mode"] == "incremental" and prev_ckpt.exists())
    base_weights = str(prev_ckpt) if is_incremental else YOLO_VARIANTS.get(config["model_variant"], "yolo11m.pt")
    device = 0 if torch.cuda.is_available() else "cpu"
    half = str(config["precision_mode"]).upper() == "FP16" and device != "cpu"

    model = YOLO(base_weights)
    start_ts = time.perf_counter()
    results = model.train(
        data=str((root / "dataset" / "data.yaml").resolve()),
        epochs=int(config["epochs"]),
        imgsz=int(config["imgsz"]),
        device=device,
        half=half,
        lr0=0.002 if is_incremental else 0.01,
        project=str(out_dir.resolve()),
        name="yolo_cloud",
        exist_ok=True,
        verbose=True,
    )
    elapsed_s = time.perf_counter() - start_ts

    weights_dir = out_dir / "yolo_cloud" / "weights"
    best_src = weights_dir / "best.pt"
    last_src = weights_dir / "last.pt"
    shutil.copy2(best_src if best_src.exists() else last_src, out_dir / "best.pt")
    shutil.copy2(last_src if last_src.exists() else best_src, out_dir / "last.pt")

    res_dict = getattr(results, "results_dict", {}) or {}
    log_path.write_text(json.dumps({"results_dict": res_dict, "elapsed_seconds": round(elapsed_s, 2)}, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "engine_type": "ultralytics",
                "training_mode": config["training_mode"],
                "map50": float(res_dict.get("metrics/mAP50(B)", 0.0) or 0.0),
                "map50_95": float(res_dict.get("metrics/mAP50-95(B)", 0.0) or 0.0),
                "precision": float(res_dict.get("metrics/precision(B)", 0.0) or 0.0),
                "recall": float(res_dict.get("metrics/recall(B)", 0.0) or 0.0),
                "elapsed_seconds": round(elapsed_s, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Cloud training finished! Upload cloud_outputs/best.pt, last.pt, train.log, metrics.json in Wiitronics Admin Training Studio.")


if __name__ == "__main__":
    main()
'''


def _build_colab_notebook(engine_type: str, class_name: str, version_tag: str) -> str:
    """Create a Jupyter notebook ready for Google Colab GPU or Lightning.ai."""
    install_cmd = (
        "!pip install -q pixeltable-yolox pycocotools loguru onnx onnxruntime opencv-python-headless"
        if engine_type == "apache_yolox"
        else "!pip install -q ultralytics opencv-python-headless"
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# Wiitronics Cloud Training ({class_name} - {version_tag})\n",
                    f"Engine: `{engine_type}`\n\n",
                    "1. Upload this extracted folder (or the zip) to Colab.\n",
                    "2. Run all cells below.\n",
                    "3. Download `cloud_outputs/best.pt`, `last.pt`, `train.log`, and `metrics.json` and upload them in Admin Training Studio.",
                ],
            },
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [install_cmd]},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["!python train_cloud.py"]},
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import shutil\n",
                    f"shutil.make_archive('{class_name}_{version_tag}_cloud_outputs', 'zip', 'cloud_outputs')\n",
                    "print('Ready to upload cloud_outputs files back to Wiitronics Admin!')",
                ],
            },
        ],
    }
    return json.dumps(notebook, indent=2)


def build_cloud_training_package(
    *,
    run_dir: Path,
    class_name: str,
    version_tag: str,
    engine_type: str,
    training_mode: str,
    model_variant: str,
    precision_mode: str,
    epochs: int,
    imgsz: int,
    class_names: list[str],
    splits: dict[str, list[dict[str, Any]]],
    data_yaml_path: Path,
    resume_weights_path: str | None = None,
) -> Path:
    """Bundle dataset, scripts, notebook, and optional checkpoint into a downloadable cloud .zip."""
    pkg_dir = run_dir / "cloud_package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    (pkg_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")
    (pkg_dir / "classes.json").write_text(
        json.dumps([{"class_id": idx, "class_name": cname} for idx, cname in enumerate(class_names)], indent=2),
        encoding="utf-8",
    )

    config_payload = {
        "class_name": class_name,
        "version_tag": version_tag,
        "engine_type": engine_type,
        "training_mode": training_mode,
        "model_variant": model_variant,
        "yolox_arch": YOLOX_MODEL_MAP.get(model_variant, "yolox-m") if engine_type == "apache_yolox" else None,
        "precision_mode": precision_mode,
        "epochs": epochs,
        "imgsz": imgsz,
        "class_names": class_names,
        "split_counts": {k: len(v) for k, v in splits.items()},
    }
    (pkg_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    if resume_weights_path and Path(resume_weights_path).exists():
        shutil.copy2(resume_weights_path, pkg_dir / "previous_best.pt")

    if engine_type == "apache_yolox":
        prepare_yolox_coco_split(splits, pkg_dir / "dataset_coco" / "split", class_names)
        script_text = _build_apache_cloud_script()
    else:
        ds_out = pkg_dir / "dataset"
        for split_name, items in splits.items():
            (ds_out / "images" / split_name).mkdir(parents=True, exist_ok=True)
            (ds_out / "labels" / split_name).mkdir(parents=True, exist_ok=True)
            for idx, item in enumerate(items):
                src_img = Path(item["local_image_path"])
                src_lbl = Path(item["local_label_path"])
                ext = src_img.suffix.lower() or ".jpg"
                stem = f"img_{idx:05d}_{item['drive_file_id'][:8]}"
                shutil.copy2(src_img, ds_out / "images" / split_name / f"{stem}{ext}")
                shutil.copy2(src_lbl, ds_out / "labels" / split_name / f"{stem}.txt")
        yaml_lines = [
            "path: .",
            "train: images/train",
            f"val: {'images/val' if splits['val'] else 'images/train'}",
            f"test: {'images/test' if splits['test'] else ('images/val' if splits['val'] else 'images/train')}",
            "names:",
            *[f"  {idx}: {cname}" for idx, cname in enumerate(class_names)],
        ]
        (ds_out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        if data_yaml_path.exists():
            config_payload["local_data_yaml"] = str(data_yaml_path)
        script_text = _build_ultralytics_cloud_script()

    (pkg_dir / "train_cloud.py").write_text(script_text, encoding="utf-8")
    (pkg_dir / "train_in_colab.ipynb").write_text(
        _build_colab_notebook(engine_type, class_name, version_tag),
        encoding="utf-8",
    )

    readme_text = (
        f"Wiitronics Cloud Training Package\n"
        f"=================================\n"
        f"Class: {class_name}\n"
        f"Version: {version_tag}\n"
        f"Engine: {engine_type}\n"
        f"Mode: {training_mode}\n"
        f"Architecture: {model_variant} | Epochs: {epochs} | Imgsz: {imgsz} | Precision: {precision_mode}\n\n"
        f"Steps:\n"
        f"1. Unzip this folder on Google Colab, AWS, Lightning.ai, or your GPU VM.\n"
        f"2. Open train_in_colab.ipynb OR run: python train_cloud.py\n"
        f"3. Once finished, upload cloud_outputs/best.pt (and optional last.pt, train.log, metrics.json)\n"
        f"   into the '{version_tag}' Cloud Import box inside Admin Training Studio.\n"
    )
    (pkg_dir / "README.txt").write_text(readme_text, encoding="utf-8")

    zip_path = run_dir / f"{class_name}_{version_tag}_{engine_type}_cloud_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pkg_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(pkg_dir))
    return zip_path
