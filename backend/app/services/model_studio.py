import ast
import json
import logging
import os
import pickle
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torchvision.models as tv_models
import yaml
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from ultralytics import YOLO

try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

logger = logging.getLogger(__name__)

SUPPORTED_MODEL_EXTENSIONS = {".pt", ".onnx", ".pth", ".safetensors"}
SUPPORTED_PRECISIONS = {"fp32", "fp16", "int8"}

ONNX_DTYPE_NAMES = {
    TensorProto.FLOAT: "FP32 (float32)",
    TensorProto.FLOAT16: "FP16 (float16)",
    TensorProto.BFLOAT16: "BF16 (bfloat16)",
    TensorProto.DOUBLE: "FP64 (float64)",
    TensorProto.INT8: "INT8 (int8)",
    TensorProto.UINT8: "UINT8 (uint8)",
    TensorProto.INT16: "INT16 (int16)",
    TensorProto.INT32: "INT32 (int32)",
    TensorProto.INT64: "INT64 (int64)",
    TensorProto.BOOL: "BOOL (bool)",
}


class _PlaceholderModule:
    """Fallback placeholder object when unpickling checkpoints missing training code modules."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _SafeCheckpointUnpickler(pickle.Unpickler):
    """Unpickler that substitutes missing training-time modules with safe placeholders."""

    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except Exception as exc:
            logger.debug("Substituted placeholder for %s.%s during checkpoint load: %s", module, name, exc)
            return type(name, (_PlaceholderModule,), {"__module__": module})


class _PlaceholderPickleModule:
    Unpickler = _SafeCheckpointUnpickler

    @staticmethod
    def load(file_obj: Any, **kwargs: Any) -> Any:
        return _SafeCheckpointUnpickler(file_obj, **kwargs).load()


def _load_torch_checkpoint_resilient(path: str) -> Any:
    """Load a .pt/.pth checkpoint cleanly, falling back to safe module stubs if classes are missing."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (ModuleNotFoundError, AttributeError, pickle.UnpicklingError) as exc:
        logger.debug("Standard torch.load fallback with placeholder unpickler for %s: %s", path, exc)
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as weights_err:
            logger.debug("weights_only torch.load fallback failed for %s: %s", path, weights_err)
        return torch.load(path, map_location="cpu", pickle_module=_PlaceholderPickleModule, weights_only=False)


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.2f} MB"
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def _format_torch_dtype(dtype: torch.dtype) -> str:
    mapping = {
        torch.float32: "FP32 (float32)",
        torch.float16: "FP16 (float16)",
        torch.bfloat16: "BF16 (bfloat16)",
        torch.float64: "FP64 (float64)",
        torch.int8: "INT8 (int8)",
        torch.uint8: "UINT8 (uint8)",
        torch.qint8: "INT8 (qint8)",
        torch.quint8: "UINT8 (quint8)",
        torch.int32: "INT32 (int32)",
        torch.int64: "INT64 (int64)",
        torch.bool: "BOOL (bool)",
    }
    return mapping.get(dtype, str(dtype).replace("torch.", ""))


def _parse_classes_metadata(raw_names: Any) -> list[dict]:
    """Parse class mappings from dicts, lists, COCO categories, label2id, JSON/YAML/literal strings."""
    if not raw_names:
        return []

    if isinstance(raw_names, str):
        text = raw_names.strip()
        if not text:
            return []
        try:
            raw_names = json.loads(text)
        except Exception as json_err:
            logger.debug("Class metadata JSON parse fallback: %s", json_err)
            try:
                raw_names = ast.literal_eval(text)
            except Exception as lit_err:
                logger.debug("Class metadata literal_eval fallback: %s", lit_err)
                parts = [p.strip() for p in text.replace("\n", ",").split(",") if p.strip()]
                return [{"class_id": i, "class_name": p} for i, p in enumerate(parts)]

    if isinstance(raw_names, dict):
        keys = list(raw_names.keys())
        vals = list(raw_names.values())
        all_keys_int = all(isinstance(k, int) or (isinstance(k, str) and k.strip().lstrip("-").isdigit()) for k in keys)
        all_vals_int = all(isinstance(v, int) or (isinstance(v, str) and v.strip().lstrip("-").isdigit()) for v in vals)

        items = []
        if not all_keys_int and all_vals_int:
            # Handle label2id style: {"plate": 0, "vehicle": 1}
            for k, v in raw_names.items():
                items.append({"class_id": int(v), "class_name": str(k)})
        else:
            for k, v in raw_names.items():
                try:
                    idx = int(k)
                except Exception as idx_err:
                    logger.debug("Non-integer class key %r: %s", k, idx_err)
                    idx = len(items)
                items.append({"class_id": idx, "class_name": str(v)})
        return sorted(items, key=lambda x: x["class_id"])

    if isinstance(raw_names, (list, tuple)):
        items = []
        for i, item in enumerate(raw_names):
            if isinstance(item, dict) and "name" in item:
                idx = int(item.get("id", i))
                items.append({"class_id": idx, "class_name": str(item["name"])})
            else:
                items.append({"class_id": i, "class_name": str(item)})
        return sorted(items, key=lambda x: x["class_id"])

    return []


def _to_plain_dict(obj: Any) -> dict[str, Any]:
    """Convert dicts or argparse/SimpleNamespace objects into plain dicts."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__"):
        return vars(obj)
    return {}


def _extract_classes_from_object(obj: Any, depth: int = 0) -> list[dict]:
    """Recursively search checkpoints, configs, namespaces, and modules for class definitions."""
    if obj is None or depth > 4:
        return []

    if hasattr(obj, "names") and getattr(obj, "names", None):
        parsed = _parse_classes_metadata(getattr(obj, "names"))
        if parsed:
            return parsed

    mapping = _to_plain_dict(obj)
    if not mapping:
        return []

    direct_keys = (
        "names",
        "classes",
        "class_names",
        "CLASSES",
        "id2label",
        "label2id",
        "labels",
        "categories",
        "class_map",
        "label_map",
    )
    for key in direct_keys:
        if key in mapping and mapping[key]:
            parsed = _parse_classes_metadata(mapping[key])
            if parsed:
                return parsed

    nested_keys = (
        "dataset_meta",
        "meta",
        "metadata",
        "hyperparameters",
        "args",
        "train_args",
        "model_args",
        "cfg",
        "config",
        "model",
        "ema",
    )
    for key in nested_keys:
        if key in mapping and mapping[key] is not None:
            parsed = _extract_classes_from_object(mapping[key], depth + 1)
            if parsed:
                return parsed

    return []


def parse_companion_files(companion_files: dict[str, bytes] | None) -> dict[str, Any]:
    """Extract classes, architecture hints, and YOLO yaml from companion folder files."""
    info: dict[str, Any] = {
        "classes": [],
        "architecture_hint": None,
        "model_type": None,
        "input_size": None,
        "image_mean": None,
        "image_std": None,
        "ultralytics_yaml": None,
        "metadata": {},
    }
    if not companion_files:
        return info

    # Sort deterministic order so config.json / data.yaml take precedence over generic txt files
    ordered_names = sorted(companion_files.keys(), key=lambda n: Path(n).name.lower())

    for fname in ordered_names:
        raw = companion_files[fname]
        if not raw:
            continue
        base = Path(fname).name.lower()
        ext = Path(fname).suffix.lower()

        if ext == ".json":
            try:
                parsed = json.loads(raw.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict):
                    if not info["classes"]:
                        info["classes"] = _extract_classes_from_object(parsed)
                    if parsed.get("architectures") and isinstance(parsed["architectures"], list):
                        info["architecture_hint"] = str(parsed["architectures"][0])
                    if parsed.get("model_type"):
                        info["model_type"] = str(parsed["model_type"])
                    if parsed.get("image_size"):
                        info["input_size"] = parsed["image_size"]
                    elif isinstance(parsed.get("size"), dict):
                        h = parsed["size"].get("height")
                        w = parsed["size"].get("width")
                        if h and w:
                            info["input_size"] = [int(h), int(w)]
                    if parsed.get("image_mean"):
                        info["image_mean"] = parsed["image_mean"]
                    if parsed.get("image_std"):
                        info["image_std"] = parsed["image_std"]
                    info["metadata"][base] = "parsed"
            except Exception as exc:
                logger.debug("Could not parse companion JSON %s: %s", fname, exc)

        elif ext in {".yaml", ".yml"}:
            try:
                parsed = yaml.safe_load(raw.decode("utf-8", errors="ignore"))
                if isinstance(parsed, dict):
                    if not info["classes"] and parsed.get("names"):
                        info["classes"] = _parse_classes_metadata(parsed.get("names"))
                    if "backbone" in parsed and "head" in parsed:
                        info["ultralytics_yaml"] = parsed
                    if parsed.get("imgsz"):
                        info["input_size"] = parsed.get("imgsz")
                    info["metadata"][base] = "parsed"
            except Exception as exc:
                logger.debug("Could not parse companion YAML %s: %s", fname, exc)

        elif base in {"classes.txt", "labels.txt", "obj.names", "class_names.txt"}:
            try:
                lines = [
                    line.strip()
                    for line in raw.decode("utf-8", errors="ignore").splitlines()
                    if line.strip()
                ]
                if lines and not info["classes"]:
                    info["classes"] = [{"class_id": i, "class_name": name} for i, name in enumerate(lines)]
                    info["metadata"][base] = f"{len(lines)} classes"
            except Exception as exc:
                logger.debug("Could not parse companion class file %s: %s", fname, exc)

    return info


def extract_model_and_companions(
    file_pairs: list[tuple[str, bytes]],
) -> tuple[str, bytes, dict[str, bytes]]:
    """Select the primary model file and return remaining companion config/class files from uploads."""
    model_candidates: list[tuple[str, bytes]] = []
    companions: dict[str, bytes] = {}
    companion_exts = {".json", ".yaml", ".yml", ".txt", ".names"}

    for fname, fbytes in file_pairs:
        if not fname or not fbytes:
            continue
        clean = Path(fname).name
        ext = Path(clean).suffix.lower()
        if ext in SUPPORTED_MODEL_EXTENSIONS:
            model_candidates.append((clean, fbytes))
        elif ext in companion_exts:
            companions[clean] = fbytes

    if not model_candidates:
        raise ValueError(
            "No supported model file (.pt, .onnx, .pth, .safetensors) found in the upload."
        )

    # Prefer executable graph formats first if multiple models exist inside one folder
    priority = {".pt": 0, ".onnx": 1, ".pth": 2, ".safetensors": 3}
    model_candidates.sort(key=lambda item: (priority.get(Path(item[0]).suffix.lower(), 9), -len(item[1])))
    primary_name, primary_bytes = model_candidates[0]
    return primary_name, primary_bytes, companions


def _extract_tensors_from_placeholder(obj: Any, prefix: str = "") -> dict[str, torch.Tensor]:
    """Recursively collect torch.Tensor parameters/buffers from placeholder-unpickled modules."""
    found: dict[str, torch.Tensor] = {}
    seen: set[int] = set()

    def _walk(node: Any, path: str, depth: int) -> None:
        if node is None or depth > 12 or id(node) in seen:
            return
        seen.add(id(node))

        if isinstance(node, torch.Tensor):
            found[path or "tensor"] = node
            return
        if isinstance(node, dict):
            for k, v in node.items():
                key_str = str(k)
                next_path = f"{path}.{key_str}" if path else key_str
                _walk(v, next_path, depth + 1)
            return
        if isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                next_path = f"{path}.{i}" if path else str(i)
                _walk(v, next_path, depth + 1)
            return
        if hasattr(node, "__dict__"):
            d = vars(node)
            for attr in ("_parameters", "_buffers"):
                sub = d.get(attr)
                if isinstance(sub, dict):
                    for k, v in sub.items():
                        if isinstance(v, torch.Tensor):
                            t_key = f"{path}.{k}" if path else str(k)
                            found[t_key] = v
            mods = d.get("_modules")
            if isinstance(mods, dict):
                for k, v in mods.items():
                    next_path = f"{path}.{k}" if path else str(k)
                    _walk(v, next_path, depth + 1)

    _walk(obj, prefix, 0)
    return found


def _detect_architecture_from_keys(
    keys: list[str],
    meta: dict[str, Any] | None = None,
    companion: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Infer architecture family and subtype from tensor names and metadata."""
    meta = meta or {}
    companion = companion or {}
    model_type = str(companion.get("model_type") or meta.get("model_type") or "").lower()
    arch_hint = str(companion.get("architecture_hint") or meta.get("architecture") or "").lower()

    if "rtdetr" in model_type or "rtdetr" in arch_hint:
        return "RT-DETR (Transformer Detector)", "rtdetr"
    if "rfdetr" in arch_hint or "rf_detr" in arch_hint or "lwdetr" in arch_hint:
        return "RF-DETR (Apache 2.0 Transformer Detector)", "detr"
    if "detr" in model_type or "detr" in arch_hint or "yolos" in model_type:
        return "DETR / YOLOS (Transformer Detector)", "detr"

    key_set_str = " ".join(keys[:200]).lower()

    if "enc_score_head" in key_set_str or "denoising_class_embed" in key_set_str:
        return "RT-DETR (Transformer Detector)", "rtdetr"
    if ("class_embed" in key_set_str and "bbox_embed" in key_set_str) or "query_embed" in key_set_str:
        return "DETR / RF-DETR (Transformer Detector)", "detr"
    if "roi_heads.box_predictor" in key_set_str and "rpn." in key_set_str:
        return "TorchVision Faster R-CNN / Mask R-CNN", "torchvision_fasterrcnn"
    if "classification_head" in key_set_str and "fpn." in key_set_str:
        return "TorchVision RetinaNet / FCOS", "torchvision_retinanet"
    if "classification_head.module_list" in key_set_str:
        return "TorchVision SSD / SSDLite", "torchvision_ssd"
    if "cls_convs" in key_set_str or "reg_convs" in key_set_str or "bbox_head" in key_set_str:
        return "YOLOX / MMDetection (Apache 2.0 Detector)", "yolox"
    if any(k.startswith("model.0.conv.") for k in keys):
        if any(".dfl." in k or ".cv3." in k for k in keys):
            if any(".c3k" in k or ".attn." in k or k.startswith("model.23.") for k in keys):
                return "Ultralytics YOLO11 / DetectionModel", "yolo"
            return "Ultralytics YOLOv8 / DetectionModel", "yolo"
        return "YOLO (PyTorch Architecture)", "yolo"
    if any(k.startswith("conv1.") for k in keys) and any(k.startswith("layer1.") for k in keys):
        return "ResNet (TorchVision / Backbone)", "resnet"
    if any(k.startswith("features.") for k in keys) and any("classifier." in k for k in keys):
        return "MobileNet / EfficientNet / ConvNeXt", "classifier"

    return "Custom / Generic Weights", "generic"


def _infer_num_classes_from_shapes(tensors_meta: list[tuple[str, list[int]]]) -> int | None:
    """Heuristically infer output class count from head layer tensor shapes."""
    for name, shape in tensors_meta:
        low = name.lower()
        if "roi_heads.box_predictor.cls_score.weight" in low and len(shape) == 2:
            return max(1, int(shape[0]) - 1)
        if ("class_embed" in low or "enc_score_head" in low or "dec_score_head" in low) and low.endswith(".weight") and "denoising" not in low and len(shape) == 2:
            return int(shape[0])
    # Check YOLO cv3 last conv layers (take smallest channel count of cv3.*.2.weight or highest index cv3)
    cv3_weights = [
        (name, shape)
        for name, shape in tensors_meta
        if ".cv3." in name.lower() and name.lower().endswith(".weight") and len(shape) == 4 and shape[2] == 1 and shape[3] == 1
    ]
    if cv3_weights:
        return int(cv3_weights[-1][1][0])

    for name, shape in reversed(tensors_meta):
        low = name.lower()
        if low.endswith(".weight") and len(shape) in (2, 4) and ("cls" in low or "fc" in low or "classifier" in low or "head" in low):
            if 1 <= int(shape[0]) <= 1000:
                return int(shape[0])
    return None


def _summarize_state_dict(state_dict: dict[str, Any]) -> dict:
    tensors = [(k, v) for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
    total_params = sum(int(t.numel()) for _, t in tensors)
    dtype_counts: dict[str, int] = {}
    tensors_meta: list[tuple[str, list[int]]] = []
    for name, tensor in tensors:
        label = _format_torch_dtype(tensor.dtype)
        dtype_counts[label] = dtype_counts.get(label, 0) + int(tensor.numel())
        tensors_meta.append((name, list(tensor.shape)))

    primary_dtype = max(dtype_counts, key=dtype_counts.get) if dtype_counts else "Unknown"
    inferred_input = None
    inferred_output = None
    for _, tensor in tensors:
        if tensor.ndim == 4:
            inferred_input = [1, int(tensor.shape[1]), "H", "W"]
            break
        if tensor.ndim == 2:
            inferred_input = [1, int(tensor.shape[1])]
            break

    for _, tensor in reversed(tensors):
        if tensor.ndim in (2, 4):
            inferred_output = [1, int(tensor.shape[0])]
            break

    return {
        "total_parameters": total_params,
        "layer_count": len(tensors),
        "weight_dtypes": dtype_counts,
        "primary_precision": primary_dtype,
        "inferred_input_shape": inferred_input,
        "inferred_output_shape": inferred_output,
        "tensors_meta": tensors_meta,
    }


def _reconstruct_module_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    classes: list[dict],
    meta: dict[str, Any] | None = None,
    companion: dict[str, Any] | None = None,
) -> tuple[torch.nn.Module | None, str | None]:
    """Try reconstructing an executable PyTorch nn.Module from state_dict and embedded/companion config."""
    meta = meta or {}
    companion = companion or {}
    keys = list(state_dict.keys())
    if not keys:
        return None, None

    # Dequantize / cast float tensors to fp32 so PyTorch module construction & ONNX export work cleanly
    fp32_sd: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        t = v.detach().cpu()
        if t.is_quantized:
            t = t.dequantize()
        if t.is_floating_point() or t.dtype in (torch.int8, torch.uint8):
            if t.dtype == torch.int8 and ("weight" in k.lower() or t.ndim >= 2):
                t = t.float()
            elif t.is_floating_point():
                t = t.float()
        fp32_sd[k] = t

    # Strip common DDP / wrapper prefixes if needed
    stripped_sd = {
        (k[7:] if k.startswith("module.") else k[6:] if k.startswith("model.") and not any(x.startswith("model.0.") for x in keys) else k): v
        for k, v in fp32_sd.items()
    }

    nc_from_classes = len(classes) if classes else None
    tensors_meta = [(k, list(v.shape)) for k, v in fp32_sd.items()]
    inferred_nc = nc_from_classes or _infer_num_classes_from_shapes(tensors_meta)

    # 1. Embedded Ultralytics YAML (from Studio conversion or companion YAML)
    raw_yaml = meta.get("ultralytics_yaml") or companion.get("ultralytics_yaml")
    yaml_cfg: dict | None = None
    if isinstance(raw_yaml, str):
        try:
            yaml_cfg = json.loads(raw_yaml)
        except Exception as exc:
            logger.debug("Invalid ultralytics_yaml JSON: %s", exc)
    elif isinstance(raw_yaml, dict):
        yaml_cfg = raw_yaml

    if yaml_cfg:
        try:
            from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel

            is_rtdetr = str(meta.get("task") or "").lower() == "rtdetr" or any(
                "enc_score_head" in k for k in keys
            )
            nc = int(yaml_cfg.get("nc") or inferred_nc or 1)
            cls_model = RTDETRDetectionModel if is_rtdetr else DetectionModel
            mod = cls_model(cfg=yaml_cfg, ch=int(yaml_cfg.get("ch", 3)), nc=nc, verbose=False)
            missing, _ = mod.load_state_dict(fp32_sd, strict=False)
            if len(missing) <= max(5, len(mod.state_dict()) // 5):
                if classes:
                    mod.names = {c["class_id"]: c["class_name"] for c in classes}
                mod.eval()
                return mod, ("rtdetr" if is_rtdetr else "yolo")
        except Exception as exc:
            logger.debug("Ultralytics YAML reconstruction failed: %s", exc)

    # 2. Auto-detect Ultralytics YOLOv8 / YOLO11 directly from state_dict keys
    if any(k.startswith("model.0.conv.weight") for k in keys) and any(".dfl." in k or ".cv3." in k for k in keys):
        try:
            from ultralytics.nn.tasks import DetectionModel

            c0_out = int(fp32_sd["model.0.conv.weight"].shape[0])
            scale_map = {16: "n", 32: "s", 48: "m", 64: "l", 80: "x"}
            scale = scale_map.get(c0_out)
            if scale:
                is_v11 = any(".c3k" in k or ".attn." in k or k.startswith("model.23.") for k in keys)
                families = [f"yolo11{scale}.yaml", f"yolov8{scale}.yaml"] if is_v11 else [f"yolov8{scale}.yaml", f"yolo11{scale}.yaml"]
                nc = int(inferred_nc or 1)
                for cfg_name in families:
                    try:
                        mod = DetectionModel(cfg=cfg_name, ch=3, nc=nc, verbose=False)
                        missing, unexpected = mod.load_state_dict(fp32_sd, strict=False)
                        total = max(1, len(mod.state_dict()))
                        if len(missing) <= total * 0.15 and len(unexpected) <= total * 0.15:
                            if classes:
                                mod.names = {c["class_id"]: c["class_name"] for c in classes}
                            mod.eval()
                            return mod, "yolo"
                    except Exception as inner_exc:
                        logger.debug("YOLO candidate %s mismatch: %s", cfg_name, inner_exc)
        except Exception as exc:
            logger.debug("Auto YOLO state_dict reconstruction failed: %s", exc)

    # 3. Auto-detect TorchVision Detection Models
    arch_name, arch_code = _detect_architecture_from_keys(keys, meta, companion)
    if arch_code == "torchvision_fasterrcnn":
        try:
            cls_w = fp32_sd.get("roi_heads.box_predictor.cls_score.weight")
            if cls_w is None:
                cls_w = stripped_sd.get("roi_heads.box_predictor.cls_score.weight")
            num_classes = int(cls_w.shape[0]) if cls_w is not None else ((inferred_nc or 1) + 1)
            for fn in (tv_models.detection.fasterrcnn_resnet50_fpn_v2, tv_models.detection.fasterrcnn_resnet50_fpn):
                try:
                    mod = fn(weights=None, weights_backbone=None, num_classes=num_classes)
                    missing, _ = mod.load_state_dict(stripped_sd, strict=False)
                    if len(missing) <= len(mod.state_dict()) * 0.15:
                        mod.eval()
                        return mod, "torchvision_detection"
                except Exception as inner_exc:
                    logger.debug("TorchVision FasterRCNN mismatch (%s): %s", fn.__name__, inner_exc)
        except Exception as exc:
            logger.debug("FasterRCNN reconstruction failed: %s", exc)

    elif arch_code == "torchvision_retinanet":
        try:
            cls_key = next((k for k in stripped_sd if "cls_logits.weight" in k), None)
            num_classes = (inferred_nc or 1) + 1
            if cls_key and stripped_sd[cls_key].ndim == 4:
                num_classes = max(2, int(stripped_sd[cls_key].shape[0]) // 9)
            mod = tv_models.detection.retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None, num_classes=num_classes)
            missing, _ = mod.load_state_dict(stripped_sd, strict=False)
            if len(missing) <= len(mod.state_dict()) * 0.15:
                mod.eval()
                return mod, "torchvision_detection"
        except Exception as exc:
            logger.debug("RetinaNet reconstruction failed: %s", exc)

    elif arch_code == "torchvision_ssd":
        try:
            num_classes = (inferred_nc or 1) + 1
            for fn in (tv_models.detection.ssdlite320_mobilenet_v3_large, tv_models.detection.ssd300_vgg16):
                try:
                    mod = fn(weights=None, weights_backbone=None, num_classes=num_classes)
                    missing, _ = mod.load_state_dict(stripped_sd, strict=False)
                    if len(missing) <= len(mod.state_dict()) * 0.15:
                        mod.eval()
                        return mod, "torchvision_detection"
                except Exception as inner_exc:
                    logger.debug("SSD reconstruction mismatch (%s): %s", fn.__name__, inner_exc)
        except Exception as exc:
            logger.debug("SSD reconstruction failed: %s", exc)

    logger.debug("No automatic module reconstruction matched for architecture '%s'", arch_name)
    return None, None


def _detect_onnx_architecture(onnx_model: onnx.ModelProto, inputs: list[dict], outputs: list[dict], meta: dict[str, str]) -> str:
    """Identify the ONNX model architecture family from metadata and tensor signatures."""
    out_names = " ".join(o["name"].lower() for o in outputs)
    in_names = " ".join(i["name"].lower() for i in inputs)
    meta_str = " ".join(f"{k}:{v}".lower() for k, v in meta.items())

    if "ultralytics" in meta_str or "ultralytics" in (onnx_model.producer_name or "").lower():
        if len(outputs) >= 2 and any("box" in o["name"].lower() or o["shape"][-1] == 4 for o in outputs):
            return "Ultralytics RT-DETR (ONNX)"
        return "Ultralytics YOLO (ONNX)"

    if "detection_boxes" in out_names or "detection_scores" in out_names:
        return "TensorFlow Object Detection (ONNX)"

    if len(outputs) >= 2:
        has_box = any(o.get("shape") and len(o["shape"]) >= 2 and o["shape"][-1] == 4 for o in outputs)
        has_vec = any(o.get("shape") and len(o["shape"]) in (1, 2) for o in outputs)
        has_logits = any(o.get("shape") and len(o["shape"]) >= 2 and o["shape"][-1] not in (4, None) for o in outputs)
        if ("boxes" in out_names and "labels" in out_names and "scores" in out_names) or (has_box and has_vec and len(outputs) >= 3):
            return "TorchVision / MMDetection / Paddle Detection (ONNX)"
        if has_box and (has_logits or "dets" in out_names or "pred_boxes" in out_names or "orig_target_sizes" in in_names):
            return "DETR / RF-DETR / RT-DETR (Transformer ONNX)"

    if outputs:
        shape = outputs[0].get("shape") or []
        if len(shape) >= 2 and shape[-1] in (6, 7) and (not isinstance(shape[-2], int) or shape[-2] <= 1000):
            return "End-to-End NMS Detector (ONNX)"
        if len(shape) == 3:
            return "YOLO / YOLOX Single-Stage Detector (ONNX)"

    return "Generic ONNX Computation Graph"


def inspect_model_bytes(
    file_bytes: bytes,
    filename: str,
    companion_files: dict[str, bytes] | None = None,
) -> dict:
    """Inspect .pt, .onnx, .pth, or .safetensors (+ optional companion folder configs) and return metadata."""
    clean_name = Path(filename or "model.pt").name
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload .pt, .onnx, .pth, or .safetensors.")
    if not file_bytes:
        raise ValueError("Uploaded model file is empty.")

    companion = parse_companion_files(companion_files)
    file_size_bytes = len(file_bytes)
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        t0 = time.perf_counter()

        if ext == ".onnx":
            onnx_model = onnx.load(tmp_path)
            session = ort.InferenceSession(tmp_path, providers=["CPUExecutionProvider"])
            load_time_ms = round((time.perf_counter() - t0) * 1000, 2)

            inputs = [
                {"name": inp.name, "type": str(inp.type), "shape": list(inp.shape)}
                for inp in session.get_inputs()
            ]
            outputs = [
                {"name": out.name, "type": str(out.type), "shape": list(out.shape)}
                for out in session.get_outputs()
            ]

            dtype_counts: dict[str, int] = {}
            total_params = 0
            for init in onnx_model.graph.initializer:
                count = int(np.prod(init.dims)) if init.dims else 1
                total_params += count
                dname = ONNX_DTYPE_NAMES.get(init.data_type, f"type_{init.data_type}")
                dtype_counts[dname] = dtype_counts.get(dname, 0) + count

            meta = {p.key: p.value for p in onnx_model.metadata_props}
            classes = (
                _parse_classes_metadata(
                    meta.get("names")
                    or meta.get("classes")
                    or meta.get("class_names")
                    or meta.get("id2label")
                    or meta.get("labels")
                )
                or companion["classes"]
            )
            opset_versions = [
                imp.version for imp in onnx_model.opset_import if imp.domain in ("", "ai.onnx")
            ]
            arch_family = _detect_onnx_architecture(onnx_model, inputs, outputs, meta)

            inferred_cls_count = len(classes) if classes else None
            if inferred_cls_count is None and outputs:
                s0 = outputs[0].get("shape") or []
                if len(s0) == 3 and isinstance(s0[1], int) and isinstance(s0[2], int) and s0[1] < s0[2] and s0[1] >= 5:
                    inferred_cls_count = s0[1] - 4
                elif len(outputs) >= 2:
                    for out in outputs:
                        os_ = out.get("shape") or []
                        if len(os_) == 3 and isinstance(os_[-1], int) and os_[-1] != 4:
                            inferred_cls_count = int(os_[-1])
                            break

            return {
                "filename": clean_name,
                "file_type": ".onnx (ONNX)",
                "architecture_family": arch_family,
                "model_kind": arch_family,
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": f"ONNX Runtime ({', '.join(ort.get_available_providers())})",
                "precision": max(dtype_counts, key=dtype_counts.get) if dtype_counts else "Unknown",
                "input_type": inputs[0]["type"] if inputs else "Unknown",
                "input_shape": inputs[0]["shape"] if inputs else [],
                "output_shape": outputs[0]["shape"] if outputs else [],
                "inputs": inputs,
                "outputs": outputs,
                "total_parameters": total_params,
                "layer_count": len(onnx_model.graph.node),
                "initializer_count": len(onnx_model.graph.initializer),
                "weight_dtypes": dtype_counts,
                "opset_version": max(opset_versions) if opset_versions else None,
                "ir_version": onnx_model.ir_version,
                "producer": onnx_model.producer_name or "Unknown",
                "classes": classes,
                "inferred_class_count": inferred_cls_count,
                "can_export_onnx": True,
                "can_run_detection": len(outputs) > 0,
                "metadata": {**meta, **companion["metadata"]},
                "sample_layers": [],
            }

        if ext == ".safetensors":
            meta = {}
            dtype_counts = {}
            total_params = 0
            tensor_keys = []
            tensors_meta: list[tuple[str, list[int]]] = []
            first_4d = None
            first_2d = None
            last_shape = None

            with safe_open(tmp_path, framework="pt", device="cpu") as f:
                meta = dict(f.metadata() or {})
                tensor_keys = list(f.keys())
                for key in tensor_keys:
                    slice_info = f.get_slice(key)
                    shape = list(slice_info.get_shape())
                    dtype_str = str(slice_info.get_dtype())
                    count = int(np.prod(shape)) if shape else 1
                    total_params += count
                    dtype_counts[dtype_str] = dtype_counts.get(dtype_str, 0) + count
                    tensors_meta.append((key, shape))
                    if first_4d is None and len(shape) == 4:
                        first_4d = [1, int(shape[1]), "H", "W"]
                    if first_2d is None and len(shape) == 2:
                        first_2d = [1, int(shape[1])]
                    if len(shape) in (2, 4):
                        last_shape = [1, int(shape[0])]

            load_time_ms = round((time.perf_counter() - t0) * 1000, 2)
            classes = (
                _extract_classes_from_object(meta)
                or companion["classes"]
            )
            arch_name, arch_code = _detect_architecture_from_keys(tensor_keys, meta, companion)
            inferred_cls_count = len(classes) if classes else _infer_num_classes_from_shapes(tensors_meta)
            primary_prec = max(dtype_counts, key=dtype_counts.get) if dtype_counts else "Unknown"
            inferred_in = first_4d or first_2d or []

            can_reconstruct = bool(
                meta.get("ultralytics_yaml")
                or companion.get("ultralytics_yaml")
                or arch_code in {"yolo", "torchvision_fasterrcnn", "torchvision_retinanet", "torchvision_ssd"}
            )

            return {
                "filename": clean_name,
                "file_type": ".safetensors (SafeTensors)",
                "architecture_family": arch_name,
                "model_kind": f"SafeTensors ({arch_name})",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": (
                    f"PyTorch + {arch_name} (auto-reconstructable)"
                    if can_reconstruct
                    else f"SafeTensors ({arch_name} weights)"
                ),
                "precision": primary_prec,
                "input_type": primary_prec,
                "input_shape": inferred_in,
                "output_shape": last_shape or [],
                "inputs": [{"name": "inferred_input", "type": primary_prec, "shape": inferred_in}] if inferred_in else [],
                "outputs": [{"name": "inferred_output", "type": primary_prec, "shape": last_shape}] if last_shape else [],
                "total_parameters": total_params,
                "layer_count": len(tensor_keys),
                "weight_dtypes": dtype_counts,
                "opset_version": None,
                "classes": classes,
                "inferred_class_count": inferred_cls_count,
                "can_export_onnx": can_reconstruct,
                "can_run_detection": can_reconstruct,
                "metadata": {**{k: v for k, v in meta.items() if k != "ultralytics_yaml"}, **companion["metadata"]},
                "sample_layers": [],
            }

        # .pt or .pth
        if ext == ".pt":
            for loader_cls, arch_label in (
                (YOLO, "Ultralytics YOLO"),
                *(([(RTDETR, "Ultralytics RT-DETR")] if RTDETR is not None else [])),
            ):
                try:
                    loaded_ultra = loader_cls(tmp_path)
                    load_time_ms = round((time.perf_counter() - t0) * 1000, 2)
                    classes = _extract_classes_from_object(loaded_ultra) or companion["classes"]
                    nn_model = getattr(loaded_ultra, "model", None)
                    sd = nn_model.state_dict() if nn_model is not None else {}
                    summary = _summarize_state_dict(sd)
                    imgsz = 640
                    overrides = getattr(loaded_ultra, "overrides", None) or {}
                    if isinstance(overrides, dict) and overrides.get("imgsz"):
                        raw_imgsz = overrides["imgsz"]
                        imgsz = int(raw_imgsz[0]) if isinstance(raw_imgsz, (list, tuple)) else int(raw_imgsz)

                    in_shape = [1, 3, imgsz, imgsz]
                    num_anchors = max(1, (imgsz // 32) ** 2 * 21)
                    out_shape = [1, 4 + max(1, len(classes)), num_anchors]
                    device_str = "CUDA GPU (cuda:0)" if torch.cuda.is_available() else "CPU (PyTorch)"
                    task_name = str(getattr(loaded_ultra, "task", "detect"))

                    return {
                        "filename": clean_name,
                        "file_type": f".pt ({arch_label})",
                        "architecture_family": arch_label,
                        "model_kind": f"{arch_label} ({task_name})",
                        "file_size_bytes": file_size_bytes,
                        "file_size_display": _format_size(file_size_bytes),
                        "load_time_ms": load_time_ms,
                        "inference_runtime": f"PyTorch + {arch_label} on {device_str}",
                        "precision": summary["primary_precision"],
                        "input_type": "float32 (normalized RGB image)",
                        "input_shape": in_shape,
                        "output_shape": out_shape,
                        "inputs": [{"name": "images", "type": "tensor(float)", "shape": in_shape}],
                        "outputs": [{"name": "output0", "type": "tensor(float)", "shape": out_shape}],
                        "total_parameters": summary["total_parameters"],
                        "layer_count": len(list(nn_model.modules())) if nn_model is not None else summary["layer_count"],
                        "weight_dtypes": summary["weight_dtypes"],
                        "opset_version": None,
                        "classes": classes,
                        "inferred_class_count": len(classes) if classes else _infer_num_classes_from_shapes(summary["tensors_meta"]),
                        "can_export_onnx": True,
                        "can_run_detection": True,
                        "metadata": {"task": task_name, **companion["metadata"]},
                        "sample_layers": [],
                    }
                except Exception as exc:
                    logger.debug("%s inspection fallback for %s: %s", arch_label, clean_name, exc)

        # TorchScript (.pt / .pth)
        t_fallback = time.perf_counter()
        try:
            ts_model = torch.jit.load(tmp_path, map_location="cpu")
            load_time_ms = round((time.perf_counter() - t_fallback) * 1000, 2)
            sd = ts_model.state_dict()
            summary = _summarize_state_dict(sd)
            classes = _extract_classes_from_object(ts_model) or companion["classes"]
            arch_name, _ = _detect_architecture_from_keys(list(sd.keys()), {}, companion)
            in_shape = summary["inferred_input_shape"] or [1, 3, 640, 640]
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (TorchScript)",
                "architecture_family": f"TorchScript ({arch_name})",
                "model_kind": f"TorchScript Executable Graph ({arch_name})",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": "PyTorch JIT (CPU / CUDA)",
                "precision": summary["primary_precision"],
                "input_type": summary["primary_precision"],
                "input_shape": in_shape,
                "output_shape": out_shape,
                "inputs": [{"name": "input", "type": summary["primary_precision"], "shape": in_shape}],
                "outputs": [{"name": "output", "type": summary["primary_precision"], "shape": out_shape}] if out_shape else [],
                "total_parameters": summary["total_parameters"],
                "layer_count": summary["layer_count"],
                "weight_dtypes": summary["weight_dtypes"],
                "opset_version": None,
                "classes": classes,
                "inferred_class_count": len(classes) if classes else _infer_num_classes_from_shapes(summary["tensors_meta"]),
                "can_export_onnx": True,
                "can_run_detection": True,
                "metadata": {"torchscript": True, **companion["metadata"]},
                "sample_layers": [],
            }
        except Exception as exc:
            logger.debug("TorchScript inspection fallback for %s: %s", clean_name, exc)

        loaded = _load_torch_checkpoint_resilient(tmp_path)
        load_time_ms = round((time.perf_counter() - t_fallback) * 1000, 2)

        if isinstance(loaded, torch.nn.Module):
            sd = loaded.state_dict()
            summary = _summarize_state_dict(sd)
            classes = _extract_classes_from_object(loaded) or companion["classes"]
            arch_name, _ = _detect_architecture_from_keys(list(sd.keys()), {"architecture": loaded.__class__.__name__}, companion)
            in_shape = summary["inferred_input_shape"] or [1, 3, 640, 640]
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (PyTorch nn.Module)",
                "architecture_family": f"{loaded.__class__.__name__} ({arch_name})",
                "model_kind": loaded.__class__.__name__,
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": "PyTorch nn.Module (CPU / CUDA)",
                "precision": summary["primary_precision"],
                "input_type": summary["primary_precision"],
                "input_shape": in_shape,
                "output_shape": out_shape,
                "inputs": [{"name": "input", "type": summary["primary_precision"], "shape": in_shape}],
                "outputs": [{"name": "output", "type": summary["primary_precision"], "shape": out_shape}] if out_shape else [],
                "total_parameters": summary["total_parameters"],
                "layer_count": len(list(loaded.modules())),
                "weight_dtypes": summary["weight_dtypes"],
                "opset_version": None,
                "classes": classes,
                "inferred_class_count": len(classes) if classes else _infer_num_classes_from_shapes(summary["tensors_meta"]),
                "can_export_onnx": True,
                "can_run_detection": True,
                "metadata": {"module_class": loaded.__class__.__name__, **companion["metadata"]},
                "sample_layers": [],
            }

        if isinstance(loaded, dict):
            classes = _extract_classes_from_object(loaded) or companion["classes"]
            candidate = (
                loaded.get("state_dict")
                or loaded.get("model_state_dict")
                or loaded.get("ema")
                or loaded.get("model")
                or loaded
            )
            if isinstance(candidate, torch.nn.Module):
                sd = candidate.state_dict()
                classes = classes or _extract_classes_from_object(candidate)
                has_module = True
            elif isinstance(candidate, _PlaceholderModule):
                sd = _extract_tensors_from_placeholder(candidate)
                classes = classes or _extract_classes_from_object(candidate)
                has_module = False
            elif isinstance(candidate, dict):
                sd = {k: v for k, v in candidate.items() if isinstance(v, torch.Tensor)}
                has_module = False
            else:
                sd = _extract_tensors_from_placeholder(candidate)
                has_module = False

            summary = _summarize_state_dict(sd)
            arch_name, arch_code = _detect_architecture_from_keys(list(sd.keys()), loaded, companion)
            can_reconstruct = has_module or bool(
                loaded.get("ultralytics_yaml")
                or companion.get("ultralytics_yaml")
                or arch_code in {"yolo", "torchvision_fasterrcnn", "torchvision_retinanet", "torchvision_ssd"}
            )
            in_shape = summary["inferred_input_shape"] or []
            out_shape = summary["inferred_output_shape"] or []

            return {
                "filename": clean_name,
                "file_type": f"{ext} (PyTorch Checkpoint)",
                "architecture_family": arch_name,
                "model_kind": f"PyTorch Checkpoint ({arch_name})",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": (
                    f"PyTorch ({arch_name})"
                    if can_reconstruct
                    else f"PyTorch State Dict ({arch_name})"
                ),
                "precision": summary["primary_precision"],
                "input_type": summary["primary_precision"],
                "input_shape": in_shape,
                "output_shape": out_shape,
                "inputs": [{"name": "inferred_input", "type": summary["primary_precision"], "shape": in_shape}] if in_shape else [],
                "outputs": [{"name": "inferred_output", "type": summary["primary_precision"], "shape": out_shape}] if out_shape else [],
                "total_parameters": summary["total_parameters"],
                "layer_count": summary["layer_count"],
                "weight_dtypes": summary["weight_dtypes"],
                "opset_version": None,
                "classes": classes,
                "inferred_class_count": len(classes) if classes else _infer_num_classes_from_shapes(summary["tensors_meta"]),
                "can_export_onnx": can_reconstruct,
                "can_run_detection": can_reconstruct,
                "metadata": {
                    **{k: str(type(v).__name__) for k, v in list(loaded.items())[:10]},
                    **companion["metadata"],
                },
                "sample_layers": [],
            }

        if isinstance(loaded, _PlaceholderModule):
            sd = _extract_tensors_from_placeholder(loaded)
            summary = _summarize_state_dict(sd)
            classes = _extract_classes_from_object(loaded) or companion["classes"]
            arch_name, arch_code = _detect_architecture_from_keys(list(sd.keys()), {}, companion)
            can_reconstruct = arch_code in {"yolo", "torchvision_fasterrcnn", "torchvision_retinanet", "torchvision_ssd"}
            in_shape = summary["inferred_input_shape"] or []
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (PyTorch Checkpoint)",
                "architecture_family": arch_name,
                "model_kind": f"Extracted Checkpoint ({arch_name})",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": f"Extracted Weights ({arch_name})",
                "precision": summary["primary_precision"],
                "input_type": summary["primary_precision"],
                "input_shape": in_shape,
                "output_shape": out_shape,
                "inputs": [{"name": "inferred_input", "type": summary["primary_precision"], "shape": in_shape}] if in_shape else [],
                "outputs": [{"name": "inferred_output", "type": summary["primary_precision"], "shape": out_shape}] if out_shape else [],
                "total_parameters": summary["total_parameters"],
                "layer_count": summary["layer_count"],
                "weight_dtypes": summary["weight_dtypes"],
                "opset_version": None,
                "classes": classes,
                "inferred_class_count": len(classes) if classes else _infer_num_classes_from_shapes(summary["tensors_meta"]),
                "can_export_onnx": can_reconstruct,
                "can_run_detection": can_reconstruct,
                "metadata": companion["metadata"],
                "sample_layers": [],
            }

        raise ValueError(f"Unrecognized PyTorch object type: {type(loaded).__name__}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.warning("Could not remove temp inspected model %s: %s", tmp_path, exc)


def _cast_tensor_precision(tensor: torch.Tensor, precision: str) -> torch.Tensor:
    """Safely cast a tensor to fp32/fp16/int8 on CPU with contiguous standalone storage."""
    t = tensor.detach().cpu()
    if t.is_quantized:
        t = t.dequantize()
    if not t.is_floating_point():
        return t.contiguous().clone()
    if precision == "fp16":
        return t.to(torch.float16).contiguous().clone()
    if precision == "int8":
        f = t.float()
        max_abs = float(f.abs().max().item()) if f.numel() > 0 else 0.0
        if max_abs == 0.0:
            return torch.zeros_like(f, dtype=torch.int8)
        scale = max_abs / 127.0
        return torch.clamp(torch.round(f / scale), -128, 127).to(torch.int8).contiguous().clone()
    return t.to(torch.float32).contiguous().clone()


def _onnx_initializer_to_tensor(init: onnx.TensorProto) -> torch.Tensor | None:
    """Convert an ONNX initializer to a CPU torch.Tensor, skipping unsupported string/complex types."""
    if init.data_type in (TensorProto.UNDEFINED, TensorProto.STRING, TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        return None
    if init.data_type == TensorProto.BFLOAT16:
        arr = numpy_helper.to_array(init).copy().view(np.uint16)
        return torch.from_numpy(arr).view(torch.bfloat16)
    arr = numpy_helper.to_array(init).copy()
    return torch.from_numpy(arr)


def _extract_weights_classes_and_meta(
    tmp_path: str,
    ext: str,
    companion: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], list[dict], Any, dict[str, str]]:
    """Return (state_dict, classes, optional_executable_module, extra_metadata)."""
    companion = companion or parse_companion_files(None)
    extra_meta: dict[str, str] = {}

    if ext == ".safetensors":
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(tmp_path, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        classes = _extract_classes_from_object(meta) or companion["classes"]
        if meta.get("ultralytics_yaml"):
            extra_meta["ultralytics_yaml"] = meta["ultralytics_yaml"]
        if meta.get("task"):
            extra_meta["task"] = meta["task"]
        if meta.get("architecture"):
            extra_meta["architecture"] = meta["architecture"]
        reconstructed, arch_code = _reconstruct_module_from_state_dict(tensors, classes, meta, companion)
        if arch_code and "architecture" not in extra_meta:
            extra_meta["architecture"] = arch_code
        return tensors, classes, reconstructed, extra_meta

    if ext == ".onnx":
        onnx_model = onnx.load(tmp_path)
        tensors = {}
        for init in onnx_model.graph.initializer:
            tensor = _onnx_initializer_to_tensor(init)
            if tensor is not None:
                tensors[init.name] = tensor
        meta = {p.key: p.value for p in onnx_model.metadata_props}
        classes = _extract_classes_from_object(meta) or companion["classes"]
        extra_meta["architecture"] = str(meta.get("architecture") or "onnx")
        return tensors, classes, None, extra_meta

    # .pt / .pth
    if ext == ".pt":
        for loader_cls in (YOLO, *(([RTDETR] if RTDETR is not None else []))):
            try:
                loaded_ultra = loader_cls(tmp_path)
                classes = _extract_classes_from_object(loaded_ultra) or companion["classes"]
                nn_mod = loaded_ultra.model
                if hasattr(nn_mod, "yaml") and isinstance(nn_mod.yaml, dict):
                    extra_meta["ultralytics_yaml"] = json.dumps(nn_mod.yaml)
                extra_meta["task"] = str(getattr(loaded_ultra, "task", "detect"))
                extra_meta["architecture"] = "rtdetr" if loader_cls is RTDETR else "yolo"
                return nn_mod.state_dict(), classes, loaded_ultra, extra_meta
            except Exception as exc:
                logger.debug("%s extract fallback for %s: %s", loader_cls.__name__, tmp_path, exc)

    try:
        ts = torch.jit.load(tmp_path, map_location="cpu")
        classes = _extract_classes_from_object(ts) or companion["classes"]
        return ts.state_dict(), classes, ts, {"architecture": "torchscript"}
    except Exception as exc:
        logger.debug("TorchScript extract fallback for %s: %s", tmp_path, exc)

    loaded = _load_torch_checkpoint_resilient(tmp_path)
    if isinstance(loaded, torch.nn.Module):
        classes = _extract_classes_from_object(loaded) or companion["classes"]
        return loaded.state_dict(), classes, loaded, {"architecture": loaded.__class__.__name__}

    if isinstance(loaded, dict):
        classes = _extract_classes_from_object(loaded) or companion["classes"]
        mod = loaded.get("model") or loaded.get("ema")
        if isinstance(mod, torch.nn.Module):
            classes = classes or _extract_classes_from_object(mod)
            if hasattr(mod, "yaml") and isinstance(mod.yaml, dict):
                extra_meta["ultralytics_yaml"] = json.dumps(mod.yaml)
            return mod.state_dict(), classes, mod, extra_meta

        if isinstance(mod, _PlaceholderModule):
            tensors = _extract_tensors_from_placeholder(mod)
            mod_yaml = getattr(mod, "yaml", None)
            if isinstance(mod_yaml, dict):
                extra_meta["ultralytics_yaml"] = json.dumps(mod_yaml)
            reconstructed, arch_code = _reconstruct_module_from_state_dict(tensors, classes, extra_meta, companion)
            if arch_code:
                extra_meta["architecture"] = arch_code
            return tensors, classes, reconstructed, extra_meta

        sd = loaded.get("state_dict") or loaded.get("model_state_dict") or loaded
        if isinstance(sd, dict):
            tensors = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
            if loaded.get("ultralytics_yaml"):
                extra_meta["ultralytics_yaml"] = str(loaded["ultralytics_yaml"])
            reconstructed, arch_code = _reconstruct_module_from_state_dict(tensors, classes, extra_meta, companion)
            if arch_code:
                extra_meta["architecture"] = arch_code
            return tensors, classes, reconstructed, extra_meta

    if isinstance(loaded, _PlaceholderModule):
        tensors = _extract_tensors_from_placeholder(loaded)
        classes = _extract_classes_from_object(loaded) or companion["classes"]
        mod_yaml = getattr(loaded, "yaml", None)
        if isinstance(mod_yaml, dict):
            extra_meta["ultralytics_yaml"] = json.dumps(mod_yaml)
        reconstructed, arch_code = _reconstruct_module_from_state_dict(tensors, classes, extra_meta, companion)
        if arch_code:
            extra_meta["architecture"] = arch_code
        return tensors, classes, reconstructed, extra_meta

    raise ValueError("Could not extract weights from this model file.")


def _convert_onnx_precision(onnx_path: str, precision: str, opset: int, out_path: str) -> None:
    model = onnx.load(onnx_path)
    current_opsets = [i.version for i in model.opset_import if i.domain in ("", "ai.onnx")]
    if current_opsets and current_opsets[0] != opset:
        try:
            model = onnx.version_converter.convert_version(model, opset)
        except Exception as exc:
            logger.warning("ONNX opset conversion %s -> %s skipped: %s", current_opsets[0], opset, exc)

    if precision == "int8":
        temp_fp32 = out_path + ".tmp_fp32.onnx"
        onnx.save(model, temp_fp32)
        try:
            try:
                quantize_dynamic(temp_fp32, out_path, weight_type=QuantType.QInt8)
            except Exception as q_err:
                logger.warning("Full dynamic INT8 quantization fallback to Conv/MatMul/Gemm: %s", q_err)
                quantize_dynamic(
                    temp_fp32,
                    out_path,
                    weight_type=QuantType.QInt8,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                )
        finally:
            if os.path.exists(temp_fp32):
                os.remove(temp_fp32)
        return

    if precision == "fp16":
        for init in model.graph.initializer:
            if init.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(init).astype(np.float16)
                new_init = numpy_helper.from_array(arr, name=init.name)
                init.CopyFrom(new_init)
        for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT:
                vi.type.tensor_type.elem_type = TensorProto.FLOAT16
        for node in model.graph.node:
            if node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT:
                        attr.i = TensorProto.FLOAT16
            elif node.op_type in ("Constant", "ConstantOfShape"):
                for attr in node.attribute:
                    if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                        arr = numpy_helper.to_array(attr.t).astype(np.float16)
                        attr.t.CopyFrom(numpy_helper.from_array(arr))
        onnx.save(model, out_path)
        return

    # fp32
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            arr = numpy_helper.to_array(init).astype(np.float32)
            new_init = numpy_helper.from_array(arr, name=init.name)
            init.CopyFrom(new_init)
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
        elif node.op_type in ("Constant", "ConstantOfShape"):
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                    arr = numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(numpy_helper.from_array(arr))
    onnx.save(model, out_path)


def _attach_onnx_metadata(onnx_path: str, classes: list[dict], extra_meta: dict[str, str]) -> None:
    """Attach class names and architecture metadata to an ONNX ModelProto."""
    onnx_m = onnx.load(onnx_path)
    existing = {p.key: p for p in onnx_m.metadata_props}

    if classes:
        names_dict = {c["class_id"]: c["class_name"] for c in classes}
        val = json.dumps(names_dict)
        if "names" in existing:
            existing["names"].value = val
        else:
            p = onnx_m.metadata_props.add()
            p.key = "names"
            p.value = val

    for k in ("architecture", "task"):
        if extra_meta.get(k):
            if k in existing:
                existing[k].value = str(extra_meta[k])
            else:
                p = onnx_m.metadata_props.add()
                p.key = k
                p.value = str(extra_meta[k])

    onnx.save(onnx_m, onnx_path)


def _export_module_to_onnx(
    module: torch.nn.Module,
    dummy: torch.Tensor,
    out_path: str,
    opset: int,
    output_names: list[str] | None = None,
) -> None:
    """Export any PyTorch nn.Module / ScriptModule cleanly to ONNX using TorchScript exporter."""
    module = module.float().cpu().eval()
    out_names = output_names or ["output0"]
    try:
        torch.onnx.export(
            module,
            dummy,
            out_path,
            opset_version=opset,
            input_names=["images"],
            output_names=out_names,
            dynamo=False,
        )
    except TypeError as type_err:
        logger.debug("torch.onnx.export without dynamo param fallback: %s", type_err)
        torch.onnx.export(
            module,
            dummy,
            out_path,
            opset_version=opset,
            input_names=["images"],
            output_names=out_names,
        )


class _TorchVisionExportWrapper(torch.nn.Module):
    """Wrap TorchVision detectors that accept list[Tensor] and return dict tuples for ONNX export."""

    def __init__(self, detector: torch.nn.Module) -> None:
        super().__init__()
        self.detector = detector

    def forward(self, image_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        preds = self.detector([image_batch[0]])[0]
        return preds["boxes"], preds["labels"], preds["scores"]


def convert_model_bytes(
    file_bytes: bytes,
    filename: str,
    target_format: str,
    precision: str,
    opset: int = 17,
    companion_files: dict[str, bytes] | None = None,
) -> tuple[bytes, str, dict]:
    """Convert uploaded model (.pt/.onnx/.pth/.safetensors) to target_format with chosen precision/opset."""
    clean_name = Path(filename or "model.pt").name
    src_ext = Path(clean_name).suffix.lower()
    stem = Path(clean_name).stem
    target_ext = f".{target_format.lstrip('.').lower()}"
    prec = precision.lower()

    if src_ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ValueError("Source model must be .pt, .onnx, .pth, or .safetensors.")
    if target_ext.lstrip(".") not in {"pt", "onnx", "pth", "safetensors"}:
        raise ValueError("Target format must be pt, onnx, pth, or safetensors.")
    if prec not in SUPPORTED_PRECISIONS:
        raise ValueError("Precision must be fp32, fp16, or int8.")

    if target_ext == ".onnx":
        output_filename = f"{stem}_{prec}_onnx_opset{opset}.onnx"
    else:
        output_filename = f"{stem}_{prec}_{target_ext.lstrip('.')}{target_ext}"

    companion = parse_companion_files(companion_files)
    tmp_in = None
    tmp_out = None
    tmp_mid = None

    try:
        with tempfile.NamedTemporaryFile(suffix=src_ext, delete=False) as f_in:
            f_in.write(file_bytes)
            tmp_in = f_in.name

        t0 = time.perf_counter()

        if target_ext == ".onnx":
            with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f_out:
                tmp_out = f_out.name

            if src_ext == ".onnx":
                _convert_onnx_precision(tmp_in, prec, opset, tmp_out)
            else:
                _, classes, executable, extra_meta = _extract_weights_classes_and_meta(
                    tmp_in, src_ext, companion=companion
                )
                is_ultra = isinstance(executable, YOLO) or (
                    RTDETR is not None and isinstance(executable, RTDETR)
                )
                if is_ultra:
                    try:
                        exported_path = executable.export(format="onnx", opset=opset, half=False, simplify=False)
                        tmp_mid = str(exported_path)
                    except Exception as export_err:
                        logger.warning("Ultralytics native ONNX export fallback to torch.onnx.export: %s", export_err)
                        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f_mid:
                            tmp_mid = f_mid.name
                        _export_module_to_onnx(executable.model, torch.randn(1, 3, 640, 640), tmp_mid, opset)
                    _convert_onnx_precision(tmp_mid, prec, opset, tmp_out)
                    _attach_onnx_metadata(tmp_out, classes, extra_meta)
                elif isinstance(executable, torch.nn.Module):
                    first_shape = [1, 3, 640, 640]
                    for p in executable.parameters():
                        if p.ndim == 4:
                            first_shape = [1, int(p.shape[1]), 640, 640]
                            break
                        if p.ndim == 2:
                            first_shape = [1, int(p.shape[1])]
                            break
                    dummy = torch.randn(*first_shape, dtype=torch.float32)
                    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f_mid:
                        tmp_mid = f_mid.name
                    if extra_meta.get("architecture") == "torchvision_detection":
                        _export_module_to_onnx(
                            _TorchVisionExportWrapper(executable),
                            dummy,
                            tmp_mid,
                            opset,
                            output_names=["boxes", "labels", "scores"],
                        )
                    else:
                        _export_module_to_onnx(executable, dummy, tmp_mid, opset)
                    _convert_onnx_precision(tmp_mid, prec, opset, tmp_out)
                    _attach_onnx_metadata(tmp_out, classes, extra_meta)
                else:
                    raise ValueError(
                        "This weights-only .pth/.safetensors file uses a custom external architecture without a bundled graph. "
                        "Upload it inside a folder containing its YOLO .yaml / config.json, or use a YOLO / TorchVision / .pt / .onnx source model."
                    )

            out_bytes = Path(tmp_out).read_bytes()
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            return out_bytes, output_filename, {
                "source": clean_name,
                "output_filename": output_filename,
                "target_format": "onnx",
                "precision": prec.upper(),
                "opset": opset,
                "output_size_display": _format_size(len(out_bytes)),
                "conversion_time_ms": elapsed_ms,
            }

        # Weight / Checkpoint targets: .safetensors, .pth, .pt
        state_dict, classes, executable, extra_meta = _extract_weights_classes_and_meta(
            tmp_in, src_ext, companion=companion
        )
        if not state_dict:
            raise ValueError("No tensor weights found in the uploaded model.")

        casted_sd = {
            k: _cast_tensor_precision(v, prec)
            for k, v in state_dict.items()
            if isinstance(v, torch.Tensor)
        }
        names_dict = {str(c["class_id"]): c["class_name"] for c in classes}

        with tempfile.NamedTemporaryFile(suffix=target_ext, delete=False) as f_out:
            tmp_out = f_out.name

        if target_ext == ".safetensors":
            unique_sd = {k: v.contiguous().clone() for k, v in casted_sd.items()}
            meta: dict[str, str] = {"precision": prec}
            if names_dict:
                meta["names"] = json.dumps(names_dict)
            for mk in ("ultralytics_yaml", "task", "architecture"):
                if extra_meta.get(mk):
                    meta[mk] = str(extra_meta[mk])
            safetensors_save_file(unique_sd, tmp_out, metadata=meta)

        elif target_ext == ".pth":
            payload: dict[str, Any] = {"state_dict": casted_sd, "precision": prec}
            if classes:
                payload["names"] = {c["class_id"]: c["class_name"] for c in classes}
            if extra_meta.get("ultralytics_yaml"):
                payload["ultralytics_yaml"] = extra_meta["ultralytics_yaml"]
            if extra_meta.get("task"):
                payload["task"] = extra_meta["task"]
            if extra_meta.get("architecture"):
                payload["architecture"] = extra_meta["architecture"]
            torch.save(payload, tmp_out)

        else:  # .pt
            is_ultra_wrapper = isinstance(executable, YOLO) or (
                RTDETR is not None and isinstance(executable, RTDETR)
            )
            if is_ultra_wrapper and prec in {"fp32", "fp16"}:
                ckpt = _load_torch_checkpoint_resilient(tmp_in)
                if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), torch.nn.Module):
                    if prec == "fp16":
                        ckpt["model"].half()
                    else:
                        ckpt["model"].float()
                    torch.save(ckpt, tmp_out)
                else:
                    torch.save({"state_dict": casted_sd, "precision": prec, "names": names_dict}, tmp_out)
            elif isinstance(executable, torch.nn.Module) and not isinstance(executable, torch.jit.ScriptModule) and prec in {"fp32", "fp16"}:
                mod_copy = executable.cpu()
                mod_copy = mod_copy.half() if prec == "fp16" else mod_copy.float()
                ckpt_payload: dict[str, Any] = {
                    "model": mod_copy,
                    "precision": prec,
                    "train_args": {"task": extra_meta.get("task", "detect")},
                }
                if classes:
                    ckpt_payload["names"] = {c["class_id"]: c["class_name"] for c in classes}
                torch.save(ckpt_payload, tmp_out)
            elif isinstance(executable, torch.jit.ScriptModule):
                mod_copy = executable.cpu()
                mod_copy = mod_copy.half() if prec == "fp16" else mod_copy.float()
                torch.jit.save(mod_copy, tmp_out)
            else:
                payload = {"state_dict": casted_sd, "precision": prec}
                if classes:
                    payload["names"] = {c["class_id"]: c["class_name"] for c in classes}
                if extra_meta.get("ultralytics_yaml"):
                    payload["ultralytics_yaml"] = extra_meta["ultralytics_yaml"]
                if extra_meta.get("architecture"):
                    payload["architecture"] = extra_meta["architecture"]
                torch.save(payload, tmp_out)

        out_bytes = Path(tmp_out).read_bytes()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return out_bytes, output_filename, {
            "source": clean_name,
            "output_filename": output_filename,
            "target_format": target_ext.lstrip("."),
            "precision": prec.upper(),
            "opset": None,
            "output_size_display": _format_size(len(out_bytes)),
            "conversion_time_ms": elapsed_ms,
        }
    finally:
        for p in (tmp_in, tmp_out, tmp_mid):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError as exc:
                    logger.warning("Could not remove temp converted model file %s: %s", p, exc)
