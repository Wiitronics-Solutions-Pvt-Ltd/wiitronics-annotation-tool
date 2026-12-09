import ast
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors import safe_open
from safetensors.torch import save_file as safetensors_save_file
from ultralytics import YOLO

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
    if not raw_names:
        return []
    if isinstance(raw_names, str):
        text = raw_names.strip()
        try:
            raw_names = json.loads(text)
        except Exception:
            try:
                raw_names = ast.literal_eval(text)
            except Exception:
                return []
    if isinstance(raw_names, dict):
        items = []
        for k, v in raw_names.items():
            try:
                idx = int(k)
            except Exception:
                idx = len(items)
            items.append({"class_id": idx, "class_name": str(v)})
        return sorted(items, key=lambda x: x["class_id"])
    if isinstance(raw_names, (list, tuple)):
        return [{"class_id": i, "class_name": str(v)} for i, v in enumerate(raw_names)]
    return []


def _summarize_state_dict(state_dict: dict[str, Any]) -> dict:
    tensors = [(k, v) for k, v in state_dict.items() if isinstance(v, torch.Tensor)]
    total_params = sum(int(t.numel()) for _, t in tensors)
    dtype_counts: dict[str, int] = {}
    sample_layers = []
    for name, tensor in tensors:
        label = _format_torch_dtype(tensor.dtype)
        dtype_counts[label] = dtype_counts.get(label, 0) + int(tensor.numel())
        if len(sample_layers) < 12:
            sample_layers.append({
                "name": name,
                "shape": list(tensor.shape),
                "dtype": label,
            })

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
        "sample_layers": sample_layers,
    }


def inspect_model_bytes(file_bytes: bytes, filename: str) -> dict:
    """Inspect .pt, .onnx, .pth, or .safetensors and return structured metadata."""
    clean_name = Path(filename or "model.pt").name
    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_MODEL_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload .pt, .onnx, .pth, or .safetensors.")
    if not file_bytes:
        raise ValueError("Uploaded model file is empty.")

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
            sample_layers = []
            for init in onnx_model.graph.initializer:
                count = int(np.prod(init.dims)) if init.dims else 1
                total_params += count
                dname = ONNX_DTYPE_NAMES.get(init.data_type, f"type_{init.data_type}")
                dtype_counts[dname] = dtype_counts.get(dname, 0) + count
                if len(sample_layers) < 12:
                    sample_layers.append({
                        "name": init.name,
                        "shape": list(init.dims),
                        "dtype": dname,
                    })

            meta = {p.key: p.value for p in onnx_model.metadata_props}
            classes = _parse_classes_metadata(meta.get("names") or meta.get("classes"))
            opset_versions = [
                imp.version for imp in onnx_model.opset_import if imp.domain in ("", "ai.onnx")
            ]

            return {
                "filename": clean_name,
                "file_type": ".onnx (ONNX)",
                "model_kind": "ONNX Computation Graph",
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
                "can_export_onnx": True,
                "can_run_detection": bool(classes) or len(outputs) > 0,
                "metadata": meta,
                "sample_layers": sample_layers,
            }

        if ext == ".safetensors":
            meta: dict[str, str] = {}
            dtype_counts = {}
            total_params = 0
            sample_layers = []
            tensor_keys = []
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
                    if first_4d is None and len(shape) == 4:
                        first_4d = [1, int(shape[1]), "H", "W"]
                    if first_2d is None and len(shape) == 2:
                        first_2d = [1, int(shape[1])]
                    if len(shape) in (2, 4):
                        last_shape = [1, int(shape[0])]
                    if len(sample_layers) < 12:
                        sample_layers.append({"name": key, "shape": shape, "dtype": dtype_str})

            load_time_ms = round((time.perf_counter() - t0) * 1000, 2)
            classes = _parse_classes_metadata(meta.get("names") or meta.get("classes"))
            primary_prec = max(dtype_counts, key=dtype_counts.get) if dtype_counts else "Unknown"
            inferred_in = first_4d or first_2d or []

            return {
                "filename": clean_name,
                "file_type": ".safetensors (SafeTensors)",
                "model_kind": "SafeTensors Weight Archive (Weights Only)",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": "PyTorch / SafeTensors (requires model architecture for execution)",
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
                "can_export_onnx": False,
                "can_run_detection": False,
                "metadata": meta,
                "sample_layers": sample_layers,
            }

        # .pt or .pth
        try:
            if ext == ".pt":
                yolo = YOLO(tmp_path)
                load_time_ms = round((time.perf_counter() - t0) * 1000, 2)
                classes = _parse_classes_metadata(getattr(yolo, "names", None))
                nn_model = getattr(yolo, "model", None)
                sd = nn_model.state_dict() if nn_model is not None else {}
                summary = _summarize_state_dict(sd)
                imgsz = 640
                overrides = getattr(yolo, "overrides", None) or {}
                if isinstance(overrides, dict) and overrides.get("imgsz"):
                    raw_imgsz = overrides["imgsz"]
                    imgsz = int(raw_imgsz[0]) if isinstance(raw_imgsz, (list, tuple)) else int(raw_imgsz)

                in_shape = [1, 3, imgsz, imgsz]
                num_anchors = max(1, (imgsz // 32) ** 2 * 21)
                out_shape = [1, 4 + max(1, len(classes)), num_anchors]
                device_str = "CUDA GPU (cuda:0)" if torch.cuda.is_available() else "CPU (PyTorch)"

                return {
                    "filename": clean_name,
                    "file_type": ".pt (Ultralytics YOLO PyTorch)",
                    "model_kind": f"Ultralytics YOLO ({getattr(yolo, 'task', 'detect')})",
                    "file_size_bytes": file_size_bytes,
                    "file_size_display": _format_size(file_size_bytes),
                    "load_time_ms": load_time_ms,
                    "inference_runtime": f"PyTorch + Ultralytics on {device_str}",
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
                    "can_export_onnx": True,
                    "can_run_detection": True,
                    "metadata": {"task": str(getattr(yolo, "task", "detect"))},
                    "sample_layers": summary["sample_layers"],
                }
        except Exception as exc:
            logger.debug("YOLO inspection fallback for %s: %s", clean_name, exc)

        # Fallback: TorchScript or generic PyTorch (.pt / .pth)
        t_fallback = time.perf_counter()
        try:
            ts_model = torch.jit.load(tmp_path, map_location="cpu")
            load_time_ms = round((time.perf_counter() - t_fallback) * 1000, 2)
            summary = _summarize_state_dict(ts_model.state_dict())
            in_shape = summary["inferred_input_shape"] or [1, 3, 640, 640]
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (TorchScript)",
                "model_kind": "TorchScript Executable Graph",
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
                "classes": [],
                "can_export_onnx": True,
                "can_run_detection": False,
                "metadata": {"torchscript": True},
                "sample_layers": summary["sample_layers"],
            }
        except Exception as exc:
            logger.debug("TorchScript inspection fallback for %s: %s", clean_name, exc)

        loaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
        load_time_ms = round((time.perf_counter() - t_fallback) * 1000, 2)

        if isinstance(loaded, torch.nn.Module):
            sd = loaded.state_dict()
            summary = _summarize_state_dict(sd)
            classes = _parse_classes_metadata(getattr(loaded, "names", None))
            in_shape = summary["inferred_input_shape"] or [1, 3, 640, 640]
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (PyTorch nn.Module)",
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
                "can_export_onnx": True,
                "can_run_detection": False,
                "metadata": {"module_class": loaded.__class__.__name__},
                "sample_layers": summary["sample_layers"],
            }

        if isinstance(loaded, dict):
            classes = _parse_classes_metadata(loaded.get("names") or loaded.get("classes"))
            candidate = (
                loaded.get("state_dict")
                or loaded.get("model_state_dict")
                or loaded.get("ema")
                or loaded.get("model")
                or loaded
            )
            if isinstance(candidate, torch.nn.Module):
                sd = candidate.state_dict()
                classes = classes or _parse_classes_metadata(getattr(candidate, "names", None))
                has_module = True
            elif isinstance(candidate, dict):
                sd = candidate
                has_module = False
            else:
                sd = {}
                has_module = False

            summary = _summarize_state_dict(sd)
            in_shape = summary["inferred_input_shape"] or []
            out_shape = summary["inferred_output_shape"] or []
            return {
                "filename": clean_name,
                "file_type": f"{ext} (PyTorch Checkpoint)",
                "model_kind": "PyTorch Checkpoint (Module + Weights)" if has_module else "PyTorch State Dict (Weights Only)",
                "file_size_bytes": file_size_bytes,
                "file_size_display": _format_size(file_size_bytes),
                "load_time_ms": load_time_ms,
                "inference_runtime": "PyTorch" if has_module else "Weights only (needs architecture class to run)",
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
                "can_export_onnx": has_module,
                "can_run_detection": False,
                "metadata": {k: str(type(v).__name__) for k, v in list(loaded.items())[:10]},
                "sample_layers": summary["sample_layers"],
            }

        raise ValueError(f"Unrecognized PyTorch object type: {type(loaded).__name__}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as exc:
                logger.warning("Could not remove temp inspected model %s: %s", tmp_path, exc)


def _cast_tensor_precision(tensor: torch.Tensor, precision: str) -> torch.Tensor:
    if not tensor.is_floating_point():
        return tensor.contiguous()
    if precision == "fp16":
        return tensor.to(torch.float16).contiguous()
    if precision == "int8":
        max_abs = float(tensor.abs().max().item()) if tensor.numel() > 0 else 0.0
        if max_abs == 0.0:
            return torch.zeros_like(tensor, dtype=torch.int8)
        scale = max_abs / 127.0
        return torch.clamp(torch.round(tensor.float() / scale), -128, 127).to(torch.int8).contiguous()
    return tensor.to(torch.float32).contiguous()


def _extract_weights_and_classes(tmp_path: str, ext: str) -> tuple[dict[str, torch.Tensor], list[dict], Any]:
    """Return (state_dict, classes, optional_executable_module)."""
    if ext == ".safetensors":
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(tmp_path, framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        classes = _parse_classes_metadata(meta.get("names") or meta.get("classes"))
        return tensors, classes, None

    if ext == ".onnx":
        onnx_model = onnx.load(tmp_path)
        tensors = {}
        for init in onnx_model.graph.initializer:
            arr = numpy_helper.to_array(init).copy()
            tensors[init.name] = torch.from_numpy(arr)
        meta = {p.key: p.value for p in onnx_model.metadata_props}
        classes = _parse_classes_metadata(meta.get("names") or meta.get("classes"))
        return tensors, classes, None

    # .pt / .pth
    if ext == ".pt":
        try:
            yolo = YOLO(tmp_path)
            classes = _parse_classes_metadata(getattr(yolo, "names", None))
            return yolo.model.state_dict(), classes, yolo
        except Exception as exc:
            logger.debug("YOLO extract fallback for %s: %s", tmp_path, exc)

    try:
        ts = torch.jit.load(tmp_path, map_location="cpu")
        return ts.state_dict(), [], ts
    except Exception as exc:
        logger.debug("TorchScript extract fallback for %s: %s", tmp_path, exc)

    loaded = torch.load(tmp_path, map_location="cpu", weights_only=False)
    if isinstance(loaded, torch.nn.Module):
        return loaded.state_dict(), _parse_classes_metadata(getattr(loaded, "names", None)), loaded
    if isinstance(loaded, dict):
        classes = _parse_classes_metadata(loaded.get("names") or loaded.get("classes"))
        if isinstance(loaded.get("model"), torch.nn.Module):
            mod = loaded["model"]
            return mod.state_dict(), classes or _parse_classes_metadata(getattr(mod, "names", None)), mod
        sd = loaded.get("state_dict") or loaded.get("model_state_dict") or loaded
        if isinstance(sd, dict):
            tensors = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
            return tensors, classes, None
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
            quantize_dynamic(temp_fp32, out_path, weight_type=QuantType.QInt8)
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
            elif node.op_type == "Constant":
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
    onnx.save(model, out_path)


def convert_model_bytes(
    file_bytes: bytes,
    filename: str,
    target_format: str,
    precision: str,
    opset: int = 17,
) -> tuple[bytes, str, dict]:
    """Convert uploaded model to target_format (.pt/.onnx/.pth/.safetensors) with chosen precision/opset."""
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
                _, classes, executable = _extract_weights_and_classes(tmp_in, src_ext)
                if isinstance(executable, YOLO):
                    exported_path = executable.export(format="onnx", opset=opset, half=False, simplify=False)
                    tmp_mid = str(exported_path)
                    _convert_onnx_precision(tmp_mid, prec, opset, tmp_out)
                    # Preserve class names metadata on converted ONNX
                    if classes:
                        onnx_m = onnx.load(tmp_out)
                        names_dict = {c["class_id"]: c["class_name"] for c in classes}
                        meta_entry = onnx_m.metadata_props.add()
                        meta_entry.key = "names"
                        meta_entry.value = json.dumps(names_dict)
                        onnx.save(onnx_m, tmp_out)
                elif isinstance(executable, torch.nn.Module):
                    executable.eval().cpu()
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
                    torch.onnx.export(executable, dummy, tmp_mid, opset_version=opset)
                    _convert_onnx_precision(tmp_mid, prec, opset, tmp_out)
                else:
                    raise ValueError(
                        "Cannot export a weights-only .pth/.safetensors state_dict directly to .onnx because it contains no model graph. "
                        "Use a full .pt (YOLO / TorchScript / nn.Module) or .onnx source model."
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
        state_dict, classes, executable = _extract_weights_and_classes(tmp_in, src_ext)
        if not state_dict:
            raise ValueError("No tensor weights found in the uploaded model.")

        casted_sd = {k: _cast_tensor_precision(v, prec) for k, v in state_dict.items()}
        names_dict = {str(c["class_id"]): c["class_name"] for c in classes}

        with tempfile.NamedTemporaryFile(suffix=target_ext, delete=False) as f_out:
            tmp_out = f_out.name

        if target_ext == ".safetensors":
            # Clone tensors so shared storage pointers never fail safetensors save
            unique_sd = {k: v.clone() for k, v in casted_sd.items()}
            meta = {"precision": prec}
            if names_dict:
                meta["names"] = json.dumps(names_dict)
            safetensors_save_file(unique_sd, tmp_out, metadata=meta)
        elif target_ext == ".pth":
            payload: dict[str, Any] = {"state_dict": casted_sd, "precision": prec}
            if classes:
                payload["names"] = {c["class_id"]: c["class_name"] for c in classes}
            torch.save(payload, tmp_out)
        else:  # .pt
            if isinstance(executable, YOLO) and prec in {"fp32", "fp16"}:
                ckpt = torch.load(tmp_in, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), torch.nn.Module):
                    if prec == "fp16":
                        ckpt["model"].half()
                    else:
                        ckpt["model"].float()
                    torch.save(ckpt, tmp_out)
                else:
                    torch.save({"state_dict": casted_sd, "precision": prec, "names": names_dict}, tmp_out)
            else:
                payload = {"state_dict": casted_sd, "precision": prec}
                if classes:
                    payload["names"] = {c["class_id"]: c["class_name"] for c in classes}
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
