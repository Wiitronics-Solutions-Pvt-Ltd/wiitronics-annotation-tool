import logging
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

ULTRALYTICS_MODEL_MAP = {
    "nano": "yolo11n.pt",
    "tiny": "yolo11n.pt",
    "small": "yolo11s.pt",
    "medium": "yolo11m.pt",
    "large": "yolo11l.pt",
    "xlarge": "yolo11x.pt",
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
    "yolo11m": "yolo11m.pt",
    "yolo11l": "yolo11l.pt",
    "yolo11x": "yolo11x.pt",
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
    "yolov8l": "yolov8l.pt",
    "yolov8x": "yolov8x.pt",
}


def extract_ultralytics_val_metrics(val_res: Any) -> dict[str, float]:
    box = getattr(val_res, "box", None)
    precision = float(getattr(box, "mp", 0.0) or 0.0) if box is not None else 0.0
    recall = float(getattr(box, "mr", 0.0) or 0.0) if box is not None else 0.0
    map50 = float(getattr(box, "map50", 0.0) or 0.0) if box is not None else 0.0
    map50_95 = float(getattr(box, "map", 0.0) or 0.0) if box is not None else 0.0
    f1_acc = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else map50
    return {
        "accuracy": round(f1_acc * 100.0, 2),
        "precision_score": round(precision * 100.0, 2),
        "recall_score": round(recall * 100.0, 2),
        "map50": round(map50 * 100.0, 2),
        "map50_95": round(map50_95 * 100.0, 2),
    }


def measure_ultralytics_latency(weights_path: str, image_paths: list[str], imgsz: int, device_arg: str) -> float:
    if not image_paths:
        return 0.0
    model = YOLO(weights_path)
    sample = image_paths[: min(20, len(image_paths))]
    try:
        model.predict(source=sample[0], imgsz=imgsz, device=device_arg, verbose=False)
    except Exception as exc:
        logger.debug("Ultralytics warmup skipped: %s", exc)
    t0 = time.perf_counter()
    count = 0
    for img_p in sample:
        model.predict(source=img_p, imgsz=imgsz, device=device_arg, verbose=False)
        count += 1
    return round(((time.perf_counter() - t0) * 1000.0) / max(1, count), 2)


def _resolve_initial_weights(model_variant: str, models_dir: Path, resume_weights: str | None) -> str:
    if resume_weights and Path(resume_weights).is_file():
        return str(resume_weights)
    weight_name = ULTRALYTICS_MODEL_MAP.get(model_variant, "yolo11n.pt")
    local_candidate = models_dir / weight_name
    if local_candidate.is_file():
        return str(local_candidate)
    return weight_name


def _run_ultralytics_core(
    run_dir: Path,
    data_yaml: Path,
    eval_split: str,
    eval_image_paths: list[str],
    train_count: int,
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    training_mode: str,
    device_arg: str,
    batch_size: int,
    workers: int,
    models_dir: Path,
    resume_weights_path: str | None,
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    log_path = run_dir / "train.log"
    log_lines: list[str] = []

    def _log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        log_lines.append(line)

    base_weights = _resolve_initial_weights(
        model_variant,
        models_dir,
        resume_weights_path if training_mode == "incremental" else None,
    )
    _log(
        f"Ultralytics Training Start | mode={training_mode} | device={device_arg} | "
        f"weights={base_weights} | epochs={epochs} | imgsz={imgsz} | batch={batch_size} | precision={precision_mode}"
    )

    model = YOLO(base_weights)
    epoch_history: list[dict[str, Any]] = []

    def _on_epoch(trainer: Any) -> None:
        ep = int(getattr(trainer, "epoch", 0)) + 1
        tot = max(1, int(getattr(trainer, "epochs", epochs)))
        pct = min(82, 15 + int((ep / tot) * 65))
        t_loss = None
        if hasattr(trainer, "loss") and trainer.loss is not None:
            try:
                t_loss = round(float(trainer.loss.detach().cpu().mean().item()), 4)
            except Exception as exc:
                logger.debug("Could not extract trainer loss: %s", exc)
        metrics_dict = getattr(trainer, "metrics", None) or {}
        m50 = round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)) * 100.0, 2)
        m50_95 = round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)) * 100.0, 2)
        epoch_history.append({
            "epoch": ep,
            "train_loss": t_loss,
            "val_mAP50": m50,
            "val_mAP50_95": m50_95,
        })
        _log(f"Epoch {ep}/{tot} | loss={t_loss} | val_mAP50={m50}% | val_mAP50-95={m50_95}%")
        progress_cb(pct, f"Ultralytics epoch {ep}/{tot} ({device_arg.upper()}, {precision_mode.upper()})...")

    model.add_callback("on_fit_epoch_end", _on_epoch)

    train_dir = run_dir / "yolo_output"
    if train_dir.exists():
        shutil.rmtree(train_dir, ignore_errors=True)

    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch_size,
        "workers": workers,
        "device": device_arg,
        "amp": (precision_mode == "fp16" and device_arg != "cpu"),
        "plots": False,
        "project": str(run_dir),
        "name": "yolo_output",
        "exist_ok": True,
        "verbose": False,
    }
    if training_mode == "incremental":
        # Lower learning rate & shorter warmup for incremental fine-tuning
        train_kwargs["lr0"] = 0.002
        train_kwargs["warmup_epochs"] = min(2, max(1, epochs // 5))
        train_kwargs["mosaic"] = 0.3

    train_results = model.train(**train_kwargs)

    save_dir = Path(getattr(train_results, "save_dir", train_dir))
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"
    if not best_pt.is_file() and last_pt.is_file():
        best_pt = last_pt
    if not best_pt.is_file():
        raise RuntimeError("Ultralytics training finished without generating best.pt.")
    if not last_pt.is_file():
        last_pt = best_pt

    final_best_pt = run_dir / "best.pt"
    final_last_pt = run_dir / "last.pt"
    shutil.copy2(best_pt, final_best_pt)
    shutil.copy2(last_pt, final_last_pt)

    progress_cb(85, "Evaluating Ultralytics weights & inference latency...")
    eval_model = YOLO(str(final_best_pt))
    val_res = eval_model.val(
        data=str(data_yaml),
        split=eval_split,
        imgsz=imgsz,
        device=device_arg,
        workers=0,
        plots=False,
        verbose=False,
    )
    metrics = extract_ultralytics_val_metrics(val_res)
    latency_ms = measure_ultralytics_latency(str(final_best_pt), eval_image_paths, imgsz, device_arg)

    _log(
        f"Evaluation complete | mAP50={metrics['map50']}% | mAP50-95={metrics['map50_95']}% | "
        f"Accuracy={metrics['accuracy']}% | Precision={metrics['precision_score']}% | "
        f"Recall={metrics['recall_score']}% | Latency={latency_ms}ms"
    )
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    return {
        "best_pt_path": final_best_pt,
        "last_pt_path": final_last_pt,
        "onnx_path": None,
        "log_path": log_path,
        "metrics": metrics,
        "latency_ms": latency_ms,
        "epoch_history": epoch_history,
    }


def train_ultralytics_cpu(
    run_dir: Path,
    data_yaml: Path,
    eval_split: str,
    eval_image_paths: list[str],
    train_count: int,
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    training_mode: str,
    models_dir: Path,
    resume_weights_path: str | None,
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    """Dedicated CPU runner for Ultralytics YOLO."""
    cpu_batch = min(8, max(1, train_count))
    return _run_ultralytics_core(
        run_dir=run_dir,
        data_yaml=data_yaml,
        eval_split=eval_split,
        eval_image_paths=eval_image_paths,
        train_count=train_count,
        epochs=epochs,
        imgsz=imgsz,
        model_variant=model_variant,
        precision_mode=precision_mode,
        training_mode=training_mode,
        device_arg="cpu",
        batch_size=cpu_batch,
        workers=0,
        models_dir=models_dir,
        resume_weights_path=resume_weights_path,
        progress_cb=progress_cb,
    )


def train_ultralytics_gpu(
    run_dir: Path,
    data_yaml: Path,
    eval_split: str,
    eval_image_paths: list[str],
    train_count: int,
    epochs: int,
    imgsz: int,
    model_variant: str,
    precision_mode: str,
    training_mode: str,
    models_dir: Path,
    resume_weights_path: str | None,
    progress_cb: Callable[[int, str], None],
) -> dict[str, Any]:
    """Dedicated CUDA GPU runner for Ultralytics YOLO."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was requested for Ultralytics training, but no GPU is available.")
    gpu_batch = 16 if imgsz <= 640 else (8 if imgsz <= 960 else 4)
    gpu_batch = min(gpu_batch, max(1, train_count))
    return _run_ultralytics_core(
        run_dir=run_dir,
        data_yaml=data_yaml,
        eval_split=eval_split,
        eval_image_paths=eval_image_paths,
        train_count=train_count,
        epochs=epochs,
        imgsz=imgsz,
        model_variant=model_variant,
        precision_mode=precision_mode,
        training_mode=training_mode,
        device_arg="0",
        batch_size=gpu_batch,
        workers=2,
        models_dir=models_dir,
        resume_weights_path=resume_weights_path,
        progress_cb=progress_cb,
    )
