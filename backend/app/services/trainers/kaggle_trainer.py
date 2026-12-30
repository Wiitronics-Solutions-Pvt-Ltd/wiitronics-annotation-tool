"""
1-Click Kaggle Cloud GPU Trainer (30 hrs/week free NVIDIA T4/P100 via Kaggle API).
- Runs 100% on Kaggle's cloud GPU servers (uses zero local CPU/GPU).
- Uploads private dataset bundle + train_cuda.py, triggers GPU kernel, polls status,
  and downloads best.pt, last.pt, best.onnx, metrics.json, train.log back to backend.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

_kaggle_env_lock = threading.Lock()
APP_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[3]


def resolve_kaggle_credentials(
    kaggle_username: str | None = None,
    kaggle_key: str | None = None,
) -> tuple[str, str]:
    """Resolve Kaggle credentials from UI args, secrets/kaggle.json, or env vars."""
    u = (kaggle_username or "").strip()
    k = (kaggle_key or "").strip()
    if u and k:
        return u, k

    for candidate in (
        Path("/app/secrets/kaggle.json"),
        BACKEND_DIR / "secrets" / "kaggle.json",
        Path.home() / ".kaggle" / "kaggle.json",
    ):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                cu = str(data.get("username") or "").strip()
                ck = str(data.get("key") or "").strip()
                if cu and ck:
                    return cu, ck
            except Exception as exc:
                logger.warning("Could not parse %s: %s", candidate, exc)

    eu = os.getenv("KAGGLE_USERNAME", "").strip()
    ek = os.getenv("KAGGLE_KEY", "").strip()
    if eu and ek:
        return eu, ek

    raise ValueError(
        "Kaggle credentials not found. Enter Kaggle Username & API Key in the UI, "
        "or place kaggle.json in ~/wiitronics_annotation_tool/secrets/kaggle.json."
    )


def has_kaggle_credentials() -> bool:
    try:
        resolve_kaggle_credentials()
        return True
    except ValueError:
        return False


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", (value or "dataset").lower()).strip("-")
    return cleaned or "dataset"


def _build_kaggle_runner_script(dataset_slug_part: str, engine_type: str) -> str:
    """Create the Python script that runs inside Kaggle's GPU container."""
    pip_cmd = (
        "pip install -q gdown loguru thop ninja tabulate psutil tqdm pycocotools onnx onnxruntime opencv-python-headless && "
        "pip install -q --no-deps --no-build-isolation git+https://github.com/Megvii-BaseDetection/YOLOX.git"
        if engine_type == "apache_yolox"
        else "pip install -q ultralytics onnx onnxsim opencv-python-headless"
    )
    return f'''import os, shutil, subprocess, sys, zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
INP = Path("/kaggle/input/{dataset_slug_part}")
if not (INP / "train_cuda.py").is_file():
    matches = list(Path("/kaggle/input").rglob("train_cuda.py"))
    if not matches:
        raise RuntimeError(f"train_cuda.py not found under /kaggle/input: {{[str(p) for p in list(Path('/kaggle/input').rglob('*'))[:20]]}}")
    INP = matches[0].parent

os.chdir(WORK)
shutil.copy2(INP / "train_cuda.py", WORK / "train_cuda.py")
bundle_zip = INP / "dataset_bundle.zip"
if bundle_zip.is_file():
    with zipfile.ZipFile(bundle_zip) as zf:
        zf.extractall(WORK)
else:
    # Kaggle may auto-extract uploaded .zip files into INP
    for item in INP.iterdir():
        if item.name == "train_cuda.py":
            continue
        dst = WORK / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

print("Installing runtime dependencies on Kaggle GPU...", flush=True)
subprocess.check_call(["bash", "-lc", {json.dumps(pip_cmd)}])

print("Launching train_cuda.py on Kaggle GPU...", flush=True)
with open(WORK / "train.log", "w", encoding="utf-8") as lf:
    proc = subprocess.Popen(
        [sys.executable, "-u", "train_cuda.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line)
        lf.flush()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"train_cuda.py exited with code {{rc}}")

print("Kaggle GPU training finished successfully.", flush=True)
'''


def run_kaggle_cloud_training(
    *,
    kaggle_username: str,
    kaggle_key: str,
    class_name: str,
    version_tag: str,
    engine_type: str,
    zip_path: Path,
    script_path: Path,
    run_dir: Path,
    progress_cb: Callable[[int, str], None],
    log_cb: Callable[[str], None],
) -> dict[str, Any]:
    """Upload bundle to private Kaggle dataset, run private GPU kernel, poll, and download results."""
    with _kaggle_env_lock:
        os.environ["KAGGLE_USERNAME"] = kaggle_username
        os.environ["KAGGLE_KEY"] = kaggle_key
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()

        ds_name = _slugify(f"wiitronics-{class_name}-bundle")
        ds_slug = f"{kaggle_username}/{ds_name}"
        kernel_name = _slugify(f"wiitronics-{class_name}-train")
        kernel_slug = f"{kaggle_username}/{kernel_name}"

        ds_stage = run_dir / "kaggle_dataset"
        kn_stage = run_dir / "kaggle_kernel"
        for d in (ds_stage, kn_stage):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)

        shutil.copy2(zip_path, ds_stage / "dataset_bundle.zip")
        shutil.copy2(script_path, ds_stage / "train_cuda.py")
        ds_meta = {
            "title": f"Wiitronics {class_name} Bundle",
            "id": ds_slug,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (ds_stage / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")

        progress_cb(18, f"Uploading dataset bundle to private Kaggle dataset ({ds_slug})...")
        log_cb(f"Uploading bundle to Kaggle dataset '{ds_slug}' (private)...")
        try:
            api.dataset_status(ds_slug)
            api.dataset_create_version(
                str(ds_stage),
                version_notes=f"{class_name} {version_tag}",
                quiet=True,
                dir_mode="zip",
            )
        except Exception:
            api.dataset_create_new(
                str(ds_stage),
                public=False,
                quiet=True,
                dir_mode="zip",
            )

        # Wait briefly for Kaggle dataset version to be ready
        log_cb("Waiting for Kaggle dataset to become ready...")
        for _ in range(18):
            try:
                st = str(api.dataset_status(ds_slug)).lower()
                if "ready" in st or "complete" in st:
                    break
            except Exception:
                pass
            time.sleep(5)

        runner_script = _build_kaggle_runner_script(ds_name, engine_type)
        (kn_stage / "train_runner.py").write_text(runner_script, encoding="utf-8")
        kn_meta = {
            "id": kernel_slug,
            "title": f"Wiitronics {class_name} Train",
            "code_file": "train_runner.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [ds_slug],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (kn_stage / "kernel-metadata.json").write_text(json.dumps(kn_meta, indent=2), encoding="utf-8")

        progress_cb(30, f"Launching Kaggle Cloud GPU kernel ({kernel_slug})...")
        log_cb(f"Pushing & starting Kaggle GPU kernel '{kernel_slug}' (T4/P100)...")
        api.kernels_push(str(kn_stage))

    # Poll Kaggle kernel status outside the lock
    log_cb("Kaggle GPU job queued/running. Polling status every 10s...")
    last_status = ""
    while True:
        time.sleep(10)
        with _kaggle_env_lock:
            os.environ["KAGGLE_USERNAME"] = kaggle_username
            os.environ["KAGGLE_KEY"] = kaggle_key
            st_res = api.kernels_status(kernel_slug)
        st_str = str(getattr(st_res, "status", st_res) or "").lower()
        failure_msg = str(getattr(st_res, "failureMessage", "") or "")
        if st_str != last_status:
            last_status = st_str
            log_cb(f"[Kaggle GPU] status={st_str}" + (f" ({failure_msg})" if failure_msg else ""))

        if "complete" in st_str:
            progress_cb(80, "Kaggle GPU training complete! Downloading weights & metrics...")
            break
        if "error" in st_str or "cancel" in st_str:
            err_detail = failure_msg or ""
            try:
                err_dir = run_dir / "kaggle_err_logs"
                err_dir.mkdir(parents=True, exist_ok=True)
                with _kaggle_env_lock:
                    os.environ["KAGGLE_USERNAME"] = kaggle_username
                    os.environ["KAGGLE_KEY"] = kaggle_key
                    api.kernels_output(kernel_slug, path=str(err_dir), quiet=True)
                for lf in sorted(err_dir.rglob("*.log")) + sorted(err_dir.rglob("*.txt")):
                    txt = lf.read_text(encoding="utf-8", errors="replace").strip()
                    if txt:
                        tail = "\n".join(txt.splitlines()[-25:])
                        log_cb(f"[Kaggle Log ({lf.name})]\n{tail}")
                        if not err_detail:
                            non_empty = [ln for ln in txt.splitlines() if ln.strip() and ln.strip() != "]"]
                            err_detail = non_empty[-1] if non_empty else "Check Kaggle Log above."
            except Exception as dl_exc:
                logger.debug("Could not fetch Kaggle error logs: %s", dl_exc)
            raise RuntimeError(f"Kaggle GPU kernel failed ({st_str}): {err_detail or 'Check Kaggle kernel logs.'}")
        progress_cb(55, f"Kaggle Cloud GPU running ({st_str})...")

    out_dl = run_dir / "kaggle_outputs"
    if out_dl.exists():
        shutil.rmtree(out_dl, ignore_errors=True)
    out_dl.mkdir(parents=True, exist_ok=True)

    with _kaggle_env_lock:
        os.environ["KAGGLE_USERNAME"] = kaggle_username
        os.environ["KAGGLE_KEY"] = kaggle_key
        api.kernels_output(kernel_slug, path=str(out_dl), quiet=True)

    best_pt = out_dl / "best.pt"
    if not best_pt.is_file():
        # Check nested if any
        found = list(out_dl.rglob("best.pt"))
        if not found:
            raise RuntimeError("Kaggle GPU finished but best.pt was not found in kernel outputs.")
        best_pt = found[0]

    final_best = run_dir / "best.pt"
    shutil.copy2(best_pt, final_best)

    last_pt = run_dir / "last.pt"
    src_last = best_pt.parent / "last.pt"
    shutil.copy2(src_last if src_last.is_file() else final_best, last_pt)

    onnx_path = run_dir / "best.onnx"
    src_onnx = best_pt.parent / "best.onnx"
    if src_onnx.is_file():
        shutil.copy2(src_onnx, onnx_path)

    log_path = run_dir / "train.log"
    src_log = best_pt.parent / "train.log"
    if src_log.is_file():
        shutil.copy2(src_log, log_path)
    else:
        log_path.write_text("Kaggle Cloud GPU run completed.\n", encoding="utf-8")

    metrics_file = best_pt.parent / "metrics.json"
    metrics = {"accuracy": 0.0, "precision_score": 0.0, "recall_score": 0.0, "map50": 0.0, "map50_95": 0.0}
    latency_ms = 0.0
    if metrics_file.is_file():
        parsed = json.loads(metrics_file.read_text(encoding="utf-8"))
        for k in metrics:
            if k in parsed:
                metrics[k] = float(parsed[k] or 0.0)
        latency_ms = float(parsed.get("latency_ms", 0.0) or 0.0)

    log_cb(f"Downloaded Kaggle outputs | mAP50={metrics['map50']}% | Accuracy={metrics['accuracy']}%")
    return {
        "best_pt_path": final_best,
        "last_pt_path": last_pt,
        "onnx_path": onnx_path if onnx_path.is_file() else None,
        "log_path": log_path,
        "metrics": metrics,
        "latency_ms": latency_ms,
        "epoch_history": [],
    }
