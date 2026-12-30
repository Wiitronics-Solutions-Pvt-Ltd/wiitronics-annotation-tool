"""
Remote CUDA (Jetson / GPU VM) trainer over SSH + Google Drive gdown.
- Never installs packages or touches anything outside ~/wiitronics-annotation-tool/<class_name>/.
- Runs training with nohup so it survives frontend/backend disconnects.
- Supports resuming from last.pt / latest_ckpt.pth if CUDA stopped mid-way.
- Supports RGB vs Grayscale color mode and .pt / .onnx / both output formats.
"""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import cv2
import paramiko

logger = logging.getLogger(__name__)


def build_lean_cuda_script() -> str:
    """Return a clean, generic, low-memory CUDA training script based on the Jetson reference scripts."""
    return '''import gc, json, os, shutil, sys, time
from argparse import Namespace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import torch
import torch.backends.cudnn as cudnn

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parent
done_flag = ROOT / "done.flag"
if done_flag.exists():
    done_flag.unlink()

cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
engine = cfg.get("engine_type", "ultralytics")
epochs = int(cfg.get("epochs", 25))
imgsz = int(cfg.get("imgsz", 640))
prec = cfg.get("precision_mode", "fp32")
mode = cfg.get("training_mode", "baseline")
variant = cfg.get("model_variant", "medium")
out_fmt = cfg.get("output_format", "pt")
color_mode = cfg.get("color_mode", "rgb")
resume_flag = bool(cfg.get("resume_from_last", True))
class_names = cfg.get("class_names") or [cfg.get("class_name", "object")]
device = "0" if torch.cuda.is_available() else "cpu"
batch = 2 if imgsz > 640 else 4

def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)

log(f"CUDA Start | version={cfg.get('version_tag')} | engine={engine} | strategy={'Fine Tuning' if mode=='incremental' else 'Baseline'} | classes={class_names} | device={device} | epochs={epochs} | imgsz={imgsz} | batch={batch} | prec={prec} | color={color_mode} | output={out_fmt}")

try:
    onnx_out = None
    if engine == "ultralytics":
        from ultralytics import YOLO
        wmap = {"nano":"yolo11n.pt","tiny":"yolo11n.pt","small":"yolo11s.pt","medium":"yolo11m.pt","large":"yolo11l.pt","xlarge":"yolo11x.pt"}
        run_last = ROOT / "run_out" / "weights" / "last.pt"
        root_last = ROOT / "last.pt"
        if resume_flag and run_last.is_file():
            log(f"Resuming Ultralytics from {run_last}")
            model = YOLO(str(run_last))
            res = model.train(resume=True, device=device, workers=0, cache=False, save=True, save_period=-1, plots=False, verbose=False)
        elif resume_flag and root_last.is_file() and mode == "baseline":
            log(f"Resuming Ultralytics from {root_last}")
            model = YOLO(str(root_last))
            res = model.train(resume=True, device=device, workers=0, cache=False, save=True, save_period=-1, plots=False, verbose=False)
        else:
            base = str(ROOT / "previous_best.pt") if (mode == "incremental" and (ROOT / "previous_best.pt").is_file()) else wmap.get(variant, f"{variant}.pt" if not str(variant).endswith(".pt") else variant)
            log(f"Starting Ultralytics ({'Fine Tuning' if mode=='incremental' else 'Baseline'}) with {base}")
            model = YOLO(base)
            kw = dict(data=str(ROOT / "dataset" / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch, workers=0, device=device, amp=(prec=="fp16" and device!="cpu"), cache=False, save=True, save_period=-1, plots=False, project=str(ROOT), name="run_out", exist_ok=True, verbose=False)
            if mode == "incremental":
                kw.update(lr0=0.002, warmup_epochs=min(2, max(1, epochs // 5)), mosaic=0.3)
            res = model.train(**kw)
        sdir = Path(getattr(res, "save_dir", ROOT / "run_out"))
        best = sdir / "weights" / "best.pt"
        last = sdir / "weights" / "last.pt"
        if not best.is_file(): best = last
        shutil.copy2(best, ROOT / "best.pt")
        shutil.copy2(last if last.is_file() else best, ROOT / "last.pt")
        del model
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        em = YOLO(str(ROOT / "best.pt"))
        vr = em.val(data=str(ROOT / "dataset" / "data.yaml"), imgsz=imgsz, batch=1, device=device, workers=0, plots=False, verbose=False)
        b = vr.box
        mp, mr, m50, m95 = float(getattr(b,"mp",0) or 0), float(getattr(b,"mr",0) or 0), float(getattr(b,"map50",0) or 0), float(getattr(b,"map",0) or 0)
        f1 = (2*mp*mr/(mp+mr)) if (mp+mr)>0 else m50
        t0 = time.perf_counter()
        imgs = sorted((ROOT / "dataset" / "images" / "val").glob("*"))[:10] or sorted((ROOT / "dataset" / "images" / "train").glob("*"))[:10]
        for p in imgs: em.predict(source=str(p), imgsz=imgsz, device=device, verbose=False)
        lat = round(((time.perf_counter()-t0)*1000.0)/max(1,len(imgs)), 2)
        metrics = {"accuracy":round(f1*100,2),"precision_score":round(mp*100,2),"recall_score":round(mr*100,2),"map50":round(m50*100,2),"map50_95":round(m95*100,2),"latency_ms":lat}
        if out_fmt in ("onnx", "both"):
            log("Exporting Ultralytics ONNX (best.onnx)...")
            exp_p = em.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
            if exp_p and Path(str(exp_p)).is_file():
                shutil.copy2(str(exp_p), ROOT / "best.onnx")
                onnx_out = ROOT / "best.onnx"
    else:
        from loguru import logger as ylog
        from yolox.core import Trainer
        from yolox.exp import check_exp_value, get_exp
        from yolox.utils import configure_module, configure_nccl, configure_omp

        configure_module()
        arch = cfg.get("yolox_arch") or "yolox-m"
        exp = get_exp(None, arch)
        exp.num_classes = len(class_names)
        exp.data_dir = str(ROOT / "dataset_coco" / "split")
        exp.train_ann = "instances_train2017.json"
        exp.val_ann = "instances_val2017.json"
        exp.output_dir = str(ROOT / "yolox_out")
        exp.data_num_workers = 0
        exp.input_size = (imgsz, imgsz)
        exp.test_size = (imgsz, imgsz)
        exp.multiscale_range = 3
        exp.__dict__.pop("random_size", None)
        exp.max_epoch = epochs
        exp.eval_interval = 1
        exp.print_interval = 50
        exp.save_history_ckpt = False
        exp.hsv_prob = 1.0
        exp.flip_prob = 0.0
        exp.shear = 0.0
        exp.enable_mixup = False
        exp.mixup_prob = 0.0
        if mode == "incremental":
            exp.basic_lr_per_img = 0.001 / 64.0
            exp.warmup_epochs = min(2, max(1, epochs // 5))
            exp.mosaic_prob = 0.2
            exp.no_aug_epochs = min(10, max(1, epochs // 3))
            exp.degrees = 2.0
            exp.translate = 0.05
            exp.mosaic_scale = (0.8, 1.2)
            patience = 30
        else:
            exp.basic_lr_per_img = 0.01 / 64.0
            exp.warmup_epochs = min(5, max(1, epochs // 4))
            exp.mosaic_prob = 1.0
            exp.no_aug_epochs = min(15, max(1, epochs // 3))
            exp.degrees = 5.0
            exp.translate = 0.1
            exp.mosaic_scale = (0.5, 1.5)
            patience = 50
        check_exp_value(exp)

        od = Path(exp.output_dir) / "cuda_run"
        latest_ckpt = od / "latest_ckpt.pth"
        root_last = ROOT / "last.pt"
        resume_ckpt = latest_ckpt if (resume_flag and latest_ckpt.is_file()) else (root_last if (resume_flag and root_last.is_file() and mode == "baseline") else None)
        do_resume = False
        ckpt_arg = None
        if resume_ckpt is not None:
            ck = torch.load(str(resume_ckpt), map_location="cpu")
            done_ep = int(ck.get("start_epoch", 0))
            if 0 < done_ep < epochs:
                do_resume = True
                ckpt_arg = str(resume_ckpt)
                log(f"Resuming YOLOX from epoch {done_ep}/{epochs} using {resume_ckpt}")
        if not do_resume and mode == "incremental" and (ROOT / "previous_best.pt").is_file():
            ckpt_arg = str(ROOT / "previous_best.pt")
            log("Fine Tuning YOLOX from previous version best.pt")

        class StopTraining(Exception):
            pass

        _QUIET = ("args:", "exp value", "Training start", "init prefetcher", "loading annotations", "Done (t=", "creating index", "index created", "Evaluate in main process", "Loading and preparing", "DONE (t=", "Running per image", "Evaluate annotation", "COCOeval_opt", "Accumulating evaluation", "Save weights to", "resume training", "loaded checkpoint", "YOLOX(", "Average forward time")

        class CleanPatienceTrainer(Trainer):
            def __init__(self, exp, args, pat):
                super().__init__(exp, args)
                self.pat = pat
                self.best_ep = 0
                self.last_best = None
                self.last_ap = (0.0, 0.0)
                import yolox.evaluators.coco_evaluator as ce
                ce.tqdm = lambda it, *a, **k: it
                ylog.remove()
                ylog.add(sys.__stdout__, level="INFO", filter=lambda r: bool(r["message"].lstrip()) and "%|" not in r["message"] and not r["message"].lstrip().startswith(_QUIET), format="{time:YYYY-MM-DD HH:mm:ss} | {message}")
                eval_fn = exp.eval
                def _ev(*a, **k):
                    sys.__stdout__.flush()
                    sv, dn = os.dup(1), os.open(os.devnull, os.O_WRONLY)
                    os.dup2(dn, 1)
                    try:
                        res = eval_fn(*a, **k)
                    finally:
                        os.dup2(sv, 1); os.close(sv); os.close(dn)
                    st = res[0] if k.get("return_outputs") else res
                    self.last_ap = (float(st[0]), float(st[1]))
                    return res
                exp.eval = _ev
            def after_epoch(self):
                super().after_epoch()
                ep = self.epoch + 1
                if self.last_best is None or self.best_ap > self.last_best:
                    self.last_best = self.best_ap
                    self.best_ep = ep
                ylog.info(f"==> Epoch {ep}/{self.max_epoch} | val AP50 {self.last_ap[1]:.3f} | AP50-95 {self.last_ap[0]:.3f} | best {self.best_ap:.3f} (ep {self.best_ep})")
                if ep - self.best_ep >= self.pat:
                    raise StopTraining()

        configure_nccl()
        configure_omp()
        cudnn.benchmark = True
        tr = CleanPatienceTrainer(exp, Namespace(experiment_name="cuda_run", name=None, dist_backend="nccl", dist_url=None, batch_size=batch, devices=1, num_machines=1, machine_rank=0, resume=do_resume, ckpt=ckpt_arg, start_epoch=None, fp16=(prec=="fp16"), cache=None, occupy=False, logger="tensorboard", opts=[]), patience)
        try:
            tr.train()
        except StopTraining:
            pass
        m50_val = round(float(tr.last_ap[1]) * 100.0, 2)
        m95_val = round(float(tr.last_ap[0]) * 100.0, 2)
        del tr
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        best = od / "best_ckpt.pth"
        last = od / "latest_ckpt.pth"
        if not best.is_file(): best = last
        shutil.copy2(best, ROOT / "best.pt")
        shutil.copy2(last if last.is_file() else best, ROOT / "last.pt")
        metrics = {"accuracy":m50_val,"precision_score":m50_val,"recall_score":m50_val,"map50":m50_val,"map50_95":m95_val,"latency_ms":0.0}

        if out_fmt in ("onnx", "both"):
            log("Exporting YOLOX ONNX (best.onnx)...")
            from yolox.models.network_blocks import SiLU
            from yolox.utils import replace_module
            exp.__dict__.pop("model", None)
            m_exp = exp.get_model()
            m_exp.load_state_dict(torch.load(str(ROOT / "best.pt"), map_location="cpu")["model"], strict=False)
            m_exp = replace_module(m_exp, torch.nn.SiLU, SiLU)
            m_exp.eval()
            m_exp.head.decode_in_inference = True
            num_anchors = sum((imgsz // s) * (imgsz // s) for s in (8, 16, 32))
            topk = min(300, num_anchors)
            class _PipeDet(torch.nn.Module):
                def __init__(self, m, k):
                    super().__init__(); self.m = m; self.k = k
                def forward(self, x):
                    x = x[:, [2, 1, 0], :, :] * 255.0
                    out = self.m(x)
                    cxcy, wh = out[..., 0:2], out[..., 2:4]
                    conf, cls = (out[..., 4:5] * out[..., 5:]).max(dim=-1)
                    boxes = torch.cat([cxcy - wh / 2, cxcy + wh / 2], dim=-1)
                    conf, idx = conf.topk(self.k, dim=1)
                    return torch.cat([boxes.gather(1, idx.unsqueeze(-1).expand(-1, -1, 4)), conf.unsqueeze(-1), cls.gather(1, idx).float().unsqueeze(-1)], dim=-1)
            wrapper = _PipeDet(m_exp, topk).eval()
            with torch.no_grad():
                torch.onnx.export(wrapper, torch.zeros(1, 3, imgsz, imgsz), str(ROOT / "best.onnx"), opset_version=12, input_names=["images"], output_names=["output"], do_constant_folding=True)
            onnx_out = ROOT / "best.onnx"

    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"CUDA Done | metrics={metrics} | onnx={'yes' if onnx_out else 'no'}")
    done_flag.write_text("ok", encoding="utf-8")
except Exception as exc:
    log(f"CUDA Error: {exc}")
    done_flag.write_text(f"error:{exc}", encoding="utf-8")
    raise
'''


def _copy_image_for_color_mode(src_img: Path, dst_img: Path, color_mode: str) -> None:
    if color_mode == "grayscale":
        gray = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(dst_img), bgr)
            return
    shutil.copy2(src_img, dst_img)


def build_remote_cuda_dataset_zip(
    *,
    run_dir: Path,
    class_name: str,
    version_tag: str,
    engine_type: str,
    training_mode: str,
    model_variant: str,
    precision_mode: str,
    output_format: str,
    color_mode: str,
    epochs: int,
    imgsz: int,
    class_names: list[str],
    splits: dict[str, list[dict[str, Any]]],
    resume_weights_path: str | None = None,
    resume_from_last: bool = True,
) -> tuple[Path, Path]:
    """Create dataset+config ZIP and standalone train_cuda.py for Drive gdown."""
    pkg_dir = run_dir / "cuda_package"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    yolox_map = {
        "nano": "yolox-nano", "tiny": "yolox-tiny", "small": "yolox-s",
        "medium": "yolox-m", "large": "yolox-l", "xlarge": "yolox-x",
    }
    config_payload = {
        "class_name": class_name,
        "version_tag": version_tag,
        "engine_type": engine_type,
        "training_mode": training_mode,
        "model_variant": model_variant,
        "yolox_arch": yolox_map.get(model_variant, "yolox-m") if engine_type == "apache_yolox" else None,
        "precision_mode": precision_mode,
        "output_format": output_format,
        "color_mode": color_mode,
        "resume_from_last": resume_from_last,
        "epochs": epochs,
        "imgsz": imgsz,
        "class_names": class_names,
    }
    (pkg_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    if resume_weights_path and Path(resume_weights_path).is_file():
        shutil.copy2(resume_weights_path, pkg_dir / "previous_best.pt")

    if engine_type == "apache_yolox":
        from app.services.trainers.apache_yolox_trainer import prepare_yolox_coco_split
        coco_dir = pkg_dir / "dataset_coco" / "split"
        prepare_yolox_coco_split(splits, coco_dir, class_names)
        if color_mode == "grayscale":
            for img_p in coco_dir.rglob("*"):
                if img_p.is_file() and img_p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    _copy_image_for_color_mode(img_p, img_p, "grayscale")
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
                _copy_image_for_color_mode(src_img, ds_out / "images" / split_name / f"{stem}{ext}", color_mode)
                shutil.copy2(src_lbl, ds_out / "labels" / split_name / f"{stem}.txt")
        yaml_lines = [
            "path: ./dataset",
            "train: images/train",
            f"val: {'images/val' if splits['val'] else 'images/train'}",
            f"test: {'images/test' if splits['test'] else ('images/val' if splits['val'] else 'images/train')}",
            "names:",
            *[f"  {idx}: {cname}" for idx, cname in enumerate(class_names)],
        ]
        (ds_out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    zip_path = run_dir / f"{class_name}_{version_tag}_cuda_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pkg_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(pkg_dir))

    script_path = run_dir / "train_cuda.py"
    script_path.write_text(build_lean_cuda_script(), encoding="utf-8")
    return zip_path, script_path


def _ssh_connect(host: str, username: str, password: str) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=host, username=username, password=password, timeout=20)
    return client


def launch_remote_cuda_nohup(
    *,
    host: str,
    username: str,
    password: str,
    class_name: str,
    script_drive_id: str,
    bundle_drive_id: str,
    log_cb: Callable[[str], None],
    local_script_path: Path | None = None,
    local_zip_path: Path | None = None,
    resume_from_last: bool = True,
) -> int:
    """Download bundle+script via gdown (120s timeout + SFTP fallback) into ~/wiitronics-annotation-tool/<class_name>/ and launch with nohup."""
    client = _ssh_connect(host, username, password)
    try:
        q_class = shlex.quote(class_name)
        q_script_id = shlex.quote(script_drive_id)
        q_bundle_id = shlex.quote(bundle_drive_id)

        clean_runs = "" if resume_from_last else "rm -rf run_out yolox_out && "
        mkdir_cmd = (
            f"mkdir -p ~/wiitronics-annotation-tool/{q_class} && "
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            f"{clean_runs}rm -rf dataset dataset_coco done.flag train.pid"
        )
        _in0, out0, err0 = client.exec_command(mkdir_cmd, timeout=20)
        if out0.channel.recv_exit_status() != 0:
            raise RuntimeError(f"Could not prepare remote folder on {host}: {err0.read().decode('utf-8', errors='replace')}")

        gdown_cmd = (
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            f"(command -v gdown >/dev/null 2>&1 && timeout 120 gdown {q_script_id} -O train_cuda.py || timeout 120 python3 -m gdown {q_script_id} -O train_cuda.py) && "
            f"(command -v gdown >/dev/null 2>&1 && timeout 180 gdown {q_bundle_id} -O dataset_bundle.zip || timeout 180 python3 -m gdown {q_bundle_id} -O dataset_bundle.zip)"
        )
        log_cb(f"[{host}] Downloading train_cuda.py & dataset_bundle.zip via gdown into ~/wiitronics-annotation-tool/{class_name}/ ...")
        _in, out, err = client.exec_command(gdown_cmd, get_pty=True, timeout=320)
        gdown_lines: list[str] = []
        for raw_line in iter(out.readline, ""):
            ln = raw_line.strip()
            if ln:
                gdown_lines.append(ln)
                log_cb(f"[{host}] {ln[:180]}")
        exit_code = out.channel.recv_exit_status()

        if exit_code != 0:
            err_txt = err.read().decode("utf-8", errors="replace").strip()
            tail = " | ".join(gdown_lines[-5:])
            if local_script_path and local_zip_path and local_script_path.is_file() and local_zip_path.is_file():
                log_cb(f"[{host}] gdown failed/timed out (exit {exit_code}: {err_txt or tail}). Falling back to SFTP...")
                sftp = client.open_sftp()
                try:
                    home_dir = sftp.normalize(".")
                    rdir = f"{home_dir}/wiitronics-annotation-tool/{class_name}"
                    sftp.put(str(local_script_path), f"{rdir}/train_cuda.py")
                    sftp.put(str(local_zip_path), f"{rdir}/dataset_bundle.zip")
                finally:
                    sftp.close()
            else:
                raise RuntimeError(f"gdown failed on {host} (exit {exit_code}): {err_txt or tail}")

        extract_cmd = (
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            f"python3 -c \"import zipfile; zipfile.ZipFile('dataset_bundle.zip').extractall('.')\""
        )
        _in_ex, out_ex, err_ex = client.exec_command(extract_cmd, timeout=60)
        if out_ex.channel.recv_exit_status() != 0:
            raise RuntimeError(f"Extract failed on {host}: {err_ex.read().decode('utf-8', errors='replace').strip()}")

        # Detach completely using start_new_session=True so Paramiko never hangs waiting for channel EOF
        launch_cmd = (
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            "python3 -c \"import subprocess; "
            "f=open('train.log','w'); "
            "p=subprocess.Popen(['python3','-u','train_cuda.py'], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); "
            "open('train.pid','w').write(str(p.pid)); "
            "print(p.pid)\""
        )
        _in2, out2, err2 = client.exec_command(launch_cmd, timeout=20)
        pid_txt = out2.read().decode("utf-8", errors="replace").strip()
        if out2.channel.recv_exit_status() != 0 or not pid_txt.isdigit():
            err_txt2 = err2.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Could not start detached CUDA training on {host}: {err_txt2 or pid_txt}")
        pid = int(pid_txt)
        log_cb(f"[{host}] Started detached CUDA training (PID {pid}) inside ~/wiitronics-annotation-tool/{class_name}/")
        return pid
    finally:
        client.close()


def restart_remote_cuda_from_last(
    *,
    host: str,
    username: str,
    password: str,
    class_name: str,
    log_cb: Callable[[str], None],
) -> int:
    """Restart train_cuda.py in ~/wiitronics-annotation-tool/<class_name>/ so it resumes from last.pt / latest_ckpt.pth."""
    client = _ssh_connect(host, username, password)
    try:
        q_class = shlex.quote(class_name)
        launch_cmd = (
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            "rm -f done.flag train.pid && "
            "python3 -c \"import json, pathlib, subprocess; "
            "cfg_p=pathlib.Path('config.json'); "
            "cfg=json.loads(cfg_p.read_text()); cfg['resume_from_last']=True; cfg_p.write_text(json.dumps(cfg, indent=2)); "
            "f=open('train.log','a'); "
            "p=subprocess.Popen(['python3','-u','train_cuda.py'], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); "
            "open('train.pid','w').write(str(p.pid)); "
            "print(p.pid)\""
        )
        _in, out, err = client.exec_command(launch_cmd, timeout=20)
        pid_txt = out.read().decode("utf-8", errors="replace").strip()
        if out.channel.recv_exit_status() != 0 or not pid_txt.isdigit():
            err_txt = err.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Could not restart CUDA training on {host}: {err_txt or pid_txt}")
        pid = int(pid_txt)
        log_cb(f"[{host}] Restarted CUDA training from last.pt (PID {pid}) inside ~/wiitronics-annotation-tool/{class_name}/")
        return pid
    finally:
        client.close()


def stop_remote_cuda_nohup(
    *,
    host: str,
    username: str,
    password: str,
    class_name: str,
    remote_pid: int | None,
) -> None:
    """Stop the running detached CUDA process on the Jetson."""
    client = _ssh_connect(host, username, password)
    try:
        q_class = shlex.quote(class_name)
        pid_expr = str(remote_pid) if remote_pid else "$(cat train.pid 2>/dev/null || echo 0)"
        cmd = (
            f"cd ~/wiitronics-annotation-tool/{q_class} && "
            f"kill -TERM {pid_expr} 2>/dev/null || true; "
            f"sleep 1; "
            f"kill -KILL {pid_expr} 2>/dev/null || true; "
            f"echo 'error:Stopped by admin' > done.flag"
        )
        _in, out, _err = client.exec_command(cmd, timeout=15)
        out.channel.recv_exit_status()
    finally:
        client.close()


def monitor_remote_cuda_nohup(
    *,
    host: str,
    username: str,
    password: str,
    class_name: str,
    remote_pid: int | None,
    run_dir: Path,
    progress_cb: Callable[[int, str], None],
    log_sync_cb: Callable[[str], None],
) -> dict[str, Any]:
    """Poll Jetson nohup process & train.log (survives temporary disconnects), then SFTP outputs back."""
    q_class = shlex.quote(class_name)
    last_log_snapshot = ""
    consecutive_ssh_errors = 0

    while True:
        try:
            client = _ssh_connect(host, username, password)
            consecutive_ssh_errors = 0
            try:
                pid_expr = str(remote_pid) if remote_pid else "$(cat train.pid 2>/dev/null || echo 0)"
                check_cmd = (
                    f"cd ~/wiitronics-annotation-tool/{q_class} && "
                    f"ALIVE=$(ps -p {pid_expr} -o pid= 2>/dev/null | wc -l) && "
                    f"DONE=$(cat done.flag 2>/dev/null || echo '') && "
                    f"echo \"__STATUS__:${{ALIVE}}:${{DONE}}\" && "
                    f"tail -n 200 train.log 2>/dev/null || true"
                )
                _in, out, _err = client.exec_command(check_cmd)
                raw = out.read().decode("utf-8", errors="replace")
                lines = raw.splitlines()
                status_line = lines[0] if lines else "__STATUS__:0:"
                log_body = "\n".join(lines[1:]).strip()
                if log_body and log_body != last_log_snapshot:
                    last_log_snapshot = log_body
                    log_sync_cb(log_body)
                    last_non_empty = [ln for ln in lines[1:] if ln.strip()]
                    if last_non_empty:
                        progress_cb(55, f"[{host}] {last_non_empty[-1][:180]}")

                parts = status_line.split(":", 2)
                alive = int(parts[1]) if len(parts) > 1 and parts[1].strip().isdigit() else 0
                done_val = parts[2].strip() if len(parts) > 2 else ""

                if done_val.startswith("error:"):
                    raise RuntimeError(f"Remote CUDA training error: {done_val[6:]}")
                if done_val == "ok" or (alive == 0 and done_val == "ok"):
                    break
                if alive == 0 and not done_val:
                    tail_err = "\n".join(lines[-12:]) if len(lines) > 1 else "Process exited unexpectedly."
                    raise RuntimeError(f"Remote CUDA process stopped unexpectedly on {host}: {tail_err}")
            finally:
                client.close()
        except RuntimeError:
            raise
        except Exception as ssh_exc:
            consecutive_ssh_errors += 1
            progress_cb(50, f"[{host}] Disconnected ({ssh_exc}); retrying SSH reconnect (#{consecutive_ssh_errors})...")
            if consecutive_ssh_errors >= 60:
                raise RuntimeError(f"Lost connection to CUDA host {host} for 10+ minutes: {ssh_exc}") from ssh_exc

        time.sleep(5)

    progress_cb(82, f"Fetching trained weights, ONNX & logs from {host}...")
    client = _ssh_connect(host, username, password)
    try:
        sftp = client.open_sftp()
        try:
            home_dir = sftp.normalize(".")
            remote_dir = f"{home_dir}/wiitronics-annotation-tool/{class_name}"
            for fname in ("best.pt", "last.pt", "train.log", "metrics.json", "best.onnx"):
                try:
                    sftp.get(f"{remote_dir}/{fname}", str(run_dir / fname))
                except IOError as exc:
                    if fname == "best.pt":
                        raise RuntimeError(f"Remote CUDA finished without producing {fname}: {exc}") from exc
        finally:
            sftp.close()
    finally:
        client.close()

    best_pt = run_dir / "best.pt"
    last_pt = run_dir / "last.pt"
    log_path = run_dir / "train.log"
    onnx_path = run_dir / "best.onnx"
    metrics_file = run_dir / "metrics.json"
    if not last_pt.is_file():
        shutil.copy2(best_pt, last_pt)
    if not log_path.is_file():
        log_path.write_text(last_log_snapshot + "\n", encoding="utf-8")

    metrics = {"accuracy": 0.0, "precision_score": 0.0, "recall_score": 0.0, "map50": 0.0, "map50_95": 0.0}
    latency_ms = 0.0
    if metrics_file.is_file():
        parsed = json.loads(metrics_file.read_text(encoding="utf-8"))
        for k in metrics:
            if k in parsed:
                metrics[k] = float(parsed[k] or 0.0)
        latency_ms = float(parsed.get("latency_ms", 0.0) or 0.0)

    return {
        "best_pt_path": best_pt,
        "last_pt_path": last_pt,
        "onnx_path": onnx_path if onnx_path.is_file() else None,
        "log_path": log_path,
        "metrics": metrics,
        "latency_ms": latency_ms,
        "epoch_history": [],
    }
