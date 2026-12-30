import json
import logging
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from app.api.routes.admin import require_admin
from app.services.training_service import (
    get_class_training_detail,
    get_cloud_bundle_file,
    get_hardware_info,
    get_training_job_status,
    get_version_artifact,
    import_cloud_training_results,
    list_training_classes,
    reconnect_remote_cuda_job,
    restart_training_job_from_last,
    run_regression_benchmark,
    run_regression_visual_test,
    start_training_job,
    stop_training_job,
    sync_cloud_results_from_drive,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/training",
    tags=["Admin Training & Regression"],
)


class StartTrainingRequest(BaseModel):
    engine_type: str = "ultralytics"
    training_mode: str = "baseline"
    train_pct: int = Field(default=70, ge=10, le=90)
    val_pct: int = Field(default=20, ge=5, le=80)
    test_pct: int = Field(default=10, ge=0, le=50)
    epochs: int = Field(default=25, ge=1, le=500)
    imgsz: int = Field(default=640, ge=128, le=1280)
    model_variant: str = "medium"
    precision_mode: str = "fp32"
    output_format: str = "pt"
    color_mode: str = "rgb"
    resume_from_last: bool = True
    device_mode: str = "cpu"
    device_confirmed: bool = False
    regression_sample_count: int = Field(default=400, ge=0, le=10000)
    cuda_host: Optional[str] = None
    cuda_username: Optional[str] = None
    cuda_password: Optional[str] = None
    kaggle_username: Optional[str] = None
    kaggle_key: Optional[str] = None


class ReconnectCudaRequest(BaseModel):
    cuda_host: str
    cuda_username: str
    cuda_password: str


class RegressionRunRequest(BaseModel):
    version_ids: List[int] = Field(min_length=1)


@router.get("/hardware")
def admin_training_hardware(request: Request):
    require_admin(request)
    return get_hardware_info()


@router.get("/classes")
def admin_list_training_classes(request: Request):
    require_admin(request)
    return {
        "classes": list_training_classes(),
        "hardware": get_hardware_info(),
    }


@router.get("/classes/{class_name}")
def admin_get_class_training_detail(
    class_name: str,
    request: Request,
    refresh_drive: bool = True,
):
    require_admin(request)
    return get_class_training_detail(class_name, include_drive_stats=refresh_drive)


@router.post("/classes/{class_name}/start")
def admin_start_training(
    class_name: str,
    payload: StartTrainingRequest,
    request: Request,
):
    admin = require_admin(request)
    admin_id = int(admin["admin_id"]) if admin and admin.get("admin_id") else None
    try:
        return start_training_job(
            class_name=class_name,
            admin_id=admin_id,
            train_pct=payload.train_pct,
            val_pct=payload.val_pct,
            test_pct=payload.test_pct,
            epochs=payload.epochs,
            imgsz=payload.imgsz,
            model_variant=payload.model_variant,
            precision_mode=payload.precision_mode,
            output_format=payload.output_format,
            color_mode=payload.color_mode,
            resume_from_last=payload.resume_from_last,
            device_mode=payload.device_mode,
            device_confirmed=payload.device_confirmed,
            regression_sample_count=payload.regression_sample_count,
            engine_type=payload.engine_type,
            training_mode=payload.training_mode,
            cuda_host=payload.cuda_host,
            cuda_username=payload.cuda_username,
            cuda_password=payload.cuda_password,
            kaggle_username=payload.kaggle_username,
            kaggle_key=payload.kaggle_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start training job for %s", class_name)
        raise HTTPException(status_code=500, detail=f"Could not start training: {exc}") from exc


@router.get("/jobs/{version_id}")
def admin_get_training_job(version_id: int, request: Request):
    require_admin(request)
    try:
        return get_training_job_status(version_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/jobs/{version_id}/reconnect")
def admin_reconnect_cuda_job(version_id: int, payload: ReconnectCudaRequest, request: Request):
    require_admin(request)
    try:
        return reconnect_remote_cuda_job(
            version_id=version_id,
            cuda_host=payload.cuda_host,
            cuda_username=payload.cuda_username,
            cuda_password=payload.cuda_password,
            kaggle_username=payload.kaggle_username,
            kaggle_key=payload.kaggle_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{version_id}/stop")
def admin_stop_training_job(
    version_id: int,
    request: Request,
    payload: Optional[ReconnectCudaRequest] = None,
):
    require_admin(request)
    try:
        return stop_training_job(
            version_id=version_id,
            cuda_host=payload.cuda_host if payload else None,
            cuda_username=payload.cuda_username if payload else None,
            cuda_password=payload.cuda_password if payload else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/jobs/{version_id}/restart")
def admin_restart_cuda_job(version_id: int, payload: ReconnectCudaRequest, request: Request):
    require_admin(request)
    try:
        return restart_training_job_from_last(
            version_id=version_id,
            cuda_host=payload.cuda_host,
            cuda_username=payload.cuda_username,
            cuda_password=payload.cuda_password,
            kaggle_username=payload.kaggle_username,
            kaggle_key=payload.kaggle_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/jobs/{version_id}/cloud-bundle")
def admin_download_cloud_bundle(version_id: int, request: Request):
    require_admin(request)
    try:
        data, filename, media_type = get_cloud_bundle_file(version_id)
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to serve cloud bundle for version %s", version_id)
        raise HTTPException(status_code=500, detail=f"Cloud bundle download failed: {exc}") from exc


@router.post("/jobs/{version_id}/cloud-import")
async def admin_import_cloud_results(
    version_id: int,
    request: Request,
    best_model: UploadFile = File(...),
    last_model: Optional[UploadFile] = File(default=None),
    train_log: Optional[UploadFile] = File(default=None),
    metrics_json: Optional[UploadFile] = File(default=None),
    onnx_model: Optional[UploadFile] = File(default=None),
):
    require_admin(request)
    best_bytes = await best_model.read()
    if not best_bytes:
        raise HTTPException(status_code=400, detail="Uploaded best.pt file is empty.")

    last_bytes = await last_model.read() if last_model and last_model.filename else None
    log_bytes = await train_log.read() if train_log and train_log.filename else None
    metrics_bytes = await metrics_json.read() if metrics_json and metrics_json.filename else None
    onnx_bytes = await onnx_model.read() if onnx_model and onnx_model.filename else None

    try:
        return import_cloud_training_results(
            version_id=version_id,
            best_model_bytes=best_bytes,
            last_model_bytes=last_bytes,
            train_log_bytes=log_bytes,
            metrics_json_bytes=metrics_bytes,
            onnx_bytes=onnx_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to import cloud results for version %s", version_id)
        raise HTTPException(status_code=500, detail=f"Cloud import failed: {exc}") from exc


@router.post("/jobs/{version_id}/cloud-sync")
def admin_sync_cloud_results_from_drive(version_id: int, request: Request):
    require_admin(request)
    try:
        return sync_cloud_results_from_drive(version_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to sync cloud results from Drive for version %s", version_id)
        raise HTTPException(status_code=500, detail=f"Drive sync failed: {exc}") from exc


@router.post("/classes/{class_name}/regression/run")
def admin_run_regression_benchmark(
    class_name: str,
    payload: RegressionRunRequest,
    request: Request,
):
    require_admin(request)
    try:
        results = run_regression_benchmark(class_name, payload.version_ids)
        return {"success": True, "class_name": class_name, "runs": results}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Regression benchmark failed for %s", class_name)
        raise HTTPException(status_code=500, detail=f"Regression benchmark failed: {exc}") from exc


@router.post("/classes/{class_name}/regression/visual-test")
async def admin_run_regression_visual_test(
    class_name: str,
    request: Request,
    version_ids: str = Form(...),
    use_pool_sample: bool = Form(True),
    pool_sample_limit: int = Form(8),
    confidence: float = Form(0.25),
    files: Optional[List[UploadFile]] = File(default=None),
):
    require_admin(request)
    try:
        parsed_ids = [int(v) for v in json.loads(version_ids)]
    except Exception as exc:
        raise HTTPException(status_code=400, detail="version_ids must be a JSON integer array.") from exc

    uploaded: list[tuple[str, bytes]] = []
    if files:
        for f in files:
            if f.filename:
                uploaded.append((f.filename, await f.read()))

    try:
        return run_regression_visual_test(
            class_name=class_name,
            version_ids=parsed_ids,
            uploaded_images=uploaded,
            use_pool_sample=use_pool_sample,
            pool_sample_limit=pool_sample_limit,
            conf=confidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Regression visual test failed for %s", class_name)
        raise HTTPException(status_code=500, detail=f"Visual regression test failed: {exc}") from exc


@router.get("/versions/{version_id}/download/{artifact}")
def admin_download_version_artifact(
    version_id: int,
    artifact: str,
    request: Request,
):
    require_admin(request)
    try:
        data, filename, media_type = get_version_artifact(version_id, artifact)
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Artifact download failed for version %s", version_id)
        raise HTTPException(status_code=500, detail=f"Download failed: {exc}") from exc
