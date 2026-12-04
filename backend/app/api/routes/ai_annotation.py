from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from app.api.routes.admin_auth import require_admin
from app.api.routes.auth import get_authenticated_user
from app.services.ai_detector import (
    delete_custom_model,
    detect_number_plates,
    detect_with_custom_model,
    load_custom_model,
)

router = APIRouter(
    prefix="/annotations",
    tags=["AI Annotation"],
)


def require_user_or_admin(request: Request) -> dict:
    """Allow either an authenticated annotator user or an authenticated admin."""
    try:
        return get_authenticated_user(request)
    except HTTPException:
        return require_admin(request)


@router.post("/{project_id}/custom-model")
async def upload_custom_model(
    project_id: int,
    file: UploadFile = File(...),
    _actor: dict = Depends(require_user_or_admin),
):
    filename = file.filename or ""
    if not filename.lower().endswith((".pt", ".onnx")):
        raise HTTPException(
            status_code=400,
            detail="Unsupported model file. Only .pt and .onnx models are allowed.",
        )

    try:
        model_bytes = await file.read()
        result = load_custom_model(model_bytes, filename)
        return {
            "success": True,
            "project_id": project_id,
            **result,
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load uploaded model: {str(error)}",
        ) from error


@router.delete("/{project_id}/custom-model/{model_id}")
def remove_custom_model(
    project_id: int,
    model_id: str,
    _actor: dict = Depends(require_user_or_admin),
):
    removed = delete_custom_model(model_id)
    return {
        "success": True,
        "project_id": project_id,
        "removed": removed,
    }


@router.post("/{project_id}/ai-detect")
async def detect_plates(
    project_id: int,
    file: UploadFile = File(...),
    model_id: str | None = Query(default=None),
    _actor: dict = Depends(require_user_or_admin),
):
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format",
        )

    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty image",
            )

        if model_id:
            detections = detect_with_custom_model(image_bytes, model_id)
        else:
            detections = detect_number_plates(image_bytes)

        return {
            "success": True,
            "project_id": project_id,
            "filename": file.filename,
            "model_id": model_id,
            "total_detections": len(detections),
            "detections": detections,
        }
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"AI detection error: {str(error)}",
        ) from error
