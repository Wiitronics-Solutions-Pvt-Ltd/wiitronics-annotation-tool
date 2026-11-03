from fastapi import APIRouter, UploadFile, File, HTTPException

from app.services.ai_detector import detect_number_plates
router = APIRouter(
    prefix="/annotations",
    tags=["AI Annotation"]
)


@router.post("/{project_id}/ai-detect")
async def detect_plates(
    project_id: int,
    file: UploadFile = File(...)
):

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format"
        )

    try:

        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Empty image"
            )

        detections = detect_number_plates(
            image_bytes
        )

        return {
            "success": True,
            "project_id": project_id,
            "filename": file.filename,
            "total_detections": len(detections),
            "detections": detections
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"AI detection error: {str(error)}"
        )