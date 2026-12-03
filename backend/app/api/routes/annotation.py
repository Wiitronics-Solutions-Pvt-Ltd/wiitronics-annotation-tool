
import json
import logging
import io
import zipfile
import random
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import text

from app.api.routes.auth import get_authenticated_user
from app.api.routes.admin_auth import require_admin
from fastapi import Request
from app.db.session import engine
from app.services.drive_storage import (
    get_dataset_project_root,
    get_drive_service,
)
from app.services.annotation_storage import (
    get_project_annotation_folders,
    list_project_images,
    get_project_image,
    save_yolo_label,
)

router = APIRouter(prefix="/annotations", tags=["Annotations"])
logger = logging.getLogger(__name__)

STORAGE_PREFIX = "Google Drive folder ID: "

VALID_STATUSES = {"annotated", "unannotated", "review"}
VALID_SHAPES = {"rectangle", "polygon", "freehand"}


class ClassCreate(BaseModel):
    class_name: str = Field(min_length=1, max_length=100)


class PointInput(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class AnnotationInput(BaseModel):
    class_id: int
    shape_type: Literal["rectangle", "polygon", "freehand"]
    coordinates: list[PointInput] = Field(min_length=2, max_length=5000)


class SaveAnnotationsRequest(BaseModel):
    annotations: list[AnnotationInput] = Field(max_length=10000)
    status: Literal["annotated", "unannotated", "review"] | None = None


class DatasetExportRequest(BaseModel):
    format: Literal["labels_only", "images_labels"] = "images_labels"
    train_percent: int = Field(default=80, ge=0, le=100)
    val_percent: int = Field(default=20, ge=0, le=100)
    test_percent: int = Field(default=0, ge=0, le=100)
    review_decision: Literal["keep_for_annotation", "mark_unannotated"] = "keep_for_annotation"

    @model_validator(mode="after")
    def validate_split_total(self):
        if self.train_percent + self.val_percent + self.test_percent != 100:
            raise ValueError("Train, validation and test percentages must total 100.")
        return self


def get_owned_project(project_id: int, user_id: int) -> dict:
    with engine.connect() as connection:
        row = connection.execute(
            text("""
                SELECT
                    project_id,
                    username,
                    project_name,
                    project_type,
                    class_type,
                    dataset_storage_path,
                    dataset_status
                FROM PROJECT_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().first()

    if not row:
        raise HTTPException(status_code=404, detail="Project not found.")

    project = dict(row)

    storage_path = project.get("dataset_storage_path") or ""

    if not storage_path.startswith(STORAGE_PREFIX):
        raise HTTPException(
            status_code=409,
            detail="This project does not have a valid Google Drive dataset folder.",
        )

    folder_id = storage_path[len(STORAGE_PREFIX):].strip()

    if not folder_id:
        raise HTTPException(
            status_code=409,
            detail="The project's Google Drive folder ID is missing.",
        )

    project["dataset_folder_id"] = folder_id
    return project


def get_workspace_folders(project: dict) -> dict:
    service = get_drive_service()

    project_root_id = get_dataset_project_root(
        service,
        project["dataset_folder_id"],
    )

    folders = get_project_annotation_folders(project_root_id)

    return {
        "project_root_id": project_root_id,
        **folders,
    }


def migrate_legacy_images(
    project_folder_id: str,
    images_folder_id: str,
) -> None:
    """
    Move image files directly inside the old project folder
    into its new images folder.

    Existing labels and other folders are not moved.
    """
    service = get_drive_service()
    page_token = None

    while True:
        result = service.files().list(
            q=(
                f"'{project_folder_id}' in parents "
                "and trashed = false"
            ),
            spaces="drive",
            pageSize=500,
            pageToken=page_token,
            fields="nextPageToken,files(id,name,mimeType)",
        ).execute()

        for item in result.get("files", []):
            if not item.get("mimeType", "").startswith("image/"):
                continue

            service.files().update(
                fileId=item["id"],
                addParents=images_folder_id,
                removeParents=project_folder_id,
                fields="id,parents",
            ).execute()

        page_token = result.get("nextPageToken")
        if not page_token:
            break


def ensure_annotation_session(project_id: int, user_id: int) -> None:
    with engine.begin() as connection:
        connection.execute(
            text("""
                INSERT IGNORE INTO ANNOTATION_SESSION_TABLE
                    (project_id, user_id)
                VALUES (:project_id, :user_id)
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        )


def ensure_default_class(
    project_id: int,
    user_id: int,
    class_type: str,
) -> None:
    with engine.begin() as connection:
        count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM PROJECT_ANNOTATION_CLASSES
                WHERE project_id = :project_id
                  AND user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).scalar_one()

        if count:
            return

        default_name = {
            "plates": "Plate",
            "characters": "Character",
            "gloves": "Glove",
            "helmet": "Helmet",
        }.get((class_type or "").lower(), "Object")

        connection.execute(
            text("""
                INSERT INTO PROJECT_ANNOTATION_CLASSES
                    (project_id, user_id, class_name, class_index)
                VALUES (:project_id, :user_id, :class_name, 0)
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "class_name": default_name,
            },
        )


def build_yolo_label(
    annotations: list[dict],
    image_width: int,
    image_height: int,
    classes_by_id: dict[int, int],
) -> str:
    lines: list[str] = []

    for annotation in annotations:
        class_id = int(annotation["class_id"])

        if class_id not in classes_by_id:
            raise HTTPException(
                status_code=400,
                detail="An annotation refers to an invalid project class.",
            )

        class_index = classes_by_id[class_id]
        shape_type = annotation["shape_type"]
        points = annotation["coordinates"]

        if shape_type == "rectangle":
            if len(points) != 2:
                raise HTTPException(
                    status_code=400,
                    detail="A rectangle must contain two corner points.",
                )

            x1, y1 = points[0]["x"], points[0]["y"]
            x2, y2 = points[1]["x"], points[1]["y"]

            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))

            width = right - left
            height = bottom - top

            if width <= 0 or height <= 0:
                raise HTTPException(
                    status_code=400,
                    detail="Rectangle width and height must be greater than zero.",
                )

            x_center = (left + right) / 2
            y_center = (top + bottom) / 2

            lines.append(
                f"{class_index} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

        else:
            if len(points) < 3:
                raise HTTPException(
                    status_code=400,
                    detail="A polygon or freehand annotation needs at least three points.",
                )

            coordinates = " ".join(
                f"{point['x']:.6f} {point['y']:.6f}"
                for point in points
            )

            lines.append(f"{class_index} {coordinates}")

    return "\n".join(lines)



@router.get("/assigned/{project_id}/workspace")
def get_assigned_annotation_workspace(
    project_id: int,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT ap.admin_project_id, ap.project_name,
                       ap.project_type, ap.class_type, ap.project_classes
                FROM admin_project_table ap
                WHERE ap.admin_project_id = :project_id
                  AND EXISTS (
                      SELECT 1
                      FROM admin_annotation_image_table aa
                      WHERE aa.admin_project_id = ap.admin_project_id
                        AND aa.user_id = :user_id
                  )
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()

        if not project:
            raise HTTPException(status_code=404, detail="Assigned project not found.")

        image_rows = connection.execute(
    text("""
        SELECT
            aa.admin_annotation_image_id AS annotation_image_id,
            aa.image_id,
            aa.user_id,
            aa.assignment_id,
            aa.status,
            aa.annotation_count,
            pi.drive_file_id,
            pi.filename,
            pi.sequence_no
        FROM admin_annotation_image_table aa
        INNER JOIN admin_project_image_table pi
            ON pi.image_id = aa.image_id
           AND pi.admin_project_id = aa.admin_project_id
        WHERE aa.admin_project_id = :project_id
          AND aa.user_id = :user_id
        ORDER BY pi.sequence_no
    """),
    {
        "project_id": project_id,
        "user_id": user_id,
    },
).mappings().all()

        annotation_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM admin_image_annotation_table
                WHERE admin_project_id = :project_id
                  AND user_id = :user_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).scalar_one()

    classes = []
    if project.get("project_classes"):
        try:
            raw_classes = project["project_classes"]
            if isinstance(raw_classes, str):
                raw_classes = json.loads(raw_classes)
            if isinstance(raw_classes, list) and raw_classes:
                classes = [
                    {
                        "class_id": int(c.get("class_id", c.get("class_index", i))),
                        "class_name": str(c.get("class_name", "")),
                        "class_index": int(c.get("class_index", i)),
                    }
                    for i, c in enumerate(raw_classes)
                    if c.get("class_name")
                ]
        except Exception:
            pass

    if not classes:
        class_name = (project["class_type"] or "").strip() or "plates"
        classes = [{"class_id": 0, "class_name": class_name, "class_index": 0}]

    images = [dict(row) for row in image_rows]
    return {
        "project_id": int(project["admin_project_id"]),
        "project_name": project["project_name"],
        "project_type": project["project_type"],
        "images": images,
        "classes": classes,
        "started_at": None,
        "completed_at": None,
        "total_images": len(images),
        "counts": {
            "annotated": sum(row["status"] == "annotated" for row in images),
            "unannotated": sum(row["status"] == "unannotated" for row in images),
            "review": 0,
        },
        "annotation_count": int(annotation_count or 0),
    }


@router.get("/assigned/{project_id}/images/{drive_file_id}")
def get_assigned_annotation_image(
    project_id: int,
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        assigned = connection.execute(
            text("""
                SELECT aa.admin_annotation_image_id
                FROM admin_annotation_image_table aa
                JOIN admin_project_image_table api
                  ON api.image_id = aa.image_id
                 AND api.admin_project_id = aa.admin_project_id
                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND api.drive_file_id = :drive_file_id
                LIMIT 1
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).first()

    if not assigned:
        raise HTTPException(status_code=404, detail="Assigned image not found.")

    try:
        content, mime_type = get_project_image(drive_file_id)
        return Response(
            content=content,
            media_type=mime_type,
            headers={"Cache-Control": "private, no-store"},
        )
    except Exception as exc:
        logger.exception("Could not retrieve assigned admin image.")
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve this assigned image from Google Drive.",
        ) from exc


@router.get("/assigned/{project_id}/images/{drive_file_id}/annotations")
def get_assigned_image_annotations(
    project_id: int,
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        assigned = connection.execute(
            text("""
                SELECT aa.admin_annotation_image_id, aa.image_id
                FROM admin_annotation_image_table aa
                JOIN admin_project_image_table api
                  ON api.image_id = aa.image_id
                 AND api.admin_project_id = aa.admin_project_id
                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND api.drive_file_id = :drive_file_id
                LIMIT 1
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

        if not assigned:
            raise HTTPException(status_code=404, detail="Assigned image not found.")

        rows = connection.execute(
            text("""
                SELECT
                    admin_annotation_id AS annotation_id,
                    class_id,
                    shape_type,
                    coordinates
                FROM admin_image_annotation_table
                WHERE admin_annotation_image_id = :assignment_id
                  AND admin_project_id = :project_id
                  AND image_id = :image_id
                  AND user_id = :user_id
                ORDER BY admin_annotation_id
            """),
            {
                "assignment_id": assigned["admin_annotation_image_id"],
                "project_id": project_id,
                "image_id": assigned["image_id"],
                "user_id": user_id,
            },
        ).mappings().all()

    return {
        "annotations": [
            {
                **dict(row),
                "class_id": int(row["class_id"]) if row.get("class_id") is not None else 0,
                "coordinates": (
                    json.loads(row["coordinates"])
                    if isinstance(row["coordinates"], str)
                    else row["coordinates"]
                ),
            }
            for row in rows
        ]
    }


@router.put("/assigned/{project_id}/images/{drive_file_id}/annotations")
def save_assigned_image_annotations(
    project_id: int,
    drive_file_id: str,
    payload: SaveAnnotationsRequest,
    current_user: dict = Depends(get_authenticated_user),
):
    """
    Replace this annotator's annotations, then rebuild one shared YOLO label
    file from every annotator's saved annotations for this project image.
    """
    user_id = int(current_user["user_id"])

    with engine.begin() as connection:
        assigned = connection.execute(
            text("""
                SELECT
                    aa.admin_annotation_image_id,
                    aa.image_id,
                    api.filename,
                    ap.storage_path,
                    ap.project_classes
                FROM admin_annotation_image_table aa
                JOIN admin_project_image_table api
                  ON api.image_id = aa.image_id
                 AND api.admin_project_id = aa.admin_project_id
                JOIN admin_project_table ap
                  ON ap.admin_project_id = aa.admin_project_id
                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND api.drive_file_id = :drive_file_id
                LIMIT 1
                FOR UPDATE
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

        if not assigned:
            raise HTTPException(status_code=404, detail="Assigned image not found.")

        for annotation in payload.annotations:
            if annotation.shape_type not in VALID_SHAPES:
                raise HTTPException(status_code=400, detail="Invalid annotation shape.")

        connection.execute(
            text("""
                DELETE FROM admin_image_annotation_table
                WHERE admin_annotation_image_id = :assignment_id
                  AND admin_project_id = :project_id
                  AND image_id = :image_id
                  AND user_id = :user_id
            """),
            {
                "assignment_id": assigned["admin_annotation_image_id"],
                "project_id": project_id,
                "image_id": assigned["image_id"],
                "user_id": user_id,
            },
        )

        for annotation in payload.annotations:
            coordinates = [point.model_dump() for point in annotation.coordinates]
            connection.execute(
                text("""
                    INSERT INTO admin_image_annotation_table (
                        admin_annotation_image_id,
                        admin_project_id,
                        image_id,
                        user_id,
                        class_id,
                        shape_type,
                        coordinates
                    )
                    VALUES (
                        :assignment_id,
                        :project_id,
                        :image_id,
                        :user_id,
                        :class_id,
                        :shape_type,
                        :coordinates
                    )
                """),
                {
                    "assignment_id": assigned["admin_annotation_image_id"],
                    "project_id": project_id,
                    "image_id": assigned["image_id"],
                    "user_id": user_id,
                    "class_id": int(annotation.class_id),
                    "shape_type": annotation.shape_type,
                    "coordinates": json.dumps(coordinates),
                },
            )

        count = len(payload.annotations)
        next_status = "in_progress" if count else "pending"
        connection.execute(
    text("""
        UPDATE admin_annotation_image_table
        SET annotation_count = :annotation_count,
            status = CASE
                WHEN :annotation_count > 0 THEN 'completed'
                ELSE 'pending'
            END,
            started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
            completed_at = CASE
                WHEN :annotation_count > 0 THEN CURRENT_TIMESTAMP
                ELSE NULL
            END,
            updated_at = CURRENT_TIMESTAMP
        WHERE admin_annotation_image_id = :assignment_id
          AND admin_project_id = :project_id
          AND image_id = :image_id
          AND user_id = :user_id
    """),
    {
        "annotation_count": count,
        "assignment_id": assigned["admin_annotation_image_id"],
        "project_id": project_id,
        "image_id": assigned["image_id"],
        "user_id": user_id,
    },
)
    with engine.connect() as connection:
        all_rows = connection.execute(
            text("""
                SELECT shape_type, coordinates, class_id
                FROM admin_image_annotation_table
                WHERE admin_project_id = :project_id
                  AND image_id = :image_id
                ORDER BY admin_annotation_id
            """),
            {
                "project_id": project_id,
                "image_id": assigned["image_id"],
            },
        ).mappings().all()

    storage_path = (assigned["storage_path"] or "").strip()
    prefix = "Google Drive folder ID: "
    if not storage_path.startswith(prefix):
        raise HTTPException(
            status_code=409,
            detail="Admin project's Google Drive folder ID is missing or invalid.",
        )
    project_folder_id = storage_path[len(prefix):].strip()
    if not project_folder_id:
        raise HTTPException(
            status_code=409,
            detail="Admin project's Google Drive folder ID is missing.",
        )

    try:
        image_bytes, _mime_type = get_project_image(drive_file_id)
        from PIL import Image
        from io import BytesIO

        with Image.open(BytesIO(image_bytes)) as source_image:
            image_width, image_height = source_image.size

        # Build classes_by_id mapping for YOLO labels
        classes_by_id = {}
        if assigned.get("project_classes"):
            try:
                p_classes = json.loads(assigned["project_classes"]) if isinstance(assigned["project_classes"], str) else assigned["project_classes"]
                for i, c in enumerate(p_classes):
                    cid = int(c.get("class_id", c.get("class_index", i)))
                    cidx = int(c.get("class_index", i))
                    classes_by_id[cid] = cidx
            except Exception:
                pass
        if not classes_by_id:
            classes_by_id = {0: 0}

        combined_annotations = []
        for row in all_rows:
            coords = row["coordinates"]
            if isinstance(coords, str):
                coords = json.loads(coords)
            c_id = int(row["class_id"]) if row.get("class_id") is not None else 0
            if c_id not in classes_by_id:
                classes_by_id[c_id] = c_id
            combined_annotations.append({
                "class_id": c_id,
                "shape_type": row["shape_type"],
                "coordinates": coords,
            })

        label_text = build_yolo_label(
            combined_annotations,
            image_width,
            image_height,
            classes_by_id,
        )

        folders = get_project_annotation_folders(project_folder_id)
        label_filename = f"{Path(assigned['filename']).stem}.txt"

        if label_text.strip():
            label_result = save_yolo_label(
                folders["labels_folder_id"],
                assigned["filename"],
                label_text,
            )
        else:
          
            service = get_drive_service()
            escaped_name = label_filename.replace("\\\\", "\\\\\\\\").replace("'", "\\\\'")
            existing = service.files().list(
                q=(
                    f"name = '{escaped_name}' "
                    f"and '{folders['labels_folder_id']}' in parents "
                    "and trashed = false"
                ),
                spaces="drive",
                pageSize=100,
                fields="files(id,name)",
            ).execute().get("files", [])
            for label_file in existing:
                service.files().delete(fileId=label_file["id"]).execute()
            label_result = {
                "filename": label_filename,
                "deleted": len(existing),
                "saved": False,
            }

        return {
            "message": "Annotations saved to the shared project label file.",
            "filename": assigned["filename"],
            "annotation_count": count,
            "combined_annotation_count": len(combined_annotations),
            "status": "annotated" if count else "unannotated",
            "label": label_result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Could not rebuild shared YOLO label for admin project %s image %s",
            project_id,
            assigned["image_id"],
        )
        raise HTTPException(
            status_code=500,
            detail="Annotations were saved in MySQL, but the shared Google Drive label file could not be updated.",
        ) from exc



@router.get("/{project_id}/workspace")
def get_annotation_workspace(
    project_id: int,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])
    project = get_owned_project(project_id, user_id)

    folders = get_workspace_folders(project)

    migrate_legacy_images(
        folders["project_root_id"],
        folders["images_folder_id"],
    )

    images = list_project_images(folders["images_folder_id"])

    ensure_annotation_session(project_id, user_id)
    ensure_default_class(
        project_id,
        user_id,
        project.get("class_type") or "",
    )

    with engine.begin() as connection:
        for image in images:
            connection.execute(
                text("""
                    INSERT IGNORE INTO ANNOTATION_IMAGE_TABLE (
                        project_id,
                        user_id,
                        drive_file_id,
                        filename,
                        status,
                        annotation_count
                    )
                    VALUES (
                        :project_id,
                        :user_id,
                        :drive_file_id,
                        :filename,
                        'unannotated',
                        0
                    )
                """),
                {
                    "project_id": project_id,
                    "user_id": user_id,
                    "drive_file_id": image["drive_file_id"],
                    "filename": image["filename"],
                },
            )

        image_rows = connection.execute(
            text("""
                SELECT
                    annotation_image_id,
                    drive_file_id,
                    filename,
                    status,
                    annotation_count
                FROM ANNOTATION_IMAGE_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
                ORDER BY filename
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().all()

        class_rows = connection.execute(
            text("""
                SELECT class_id, class_name, class_index
                FROM PROJECT_ANNOTATION_CLASSES
                WHERE project_id = :project_id
                  AND user_id = :user_id
                ORDER BY class_index
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().all()

        session = connection.execute(
            text("""
                SELECT started_at, completed_at
                FROM ANNOTATION_SESSION_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().first()

    return {
        "project_id": project_id,
        "project_name": project["project_name"],
        "project_type": project["project_type"],
        "images": [dict(row) for row in image_rows],
        "classes": [dict(row) for row in class_rows],
        "started_at": session["started_at"].isoformat() if session and session["started_at"] else None,
        "completed_at": session["completed_at"].isoformat() if session and session["completed_at"] else None,
        "total_images": len(image_rows),
        "counts": {
            "annotated": sum(row["status"] == "annotated" for row in image_rows),
            "unannotated": sum(row["status"] == "unannotated" for row in image_rows),
            "review": sum(row["status"] == "review" for row in image_rows),
        },
    }


@router.get("/{project_id}/images/{drive_file_id}")
def get_annotation_image(
    project_id: int,
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])
    get_owned_project(project_id, user_id)

    with engine.connect() as connection:
        image = connection.execute(
            text("""
                SELECT filename
                FROM ANNOTATION_IMAGE_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
                  AND drive_file_id = :drive_file_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

    if not image:
        raise HTTPException(status_code=404, detail="Image not found.")

    try:
        content, mime_type = get_project_image(drive_file_id)
        return Response(
            content=content,
            media_type=mime_type,
            headers={"Cache-Control": "private, no-store"},
        )
    except Exception as exc:
        logger.exception("Could not retrieve annotation image.")
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve this image from Google Drive.",
        ) from exc


@router.get("/{project_id}/images/{drive_file_id}/annotations")
def get_image_annotations(
    project_id: int,
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])
    get_owned_project(project_id, user_id)

    with engine.connect() as connection:
        image = connection.execute(
            text("""
                SELECT annotation_image_id
                FROM ANNOTATION_IMAGE_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
                  AND drive_file_id = :drive_file_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

        if not image:
            raise HTTPException(status_code=404, detail="Image not found.")

        rows = connection.execute(
            text("""
                SELECT
                    annotation_id,
                    class_id,
                    shape_type,
                    coordinates
                FROM IMAGE_ANNOTATION_TABLE
                WHERE annotation_image_id = :image_id
                  AND project_id = :project_id
                  AND user_id = :user_id
                ORDER BY annotation_id
            """),
            {
                "image_id": image["annotation_image_id"],
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().all()

    return {
        "annotations": [
            {
                **dict(row),
                "coordinates": (
                    json.loads(row["coordinates"])
                    if isinstance(row["coordinates"], str)
                    else row["coordinates"]
                ),
            }
            for row in rows
        ]
    }


@router.put("/{project_id}/images/{drive_file_id}/annotations")
def save_image_annotations(
    project_id: int,
    drive_file_id: str,
    payload: SaveAnnotationsRequest,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])
    project = get_owned_project(project_id, user_id)

    folders = get_workspace_folders(project)

    with engine.connect() as connection:
        image = connection.execute(
            text("""
                SELECT annotation_image_id, filename
                FROM ANNOTATION_IMAGE_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
                  AND drive_file_id = :drive_file_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

        classes = connection.execute(
            text("""
                SELECT class_id, class_index
                FROM PROJECT_ANNOTATION_CLASSES
                WHERE project_id = :project_id
                  AND user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().all()

    if not image:
        raise HTTPException(status_code=404, detail="Image not found.")

    classes_by_id = {
        int(row["class_id"]): int(row["class_index"])
        for row in classes
    }

    normalized_annotations = [
        {
            "class_id": annotation.class_id,
            "shape_type": annotation.shape_type,
            "coordinates": [
                point.model_dump()
                for point in annotation.coordinates
            ],
        }
        for annotation in payload.annotations
    ]

    for annotation in normalized_annotations:
        if annotation["class_id"] not in classes_by_id:
            raise HTTPException(
                status_code=400,
                detail="An annotation uses an unknown class.",
            )

        if annotation["shape_type"] not in VALID_SHAPES:
            raise HTTPException(
                status_code=400,
                detail="Invalid annotation shape.",
            )

    try:
        content, _ = get_project_image(drive_file_id)

        from PIL import Image
        from io import BytesIO

        with Image.open(BytesIO(content)) as source_image:
            image_width, image_height = source_image.size

        label_text = build_yolo_label(
            normalized_annotations,
            image_width,
            image_height,
            classes_by_id,
        )

        status = "review" if payload.status == "review" and normalized_annotations else (
            "annotated" if normalized_annotations else "unannotated"
        )

        with engine.begin() as connection:
            connection.execute(
                text("""
                    DELETE FROM IMAGE_ANNOTATION_TABLE
                    WHERE annotation_image_id = :image_id
                      AND project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "image_id": image["annotation_image_id"],
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

            for annotation in normalized_annotations:
                connection.execute(
                    text("""
                        INSERT INTO IMAGE_ANNOTATION_TABLE (
                            annotation_image_id,
                            project_id,
                            user_id,
                            class_id,
                            shape_type,
                            coordinates
                        )
                        VALUES (
                            :image_id,
                            :project_id,
                            :user_id,
                            :class_id,
                            :shape_type,
                            :coordinates
                        )
                    """),
                    {
                        "image_id": image["annotation_image_id"],
                        "project_id": project_id,
                        "user_id": user_id,
                        "class_id": annotation["class_id"],
                        "shape_type": annotation["shape_type"],
                        "coordinates": json.dumps(annotation["coordinates"]),
                    },
                )

            connection.execute(
                text("""
                    UPDATE ANNOTATION_IMAGE_TABLE
                    SET status = :status,
                        annotation_count = :annotation_count
                    WHERE annotation_image_id = :image_id
                      AND project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "status": status,
                    "annotation_count": len(normalized_annotations),
                    "image_id": image["annotation_image_id"],
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

        if normalized_annotations:
            label_result = save_yolo_label(
                folders["labels_folder_id"],
                image["filename"],
                label_text,
            )
        else:
            service = get_drive_service()
            label_filename = f"{Path(image['filename']).stem}.txt"
            existing = service.files().list(
                q=(
                    f"name = '{label_filename.replace(chr(39), chr(92) + chr(39))}' "
                    f"and '{folders['labels_folder_id']}' in parents and trashed = false"
                ),
                spaces="drive",
                pageSize=100,
                fields="files(id,name)",
            ).execute().get("files", [])
            for label_file in existing:
                service.files().delete(fileId=label_file["id"]).execute()
            label_result = {"filename": label_filename, "deleted": len(existing), "saved": False}

        return {
            "message": "Annotations saved.",
            "filename": image["filename"],
            "annotation_count": len(normalized_annotations),
            "status": status,
            "label": label_result,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not save annotations for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail="Could not save annotations. Check the backend logs.",
        ) from exc


@router.post("/{project_id}/export")
def export_annotation_dataset(
    project_id: int,
    payload: DatasetExportRequest,
    current_user: dict = Depends(get_authenticated_user),
):
    """Build a ZIP from persisted annotations; only annotated images are exported."""
    user_id = int(current_user["user_id"])
    project = get_owned_project(project_id, user_id)

   
    if payload.review_decision == "mark_unannotated":
        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE ANNOTATION_IMAGE_TABLE
                    SET status = 'unannotated'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                      AND status = 'review'
                """),
                {"project_id": project_id, "user_id": user_id},
            )
    else:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE ANNOTATION_IMAGE_TABLE
                    SET status = 'annotated'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                      AND status = 'review'
                      AND annotation_count > 0
                """),
                {"project_id": project_id, "user_id": user_id},
            )

    with engine.connect() as connection:
        rows = connection.execute(
            text("""
                SELECT
                    ai.annotation_image_id,
                    ai.drive_file_id,
                    ai.filename,
                    ia.class_id,
                    ia.shape_type,
                    ia.coordinates,
                    pac.class_index
                FROM ANNOTATION_IMAGE_TABLE ai
                LEFT JOIN IMAGE_ANNOTATION_TABLE ia
                  ON ia.annotation_image_id = ai.annotation_image_id
                 AND ia.project_id = ai.project_id
                 AND ia.user_id = ai.user_id
                LEFT JOIN PROJECT_ANNOTATION_CLASSES pac
                  ON pac.class_id = ia.class_id
                 AND pac.project_id = ai.project_id
                 AND pac.user_id = ai.user_id
                WHERE ai.project_id = :project_id
                  AND ai.user_id = :user_id
                  AND ai.status = 'annotated'
                  AND ai.annotation_count > 0
                ORDER BY ai.filename, ia.annotation_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().all()

    grouped: dict[int, dict] = {}
    for row in rows:
        image_id = int(row["annotation_image_id"])
        if image_id not in grouped:
            grouped[image_id] = {
                "drive_file_id": row["drive_file_id"],
                "filename": row["filename"],
                "annotations": [],
            }
        if row["class_id"] is not None:
            coords = row["coordinates"]
            if isinstance(coords, str):
                coords = json.loads(coords)
            grouped[image_id]["annotations"].append({
                "class_id": int(row["class_id"]),
                "shape_type": row["shape_type"],
                "coordinates": coords,
                "class_index": int(row["class_index"]),
            })

    if not grouped:
        raise HTTPException(
            status_code=409,
            detail="There are no saved annotated images to export yet.",
        )

    items = list(grouped.values())
    random.Random(project_id).shuffle(items)
    total = len(items)
    train_end = round(total * payload.train_percent / 100)
    val_end = train_end + round(total * payload.val_percent / 100)
   
    if payload.test_percent == 0:
        val_end = total
    splits = (
        [("train", items[:train_end]), ("val", items[train_end:val_end]), ("test", items[val_end:])]
    )

    archive = io.BytesIO()
    try:
        from PIL import Image
        from io import BytesIO

        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for split_name, split_items in splits:
                for item in split_items:
                    label_lines = []
                    for ann in item["annotations"]:
                        pts = ann["coordinates"]
                        if ann["shape_type"] == "rectangle":
                            x1, y1 = pts[0]["x"], pts[0]["y"]
                            x2, y2 = pts[1]["x"], pts[1]["y"]
                            left, right = sorted((x1, x2))
                            top, bottom = sorted((y1, y2))
                            label_lines.append(
                                f"{ann['class_index']} {(left + right) / 2:.6f} "
                                f"{(top + bottom) / 2:.6f} {right - left:.6f} {bottom - top:.6f}"
                            )
                        else:
                            coords = " ".join(
                                f"{point['x']:.6f} {point['y']:.6f}" for point in pts
                            )
                            label_lines.append(f"{ann['class_index']} {coords}")

                    stem = Path(item["filename"]).stem
                    label_path = f"labels/{split_name}/{stem}.txt"
                    zf.writestr(label_path, "\n".join(label_lines))

                    if payload.format == "images_labels":
                        image_bytes, _mime = get_project_image(item["drive_file_id"])
                        image_path = f"images/{split_name}/{item['filename']}"
                        zf.writestr(image_path, image_bytes)

        archive.seek(0)
        return StreamingResponse(
            archive,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="wiitronics_project_{project_id}_dataset.zip"',
                "Cache-Control": "no-store",
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Dataset export failed for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail="Could not build the dataset ZIP. Check the backend logs.",
        ) from exc


def _admin_owned_project(project_id: int, user_id: int) -> dict:
    with engine.connect() as connection:
        row = connection.execute(
            text("""
                SELECT project_id, user_id, username, project_name, project_type,
                       class_type, dataset_storage_path, dataset_status
                FROM PROJECT_TABLE
                WHERE project_id = :project_id AND user_id = :user_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail="Project not found for this user.")
    project = dict(row)
    storage_path = project.get("dataset_storage_path") or ""
    if not storage_path.startswith(STORAGE_PREFIX) or not storage_path[len(STORAGE_PREFIX):].strip():
        raise HTTPException(status_code=409, detail="Project does not have a valid Google Drive folder.")
    project["dataset_folder_id"] = storage_path[len(STORAGE_PREFIX):].strip()
    return project




@router.get(
    "/admin/users/{user_id}/projects/{project_id}/annotation-workspace"
)
def admin_get_annotation_workspace(
    user_id: int,
    project_id: int,
    request: Request,
):
    require_admin(request)

    with engine.connect() as connection:

        project = connection.execute(
            text("""
                SELECT
                    p.admin_project_id,
                    p.project_name,
                    p.project_type,
                    p.class_type,
                    p.project_classes
                FROM admin_project_table p
                WHERE p.admin_project_id = :project_id
                  AND EXISTS (
                      SELECT 1
                      FROM admin_project_assignment_table a
                      WHERE a.admin_project_id = p.admin_project_id
                        AND a.user_id = :user_id
                  )
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().first()

        if not project:
            raise HTTPException(
                status_code=404,
                detail="Admin project was not assigned to this user.",
            )

        image_rows = connection.execute(
            text("""
                SELECT
                    aa.admin_annotation_image_id
                        AS annotation_image_id,
                    aa.admin_annotation_image_id,
                    aa.admin_project_id,
                    aa.image_id,
                    aa.user_id,
                    aa.assignment_id,
                    aa.status AS assignment_status,
                    aa.annotation_count,
                    pi.drive_file_id,
                    pi.filename,
                    pi.sequence_no,

                    (
                        SELECT COUNT(*)
                        FROM admin_image_annotation_table ia
                        WHERE ia.admin_annotation_image_id =
                              aa.admin_annotation_image_id
                    ) AS saved_annotations

                FROM admin_annotation_image_table aa

                INNER JOIN admin_project_image_table pi
                    ON pi.image_id = aa.image_id
                   AND pi.admin_project_id = aa.admin_project_id

                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id

                ORDER BY pi.sequence_no
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().all()

        annotation_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM admin_image_annotation_table ia

                INNER JOIN admin_annotation_image_table aa
                    ON aa.admin_annotation_image_id =
                       ia.admin_annotation_image_id

                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).scalar_one()

    images = []

    for row in image_rows:
        item = dict(row)

        saved_count = int(item.get("saved_annotations") or 0)
        item["annotation_count"] = saved_count
        item["status"] = "annotated" if saved_count > 0 else "unannotated"
        item["is_annotated"] = saved_count > 0

        images.append(item)

    classes = []
    if project.get("project_classes"):
        try:
            raw_classes = project["project_classes"]
            if isinstance(raw_classes, str):
                raw_classes = json.loads(raw_classes)
            if isinstance(raw_classes, list) and raw_classes:
                classes = [
                    {
                        "class_id": int(c.get("class_id", c.get("class_index", i))),
                        "class_name": str(c.get("class_name", "")),
                        "class_index": int(c.get("class_index", i)),
                    }
                    for i, c in enumerate(raw_classes)
                    if c.get("class_name")
                ]
        except Exception:
            pass

    if not classes:
        class_name = (
            (project["class_type"] or "").strip()
            or "plates"
        )
        classes = [{
            "class_id": 0,
            "class_name": class_name,
            "class_index": 0,
        }]

    return {
        "project_id": project_id,
        "project_name": project["project_name"],
        "project_type": project["project_type"],

        "images": images,
        "classes": classes,

        "started_at": None,
        "completed_at": None,

        "total_images": len(images),

        "counts": {
            "annotated": sum(
                1 for image in images
                if image["is_annotated"]
            ),
            "unannotated": sum(
                1 for image in images
                if not image["is_annotated"]
            ),
            "review": 0,
        },

        "annotation_count": int(annotation_count or 0),
    }



@router.get(
    "/admin/users/{user_id}/projects/{project_id}/images/{drive_file_id}"
)
def admin_get_annotation_image(
    user_id: int,
    project_id: int,
    drive_file_id: str,
    request: Request,
):
    require_admin(request)

    with engine.connect() as connection:

        image = connection.execute(
            text("""
                SELECT
                    pi.image_id,
                    pi.drive_file_id,
                    pi.filename

                FROM admin_annotation_image_table aa

                INNER JOIN admin_project_image_table pi
                    ON pi.image_id = aa.image_id
                   AND pi.admin_project_id = aa.admin_project_id

                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND pi.drive_file_id = :drive_file_id

                LIMIT 1
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
            },
        ).mappings().first()

    if not image:
        raise HTTPException(
            status_code=404,
            detail="Image is not assigned to this user.",
        )

    try:
        content, mime_type = get_project_image(drive_file_id)

        return Response(
            content=content,
            media_type=mime_type,
            headers={
                "Cache-Control": "private, no-store"
            },
        )

    except Exception as exc:
        logger.exception(
            "Admin review image preview failed"
        )

        raise HTTPException(
            status_code=502,
            detail="Could not retrieve image from Google Drive.",
        ) from exc


@router.put(
    "/admin/users/{user_id}/projects/{project_id}/images/{drive_file_id}/annotations"
)
def admin_save_image_annotations(
    user_id: int,
    project_id: int,
    drive_file_id: str,
    payload: SaveAnnotationsRequest,
    request: Request,
    annotation_image_id: int | None = None,
):
    """Allow an administrator to edit the selected user's assigned-image annotations."""
    require_admin(request)

    with engine.begin() as connection:
        assigned = connection.execute(
            text("""
                SELECT
                    aa.admin_annotation_image_id,
                    aa.image_id,
                    api.filename,
                    ap.storage_path,
                    ap.project_classes
                FROM admin_annotation_image_table aa
                INNER JOIN admin_project_image_table api
                    ON api.image_id = aa.image_id
                   AND api.admin_project_id = aa.admin_project_id
                INNER JOIN admin_project_table ap
                    ON ap.admin_project_id = aa.admin_project_id
                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND api.drive_file_id = :drive_file_id
                  AND (
                      :annotation_image_id IS NULL
                      OR aa.admin_annotation_image_id = :annotation_image_id
                  )
                ORDER BY aa.admin_annotation_image_id DESC
                LIMIT 1
                FOR UPDATE
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
                "annotation_image_id": annotation_image_id,
            },
        ).mappings().first()

        if not assigned:
            raise HTTPException(
                status_code=404,
                detail="This image assignment was not found for the selected user.",
            )

        for annotation in payload.annotations:
            if annotation.shape_type not in VALID_SHAPES:
                raise HTTPException(status_code=400, detail="Invalid annotation shape.")

        connection.execute(
            text("""
                DELETE FROM admin_image_annotation_table
                WHERE admin_annotation_image_id = :assignment_id
                  AND admin_project_id = :project_id
                  AND image_id = :image_id
                  AND user_id = :user_id
            """),
            {
                "assignment_id": assigned["admin_annotation_image_id"],
                "project_id": project_id,
                "image_id": assigned["image_id"],
                "user_id": user_id,
            },
        )

        for annotation in payload.annotations:
            coordinates = [point.model_dump() for point in annotation.coordinates]
            connection.execute(
                text("""
                    INSERT INTO admin_image_annotation_table (
                        admin_annotation_image_id,
                        admin_project_id,
                        image_id,
                        user_id,
                        class_id,
                        shape_type,
                        coordinates
                    )
                    VALUES (
                        :assignment_id,
                        :project_id,
                        :image_id,
                        :user_id,
                        :class_id,
                        :shape_type,
                        :coordinates
                    )
                """),
                {
                    "assignment_id": assigned["admin_annotation_image_id"],
                    "project_id": project_id,
                    "image_id": assigned["image_id"],
                    "user_id": user_id,
                    "class_id": int(annotation.class_id),
                    "shape_type": annotation.shape_type,
                    "coordinates": json.dumps(coordinates),
                },
            )

        count = len(payload.annotations)
        connection.execute(
            text("""
                UPDATE admin_annotation_image_table
                SET annotation_count = :annotation_count,
                    status = CASE
                        WHEN :annotation_count > 0 THEN 'completed'
                        ELSE 'pending'
                    END,
                    started_at = COALESCE(started_at, CURRENT_TIMESTAMP),
                    completed_at = CASE
                        WHEN :annotation_count > 0 THEN CURRENT_TIMESTAMP
                        ELSE NULL
                    END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE admin_annotation_image_id = :assignment_id
                  AND admin_project_id = :project_id
                  AND image_id = :image_id
                  AND user_id = :user_id
            """),
            {
                "annotation_count": count,
                "assignment_id": assigned["admin_annotation_image_id"],
                "project_id": project_id,
                "image_id": assigned["image_id"],
                "user_id": user_id,
            },
        )

    try:
        with engine.connect() as connection:
            all_rows = connection.execute(
                text("""
                    SELECT shape_type, coordinates, class_id
                    FROM admin_image_annotation_table
                    WHERE admin_project_id = :project_id
                      AND image_id = :image_id
                    ORDER BY admin_annotation_id
                """),
                {"project_id": project_id, "image_id": assigned["image_id"]},
            ).mappings().all()

        storage_path = (assigned["storage_path"] or "").strip()
        if not storage_path.startswith(STORAGE_PREFIX):
            raise HTTPException(
                status_code=409,
                detail="Admin project's Google Drive folder ID is missing or invalid.",
            )
        project_folder_id = storage_path[len(STORAGE_PREFIX):].strip()
        if not project_folder_id:
            raise HTTPException(status_code=409, detail="Admin project's Google Drive folder ID is missing.")

        image_bytes, _mime_type = get_project_image(drive_file_id)
        from PIL import Image
        from io import BytesIO
        with Image.open(BytesIO(image_bytes)) as source_image:
            image_width, image_height = source_image.size

        # Build classes_by_id mapping for YOLO labels
        classes_by_id = {}
        if assigned.get("project_classes"):
            try:
                p_classes = json.loads(assigned["project_classes"]) if isinstance(assigned["project_classes"], str) else assigned["project_classes"]
                for i, c in enumerate(p_classes):
                    cid = int(c.get("class_id", c.get("class_index", i)))
                    cidx = int(c.get("class_index", i))
                    classes_by_id[cid] = cidx
            except Exception:
                pass
        if not classes_by_id:
            classes_by_id = {0: 0}

        combined = []
        for row in all_rows:
            coords = row["coordinates"]
            if isinstance(coords, str):
                coords = json.loads(coords)
            c_id = int(row["class_id"]) if row.get("class_id") is not None else 0
            if c_id not in classes_by_id:
                classes_by_id[c_id] = c_id
            combined.append({
                "class_id": c_id,
                "shape_type": row["shape_type"],
                "coordinates": coords,
            })

        label_text = build_yolo_label(combined, image_width, image_height, classes_by_id)
        folders = get_project_annotation_folders(project_folder_id)
        label_filename = f"{Path(assigned['filename']).stem}.txt"

        if label_text.strip():
            label_result = save_yolo_label(
                folders["labels_folder_id"], assigned["filename"], label_text
            )
        else:
            service = get_drive_service()
            escaped_name = label_filename.replace("\\", "\\\\").replace("'", "\\'")
            existing = service.files().list(
                q=(
                    f"name = '{escaped_name}' "
                    f"and '{folders['labels_folder_id']}' in parents "
                    "and trashed = false"
                ),
                spaces="drive",
                pageSize=100,
                fields="files(id,name)",
            ).execute().get("files", [])
            deleted_count = 0
            for label_file in existing:
                try:
                   
                    service.files().update(fileId=label_file["id"], body={"trashed": True}).execute()
                    deleted_count += 1
                except Exception as drive_err:
                    logger.warning("Could not trash label file %s: %s", label_file["id"], drive_err)
                   
                    try:
                        save_yolo_label(folders["labels_folder_id"], assigned["filename"], "")
                    except Exception:
                        pass

            label_result = {"filename": label_filename, "deleted": deleted_count, "saved": False}
        return {
            "message": "Admin edits saved to the selected user's assigned annotation records.",
            "filename": assigned["filename"],
            "annotation_count": count,
            "combined_annotation_count": len(combined),
            "status": "annotated" if count else "unannotated",
            "label": label_result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception(
            "Admin annotation save failed for project %s image %s user %s",
            project_id, assigned["image_id"], user_id,
        )
        raise HTTPException(
            status_code=500,
            detail="Annotations were saved in MySQL, but the shared YOLO label file could not be updated.",
        ) from exc



@router.get(
    "/admin/users/{user_id}/projects/{project_id}/images/{drive_file_id}/annotations"
)
def admin_get_image_annotations(
    user_id: int,
    project_id: int,
    drive_file_id: str,
    request: Request,
    annotation_image_id: int | None = None,
):
    """Return saved annotations for the exact image-assignment row in review."""
    require_admin(request)

    with engine.connect() as connection:
        image = connection.execute(
            text("""
                SELECT aa.admin_annotation_image_id, aa.image_id
                FROM admin_annotation_image_table aa
                INNER JOIN admin_project_image_table pi
                    ON pi.image_id = aa.image_id
                   AND pi.admin_project_id = aa.admin_project_id
                WHERE aa.admin_project_id = :project_id
                  AND aa.user_id = :user_id
                  AND pi.drive_file_id = :drive_file_id
                  AND (
                      :annotation_image_id IS NULL
                      OR aa.admin_annotation_image_id = :annotation_image_id
                  )
                ORDER BY aa.admin_annotation_image_id DESC
                LIMIT 1
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "drive_file_id": drive_file_id,
                "annotation_image_id": annotation_image_id,
            },
        ).mappings().first()

        if not image:
            raise HTTPException(
                status_code=404,
                detail="Assigned image not found for this user and assignment.",
            )

        rows = connection.execute(
            text("""
                SELECT
                    ia.admin_annotation_id AS annotation_id,
                    COALESCE(ia.class_id, 0) AS class_id,
                    ia.shape_type,
                    ia.coordinates
                FROM admin_image_annotation_table ia
                WHERE ia.admin_annotation_image_id = :annotation_image_id
                  AND ia.admin_project_id = :project_id
                  AND ia.image_id = :image_id
                  AND ia.user_id = :user_id
                ORDER BY ia.admin_annotation_id
            """),
            {
                "annotation_image_id": image["admin_annotation_image_id"],
                "project_id": project_id,
                "image_id": image["image_id"],
                "user_id": user_id,
            },
        ).mappings().all()

    annotations = []
    for row in rows:
        item = dict(row)
        if isinstance(item.get("coordinates"), str):
            item["coordinates"] = json.loads(item["coordinates"])
        annotations.append(item)

    return {"annotations": annotations}

