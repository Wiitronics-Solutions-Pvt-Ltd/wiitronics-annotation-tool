import io
import logging
import re
import uuid
import zipfile
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    Request,
    UploadFile,
)

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from app.api.routes.auth import get_authenticated_user
from app.db.session import engine
from app.api.routes.admin_router import router as admin_router
from app.services.drive_storage import (
    CLASS_NAMES,
    ROOT_FOLDER_ID,
    create_admin_project_drive_folder,
    create_project_drive_folder,
    create_project_dataset_folders,
    find_or_create_folder,
    get_drive_service,
    upload_bytes,
    list_drive_images,
    get_drive_image_bytes,
    create_unique_drive_folder,
    get_dataset_project_root,
    get_drive_item,
    trash_drive_folder_contents,
    trash_drive_folder_recursive,
)

router = APIRouter(prefix="/projects", tags=["Projects"])
logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_FILES = 2000
MAX_UNZIPPED_BYTES = 500 * 1024 * 1024

ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"
}
ALLOWED_PROJECT_TYPES = {
    "object_detection", "classification", "segmentation"
}
ALLOWED_UPLOAD_TYPES = {
    "zip", "folder", "single_file", "multiple_files"
}


def safe_filename(filename: str) -> str:
    """Keep relative folder paths while rejecting unsafe paths."""
    normalized = filename.replace("\\", "/")
    path = PurePosixPath(normalized)

    if (
        path.is_absolute()
        or ".." in path.parts
        or not path.name
        or re.match(r"^[A-Za-z]:", normalized)
    ):
        raise HTTPException(status_code=400, detail="Unsafe filename.")

    return path.as_posix()


def validate_image_filename(filename: str) -> None:
    if PurePosixPath(filename).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format: {filename}",
        )


def prepare_uploaded_files(
    upload_type: str,
    uploaded_items: list[tuple[str, bytes]],
) -> list[tuple[str, bytes]]:
    prepared: list[tuple[str, bytes]] = []
    total_uncompressed = 0

    for original_name, content in uploaded_items:
        normalized_name = safe_filename(original_name)

        if upload_type == "zip":
            if not normalized_name.lower().endswith(".zip"):
                raise HTTPException(
                    status_code=400,
                    detail="Please upload a ZIP archive.",
                )

            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    for member in archive.infolist():
                        if member.is_dir():
                            continue

                        member_name = safe_filename(member.filename)
                        validate_image_filename(member_name)

                        total_uncompressed += member.file_size
                        if total_uncompressed > MAX_UNZIPPED_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="Extracted ZIP contents exceed 500 MB.",
                            )

                        if len(prepared) >= MAX_FILES:
                            raise HTTPException(
                                status_code=413,
                                detail=f"ZIP contains more than {MAX_FILES} files.",
                            )

                        with archive.open(member) as source:
                            data = source.read(MAX_UNZIPPED_BYTES + 1)

                        if len(data) > MAX_UNZIPPED_BYTES:
                            raise HTTPException(
                                status_code=413,
                                detail="An extracted file is too large.",
                            )

                        prepared.append((member_name, data))

            except zipfile.BadZipFile as exc:
                raise HTTPException(
                    status_code=400,
                    detail="The uploaded ZIP file is invalid.",
                ) from exc

        else:
            validate_image_filename(normalized_name)
            prepared.append((normalized_name, content))

        if len(prepared) > MAX_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"Too many files. Maximum is {MAX_FILES}.",
            )

    if not prepared:
        raise HTTPException(
            status_code=400,
            detail="No valid images were found in the upload.",
        )

    return prepared


def mark_dataset_failed(project_id: int, user_id: int) -> None:
    """Best-effort failure status update without hiding the original error."""
    try:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE DATASET_TABLE
                    SET status = 'failed'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {"project_id": project_id, "user_id": user_id},
            )
            connection.execute(
                text("""
                    UPDATE PROJECT_TABLE
                    SET dataset_status = 'failed',
                        status = 'created'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {"project_id": project_id, "user_id": user_id},
            )
    except Exception:
        logger.exception("Could not mark project %s upload as failed", project_id)




def _get_user_asset_records(user_id: int) -> list[dict]:
    """Return only admin-assigned images belonging to this user."""

    with engine.connect() as connection:
        rows = connection.execute(
            text("""
                SELECT DISTINCT
                    i.image_id,
                    i.admin_project_id,
                    i.admin_dataset_id,
                    i.drive_file_id,
                    i.filename,
                    i.sequence_no,
                    p.project_name
                FROM ADMIN_PROJECT_ASSIGNMENT_TABLE a
                INNER JOIN ADMIN_PROJECT_IMAGE_TABLE i
                    ON i.admin_project_id = a.admin_project_id
                    AND i.sequence_no BETWEEN
                        a.start_sequence AND a.end_sequence
                INNER JOIN ADMIN_PROJECT_TABLE p
                    ON p.admin_project_id = a.admin_project_id
                WHERE a.user_id = :user_id
                  AND a.status IN ('assigned', 'in_progress')
                ORDER BY
                    i.admin_project_id,
                    i.sequence_no
            """),
            {"user_id": user_id},
        ).mappings().all()

    return [
        {
            "drive_file_id": row["drive_file_id"],
            "filename": row["filename"],
            "project_id": row["admin_project_id"],
            "project_name": row["project_name"],
            "admin_dataset_id": row["admin_dataset_id"],
            "sequence_no": row["sequence_no"],
            "image_id": row["image_id"],
        }
        for row in rows
    ]



@router.get("/assets/{drive_file_id}/preview")
def preview_asset(
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    """Preview an image only if it is assigned to the logged-in user."""

    user_id = int(current_user["user_id"])

    try:
        images = _get_user_asset_records(user_id)

        asset = next(
            (
                item for item in images
                if item["drive_file_id"] == drive_file_id
            ),
            None,
        )

        if not asset:
            raise HTTPException(
                status_code=404,
                detail="Image is not assigned to your account.",
            )

        content, mime_type = get_drive_image_bytes(drive_file_id)

        return Response(
            content=content,
            media_type=mime_type,
            headers={"Cache-Control": "private, no-store"},
        )

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Could not preview assigned image")

        raise HTTPException(
            status_code=500,
            detail="Could not load image preview.",
        ) from exc

@router.get("/assets")
def list_asset_library(
    current_user: dict = Depends(get_authenticated_user),
):
    """Return admin-assigned images for the logged-in user."""

    user_id = int(current_user["user_id"])

    try:
        images = _get_user_asset_records(user_id)

        return {
            "images": images,
            "total": len(images),
        }

    except Exception as exc:
        logger.exception("Could not load assigned Asset Library")

        raise HTTPException(
            status_code=500,
            detail="Could not load assigned images.",
        ) from exc


@router.get("/{project_id}")
def get_project(
    project_id: int,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        row = connection.execute(
            text("""
                SELECT
                    p.project_id,
                    p.project_code,
                    p.username,
                    p.project_name,
                    p.project_type,
                    p.class_type,
                    p.created_at,
                    p.status,
                    p.dataset_upload_type,
                    p.dataset_storage_path,
                    p.dataset_original_filename,
                    p.dataset_file_count,
                    p.dataset_storage_bytes,
                    p.dataset_status,
                    d.dataset_id,
                    d.dataset_code,
                    d.dataset_name,
                    d.storage_path,
                    d.file_count,
                    d.storage_bytes,
                    d.status AS dataset_table_status
                FROM PROJECT_TABLE p
                LEFT JOIN DATASET_TABLE d
                    ON d.project_id = p.project_id
                WHERE p.project_id = :project_id
                  AND p.user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).mappings().first()

    if not row:
        raise HTTPException(
            status_code=404,
            detail="Project not found.",
        )

    result = dict(row)

    if result.get("created_at"):
        result["created_at"] = result["created_at"].isoformat()

    return result


@admin_router.get("/assigned-projects")
def get_assigned_admin_projects(
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        rows = connection.execute(text("""
            SELECT
                ap.admin_project_id,
                ap.admin_project_id AS project_id,
                ap.project_code,
                ap.project_name,
                ap.project_type,
                ap.class_type,
                ap.created_at,
                ap.status,
                ap.storage_path AS dataset_storage_path,

                COUNT(aa.admin_annotation_image_id) AS file_count,

                COALESCE(d.storage_bytes, 0) AS storage_bytes,

                SUM(CASE WHEN aa.status = 'pending'
                    THEN 1 ELSE 0 END) AS pending_count,

                SUM(CASE WHEN aa.status = 'in_progress'
                    THEN 1 ELSE 0 END) AS in_progress_count,

                SUM(CASE WHEN aa.status = 'completed'
                    THEN 1 ELSE 0 END) AS completed_count

            FROM ADMIN_ANNOTATION_IMAGE_TABLE aa

            JOIN ADMIN_PROJECT_TABLE ap
                ON ap.admin_project_id = aa.admin_project_id

            JOIN ADMIN_PROJECT_IMAGE_TABLE api
                ON api.image_id = aa.image_id
               AND api.admin_project_id = aa.admin_project_id

            LEFT JOIN ADMIN_DATASET_TABLE d
                ON d.admin_dataset_id = (
                    SELECT MAX(d2.admin_dataset_id)
                    FROM ADMIN_DATASET_TABLE d2
                    WHERE d2.admin_project_id = ap.admin_project_id
                )

            WHERE aa.user_id = :user_id

            GROUP BY
                ap.admin_project_id,
                ap.project_code,
                ap.project_name,
                ap.project_type,
                ap.class_type,
                ap.created_at,
                ap.status,
                ap.storage_path,
                d.storage_bytes

            ORDER BY ap.created_at DESC
        """), {"user_id": user_id}).mappings().all()

    projects = []

    for row in rows:
        item = dict(row)

        if item.get("created_at"):
            item["created_at"] = item["created_at"].isoformat()

        for field in (
            "file_count",
            "storage_bytes",
            "pending_count",
            "in_progress_count",
            "completed_count",
        ):
            item[field] = int(item[field] or 0)

        item["dataset_status"] = "ready"
        item["dataset_table_status"] = "ready"

        projects.append(item)

    return {
        "projects": projects,
        "total": len(projects),
    }



def _admin_get_project_and_dataset(connection, project_id: int):
    project = connection.execute(text("""
        SELECT admin_project_id, project_name, storage_path
        FROM ADMIN_PROJECT_TABLE WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).mappings().first()
    dataset = connection.execute(text("""
        SELECT admin_dataset_id, file_count, storage_bytes, storage_path
        FROM ADMIN_DATASET_TABLE
        WHERE admin_project_id = :project_id
        ORDER BY admin_dataset_id DESC LIMIT 1
    """), {"project_id": project_id}).mappings().first()
    return project, dataset
