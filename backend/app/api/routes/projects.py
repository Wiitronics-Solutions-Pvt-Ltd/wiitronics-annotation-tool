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
    UploadFile,
)

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from app.api.routes.auth import get_authenticated_user
from app.db.session import engine

from app.services.drive_storage import (
    CLASS_NAMES,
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


@router.post("/")
async def create_project_with_dataset(
    project_name: Annotated[str, Form(min_length=1, max_length=150)],
    project_type: Annotated[str, Form()],
    class_name: Annotated[str, Form()],
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])
    username = str(current_user["username"])

    project_name = project_name.strip()
    class_name = class_name.strip().lower()

    if not project_name:
        raise HTTPException(
            status_code=400,
            detail="Project name cannot be blank.",
        )
    if project_type not in ALLOWED_PROJECT_TYPES:
        raise HTTPException(status_code=400, detail="Invalid project type.")
    if class_name not in CLASS_NAMES:
        raise HTTPException(status_code=400, detail="Invalid annotation class.")
    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Choose between 1 and {MAX_FILES} files.",
        )
    if upload_type == "zip" and len(files) != 1:
        raise HTTPException(
            status_code=400,
            detail="Choose exactly one ZIP archive.",
        )
    if upload_type == "single_file" and len(files) != 1:
        raise HTTPException(
            status_code=400,
            detail="Choose exactly one image.",
        )

    raw_files: list[tuple[str, bytes]] = []
    total_bytes = 0

    for uploaded in files:
        filename = uploaded.filename or ""
        content = await uploaded.read()
        await uploaded.close()

        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Upload exceeds the 500 MB limit.",
            )

        raw_files.append((filename, content))

    prepared = prepare_uploaded_files(upload_type, raw_files)
    stored_bytes = sum(len(content) for _, content in prepared)

    project_id: int | None = None
    project_code: str | None = None
    dataset_code: str | None = None

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    INSERT INTO PROJECT_TABLE (
                        project_code,
                        user_id,
                        username,
                        project_name,
                        project_type,
                        class_type,
                        status
                    )
                    VALUES (
                        :project_code,
                        :user_id,
                        :username,
                        :project_name,
                        :project_type,
                        :class_type,
                        'created'
                    )
                """),
                {
                    "project_code": f"TEMP_{uuid.uuid4().hex}",
                    "user_id": user_id,
                    "username": username,
                    "project_name": project_name,
                    "project_type": project_type,
                    "class_type": class_name,
                },
            )

            project_id = int(result.lastrowid)
            project_code = f"P{project_id}"
            dataset_code = f"{project_code}_DS1"

            connection.execute(
                text("""
                    UPDATE PROJECT_TABLE
                    SET project_code = :project_code
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "project_code": project_code,
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

            connection.execute(
                text("""
                    INSERT INTO PROJECT_CLASSES (project_id, class_name)
                    VALUES (:project_id, :class_name)
                """),
                {"project_id": project_id, "class_name": class_name},
            )

            connection.execute(
                text("""
                    INSERT INTO DATASET_TABLE (
                        dataset_code,
                        user_id,
                        project_id,
                        dataset_name,
                        upload_type,
                        storage_path,
                        original_filename,
                        file_count,
                        storage_bytes,
                        status
                    )
                    VALUES (
                        :dataset_code,
                        :user_id,
                        :project_id,
                        :dataset_name,
                        :upload_type,
                        'pending',
                        :original_filename,
                        0,
                        0,
                        'validating'
                    )
                """),
                {
                    "dataset_code": dataset_code,
                    "user_id": user_id,
                    "project_id": project_id,
                    "dataset_name": project_name,
                    "upload_type": upload_type,
                    "original_filename": files[0].filename,
                },
            )

            connection.execute(
                text("""
                    UPDATE PROJECT_TABLE
                    SET dataset_upload_type = :upload_type,
                        dataset_original_filename = :original_filename,
                        dataset_file_count = 0,
                        dataset_storage_bytes = 0,
                        dataset_status = 'validating'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "upload_type": upload_type,
                    "original_filename": files[0].filename,
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

        
        drive_folder_id, drive_folder_name = create_project_drive_folder(
            user_id,
            username,
            project_id,
            project_name,
            class_name,
        )

        service = get_drive_service()

        images_folder_id, labels_folder_id = create_project_dataset_folders(
            service,
            drive_folder_id,
        )

        uploaded_drive_ids: list[str] = []

        for relative_name, content in prepared:
            path = PurePosixPath(relative_name)
            parent_id = images_folder_id

            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(
                    service,
                    folder_part,
                    parent_id,
                )

            drive_file_id = upload_bytes(
                service,
                path.name,
                content,
                parent_id,
            )

            uploaded_drive_ids.append(drive_file_id)


        storage_path = f"Google Drive folder ID: {drive_folder_id}"

        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE DATASET_TABLE
                    SET storage_path = :storage_path,
                        file_count = :file_count,
                        storage_bytes = :storage_bytes,
                        status = 'ready'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "storage_path": storage_path,
                    "file_count": len(prepared),
                    "storage_bytes": stored_bytes,
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

            connection.execute(
                text("""
                    UPDATE PROJECT_TABLE
                    SET dataset_storage_path = :storage_path,
                        dataset_original_filename = :original_filename,
                        dataset_file_count = :file_count,
                        dataset_storage_bytes = :storage_bytes,
                        dataset_status = 'ready',
                        status = 'ready_for_annotation'
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "storage_path": storage_path,
                    "original_filename": files[0].filename,
                    "file_count": len(prepared),
                    "storage_bytes": stored_bytes,
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

        return {
            "project_id": project_id,
            "project_code": project_code,
            "dataset_code": dataset_code,
            "dataset_folder_id": drive_folder_id,
            "dataset_folder_name": drive_folder_name,
            "file_count": len(prepared),
            "status": "ready_for_annotation",
        }

    except IntegrityError as exc:
        if project_id is not None:
            mark_dataset_failed(project_id, user_id)
        logger.exception("Project uniqueness or integrity error")
        raise HTTPException(
            status_code=409,
            detail="A project or dataset identifier conflicts with an existing record.",
        ) from exc

    except HTTPException:
        if project_id is not None:
            mark_dataset_failed(project_id, user_id)
        raise

    except Exception as exc:
        if project_id is not None:
            mark_dataset_failed(project_id, user_id)
        logger.exception("Project creation or Google Drive upload failed")
        raise HTTPException(
            status_code=500,
            detail="Project upload failed. Check the backend terminal for the detailed error.",
        ) from exc


@router.get("/")
def list_projects(
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    with engine.connect() as connection:
        rows = connection.execute(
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
                    d.file_count,
                    d.storage_bytes,
                    d.status AS dataset_table_status
                FROM PROJECT_TABLE p
                LEFT JOIN DATASET_TABLE d
                    ON d.project_id = p.project_id
                WHERE p.user_id = :user_id
                ORDER BY p.created_at DESC
            """),
            {"user_id": user_id},
        ).mappings().all()

    projects = []
    for row in rows:
        item = dict(row)
        if item.get("created_at"):
            item["created_at"] = item["created_at"].isoformat()
        projects.append(item)

    return {"projects": projects}


@router.post("/{project_id}/replace-dataset")
async def replace_project_dataset(
    project_id: int,
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")

    if not files or len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Choose between 1 and {MAX_FILES} files.",
        )

    if upload_type == "zip" and len(files) != 1:
        raise HTTPException(
            status_code=400,
            detail="Choose exactly one ZIP archive.",
        )

    if upload_type == "single_file" and len(files) != 1:
        raise HTTPException(
            status_code=400,
            detail="Choose exactly one image.",
        )

    raw_files: list[tuple[str, bytes]] = []
    total_bytes = 0

    for uploaded in files:
        content = await uploaded.read()
        await uploaded.close()
        total_bytes += len(content)

        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Upload exceeds the 500 MB limit.",
            )

        raw_files.append((uploaded.filename or "", content))

    prepared = prepare_uploaded_files(upload_type, raw_files)
    stored_bytes = sum(len(content) for _, content in prepared)

    # Verify ownership and get the current dataset folder.
    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT project_id, project_name, dataset_storage_path
                FROM PROJECT_TABLE
                WHERE project_id = :project_id AND user_id = :user_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()

        dataset = connection.execute(
            text("""
                SELECT dataset_id
                FROM DATASET_TABLE
                WHERE project_id = :project_id AND user_id = :user_id
                ORDER BY dataset_id DESC
                LIMIT 1
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()

    if not project or not dataset:
        raise HTTPException(status_code=404, detail="Project not found.")

    prefix = "Google Drive folder ID: "
    old_path = project["dataset_storage_path"] or ""

    if not old_path.startswith(prefix):
        raise HTTPException(
            status_code=409,
            detail="This project has no recognized Google Drive dataset folder.",
        )

    old_folder_id = old_path[len(prefix):].strip()
    if not old_folder_id:
        raise HTTPException(
            status_code=409,
            detail="The current dataset folder ID is missing.",
        )

    service = get_drive_service()
    temp_images_folder_id = None
    backup_images_folder_id = None
    root_folder_id = None

    try:
        # The database path always identifies the permanent project root.
        root_folder_id = get_dataset_project_root(service, old_folder_id)

        images_folder_id, labels_folder_id = create_project_dataset_folders(
            service,
            root_folder_id,
        )

        # Upload the replacement to a separate staging folder first.
        # The currently active images folder remains untouched during upload.
        temp_images_folder_id = create_unique_drive_folder(
            service,
            f"images_staging_{uuid.uuid4().hex}",
            root_folder_id,
        )

        for relative_name, content in prepared:
            path = PurePosixPath(relative_name)
            parent_id = temp_images_folder_id

            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(
                    service,
                    folder_part,
                    parent_id,
                )

            upload_bytes(
                service,
                path.name,
                content,
                parent_id,
            )

        # Upload completed. Rename the old folder as a backup, then promote
        # the staging folder to the canonical "images" name.
        backup_images_folder_id = images_folder_id
        backup_name = f"images_backup_{uuid.uuid4().hex}"

        service.files().update(
            fileId=backup_images_folder_id,
            body={"name": backup_name},
            fields="id,name",
        ).execute()

        try:
            service.files().update(
                fileId=temp_images_folder_id,
                body={"name": "images"},
                fields="id,name",
            ).execute()
        except Exception:
            # Restore the old folder name if promotion fails.
            service.files().update(
                fileId=backup_images_folder_id,
                body={"name": "images"},
                fields="id,name",
            ).execute()
            raise

        new_storage_path = f"Google Drive folder ID: {root_folder_id}"

        try:
            # Switch the database only after the replacement folder is ready.
            with engine.begin() as connection:
                connection.execute(
                    text("""
                        UPDATE DATASET_TABLE
                        SET storage_path = :storage_path,
                            original_filename = :original_filename,
                            upload_type = :upload_type,
                            file_count = :file_count,
                            storage_bytes = :storage_bytes,
                            status = 'ready'
                        WHERE dataset_id = :dataset_id
                          AND project_id = :project_id
                          AND user_id = :user_id
                    """),
                    {
                        "storage_path": new_storage_path,
                        "original_filename": files[0].filename,
                        "upload_type": upload_type,
                        "file_count": len(prepared),
                        "storage_bytes": stored_bytes,
                        "dataset_id": dataset["dataset_id"],
                        "project_id": project_id,
                        "user_id": user_id,
                    },
                )

                connection.execute(
                    text("""
                        UPDATE PROJECT_TABLE
                        SET dataset_storage_path = :storage_path,
                            dataset_upload_type = :upload_type,
                            dataset_original_filename = :original_filename,
                            dataset_file_count = :file_count,
                            dataset_storage_bytes = :storage_bytes,
                            dataset_status = 'ready',
                            status = 'ready_for_annotation'
                        WHERE project_id = :project_id
                          AND user_id = :user_id
                    """),
                    {
                        "storage_path": new_storage_path,
                        "upload_type": upload_type,
                        "original_filename": files[0].filename,
                        "file_count": len(prepared),
                        "storage_bytes": stored_bytes,
                        "project_id": project_id,
                        "user_id": user_id,
                    },
                )
        except Exception:
            # Database switch failed: restore the previous Drive folder.
            try:
                service.files().update(
                    fileId=temp_images_folder_id,
                    body={"name": f"images_staging_{uuid.uuid4().hex}"},
                    fields="id,name",
                ).execute()
                service.files().update(
                    fileId=backup_images_folder_id,
                    body={"name": "images"},
                    fields="id,name",
                ).execute()
            except Exception:
                logger.exception(
                    "Could not roll back Drive folder swap for project %s",
                    project_id,
                )
            raise

    except Exception as exc:
        # Do not delete the active/backup images folder here. Only remove
        # the staging folder if it is still a staging folder.
        if temp_images_folder_id:
            try:
                metadata = get_drive_item(service, temp_images_folder_id)
                if metadata.get("name", "").startswith("images_staging_"):
                    trash_drive_folder_recursive(service, temp_images_folder_id)
            except Exception:
                logger.exception(
                    "Could not clean up staging images folder %s",
                    temp_images_folder_id,
                )

        if isinstance(exc, HTTPException):
            raise

        logger.exception("Dataset replacement failed for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail=(
                "Dataset replacement failed. The previous dataset should "
                "remain available; check the backend logs before retrying."
            ),
        ) from exc

    # Database now points to the new images folder. Old images and labels
    # can be cleaned up without risking the active dataset.
    cleanup_warning = False
    try:
        if backup_images_folder_id:
            trash_drive_folder_recursive(service, backup_images_folder_id)
        trash_drive_folder_contents(service, labels_folder_id)
    except Exception:
        cleanup_warning = True
        logger.exception(
            "New dataset is active, but old image/label cleanup failed for project %s",
            project_id,
        )


    return {
        "message": ("Dataset replaced successfully." if not cleanup_warning else "Dataset replaced successfully, but old files could not all be cleaned up."),
        "project_id": project_id,
        "file_count": len(prepared),
        "status": "ready_for_annotation",
        "cleanup_warning": cleanup_warning,
    }


@router.post("/{project_id}/add-on")
async def add_to_project_dataset(
    project_id: int,
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
    current_user: dict = Depends(get_authenticated_user),
):
    """Append images to the current dataset without deleting existing labels."""
    user_id = int(current_user["user_id"])

    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Choose between 1 and {MAX_FILES} files.",
        )
    if upload_type == "zip" and len(files) != 1:
        raise HTTPException(status_code=400, detail="Choose exactly one ZIP archive.")
    if upload_type == "single_file" and len(files) != 1:
        raise HTTPException(status_code=400, detail="Choose exactly one image.")

    raw_files: list[tuple[str, bytes]] = []
    total_bytes = 0
    for uploaded in files:
        content = await uploaded.read()
        await uploaded.close()
        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds the 500 MB limit.")
        raw_files.append((uploaded.filename or "", content))

    prepared = prepare_uploaded_files(upload_type, raw_files)

    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT project_id, dataset_storage_path
                FROM PROJECT_TABLE
                WHERE project_id = :project_id AND user_id = :user_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()
        dataset = connection.execute(
            text("""
                SELECT dataset_id, file_count, storage_bytes
                FROM DATASET_TABLE
                WHERE project_id = :project_id AND user_id = :user_id
                ORDER BY dataset_id DESC
                LIMIT 1
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()

    if not project or not dataset:
        raise HTTPException(status_code=404, detail="Project or dataset not found.")

    prefix = "Google Drive folder ID: "
    storage_path = project["dataset_storage_path"] or ""
    if not storage_path.startswith(prefix):
        raise HTTPException(
            status_code=409,
            detail="Project has no recognized Google Drive dataset folder.",
        )

    stored_folder_id = storage_path[len(prefix):].strip()
    if not stored_folder_id:
        raise HTTPException(status_code=409, detail="Google Drive folder ID is missing.")

    service = get_drive_service()
    uploaded_drive_ids: list[str] = []
    added_count = 0
    skipped_count = 0
    added_bytes = 0

    try:
        root_folder_id = get_dataset_project_root(service, stored_folder_id)
        images_folder_id, _labels_folder_id = create_project_dataset_folders(
            service, root_folder_id
        )

        for relative_name, content in prepared:
            path = PurePosixPath(relative_name)
            parent_id = images_folder_id
            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(service, folder_part, parent_id)

            escaped_name = path.name.replace("\\", "\\\\").replace("'", "\\'")
            existing = service.files().list(
                q=(
                    f"name = '{escaped_name}' and '{parent_id}' in parents "
                    "and trashed = false"
                ),
                spaces="drive",
                pageSize=10,
                fields="files(id,name)",
            ).execute()
            if existing.get("files"):
                skipped_count += 1
                continue

            drive_file_id = upload_bytes(service, path.name, content, parent_id)
            if not drive_file_id:
                raise RuntimeError(f"Google Drive did not return an ID for {path.name}")
            uploaded_drive_ids.append(drive_file_id)
            added_count += 1
            added_bytes += len(content)

        if added_count == 0:
            return {
                "message": "No new images were added. Existing filenames were skipped.",
                "project_id": project_id,
                "added_count": 0,
                "skipped_count": skipped_count,
                "file_count": int(dataset["file_count"] or 0),
                "status": "ready",
            }

        new_file_count = int(dataset["file_count"] or 0) + added_count
        new_storage_bytes = int(dataset["storage_bytes"] or 0) + added_bytes

        with engine.begin() as connection:
            connection.execute(
                text("""
                    UPDATE DATASET_TABLE
                    SET file_count = :file_count,
                        storage_bytes = :storage_bytes,
                        status = 'ready'
                    WHERE dataset_id = :dataset_id
                      AND project_id = :project_id
                      AND user_id = :user_id
                """),
                {
                    "file_count": new_file_count,
                    "storage_bytes": new_storage_bytes,
                    "dataset_id": dataset["dataset_id"],
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )
            connection.execute(
                text("""
                    UPDATE PROJECT_TABLE
                    SET dataset_file_count = :file_count,
                        dataset_storage_bytes = :storage_bytes,
                        dataset_status = 'ready'
                    WHERE project_id = :project_id AND user_id = :user_id
                """),
                {
                    "file_count": new_file_count,
                    "storage_bytes": new_storage_bytes,
                    "project_id": project_id,
                    "user_id": user_id,
                },
            )

        return {
            "message": (
                f"{added_count} new image(s) added successfully. "
                f"{skipped_count} duplicate file(s) skipped."
            ),
            "project_id": project_id,
            "added_count": added_count,
            "skipped_count": skipped_count,
            "file_count": new_file_count,
            "storage_bytes": new_storage_bytes,
            "status": "ready",
        }

    except HTTPException:
        raise
    except Exception as exc:
        for drive_file_id in uploaded_drive_ids:
            try:
                service.files().update(
                    fileId=drive_file_id,
                    body={"trashed": True},
                    fields="id,trashed",
                ).execute()
            except Exception:
                logger.exception(
                    "Could not clean up partially added image %s", drive_file_id
                )
        logger.exception("Adding images failed for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail="Could not add images to the dataset. Check backend logs.",
        ) from exc


@router.delete("/{project_id}")
def delete_project(
    project_id: int,
    current_user: dict = Depends(get_authenticated_user),
):
    user_id = int(current_user["user_id"])

    # Verify ownership and retrieve the Drive folder.
    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT project_id, dataset_storage_path
                FROM PROJECT_TABLE
                WHERE project_id = :project_id
                  AND user_id = :user_id
            """),
            {"project_id": project_id, "user_id": user_id},
        ).mappings().first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")

    prefix = "Google Drive folder ID: "
    storage_path = project["dataset_storage_path"] or ""

    # Clean up Google Drive first. If this fails, preserve MySQL records.
    if storage_path.startswith(prefix):
        dataset_folder_id = storage_path[len(prefix):].strip()

        if dataset_folder_id:
            try:
                service = get_drive_service()

                root_folder_id = get_dataset_project_root(
                    service,
                    dataset_folder_id,
                )

                trash_drive_folder_recursive(service, root_folder_id)

            except Exception as exc:
                logger.exception(
                    "Google Drive cleanup failed for project %s",
                    project_id,
                )
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Google Drive cleanup failed. Project records "
                        "were not deleted. Check the backend logs."
                    ),
                ) from exc

    # Delete related database records in one transaction.
    try:
        with engine.begin() as connection:
            connection.execute(
                text("""
                    DELETE FROM PROJECT_CLASSES
                    WHERE project_id = :project_id
                """),
                {"project_id": project_id},
            )

            connection.execute(
                text("""
                    DELETE FROM DATASET_TABLE
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {"project_id": project_id, "user_id": user_id},
            )

            connection.execute(
                text("""
                    DELETE FROM PROJECT_TABLE
                    WHERE project_id = :project_id
                      AND user_id = :user_id
                """),
                {"project_id": project_id, "user_id": user_id},
            )

    except Exception as exc:
        logger.exception("Database deletion failed for project %s", project_id)
        raise HTTPException(
            status_code=500,
            detail=(
                "Google Drive cleanup may have completed, but database "
                "deletion failed. Check the database and Google Drive."
            ),
        ) from exc

    return {
        "message": "Project deleted successfully.",
        "project_id": project_id,
        "drive_cleanup_warning": False,
    }


def _get_user_asset_records(user_id: int) -> list[dict]:
    """Collect images only from this user's ready projects."""

    with engine.connect() as connection:
        rows = connection.execute(
            text("""
                SELECT project_id, project_name, dataset_storage_path
                FROM PROJECT_TABLE
                WHERE user_id = :user_id
                  AND dataset_status = 'ready'
                  AND dataset_storage_path LIKE 'Google Drive folder ID: %'
            """),
            {"user_id": user_id},
        ).mappings().all()

        hidden_rows = connection.execute(
            text("""
                SELECT drive_file_id
                FROM ASSET_LIBRARY_HIDDEN
                WHERE user_id = :user_id
            """),
            {"user_id": user_id},
        ).mappings().all()

    hidden_ids = {row["drive_file_id"] for row in hidden_rows}
    records: list[dict] = []

    for row in rows:
        prefix = "Google Drive folder ID: "
        storage_path = row["dataset_storage_path"] or ""

        if not storage_path.startswith(prefix):
            continue

        folder_id = storage_path[len(prefix):].strip()

        if not folder_id:
            continue

        for image in list_drive_images(folder_id):
            if image["drive_file_id"] in hidden_ids:
                continue

            records.append({
                **image,
                "project_id": row["project_id"],
                "project_name": row["project_name"],
            })

    return records


@router.get("/assets/{drive_file_id}/preview")
def preview_asset(
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    """Stream an image only if it belongs to the user's visible library."""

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
                detail="Image not found in your Asset Library.",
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
        logger.exception("Could not preview Asset Library image")

        raise HTTPException(
            status_code=500,
            detail="Could not load this image preview.",
        ) from exc


@router.delete("/assets/{drive_file_id}")
def hide_asset_from_library(
    drive_file_id: str,
    current_user: dict = Depends(get_authenticated_user),
):
    """Hide an image in this user's library without deleting it from Drive."""

    user_id = int(current_user["user_id"])

    try:
        images = _get_user_asset_records(user_id)

        asset_exists = any(
            item["drive_file_id"] == drive_file_id
            for item in images
        )

        if not asset_exists:
            raise HTTPException(
                status_code=404,
                detail="Image not found in your Asset Library.",
            )

        with engine.begin() as connection:
            connection.execute(
                text("""
                    INSERT IGNORE INTO ASSET_LIBRARY_HIDDEN
                        (user_id, drive_file_id)
                    VALUES (:user_id, :drive_file_id)
                """),
                {
                    "user_id": user_id,
                    "drive_file_id": drive_file_id,
                },
            )

        return {
            "message": (
                "Image removed from Asset Library. "
                "The original remains in Google Drive."
            ),
            "drive_file_id": drive_file_id,
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Could not hide Asset Library image")

        raise HTTPException(
            status_code=500,
            detail="Could not remove the image from Asset Library.",
        ) from exc


@router.get("/assets")
def list_asset_library(
    current_user: dict = Depends(get_authenticated_user),
):
    """Return visible images for the logged-in user's projects."""

    user_id = int(current_user["user_id"])

    try:
        images = _get_user_asset_records(user_id)

        return {
            "images": images,
            "total": len(images),
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception("Could not load Asset Library")

        raise HTTPException(
            status_code=500,
            detail="Could not load the Asset Library.",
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