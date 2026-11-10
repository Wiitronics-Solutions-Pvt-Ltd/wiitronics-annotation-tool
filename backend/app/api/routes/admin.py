import io
import logging
import re
import uuid
import zipfile
import hashlib
import os
import secrets
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import Annotated
from sqlalchemy import bindparam
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from pydantic import BaseModel, Field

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

from sqlalchemy import text, bindparam
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from app.api.routes.auth import get_authenticated_user
from app.db.session import engine
from fastapi import APIRouter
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



ADMIN_COOKIE = "wiitronics_admin_session"
ADMIN_SESSION_DAYS = 7
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"
admin_password_hasher = PasswordHasher()


class AdminLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def require_admin(request: Request) -> dict:
    """Validate the admin's HTTP-only session cookie."""
    token = request.cookies.get(ADMIN_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Admin login required")

    try:
        with engine.connect() as connection:
            admin = connection.execute(
                text("""
                    SELECT a.admin_id, a.username, a.email
                    FROM ADMIN_SESSIONS s
                    JOIN ADMIN_TABLE a ON a.admin_id = s.admin_id
                    WHERE s.session_id_hash = :token_hash
                      AND s.expires_at > UTC_TIMESTAMP(6)
                      AND s.revoked_at IS NULL
                      AND a.is_active = TRUE
                """),
                {"token_hash": token_hash(token)},
            ).mappings().first()
    except SQLAlchemyError as exc:
        logger.exception("Admin session validation failed")
        raise HTTPException(
            status_code=503,
            detail="Admin authentication service unavailable",
        ) from exc

    if not admin:
        raise HTTPException(
            status_code=401,
            detail="Admin session invalid or expired",
        )

    return dict(admin)


@admin_router.post("/auth/login")
def admin_login(data: AdminLoginRequest, response: Response):
    username = data.username.strip()

    try:
        with engine.begin() as connection:
            admin = connection.execute(
                text("""
                    SELECT admin_id, username, email, password_hash, is_active
                    FROM ADMIN_TABLE
                    WHERE username = :username
                    LIMIT 1
                """),
                {"username": username},
            ).mappings().first()

            if not admin or not admin["is_active"]:
                raise HTTPException(
                    status_code=401,
                    detail="Invalid username or password",
                )

            try:
                admin_password_hasher.verify(
                    admin["password_hash"], data.password
                )
            except (VerifyMismatchError, VerificationError, InvalidHashError):
                raise HTTPException(
                    status_code=401,
                    detail="Invalid username or password",
                )

            session_token = secrets.token_urlsafe(32)
            expires_at = datetime.utcnow() + timedelta(days=ADMIN_SESSION_DAYS)

            connection.execute(
                text("""
                    UPDATE ADMIN_SESSIONS
                    SET revoked_at = UTC_TIMESTAMP(6)
                    WHERE admin_id = :admin_id
                      AND revoked_at IS NULL
                """),
                {"admin_id": admin["admin_id"]},
            )

            connection.execute(
                text("""
                    INSERT INTO ADMIN_SESSIONS
                        (session_id_hash, admin_id, expires_at)
                    VALUES (:session_hash, :admin_id, :expires_at)
                """),
                {
                    "session_hash": token_hash(session_token),
                    "admin_id": admin["admin_id"],
                    "expires_at": expires_at,
                },
            )

            connection.execute(
                text("""
                    UPDATE ADMIN_TABLE
                    SET last_login = UTC_TIMESTAMP(6)
                    WHERE admin_id = :admin_id
                """),
                {"admin_id": admin["admin_id"]},
            )

        response.set_cookie(
            key=ADMIN_COOKIE,
            value=session_token,
            httponly=True,
            secure=COOKIE_SECURE,
            samesite="lax",
            max_age=ADMIN_SESSION_DAYS * 24 * 60 * 60,
            path="/",
        )

        return {
            "message": "Admin login successful",
            "admin": {
                "admin_id": admin["admin_id"],
                "username": admin["username"],
                "email": admin["email"],
            },
        }

    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("Admin login database error")
        raise HTTPException(
            status_code=503,
            detail="Admin authentication service unavailable",
        ) from exc


@admin_router.get("/auth/me")
def admin_me(request: Request):
    return {"admin": require_admin(request)}


@admin_router.post("/auth/logout")
def admin_logout(request: Request, response: Response):
    token = request.cookies.get(ADMIN_COOKIE)

    if token:
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("""
                        UPDATE ADMIN_SESSIONS
                        SET revoked_at = UTC_TIMESTAMP(6)
                        WHERE session_id_hash = :session_hash
                          AND revoked_at IS NULL
                    """),
                    {"session_hash": token_hash(token)},
                )
        except SQLAlchemyError as exc:
            logger.exception("Admin logout failed")
            raise HTTPException(
                status_code=503,
                detail="Could not end admin session",
            ) from exc

    response.delete_cookie(
        key=ADMIN_COOKIE,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
    )
    return {"message": "Admin logged out successfully"}


@admin_router.get("/users")
def admin_list_users(request: Request):
    require_admin(request)

    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text("""
                    SELECT
                        u.user_id,
                        u.username,
                        u.email,
                        u.created_at,
                        u.last_login,
                        u.is_active,
                        CASE WHEN EXISTS (
                            SELECT 1
                            FROM USER_SESSIONS s
                            WHERE s.user_id = u.user_id
                              AND s.expires_at > UTC_TIMESTAMP(6)
                              AND s.revoked_at IS NULL
                        ) THEN TRUE ELSE FALSE END AS active
                    FROM USER_TABLE u
                    ORDER BY u.created_at DESC
                """)
            ).mappings().all()

        users = []
        for row in rows:
            user = dict(row)
            if user.get("created_at"):
                user["created_at"] = user["created_at"].isoformat()
            if user.get("last_login"):
                user["last_login"] = user["last_login"].isoformat()
            user["is_active"] = bool(user["is_active"])
            user["active"] = bool(user["active"])
            users.append(user)

        return {"users": users, "total": len(users)}

    except SQLAlchemyError as exc:
        logger.exception("Could not retrieve users for admin dashboard")
        raise HTTPException(
            status_code=503,
            detail="Could not load registered users",
        ) from exc

@admin_router.get("/users/{user_id}/projects")
def admin_get_user_projects(user_id: int, request: Request):
    require_admin(request)

    try:
        with engine.connect() as connection:

            user = connection.execute(
                text("""
                    SELECT user_id
                    FROM USER_TABLE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            ).mappings().first()

            if not user:
                raise HTTPException(
                    status_code=404,
                    detail="User not found."
                )

            rows = connection.execute(
                text("""
                    SELECT
                        p.admin_project_id AS project_id,
                        p.project_code,
                        p.project_name,
                        p.project_type,
                        p.class_type,
                        p.created_at,
                        p.status,

                        d.admin_dataset_id AS dataset_id,
                        d.dataset_code,
                        d.dataset_name,
                        d.upload_type AS dataset_upload_type,
                        d.original_filename AS dataset_original_filename,
                        d.file_count,
                        d.storage_bytes,
                        d.status AS dataset_table_status,

                        CASE
                            WHEN d.status = 'ready' THEN 'ready'
                            ELSE d.status
                        END AS dataset_status

                    FROM ADMIN_PROJECT_ASSIGNMENT_TABLE a

                    INNER JOIN ADMIN_PROJECT_TABLE p
                        ON p.admin_project_id = a.admin_project_id

                    LEFT JOIN ADMIN_DATASET_TABLE d
                        ON d.admin_project_id = p.admin_project_id

                    WHERE a.user_id = :user_id

                    GROUP BY
                        p.admin_project_id,
                        p.project_code,
                        p.project_name,
                        p.project_type,
                        p.class_type,
                        p.created_at,
                        p.status,
                        d.admin_dataset_id,
                        d.dataset_code,
                        d.dataset_name,
                        d.upload_type,
                        d.original_filename,
                        d.file_count,
                        d.storage_bytes,
                        d.status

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

        return {
            "user_id": user_id,
            "projects": projects,
            "total": len(projects),
        }

    except HTTPException:
        raise

    except Exception as exc:
        logger.exception(
            "Could not load admin-assigned projects for user %s",
            user_id
        )

        raise HTTPException(
            status_code=500,
            detail="Could not load this user's assigned projects."
        ) from exc
    
@admin_router.get("/stats")
def admin_stats(request: Request):
    require_admin(request)

    try:
        with engine.connect() as connection:
            stats = connection.execute(
                text("""
                    SELECT
                        COUNT(*) AS total_users,
                        COALESCE(SUM(
                            CASE WHEN is_active = TRUE THEN 1 ELSE 0 END
                        ), 0) AS enabled_users,
                        (
                            SELECT COUNT(DISTINCT s.user_id)
                            FROM USER_SESSIONS s
                            JOIN USER_TABLE u ON u.user_id = s.user_id
                            WHERE s.expires_at > UTC_TIMESTAMP(6)
                              AND s.revoked_at IS NULL
                              AND u.is_active = TRUE
                        ) AS active_users
                    FROM USER_TABLE
                """)
            ).mappings().first()

        return {
            "total_users": int(stats["total_users"] or 0),
            "enabled_users": int(stats["enabled_users"] or 0),
            "active_users": int(stats["active_users"] or 0),
        }

    except SQLAlchemyError as exc:
        logger.exception("Could not retrieve admin dashboard statistics")
        raise HTTPException(
            status_code=503,
            detail="Could not load admin statistics",
        ) from exc


@admin_router.delete("/users/{user_id}")
def admin_disable_user(user_id: int, request: Request):
    """
    Disable the account and revoke its sessions.
    This is deliberately a soft-delete: project and annotation data remain.
    """
    require_admin(request)

    try:
        with engine.begin() as connection:
            user = connection.execute(
                text("""
                    SELECT user_id, username
                    FROM USER_TABLE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            ).mappings().first()

            if not user:
                raise HTTPException(status_code=404, detail="User not found")

            connection.execute(
                text("""
                    UPDATE USER_TABLE
                    SET is_active = FALSE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            )

            connection.execute(
                text("""
                    UPDATE USER_SESSIONS
                    SET revoked_at = UTC_TIMESTAMP(6)
                    WHERE user_id = :user_id
                      AND revoked_at IS NULL
                """),
                {"user_id": user_id},
            )

        return {
            "message": "User account disabled successfully",
            "user_id": user_id,
            "username": user["username"],
        }

    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("Could not disable user %s", user_id)
        raise HTTPException(
            status_code=503,
            detail="Could not disable this user",
        ) from exc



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


def sync_admin_project_images(
    connection,
    project_id: int,
    dataset_id: int,
    images: list[dict],
    replace: bool = False,
):
    """
    Synchronize Google Drive images into ADMIN_PROJECT_IMAGE_TABLE.
    """

    if replace:
       
        connection.execute(text("""
            DELETE FROM ADMIN_PROJECT_ASSIGNMENT_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id})

        connection.execute(text("""
            DELETE FROM ADMIN_ANNOTATION_SESSION_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id})

        connection.execute(text("""
            DELETE FROM ADMIN_PROJECT_IMAGE_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id})

    existing = connection.execute(text("""
        SELECT drive_file_id
        FROM ADMIN_PROJECT_IMAGE_TABLE
        WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).all()

    existing_ids = {str(row[0]) for row in existing}

    last_sequence = connection.execute(text("""
        SELECT COALESCE(MAX(sequence_no), 0)
        FROM ADMIN_PROJECT_IMAGE_TABLE
        WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).scalar() or 0

    next_sequence = int(last_sequence) + 1

    ordered_images = sorted(
        images,
        key=lambda item: (
            str(item.get("filename", "")).casefold(),
            str(item.get("drive_file_id", ""))
        )
    )

    inserted = 0

    for image in ordered_images:
        drive_file_id = str(image["drive_file_id"])
        filename = str(image["filename"])

        if drive_file_id in existing_ids:
            continue

        if len(filename) > 255:
            raise HTTPException(
                status_code=400,
                detail=f"Image filename exceeds 255 characters: {filename}"
            )

        connection.execute(text("""
            INSERT INTO ADMIN_PROJECT_IMAGE_TABLE (
                admin_project_id,
                admin_dataset_id,
                drive_file_id,
                filename,
                sequence_no
            )
            VALUES (
                :project_id,
                :dataset_id,
                :drive_file_id,
                :filename,
                :sequence_no
            )
        """), {
            "project_id": project_id,
            "dataset_id": dataset_id,
            "drive_file_id": drive_file_id,
            "filename": filename,
            "sequence_no": next_sequence,
        })

        existing_ids.add(drive_file_id)
        next_sequence += 1
        inserted += 1

    actual_count = connection.execute(text("""
        SELECT COUNT(*)
        FROM ADMIN_PROJECT_IMAGE_TABLE
        WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).scalar() or 0

    return int(actual_count), inserted

@admin_router.post("/projects/")
async def admin_create_project_with_dataset(
    request: Request,
    project_name: Annotated[str, Form(min_length=1, max_length=150)],
    project_type: Annotated[str, Form()],
    class_name: Annotated[str, Form()],
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
):
    from app.api.routes.admin import require_admin

    admin = require_admin(request)
    admin_id = int(admin["admin_id"])
    project_name = project_name.strip()
    class_name = class_name.strip().lower()

    if not project_name:
        raise HTTPException(status_code=400, detail="Project name cannot be blank.")
    if project_type not in ALLOWED_PROJECT_TYPES:
        raise HTTPException(status_code=400, detail="Invalid project type.")
    if class_name not in CLASS_NAMES:
        raise HTTPException(status_code=400, detail="Invalid annotation class.")
    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Choose between 1 and {MAX_FILES} files.")
    if upload_type in {"zip", "single_file"} and len(files) != 1:
        raise HTTPException(status_code=400, detail="Choose exactly one file.")

    raw_files = []
    total_bytes = 0
    for uploaded in files:
        content = await uploaded.read()
        await uploaded.close()
        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds the 500 MB limit.")
        raw_files.append((uploaded.filename or "", content))

    prepared = prepare_uploaded_files(upload_type, raw_files)
    stored_bytes = sum(len(content) for _, content in prepared)
    project_id = None
    dataset_code = None

    try:
        with engine.begin() as connection:
            result = connection.execute(text("""
                INSERT INTO ADMIN_PROJECT_TABLE
                    (project_code, created_by_admin_id, project_name,
                     project_type, class_type, total_images, status)
                VALUES (:code, :admin_id, :name, :type, :class_name, 0, 'created')
            """), {
                "code": f"TEMP_{uuid.uuid4().hex}",
                "admin_id": admin_id,
                "name": project_name,
                "type": project_type,
                "class_name": class_name,
            })
            project_id = int(result.lastrowid)
            project_code = f"AP{project_id}"
            dataset_code = f"{project_code}_DS1"
            connection.execute(text("""
                UPDATE ADMIN_PROJECT_TABLE
                SET project_code = :code
                WHERE admin_project_id = :project_id
            """), {"code": project_code, "project_id": project_id})

        service = get_drive_service()
        project_folder_id, project_folder_name = create_admin_project_drive_folder(
    project_id,
    project_name,
    class_name,
)
        images_folder_id, _labels_folder_id = create_project_dataset_folders(service, project_folder_id)

        for relative_name, content in prepared:
            path = PurePosixPath(relative_name)
            parent_id = images_folder_id
            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(service, folder_part, parent_id)
            upload_bytes(service, path.name, content, parent_id)

        storage_path = f"Google Drive folder ID: {project_folder_id}"
        with engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO ADMIN_DATASET_TABLE
                    (admin_project_id, dataset_code, dataset_name, upload_type,
                     storage_path, original_filename, file_count, storage_bytes, status)
                VALUES (:project_id, :dataset_code, :dataset_name, :upload_type,
                        :storage_path, :original_filename, :file_count, :storage_bytes, 'ready')
            """), {
                "project_id": project_id,
                "dataset_code": dataset_code,
                "dataset_name": project_name,
                "upload_type": upload_type,
                "storage_path": storage_path,
                "original_filename": files[0].filename,
                "file_count": len(prepared),
                "storage_bytes": stored_bytes,
            })
            connection.execute(text("""
                UPDATE ADMIN_PROJECT_TABLE
                SET total_images = :count, storage_path = :storage_path,
                    status = 'ready_for_annotation'
                WHERE admin_project_id = :project_id
            """), {
                "count": len(prepared), "storage_path": storage_path,
                "project_id": project_id,
            })

        return {
            "project_id": project_id,
            "project_code": project_code,
            "dataset_code": dataset_code,
            "dataset_folder_id": project_folder_id,
            "dataset_folder_name": project_folder_name,
            "file_count": len(prepared),
            "status": "ready_for_annotation",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Admin project creation/upload failed")
        if project_id is not None:
            try:
                with engine.begin() as connection:
                    connection.execute(text("""
                        UPDATE ADMIN_PROJECT_TABLE SET status = 'created'
                        WHERE admin_project_id = :project_id
                    """), {"project_id": project_id})
            except Exception:
                logger.exception("Could not update failed admin project status")
        raise HTTPException(status_code=500, detail="Admin project upload failed. Check backend logs.") from exc


@admin_router.get("/projects/")
def admin_list_projects(request: Request):
    from app.api.routes.admin import require_admin
    require_admin(request)
    with engine.connect() as connection:
        rows = connection.execute(text("""
            SELECT p.admin_project_id AS project_id, p.project_code,
                   p.project_name, p.project_type, p.class_type,
                   p.created_at, p.status,
                   d.admin_dataset_id AS dataset_id, d.dataset_code,
                   d.dataset_name, d.upload_type AS dataset_upload_type,
                   d.storage_path AS dataset_storage_path,
                   d.original_filename AS dataset_original_filename,
                   d.file_count, d.storage_bytes,
                   d.status AS dataset_table_status,
                   CASE WHEN d.status = 'ready' THEN 'ready' ELSE d.status END AS dataset_status
            FROM ADMIN_PROJECT_TABLE p
            LEFT JOIN ADMIN_DATASET_TABLE d ON d.admin_project_id = p.admin_project_id
            ORDER BY p.created_at DESC
        """)).mappings().all()
    result = []
    for row in rows:
        item = dict(row)
        if item.get("created_at"):
            item["created_at"] = item["created_at"].isoformat()
        result.append(item)
    return {"projects": result}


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


@admin_router.post("/projects/{project_id}/replace-dataset")
async def admin_replace_dataset(
    project_id: int,
    request: Request,
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
):
    from app.api.routes.admin import require_admin

    require_admin(request)

    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Invalid upload type."
        )
    raw_files = []
    total_bytes = 0

    for uploaded in files:
        content = await uploaded.read()
        await uploaded.close()

        total_bytes += len(content)

        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Upload exceeds the 500 MB limit."
            )

        raw_files.append((uploaded.filename or "", content))

    prepared = prepare_uploaded_files(upload_type, raw_files)

    if not prepared:
        raise HTTPException(
            status_code=400,
            detail="No valid images found in the replacement upload."
        )

    stored_bytes = sum(len(content) for _, content in prepared)

    with engine.connect() as connection:
        project, dataset = _admin_get_project_and_dataset(
            connection,
            project_id
        )

    if not project or not dataset:
        raise HTTPException(
            status_code=404,
            detail="Admin project or dataset not found."
        )

    prefix = "Google Drive folder ID: "
    old_path = (
        project["storage_path"]
        or dataset["storage_path"]
        or ""
    ).strip()

    if not old_path.startswith(prefix):
        raise HTTPException(
            status_code=409,
            detail="Project has no recognized Drive folder."
        )

    root_id = old_path[len(prefix):].strip()

    if not root_id:
        raise HTTPException(
            status_code=409,
            detail="Google Drive folder ID is empty."
        )

    service = get_drive_service()

    images_id, labels_id = create_project_dataset_folders(
        service,
        root_id
    )

    staging_id = create_unique_drive_folder(
        service,
        f"images_staging_{uuid.uuid4().hex}",
        root_id
    )

    try:
        for relative_name, content in prepared:
            path = PurePosixPath(relative_name)

            parent_id = staging_id

            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(
                    service,
                    folder_part,
                    parent_id
                )

            upload_bytes(
                service,
                path.name,
                content,
                parent_id
            )

        replacement_images = []

        def collect_drive_images(folder_id, relative_prefix=""):
            page_token = None

            while True:
                response = service.files().list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    spaces="drive",
                    pageSize=1000,
                    pageToken=page_token,
                    fields=(
                        "nextPageToken,"
                        "files(id,name,mimeType,trashed)"
                    ),
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                ).execute()

                for item in response.get("files", []):
                    if item.get("mimeType") == "application/vnd.google-apps.folder":
                        collect_drive_images(
                            item["id"],
                            relative_prefix + item["name"] + "/"
                        )
                    else:
                        mime_type = item.get("mimeType", "")

                        if mime_type.startswith("image/"):
                            replacement_images.append({
                                "drive_file_id": item["id"],
                                "filename": (
                                    relative_prefix + item["name"]
                                ),
                            })

                page_token = response.get("nextPageToken")

                if not page_token:
                    break

        collect_drive_images(staging_id)

        replacement_images.sort(
            key=lambda item: item["filename"].casefold()
        )

        if not replacement_images:
            raise HTTPException(
                status_code=400,
                detail="No image files were found in the replacement upload."
            )

        backup_name = f"images_backup_{uuid.uuid4().hex}"

        service.files().update(
            fileId=images_id,
            body={"name": backup_name},
            fields="id,name"
        ).execute()

        try:
            service.files().update(
                fileId=staging_id,
                body={"name": "images"},
                fields="id,name"
            ).execute()

        except Exception:
            service.files().update(
                fileId=images_id,
                body={"name": "images"},
                fields="id,name"
            ).execute()
            raise

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Google Drive replacement upload failed: {str(exc)}"
        ) from exc

    try:
        with engine.begin() as connection:

            connection.execute(
                text("""
                    SELECT admin_project_id
                    FROM ADMIN_PROJECT_TABLE
                    WHERE admin_project_id = :project_id
                    FOR UPDATE
                """),
                {"project_id": project_id}
            ).first()

            connection.execute(
                text("""
                    DELETE ia
                    FROM ADMIN_IMAGE_ANNOTATION_TABLE ia
                    INNER JOIN ADMIN_ANNOTATION_IMAGE_TABLE ai
                        ON ai.admin_annotation_image_id =
                           ia.admin_annotation_image_id
                    WHERE ai.admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_ANNOTATION_SESSION_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_ANNOTATION_IMAGE_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_PROJECT_ASSIGNMENT_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_PROJECT_IMAGE_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            for sequence_no, item in enumerate(
                replacement_images,
                start=1
            ):
                connection.execute(
                    text("""
                        INSERT INTO ADMIN_PROJECT_IMAGE_TABLE
                        (
                            admin_project_id,
                            admin_dataset_id,
                            drive_file_id,
                            filename,
                            sequence_no
                        )
                        VALUES
                        (
                            :project_id,
                            :dataset_id,
                            :drive_file_id,
                            :filename,
                            :sequence_no
                        )
                    """),
                    {
                        "project_id": project_id,
                        "dataset_id": dataset["admin_dataset_id"],
                        "drive_file_id": item["drive_file_id"],
                        "filename": item["filename"],
                        "sequence_no": sequence_no,
                    }
                )

            actual_count = len(replacement_images)

            connection.execute(
                text("""
                    UPDATE ADMIN_DATASET_TABLE
                    SET upload_type = :upload_type,
                        original_filename = :filename,
                        file_count = :count,
                        storage_bytes = :bytes,
                        status = 'ready'
                    WHERE admin_dataset_id = :dataset_id
                """),
                {
                    "upload_type": upload_type,
                    "filename": files[0].filename,
                    "count": actual_count,
                    "bytes": stored_bytes,
                    "dataset_id": dataset["admin_dataset_id"],
                }
            )

            connection.execute(
                text("""
                    UPDATE ADMIN_PROJECT_TABLE
                    SET total_images = :count,
                        status = 'ready_for_annotation'
                    WHERE admin_project_id = :project_id
                """),
                {
                    "count": actual_count,
                    "project_id": project_id,
                }
            )

    except Exception as exc:
        try:
            service.files().update(
                fileId=images_id,
                body={"name": f"images_failed_{uuid.uuid4().hex}"},
                fields="id,name"
            ).execute()

            service.files().update(
                fileId=staging_id,
                body={"name": f"images_staging_failed_{uuid.uuid4().hex}"},
                fields="id,name"
            ).execute()

            service.files().update(
                fileId=images_id,
                body={"name": "images"},
                fields="id,name"
            ).execute()

        except Exception:
            pass

        raise HTTPException(
            status_code=500,
            detail=f"Dataset database replacement failed: {str(exc)}"
        ) from exc

    try:
        trash_drive_folder_recursive(
            service,
            images_id
        )

        trash_drive_folder_contents(
            service,
            labels_id
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "New dataset was registered successfully, "
                "but old Drive images or labels could not be fully removed. "
                f"Drive error: {str(exc)}"
            )
        ) from exc

    return {
        "message": "Dataset replaced and previous assignments reset successfully.",
        "project_id": project_id,
        "file_count": actual_count,
        "shared": 0,
        "pending": 0,
        "annotated": 0,
        "unannotated": actual_count,
        "images_remaining": actual_count,
        "status": "ready_for_annotation",
    }


@admin_router.post("/projects/{project_id}/add-on")
async def admin_add_on_dataset(
    project_id: int,
    request: Request,
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
):
    from app.api.routes.admin import require_admin

    require_admin(request)

    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(400, detail="Invalid upload type.")

    if not files:
        raise HTTPException(400, detail="Please select files.")

    raw_files = []
    total_bytes = 0

    for uploaded in files:
        content = await uploaded.read()
        await uploaded.close()

        total_bytes += len(content)

        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                413,
                detail="Upload exceeds the 500 MB limit."
            )

        raw_files.append((uploaded.filename or "", content))

    prepared = prepare_uploaded_files(upload_type, raw_files)

    if not prepared:
        raise HTTPException(400, detail="No valid images found.")

    with engine.connect() as connection:
        project, dataset = _admin_get_project_and_dataset(
            connection, project_id
        )

    if not project or not dataset:
        raise HTTPException(404, detail="Project or dataset not found.")

    prefix = "Google Drive folder ID: "
    path_value = (
        project["storage_path"]
        or dataset["storage_path"]
        or ""
    ).strip()

    if not path_value.startswith(prefix):
        raise HTTPException(409, detail="Invalid Drive folder.")

    root_id = path_value[len(prefix):].strip()

    service = get_drive_service()

    images_id, _labels_id = create_project_dataset_folders(
        service, root_id
    )

    uploaded_images = []
    added_bytes = 0

    for relative_name, content in prepared:
        path = PurePosixPath(relative_name)
        parent_id = images_id

        for folder_part in path.parts[:-1]:
            parent_id = find_or_create_folder(
                service, folder_part, parent_id
            )

        escaped = (
            path.name.replace("\\", "\\\\").replace("'", "\\'")
        )

        existing = service.files().list(
            q=(
                f"name = '{escaped}' "
                f"and '{parent_id}' in parents "
                "and trashed = false"
            ),
            spaces="drive",
            pageSize=10,
            fields="files(id,name)"
        ).execute().get("files", [])

        if existing:
            continue

        drive_file_id = upload_bytes(
            service, path.name, content, parent_id
        )

        if not drive_file_id:
            raise HTTPException(
                502,
                detail=f"Drive upload failed: {path.name}"
            )

        uploaded_images.append({
            "drive_file_id": drive_file_id,
            "filename": path.name,
        })

        added_bytes += len(content)

    if not uploaded_images:
        return {
            "message": "No new images. All uploaded files already exist.",
            "project_id": project_id,
            "added_images": 0,
        }

    try:
        with engine.begin() as connection:

            connection.execute(
                text("""
                    SELECT admin_project_id
                    FROM ADMIN_PROJECT_TABLE
                    WHERE admin_project_id = :project_id
                    FOR UPDATE
                """),
                {"project_id": project_id}
            ).first()

            existing_rows = connection.execute(
                text("""
                    SELECT drive_file_id, sequence_no
                    FROM ADMIN_PROJECT_IMAGE_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            ).mappings().all()

            existing_ids = {
                str(row["drive_file_id"])
                for row in existing_rows
            }

            next_sequence = max(
                (int(row["sequence_no"]) for row in existing_rows),
                default=0
            ) + 1

            inserted = 0

            for item in uploaded_images:
                drive_id = str(item["drive_file_id"])

                if drive_id in existing_ids:
                    continue

                connection.execute(
                    text("""
                        INSERT INTO ADMIN_PROJECT_IMAGE_TABLE
                        (
                            admin_project_id,
                            admin_dataset_id,
                            drive_file_id,
                            filename,
                            sequence_no
                        )
                        VALUES
                        (
                            :project_id,
                            :dataset_id,
                            :drive_file_id,
                            :filename,
                            :sequence_no
                        )
                    """),
                    {
                        "project_id": project_id,
                        "dataset_id": dataset["admin_dataset_id"],
                        "drive_file_id": drive_id,
                        "filename": item["filename"],
                        "sequence_no": next_sequence,
                    }
                )

                existing_ids.add(drive_id)
                next_sequence += 1
                inserted += 1

            actual_count = connection.execute(
                text("""
                    SELECT COUNT(*)
                    FROM ADMIN_PROJECT_IMAGE_TABLE
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            ).scalar() or 0

            connection.execute(
                text("""
                    UPDATE ADMIN_DATASET_TABLE
                    SET file_count = :count,
                        storage_bytes = storage_bytes + :added_bytes,
                        status = 'ready'
                    WHERE admin_dataset_id = :dataset_id
                """),
                {
                    "count": actual_count,
                    "added_bytes": added_bytes,
                    "dataset_id": dataset["admin_dataset_id"],
                }
            )

            connection.execute(
                text("""
                    UPDATE ADMIN_PROJECT_TABLE
                    SET total_images = :count
                    WHERE admin_project_id = :project_id
                """),
                {
                    "count": actual_count,
                    "project_id": project_id,
                }
            )

    except Exception as exc:
        raise HTTPException(
            500,
            detail=f"Database registration failed: {str(exc)}"
        ) from exc

    return {
        "message": "New images added successfully.",
        "project_id": project_id,
        "added_images": inserted,
        "total_images": actual_count,
        "status": "ready_for_annotation",
    }




@admin_router.delete("/projects/{project_id}")
def admin_delete_project(project_id: int, request: Request):
    from app.api.routes.admin import require_admin

    require_admin(request)

    with engine.connect() as connection:
        project, dataset = _admin_get_project_and_dataset(
            connection, project_id
        )

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Admin project not found."
        )

    path_value = (
        project["storage_path"]
        or (dataset["storage_path"] if dataset else "")
        or ""
    ).strip()

    prefix = "Google Drive folder ID: "
    drive_folder_id = None

    if path_value.startswith(prefix):
        drive_folder_id = path_value[len(prefix):].strip()

    try:
        with engine.begin() as connection:

            connection.execute(
                text("""
                    DELETE FROM ADMIN_IMAGE_ANNOTATION_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_ANNOTATION_SESSION_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            # Delete per-image assignments
            connection.execute(
                text("""
                    DELETE FROM ADMIN_ANNOTATION_IMAGE_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_PROJECT_ASSIGNMENT_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_PROJECT_IMAGE_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM ADMIN_DATASET_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )
            connection.execute(
                text("""
                    DELETE FROM ADMIN_PROJECT_TABLE
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete admin project database records: {str(exc)}"
        ) from exc

    drive_deleted = False

    if drive_folder_id:
        try:
            service = get_drive_service()
            trash_drive_folder_recursive(
                service,
                drive_folder_id
            )
            drive_deleted = True

        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    "Project database records were deleted, "
                    "but its Google Drive folder could not be moved to trash. "
                    f"Drive error: {str(exc)}"
                )
            ) from exc

    return {
        "message": "Admin project deleted successfully.",
        "project_id": project_id,
        "database_deleted": True,
        "drive_folder_deleted": drive_deleted
    }


@admin_router.post(
    "/projects/{project_id}/assignments/{assignment_id}/release-unannotated"
)
def release_unannotated_images(
    project_id: int,
    assignment_id: int,
    request: Request,
):
    from app.api.routes.admin import require_admin

    require_admin(request)

    with engine.begin() as connection:

        assignment = connection.execute(
            text("""
                SELECT
                    assignment_id,
                    user_id,
                    status,
                    released_count
                FROM ADMIN_PROJECT_ASSIGNMENT_TABLE
                WHERE assignment_id = :assignment_id
                  AND admin_project_id = :project_id
                FOR UPDATE
            """),
            {
                "assignment_id": assignment_id,
                "project_id": project_id,
            }
        ).mappings().first()

        if not assignment:
            raise HTTPException(
                status_code=404,
                detail="Assignment not found."
            )

        if assignment["status"] in ("closed", "completed"):
            return {
                "message": "This assignment is already closed or completed.",
                "released_count": 0,
            }

        releasable = connection.execute(
            text("""
                SELECT aai.admin_annotation_image_id
                FROM ADMIN_ANNOTATION_IMAGE_TABLE aai
                WHERE aai.assignment_id = :assignment_id
                  AND aai.admin_project_id = :project_id
                  AND aai.user_id = :user_id
                  AND aai.status IN ('pending', 'in_progress')
                  AND NOT EXISTS (
                      SELECT 1
                      FROM ADMIN_IMAGE_ANNOTATION_TABLE ia
                      WHERE ia.admin_annotation_image_id =
                            aai.admin_annotation_image_id
                  )
            """),
            {
                "assignment_id": assignment_id,
                "project_id": project_id,
                "user_id": assignment["user_id"],
            }
        ).mappings().all()

        released_ids = [
            row["admin_annotation_image_id"]
            for row in releasable
        ]

        if not released_ids:
            return {
                "message": "No unannotated images available to release.",
                "released_count": 0,
            }
        connection.execute(
            text("""
                DELETE FROM ADMIN_ANNOTATION_IMAGE_TABLE
                WHERE admin_project_id = :project_id
                  AND assignment_id = :assignment_id
                  AND user_id = :user_id
                  AND admin_annotation_image_id IN :ids
            """).bindparams(
                bindparam("ids", expanding=True)
            ),
            {
                "project_id": project_id,
                "assignment_id": assignment_id,
                "user_id": assignment["user_id"],
                "ids": released_ids,
            }
        )

        remaining = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM ADMIN_ANNOTATION_IMAGE_TABLE
                WHERE assignment_id = :assignment_id
                  AND admin_project_id = :project_id
                  AND user_id = :user_id
                  AND status IN ('pending', 'in_progress')
            """),
            {
                "assignment_id": assignment_id,
                "project_id": project_id,
                "user_id": assignment["user_id"],
            }
        ).scalar() or 0

        new_status = "closed" if remaining == 0 else "in_progress"

        connection.execute(
            text("""
                UPDATE ADMIN_PROJECT_ASSIGNMENT_TABLE
                SET
                    released_count = COALESCE(released_count, 0) + :released_count,
                    status = :status
                WHERE assignment_id = :assignment_id
                  AND admin_project_id = :project_id
            """),
            {
                "released_count": len(released_ids),
                "status": new_status,
                "assignment_id": assignment_id,
                "project_id": project_id,
            }
        )

    return {
        "message": "Unannotated images released successfully.",
        "project_id": project_id,
        "assignment_id": assignment_id,
        "released_count": len(released_ids),
        "status": new_status,
    }