import io
import json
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
from pydantic import BaseModel, EmailStr, Field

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
    safe_name,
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
                    FROM admin_sessions s
                    JOIN admin_table a ON a.admin_id = s.admin_id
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
                    FROM admin_table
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
                    UPDATE admin_sessions
                    SET revoked_at = UTC_TIMESTAMP(6)
                    WHERE admin_id = :admin_id
                      AND revoked_at IS NULL
                """),
                {"admin_id": admin["admin_id"]},
            )

            connection.execute(
                text("""
                    INSERT INTO admin_sessions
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
                    UPDATE admin_table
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
                        UPDATE admin_sessions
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


class AdminCreateUserRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


@admin_router.post("/users", status_code=201)
def admin_create_user(data: AdminCreateUserRequest, request: Request):
    require_admin(request)
    username = data.username.strip()
    email = str(data.email).strip().lower()

    if not username or not email:
        raise HTTPException(status_code=422, detail="Username and email are required")

    password_hash = admin_password_hasher.hash(data.password)

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    INSERT INTO user_table (username, email, password_hash, is_active)
                    VALUES (:username, :email, :password_hash, TRUE)
                """),
                {
                    "username": username,
                    "email": email,
                    "password_hash": password_hash,
                },
            )
            user_id = result.lastrowid

        return {
            "message": "User account created successfully",
            "user": {
                "user_id": user_id,
                "username": username,
                "email": email,
            },
        }

    except IntegrityError:
        raise HTTPException(
            status_code=409,
            detail="Username or email is already registered",
        )
    except SQLAlchemyError as exc:
        logger.exception("Database error creating user account: %s", exc)
        raise HTTPException(status_code=503, detail="Database service unavailable") from exc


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
                            FROM user_sessions s
                            WHERE s.user_id = u.user_id
                              AND s.expires_at > UTC_TIMESTAMP(6)
                              AND s.revoked_at IS NULL
                        ) THEN TRUE ELSE FALSE END AS active
                    FROM user_table u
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
                    FROM user_table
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

                    FROM admin_project_assignment_table a

                    INNER JOIN admin_project_table p
                        ON p.admin_project_id = a.admin_project_id

                    LEFT JOIN admin_dataset_table d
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
                            FROM user_sessions s
                            JOIN user_table u ON u.user_id = s.user_id
                            WHERE s.expires_at > UTC_TIMESTAMP(6)
                              AND s.revoked_at IS NULL
                              AND u.is_active = TRUE
                        ) AS active_users
                    FROM user_table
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
                    FROM user_table
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            ).mappings().first()

            if not user:
                raise HTTPException(status_code=404, detail="User not found")

            connection.execute(
                text("""
                    UPDATE user_table
                    SET is_active = FALSE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            )

            connection.execute(
                text("""
                    UPDATE user_sessions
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


def sync_admin_project_images(
    connection,
    project_id: int,
    dataset_id: int,
    images: list[dict],
    replace: bool = False,
):
    """
    Synchronize Google Drive images into admin_project_image_table.
    """

    if replace:
       
        connection.execute(text("""
            DELETE FROM admin_project_assignment_table
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id})

        connection.execute(text("""
            DELETE FROM admin_project_image_table
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id})

    existing = connection.execute(text("""
        SELECT drive_file_id
        FROM admin_project_image_table
        WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).all()

    existing_ids = {str(row[0]) for row in existing}

    last_sequence = connection.execute(text("""
        SELECT COALESCE(MAX(sequence_no), 0)
        FROM admin_project_image_table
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
            INSERT INTO admin_project_image_table (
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
        FROM admin_project_image_table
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
    project_classes: Annotated[str | None, Form()] = None,
):
    from app.api.routes.admin import require_admin

    admin = require_admin(request)
    admin_id = int(admin["admin_id"])
    project_name = project_name.strip()
    class_name = safe_name((class_name or "plates").strip().lower()) or "plates"
    if not class_name:
        raise HTTPException(status_code=400, detail="Invalid annotation class.")
    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")
    if not files or len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Choose between 1 and {MAX_FILES} files.")
    if upload_type in {"zip", "single_file"} and len(files) != 1:
        raise HTTPException(status_code=400, detail="Choose exactly one file.")

    # Parse and normalize project classes (for multiple class indices)
    parsed_classes = []
    if project_classes:
        try:
            raw_classes = json.loads(project_classes)
            if isinstance(raw_classes, list):
                for idx, c in enumerate(raw_classes):
                    if isinstance(c, dict) and c.get("class_name"):
                        c_name = str(c["class_name"]).strip()
                        c_idx = int(c.get("class_index", idx))
                        parsed_classes.append({
                            "class_id": c_idx,
                            "class_name": c_name,
                            "class_index": c_idx,
                        })
        except Exception as parse_err:
            logger.warning("Could not parse project_classes in move-to-final for project %s: %s", project_id, parse_err)
    if not parsed_classes:
        parsed_classes = [{
            "class_id": 0,
            "class_name": class_name,
            "class_index": 0,
        }]
    parsed_project_classes_json = json.dumps(parsed_classes)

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
                INSERT INTO admin_project_table
                    (project_code, created_by_admin_id, project_name,
                     project_type, class_type, total_images, status, project_classes)
                VALUES (:code, :admin_id, :name, :type, :class_name, 0, 'created', :project_classes)
            """), {
                "code": f"TEMP_{uuid.uuid4().hex}",
                "admin_id": admin_id,
                "name": project_name,
                "type": project_type,
                "class_name": class_name,
                "project_classes": parsed_project_classes_json,
            })
            project_id = int(result.lastrowid)
            project_code = f"AP{project_id}"
            dataset_code = f"{project_code}_DS1"
            connection.execute(text("""
                UPDATE admin_project_table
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
                INSERT INTO admin_dataset_table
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
                UPDATE admin_project_table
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
                        UPDATE admin_project_table SET status = 'created'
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
            FROM admin_project_table p
            LEFT JOIN admin_dataset_table d ON d.admin_project_id = p.admin_project_id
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
        FROM admin_project_table WHERE admin_project_id = :project_id
    """), {"project_id": project_id}).mappings().first()
    dataset = connection.execute(text("""
        SELECT admin_dataset_id, file_count, storage_bytes, storage_path
        FROM admin_dataset_table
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
                    FROM admin_project_table
                    WHERE admin_project_id = :project_id
                    FOR UPDATE
                """),
                {"project_id": project_id}
            ).first()

            connection.execute(
                text("""
                    DELETE ia
                    FROM admin_image_annotation_table ia
                    INNER JOIN admin_annotation_image_table ai
                        ON ai.admin_annotation_image_id =
                           ia.admin_annotation_image_id
                    WHERE ai.admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_annotation_image_table
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_project_assignment_table
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_project_image_table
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
                        INSERT INTO admin_project_image_table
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
                    UPDATE admin_dataset_table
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
                    UPDATE admin_project_table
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

        except Exception as rollback_err:
            logger.warning("Could not roll back Drive staging folders for project %s: %s", project_id, rollback_err)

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
                    FROM admin_project_table
                    WHERE admin_project_id = :project_id
                    FOR UPDATE
                """),
                {"project_id": project_id}
            ).first()

            existing_rows = connection.execute(
                text("""
                    SELECT drive_file_id, sequence_no
                    FROM admin_project_image_table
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
                        INSERT INTO admin_project_image_table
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
                    FROM admin_project_image_table
                    WHERE admin_project_id = :project_id
                """),
                {"project_id": project_id}
            ).scalar() or 0

            connection.execute(
                text("""
                    UPDATE admin_dataset_table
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
                    UPDATE admin_project_table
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
                    DELETE FROM admin_image_annotation_table
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            # Delete per-image assignments
            connection.execute(
                text("""
                    DELETE FROM admin_annotation_image_table
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_project_assignment_table
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_project_image_table
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )

            connection.execute(
                text("""
                    DELETE FROM admin_dataset_table
                    WHERE admin_project_id = :id
                """),
                {"id": project_id}
            )
            connection.execute(
                text("""
                    DELETE FROM admin_project_table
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
                FROM admin_project_assignment_table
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
                FROM admin_annotation_image_table aai
                WHERE aai.assignment_id = :assignment_id
                  AND aai.admin_project_id = :project_id
                  AND aai.user_id = :user_id
                  AND aai.status IN ('pending', 'in_progress')
                  AND NOT EXISTS (
                      SELECT 1
                      FROM admin_image_annotation_table ia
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
                DELETE FROM admin_annotation_image_table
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
                FROM admin_annotation_image_table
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
                UPDATE admin_project_assignment_table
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

# =====================================================================
# PROJECT IMAGES LISTING FOR SELECTIVE REPLACEMENT
# =====================================================================
@admin_router.get("/projects/{project_id}/images")
async def admin_get_project_images(
    project_id: int,
    request: Request,
):
    require_admin(request)

    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT admin_project_id, project_name, class_type, total_images
                FROM admin_project_table
                WHERE admin_project_id = :project_id
            """),
            {"project_id": project_id},
        ).mappings().first()

        if not project:
            raise HTTPException(status_code=404, detail="Admin project not found.")

        rows = connection.execute(
            text("""
                SELECT
                    image_id,
                    drive_file_id,
                    filename,
                    sequence_no
                FROM admin_project_image_table
                WHERE admin_project_id = :project_id
                ORDER BY sequence_no ASC, image_id ASC
            """),
            {"project_id": project_id},
        ).mappings().all()

    return {
        "project_id": project_id,
        "project_name": project["project_name"],
        "total_images": len(rows),
        "images": [
            {
                "image_id": int(r["image_id"]),
                "drive_file_id": str(r["drive_file_id"]),
                "filename": str(r["filename"]),
                "sequence_no": int(r["sequence_no"]),
            }
            for r in rows
        ],
    }


# =====================================================================
# SELECTIVE DATASET REPLACEMENT
# =====================================================================
@admin_router.post("/projects/{project_id}/replace-selective")
async def admin_replace_selective(
    project_id: int,
    request: Request,
    selected_image_ids: Annotated[str, Form()],
    upload_type: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
):
    import json
    from app.services.drive_storage import safe_name
    require_admin(request)

    try:
        raw_ids = json.loads(selected_image_ids)
        if not isinstance(raw_ids, list):
            raise ValueError()
        image_ids = [int(i) for i in raw_ids if str(i).strip()]
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid selected_image_ids format. Expected JSON array of IDs.",
        )

    if not image_ids:
        raise HTTPException(
            status_code=400,
            detail="Please select at least one image to replace.",
        )

    if upload_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(status_code=400, detail="Invalid upload type.")

    if not files:
        raise HTTPException(status_code=400, detail="No replacement image files selected.")

    raw_files = []
    total_bytes = 0
    for uploaded in files:
        file_content = await uploaded.read()
        await uploaded.close()
        total_bytes += len(file_content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Upload exceeds 500 MB limit.")
        raw_files.append((uploaded.filename or "", file_content))

    prepared = prepare_uploaded_files(upload_type, raw_files)
    if not prepared:
        raise HTTPException(
            status_code=400,
            detail="No valid image files found in the replacement upload.",
        )

    with engine.connect() as connection:
        project, dataset = _admin_get_project_and_dataset(connection, project_id)

    if not project or not dataset:
        raise HTTPException(status_code=404, detail="Admin project or dataset not found.")

    prefix = "Google Drive folder ID: "
    old_path = (project["storage_path"] or dataset["storage_path"] or "").strip()
    if not old_path.startswith(prefix):
        raise HTTPException(status_code=409, detail="Project has no recognized Drive folder.")
    root_id = old_path[len(prefix):].strip()

    service = get_drive_service()
    images_id, _ = create_project_dataset_folders(service, root_id)

    # 1. Fetch drive_file_ids for selected images
    with engine.connect() as connection:
        selected_rows = connection.execute(
            text("""
                SELECT image_id, drive_file_id, filename
                FROM admin_project_image_table
                WHERE admin_project_id = :project_id
                  AND image_id IN :image_ids
            """).bindparams(bindparam("image_ids", expanding=True)),
            {"project_id": project_id, "image_ids": image_ids},
        ).mappings().all()

    # Trash selected files in Drive (best-effort)
    for r in selected_rows:
        try:
            service.files().update(
                fileId=r["drive_file_id"],
                body={"trashed": True},
            ).execute()
        except Exception as e:
            logger.warning("Could not trash Drive file %s: %s", r["drive_file_id"], e)

    # 2. Delete selected images from database
    with engine.begin() as connection:
        connection.execute(
            text("""
                DELETE FROM admin_image_annotation_table
                WHERE admin_project_id = :project_id
                  AND image_id IN :image_ids
            """).bindparams(bindparam("image_ids", expanding=True)),
            {"project_id": project_id, "image_ids": image_ids},
        )
        connection.execute(
            text("""
                DELETE FROM admin_annotation_image_table
                WHERE admin_project_id = :project_id
                  AND image_id IN :image_ids
            """).bindparams(bindparam("image_ids", expanding=True)),
            {"project_id": project_id, "image_ids": image_ids},
        )
        connection.execute(
            text("""
                DELETE FROM admin_project_image_table
                WHERE admin_project_id = :project_id
                  AND image_id IN :image_ids
            """).bindparams(bindparam("image_ids", expanding=True)),
            {"project_id": project_id, "image_ids": image_ids},
        )

        # 3. Upload new replacement files to Drive and insert into DB
        last_seq = connection.execute(
            text("""
                SELECT COALESCE(MAX(sequence_no), 0)
                FROM admin_project_image_table
                WHERE admin_project_id = :project_id
            """),
            {"project_id": project_id},
        ).scalar() or 0
        next_seq = int(last_seq) + 1

        for relative_name, file_content in prepared:
            path = PurePosixPath(relative_name)
            parent_id = images_id
            for folder_part in path.parts[:-1]:
                parent_id = find_or_create_folder(service, folder_part, parent_id)
            new_file_id = upload_bytes(service, path.name, file_content, parent_id)

            connection.execute(
                text("""
                    INSERT INTO admin_project_image_table (
                        admin_project_id,
                        admin_dataset_id,
                        drive_file_id,
                        filename,
                        sequence_no
                    ) VALUES (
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
                    "drive_file_id": new_file_id,
                    "filename": path.name,
                    "sequence_no": next_seq,
                },
            )
            next_seq += 1

        # 4. Update total images count
        actual_count = connection.execute(
            text("""
                SELECT COUNT(*)
                FROM admin_project_image_table
                WHERE admin_project_id = :project_id
            """),
            {"project_id": project_id},
        ).scalar() or 0

        connection.execute(
            text("""
                UPDATE admin_project_table
                SET total_images = :actual_count,
                    status = 'ready_for_annotation'
                WHERE admin_project_id = :project_id
            """),
            {"actual_count": actual_count, "project_id": project_id},
        )
        connection.execute(
            text("""
                UPDATE admin_dataset_table
                SET file_count = :actual_count
                WHERE admin_dataset_id = :dataset_id
            """),
            {"actual_count": actual_count, "dataset_id": dataset["admin_dataset_id"]},
        )

    return {
        "message": f"Successfully replaced {len(selected_rows)} images with {len(prepared)} new images.",
        "deleted_count": len(selected_rows),
        "added_count": len(prepared),
        "total_images": int(actual_count),
    }


# =====================================================================
# MOVE TO FINAL (ADMIN ONLY)
# =====================================================================
@admin_router.post("/projects/{project_id}/move-to-final")
async def admin_move_to_final(
    project_id: int,
    request: Request,
    user_id: int | None = None,
):
    import json
    from collections import defaultdict
    from PIL import Image
    from io import BytesIO
    from pathlib import Path
    from app.services.drive_storage import safe_name, upload_bytes
    from app.services.annotation_storage import get_project_image, save_yolo_label, _find_file_in_folder
    from app.api.routes.annotation import build_yolo_label

    require_admin(request)

    with engine.connect() as connection:
        project = connection.execute(
            text("""
                SELECT admin_project_id, project_name, class_type, storage_path, project_classes
                FROM admin_project_table
                WHERE admin_project_id = :project_id
            """),
            {"project_id": project_id},
        ).mappings().first()

    if not project:
        raise HTTPException(status_code=404, detail="Admin project not found.")

    class_name = safe_name((project["class_type"] or "plates").strip().lower()) or "plates"

    # Build classes_by_id mapping and canonical class schema from project_classes
    classes_by_id = {}
    canonical_schema: list[dict] = []
    if project.get("project_classes"):
        try:
            p_classes = json.loads(project["project_classes"]) if isinstance(project["project_classes"], str) else project["project_classes"]
            if isinstance(p_classes, list):
                for i, c in enumerate(p_classes):
                    cid = int(c.get("class_id", c.get("class_index", i)))
                    cidx = int(c.get("class_index", i))
                    cname = str(c.get("class_name", "")).strip().lower() or f"class_{cidx}"
                    classes_by_id[cid] = cidx
                    canonical_schema.append({"class_index": cidx, "class_name": cname})
        except Exception as parse_err:
            logger.warning("Could not parse project_classes in move-to-final for project %s: %s", project_id, parse_err)
    if not classes_by_id:
        classes_by_id = {0: 0}
        canonical_schema = [{"class_index": 0, "class_name": class_name.lower()}]

    canonical_schema = sorted(
        canonical_schema,
        key=lambda item: (item["class_index"], item["class_name"]),
    )
    schema_signature = json.dumps(canonical_schema, separators=(",", ":"), sort_keys=True)

    # 1. Fetch images and saved annotations
    query = """
        SELECT
            pi.image_id,
            pi.drive_file_id,
            pi.filename,
            ia.shape_type,
            ia.coordinates,
            ia.class_id
        FROM admin_project_image_table pi
        JOIN admin_image_annotation_table ia
          ON ia.image_id = pi.image_id
         AND ia.admin_project_id = pi.admin_project_id
    """
    params = {"project_id": project_id}

    if user_id is not None:
        query += " WHERE pi.admin_project_id = :project_id AND ia.user_id = :user_id"
        params["user_id"] = user_id
    else:
        query += " WHERE pi.admin_project_id = :project_id"

    query += " ORDER BY pi.sequence_no, ia.admin_annotation_id"

    with engine.connect() as connection:
        rows = connection.execute(text(query), params).mappings().all()

    if not rows:
        raise HTTPException(
            status_code=400,
            detail="No saved annotations found for this project to move to final.",
        )

    # Group valid annotations (must have coordinates) by image
    image_map = defaultdict(lambda: {"filename": "", "drive_file_id": "", "annotations": []})
    for row in rows:
        coords = row["coordinates"]
        if isinstance(coords, str):
            try:
                coords = json.loads(coords)
            except Exception:
                coords = []
        if not isinstance(coords, list) or len(coords) < 2:
            continue

        img_id = row["image_id"]
        image_map[img_id]["filename"] = row["filename"]
        image_map[img_id]["drive_file_id"] = row["drive_file_id"]
        c_id = int(row["class_id"]) if row.get("class_id") is not None else 0
        if c_id not in classes_by_id:
            classes_by_id[c_id] = c_id
        image_map[img_id]["annotations"].append({
            "class_id": c_id,
            "shape_type": row["shape_type"],
            "coordinates": coords,
        })

    if not image_map:
        raise HTTPException(
            status_code=400,
            detail="No saved annotations with coordinates found for this project to move to final.",
        )

    # 2. Authenticate Google Drive
    service = get_drive_service()

    # Shared final class folder under admin/:
    # Merges into admin/{class_name} (or {class_name}_1, _2, ...) only when class schema matches.
    admin_folder_id = find_or_create_folder(
        service,
        "admin",
        ROOT_FOLDER_ID,
    )

    def _read_folder_schema(folder_id: str, app_props: dict | None) -> str | None:
        if isinstance(app_props, dict) and app_props.get("classSchema"):
            return str(app_props["classSchema"])
        classes_file_id = _find_file_in_folder(service, "classes.json", folder_id)
        if not classes_file_id:
            return None
        try:
            raw = service.files().get_media(fileId=classes_file_id).execute()
            parsed = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
            if isinstance(parsed, list):
                normalized = sorted(
                    [
                        {
                            "class_index": int(item["class_index"]),
                            "class_name": str(item["class_name"]).strip().lower(),
                        }
                        for item in parsed
                        if "class_index" in item and "class_name" in item
                    ],
                    key=lambda item: (item["class_index"], item["class_name"]),
                )
                return json.dumps(normalized, separators=(",", ":"), sort_keys=True)
        except Exception as read_err:
            logger.warning("Could not read classes.json from Drive folder %s: %s", folder_id, read_err)
        return None

    def _write_folder_schema(folder_id: str) -> None:
        try:
            service.files().update(
                fileId=folder_id,
                body={"appProperties": {"classSchema": schema_signature}},
                fields="id",
            ).execute()
        except Exception as prop_err:
            logger.warning("Could not update appProperties on Drive folder %s: %s", folder_id, prop_err)
        if not _find_file_in_folder(service, "classes.json", folder_id):
            upload_bytes(
                service,
                "classes.json",
                json.dumps(canonical_schema, indent=2).encode("utf-8"),
                folder_id,
                "application/json",
            )

    def _folder_has_other_content(folder_id: str) -> bool:
        children = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            spaces="drive",
            pageSize=10,
            fields="files(id,name)",
        ).execute().get("files", [])
        return len(children) > 0

    existing_folders: list[dict] = []
    page_token = None
    while True:
        res = service.files().list(
            q=(
                f"'{admin_folder_id}' in parents "
                "and mimeType = 'application/vnd.google-apps.folder' "
                "and trashed = false"
            ),
            spaces="drive",
            pageSize=1000,
            pageToken=page_token,
            fields="nextPageToken,files(id,name,appProperties)",
        ).execute()
        existing_folders.extend(res.get("files", []))
        page_token = res.get("nextPageToken")
        if not page_token:
            break

    folders_by_name = {item["name"]: item for item in existing_folders if item.get("name")}
    candidate_names = [class_name]
    suffix_idx = 1
    while f"{class_name}_{suffix_idx}" in folders_by_name:
        candidate_names.append(f"{class_name}_{suffix_idx}")
        suffix_idx += 1

    def _create_final_folder(folder_name: str) -> tuple[str, str]:
        created = service.files().create(
            body={
                "name": folder_name,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [admin_folder_id],
                "appProperties": {"classSchema": schema_signature},
            },
            fields="id,name",
        ).execute()
        _write_folder_schema(created["id"])
        return created["id"], created["name"]

    final_class_folder_id = None
    final_class_folder_name = class_name

    for candidate in candidate_names:
        folder_item = folders_by_name.get(candidate)
        if not folder_item:
            final_class_folder_id, final_class_folder_name = _create_final_folder(candidate)
            break

        folder_schema = _read_folder_schema(folder_item["id"], folder_item.get("appProperties"))
        if folder_schema == schema_signature:
            final_class_folder_id = folder_item["id"]
            final_class_folder_name = folder_item["name"]
            if not (folder_item.get("appProperties") or {}).get("classSchema"):
                _write_folder_schema(final_class_folder_id)
            break

        if folder_schema is None and not _folder_has_other_content(folder_item["id"]):
            final_class_folder_id = folder_item["id"]
            final_class_folder_name = folder_item["name"]
            _write_folder_schema(final_class_folder_id)
            break

    if final_class_folder_id is None:
        new_name = class_name if class_name not in folders_by_name else f"{class_name}_{suffix_idx}"
        final_class_folder_id, final_class_folder_name = _create_final_folder(new_name)

    final_labels_folder_id = find_or_create_folder(
        service,
        "labels",
        final_class_folder_id,
    )
    final_images_folder_id = find_or_create_folder(
        service,
        "images",
        final_class_folder_id,
    )

    moved_count = 0

    for _img_id, item in image_map.items():
        if not item["annotations"]:
            continue

        filename = item["filename"]
        drive_file_id = item["drive_file_id"]

        image_bytes = b""
        mime_type = "image/jpeg"
        try:
            image_bytes, mime_type = get_project_image(drive_file_id)
            with Image.open(BytesIO(image_bytes)) as img:
                width, height = img.size
        except Exception:
            width, height = 1920, 1080

        label_text = build_yolo_label(
            item["annotations"],
            width,
            height,
            classes_by_id,
        )

        if label_text.strip():
            save_yolo_label(
                final_labels_folder_id,
                filename,
                label_text,
            )

            # Copy / store corresponding image into shared admin/{class_name}/images folder
            image_ext = Path(filename).suffix
            image_target_name = filename if image_ext else f"{Path(filename).stem}.jpg"
            existing_img_id = _find_file_in_folder(service, image_target_name, final_images_folder_id)
            if not existing_img_id:
                try:
                    service.files().copy(
                        fileId=drive_file_id,
                        body={
                            "name": image_target_name,
                            "parents": [final_images_folder_id],
                        },
                        fields="id,name",
                    ).execute()
                except Exception:
                    if image_bytes:
                        upload_bytes(
                            service,
                            image_target_name,
                            image_bytes,
                            final_images_folder_id,
                            mime_type or "image/jpeg",
                        )

            moved_count += 1

    if moved_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No saved annotations with coordinates found for this project to move to final.",
        )

    def _list_all_drive_files(folder_id: str) -> list[dict]:
        items: list[dict] = []
        page_token = None
        while True:
            res = service.files().list(
                q=f"'{folder_id}' in parents and trashed = false",
                spaces="drive",
                pageSize=1000,
                pageToken=page_token,
                fields="nextPageToken,files(id,name)",
            ).execute()
            items.extend(res.get("files", []))
            page_token = res.get("nextPageToken")
            if not page_token:
                break
        return items

    # Ensure every image in admin/{class_name}/images has a matching .txt label in admin/{class_name}/labels
    # without deleting files moved from other projects of the same class.
    try:
        final_labels_list = _list_all_drive_files(final_labels_folder_id)
        all_label_stems = {
            Path(f_item["name"]).stem
            for f_item in final_labels_list
            if f_item.get("name", "").lower().endswith(".txt")
        }
        final_images_list = _list_all_drive_files(final_images_folder_id)

        for f_item in final_images_list:
            f_name = f_item.get("name", "")
            if Path(f_name).stem not in all_label_stems:
                try:
                    service.files().delete(fileId=f_item["id"]).execute()
                except Exception as exc:
                    logger.warning("Could not remove orphaned image %s from final folder: %s", f_item.get("id"), exc)
    except Exception as exc:
        logger.warning("Could not verify final Drive images against labels: %s", exc)

    return {
        "message": f"Successfully moved {moved_count} dataset items (images and labels) to final folder.",
        "count": moved_count,
        "folder": f"admin/{final_class_folder_name}",
    }


@admin_router.get("/projects/{project_id}/images/{drive_file_id}/content")
async def admin_get_project_image_content(
    project_id: int,
    drive_file_id: str,
    request: Request,
):
    require_admin(request)
    from app.services.annotation_storage import get_project_image
    try:
        content, mime_type = get_project_image(drive_file_id)
        return Response(
            content=content,
            media_type=mime_type,
            headers={"Cache-Control": "private, max-age=3600"},
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Could not retrieve image from Google Drive.") from exc
