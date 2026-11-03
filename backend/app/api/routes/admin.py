import hashlib
import secrets
import os
import re
from pathlib import Path
from dotenv import load_dotenv

from argon2 import PasswordHasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.db.session import engine
from app.services.drive_storage import get_drive_service

router = APIRouter(prefix="/admin", tags=["Admin"])
password_hasher = PasswordHasher()

ADMIN_COOKIE = "wiitronics_admin_session"
SESSION_DAYS = 7

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")
ROOT_FOLDER_ID = os.getenv("GOOGLE_DRIVE_ROOT_FOLDER_ID", "").strip()
DRIVE_FOLDER_ID_PATTERN = re.compile(r"Google Drive folder ID:\s*([A-Za-z0-9_-]+)")


class AdminLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def require_admin(request: Request):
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
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Admin authentication service unavailable",
        )

    if not admin:
        raise HTTPException(status_code=401, detail="Admin session invalid or expired")

    return dict(admin)


def _drive_folder_id(storage_path) -> str | None:
    """Extract only the known folder-ID storage format used by this app."""
    if not storage_path:
        return None
    match = DRIVE_FOLDER_ID_PATTERN.search(str(storage_path))
    return match.group(1) if match else None


def _trash_drive_tree(folder_id: str) -> None:
    """
    Trash a project's folder and its descendants only.
    Never trash the configured shared root folder.
    """
    if not folder_id or folder_id == ROOT_FOLDER_ID:
        raise ValueError("Refusing to trash an empty ID or the shared Drive root")

    service = get_drive_service()
    visited: set[str] = set()

    def trash_item(item_id: str) -> None:
        if item_id in visited or item_id == ROOT_FOLDER_ID:
            return
        visited.add(item_id)

        item = service.files().get(
            fileId=item_id,
            fields="id,mimeType,trashed",
            supportsAllDrives=True,
        ).execute()

        if item.get("trashed"):
            return

        if item.get("mimeType") == "application/vnd.google-apps.folder":
            page_token = None
            while True:
                result = service.files().list(
                    q=f"'{item_id}' in parents and trashed = false",
                    pageSize=1000,
                    pageToken=page_token,
                    fields="nextPageToken,files(id,mimeType,trashed)",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                ).execute()

                for child in result.get("files", []):
                    trash_item(child["id"])

                page_token = result.get("nextPageToken")
                if not page_token:
                    break

        service.files().update(
            fileId=item_id,
            body={"trashed": True},
            supportsAllDrives=True,
        ).execute()

    trash_item(folder_id)


@router.post("/auth/login")
def admin_login(data: AdminLoginRequest, response: Response):
    try:
        with engine.begin() as connection:
            admin = connection.execute(
                text("""
                    SELECT admin_id, username, email, password_hash, is_active
                    FROM ADMIN_TABLE
                    WHERE username = :username
                    LIMIT 1
                """),
                {"username": data.username.strip()},
            ).mappings().first()

            if not admin or not admin["is_active"]:
                raise HTTPException(
                    status_code=401,
                    detail="Invalid admin username or password",
                )

            try:
                password_hasher.verify(admin["password_hash"], data.password)
            except (VerifyMismatchError, VerificationError, InvalidHashError):
                raise HTTPException(
                    status_code=401,
                    detail="Invalid admin username or password",
                )

            token = secrets.token_urlsafe(32)
            hashed_token = token_hash(token)

            connection.execute(
                text("""
                    INSERT INTO ADMIN_SESSIONS
                        (session_id_hash, admin_id, expires_at)
                    VALUES (
                        :session_hash,
                        :admin_id,
                        DATE_ADD(UTC_TIMESTAMP(6), INTERVAL 7 DAY)
                    )
                """),
                {
                    "session_hash": hashed_token,
                    "admin_id": admin["admin_id"],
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
            value=token,
            httponly=True,
            secure=False,
            samesite="lax",
            max_age=SESSION_DAYS * 24 * 60 * 60,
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
    except IntegrityError:
        raise HTTPException(status_code=409, detail="Could not create admin session")
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Admin authentication service unavailable",
        )


@router.get("/auth/me")
def admin_me(request: Request):
    return {"admin": require_admin(request)}


@router.post("/auth/logout")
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
        except SQLAlchemyError:
            raise HTTPException(status_code=503, detail="Could not end admin session")

    response.delete_cookie(
        key=ADMIN_COOKIE,
        path="/",
        httponly=True,
        secure=False,
        samesite="lax",
    )
    return {"message": "Admin logged out"}


@router.get("/users")
def list_users(request: Request):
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
                        EXISTS (
                            SELECT 1
                            FROM USER_SESSIONS s
                            WHERE s.user_id = u.user_id
                              AND s.expires_at > UTC_TIMESTAMP(6)
                              AND s.revoked_at IS NULL
                        ) AS has_active_session
                    FROM USER_TABLE u
                    ORDER BY u.created_at DESC
                """)
            ).mappings().all()

        return {
            "users": [
                {
                    "user_id": row["user_id"],
                    "username": row["username"],
                    "email": row["email"],
                    "created_at": row["created_at"].isoformat()
                    if row["created_at"] else None,
                    "last_login": row["last_login"].isoformat()
                    if row["last_login"] else None,
                    "is_active": bool(row["is_active"]),
                    "active": bool(row["is_active"]) and bool(row["has_active_session"]),
                }
                for row in rows
            ]
        }

    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Could not retrieve users")


@router.get("/stats")
def admin_stats(request: Request):
    require_admin(request)

    try:
        with engine.connect() as connection:
            stats = connection.execute(
                text("""
                    SELECT
                        COUNT(*) AS total_users,
                        COALESCE(SUM(is_active), 0) AS enabled_users,
                        COALESCE(SUM(
                            CASE WHEN is_active = TRUE AND EXISTS (
                                SELECT 1
                                FROM USER_SESSIONS s
                                WHERE s.user_id = USER_TABLE.user_id
                                  AND s.expires_at > UTC_TIMESTAMP(6)
                                  AND s.revoked_at IS NULL
                            ) THEN 1 ELSE 0 END
                        ), 0) AS active_users
                    FROM USER_TABLE
                """)
            ).mappings().one()

        return {
            "total_users": int(stats["total_users"]),
            "enabled_users": int(stats["enabled_users"]),
            "active_users": int(stats["active_users"]),
        }

    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Could not retrieve dashboard stats")


@router.delete("/users/{user_id}")
def delete_user(user_id: int, request: Request):
    """
    Permanently remove a user and the user's project/database records.
    Drive cleanup is attempted after the DB transaction; failures are returned
    as warnings so the administrator can follow up without losing DB consistency.
    """
    require_admin(request)

    if user_id <= 0:
        raise HTTPException(status_code=400, detail="Invalid user ID")

    drive_folder_ids: set[str] = set()

    try:
        with engine.begin() as connection:
            user = connection.execute(
                text("""
                    SELECT user_id, username
                    FROM USER_TABLE
                    WHERE user_id = :user_id
                    FOR UPDATE
                """),
                {"user_id": user_id},
            ).mappings().first()

            if not user:
                raise HTTPException(status_code=404, detail="User not found")

            projects = connection.execute(
                text("""
                    SELECT project_id, dataset_storage_path
                    FROM PROJECT_TABLE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            ).mappings().all()

            for project in projects:
                folder_id = _drive_folder_id(project["dataset_storage_path"])
                if folder_id:
                    drive_folder_ids.add(folder_id)

            datasets = connection.execute(
                text("""
                    SELECT storage_path
                    FROM DATASET_TABLE
                    WHERE user_id = :user_id
                """),
                {"user_id": user_id},
            ).mappings().all()

            for dataset in datasets:
                folder_id = _drive_folder_id(dataset["storage_path"])
                if folder_id:
                    drive_folder_ids.add(folder_id)

            # Delete dependent records first; keep the transaction atomic.
            connection.execute(
                text("DELETE FROM USER_SESSIONS WHERE user_id = :user_id"),
                {"user_id": user_id},
            )

            # Asset Library entries are user-specific hidden-file markers.
            connection.execute(
                text("DELETE FROM ASSET_LIBRARY_HIDDEN WHERE user_id = :user_id"),
                {"user_id": user_id},
            )

            connection.execute(
                text("""
                    DELETE FROM PROJECT_CLASSES
                    WHERE project_id IN (
                        SELECT project_id FROM (
                            SELECT project_id
                            FROM PROJECT_TABLE
                            WHERE user_id = :user_id
                        ) AS owned_projects
                    )
                """),
                {"user_id": user_id},
            )

            connection.execute(
                text("DELETE FROM DATASET_TABLE WHERE user_id = :user_id"),
                {"user_id": user_id},
            )
            connection.execute(
                text("DELETE FROM PROJECT_TABLE WHERE user_id = :user_id"),
                {"user_id": user_id},
            )
            connection.execute(
                text("DELETE FROM USER_TABLE WHERE user_id = :user_id"),
                {"user_id": user_id},
            )

    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Could not delete the user and associated database records. No database changes were committed.",
        )

    drive_warnings = []
    for folder_id in drive_folder_ids:
        try:
            _trash_drive_tree(folder_id)
        except Exception as exc:
           
            drive_warnings.append(folder_id)

    result = {
        "message": f"User '{user['username']}' and associated database records deleted.",
        "deleted_user_id": user_id,
        "drive_cleanup_warning": bool(drive_warnings),
    }
    if drive_warnings:
        result["warning"] = (
            "The user and database records were deleted, but one or more Google Drive "
            "folders could not be moved to Trash. Check backend logs and Drive permissions."
        )
        print(
            f"[admin.delete_user] Drive cleanup failed for user_id={user_id}; "
            f"folder_count={len(drive_warnings)}"
        )
    return result
