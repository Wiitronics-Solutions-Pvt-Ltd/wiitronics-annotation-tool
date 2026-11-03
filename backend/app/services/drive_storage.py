import io
import os
from pathlib import Path
import time
import logging
from requests.exceptions import ConnectionError, Timeout
from dotenv import load_dotenv
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseUpload


# ============================================================
# CONFIGURATION
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

ROOT_FOLDER_ID = os.getenv("GOOGLE_DRIVE_ROOT_FOLDER_ID")
SERVICE_ACCOUNT_FILE_VALUE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
TOKEN_FILE_VALUE = os.getenv("GOOGLE_OAUTH_TOKEN_FILE")

SCOPES = ["https://www.googleapis.com/auth/drive"]

CLASS_NAMES = {
    "plates",
    "characters",
    "gloves",
    "helmet",
}


logger = logging.getLogger(__name__)
# ============================================================
# PATH HELPERS
# ============================================================

def _resolve_configured_path(
    value: str | None,
    variable_name: str,
) -> Path:

    if not value:
        raise RuntimeError(
            f"{variable_name} is missing from backend/.env."
        )

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = BACKEND_DIR / path

    return path.resolve()


def _get_service_account_path() -> Path:
    return _resolve_configured_path(
        SERVICE_ACCOUNT_FILE_VALUE,
        "GOOGLE_SERVICE_ACCOUNT_FILE",
    )


def _get_token_path() -> Path:
    return _resolve_configured_path(
        TOKEN_FILE_VALUE,
        "GOOGLE_OAUTH_TOKEN_FILE",
    )


# ============================================================
# GOOGLE DRIVE AUTHENTICATION
# ============================================================


def get_drive_service():
    """
    Authenticate using the user's Google OAuth account.
    Retry temporary network failures without deleting the saved token.
    """

    if not ROOT_FOLDER_ID:
        raise RuntimeError(
            "GOOGLE_DRIVE_ROOT_FOLDER_ID is missing from backend/.env."
        )

    token_path = _get_token_path()

    if not token_path.is_file():
        raise RuntimeError(
            "Google Drive OAuth token not found. "
            "Authorize your Google account at "
            "http://127.0.0.1:8000/drive/oauth/start."
        )

    try:
        credentials = Credentials.from_authorized_user_file(
            str(token_path),
            scopes=SCOPES,
        )

        if credentials.expired:
            if not credentials.refresh_token:
                raise RuntimeError(
                    "OAuth token has expired and has no refresh token. "
                    "Authorize your account again."
                )

            # Retry temporary network failures during token refresh.
            for attempt in range(3):
                try:
                    credentials.refresh(Request())
                    break

                except (ConnectionError, Timeout, OSError):
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)

            token_path.write_text(
                credentials.to_json(),
                encoding="utf-8",
            )

        if not credentials.valid:
            raise RuntimeError(
                "Google OAuth credentials are invalid. "
                "Authorize your account again."
            )

        service = build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

        # Retry temporary failures while checking Drive access.
        for attempt in range(3):
            try:
                service.files().get(
                    fileId=ROOT_FOLDER_ID,
                    fields="id,name,mimeType",
                ).execute()
                break

            except (ConnectionError, Timeout, OSError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

        return service

    except RefreshError as exc:
        raise RuntimeError(
            "Google OAuth token has expired or been revoked. "
            "Authorize your Google account again at "
            "http://127.0.0.1:8000/drive/oauth/start."
        ) from exc

    except Exception as exc:
        logger.exception("Google Drive authentication failed")

        raise RuntimeError(
            f"Google Drive authentication failed: {exc}"
        ) from exc
# ============================================================
# FILENAME HELPERS
# ============================================================

def safe_name(value: str) -> str:

    result = "".join(
        ch if ch.isalnum() or ch in "-_ ." else "_"
        for ch in value
    ).strip(" .")

    return result[:120] or "unnamed"


# ============================================================
# FIND OR CREATE GOOGLE DRIVE FOLDER
# ============================================================

def find_or_create_folder(
    service,
    name: str,
    parent_id: str,
) -> str:

    escaped_name = (
        name.replace("\\", "\\\\")
        .replace("'", "\\'")
    )

    result = service.files().list(
        q=(
            f"name = '{escaped_name}' and "
            f"'{parent_id}' in parents and "
            "mimeType = 'application/vnd.google-apps.folder' and "
            "trashed = false"
        ),
        spaces="drive",
        fields="files(id,name)",
        pageSize=100,
    ).execute()

    matches = result.get("files", [])

    if matches:
        return matches[0]["id"]

    created = service.files().create(
        body={
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        },
        fields="id,name",
    ).execute()

    return created["id"]


# ============================================================
# CREATE PROJECT GOOGLE DRIVE FOLDER
# ============================================================

def create_project_drive_folder(
    user_id: int,
    username: str,
    project_id: int,
    project_name: str,
    class_name: str,
) -> tuple[str, str]:
    """
    Create/find the class folder and a uniquely named user/project folder.

    Example:
        plates/
          user_4_Mithuna_project_16_Road_image/
            images/
            labels/

    Returns (project_folder_id, project_folder_name).
    """
    normalized_class = (class_name or "").strip().lower()

    if normalized_class not in CLASS_NAMES:
        raise ValueError("Unsupported annotation class.")

    service = get_drive_service()

    class_folder_id = find_or_create_folder(
        service,
        normalized_class,
        ROOT_FOLDER_ID,
    )

    project_folder_name = (
        f"user_{int(user_id)}_{safe_name(username)}_"
        f"project_{int(project_id)}_{safe_name(project_name)}"
    )

    project_folder_id = find_or_create_folder(
        service,
        project_folder_name,
        class_folder_id,
    )

    return project_folder_id, project_folder_name


def create_project_dataset_folders(
    service,
    project_folder_id: str,
) -> tuple[str, str]:
    """
    Create images and labels folders inside a project folder.
    Returns (images_folder_id, labels_folder_id).
    """
    images_folder_id = find_or_create_folder(
        service,
        "images",
        project_folder_id,
    )

    labels_folder_id = find_or_create_folder(
        service,
        "labels",
        project_folder_id,
    )

    return images_folder_id, labels_folder_id

# ============================================================
# UPLOAD FILE TO GOOGLE DRIVE
# ============================================================

def upload_bytes(
    service,
    filename: str,
    data: bytes,
    parent_folder_id: str,
    mime_type: str = "application/octet-stream",
) -> str:

    media = MediaIoBaseUpload(
        io.BytesIO(data),
        mimetype=mime_type,
        resumable=True,
    )

    result = service.files().create(
        body={
            "name": safe_name(filename),
            "parents": [parent_folder_id],
        },
        media_body=media,
        fields="id,name,size",
    ).execute()

    return result["id"]


# ============================================================
# LIST IMAGES FROM GOOGLE DRIVE
# ============================================================

def list_drive_images(
    folder_id: str,
) -> list[dict]:

    service = get_drive_service()

    images: list[dict] = []

    folders_to_visit = [folder_id]
    visited: set[str] = set()

    while folders_to_visit:

        current_folder_id = folders_to_visit.pop()

        if current_folder_id in visited:
            continue

        visited.add(current_folder_id)

        page_token = None

        while True:

            result = service.files().list(
                q=(
                    f"'{current_folder_id}' in parents "
                    "and trashed = false"
                ),
                spaces="drive",
                pageSize=1000,
                pageToken=page_token,
                fields=(
                    "nextPageToken,"
                    "files(id,name,mimeType,size,"
                    "webViewLink,thumbnailLink)"
                ),
            ).execute()

            for item in result.get("files", []):

                mime_type = item.get("mimeType", "")

                if (
                    mime_type
                    == "application/vnd.google-apps.folder"
                ):

                    folders_to_visit.append(
                        item["id"]
                    )

                elif mime_type.startswith("image/"):

                    images.append({
                        "drive_file_id": item["id"],
                        "filename": item["name"],
                        "mime_type": mime_type,
                        "size": int(item.get("size", 0)),
                        "web_view_link": item.get("webViewLink"),
                    })

            page_token = result.get("nextPageToken")

            if not page_token:
                break

    return images


# ============================================================
# GET IMAGE BYTES FROM GOOGLE DRIVE
# ============================================================

def get_drive_image_bytes(
    file_id: str,
) -> tuple[bytes, str]:

    service = get_drive_service()

    metadata = service.files().get(
        fileId=file_id,
        fields="id,mimeType",
    ).execute()

    mime_type = metadata.get("mimeType", "")

    if not mime_type.startswith("image/"):
        raise ValueError(
            "The requested Drive file is not an image."
        )

    content = service.files().get_media(
        fileId=file_id
    ).execute()

    if not isinstance(content, bytes):
        content = bytes(content)

    return content, mime_type


# ============================================================
# CREATE UNIQUE GOOGLE DRIVE FOLDER
# ============================================================

def create_unique_drive_folder(
    service,
    name: str,
    parent_folder_id: str,
) -> str:

    result = service.files().create(
        body={
            "name": safe_name(name),
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_folder_id],
        },
        fields="id,name,parents",
    ).execute()

    return result["id"]


# ============================================================
# GET GOOGLE DRIVE ITEM
# ============================================================

def get_drive_item(
    service,
    file_id: str,
) -> dict:

    return service.files().get(
        fileId=file_id,
        fields="id,name,mimeType,parents,trashed",
    ).execute()


# ============================================================
# MOVE FOLDER CONTENTS TO GOOGLE DRIVE TRASH
# ============================================================

def trash_drive_folder_contents(
    service,
    folder_id: str,
    exclude_folder_ids: set[str] | None = None,
) -> None:

    excluded = exclude_folder_ids or set()

    page_token = None

    while True:

        result = service.files().list(
            q=(
                f"'{folder_id}' in parents "
                "and trashed = false"
            ),
            spaces="drive",
            pageSize=1000,
            pageToken=page_token,
            fields=(
                "nextPageToken,"
                "files(id,name,mimeType)"
            ),
        ).execute()

        for item in result.get("files", []):

            item_id = item["id"]

            if item_id in excluded:
                continue

            mime_type = item.get("mimeType", "")

            if (
                mime_type
                == "application/vnd.google-apps.folder"
            ):

                trash_drive_folder_recursive(
                    service,
                    item_id,
                )

            else:

                service.files().update(
                    fileId=item_id,
                    body={"trashed": True},
                ).execute()

        page_token = result.get("nextPageToken")

        if not page_token:
            break


# ============================================================
# MOVE COMPLETE FOLDER TREE TO GOOGLE DRIVE TRASH
# ============================================================

def trash_drive_folder_recursive(
    service,
    folder_id: str,
) -> None:

    trash_drive_folder_contents(
        service,
        folder_id,
    )

    service.files().update(
        fileId=folder_id,
        body={"trashed": True},
    ).execute()


# ============================================================
# FIND PROJECT ROOT FROM DATASET FOLDER
# ============================================================

def get_dataset_project_root(
    service,
    dataset_folder_id: str,
) -> str:

    metadata = get_drive_item(
        service,
        dataset_folder_id,
    )

    # Dataset replacement folders use the dataset_ prefix.
    if metadata["name"].startswith("dataset_"):

        parents = metadata.get("parents", [])

        if not parents:
            raise RuntimeError(
                "Could not locate the project folder."
            )

        return parents[0]

    # Initial project uploads are stored directly in the
    # project folder.
    return dataset_folder_id