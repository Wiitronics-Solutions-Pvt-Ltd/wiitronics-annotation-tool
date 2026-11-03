
import io
import logging
from pathlib import PurePosixPath
from googleapiclient.http import MediaIoBaseUpload
from app.services.drive_storage import (
    find_or_create_folder,
    get_drive_service,
    get_drive_image_bytes,
    upload_bytes,
)

logger = logging.getLogger(__name__)

IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def get_project_annotation_folders(
    project_folder_id: str,
) -> dict[str, str]:
    """
    Ensure that a project has images and labels folders.

    Returns:
        {
            "images_folder_id": "...",
            "labels_folder_id": "..."
        }
    """
    service = get_drive_service()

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

    return {
        "images_folder_id": images_folder_id,
        "labels_folder_id": labels_folder_id,
    }


def list_project_images(images_folder_id: str) -> list[dict]:
    """List image files directly inside a project's images folder."""
    service = get_drive_service()
    images: list[dict] = []
    page_token = None

    while True:
        result = service.files().list(
            q=(
                f"'{images_folder_id}' in parents "
                "and trashed = false"
            ),
            spaces="drive",
            pageSize=1000,
            pageToken=page_token,
            orderBy="name",
            fields=(
                "nextPageToken,"
                "files(id,name,mimeType,size,webViewLink)"
            ),
        ).execute()

        for item in result.get("files", []):
            mime_type = item.get("mimeType", "")

            if not mime_type.startswith("image/"):
                continue

            images.append({
                "drive_file_id": item["id"],
                "filename": item["name"],
                "mime_type": mime_type,
                "size": int(item.get("size", 0)),
            })

        page_token = result.get("nextPageToken")
        if not page_token:
            break

    return images


def get_project_image(
    drive_file_id: str,
) -> tuple[bytes, str]:
    """Retrieve an image through the existing authenticated Drive service."""
    return get_drive_image_bytes(drive_file_id)


def _find_file_in_folder(
    service,
    filename: str,
    folder_id: str,
) -> str | None:
    """Find a non-trashed file by exact name in a Drive folder."""
    escaped_name = (
        filename.replace("\\", "\\\\")
        .replace("'", "\\'")
    )

    result = service.files().list(
        q=(
            f"name = '{escaped_name}' "
            f"and '{folder_id}' in parents "
            "and trashed = false"
        ),
        spaces="drive",
        pageSize=10,
        fields="files(id,name)",
    ).execute()

    matches = result.get("files", [])
    return matches[0]["id"] if matches else None


def save_yolo_label(
    labels_folder_id: str,
    image_filename: str,
    label_content: str,
) -> dict:
    """
    Create or replace the YOLO label file matching an image filename.

    Example:
        vehicle_001.jpg -> vehicle_001.txt
    """
    service = get_drive_service()

    label_filename = (
        PurePosixPath(image_filename).stem + ".txt"
    )

    content = label_content.encode("utf-8")
    existing_file_id = _find_file_in_folder(
        service,
        label_filename,
        labels_folder_id,
    )

    media = MediaIoBaseUpload(
        io.BytesIO(content),
        mimetype="text/plain",
        resumable=True,
    )

    if existing_file_id:
        result = service.files().update(
            fileId=existing_file_id,
            media_body=media,
            fields="id,name,size",
        ).execute()

        action = "updated"
    else:
        result = service.files().create(
            body={
                "name": label_filename,
                "mimeType": "text/plain",
                "parents": [labels_folder_id],
            },
            media_body=media,
            fields="id,name,size",
        ).execute()

        action = "created"

    return {
        "drive_file_id": result["id"],
        "filename": result["name"],
        "size": int(result.get("size", len(content))),
        "action": action,
    }


def upload_project_image(
    images_folder_id: str,
    filename: str,
    content: bytes,
    mime_type: str | None = None,
) -> str:
    """Upload an image into the project's images folder."""
    extension = PurePosixPath(filename).suffix.lower()
    resolved_mime_type = (
        mime_type
        or IMAGE_MIME_TYPES.get(extension)
        or "application/octet-stream"
    )

    return upload_bytes(
        get_drive_service(),
        filename,
        content,
        images_folder_id,
        resolved_mime_type,
    )
