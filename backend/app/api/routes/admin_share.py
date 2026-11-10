from pathlib import PurePosixPath
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import List
from sqlalchemy import text, bindparam
from app.db.session import engine
from app.api.routes.admin import require_admin
from app.services.drive_storage import get_drive_service, create_project_dataset_folders

router = APIRouter(prefix="/admin/projects", tags=["Admin Share Work"])

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"
}
DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"


class UserAllocation(BaseModel):
    user_id: int
    image_count: int = Field(gt=0)


class AssignmentRequest(BaseModel):
    allocations: List[UserAllocation]


def check_admin(request: Request):
    admin = require_admin(request)
    if not admin:
        raise HTTPException(status_code=401, detail="Admin authentication required.")
    return admin


def _drive_files_recursive(service, folder_id: str, relative_dir: str = ""):
    """Return image files in a Drive folder tree with stable relative-path ordering."""
    found = []
    page_token = None

    while True:
        response = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            spaces="drive",
            pageSize=1000,
            pageToken=page_token,
            orderBy="name",
            fields="nextPageToken,files(id,name,mimeType)",
        ).execute()

        for item in response.get("files", []):
            name = item.get("name", "")
            item_id = item.get("id")
            if not item_id or not name:
                continue

            if item.get("mimeType") == DRIVE_FOLDER_MIME:
                child_dir = f"{relative_dir}/{name}".strip("/")
                found.extend(
                    _drive_files_recursive(service, item_id, child_dir)
                )
            elif PurePosixPath(name).suffix.lower() in IMAGE_EXTENSIONS:
                relative_name = f"{relative_dir}/{name}".strip("/")
                found.append({
                    "drive_file_id": str(item_id),
                    "filename": name,
                    "relative_name": relative_name,
                })

        page_token = response.get("nextPageToken")
        if not page_token:
            break

    return found



def _sync_project_images_from_drive(project_id: int) -> int:
    """
    Synchronize all images from the project's Google Drive images folder
    into ADMIN_PROJECT_IMAGE_TABLE.

    Existing image records and assignments are preserved.
    Only newly discovered Drive images are inserted.
    """
    with engine.connect() as conn:
        project = conn.execute(text("""
            SELECT admin_project_id, storage_path
            FROM ADMIN_PROJECT_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id}).mappings().first()

        if not project:
            raise HTTPException(status_code=404, detail="Project not found.")

        dataset = conn.execute(text("""
            SELECT admin_dataset_id, storage_path
            FROM ADMIN_DATASET_TABLE
            WHERE admin_project_id = :project_id
            ORDER BY admin_dataset_id DESC
            LIMIT 1
        """), {"project_id": project_id}).mappings().first()

    if not dataset:
        raise HTTPException(
            status_code=409,
            detail="Project dataset record not found."
        )

    prefix = "Google Drive folder ID:"
    storage_path = (
        project["storage_path"] or dataset["storage_path"] or ""
    ).strip()

    if not storage_path.startswith(prefix):
        raise HTTPException(
            status_code=409,
            detail="Invalid Google Drive folder ID in storage_path."
        )

    root_folder_id = storage_path[len(prefix):].strip()

    if not root_folder_id:
        raise HTTPException(
            status_code=409,
            detail="Google Drive folder ID is empty."
        )

    try:
        service = get_drive_service()

        images_folder_id, _labels_folder_id = (
            create_project_dataset_folders(service, root_folder_id)
        )
        print("PROJECT ROOT ID:", root_folder_id)
        print("IMAGES FOLDER ID:", images_folder_id)

        root_info = service.files().get(
            fileId=root_folder_id,
            fields="id,name,mimeType,parents,trashed"
        ).execute()

        print("ROOT INFO:", root_info)

        children = service.files().list(
            q=f"'{root_folder_id}' in parents and trashed = false",
            spaces="drive",
            pageSize=100,
            fields="files(id,name,mimeType,parents)"
        ).execute()

        print("ROOT CHILDREN:", children.get("files", []))

        image_children = service.files().list(
            q=f"'{images_folder_id}' in parents and trashed = false",
            spaces="drive",
            pageSize=100,
            fields="files(id,name,mimeType,parents)"
        ).execute()

        print("IMAGE FOLDER CHILDREN:", image_children.get("files", []))
        drive_images = _drive_files_recursive(
            service, images_folder_id
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Could not read project images from Google Drive."
        ) from exc

    drive_images.sort(
        key=lambda item: item["relative_name"].casefold()
    )

    if not drive_images:
        raise HTTPException(
            status_code=409,
            detail="No images found in the Google Drive images folder."
        )

    try:
        with engine.begin() as conn:

            conn.execute(text("""
                SELECT admin_project_id
                FROM ADMIN_PROJECT_TABLE
                WHERE admin_project_id = :project_id
                FOR UPDATE
            """), {"project_id": project_id}).first()

            existing_rows = conn.execute(text("""
                SELECT drive_file_id, sequence_no
                FROM ADMIN_PROJECT_IMAGE_TABLE
                WHERE admin_project_id = :project_id
                ORDER BY sequence_no
            """), {"project_id": project_id}).mappings().all()

            existing_drive_ids = {
                str(row["drive_file_id"])
                for row in existing_rows
            }

            next_sequence = max(
                (int(row["sequence_no"]) for row in existing_rows),
                default=0
            ) + 1

            for item in drive_images:
                drive_id = str(item["drive_file_id"])

                if drive_id in existing_drive_ids:
                    continue

                conn.execute(text("""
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
                """), {
                    "project_id": project_id,
                    "dataset_id": int(dataset["admin_dataset_id"]),
                    "drive_file_id": drive_id,
                    "filename": item["filename"],
                    "sequence_no": next_sequence,
                })

                existing_drive_ids.add(drive_id)
                next_sequence += 1

            actual_count = int(conn.execute(text("""
                SELECT COUNT(*)
                FROM ADMIN_PROJECT_IMAGE_TABLE
                WHERE admin_project_id = :project_id
            """), {"project_id": project_id}).scalar() or 0)

            conn.execute(text("""
                UPDATE ADMIN_PROJECT_TABLE
                SET total_images = :total_images
                WHERE admin_project_id = :project_id
            """), {
                "total_images": actual_count,
                "project_id": project_id,
            })

            conn.execute(text("""
                UPDATE ADMIN_DATASET_TABLE
                SET file_count = :file_count,
                    status = 'ready'
                WHERE admin_dataset_id = :dataset_id
            """), {
                "file_count": actual_count,
                "dataset_id": int(dataset["admin_dataset_id"]),
            })

            return actual_count

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Could not synchronize Drive images with ADMIN_PROJECT_IMAGE_TABLE."
        ) from exc

@router.get("/{project_id}/share-work")
def get_share_work(project_id: int, request: Request):
    check_admin(request)

    with engine.connect() as conn:
        project = conn.execute(text("""
            SELECT
                admin_project_id,
                project_name,
                project_code,
                total_images
            FROM ADMIN_PROJECT_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id}).mappings().first()

        if not project:
            raise HTTPException(status_code=404, detail="Project not found.")

        stats = conn.execute(text("""
            SELECT
                COUNT(*) AS shared,
                COALESCE(SUM(
                    CASE WHEN status IN ('pending', 'in_progress')
                    THEN 1 ELSE 0 END
                ), 0) AS pending,
                COALESCE(SUM(
                    CASE WHEN status = 'completed'
                    THEN 1 ELSE 0 END
                ), 0) AS annotated,
                COUNT(DISTINCT user_id) AS annotators
            FROM ADMIN_ANNOTATION_IMAGE_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id}).mappings().first()

        actual_images = int(conn.execute(text("""
            SELECT COUNT(*)
            FROM ADMIN_PROJECT_IMAGE_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id}).scalar() or 0)

       
        assignments = conn.execute(text("""
    SELECT
        a.assignment_id,
        a.user_id,
        u.username,
        u.email,
        a.start_sequence,
        a.end_sequence,

        a.allocated_count AS image_count,
        a.released_count,

        COUNT(ai.admin_annotation_image_id) AS current_image_count,

        COALESCE(SUM(
            CASE
                WHEN ai.status = 'completed' THEN 1
                ELSE 0
            END
        ), 0) AS annotated_count,

        COALESCE(SUM(
            CASE
                WHEN ai.status IN ('pending', 'in_progress') THEN 1
                ELSE 0
            END
        ), 0) AS unannotated_count,

        a.status,
        a.assigned_at

    FROM ADMIN_PROJECT_ASSIGNMENT_TABLE a

    JOIN USER_TABLE u
        ON u.user_id = a.user_id

    LEFT JOIN ADMIN_ANNOTATION_IMAGE_TABLE ai
        ON ai.assignment_id = a.assignment_id
        AND ai.admin_project_id = a.admin_project_id
        AND ai.user_id = a.user_id

    WHERE a.admin_project_id = :project_id

    GROUP BY
        a.assignment_id,
        a.user_id,
        u.username,
        u.email,
        a.start_sequence,
        a.end_sequence,
        a.allocated_count,
        a.released_count,
        a.status,
        a.assigned_at

    ORDER BY a.assignment_id ASC
"""), {"project_id": project_id}).mappings().all()


    total_images = int(project["total_images"] or 0)
    shared = int(stats["shared"] or 0)
    annotated = int(stats["annotated"] or 0)

    return {
        "project": dict(project),
        "stats": {
            "total_images": total_images,
            "actual_image_rows": actual_images,
            "shared": shared,
            "pending": int(stats["pending"] or 0),
            "annotated": annotated,
            "unannotated": max(total_images - annotated, 0),
            "unassigned": max(actual_images - shared, 0),
            "annotators": int(stats["annotators"] or 0),
        },
        "assignments": [
            {
                **dict(row),
                "assigned_at": row["assigned_at"].isoformat()
                if row["assigned_at"] else None,
            }
            for row in assignments
        ],
    }


@router.get("/{project_id}/available-users")
def get_available_annotators(project_id: int, request: Request):
    check_admin(request)

    with engine.connect() as conn:
        exists = conn.execute(text("""
            SELECT admin_project_id
            FROM ADMIN_PROJECT_TABLE
            WHERE admin_project_id = :project_id
        """), {"project_id": project_id}).first()

        if not exists:
            raise HTTPException(status_code=404, detail="Project not found.")

        users = conn.execute(text("""
            SELECT
                u.user_id,
                u.username,
                u.email,
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM USER_SESSIONS s
                        WHERE s.user_id = u.user_id
                          AND s.revoked_at IS NULL
                          AND s.expires_at > UTC_TIMESTAMP(6)
                    )
                    THEN 1 ELSE 0
                END AS is_online
            FROM USER_TABLE u
            WHERE u.is_active = 1
            ORDER BY u.username ASC
        """)).mappings().all()

    return {"users": [dict(user) for user in users]}


@router.post("/{project_id}/assign")
def assign_project_images(
    project_id: int,
    payload: AssignmentRequest,
    request: Request,
):
    admin = check_admin(request)
    admin_id = int(admin["admin_id"])

    if not payload.allocations:
        raise HTTPException(
            status_code=400,
            detail="Add at least one annotator."
        )

    user_ids = [item.user_id for item in payload.allocations]

    if len(user_ids) != len(set(user_ids)):
        raise HTTPException(
            status_code=400,
            detail="Each annotator can appear only once per allocation request."
        )

    _sync_project_images_from_drive(project_id)

    with engine.begin() as conn:

        project = conn.execute(text("""
            SELECT admin_project_id
            FROM ADMIN_PROJECT_TABLE
            WHERE admin_project_id = :project_id
            FOR UPDATE
        """), {
            "project_id": project_id
        }).mappings().first()

        if not project:
            raise HTTPException(
                status_code=404,
                detail="Project not found."
            )

        active_users = conn.execute(
            text("""
                SELECT user_id
                FROM USER_TABLE
                WHERE is_active = 1
                  AND user_id IN :user_ids
            """).bindparams(
                bindparam("user_ids", expanding=True)
            ),
            {"user_ids": user_ids}
        ).all()

        active_ids = {int(row[0]) for row in active_users}
        invalid_ids = set(user_ids) - active_ids

        if invalid_ids:
            raise HTTPException(
                status_code=400,
                detail=f"Inactive or invalid user IDs: {sorted(invalid_ids)}"
            )

        image_rows = conn.execute(text("""
            SELECT image_id, sequence_no
            FROM ADMIN_PROJECT_IMAGE_TABLE
            WHERE admin_project_id = :project_id
            ORDER BY sequence_no ASC
        """), {
            "project_id": project_id
        }).mappings().all()

        if not image_rows:
            raise HTTPException(
                status_code=409,
                detail="No image records are available for assignment."
            )

        sequences = [int(row["sequence_no"]) for row in image_rows]

        if len(sequences) != len(set(sequences)):
            raise HTTPException(
                status_code=409,
                detail="Duplicate image sequence numbers found."
            )

        assigned_rows = conn.execute(text("""
            SELECT image_id
            FROM ADMIN_ANNOTATION_IMAGE_TABLE
            WHERE admin_project_id = :project_id
        """), {
            "project_id": project_id
        }).all()

        already_assigned = {
            int(row[0]) for row in assigned_rows
        }

        unassigned = [
            row for row in image_rows
            if int(row["image_id"]) not in already_assigned
        ]

        requested_total = sum(
            item.image_count for item in payload.allocations
        )

        if requested_total > len(unassigned):
            raise HTTPException(
                status_code=400,
                detail=f"Only {len(unassigned)} unassigned images remain."
            )

        created = []
        cursor = 0

        for allocation in payload.allocations:

            selected = unassigned[
                cursor:cursor + allocation.image_count
            ]

            if len(selected) != allocation.image_count:
                raise HTTPException(
                    status_code=409,
                    detail="Could not complete the requested allocation."
                )

            sequences_for_user = [
                int(row["sequence_no"]) for row in selected
            ]

            start_sequence = min(sequences_for_user)
            end_sequence = max(sequences_for_user)

            result = conn.execute(text("""
                INSERT INTO ADMIN_PROJECT_ASSIGNMENT_TABLE
                    (
                        admin_project_id,
                        user_id,
                        start_sequence,
                        end_sequence,
                        assigned_by_admin_id,
                        status,
                        allocated_count,
                        released_count
                    )
                VALUES
                    (
                        :project_id,
                        :user_id,
                        :start_sequence,
                        :end_sequence,
                        :admin_id,
                        'assigned',
                        :image_count,
                        0
                    )
            """), {
                "project_id": project_id,
                "user_id": allocation.user_id,
                "start_sequence": start_sequence,
                "end_sequence": end_sequence,
                "admin_id": admin_id,
                "image_count": allocation.image_count
            })

            assignment_id = int(result.lastrowid)

            for image in selected:
                conn.execute(text("""
                    INSERT INTO ADMIN_ANNOTATION_IMAGE_TABLE
                        (
                            admin_project_id,
                            image_id,
                            user_id,
                            assignment_id,
                            status,
                            annotation_count
                        )
                    VALUES
                        (
                            :project_id,
                            :image_id,
                            :user_id,
                            :assignment_id,
                            'pending',
                            0
                        )
                """), {
                    "project_id": project_id,
                    "image_id": image["image_id"],
                    "user_id": allocation.user_id,
                    "assignment_id": assignment_id
                })

            created.append({
                "assignment_id": assignment_id,
                "user_id": allocation.user_id,
                "start_sequence": start_sequence,
                "end_sequence": end_sequence,
                "image_count": allocation.image_count
            })

            cursor += allocation.image_count

    return {
        "message": "Images assigned successfully.",
        "assignments": created
    }

