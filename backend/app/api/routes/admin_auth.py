import hashlib

from fastapi import HTTPException, Request
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine

ADMIN_COOKIE = "wiitronics_admin_session"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def require_admin(request: Request) -> dict:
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