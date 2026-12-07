import hashlib
import os
import secrets
from datetime import datetime, timedelta
from argon2 import PasswordHasher
from argon2.exceptions import (
    InvalidHashError,
    VerificationError,
    VerifyMismatchError,
)
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.db.session import engine
from app.services.otp_service import (
    request_password_reset_otp,
    verify_password_reset_otp,
    reset_user_password,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])
password_hasher = PasswordHasher()

SESSION_COOKIE = "wiitronics_session"
SESSION_DAYS = 7
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    identifier: str = Field(min_length=1, max_length=254)
    password: str = Field(min_length=1, max_length=128)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class VerifyOtpRequest(BaseModel):
    email: EmailStr
    otp_code: str = Field(min_length=6, max_length=6)


class ResetPasswordRequest(BaseModel):
    email: EmailStr
    reset_token: str = Field(min_length=10)
    new_password: str = Field(min_length=8, max_length=128)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_authenticated_user(request: Request):
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    token_hash = hash_session_token(token)

    try:
        with engine.connect() as connection:
            session = connection.execute(
                text("""
                    SELECT u.user_id, u.username, u.email, u.is_active
                    FROM user_sessions s
                    JOIN user_table u ON u.user_id = s.user_id
                    WHERE s.session_id_hash = :token_hash
                      AND s.expires_at > UTC_TIMESTAMP(6)
                      AND s.revoked_at IS NULL
                """),
                {"token_hash": token_hash},
            ).mappings().first()
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Authentication service unavailable",
        )

    if not session or not session["is_active"]:
        raise HTTPException(status_code=401, detail="Session expired or invalid")

    return {
        "user_id": session["user_id"],
        "username": session["username"],
        "email": session["email"],
    }


@router.post("/register", status_code=201)
def register(data: RegisterRequest):
    username = data.username.strip()
    email = str(data.email).strip().lower()

    if not username or not email:
        raise HTTPException(status_code=422, detail="Username and email are required")

    password_hash = password_hasher.hash(data.password)

    try:
        with engine.begin() as connection:
            result = connection.execute(
                text("""
                    INSERT INTO user_table (username, email, password_hash)
                    VALUES (:username, :email, :password_hash)
                """),
                {
                    "username": username,
                    "email": email,
                    "password_hash": password_hash,
                },
            )
            user_id = result.lastrowid

        return {
            "message": "Registration successful",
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
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Database service unavailable")


@router.post("/login")
def login(data: LoginRequest, request: Request, response: Response):
    identifier = data.identifier.strip()

    try:
        with engine.begin() as connection:
            user = connection.execute(
                text("""
                    SELECT user_id, username, email, password_hash, is_active
                    FROM user_table
                    WHERE username = :identifier OR email = :email
                    LIMIT 1
                """),
                {
                    "identifier": identifier,
                    "email": identifier.lower(),
                },
            ).mappings().first()

            if not user or not user["is_active"]:
                raise HTTPException(
                    status_code=401,
                    detail="Invalid username/email or password",
                )

            try:
                password_hasher.verify(user["password_hash"], data.password)
            except (VerifyMismatchError, VerificationError, InvalidHashError):
                raise HTTPException(
                    status_code=401,
                    detail="Invalid username/email or password",
                )

            token = secrets.token_urlsafe(32)
            token_hash = hash_session_token(token)
            expires_at = datetime.utcnow() + timedelta(days=SESSION_DAYS)

            connection.execute(
                text("""
                    UPDATE user_sessions
                    SET revoked_at = UTC_TIMESTAMP(6)
                    WHERE user_id = :user_id
                      AND revoked_at IS NULL
                """),
                {"user_id": user["user_id"]},
            )

            connection.execute(
                text("""
                    INSERT INTO user_sessions
                        (session_id_hash, user_id, expires_at)
                    VALUES (:token_hash, :user_id, :expires_at)
                """),
                {
                    "token_hash": token_hash,
                    "user_id": user["user_id"],
                    "expires_at": expires_at,
                },
            )

            connection.execute(
                text("""
                    UPDATE user_table
                    SET last_login = UTC_TIMESTAMP(6)
                    WHERE user_id = :user_id
                """),
                {"user_id": user["user_id"]},
            )

        response.set_cookie(
            key=SESSION_COOKIE,
            value=token,
            httponly=True,
            secure=COOKIE_SECURE,
            samesite="lax",
            max_age=SESSION_DAYS * 24 * 60 * 60,
            path="/",
        )

        return {
            "message": "Login successful",
            "user": {
                "user_id": user["user_id"],
                "username": user["username"],
                "email": user["email"],
            },
        }

    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Authentication service unavailable",
        )


@router.get("/me")
def me(request: Request):
    user = get_authenticated_user(request)
    return {"user": user}


@router.post("/logout")
def logout(request: Request, response: Response):
    return _revoke_current_session(request, response, message="Logged out successfully")


@router.post("/tab-close")
def tab_close(request: Request, response: Response):
    return _revoke_current_session(request, response, message="Session closed")


def _revoke_current_session(
    request: Request,
    response: Response,
    message: str,
):
    token = request.cookies.get(SESSION_COOKIE)

    if token:
        try:
            with engine.begin() as connection:
                connection.execute(
                    text("""
                        UPDATE user_sessions
                        SET revoked_at = UTC_TIMESTAMP(6)
                        WHERE session_id_hash = :token_hash
                          AND revoked_at IS NULL
                    """),
                    {"token_hash": hash_session_token(token)},
                )
        except SQLAlchemyError:
            if message == "Logged out successfully":
                raise HTTPException(status_code=503, detail="Could not end session")

    response.delete_cookie(
        key=SESSION_COOKIE,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
    )
    return {"message": message}


# ---------------------------------------------------------
# Password Reset / Change Password via Email OTP Endpoints
# ---------------------------------------------------------

@router.post("/forgot-password/send-otp")
def send_otp_endpoint(data: ForgotPasswordRequest):
    return request_password_reset_otp(str(data.email))


@router.post("/forgot-password/verify-otp")
def verify_otp_endpoint(data: VerifyOtpRequest):
    return verify_password_reset_otp(str(data.email), data.otp_code)


@router.post("/forgot-password/reset")
def reset_password_endpoint(data: ResetPasswordRequest):
    return reset_user_password(str(data.email), data.reset_token, data.new_password)
