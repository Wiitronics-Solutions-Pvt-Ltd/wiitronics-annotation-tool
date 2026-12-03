import json
import logging
import os
import secrets
import shutil
import smtplib
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, Optional

from argon2 import PasswordHasher
from dotenv import load_dotenv
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.db.session import engine

logger = logging.getLogger(__name__)
password_hasher = PasswordHasher()


# =====================================================================
# IN-MEMORY OTP STORE (No database table used for OTPs)
# =====================================================================
@dataclass
class PendingReset:
    otp_code: str
    otp_expires_at: datetime
    reset_token: Optional[str] = None
    token_expires_at: Optional[datetime] = None
    is_verified: bool = False


_in_memory_reset_store: Dict[str, PendingReset] = {}
_store_lock = threading.Lock()


def _cleanup_expired_resets():
    """Remove expired reset records from memory."""
    now = datetime.utcnow()
    with _store_lock:
        to_delete = []
        for email, rec in _in_memory_reset_store.items():
            if rec.token_expires_at and now > rec.token_expires_at:
                to_delete.append(email)
            elif not rec.token_expires_at and now > rec.otp_expires_at:
                to_delete.append(email)
        for email in to_delete:
            _in_memory_reset_store.pop(email, None)


# =====================================================================
# EMAIL DISPATCH VIA NODEMAILER (with smtplib fallback)
# =====================================================================
def _get_smtp_settings():
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=True)

    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "587").strip() or 587)
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "").strip().strip('"').strip("'")
    from_email = os.getenv("SMTP_FROM", user or "noreply@wiitronics.com").strip()
    return host, port, user, password, from_email


def _build_email_contents(otp_code: str):
    text_content = f"""Hello,

You requested a password reset for your Wiitronics workspace account.
Your 6-digit verification code (OTP) is:

    {otp_code}

This code is valid for 10 minutes. If you did not request this, please ignore this email.

— Wiitronics Security Team
"""

    html_content = f"""<!DOCTYPE html>
<html>
<head>
  <style>
    body {{ font-family: Inter, Arial, sans-serif; background-color: #f4f6fa; margin: 0; padding: 20px; }}
    .card {{ max-width: 480px; margin: 0 auto; background: #ffffff; border-radius: 12px; padding: 32px; border: 1px solid #e2e8f0; }}
    .brand {{ font-size: 18px; font-weight: 800; color: #2867d8; letter-spacing: 1px; }}
    .title {{ font-size: 20px; font-weight: 700; color: #1e293b; margin: 20px 0 8px; }}
    .subtitle {{ color: #64748b; font-size: 14px; line-height: 1.5; }}
    .otp-box {{ background: #f0f4ff; border: 1px dashed #2867d8; border-radius: 8px; padding: 18px; text-align: center; margin: 24px 0; }}
    .otp-code {{ font-size: 32px; font-weight: 800; letter-spacing: 6px; color: #1e40af; font-family: monospace; }}
    .footer {{ font-size: 12px; color: #94a3b8; text-align: center; margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="card">
    <div class="brand">WIITRONICS</div>
    <div class="title">Password Reset Code</div>
    <div class="subtitle">Use the verification code below to reset your workspace account password:</div>
    <div class="otp-box">
      <div class="otp-code">{otp_code}</div>
    </div>
    <div class="subtitle">This code will expire in <strong>10 minutes</strong>. Never share this code with anyone.</div>
    <div class="footer">© {datetime.now().year} Wiitronics Solutions. All rights reserved.</div>
  </div>
</body>
</html>"""
    return text_content, html_content


def send_otp_email(to_email: str, otp_code: str) -> bool:
    """
    Sends OTP using Nodemailer via Node.js script.
    Falls back to Python native smtplib if node/nodemailer is not available.
    Notice: Under NO circumstances is the OTP logged or printed to console.
    """
    host, port, user, password, from_email = _get_smtp_settings()
    if not host or not user or not password:
        logger.warning("SMTP credentials not configured in backend/.env")
        return False

    subject = "Wiitronics - Password Reset Verification Code"
    text_content, html_content = _build_email_contents(otp_code)

    # 1. Try Nodemailer if Node is available
    node_bin = shutil.which("node")
    mailer_script = Path(__file__).resolve().parents[2] / "mailer.cjs"

    if node_bin and mailer_script.exists():
        try:
            payload = json.dumps({
                "to": to_email,
                "subject": subject,
                "text": text_content,
                "html": html_content,
            })
            res = subprocess.run(
                [node_bin, str(mailer_script)],
                input=payload,
                text=True,
                capture_output=True,
                timeout=15,
            )
            if res.returncode == 0:
                logger.info("Successfully sent OTP email via Nodemailer to %s", to_email)
                return True
            else:
                logger.warning("Nodemailer dispatch failed: %s. Attempting smtplib fallback.", res.stderr.strip())
        except Exception as exc:
            logger.warning("Nodemailer process error (%s). Falling back to smtplib.", exc)

    # 2. Native smtplib fallback
    clean_password = password.replace(" ", "")
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = f"Wiitronics Workspace <{from_email}>"
        msg["To"] = to_email
        msg.attach(MIMEText(text_content, "plain"))
        msg.attach(MIMEText(html_content, "html"))

        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=12) as server:
                server.login(user, clean_password)
                server.sendmail(from_email, [to_email], msg.as_string())
        else:
            with smtplib.SMTP(host, port, timeout=12) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(user, clean_password)
                server.sendmail(from_email, [to_email], msg.as_string())

        logger.info("Successfully sent OTP email via smtplib to %s", to_email)
        return True
    except Exception as exc:
        logger.warning("Failed to deliver OTP email via smtplib: %s", exc)
        return False


# =====================================================================
# API ENDPOINT SERVICES
# =====================================================================
def request_password_reset_otp(email: str) -> dict:
    clean_email = email.strip().lower()
    _cleanup_expired_resets()

    # 1. Verify user exists and is active in user_table
    try:
        with engine.connect() as conn:
            user = conn.execute(
                text("""
                    SELECT user_id, username, is_active
                    FROM user_table
                    WHERE email = :email
                    LIMIT 1
                """),
                {"email": clean_email},
            ).mappings().first()
    except SQLAlchemyError as exc:
        logger.exception("Database error checking user email: %s", exc)
        raise HTTPException(status_code=503, detail="Database service unavailable") from exc

    if not user:
        raise HTTPException(
            status_code=404,
            detail="No account found with this email address. Please contact your workspace administrator.",
        )

    if not user["is_active"]:
        raise HTTPException(
            status_code=403,
            detail="This account has been deactivated. Please contact your administrator.",
        )

    # 2. Generate 6-digit random code and store IN MEMORY only
    otp_code = f"{secrets.randbelow(900000) + 100000}"
    expires_at = datetime.utcnow() + timedelta(minutes=10)

    with _store_lock:
        _in_memory_reset_store[clean_email] = PendingReset(
            otp_code=otp_code,
            otp_expires_at=expires_at,
            is_verified=False,
        )

    # 3. Dispatch Email
    email_delivered = send_otp_email(clean_email, otp_code)

    if not email_delivered:
        raise HTTPException(
            status_code=502,
            detail="Failed to send verification email. Please verify your mail configuration.",
        )

    return {
        "message": f"Verification code sent to {clean_email}.",
        "email": clean_email,
        "email_delivered": True,
    }


def verify_password_reset_otp(email: str, otp_code: str) -> dict:
    clean_email = email.strip().lower()
    clean_otp = otp_code.strip()
    _cleanup_expired_resets()

    with _store_lock:
        record = _in_memory_reset_store.get(clean_email)

        if not record or record.otp_code != clean_otp:
            raise HTTPException(
                status_code=400,
                detail="Invalid verification code. Please check your email and try again.",
            )

        if record.is_verified:
            raise HTTPException(
                status_code=400,
                detail="This code has already been verified. Please proceed with password update.",
            )

        if datetime.utcnow() > record.otp_expires_at:
            _in_memory_reset_store.pop(clean_email, None)
            raise HTTPException(
                status_code=400,
                detail="Verification code has expired. Please request a new code.",
            )

        # Generate one-time reset token valid for 15 minutes
        reset_token = secrets.token_urlsafe(32)
        record.is_verified = True
        record.reset_token = reset_token
        record.token_expires_at = datetime.utcnow() + timedelta(minutes=15)

    return {
        "message": "Verification successful.",
        "reset_token": reset_token,
    }


def reset_user_password(email: str, reset_token: str, new_password: str) -> dict:
    clean_email = email.strip().lower()

    if len(new_password) < 8:
        raise HTTPException(
            status_code=422,
            detail="New password must be at least 8 characters.",
        )

    with _store_lock:
        record = _in_memory_reset_store.get(clean_email)

        if (
            not record
            or not record.is_verified
            or record.reset_token != reset_token
        ):
            raise HTTPException(
                status_code=400,
                detail="Invalid or expired reset session. Please request a new OTP.",
            )

        if record.token_expires_at and datetime.utcnow() > record.token_expires_at:
            _in_memory_reset_store.pop(clean_email, None)
            raise HTTPException(
                status_code=400,
                detail="Password reset session expired. Please start again.",
            )

    try:
        with engine.begin() as conn:
            # 1. Update password hash in user_table
            new_hash = password_hasher.hash(new_password)
            conn.execute(
                text("""
                    UPDATE user_table
                    SET password_hash = :new_hash
                    WHERE email = :email
                """),
                {"new_hash": new_hash, "email": clean_email},
            )

            # 2. Revoke active sessions for security
            conn.execute(
                text("""
                    UPDATE user_sessions
                    SET revoked_at = UTC_TIMESTAMP(6)
                    WHERE user_id = (SELECT user_id FROM user_table WHERE email = :email)
                      AND revoked_at IS NULL
                """),
                {"email": clean_email},
            )

        # 3. Clean up OTP record from memory
        with _store_lock:
            _in_memory_reset_store.pop(clean_email, None)

        return {
            "message": "Password updated successfully. You can now sign in with your new credentials."
        }

    except HTTPException:
        raise
    except SQLAlchemyError as exc:
        logger.exception("Database error resetting password: %s", exc)
        raise HTTPException(status_code=503, detail="Database service unavailable") from exc
