
import getpass

from argon2 import PasswordHasher
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.db.session import engine

username = input("Admin username [wiitronics]: ").strip() or "wiitronics"
email = input("Admin email address: ").strip().lower()
password = getpass.getpass("Choose a NEW private admin password: ")

if len(password) < 12 or len(password) > 128:
    raise SystemExit("Use a password between 12 and 128 characters.")

if not email or "@" not in email:
    raise SystemExit("Enter a valid email address.")

password_hash = PasswordHasher().hash(password)

try:
    with engine.begin() as connection:
        connection.execute(
            text("""
                INSERT INTO ADMIN_TABLE
                    (username, email, password_hash, is_active)
                VALUES
                    (:username, :email, :password_hash, TRUE)
            """),
            {
                "username": username,
                "email": email,
                "password_hash": password_hash,
            },
        )
    print("Admin account created successfully.")
except IntegrityError:
    print("That admin username or email already exists. No account was created.")
