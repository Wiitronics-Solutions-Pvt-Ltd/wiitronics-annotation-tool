from __future__ import annotations
import logging
import os
import re
from pathlib import Path
from argon2 import PasswordHasher
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError
from app.db.session import engine

logger = logging.getLogger(__name__)
MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_hasher = PasswordHasher()

DEFAULT_ADMIN = {
    "username": os.getenv("DEFAULT_ADMIN_USERNAME", "wiitro").strip(),
    "email": os.getenv("DEFAULT_ADMIN_EMAIL", "mithunamalini1409@gmail.com").strip().lower(),
    "password": os.getenv("DEFAULT_ADMIN_PASSWORD", "wiitronics@2026"),
}

DEFAULT_USER = {
    "username": os.getenv("DEFAULT_USER_USERNAME", "mithuna").strip(),
    "email": os.getenv("DEFAULT_USER_EMAIL", "mithunapersonal@gmail.com").strip().lower(),
    "password": os.getenv("DEFAULT_USER_PASSWORD", "12345678"),
}


def _quote_mysql_identifier(name: str) -> str:
    """Validate and backtick-quote a MySQL database identifier."""
    cleaned = name.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9_$-]+", cleaned):
        raise ValueError(f"Unsafe or invalid MySQL database name: {name!r}")
    return f"`{cleaned}`"


def _build_server_url(username: str, password: str) -> URL:
    """Create a MySQL connection URL without selecting a default database."""
    return URL.create(
        drivername="mysql+pymysql",
        username=username,
        password=password,
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        query={"charset": "utf8mb4"},
    )


def ensure_database_exists() -> None:
    """Create the target MySQL database if missing (using DB_USER or optional DB_ADMIN_*)."""
    db_name = os.environ["DB_NAME"].strip()
    quoted_db = _quote_mysql_identifier(db_name)
    db_user = os.environ["DB_USER"].strip()
    db_password = os.environ["DB_PASSWORD"]

    create_db_sql = (
        f"CREATE DATABASE IF NOT EXISTS {quoted_db} "
        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
    )

    server_engine = create_engine(_build_server_url(db_user, db_password), pool_pre_ping=True)
    try:
        with server_engine.begin() as connection:
            connection.execute(text(create_db_sql))
        logger.info("Verified/created database '%s'", db_name)
        return
    except SQLAlchemyError as user_err:
        admin_user = os.getenv("DB_ADMIN_USER", "").strip()
        admin_password = os.getenv("DB_ADMIN_PASSWORD")
        if not admin_user or admin_password is None:
            raise user_err

        logger.warning(
            "Could not create/verify database '%s' as '%s' (%s); retrying with DB_ADMIN_USER '%s'.",
            db_name,
            db_user,
            user_err,
            admin_user,
        )
        admin_engine = create_engine(
            _build_server_url(admin_user, admin_password),
            pool_pre_ping=True,
        )
        try:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", db_user):
                raise ValueError(f"Unsafe or invalid MySQL username: {db_user!r}")
            with admin_engine.begin() as connection:
                connection.execute(text(create_db_sql))
                for host in ("localhost", "%"):
                    connection.execute(
                        text(
                            f"CREATE USER IF NOT EXISTS '{db_user}'@'{host}' "
                            "IDENTIFIED BY :db_password"
                        ),
                        {"db_password": db_password},
                    )
                    connection.execute(
                        text(f"GRANT ALL PRIVILEGES ON {quoted_db}.* TO '{db_user}'@'{host}'")
                    )
                connection.execute(text("FLUSH PRIVILEGES"))
            logger.info(
                "Bootstrapped database '%s' and user '%s' via DB_ADMIN_USER.",
                db_name,
                db_user,
            )
        finally:
            admin_engine.dispose()
    finally:
        server_engine.dispose()


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a migration SQL script into non-empty statements, stripping line comments."""
    cleaned_lines = [
        line for line in sql_text.splitlines() if not line.strip().startswith("--")
    ]
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def run_migrations() -> None:
    """Apply all unapplied .sql schema files inside backend/app/db/migrations."""
    if not MIGRATIONS_DIR.exists():
        logger.warning("Migrations directory does not exist: %s", MIGRATIONS_DIR)
        return

    sql_files = sorted(
        p for p in MIGRATIONS_DIR.glob("*.sql") if not p.name.startswith("002_mysql_hosts")
    )
    if not sql_files:
        return

    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(128) NOT NULL PRIMARY KEY,
                    applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )
        )

        applied = {
            row[0]
            for row in connection.execute(
                text("SELECT version FROM schema_migrations")
            ).all()
        }

        for sql_file in sql_files:
            version = sql_file.name
            if version in applied:
                continue

            statements = _split_sql_statements(sql_file.read_text(encoding="utf-8"))
            for statement in statements:
                connection.execute(text(statement))

            connection.execute(
                text("INSERT IGNORE INTO schema_migrations (version) VALUES (:version)"),
                {"version": version},
            )
            logger.info("Applied database migration: %s", version)


def seed_default_accounts() -> None:
    """Seed the default admin and default user rows if missing."""
    with engine.begin() as connection:
        existing_admin = connection.execute(
            text(
                """
                SELECT admin_id
                FROM admin_table
                WHERE username = :username OR email = :email
                LIMIT 1
                """
            ),
            {
                "username": DEFAULT_ADMIN["username"],
                "email": DEFAULT_ADMIN["email"],
            },
        ).first()

        if not existing_admin:
            connection.execute(
                text(
                    """
                    INSERT INTO admin_table (username, email, password_hash, is_active)
                    VALUES (:username, :email, :password_hash, TRUE)
                    """
                ),
                {
                    "username": DEFAULT_ADMIN["username"],
                    "email": DEFAULT_ADMIN["email"],
                    "password_hash": _hasher.hash(DEFAULT_ADMIN["password"]),
                },
            )
            logger.info("Seeded default admin account: %s", DEFAULT_ADMIN["username"])

        existing_user = connection.execute(
            text(
                """
                SELECT user_id
                FROM user_table
                WHERE username = :username OR email = :email
                LIMIT 1
                """
            ),
            {
                "username": DEFAULT_USER["username"],
                "email": DEFAULT_USER["email"],
            },
        ).first()

        if not existing_user:
            connection.execute(
                text(
                    """
                    INSERT INTO user_table (username, email, password_hash, is_active)
                    VALUES (:username, :email, :password_hash, TRUE)
                    """
                ),
                {
                    "username": DEFAULT_USER["username"],
                    "email": DEFAULT_USER["email"],
                    "password_hash": _hasher.hash(DEFAULT_USER["password"]),
                },
            )
            logger.info("Seeded default user account: %s", DEFAULT_USER["username"])


def run_migrations_and_seed() -> None:
    """Ensure DB exists, then execute schema migrations and idempotent default seeding."""
    try:
        ensure_database_exists()
        run_migrations()
        seed_default_accounts()
    except SQLAlchemyError:
        logger.exception("Database migration/seeding failed during startup")
        raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_migrations_and_seed()
    print("Database migrations and seeding completed successfully.")
