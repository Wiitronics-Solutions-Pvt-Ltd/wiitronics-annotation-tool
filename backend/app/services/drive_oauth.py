
import json
import logging
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import RedirectResponse
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BACKEND_DIR / ".env")

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/drive/oauth",
    tags=["Google Drive OAuth"],
)

CLIENT_FILE_VALUE = os.getenv("GOOGLE_OAUTH_CLIENT_FILE")
TOKEN_FILE_VALUE = os.getenv("GOOGLE_OAUTH_TOKEN_FILE")

REDIRECT_URI = os.getenv(
    "GOOGLE_OAUTH_REDIRECT_URI",
    "http://127.0.0.1:8000/drive/oauth/callback",
)

SCOPES = ["https://www.googleapis.com/auth/drive"]

SECRETS_DIR = BACKEND_DIR / "secrets"
STATE_FILE = SECRETS_DIR / "oauth-state.json"


def _configured_path(value: str | None) -> Path | None:
    """Resolve a configured path, relative to backend if necessary."""
    if not value:
        return None

    path = Path(value).expanduser()

    if not path.is_absolute():
        path = BACKEND_DIR / path

    return path.resolve()


def _client_path() -> Path:
    path = _configured_path(CLIENT_FILE_VALUE)

    if path is None or not path.is_file():
        raise HTTPException(
            status_code=500,
            detail=(
                "OAuth client JSON was not found. "
                "Check GOOGLE_OAUTH_CLIENT_FILE in backend/.env."
            ),
        )

    return path


def _token_path() -> Path:
    path = _configured_path(TOKEN_FILE_VALUE)

    if path is None:
        raise HTTPException(
            status_code=500,
            detail=(
                "GOOGLE_OAUTH_TOKEN_FILE is missing "
                "from backend/.env."
            ),
        )

    return path


def _validate_config() -> None:
    """Validate OAuth configuration without exposing secrets."""
    client_path = _client_path()
    _token_path()

    try:
        with client_path.open("r", encoding="utf-8") as file:
            config = json.load(file)

        web_config = config.get("web")

        if not isinstance(web_config, dict):
            raise ValueError(
                "The JSON is not a Web application OAuth client."
            )

        required_fields = (
            "client_id",
            "client_secret",
            "auth_uri",
            "token_uri",
        )

        if any(not web_config.get(field) for field in required_fields):
            raise ValueError(
                "The OAuth client JSON is missing required fields."
            )

        if not REDIRECT_URI:
            raise ValueError("OAuth redirect URI is empty.")

    except HTTPException:
        raise
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.error(
            "Invalid Google OAuth configuration: %s",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail=(
                "OAuth client configuration is invalid. "
                "Download the correct Web application client JSON "
                "and verify the backend/.env paths."
            ),
        ) from exc


def _new_flow(state: str | None = None) -> Flow:
    """Build an OAuth flow using the configured redirect URI."""
    _validate_config()

    flow = Flow.from_client_secrets_file(
        str(_client_path()),
        scopes=SCOPES,
        state=state,
    )

    flow.redirect_uri = REDIRECT_URI
    return flow



def _save_state(state: str, code_verifier: str | None) -> None:
    SECRETS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps({
            "state": state,
            "code_verifier": code_verifier,
        }),
        encoding="utf-8",
    )

    try:
        os.chmod(STATE_FILE, 0o600)
    except OSError as exc:
        logger.debug("Could not restrict permissions on OAuth state file: %s", exc)


def _read_state() -> dict | None:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        return data
    except (OSError, json.JSONDecodeError):
        return None


def _clear_state() -> None:
    try:
        STATE_FILE.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not remove temporary OAuth state file.")


def _save_credentials(credentials: Credentials) -> None:
    """Save OAuth credentials to the configured token file."""
    token_path = _token_path()
    token_path.parent.mkdir(parents=True, exist_ok=True)

    token_path.write_text(
        credentials.to_json(),
        encoding="utf-8",
    )

    try:
        os.chmod(token_path, 0o600)
    except OSError as exc:
        logger.debug("Could not restrict permissions on OAuth token file: %s", exc)


def _load_credentials() -> Credentials | None:
    """Load credentials and refresh the access token if needed."""
    token_path = _token_path()

    if not token_path.is_file():
        return None

    credentials = Credentials.from_authorized_user_file(
        str(token_path),
        scopes=SCOPES,
    )

    if credentials.expired:
        if not credentials.refresh_token:
            return None

        credentials.refresh(GoogleRequest())
        _save_credentials(credentials)

    if not credentials.valid:
        return None

    return credentials



@router.get("/start")
def start_google_oauth():
    """Begin Google Drive authorization with PKCE."""
    flow = _new_flow()
    state = secrets.token_urlsafe(32)

    authorization_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
        state=state,
        code_challenge_method="S256",
    )

    _save_state(state, flow.code_verifier)

    return RedirectResponse(
        url=authorization_url,
        status_code=302,
    )


@router.get("/callback")
def google_oauth_callback(
    code: str | None = Query(default=None),
    state: str | None = Query(default=None),
    error: str | None = Query(default=None),
):
    """Exchange Google's authorization code for credentials."""
    _validate_config()

    if error:
        _clear_state()
        logger.warning(
            "Google authorization was not completed: %s",
            error,
        )
        raise HTTPException(
            status_code=400,
            detail=(
                f"Google authorization was not completed: {error}. "
                "Start a new authorization attempt."
            ),
        )

    if not code or not state:
        raise HTTPException(
            status_code=400,
            detail=(
                "Google did not return the authorization code "
                "and state. Start again at /drive/oauth/start."
            ),
        )

    saved_state = _read_state()

    if (
        not isinstance(saved_state, dict)
        or not isinstance(saved_state.get("state"), str)
        or not secrets.compare_digest(
            state,
            saved_state["state"],
        )
    ):
        _clear_state()
        raise HTTPException(
            status_code=400,
            detail=(
                "OAuth state is missing or invalid. "
                "Open /drive/oauth/start and authorize again. "
                "Do not reuse an old callback URL."
            ),
        )

    code_verifier = saved_state.get("code_verifier")

    _clear_state()

    if not isinstance(code_verifier, str) or not code_verifier:
        raise HTTPException(
            status_code=400,
            detail=(
                "The OAuth PKCE verifier is missing. "
                "Start a fresh authorization attempt at "
                "/drive/oauth/start."
            ),
        )

    try:
        flow = _new_flow(state=state)
        flow.code_verifier = code_verifier
        flow.fetch_token(code=code)

        credentials = flow.credentials

        if credentials is None or not credentials.valid:
            raise RuntimeError(
                "Google returned credentials that are not valid."
            )

        if not credentials.refresh_token:
            logger.warning(
                "Google returned no refresh token. "
                "Future access may require authorization again."
            )

        _save_credentials(credentials)

        logger.info(
            "Google Drive OAuth authorization succeeded."
        )

        return {
            "status": "authorized",
            "message": (
                "Google Drive authorization succeeded. "
                "You may close this tab."
            ),
        }

    except Exception as exc:
        logger.exception(
            "Google OAuth token exchange failed: %s",
            type(exc).__name__,
        )

        if type(exc).__name__ == "InvalidGrantError":
            detail = (
                "Google rejected the authorization grant "
                "(invalid_grant). Start a fresh authorization attempt. "
                "Verify that the OAuth client JSON and client secret "
                "belong to the same Web application client, and that "
                "the redirect URI matches exactly."
            )
        elif isinstance(exc, RefreshError):
            detail = (
                "Google could not refresh the OAuth credentials. "
                "Authorize again at /drive/oauth/start."
            )
        else:
            detail = (
                f"Google OAuth failed ({type(exc).__name__}). "
                "Check the backend terminal for the diagnostic message."
            )

        raise HTTPException(
            status_code=400,
            detail=detail,
        ) from exc


@router.get("/status")
def google_oauth_status():
    """Check the saved credentials and connected Google account."""
    _validate_config()

    token_path = _token_path()

    if not token_path.is_file():
        return {
            "authorized": False,
            "message": (
                "No OAuth token found. "
                "Visit /drive/oauth/start to authorize."
            ),
        }

    try:
        credentials = _load_credentials()

        if credentials is None:
            return {
                "authorized": False,
                "message": (
                    "Saved credentials are invalid or expired. "
                    "Authorize again at /drive/oauth/start."
                ),
            }

        service = build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

        result = service.about().get(
            fields="user(emailAddress)"
        ).execute()

        return {
            "authorized": True,
            "account": result.get("user", {}).get("emailAddress"),
        }

    except RefreshError as exc:
        logger.error("Google OAuth token refresh failed.")

        raise HTTPException(
            status_code=401,
            detail=(
                "Google OAuth credentials could not be refreshed. "
                "Authorize again at /drive/oauth/start."
            ),
        ) from exc

    except HttpError as exc:
        logger.error(
            "Google Drive status request failed: HTTP %s",
            exc.resp.status,
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Google Drive could not validate the saved credentials. "
                "Check Drive API access and the connected account."
            ),
        ) from exc

    except Exception as exc:
        logger.error(
            "OAuth status check failed: %s: %s",
            type(exc).__name__,
            str(exc)[:300],
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Could not validate Google OAuth credentials. "
                "Check the backend terminal."
            ),
        ) from exc
