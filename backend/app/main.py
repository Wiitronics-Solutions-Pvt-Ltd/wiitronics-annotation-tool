import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from app.db.migrate_and_seed import run_migrations_and_seed
from app.db.session import engine
from app.api.routes.auth import router as auth_router
from app.api.routes.admin import router as admin_router
from app.api.routes.projects import router as projects_router
from app.api.routes.admin_router import router as admin_project_router
from app.services.drive_oauth import router as drive_oauth_router
from app.api.routes.annotation import router as annotation_router
from app.api.routes.ai_annotation import router as ai_annotation_router
from app.api.routes.admin_share import router as admin_share_router
from app.api.routes.admin_training import router as admin_training_router
from app.api.routes.model_testing import router as model_testing_router
from app.services.training_service import recover_interrupted_training_jobs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    run_migrations_and_seed()
    recover_interrupted_training_jobs()
    yield


app = FastAPI(
    title="Wiitronics Annotation Tool API",
    version="0.1.0",
    description="Backend API for authentication and image annotation.",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(projects_router)
app.include_router(admin_project_router)
app.include_router(drive_oauth_router)
app.include_router(annotation_router)
app.include_router(ai_annotation_router)
app.include_router(admin_share_router)
app.include_router(admin_training_router)
app.include_router(model_testing_router)

default_cors_origins = "http://localhost:5173,http://localhost:5174,http://127.0.0.1:5173"
cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", default_cors_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "message": "Wiitronics Annotation Tool API is running"
    }


@app.get("/health")
def health():
    return {"status": "ok"}



@app.get("/db-health")
def database_health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {"status": "ok", "database": "connected"}

    except SQLAlchemyError:
        return {
            "status": "error",
            "database": "disconnected",
        }
