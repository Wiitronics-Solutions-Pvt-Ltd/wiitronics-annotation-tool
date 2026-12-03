# Wiitronics Annotation Tool

## Quick Start with Docker (Vite + FastAPI)

### 1. Database Setup
Run `database/init/01_schema.sql` on your MySQL server (local laptop or Jetson) to create the `wiitronics_annotation` database, `wiitronics_app` user, and all 11 tables.

### 2. Configure Secrets & Environment (Not Committed to Git)
1. Copy `backend/.env.example` to `backend/.env` and fill in your DB password, Google Drive folder ID, and SMTP credentials.
2. Place your Google Drive JSON files inside `backend/secrets/`:
   - `google-service-account.json`
   - `google-oauth-client.json`
   - `google-oauth-token.json`
3. *(Optional)* Copy `.env.example` to `.env` at the project root if your MySQL server is on another machine (e.g., `DB_HOST=<JETSON_IP>`). By default, Docker connects to MySQL on the host machine via `host.docker.internal`.

### 3. Build and Run with Docker
```bash
docker compose up -d --build
```

- Frontend UI: `http://localhost:5173` (or `http://<YOUR_IP>:5173` on LAN)
- Admin Portal: `http://localhost:5173/admin`
- Backend Health: `http://localhost:8000/db-health`

### Useful Docker Commands
```bash
# View container status & logs
docker compose ps
docker compose logs -f

# Stop containers
docker compose down

# Create initial admin account inside the backend container
docker compose exec backend python create_admin.py
```
