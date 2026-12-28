#!/usr/bin/env bash
set -euo pipefail

# Daily compressed PostgreSQL backup for ORB V1 (keeps latest 7 days locally).
REPO_DIR="${HOME}/Orb"
BACKUP_DIR="${REPO_DIR}/backups"
DATE_UTC="$(date -u +%Y-%m-%d)"
OUT_FILE="${BACKUP_DIR}/orb_postgres_${DATE_UTC}.sql.gz"

mkdir -p "${BACKUP_DIR}"
cd "${REPO_DIR}"

docker compose exec -T postgres pg_dump -U orb orb | gzip > "${OUT_FILE}.tmp"
mv "${OUT_FILE}.tmp" "${OUT_FILE}"

# Keep the latest 7 daily backups locally
find "${BACKUP_DIR}" -name "orb_postgres_*.sql.gz" -mtime +7 -delete

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Backup saved: ${OUT_FILE} ($(du -h "${OUT_FILE}" | cut -f1))"