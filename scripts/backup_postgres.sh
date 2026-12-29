#!/usr/bin/env bash
set -euo pipefail

# Ensure cron finds both docker and AWS CLI v2 (/usr/local/bin/aws)
export PATH="/usr/local/bin:/usr/bin:/bin:${PATH}"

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

echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Local backup saved: ${OUT_FILE} ($(du -h "${OUT_FILE}" | cut -f1))"

# Optional off-server AWS S3 sync (append-only: never deletes historical backups in S3)
S3_BACKUP_BUCKET="$(grep -E '^S3_BACKUP_BUCKET=' "${REPO_DIR}/.env" 2>/dev/null | tail -n 1 | cut -d= -f2- | tr -d '\r"' | xargs || true)"
if [[ -n "${S3_BACKUP_BUCKET}" ]] && command -v aws >/dev/null 2>&1; then
    aws s3 cp "${OUT_FILE}" "s3://${S3_BACKUP_BUCKET}/postgres/$(basename "${OUT_FILE}")" --only-show-errors
    if [[ -d "${REPO_DIR}/data/l2" ]]; then
        aws s3 sync "${REPO_DIR}/data/l2" "s3://${S3_BACKUP_BUCKET}/l2" --exclude "*" --include "*/day.parquet" --only-show-errors
    fi
    if [[ -d "${REPO_DIR}/data/models/v1" ]]; then
        aws s3 sync "${REPO_DIR}/data/models/v1" "s3://${S3_BACKUP_BUCKET}/models/v1" --only-show-errors
    fi
    if [[ -d "${REPO_DIR}/data/research" ]]; then
        aws s3 sync "${REPO_DIR}/data/research" "s3://${S3_BACKUP_BUCKET}/research" --exclude "*" --include "*.json" --only-show-errors
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Off-server S3 sync complete -> s3://${S3_BACKUP_BUCKET}/"
fi