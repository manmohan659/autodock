#!/bin/bash
# Auto-report: generates timestamped charts, audit, and pushes to GitHub
# Every report is preserved — nothing is overwritten.
#
# Directory structure:
#   results/reports/
#     latest_report.json       <- always points to most recent
#     latest_progress.png      <- always points to most recent
#     latest_comparison.png    <- always points to most recent
#     latest_audit.txt         <- always points to most recent
#     2026-03-23_1400/         <- timestamped snapshot
#       report.json
#       progress.png
#       comparison.png
#       audit.txt
#     2026-03-23_1430/         <- next snapshot
#       ...

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${PROJECT_ROOT}/../ad_env/bin:${PATH}"
cd "${PROJECT_ROOT}"

TIMESTAMP=$(date -u +"%Y-%m-%d_%H%M")
SNAPSHOT_DIR="results/reports/${TIMESTAMP}"
mkdir -p "${SNAPSHOT_DIR}"

# 1. Generate report + charts into snapshot directory
python3 "${SCRIPT_DIR}/generate_report.py" --output "${SNAPSHOT_DIR}" 2>/dev/null

# 2. Run audit into snapshot directory
python3 "${SCRIPT_DIR}/run_audit.py" > "${SNAPSHOT_DIR}/audit.txt" 2>&1

# 3. Copy to "latest" for easy access (these get overwritten, snapshots don't)
cp "${SNAPSHOT_DIR}/progress.png" results/reports/latest_progress.png 2>/dev/null
cp "${SNAPSHOT_DIR}/comparison.png" results/reports/latest_comparison.png 2>/dev/null
cp "${SNAPSHOT_DIR}/latest_report.json" results/reports/latest_report.json 2>/dev/null
cp "${SNAPSHOT_DIR}/audit.txt" results/reports/latest_audit.txt 2>/dev/null

# 4. Git add and push
git add results/reports/ scripts/generate_report.py scripts/run_audit.py scripts/auto_report.sh 2>/dev/null
CYCLES=$(grep 'Total cycles' "${SNAPSHOT_DIR}/audit.txt" 2>/dev/null | awk '{print $NF}')
BEST=$(grep 'score=' "${SNAPSHOT_DIR}/audit.txt" 2>/dev/null | head -1 | grep -oP 'score=\K[0-9.]+' || echo "N/A")
git commit -m "Report ${TIMESTAMP} | Cycles: ${CYCLES} | Best: ${BEST}" 2>/dev/null
git push origin main 2>/dev/null

echo "[$(date)] Snapshot ${TIMESTAMP}: cycles=${CYCLES} best=${BEST}" >> "${PROJECT_ROOT}/report_cron.log"
