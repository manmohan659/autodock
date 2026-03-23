#!/bin/bash
# Auto-report: generates immutable snapshot bundles plus latest convenience copies.
#
# Directory structure:
#   ../autodock_snapshots/<run_id>/<timestamp>/
#     results.db
#     config.yaml
#     receptor.pdbqt
#     fragments.pkl
#     reference_scores.json
#     report.json
#     progress.png
#     comparison.png
#     audit.txt
#     snapshot_manifest.json
#
#   results/reports/
#     latest_report.json
#     latest_progress.png
#     latest_comparison.png
#     latest_audit.txt
#     latest_manifest.json

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PATH="${PROJECT_ROOT}/../ad_env/bin:${PATH}"
cd "${PROJECT_ROOT}"

RUN_ID="${AUTODOCK_RUN_ID:-$(python3 -c "import sqlite3; c=sqlite3.connect('${PROJECT_ROOT}/results/results.db'); row=c.execute('SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1').fetchone(); print(row[0] if row else '')" 2>/dev/null)}"
if [[ -z "${RUN_ID}" ]]; then
  echo "No run_id found in results database. Aborting auto-report." >&2
  exit 1
fi

TIMESTAMP=$(date -u +"%Y-%m-%d_%H%M")
SNAPSHOT_ROOT="${AUTODOCK_SNAPSHOT_ROOT:-${PROJECT_ROOT}/../autodock_snapshots}"
SNAPSHOT_DIR="${SNAPSHOT_ROOT}/${RUN_ID}/${TIMESTAMP}"
mkdir -p "${SNAPSHOT_DIR}"
mkdir -p "results/reports"

# 1. Generate report + charts into snapshot directory
python3 "${SCRIPT_DIR}/generate_report.py" \
  --db "${PROJECT_ROOT}/results/results.db" \
  --run-id "${RUN_ID}" \
  --output "${SNAPSHOT_DIR}" 2>/dev/null || exit 1

# 2. Run audit into snapshot directory
python3 "${SCRIPT_DIR}/run_audit.py" \
  --db "${PROJECT_ROOT}/results/results.db" \
  --run-id "${RUN_ID}" \
  --report "${SNAPSHOT_DIR}/report.json" \
  --audit-path "${SNAPSHOT_DIR}/audit.txt" \
  --snapshot-dir "${SNAPSHOT_DIR}" > /dev/null 2>&1 || exit 1

# 3. Copy to "latest" for easy access (these get overwritten, snapshots don't)
cp "${SNAPSHOT_DIR}/progress.png" results/reports/latest_progress.png 2>/dev/null
cp "${SNAPSHOT_DIR}/comparison.png" results/reports/latest_comparison.png 2>/dev/null
cp "${SNAPSHOT_DIR}/report.json" results/reports/latest_report.json 2>/dev/null
cp "${SNAPSHOT_DIR}/audit.txt" results/reports/latest_audit.txt 2>/dev/null
cp "${SNAPSHOT_DIR}/snapshot_manifest.json" results/reports/latest_manifest.json 2>/dev/null
printf "%s\n" "${RUN_ID}" > results/reports/latest_run_id.txt

# 4. Git add and push
git add results/reports/ scripts/generate_report.py scripts/run_audit.py scripts/auto_report.sh 2>/dev/null
CYCLES=$(python3 -c "import json; d=json.load(open('${SNAPSHOT_DIR}/report.json')); print(d['summary']['total_cycles'])" 2>/dev/null)
BEST=$(python3 -c "import json; d=json.load(open('${SNAPSHOT_DIR}/report.json')); print(d['summary']['best_composite_score'])" 2>/dev/null)
git commit -m "Report ${TIMESTAMP} | Run: ${RUN_ID} | Cycles: ${CYCLES} | Best: ${BEST}" 2>/dev/null
git push origin main 2>/dev/null

echo "[$(date)] Snapshot ${TIMESTAMP}: run=${RUN_ID} cycles=${CYCLES} best=${BEST}" >> "${PROJECT_ROOT}/report_cron.log"
