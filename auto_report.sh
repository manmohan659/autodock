#!/bin/bash
# Auto-report: generates charts, audit, and pushes to GitHub
# Runs every 30 minutes via cron

export PATH=/root/ad_env/bin:/root/miniconda3/bin:$PATH
cd /root/autodock

# 1. Generate report + charts
python3 -c "
import sys
sys.path.insert(0, '/root/autodock')
from generate_report import generate_all
generate_all()
" 2>/dev/null

# 2. Run audit
python3 /root/autodock/run_audit.py > results/reports/audit.txt 2>&1

# 3. Git add and push
git add results/reports/ generate_report.py run_audit.py auto_report.sh 2>/dev/null
TIMESTAMP=$(date -u +"%Y-%m-%d %H:%M UTC")
CYCLES=$(grep 'Total cycles' results/reports/audit.txt | awk '{print $NF}')
git commit -m "Auto-report: ${TIMESTAMP} | Cycles: ${CYCLES}" 2>/dev/null
git push origin main 2>/dev/null

echo "[$(date)] Report pushed" >> /root/autodock/report_cron.log
