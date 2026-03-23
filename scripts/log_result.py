"""
Helper script to log strategy experiments to the database.
Used by the AI agent to track which search.py modifications helped.

Usage:
    python log_result.py <commit_hash> <composite_score> <status> "<description>"
    python log_result.py a1b2c3d 0.7234 keep "increase population to 1000"
    python log_result.py b2c3d4e 0.7100 discard "switch to uniform crossover"
    python log_result.py c3d4e5f 0.0000 crash "CMA-ES experiment OOM"
"""

import os
import sys
import sqlite3
from datetime import datetime, timezone

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    if len(sys.argv) < 5:
        print("Usage: python log_result.py <commit> <score> <status> <description>")
        print("  status: keep | discard | crash")
        sys.exit(1)

    commit = sys.argv[1]
    score = float(sys.argv[2])
    status = sys.argv[3]
    description = " ".join(sys.argv[4:])

    assert status in ("keep", "discard", "crash"), f"Invalid status: {status}"

    db_path = os.path.join(PROJECT_ROOT, "results", "results.db")

    # Get current best before this experiment
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT best_score_after FROM strategy_log ORDER BY id DESC LIMIT 1"
    ).fetchone()
    best_before = row[0] if row else 0.0

    conn.execute("""
        INSERT INTO strategy_log
        (commit_hash, description, best_score_before, best_score_after, status, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (commit, description, best_before, score, status,
          datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()

    icon = {"keep": "+", "discard": "-", "crash": "!"}[status]
    print(f"[{icon}] {status}: {score:.6f} | {description} ({commit})")


if __name__ == "__main__":
    main()
