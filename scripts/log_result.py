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

sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from ledger import log_strategy_result, resolve_run_id


def main():
    if len(sys.argv) < 5:
        print("Usage: python log_result.py <commit> <score> <status> <description> [--run-id <id>]")
        print("  status: keep | discard | crash")
        sys.exit(1)

    args = sys.argv[1:]
    run_id = None
    if "--run-id" in args:
        idx = args.index("--run-id")
        run_id = args[idx + 1]
        del args[idx:idx + 2]

    commit = args[0]
    score = float(args[1])
    status = args[2]
    description = " ".join(args[3:])

    assert status in ("keep", "discard", "crash"), f"Invalid status: {status}"

    db_path = os.path.join(PROJECT_ROOT, "results", "results.db")
    resolved_run_id = resolve_run_id(db_path, run_id)

    # Get current best before this experiment
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT best_score_after FROM strategy_log WHERE run_id = ? ORDER BY id DESC LIMIT 1",
        (resolved_run_id,),
    ).fetchone()
    best_before = row[0] if row else 0.0
    conn.close()

    log_strategy_result(
        db_path,
        run_id=resolved_run_id,
        commit_hash=commit,
        description=description,
        best_before=best_before,
        best_after=score,
        status=status,
    )

    icon = {"keep": "+", "discard": "-", "crash": "!"}[status]
    print(f"[{icon}] {status}: {score:.6f} | {description} ({commit}) | run={resolved_run_id}")


if __name__ == "__main__":
    main()
