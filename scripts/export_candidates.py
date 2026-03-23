"""
Export top follow-up candidates from a completed run.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    export_candidates_from_db,
    parse_common_args,
    stage_dir,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Export top follow-up candidates from the run ledger")
    parse_common_args(parser)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--min-composite", type=float, default=0.0)
    args = parser.parse_args()

    payload = export_candidates_from_db(
        args.db,
        args.run_id,
        top_n=args.top_n,
        min_composite=args.min_composite,
    )
    run_id = payload["run"]["run_id"]
    output_dir = stage_dir(args.output_root, run_id, "candidates")
    candidates_path = output_dir / "candidates.json"
    write_json(candidates_path, payload)

    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="candidates",
        snapshot_dir=output_dir,
        parameters={"top_n": args.top_n, "min_composite": args.min_composite},
        extra_artifacts=[("candidates_json", candidates_path)],
    )

    print(f"Exported {len(payload['candidates'])} candidates for run {run_id}")
    print(f"Candidates: {candidates_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
