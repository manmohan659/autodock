"""
Run a local heuristic ADMET screen for exported candidates.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    build_local_admet_record,
    load_candidates_payload,
    parse_common_args,
    stage_candidates_path,
    stage_dir,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Run a local heuristic ADMET screen on follow-up candidates")
    parse_common_args(parser)
    parser.add_argument("--candidates", default=None, help="Path to candidates.json")
    args = parser.parse_args()

    run_id = args.run_id
    candidates_path = args.candidates
    if candidates_path is None:
        if run_id is None:
            parser.error("--run-id is required when --candidates is not provided")
        candidates_path = str(stage_candidates_path(args.output_root, run_id))

    payload = load_candidates_payload(candidates_path)
    run_id = payload["run"]["run_id"]

    records = [build_local_admet_record(candidate["smiles"]) | {"rank": candidate["rank"], "candidate_slug": candidate["candidate_slug"]} for candidate in payload["candidates"]]
    stage_payload = {
        "generated_at": payload["generated_at"],
        "screen_type": "local_heuristic",
        "run": payload["run"],
        "candidate_source": candidates_path,
        "results": records,
        "summary": {
            "total_candidates": len(records),
            "oral_heuristic_pass_count": sum(1 for item in records if item.get("oral_heuristic_pass")),
            "rule_of_five_pass_count": sum(1 for item in records if item.get("rule_of_five_pass")),
            "veber_pass_count": sum(1 for item in records if item.get("veber_pass")),
        },
    }

    output_dir = stage_dir(args.output_root, run_id, "admet")
    result_path = output_dir / "admet.json"
    write_json(result_path, stage_payload)
    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="admet",
        snapshot_dir=output_dir,
        parameters={"candidate_source": candidates_path, "screen_type": "local_heuristic"},
        extra_artifacts=[("candidate_source_json", candidates_path), ("admet_json", result_path)],
    )

    print(f"ADMET-screened {len(records)} candidates for run {run_id}")
    print(f"Results: {result_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
