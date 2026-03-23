"""
Screen exported candidates against additional target configs.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    build_selectivity_payload,
    load_candidates_payload,
    load_target_context,
    parse_common_args,
    stage_candidates_path,
    stage_dir,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Run selectivity screening against additional target configs")
    parse_common_args(parser)
    parser.add_argument("--candidates", default=None, help="Path to candidates.json")
    parser.add_argument(
        "--target-config",
        action="append",
        default=[],
        help="Additional target config path. Can be provided multiple times.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    candidates_path = args.candidates
    if candidates_path is None:
        if args.run_id is None:
            parser.error("--run-id is required when --candidates is not provided")
        candidates_path = str(stage_candidates_path(args.output_root, args.run_id))

    payload = load_candidates_payload(candidates_path)
    run_id = payload["run"]["run_id"]
    primary_config = payload["run"]["config_path"]
    target_configs = [primary_config]

    requested_targets = list(args.target_config)
    default_wt = Path(primary_config).resolve().parent / "kras_wt.yaml"
    if not requested_targets and default_wt.exists():
        requested_targets.append(str(default_wt))
    target_configs.extend(requested_targets)

    deduped = []
    seen = set()
    for item in target_configs:
        resolved = str(Path(item).expanduser().resolve())
        if resolved not in seen:
            deduped.append(resolved)
            seen.add(resolved)

    target_contexts = [load_target_context(item) for item in deduped]
    stage_payload = build_selectivity_payload(payload, target_contexts, base_seed=args.seed)

    output_dir = stage_dir(args.output_root, run_id, "selectivity")
    result_path = output_dir / "selectivity.json"
    write_json(result_path, stage_payload)

    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="selectivity",
        snapshot_dir=output_dir,
        parameters={"candidate_source": candidates_path, "target_configs": deduped, "seed": args.seed},
        extra_artifacts=[("candidate_source_json", candidates_path), ("selectivity_json", result_path)],
    )

    print(f"Selectivity-screened {len(stage_payload['candidates'])} candidates for run {run_id}")
    print(f"Results: {result_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
