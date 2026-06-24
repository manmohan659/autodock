"""
Compare saved docked poses against the co-crystal reference ligand envelope.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    build_reference_pose_payload,
    load_json,
    parse_common_args,
    stage_dir,
    stage_redock_path,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Run a co-crystal reference-pose sanity check against saved poses")
    parse_common_args(parser)
    parser.add_argument("--poses", default=None, help="Path to poses.json from redock_and_save_poses.py")
    args = parser.parse_args()

    poses_path = args.poses
    if poses_path is None:
        if args.run_id is None:
            parser.error("--run-id is required when --poses is not provided")
        poses_path = str(stage_redock_path(args.output_root, args.run_id))

    redock_payload = load_json(poses_path)
    run_id = redock_payload["run"]["run_id"]
    stage_payload = build_reference_pose_payload(redock_payload)

    output_dir = stage_dir(args.output_root, run_id, "reference_pose")
    result_path = output_dir / "reference_pose.json"
    write_json(result_path, stage_payload)

    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="reference_pose",
        snapshot_dir=output_dir,
        parameters={"poses_source": poses_path},
        extra_artifacts=[("poses_source_json", poses_path), ("reference_pose_json", result_path)],
    )

    evaluated = sum(1 for item in stage_payload["results"] if item.get("status") == "evaluated")
    print(f"Reference-pose checked {evaluated} candidates for run {run_id}")
    print(f"Results: {result_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
