"""
Measure simple covalent-attack geometry metrics from saved docked poses.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    build_covalent_geometry_payload,
    load_json,
    parse_common_args,
    stage_dir,
    stage_redock_path,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Run a covalent geometry check against saved poses")
    parse_common_args(parser)
    parser.add_argument("--poses", default=None, help="Path to poses.json from redock_and_save_poses.py")
    parser.add_argument("--max-sg-distance", type=float, default=4.0)
    parser.add_argument("--min-approach-angle", type=float, default=90.0)
    parser.add_argument("--residue-name", default=None)
    parser.add_argument("--residue-number", type=int, default=None)
    parser.add_argument("--atom-name", default=None)
    args = parser.parse_args()

    poses_path = args.poses
    if poses_path is None:
        if args.run_id is None:
            parser.error("--run-id is required when --poses is not provided")
        poses_path = str(stage_redock_path(args.output_root, args.run_id))

    redock_payload = load_json(poses_path)
    run_id = redock_payload["run"]["run_id"]
    stage_payload = build_covalent_geometry_payload(
        redock_payload,
        max_distance=args.max_sg_distance,
        min_angle=args.min_approach_angle,
        residue_name=args.residue_name,
        residue_number=args.residue_number,
        atom_name=args.atom_name,
    )

    output_dir = stage_dir(args.output_root, run_id, "covalent")
    result_path = output_dir / "covalent_geometry.json"
    write_json(result_path, stage_payload)

    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="covalent",
        snapshot_dir=output_dir,
        parameters={
            "poses_source": poses_path,
            "max_sg_distance": args.max_sg_distance,
            "min_approach_angle": args.min_approach_angle,
            "residue_name": stage_payload["thresholds"]["residue_name"],
            "residue_number": stage_payload["thresholds"]["residue_number"],
            "atom_name": stage_payload["thresholds"]["atom_name"],
        },
        extra_artifacts=[("poses_source_json", poses_path), ("covalent_geometry_json", result_path)],
    )

    evaluated = sum(1 for item in stage_payload["results"] if item.get("status") == "evaluated")
    passed = sum(1 for item in stage_payload["results"] if item.get("passes_geometry"))
    print(f"Covalent geometry evaluated {evaluated} poses for run {run_id}")
    print(f"Geometry passes: {passed}")
    print(f"Results: {result_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
