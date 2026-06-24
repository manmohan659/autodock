"""
Re-dock exported candidates and persist pose files for follow-up analysis.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from followup import (
    build_pose_mapping_audit,
    infer_reactive_geometry,
    load_candidates_payload,
    load_target_context,
    parse_common_args,
    persist_redocked_pose,
    stage_candidates_path,
    stage_dir,
    stage_snapshot,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description="Re-dock candidates and save pose files persistently")
    parse_common_args(parser)
    parser.add_argument("--candidates", default=None, help="Path to candidates.json")
    parser.add_argument("--seed", type=int, default=0, help="Base redock seed")
    args = parser.parse_args()

    candidates_path = args.candidates
    if candidates_path is None:
        if args.run_id is None:
            parser.error("--run-id is required when --candidates is not provided")
        candidates_path = str(stage_candidates_path(args.output_root, args.run_id))

    payload = load_candidates_payload(candidates_path)
    run_id = payload["run"]["run_id"]
    target_context = load_target_context(payload["run"]["config_path"])
    output_dir = stage_dir(args.output_root, run_id, "poses")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    extra_artifacts = [("candidate_source_json", candidates_path)]
    for candidate in payload["candidates"]:
        candidate_root = output_dir / candidate["candidate_slug"]
        docked = persist_redocked_pose(
            smiles=candidate["smiles"],
            candidate_dir=candidate_root,
            target_context=target_context,
            random_seed=args.seed + candidate["rank"],
        )
        reactive = docked.get("reactive_geometry") or infer_reactive_geometry(candidate["smiles"])
        ligand_metadata_path = candidate_root / "ligand_metadata.json"
        ligand_metadata = {
            "rank": candidate["rank"],
            "candidate_slug": candidate["candidate_slug"],
            "smiles": candidate["smiles"],
            "warhead_type": candidate.get("warhead_type"),
            "reactive_geometry": reactive,
            "mapping_status": docked.get("mapping_status"),
            "random_seed": args.seed + candidate["rank"],
        }
        write_json(ligand_metadata_path, ligand_metadata)
        mapping_audit = build_pose_mapping_audit(
            docked.get("ligand_input_path"),
            docked.get("pose_records", []),
            reactive,
        )

        result = {
            "rank": candidate["rank"],
            "candidate_slug": candidate["candidate_slug"],
            "smiles": candidate["smiles"],
            "status": docked.get("status"),
            "engine": docked.get("engine"),
            "docking_score": docked.get("docking_score"),
            "pose_path": docked.get("pose_path"),
            "pose_bundle_path": docked.get("pose_bundle_path"),
            "pose_records": docked.get("pose_records", []),
            "selected_pose_rank": docked.get("selected_pose_rank"),
            "pose_count": docked.get("pose_count"),
            "orientation_score": docked.get("orientation_score"),
            "reference_pose_score": docked.get("reference_pose_score"),
            "sg_distance": docked.get("sg_distance"),
            "approach_angle_degrees": docked.get("approach_angle_degrees"),
            "attack_atom_serial": docked.get("attack_atom_serial"),
            "reference_atom_serial": docked.get("reference_atom_serial"),
            "attack_mapping_distance": docked.get("attack_mapping_distance"),
            "reference_mapping_distance": docked.get("reference_mapping_distance"),
            "ligand_input_path": docked.get("ligand_input_path"),
            "warhead_type": candidate.get("warhead_type"),
            "reactive_geometry": reactive,
            "mapping_status": docked.get("mapping_status"),
            "mapping_audit": mapping_audit,
            "metadata_path": str(ligand_metadata_path.resolve()),
        }
        if docked.get("error"):
            result["error"] = docked["error"]
        if docked.get("returncode") is not None:
            result["returncode"] = docked["returncode"]
        results.append(result)

        extra_artifacts.extend(
            [
                (f"{candidate['candidate_slug']}_metadata", ligand_metadata_path),
                (f"{candidate['candidate_slug']}_ligand", docked.get("ligand_input_path")),
                (f"{candidate['candidate_slug']}_pose_bundle", docked.get("pose_bundle_path")),
            ]
        )
        for pose_record in docked.get("pose_records", []):
            extra_artifacts.append(
                (
                    f"{candidate['candidate_slug']}_pose_{pose_record.get('pose_rank')}",
                    pose_record.get("pose_path"),
                )
            )

    stage_payload = {
        "generated_at": payload["generated_at"],
        "run": payload["run"],
        "target": {
            "target_name": target_context["target_name"],
            "config_path": target_context["config_path"],
            "receptor_path": target_context["receptor_path"],
            "structure_path": target_context.get("structure_path"),
            "source_pdb_path": target_context.get("source_pdb_path"),
            "reactive_site": target_context.get("reactive_site"),
            "reference_ligand_resname": target_context.get("reference_ligand_resname"),
            "center": target_context["center"],
            "box_size": target_context["box_size"],
            "exhaustiveness": target_context["exhaustiveness"],
            "num_modes": target_context["num_modes"],
        },
        "candidate_source": candidates_path,
        "results": results,
    }
    result_path = output_dir / "poses.json"
    write_json(result_path, stage_payload)
    extra_artifacts.append(("poses_json", result_path))

    snapshot = stage_snapshot(
        db_path=args.db,
        run_id=run_id,
        stage_name="poses",
        snapshot_dir=output_dir,
        parameters={"candidate_source": candidates_path, "seed": args.seed},
        extra_artifacts=extra_artifacts,
    )

    print(f"Redocked {len(results)} candidates for run {run_id}")
    print(f"Results: {result_path}")
    print(f"Stage manifest: {snapshot['manifest_path']}")


if __name__ == "__main__":
    main()
