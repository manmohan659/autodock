"""
Post-search follow-up helpers built on top of the run ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Callable

import yaml

from ledger import connect, load_run_record, resolve_run_id
from pose_metrics import (
    atom_record,
    compute_covalent_geometry_metrics,
    compute_reference_pose_metrics,
    load_reference_ligand_context,
    materialize_pose_records,
)
from provenance import normalize_path, refresh_snapshot_manifest, utc_now_iso
from score import (
    compute_properties,
    compute_warhead_score,
    dock_prepared_ligand,
    evaluate_pose_panel,
    prepare_ligand_for_docking,
    predict_herg_toxicity,
    score_molecule,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLLOWUP_ROOT = PROJECT_ROOT / "results" / "followup"


REACTION_GEOMETRY_PATTERNS = {
    "acrylamide": {"smarts": "[CH2:1]=[CH:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "fluoroacrylamide": {"smarts": "[CH2:1]=[C:2](F)C(=O)N", "attack_map": 1, "reference_map": 2},
    "vinyl_sulfonamide": {"smarts": "[CH2:1]=[CH:2]S(=O)(=O)N", "attack_map": 1, "reference_map": 2},
    "propiolamide": {"smarts": "[CH:1]#[C:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "alpha_cyanoacrylamide": {"smarts": "N#C[C:1]=[C:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "chloroacetamide": {"smarts": "[Cl:3][CH2:1]C(=O)N", "attack_map": 1, "reference_map": 3},
}


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: str | os.PathLike, payload: dict) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return str(target.resolve())


def load_json(path: str | os.PathLike) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def candidate_slug(smiles: str, rank: int | None = None) -> str:
    digest = hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:12]
    prefix = f"rank_{rank:03d}_" if rank is not None else ""
    return f"{prefix}{digest}"


def parse_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=str(PROJECT_ROOT / "results" / "results.db"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output-root", default=str(DEFAULT_FOLLOWUP_ROOT))


def stage_dir(output_root: str | os.PathLike, run_id: str, stage_name: str) -> Path:
    return Path(output_root).expanduser().resolve() / run_id / stage_name


def stage_payload_path(output_root: str | os.PathLike, run_id: str, stage_name: str, filename: str) -> Path:
    return stage_dir(output_root, run_id, stage_name) / filename


def stage_candidates_path(output_root: str | os.PathLike, run_id: str) -> Path:
    return stage_payload_path(output_root, run_id, "candidates", "candidates.json")


def stage_redock_path(output_root: str | os.PathLike, run_id: str) -> Path:
    return stage_payload_path(output_root, run_id, "poses", "poses.json")


def stage_reference_path(output_root: str | os.PathLike, run_id: str) -> Path:
    return stage_payload_path(output_root, run_id, "reference_pose", "reference_pose.json")


def stage_snapshot(
    *,
    db_path: str,
    run_id: str,
    stage_name: str,
    snapshot_dir: str | os.PathLike,
    parameters: dict,
    extra_artifacts: list[tuple[str, str | os.PathLike | None]],
) -> dict:
    stage_root = Path(snapshot_dir).expanduser().resolve()
    stage_root.mkdir(parents=True, exist_ok=True)
    metadata = {
        "generated_at": utc_now_iso(),
        "stage_name": stage_name,
        "parent_run_id": run_id,
        "parameters": parameters,
    }
    metadata_path = stage_root / "stage_metadata.json"
    write_json(metadata_path, metadata)
    manifest = refresh_snapshot_manifest(
        snapshot_dir=str(stage_root),
        run_record=load_run_record(db_path, run_id),
        db_path=db_path,
        extra_artifacts=[("stage_metadata", metadata_path), *extra_artifacts],
    )
    manifest_path = stage_root / "stage_manifest.json"
    write_json(manifest_path, manifest)
    return {
        "metadata_path": str(metadata_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "snapshot_manifest_path": manifest.get("manifest_path"),
        "snapshot_manifest_hash": manifest.get("manifest_hash"),
    }


def load_run_context(db_path: str, run_id: str | None = None) -> tuple[dict, dict]:
    run_record = load_run_record(db_path, run_id)
    config_path = run_record.get("config_path")
    if not config_path:
        raise ValueError("Run record is missing config_path.")
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config["_config_path"] = config_path
    return run_record, config


def load_target_context(config_path: str | os.PathLike) -> dict:
    resolved = Path(normalize_path(config_path))
    config = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    pdb_id = config["target"]["pdb_id"].lower()
    receptor_path = (PROJECT_ROOT / "data" / "receptor" / f"{pdb_id}.pdbqt").resolve()
    if not receptor_path.exists():
        raise FileNotFoundError(
            f"Prepared receptor not found for {resolved}. Run `python src/prepare.py --config {resolved}` first."
        )
    bs = config["binding_site"]
    structure_path = (PROJECT_ROOT / "data" / "receptor" / f"{pdb_id}_clean.pdb").resolve()
    if not structure_path.exists():
        structure_path = (PROJECT_ROOT / "data" / "receptor" / f"{pdb_id}.pdb").resolve()
    source_pdb_path = (PROJECT_ROOT / "data" / "receptor" / f"{pdb_id}.pdb").resolve()
    return {
        "target_name": config["target"]["name"],
        "pdb_id": config["target"]["pdb_id"],
        "config_path": str(resolved),
        "receptor_path": str(receptor_path),
        "structure_path": str(structure_path) if structure_path.exists() else None,
        "source_pdb_path": str(source_pdb_path) if source_pdb_path.exists() else None,
        "reactive_site": config["target"].get("reactive_site"),
        "reference_ligand_resname": config["target"].get("reference_ligand_resname"),
        "center": (bs["center_x"], bs["center_y"], bs["center_z"]),
        "box_size": (bs["size_x"], bs["size_y"], bs["size_z"]),
        "exhaustiveness": config.get("docking", {}).get("exhaustiveness", 32),
        "num_modes": int(config.get("docking", {}).get("num_modes", 1)),
        "config": config,
    }


def load_candidates_payload(path: str | os.PathLike) -> dict:
    payload = load_json(path)
    if "candidates" not in payload or not isinstance(payload["candidates"], list):
        raise ValueError(f"Invalid candidates payload: {path}")
    return payload


def export_candidates_from_db(
    db_path: str,
    run_id: str | None = None,
    *,
    top_n: int = 20,
    min_composite: float | None = 0.0,
) -> dict:
    run_record, config = load_run_context(db_path, run_id)
    conn = connect(db_path)
    try:
        resolved = resolve_run_id(conn, run_record["run_id"])
        where = ["run_id = ?", "composite_score IS NOT NULL"]
        params: list[object] = [resolved]
        if min_composite is not None:
            where.append("composite_score >= ?")
            params.append(float(min_composite))
        query = f"""
            SELECT
                id, smiles, composite_score, docking_score, qed, sa_score, mw,
                warhead_type, has_warhead, cycle_id, generation_id, worker_id
            FROM molecule_best_per_run
            WHERE {' AND '.join(where)}
            ORDER BY composite_score DESC, id DESC
            LIMIT ?
        """
        params.append(int(top_n))
        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    candidates = []
    for rank, row in enumerate(rows, 1):
        candidates.append(
            {
                "rank": rank,
                "event_id": row["id"],
                "smiles": row["smiles"],
                "candidate_slug": candidate_slug(row["smiles"], rank),
                "composite_score": row["composite_score"],
                "docking_score": row["docking_score"],
                "qed": row["qed"],
                "sa_score": row["sa_score"],
                "mw": row["mw"],
                "warhead_type": row["warhead_type"],
                "has_warhead": bool(row["has_warhead"]) if row["has_warhead"] is not None else None,
                "worker_id": row["worker_id"],
                "cycle_id": row["cycle_id"],
                "generation_id": row["generation_id"],
            }
        )

    return {
        "generated_at": utc_now_iso(),
        "selection": {
            "top_n": int(top_n),
            "min_composite": min_composite,
        },
        "run": {
            "run_id": run_record["run_id"],
            "git_sha": run_record.get("git_sha"),
            "config_path": run_record.get("config_path"),
            "config_hash": run_record.get("config_hash"),
            "receptor_path": run_record.get("receptor_path"),
            "receptor_hash": run_record.get("receptor_hash"),
            "benchmark_path": run_record.get("benchmark_path"),
            "benchmark_hash": run_record.get("benchmark_hash"),
            "seed": run_record.get("seed"),
            "target_name": config["target"]["name"],
        },
        "candidates": candidates,
    }


def build_local_admet_record(smiles: str) -> dict:
    props = compute_properties(smiles)
    if props is None:
        return {"smiles": smiles, "status": "invalid_smiles"}

    herg_toxicity = predict_herg_toxicity(smiles)
    warhead_score = compute_warhead_score(smiles, props["has_warhead"], props["warhead_type"])
    veber_pass = (props.get("tpsa") or 0.0) <= 140.0 and (props.get("rotatable_bonds") or 0) <= 10
    ro5_pass = (props.get("lipinski_violations") or 0) == 0
    oral_heuristic_pass = ro5_pass and veber_pass and herg_toxicity is not None and herg_toxicity <= 0.5
    return {
        "smiles": smiles,
        "status": "screened",
        **props,
        "herg_toxicity": herg_toxicity,
        "warhead_score": warhead_score,
        "rule_of_five_pass": ro5_pass,
        "veber_pass": veber_pass,
        "oral_heuristic_pass": oral_heuristic_pass,
        "beyond_rule_of_five": bool((props.get("lipinski_violations") or 0) > 0 or (props.get("mw") or 0.0) > 500.0),
    }


def _selectivity_result(
    smiles: str,
    target: dict,
    *,
    random_seed: int,
    scorer: Callable[..., dict | None] = score_molecule,
) -> dict:
    scoring_cfg = target.get("config", {}).get("scoring", {})
    scorer_kwargs = {
        "exhaustiveness": target["exhaustiveness"],
        "random_seed": random_seed,
        "num_modes": target.get("num_modes", 1),
        "scoring_version": scoring_cfg.get("version", "legacy_v1"),
        "reactive_site": target.get("reactive_site"),
        "receptor_structure_path": target.get("structure_path") or target.get("source_pdb_path"),
        "reference_ligand_resname": target.get("reference_ligand_resname"),
        "orientation_params": scoring_cfg.get("orientation"),
        "reference_pose_params": scoring_cfg.get("reference_pose"),
        "orientation_weight": float((scoring_cfg.get("orientation") or {}).get("weight", 2.5)),
        "reference_pose_weight": float((scoring_cfg.get("reference_pose") or {}).get("weight", 0.5)),
    }
    # Filter kwargs to match the scorer's actual signature so we can pass
    # pose-aware fields (orientation_score, etc.) to new-style scorers while
    # staying compatible with old-style scorers that only accept
    # (smiles, receptor_path, center, box_size, exhaustiveness, random_seed).
    signature = inspect.signature(scorer)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    if not accepts_kwargs:
        scorer_kwargs = {key: value for key, value in scorer_kwargs.items() if key in signature.parameters}

    scored = scorer(
        smiles,
        target["receptor_path"],
        target["center"],
        target["box_size"],
        **scorer_kwargs,
    )
    if scored is None:
        return {
            "target_name": target["target_name"],
            "config_path": target["config_path"],
            "status": "invalid_smiles",
        }
    return {
        "target_name": target["target_name"],
        "config_path": target["config_path"],
        "status": "scored" if scored.get("docking_score") is not None else "filtered_or_failed",
        "composite_score": scored.get("composite_score"),
        "docking_score": scored.get("docking_score"),
        "qed": scored.get("qed"),
        "sa_score": scored.get("sa_score"),
        "mw": scored.get("mw"),
        "warhead_type": scored.get("warhead_type"),
        "has_warhead": scored.get("has_warhead"),
    }


def build_selectivity_payload(
    candidates_payload: dict,
    target_contexts: list[dict],
    *,
    base_seed: int = 0,
    scorer: Callable[..., dict | None] = score_molecule,
) -> dict:
    results = []
    primary_target_name = candidates_payload["run"]["target_name"]
    for candidate in candidates_payload["candidates"]:
        per_target = []
        for idx, target in enumerate(target_contexts):
            per_target.append(
                _selectivity_result(
                    candidate["smiles"],
                    target,
                    random_seed=base_seed + idx + candidate["rank"],
                    scorer=scorer,
                )
            )

        primary = next((item for item in per_target if item["target_name"] == primary_target_name), None)
        off_targets = [item for item in per_target if item["target_name"] != primary_target_name]
        best_off_target = None
        if off_targets:
            best_off_target = max(
                off_targets,
                key=lambda item: (item.get("docking_score") is not None, -(item.get("docking_score") or 0.0)),
            )
        docking_delta = None
        if (
            primary
            and best_off_target
            and primary.get("docking_score") is not None
            and best_off_target.get("docking_score") is not None
        ):
            docking_delta = best_off_target["docking_score"] - primary["docking_score"]

        results.append(
            {
                "rank": candidate["rank"],
                "smiles": candidate["smiles"],
                "candidate_slug": candidate["candidate_slug"],
                "original_search_composite": candidate.get("composite_score"),
                "original_search_docking": candidate.get("docking_score"),
                "targets": per_target,
                "best_off_target_name": best_off_target and best_off_target["target_name"],
                "best_off_target_docking": best_off_target and best_off_target.get("docking_score"),
                "docking_delta_off_target_minus_primary": docking_delta,
            }
        )

    return {
        "generated_at": utc_now_iso(),
        "run": candidates_payload["run"],
        "targets": [
            {
                "target_name": target["target_name"],
                "config_path": target["config_path"],
                "receptor_path": target["receptor_path"],
            }
            for target in target_contexts
        ],
        "candidates": results,
    }


def _mapped_pattern_indices(smiles: str, warhead_type: str | None) -> dict | None:
    if not warhead_type or warhead_type not in REACTION_GEOMETRY_PATTERNS:
        return None
    from rdkit import Chem

    pattern_spec = REACTION_GEOMETRY_PATTERNS[warhead_type]
    pattern = Chem.MolFromSmarts(pattern_spec["smarts"])
    molecule = Chem.MolFromSmiles(smiles)
    if pattern is None or molecule is None:
        return None
    match = molecule.GetSubstructMatch(pattern)
    if not match:
        return None
    mapped = {}
    for pattern_idx, mol_idx in enumerate(match):
        atom = pattern.GetAtomWithIdx(pattern_idx)
        if atom.GetAtomMapNum():
            mapped[atom.GetAtomMapNum()] = mol_idx
    if pattern_spec["attack_map"] not in mapped:
        return None
    attack_idx = mapped[pattern_spec["attack_map"]]
    reference_idx = mapped.get(pattern_spec["reference_map"])
    return {
        "warhead_type": warhead_type,
        "attack_atom_index": attack_idx,
        "reference_atom_index": reference_idx,
        "attack_atom_serial_guess": attack_idx + 1,
        "reference_atom_serial_guess": reference_idx + 1 if reference_idx is not None else None,
        "mapping_assumption": "rdkit_heavy_atom_index_to_pdbqt_serial",
        "pattern_smarts": pattern_spec["smarts"],
    }


def infer_reactive_geometry(smiles: str) -> dict | None:
    props = compute_properties(smiles)
    if props is None:
        return None
    return _mapped_pattern_indices(smiles, props.get("warhead_type"))


def pose_records_from_item(item: dict) -> list[dict]:
    pose_records = item.get("pose_records")
    if pose_records:
        return pose_records
    if item.get("pose_path"):
        return [
            {
                "pose_rank": 1,
                "pose_path": item["pose_path"],
                "docking_score": item.get("docking_score"),
            }
        ]
    return []


def build_pose_mapping_audit(
    ligand_input_path: str | os.PathLike,
    pose_records: list[dict],
    reactive_geometry: dict | None,
) -> dict | None:
    if reactive_geometry is None:
        return None

    attack_serial = reactive_geometry.get("attack_atom_serial") or reactive_geometry.get("attack_atom_serial_guess")
    reference_serial = reactive_geometry.get("reference_atom_serial") or reactive_geometry.get("reference_atom_serial_guess")
    ligand_path = Path(ligand_input_path) if ligand_input_path is not None else None
    input_attack = None
    input_reference = None
    if ligand_path is not None and ligand_path.exists():
        input_attack = attack_serial and atom_record(ligand_path, attack_serial)
        input_reference = reference_serial and atom_record(ligand_path, reference_serial)
    pose_checks = []
    for pose in pose_records:
        pose_path = pose.get("pose_path")
        if not pose_path or not Path(pose_path).exists():
            continue
        pose_attack = attack_serial and atom_record(pose_path, attack_serial)
        pose_reference = reference_serial and atom_record(pose_path, reference_serial)
        pose_checks.append(
            {
                "pose_rank": pose.get("pose_rank"),
                "pose_path": pose_path,
                "docking_score": pose.get("docking_score"),
                "attack_serial_present": pose_attack is not None,
                "attack_atom_name": pose_attack and pose_attack.get("name"),
                "reference_serial_present": pose_reference is not None if reference_serial is not None else None,
                "reference_atom_name": pose_reference and pose_reference.get("name"),
            }
        )

    return {
        "mapping_assumption": reactive_geometry.get("mapping_assumption"),
        "attack_atom_serial_guess": attack_serial,
        "reference_atom_serial_guess": reference_serial,
        "ligand_input_path": str(ligand_path.resolve()) if ligand_path and ligand_path.exists() else ligand_input_path,
        "ligand_input_present": bool(ligand_path and ligand_path.exists()),
        "input_attack_atom_name": input_attack and input_attack.get("name"),
        "input_reference_atom_name": input_reference and input_reference.get("name"),
        "input_attack_atom_present": input_attack is not None,
        "input_reference_atom_present": input_reference is not None if reference_serial is not None else None,
        "pose_checks": pose_checks,
    }


def build_covalent_geometry_payload(
    redock_payload: dict,
    *,
    max_distance: float = 4.0,
    min_angle: float = 90.0,
    residue_name: str | None = None,
    residue_number: int | None = None,
    atom_name: str | None = None,
) -> dict:
    run = redock_payload["run"]
    target = redock_payload["target"]
    reactive_site = target.get("reactive_site") or {}
    resolved_residue_name = residue_name or reactive_site.get("residue_name", "CYS")
    resolved_residue_number = int(
        residue_number if residue_number is not None else reactive_site.get("residue_number", 12)
    )
    resolved_atom_name = atom_name or reactive_site.get("atom_name", "SG")
    results = []
    for item in redock_payload["results"]:
        entry = {
            "rank": item.get("rank"),
            "smiles": item.get("smiles"),
            "candidate_slug": item.get("candidate_slug"),
            "status": item.get("status"),
            "warhead_type": item.get("warhead_type"),
            "pose_path": item.get("pose_path"),
        }
        if item.get("status") != "redocked":
            results.append(entry)
            continue
        reactive = item.get("reactive_geometry")
        if not reactive:
            entry["status"] = "missing_reactive_geometry"
            results.append(entry)
            continue
        entry["mapping_status"] = reactive.get("mapping_status")
        if reactive.get("attack_atom_serial") is None:
            entry["status"] = "mapping_not_exact"
            entry["mapping_audit"] = item.get("mapping_audit")
            results.append(entry)
            continue
        try:
            pose_metrics = []
            for pose_record in pose_records_from_item(item):
                metrics = compute_covalent_geometry_metrics(
                    receptor_pdbqt=target["receptor_path"],
                    receptor_structure_path=target.get("structure_path"),
                    pose_pdbqt=pose_record["pose_path"],
                    attack_serial=reactive["attack_atom_serial"],
                    reference_serial=reactive.get("reference_atom_serial"),
                    residue_name=resolved_residue_name,
                    residue_number=resolved_residue_number,
                    atom_name=resolved_atom_name,
                )
                angle = metrics.get("approach_angle_degrees")
                pose_metrics.append(
                    {
                        "pose_rank": pose_record.get("pose_rank"),
                        "pose_path": pose_record.get("pose_path"),
                        "docking_score": pose_record.get("docking_score"),
                        **metrics,
                        "passes_distance": metrics["sg_distance"] <= max_distance,
                        "passes_angle": angle is not None and angle >= min_angle,
                    }
                )
            for pose_metric in pose_metrics:
                pose_metric["passes_geometry"] = bool(
                    pose_metric["passes_distance"] and pose_metric["passes_angle"]
                )

            passing = [pose for pose in pose_metrics if pose["passes_geometry"]]
            if passing:
                best_pose = min(
                    passing,
                    key=lambda pose: (
                        pose.get("docking_score") is None,
                        pose.get("docking_score") if pose.get("docking_score") is not None else float("inf"),
                    ),
                )
                entry.update(best_pose)
                entry["passes_geometry"] = True
                entry["geometry_pass_pose_count"] = len(passing)
                entry["geometry_selection"] = "best_docking_among_geometry_passes"
            elif pose_metrics:
                closest_pose = min(pose_metrics, key=lambda pose: pose["sg_distance"])
                entry.update(closest_pose)
                entry["passes_geometry"] = False
                entry["geometry_pass_pose_count"] = 0
                entry["geometry_selection"] = "closest_pose_by_sg_distance"
            else:
                entry["passes_geometry"] = False
                entry["geometry_pass_pose_count"] = 0
                entry["geometry_selection"] = "no_pose_records"

            entry["pose_evaluations"] = pose_metrics
            entry["evaluated_pose_count"] = len(pose_metrics)
            entry["mapping_audit"] = item.get("mapping_audit")
            entry["status"] = "evaluated"
        except Exception as exc:
            entry["status"] = "geometry_failed"
            entry["error"] = str(exc)
        results.append(entry)

    return {
        "generated_at": utc_now_iso(),
        "run": run,
        "target": target,
        "thresholds": {
            "max_sg_distance": max_distance,
            "min_approach_angle_degrees": min_angle,
            "residue_number": resolved_residue_number,
            "residue_name": resolved_residue_name,
            "atom_name": resolved_atom_name,
        },
        "results": results,
    }


def build_reference_pose_payload(redock_payload: dict) -> dict:
    run = redock_payload["run"]
    target = redock_payload["target"]
    source_pdb_path = target.get("source_pdb_path")
    if not source_pdb_path:
        raise ValueError("Target payload is missing source_pdb_path for reference-pose analysis.")

    reference_context = load_reference_ligand_context(
        source_pdb_path,
        residue_name=target.get("reference_ligand_resname"),
    )
    if reference_context is None:
        raise ValueError(f"No non-water HETATM reference ligand found in {source_pdb_path}")

    results = []
    for item in redock_payload["results"]:
        entry = {
            "rank": item.get("rank"),
            "smiles": item.get("smiles"),
            "candidate_slug": item.get("candidate_slug"),
            "status": item.get("status"),
            "warhead_type": item.get("warhead_type"),
        }
        if item.get("status") != "redocked":
            results.append(entry)
            continue

        pose_metrics = []
        try:
            for pose_record in pose_records_from_item(item):
                metrics = compute_reference_pose_metrics(
                    reference_context["atoms"],
                    pose_record["pose_path"],
                )
                pose_metrics.append(
                    {
                        "pose_rank": pose_record.get("pose_rank"),
                        "pose_path": pose_record.get("pose_path"),
                        "docking_score": pose_record.get("docking_score"),
                        **metrics,
                    }
                )
            if pose_metrics:
                best_pose = min(
                    pose_metrics,
                    key=lambda pose: (
                        pose["mean_nearest_reference_distance"],
                        pose["centroid_distance"],
                    ),
                )
                entry.update(best_pose)
                entry["evaluated_pose_count"] = len(pose_metrics)
                entry["reference_selection"] = "minimum_mean_nearest_reference_distance"
                entry["pose_evaluations"] = pose_metrics
                entry["status"] = "evaluated"
            else:
                entry["status"] = "missing_pose_records"
        except Exception as exc:
            entry["status"] = "reference_failed"
            entry["error"] = str(exc)
        results.append(entry)

    return {
        "generated_at": utc_now_iso(),
        "run": run,
        "target": target,
        "reference_ligand": {
            "source_pdb_path": source_pdb_path,
            "residue_name": reference_context["residue_name"],
            "chain": reference_context["chain"],
            "residue_number": reference_context["residue_number"],
            "atom_count": reference_context["atom_count"],
            "selection_method": reference_context["selection_method"],
        },
        "results": results,
    }


def persist_redocked_pose(
    *,
    smiles: str,
    candidate_dir: str | os.PathLike,
    target_context: dict,
    random_seed: int = 0,
) -> dict:
    candidate_root = Path(candidate_dir).expanduser().resolve()
    candidate_root.mkdir(parents=True, exist_ok=True)
    ligand_input_path = candidate_root / "ligand_input.pdbqt"
    pose_bundle_path = candidate_root / "docked_poses.pdbqt"
    pose_dir = candidate_root / "poses"
    stdout_path = candidate_root / "dock_stdout.txt"
    stderr_path = candidate_root / "dock_stderr.txt"
    num_modes = max(1, int(target_context.get("num_modes", 1)))

    result = {
        "status": "dock_failed",
        "ligand_input_path": str(ligand_input_path),
        "pose_path": None,
        "pose_bundle_path": str(pose_bundle_path),
        "pose_records": [],
        "engine": "unavailable",
        "random_seed": int(random_seed),
        "num_modes_requested": num_modes,
        "reactive_geometry": None,
        "mapping_status": None,
    }

    prepared = prepare_ligand_for_docking(smiles, str(ligand_input_path), random_seed=random_seed)
    if prepared is None:
        result["status"] = "prep_failed"
        return result

    result["reactive_geometry"] = prepared.get("reactive_geometry")
    result["mapping_status"] = prepared.get("mapping_status")

    try:
        docked = dock_prepared_ligand(
            str(ligand_input_path),
            target_context["receptor_path"],
            target_context["center"],
            target_context["box_size"],
            exhaustiveness=target_context["exhaustiveness"],
            random_seed=random_seed,
            num_modes=num_modes,
            output_path=str(pose_bundle_path),
        )
        result["engine"] = docked.get("engine", "unavailable")
        result["returncode"] = docked.get("returncode")
        result["pose_records"] = docked.get("pose_records", [])
        if docked.get("pose_records"):
            scoring_cfg = target_context.get("config", {}).get("scoring", {})
            reference_context = None
            if target_context.get("reference_ligand_resname") and target_context.get("source_pdb_path"):
                try:
                    reference_context = load_reference_ligand_context(
                        target_context["source_pdb_path"],
                        residue_name=target_context.get("reference_ligand_resname"),
                    )
                except Exception:
                    reference_context = None
            pose_panel = evaluate_pose_panel(
                pose_records=docked.get("pose_records", []),
                receptor_pdbqt=target_context["receptor_path"],
                receptor_structure_path=target_context.get("structure_path"),
                reactive_geometry=prepared.get("reactive_geometry"),
                reactive_site=target_context.get("reactive_site"),
                reference_context=reference_context,
                scoring_version=scoring_cfg.get("version", "legacy_v1"),
                orientation_params=scoring_cfg.get("orientation"),
                reference_pose_params=scoring_cfg.get("reference_pose"),
                orientation_weight=float((scoring_cfg.get("orientation") or {}).get("weight", 2.5)),
                reference_pose_weight=float((scoring_cfg.get("reference_pose") or {}).get("weight", 0.5)),
            )
            result.update(
                {
                    "selected_pose_rank": pose_panel.get("selected_pose_rank"),
                    "pose_count": pose_panel.get("pose_count"),
                    "orientation_score": pose_panel.get("orientation_score"),
                    "reference_pose_score": pose_panel.get("reference_pose_score"),
                    "sg_distance": pose_panel.get("sg_distance"),
                    "approach_angle_degrees": pose_panel.get("approach_angle_degrees"),
                    "attack_atom_serial": pose_panel.get("attack_atom_serial"),
                    "reference_atom_serial": pose_panel.get("reference_atom_serial"),
                    "attack_mapping_distance": pose_panel.get("attack_mapping_distance"),
                    "reference_mapping_distance": pose_panel.get("reference_mapping_distance"),
                }
            )
            if pose_panel.get("selected_pose_path"):
                result["status"] = "redocked"
                result["docking_score"] = pose_panel.get("docking_score")
                result["pose_path"] = pose_panel.get("selected_pose_path")
        return result
    except Exception as exc:
        stderr_path.write_text(str(exc), encoding="utf-8")
        result["engine"] = "unavailable"
        result["error"] = str(exc)
        return result
