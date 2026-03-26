"""
Shared report and audit queries built from the run ledger.
"""

from __future__ import annotations

import json
from pathlib import Path

from ledger import connect, load_run_record, resolve_run_id


def load_reference_manifest(path: str | None) -> dict:
    if not path:
        raise FileNotFoundError("Benchmark manifest path is missing for this run.")

    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "scores" not in data or not isinstance(data["scores"], dict) or not data["scores"]:
        raise ValueError(f"Benchmark manifest is invalid: {manifest_path}")
    return data


def build_run_report_data(db_path: str, run_id: str | None = None) -> dict:
    run_record = load_run_record(db_path, run_id)
    benchmark = load_reference_manifest(run_record.get("benchmark_path"))

    conn = connect(db_path)
    try:
        resolved = resolve_run_id(conn, run_record["run_id"])

        counts = conn.execute(
            """
            SELECT
                COUNT(*) AS total_event_count,
                SUM(CASE WHEN composite_score IS NOT NULL THEN 1 ELSE 0 END) AS scored_event_count,
                SUM(CASE WHEN docking_score IS NOT NULL THEN 1 ELSE 0 END) AS docking_event_count,
                SUM(CASE WHEN composite_score > 0 THEN 1 ELSE 0 END) AS positive_event_count,
                SUM(CASE WHEN sg_distance IS NOT NULL THEN 1 ELSE 0 END) AS orientation_evaluated_count,
                SUM(
                    CASE WHEN sg_distance IS NOT NULL
                              AND approach_angle_degrees IS NOT NULL
                              AND sg_distance <= 4.0
                              AND approach_angle_degrees >= 90.0
                         THEN 1 ELSE 0 END
                ) AS geometry_ready_count,
                COUNT(DISTINCT CASE WHEN smiles IS NOT NULL THEN smiles END) AS unique_canonical_smiles,
                COUNT(DISTINCT CASE WHEN composite_score > 0 AND smiles IS NOT NULL THEN smiles END)
                    AS unique_positive_smiles
            FROM molecule_events
            WHERE run_id = ?
            """,
            (resolved,),
        ).fetchone()

        top_hits = conn.execute(
            """
            SELECT
                smiles, composite_score, docking_score, qed, sa_score, mw,
                warhead_type, has_warhead, cycle_id, generation_id, worker_id, id,
                selected_pose_rank, pose_count, orientation_score, reference_pose_score,
                sg_distance, approach_angle_degrees, mapping_status
            FROM molecule_best_per_run
            WHERE run_id = ? AND composite_score IS NOT NULL
            ORDER BY composite_score DESC, id DESC
            LIMIT 20
            """,
            (resolved,),
        ).fetchall()

        cycles = conn.execute(
            """
            SELECT
                worker_id, cycle_id, generations_completed, molecules_scored,
                molecules_docked, best_composite_score, best_smiles,
                population_diversity, wall_time_seconds, timestamp
            FROM cycles
            WHERE run_id = ?
            ORDER BY worker_id, cycle_id
            """,
            (resolved,),
        ).fetchall()

        legacy_sentinel_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM molecule_events
            WHERE run_id = ? AND composite_score = -999
            """,
            (resolved,),
        ).fetchone()[0]
    finally:
        conn.close()

    top_hit_dicts = []
    for rank, row in enumerate(top_hits, 1):
        top_hit_dicts.append(
            {
                "rank": rank,
                "smiles": row["smiles"],
                "composite": round(row["composite_score"], 4) if row["composite_score"] is not None else None,
                "docking": round(row["docking_score"], 3) if row["docking_score"] is not None else None,
                "qed": round(row["qed"], 4) if row["qed"] is not None else None,
                "sa": round(row["sa_score"], 4) if row["sa_score"] is not None else None,
                "mw": round(row["mw"], 4) if row["mw"] is not None else None,
                "warhead_type": row["warhead_type"],
                "has_warhead": bool(row["has_warhead"]) if row["has_warhead"] is not None else None,
                "selected_pose_rank": row["selected_pose_rank"],
                "pose_count": row["pose_count"],
                "orientation_score": round(row["orientation_score"], 4) if row["orientation_score"] is not None else None,
                "reference_pose_score": round(row["reference_pose_score"], 4) if row["reference_pose_score"] is not None else None,
                "sg_distance": round(row["sg_distance"], 3) if row["sg_distance"] is not None else None,
                "approach_angle_degrees": round(row["approach_angle_degrees"], 2) if row["approach_angle_degrees"] is not None else None,
                "mapping_status": row["mapping_status"],
                "worker_id": row["worker_id"],
                "cycle_id": row["cycle_id"],
                "generation_id": row["generation_id"],
            }
        )

    cycle_history = []
    for row in cycles:
        cycle_history.append(
            {
                "worker_id": row["worker_id"],
                "cycle": row["cycle_id"],
                "generations_completed": row["generations_completed"],
                "molecules_scored": row["molecules_scored"],
                "molecules_docked": row["molecules_docked"],
                "best_score": round(row["best_composite_score"], 4) if row["best_composite_score"] is not None else None,
                "best_smiles": row["best_smiles"],
                "population_diversity": round(row["population_diversity"], 4) if row["population_diversity"] is not None else None,
                "wall_time_seconds": round(row["wall_time_seconds"], 2) if row["wall_time_seconds"] is not None else None,
                "timestamp": row["timestamp"],
            }
        )

    top_hit = top_hit_dicts[0] if top_hit_dicts else None

    return {
        "run": {
            "run_id": run_record["run_id"],
            "git_sha": run_record.get("git_sha"),
            "config_hash": run_record.get("config_hash"),
            "scoring_code_hash": run_record.get("scoring_code_hash"),
            "fragment_hash": run_record.get("fragment_hash"),
            "receptor_hash": run_record.get("receptor_hash"),
            "benchmark_hash": run_record.get("benchmark_hash"),
            "manifest_hash": run_record.get("manifest_hash"),
            "seed": run_record.get("seed"),
            "status": run_record.get("status"),
            "snapshot_dir": run_record.get("snapshot_dir"),
            "manifest_path": run_record.get("manifest_path"),
            "engine_versions": json.loads(run_record.get("engine_versions_json") or "{}"),
            "worker_seeds": json.loads(run_record.get("worker_seeds_json") or "{}"),
            "artifact_uris": {
                "db": run_record.get("snapshot_dir") and str(Path(run_record["snapshot_dir"]) / "results.db"),
                "benchmark_manifest": run_record.get("benchmark_path"),
                "snapshot_manifest": run_record.get("manifest_path"),
            },
        },
        "summary": {
            "total_cycles": len(cycle_history),
            "total_event_count": int(counts["total_event_count"] or 0),
            "total_scored_events": int(counts["scored_event_count"] or 0),
            "total_docking_events": int(counts["docking_event_count"] or 0),
            "positive_event_count": int(counts["positive_event_count"] or 0),
            "orientation_evaluated_count": int(counts["orientation_evaluated_count"] or 0),
            "geometry_ready_count": int(counts["geometry_ready_count"] or 0),
            "unique_canonical_smiles": int(counts["unique_canonical_smiles"] or 0),
            "unique_positive_smiles": int(counts["unique_positive_smiles"] or 0),
            "best_composite_score": top_hit["composite"] if top_hit else None,
            "best_smiles": top_hit["smiles"] if top_hit else None,
            "best_docking_score": top_hit["docking"] if top_hit else None,
            "best_orientation_score": top_hit["orientation_score"] if top_hit else None,
            "legacy_failure_sentinel_count": int(legacy_sentinel_count or 0),
        },
        "benchmarks": benchmark,
        "top_hits": top_hit_dicts,
        "cycle_history": cycle_history,
    }


def validate_report_payload(report: dict) -> list[str]:
    errors = []
    summary = report.get("summary", {})
    top_hits = report.get("top_hits", [])
    top_hit = top_hits[0] if top_hits else None

    if summary.get("legacy_failure_sentinel_count"):
        errors.append("Legacy -999 sentinel values are present in molecule_events.")

    if top_hit:
        if summary.get("best_composite_score") != top_hit.get("composite"):
            errors.append("Summary best_composite_score does not match top_hits[0].composite.")
        if summary.get("best_smiles") != top_hit.get("smiles"):
            errors.append("Summary best_smiles does not match top_hits[0].smiles.")

    benchmarks = report.get("benchmarks", {})
    if not benchmarks.get("scores"):
        errors.append("Benchmark manifest is missing scored references.")
    benchmark_meta = benchmarks.get("metadata", {})

    run_meta = report.get("run", {})
    if not run_meta.get("run_id"):
        errors.append("Run metadata is missing run_id.")
    if not run_meta.get("config_hash"):
        errors.append("Run metadata is missing config_hash.")
    if not run_meta.get("scoring_code_hash"):
        errors.append("Run metadata is missing scoring_code_hash.")
    if not run_meta.get("receptor_hash"):
        errors.append("Run metadata is missing receptor_hash.")
    if benchmark_meta.get("config_hash") and run_meta.get("config_hash") != benchmark_meta.get("config_hash"):
        errors.append("Benchmark manifest config_hash does not match run config_hash.")
    if benchmark_meta.get("scoring_code_hash") and run_meta.get("scoring_code_hash") != benchmark_meta.get("scoring_code_hash"):
        errors.append("Benchmark manifest scoring_code_hash does not match run scoring_code_hash.")
    if benchmark_meta.get("receptor_hash") and run_meta.get("receptor_hash") != benchmark_meta.get("receptor_hash"):
        errors.append("Benchmark manifest receptor_hash does not match run receptor_hash.")

    return errors
