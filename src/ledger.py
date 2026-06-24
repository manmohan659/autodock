"""
Run ledger and schema helpers for reproducible experiment tracking.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    git_sha TEXT,
    config_path TEXT,
    config_hash TEXT,
    scoring_code_hash TEXT,
    fragment_path TEXT,
    fragment_hash TEXT,
    receptor_path TEXT,
    receptor_hash TEXT,
    benchmark_path TEXT,
    benchmark_hash TEXT,
    seed INTEGER,
    snapshot_dir TEXT,
    manifest_path TEXT,
    manifest_hash TEXT,
    worker_seeds_json TEXT,
    engine_versions_json TEXT,
    status TEXT,
    notes_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


MOLECULE_EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS molecule_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    worker_id INTEGER,
    cycle_id INTEGER,
    generation_id INTEGER,
    event_status TEXT NOT NULL,
    smiles TEXT,
    selfies TEXT,
    composite_score REAL,
    docking_score REAL,
    qed REAL,
    sa_score REAL,
    lipinski_violations INTEGER,
    logp REAL,
    mw REAL,
    herg_toxicity REAL,
    warhead_score REAL,
    selected_pose_rank INTEGER,
    pose_count INTEGER,
    orientation_score REAL,
    reference_pose_score REAL,
    sg_distance REAL,
    approach_angle_degrees REAL,
    mapping_status TEXT,
    attack_atom_serial INTEGER,
    reference_atom_serial INTEGER,
    attack_mapping_distance REAL,
    reference_mapping_distance REAL,
    warhead_type TEXT,
    has_warhead INTEGER,
    tpsa REAL,
    hba INTEGER,
    hbd INTEGER,
    rotatable_bonds INTEGER,
    rings INTEGER,
    num_heavy_atoms INTEGER,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_molecule_events_run_score
    ON molecule_events(run_id, composite_score DESC);
CREATE INDEX IF NOT EXISTS idx_molecule_events_run_smiles
    ON molecule_events(run_id, smiles);
CREATE INDEX IF NOT EXISTS idx_molecule_events_run_cycle
    ON molecule_events(run_id, cycle_id, generation_id);
"""


CYCLES_SCHEMA = """
CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    worker_id INTEGER,
    cycle_id INTEGER,
    seed INTEGER,
    generations_completed INTEGER,
    molecules_scored INTEGER,
    molecules_docked INTEGER,
    best_composite_score REAL,
    best_smiles TEXT,
    population_diversity REAL,
    wall_time_seconds REAL,
    timestamp TEXT
);

CREATE INDEX IF NOT EXISTS idx_cycles_run_worker_cycle
    ON cycles(run_id, worker_id, cycle_id);
"""


STRATEGY_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS strategy_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    commit_hash TEXT,
    description TEXT,
    best_score_before REAL,
    best_score_after REAL,
    status TEXT,
    timestamp TEXT
);
"""


BEST_PER_RUN_VIEW = """
CREATE VIEW IF NOT EXISTS molecule_best_per_run AS
SELECT
    id,
    run_id,
    worker_id,
    cycle_id,
    generation_id,
    event_status,
    smiles,
    selfies,
    composite_score,
    docking_score,
    qed,
    sa_score,
    lipinski_violations,
    logp,
    mw,
    herg_toxicity,
    warhead_score,
    selected_pose_rank,
    pose_count,
    orientation_score,
    reference_pose_score,
    sg_distance,
    approach_angle_degrees,
    mapping_status,
    attack_atom_serial,
    reference_atom_serial,
    attack_mapping_distance,
    reference_mapping_distance,
    warhead_type,
    has_warhead,
    tpsa,
    hba,
    hbd,
    rotatable_bonds,
    rings,
    num_heavy_atoms,
    timestamp
FROM (
    SELECT
        me.*,
        ROW_NUMBER() OVER (
            PARTITION BY me.run_id, me.smiles
            ORDER BY COALESCE(me.composite_score, -1e308) DESC, me.id DESC
        ) AS row_num
    FROM molecule_events me
    WHERE me.smiles IS NOT NULL
) ranked
WHERE row_num = 1;
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _column_exists(conn: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    if not _table_exists(conn, table_name):
        return False
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(row["name"] == column_name for row in rows)


def _ensure_column(conn: sqlite3.Connection, table_name: str, column_sql: str) -> None:
    column_name = column_sql.split()[0]
    if not _column_exists(conn, table_name, column_name):
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_sql}")


def init_database(db_path: str) -> None:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = connect(db_path)
    try:
        conn.executescript(RUNS_SCHEMA)
        conn.executescript(MOLECULE_EVENTS_SCHEMA)
        conn.executescript(CYCLES_SCHEMA)
        conn.executescript(STRATEGY_LOG_SCHEMA)

        # Migrate legacy tables in place if they already exist.
        if _table_exists(conn, "runs"):
            _ensure_column(conn, "runs", "scoring_code_hash TEXT")
        if _table_exists(conn, "cycles"):
            _ensure_column(conn, "cycles", "run_id TEXT")
            _ensure_column(conn, "cycles", "seed INTEGER")
        if _table_exists(conn, "strategy_log"):
            _ensure_column(conn, "strategy_log", "run_id TEXT")
        if _table_exists(conn, "molecule_events"):
            _ensure_column(conn, "molecule_events", "selected_pose_rank INTEGER")
            _ensure_column(conn, "molecule_events", "pose_count INTEGER")
            _ensure_column(conn, "molecule_events", "orientation_score REAL")
            _ensure_column(conn, "molecule_events", "reference_pose_score REAL")
            _ensure_column(conn, "molecule_events", "sg_distance REAL")
            _ensure_column(conn, "molecule_events", "approach_angle_degrees REAL")
            _ensure_column(conn, "molecule_events", "mapping_status TEXT")
            _ensure_column(conn, "molecule_events", "attack_atom_serial INTEGER")
            _ensure_column(conn, "molecule_events", "reference_atom_serial INTEGER")
            _ensure_column(conn, "molecule_events", "attack_mapping_distance REAL")
            _ensure_column(conn, "molecule_events", "reference_mapping_distance REAL")

        conn.execute("DROP VIEW IF EXISTS molecule_best_per_run")
        conn.executescript(BEST_PER_RUN_VIEW)
        conn.commit()
    finally:
        conn.close()


def register_run(db_path: str, run_record: dict) -> None:
    payload = {
        "run_id": run_record["run_id"],
        "git_sha": run_record.get("git_sha"),
        "config_path": run_record.get("config_path"),
        "config_hash": run_record.get("config_hash"),
        "scoring_code_hash": run_record.get("scoring_code_hash"),
        "fragment_path": run_record.get("fragment_path"),
        "fragment_hash": run_record.get("fragment_hash"),
        "receptor_path": run_record.get("receptor_path"),
        "receptor_hash": run_record.get("receptor_hash"),
        "benchmark_path": run_record.get("benchmark_path"),
        "benchmark_hash": run_record.get("benchmark_hash"),
        "seed": run_record.get("seed"),
        "snapshot_dir": run_record.get("snapshot_dir"),
        "manifest_path": run_record.get("manifest_path"),
        "manifest_hash": run_record.get("manifest_hash"),
        "worker_seeds_json": run_record.get("worker_seeds_json"),
        "engine_versions_json": run_record.get("engine_versions_json"),
        "status": run_record.get("status"),
        "notes_json": run_record.get("notes_json"),
        "created_at": run_record.get("created_at") or utc_now_iso(),
        "updated_at": utc_now_iso(),
    }

    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO runs (
                run_id, git_sha, config_path, config_hash, scoring_code_hash, fragment_path, fragment_hash,
                receptor_path, receptor_hash, benchmark_path, benchmark_hash, seed,
                snapshot_dir, manifest_path, manifest_hash, worker_seeds_json,
                engine_versions_json, status, notes_json, created_at, updated_at
            ) VALUES (
                :run_id, :git_sha, :config_path, :config_hash, :scoring_code_hash, :fragment_path, :fragment_hash,
                :receptor_path, :receptor_hash, :benchmark_path, :benchmark_hash, :seed,
                :snapshot_dir, :manifest_path, :manifest_hash, :worker_seeds_json,
                :engine_versions_json, :status, :notes_json, :created_at, :updated_at
            )
            ON CONFLICT(run_id) DO UPDATE SET
                git_sha=excluded.git_sha,
                config_path=excluded.config_path,
                config_hash=excluded.config_hash,
                scoring_code_hash=excluded.scoring_code_hash,
                fragment_path=excluded.fragment_path,
                fragment_hash=excluded.fragment_hash,
                receptor_path=excluded.receptor_path,
                receptor_hash=excluded.receptor_hash,
                benchmark_path=excluded.benchmark_path,
                benchmark_hash=excluded.benchmark_hash,
                seed=excluded.seed,
                snapshot_dir=excluded.snapshot_dir,
                manifest_path=excluded.manifest_path,
                manifest_hash=excluded.manifest_hash,
                worker_seeds_json=excluded.worker_seeds_json,
                engine_versions_json=excluded.engine_versions_json,
                status=excluded.status,
                notes_json=excluded.notes_json,
                updated_at=excluded.updated_at
            """,
            payload,
        )
        conn.commit()
    finally:
        conn.close()


def update_run_status(db_path: str, run_id: str, status: str) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
            (status, utc_now_iso(), run_id),
        )
        conn.commit()
    finally:
        conn.close()


def update_run_manifest(db_path: str, run_id: str, manifest_path: str, manifest_hash: str) -> None:
    snapshot_dir = str(Path(manifest_path).resolve().parent)
    conn = connect(db_path)
    try:
        conn.execute(
            """
            UPDATE runs
            SET manifest_path = ?, manifest_hash = ?, snapshot_dir = ?, updated_at = ?
            WHERE run_id = ?
            """,
            (manifest_path, manifest_hash, snapshot_dir, utc_now_iso(), run_id),
        )
        conn.commit()
    finally:
        conn.close()


def load_run_record(db_path: str, run_id: str | None = None) -> dict:
    conn = connect(db_path)
    try:
        resolved = resolve_run_id(conn, run_id)
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (resolved,)).fetchone()
        if row is None:
            raise ValueError(f"Run not found: {resolved}")
        return dict(row)
    finally:
        conn.close()


def resolve_run_id(conn_or_db: sqlite3.Connection | str, run_id: str | None = None) -> str:
    if run_id:
        return run_id

    needs_close = not isinstance(conn_or_db, sqlite3.Connection)
    conn = connect(conn_or_db) if needs_close else conn_or_db
    try:
        row = conn.execute(
            "SELECT run_id FROM runs ORDER BY created_at DESC, run_id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise ValueError("No runs recorded in the database.")
        return row["run_id"]
    finally:
        if needs_close:
            conn.close()


def insert_molecule_events(db_path: str, events: list[dict]) -> None:
    if not events:
        return

    rows = []
    timestamp = utc_now_iso()
    for event in events:
        rows.append(
            (
                event["run_id"],
                event.get("worker_id"),
                event.get("cycle_id"),
                event.get("generation_id"),
                event.get("event_status", "unknown"),
                event.get("smiles"),
                event.get("selfies"),
                event.get("composite_score"),
                event.get("docking_score"),
                event.get("qed"),
                event.get("sa_score"),
                event.get("lipinski_violations"),
                event.get("logp"),
                event.get("mw"),
                event.get("herg_toxicity"),
                event.get("warhead_score"),
                event.get("selected_pose_rank"),
                event.get("pose_count"),
                event.get("orientation_score"),
                event.get("reference_pose_score"),
                event.get("sg_distance"),
                event.get("approach_angle_degrees"),
                event.get("mapping_status"),
                event.get("attack_atom_serial"),
                event.get("reference_atom_serial"),
                event.get("attack_mapping_distance"),
                event.get("reference_mapping_distance"),
                event.get("warhead_type"),
                int(bool(event.get("has_warhead"))) if event.get("has_warhead") is not None else None,
                event.get("tpsa"),
                event.get("hba"),
                event.get("hbd"),
                event.get("rotatable_bonds"),
                event.get("rings"),
                event.get("num_heavy_atoms"),
                event.get("timestamp") or timestamp,
            )
        )

    conn = connect(db_path)
    try:
        conn.executemany(
            """
            INSERT INTO molecule_events (
                run_id, worker_id, cycle_id, generation_id, event_status, smiles, selfies,
                composite_score, docking_score, qed, sa_score, lipinski_violations, logp,
                mw, herg_toxicity, warhead_score, selected_pose_rank, pose_count,
                orientation_score, reference_pose_score, sg_distance, approach_angle_degrees,
                mapping_status, attack_atom_serial, reference_atom_serial,
                attack_mapping_distance, reference_mapping_distance, warhead_type,
                has_warhead, tpsa, hba, hbd, rotatable_bonds, rings, num_heavy_atoms,
                timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def insert_cycle(
    db_path: str,
    *,
    run_id: str,
    worker_id: int,
    cycle_id: int,
    seed: int,
    generations: int,
    molecules_scored: int,
    molecules_docked: int,
    best_score: float,
    best_smiles: str,
    diversity: float,
    wall_time: float,
) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO cycles (
                run_id, worker_id, cycle_id, seed, generations_completed, molecules_scored,
                molecules_docked, best_composite_score, best_smiles, population_diversity,
                wall_time_seconds, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                worker_id,
                cycle_id,
                seed,
                generations,
                molecules_scored,
                molecules_docked,
                best_score,
                best_smiles,
                diversity,
                wall_time,
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_global_best(db_path: str, run_id: str | None = None) -> tuple[str | None, float]:
    conn = connect(db_path)
    try:
        resolved = resolve_run_id(conn, run_id)
        row = conn.execute(
            """
            SELECT smiles, composite_score
            FROM molecule_best_per_run
            WHERE run_id = ?
            ORDER BY composite_score DESC, id DESC
            LIMIT 1
            """,
            (resolved,),
        ).fetchone()
        if row is None:
            return None, float("-inf")
        return row["smiles"], row["composite_score"]
    finally:
        conn.close()


def log_strategy_result(
    db_path: str,
    *,
    run_id: str | None,
    commit_hash: str,
    description: str,
    best_before: float,
    best_after: float,
    status: str,
) -> None:
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO strategy_log (
                run_id, commit_hash, description, best_score_before,
                best_score_after, status, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, commit_hash, description, best_before, best_after, status, utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()
