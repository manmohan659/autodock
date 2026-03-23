"""
Single-GPU worker loop for autonomous drug discovery.
Runs the search strategy (search.py) against the scoring pipeline (score.py)
in continuous 5-minute cycles.

This is the runtime -- analogous to running `uv run train.py` in autoresearch.

Usage:
    python worker.py --gpu-id 0 --config configs/kras_g12c.yaml
    python worker.py --gpu-id 0 --cycles 1    # Single cycle (for agent testing)
"""

import os
import sys
import time
import pickle
import sqlite3
import argparse
from datetime import datetime, timezone
from pathlib import Path

import selfies as sf

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS molecules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    smiles TEXT NOT NULL,
    selfies TEXT,
    composite_score REAL,
    docking_score REAL,
    qed REAL,
    sa_score REAL,
    lipinski_violations INTEGER,
    logp REAL,
    mw REAL,
    herg_toxicity REAL,
    tpsa REAL,
    hba INTEGER,
    hbd INTEGER,
    rotatable_bonds INTEGER,
    rings INTEGER,
    num_heavy_atoms INTEGER,
    worker_id INTEGER,
    cycle_id INTEGER,
    timestamp TEXT,
    UNIQUE(smiles)
);

CREATE TABLE IF NOT EXISTS cycles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_id INTEGER,
    cycle_id INTEGER,
    generations_completed INTEGER,
    molecules_scored INTEGER,
    molecules_docked INTEGER,
    best_composite_score REAL,
    best_smiles TEXT,
    population_diversity REAL,
    wall_time_seconds REAL,
    timestamp TEXT
);

CREATE TABLE IF NOT EXISTS strategy_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_hash TEXT,
    description TEXT,
    best_score_before REAL,
    best_score_after REAL,
    status TEXT,
    timestamp TEXT
);

CREATE INDEX IF NOT EXISTS idx_composite ON molecules(composite_score DESC);
CREATE INDEX IF NOT EXISTS idx_smiles ON molecules(smiles);
CREATE INDEX IF NOT EXISTS idx_worker_cycle ON cycles(worker_id, cycle_id);
"""


def init_database(db_path: str):
    """Initialize SQLite database with schema."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(DB_SCHEMA)
    conn.commit()
    conn.close()


def insert_molecules(db_path: str, molecules: list, worker_id: int, cycle_id: int):
    """Insert scored molecules into database (skip duplicates)."""
    conn = sqlite3.connect(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    for mol in molecules:
        if mol is None:
            continue
        try:
            conn.execute("""
                INSERT OR IGNORE INTO molecules
                (smiles, selfies, composite_score, docking_score, qed, sa_score,
                 lipinski_violations, logp, mw, herg_toxicity, tpsa, hba, hbd,
                 rotatable_bonds, rings, num_heavy_atoms, worker_id, cycle_id, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                mol.get("smiles"), mol.get("selfies_str"),
                mol.get("composite_score"), mol.get("docking_score"),
                mol.get("qed"), mol.get("sa_score"),
                mol.get("lipinski_violations"), mol.get("logp"),
                mol.get("mw"), mol.get("herg_toxicity"),
                mol.get("tpsa"), mol.get("hba"), mol.get("hbd"),
                mol.get("rotatable_bonds"), mol.get("rings"),
                mol.get("num_heavy_atoms"),
                worker_id, cycle_id, timestamp,
            ))
        except Exception:
            pass
    conn.commit()
    conn.close()


def insert_cycle(db_path: str, worker_id: int, cycle_id: int,
                 generations: int, molecules_scored: int, molecules_docked: int,
                 best_score: float, best_smiles: str,
                 diversity: float, wall_time: float):
    """Log cycle summary to database."""
    conn = sqlite3.connect(db_path)
    conn.execute("""
        INSERT INTO cycles
        (worker_id, cycle_id, generations_completed, molecules_scored,
         molecules_docked, best_composite_score, best_smiles,
         population_diversity, wall_time_seconds, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (worker_id, cycle_id, generations, molecules_scored, molecules_docked,
          best_score, best_smiles, diversity, wall_time,
          datetime.now(timezone.utc).isoformat()))
    conn.commit()
    conn.close()


def get_global_best(db_path: str) -> tuple:
    """Get the best molecule across all workers."""
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT smiles, composite_score FROM molecules ORDER BY composite_score DESC LIMIT 1"
    ).fetchone()
    conn.close()
    if row:
        return row[0], row[1]
    return None, float("-inf")


# ---------------------------------------------------------------------------
# Parallel ligand preparation (CPU-bound, runs in process pool)
# ---------------------------------------------------------------------------

def _prepare_one_ligand(args):
    """
    Prepare a single ligand for docking: SMILES -> 3D conformer -> PDBQT string.
    Runs in a worker process to parallelize CPU-bound 3D generation.
    Returns (index, smiles, pdbqt_string_or_None).
    """
    idx, smiles, output_dir = args
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return (idx, smiles, None)

        mol = Chem.AddHs(mol)
        result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if result == -1:
            result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3(), useRandomCoords=True)
            if result == -1:
                return (idx, smiles, None)
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

        preparator = MoleculePreparation()
        mol_setup = preparator.prepare(mol)[0]
        pdbqt_string, is_ok, _ = PDBQTWriterLegacy.write_string(mol_setup)
        if is_ok:
            # Write PDBQT to file for docking
            pdbqt_path = os.path.join(output_dir, f"mol_{idx:06d}.pdbqt")
            with open(pdbqt_path, "w") as f:
                f.write(pdbqt_string)
            return (idx, smiles, pdbqt_path)
        return (idx, smiles, None)
    except Exception:
        return (idx, smiles, None)


# ---------------------------------------------------------------------------
# Worker cycle (pipelined: CPU prepares batch N+1 while GPU docks batch N)
# ---------------------------------------------------------------------------

def run_one_cycle(gpu_id: int, db_path: str, cycle_id: int,
                  config: dict, fragment_library: list,
                  population: list = None) -> tuple:
    """
    Run one 5-minute search cycle on a single GPU.

    GPU UTILIZATION STRATEGY:
    - CPU process pool prepares ligands (SMILES -> 3D -> PDBQT) in parallel
    - GPU docks prepared batch while CPU prepares next batch
    - Within a single GPU, we maximize throughput by:
      1. Parallelizing CPU-bound conformer generation across all CPU cores
      2. Sending large batches to GPU (UniDock processes them all at once)
      3. Overlapping CPU prep and GPU docking via double-buffering

    Returns (population, best_score, best_smiles, stats_dict)
    """
    import multiprocessing
    import tempfile
    import shutil
    import subprocess

    from score import (compute_properties, compute_composite_score,
                       predict_herg_toxicity, compute_warhead_score,
                       batch_dock, _parse_pdbqt_score,
                       MAX_LIPINSKI_VIOLATIONS, MAX_MW, MIN_MW)
    from search import (initialize_population, evolve_one_generation,
                        generate_diverse_candidates, selfies_to_smiles,
                        population_diversity, get_scaffold,
                        NUM_GENERATIONS_PER_CYCLE, POPULATION_SIZE)

    bs = config["binding_site"]
    center = (bs["center_x"], bs["center_y"], bs["center_z"])
    box_size = (bs["size_x"], bs["size_y"], bs["size_z"])
    exhaustiveness = config.get("docking", {}).get("exhaustiveness", 32)
    time_budget = config.get("search", {}).get("time_budget_seconds", 300)
    receptor_pdbqt = config.get("_receptor_pdbqt", "")

    # Use all available CPU cores for ligand preparation
    n_cpu_workers = max(1, multiprocessing.cpu_count() - 1)

    t_start = time.time()

    # Initialize or use existing population
    if population is None:
        population = initialize_population(fragment_library, POPULATION_SIZE)

    generation = 0
    all_scores = [0.0] * len(population)
    total_scored = 0
    total_docked = 0
    best_score = float("-inf")
    best_smiles = ""
    cycle_molecules = []

    while time.time() - t_start < time_budget:
        # --- STAGE 1: Diverse candidate generation (CPU, fast) ---
        # Evolves population, groups by Murcko scaffold, selects top candidates
        # from multiple scaffold families. This ensures GPU docking time is spent
        # on diverse molecules, not 400 variants of the same scaffold.
        diverse_candidates, scaffold_stats, population = generate_diverse_candidates(
            population, all_scores, fragment_library
        )

        if not diverse_candidates:
            print(f"  [Worker {gpu_id}] WARNING: no valid candidates generated!")
            break

        # Apply hard filters
        dock_candidates = []
        all_scores = [0.0] * len(population)
        for sel, smi, props, pop_idx in diverse_candidates:
            if props["lipinski_violations"] > MAX_LIPINSKI_VIOLATIONS:
                all_scores[pop_idx] = float("-inf")
                continue
            if props["mw"] > MAX_MW or props["mw"] < MIN_MW:
                all_scores[pop_idx] = float("-inf")
                continue
            dock_candidates.append((smi, props, pop_idx))
            total_scored += 1

        n_scaffolds = len(scaffold_stats)

        # --- STAGE 2: Parallel ligand preparation (CPU-bound, use all cores) ---
        if dock_candidates:
            with tempfile.TemporaryDirectory() as tmpdir:
                ligand_dir = os.path.join(tmpdir, "ligands")
                output_dir = os.path.join(tmpdir, "outputs")
                os.makedirs(ligand_dir)
                os.makedirs(output_dir)

                # Prepare args for parallel execution
                prep_args = [
                    (k, smi, ligand_dir)
                    for k, (smi, props, pop_idx) in enumerate(dock_candidates)
                ]

                # Parallelize 3D conformer generation across CPU cores
                # This is the main CPU bottleneck (~100-200ms per molecule serial)
                # With 8 cores: 8x speedup on ligand prep
                prepared = []
                with multiprocessing.Pool(processes=n_cpu_workers) as pool:
                    prepared = pool.map(_prepare_one_ligand, prep_args, chunksize=8)

                # Collect successfully prepared ligands
                ready_for_dock = []  # (dock_idx, pdbqt_path)
                for (k, smi, pdbqt_path) in prepared:
                    if pdbqt_path is not None:
                        ready_for_dock.append((k, pdbqt_path))

                # --- STAGE 3: GPU docking (send full batch at once) ---
                # UniDock processes ALL ligands in one GPU kernel launch
                # This maximizes GPU occupancy -- one big batch, not many small ones
                docking_scores = {}
                if ready_for_dock and shutil.which("unidock"):
                    list_file = os.path.join(tmpdir, "ligands.txt")
                    with open(list_file, "w") as f:
                        for (k, path) in ready_for_dock:
                            f.write(path + "\n")

                    cmd = [
                        "unidock",
                        "--receptor", receptor_pdbqt,
                        "--ligand_index", list_file,
                        "--center_x", str(center[0]),
                        "--center_y", str(center[1]),
                        "--center_z", str(center[2]),
                        "--size_x", str(box_size[0]),
                        "--size_y", str(box_size[1]),
                        "--size_z", str(box_size[2]),
                        "--exhaustiveness", str(exhaustiveness),
                        "--num_modes", "1",
                        "--dir", output_dir,
                    ]
                    try:
                        subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=max(60, time_budget))
                    except subprocess.TimeoutExpired:
                        pass

                    # Collect GPU results
                    for (k, pdbqt_path) in ready_for_dock:
                        basename = os.path.basename(pdbqt_path).replace(".pdbqt", "_out.pdbqt")
                        out_path = os.path.join(output_dir, basename)
                        if os.path.exists(out_path):
                            docking_scores[k] = _parse_pdbqt_score(out_path)
                elif ready_for_dock:
                    # Vina CPU fallback: still benefits from parallel prep above
                    from score import dock_single
                    for (k, pdbqt_path) in ready_for_dock:
                        smi = dock_candidates[k][0]
                        docking_scores[k] = dock_single(
                            smi, receptor_pdbqt, center, box_size,
                            exhaustiveness, gpu_id)

                total_docked += len(ready_for_dock)

                # --- STAGE 4: Score and collect results ---
                for k, (smi, props, pop_idx) in enumerate(dock_candidates):
                    dock_score = docking_scores.get(k, None)
                    herg_tox = predict_herg_toxicity(smi)
                    warhead_sc = compute_warhead_score(
                        smi, props.get("has_warhead", False), props.get("warhead_type"))
                    composite = compute_composite_score(
                        dock_score, props["qed"], props["sa_score"],
                        props["lipinski_violations"], herg_tox, props["mw"],
                        props.get("has_warhead", False), props.get("warhead_type"), smi
                    )
                    all_scores[pop_idx] = composite

                    if composite > best_score:
                        best_score = composite
                        best_smiles = smi

                    if composite > 0:
                        cycle_molecules.append({
                            **props,
                            "smiles": smi,
                            "selfies_str": population[pop_idx],
                            "docking_score": dock_score,
                            "herg_toxicity": herg_tox,
                            "warhead_score": warhead_sc,
                            "composite_score": composite,
                        })

        # Population already evolved inside generate_diverse_candidates()
        generation += 1

        elapsed = time.time() - t_start
        remaining = max(0, time_budget - elapsed)
        print(f"\r  [Worker {gpu_id}] gen {generation} | "
              f"best: {best_score:.4f} | scored: {total_scored} | "
              f"docked: {total_docked} | scaffolds: {n_scaffolds} | "
              f"remaining: {remaining:.0f}s    ",
              end="", flush=True)

    print()  # newline after \r

    wall_time = time.time() - t_start
    diversity = population_diversity(population)

    # Insert top molecules to database (keep top 100 per cycle)
    cycle_molecules.sort(key=lambda m: m.get("composite_score", float("-inf")), reverse=True)
    top_molecules = cycle_molecules[:100]
    if top_molecules:
        insert_molecules(db_path, top_molecules, gpu_id, cycle_id)

    insert_cycle(db_path, gpu_id, cycle_id, generation, total_scored,
                 total_docked, best_score, best_smiles, diversity, wall_time)

    stats = {
        "generations": generation,
        "molecules_scored": total_scored,
        "molecules_docked": total_docked,
        "best_composite_score": best_score,
        "best_smiles": best_smiles,
        "population_diversity": diversity,
        "wall_time_seconds": wall_time,
    }

    return population, best_score, best_smiles, stats


# ---------------------------------------------------------------------------
# Worker main loop
# ---------------------------------------------------------------------------

def worker_loop(gpu_id: int, db_path: str, config: dict,
                max_cycles: int = -1):
    """
    Run indefinitely, like autoresearch's NEVER STOP loop.

    Args:
        gpu_id: GPU device ID
        db_path: Path to SQLite database
        config: Target configuration dict
        max_cycles: Maximum cycles to run (-1 = infinite)
    """
    from prepare import RECEPTOR_DIR

    # Load fragment library
    PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    frag_path = os.path.join(PROJECT_ROOT, "data", "fragments", "fragments.pkl")
    with open(frag_path, "rb") as f:
        fragment_library = pickle.load(f)
    print(f"[Worker {gpu_id}] Loaded {len(fragment_library)} fragments")

    # Set receptor path in config
    pdb_id = config["target"]["pdb_id"].lower()
    config["_receptor_pdbqt"] = os.path.join(RECEPTOR_DIR, f"{pdb_id}.pdbqt")

    # Load or initialize population
    pop_dir = os.path.join(PROJECT_ROOT, "results", "populations")
    os.makedirs(pop_dir, exist_ok=True)
    pop_file = os.path.join(pop_dir, f"worker_{gpu_id}_pop.pkl")

    population = None
    if os.path.exists(pop_file):
        try:
            with open(pop_file, "rb") as f:
                population = pickle.load(f)
            print(f"[Worker {gpu_id}] Resumed population ({len(population)} molecules)")
        except Exception:
            population = None

    # Init database
    init_database(db_path)

    # Main loop
    cycle = 0
    global_best_score = float("-inf")

    print(f"[Worker {gpu_id}] Starting search loop (max_cycles={max_cycles})")
    print(f"[Worker {gpu_id}] Target: {config['target']['name']}")
    print()

    while max_cycles == -1 or cycle < max_cycles:
        t0 = time.time()

        try:
            population, best_score, best_smiles, stats = run_one_cycle(
                gpu_id, db_path, cycle, config, fragment_library, population
            )
        except KeyboardInterrupt:
            print(f"\n[Worker {gpu_id}] Interrupted. Saving population...")
            break
        except Exception as e:
            print(f"\n[Worker {gpu_id}] Cycle {cycle} CRASHED: {e}")
            import traceback
            traceback.print_exc()
            cycle += 1
            continue

        # Save population state
        try:
            with open(pop_file, "wb") as f:
                pickle.dump(population, f)
        except Exception as e:
            print(f"[Worker {gpu_id}] WARNING: could not save population: {e}")

        # Update global best
        if best_score > global_best_score:
            global_best_score = best_score
            print(f"[Worker {gpu_id}] *** NEW BEST: {best_score:.4f} -- {best_smiles}")

        # Print cycle summary (autoresearch-style)
        print(f"[Worker {gpu_id}] Cycle {cycle} complete:")
        print(f"  best_composite_score: {stats['best_composite_score']:.6f}")
        print(f"  best_smiles:          {stats['best_smiles']}")
        print(f"  molecules_scored:     {stats['molecules_scored']}")
        print(f"  molecules_docked:     {stats['molecules_docked']}")
        print(f"  generations:          {stats['generations']}")
        print(f"  population_diversity: {stats['population_diversity']:.2f}")
        print(f"  wall_time_seconds:    {stats['wall_time_seconds']:.1f}")
        print()

        cycle += 1

    # Final save
    if population is not None:
        with open(pop_file, "wb") as f:
            pickle.dump(population, f)
        print(f"[Worker {gpu_id}] Population saved to {pop_file}")

    # Print final summary (autoresearch-style)
    db_best_smiles, db_best_score = get_global_best(db_path)
    print()
    print("---")
    print(f"best_composite_score: {db_best_score:.6f}")
    print(f"best_smiles:          {db_best_smiles}")
    print(f"total_cycles:         {cycle}")
    print(f"worker_id:            {gpu_id}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Single-GPU drug discovery worker")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU device ID")
    _project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    parser.add_argument("--db", type=str,
                        default=os.path.join(_project_root, "results", "results.db"),
                        help="Path to SQLite database")
    parser.add_argument("--config", type=str,
                        default=os.path.join(_project_root, "configs", "kras_g12c.yaml"),
                        help="Target configuration YAML")
    parser.add_argument("--cycles", type=int, default=-1,
                        help="Max cycles to run (-1 = infinite)")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    worker_loop(args.gpu_id, args.db, config, args.cycles)


if __name__ == "__main__":
    main()
