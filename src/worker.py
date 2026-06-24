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
import argparse
from datetime import datetime, timezone
from pathlib import Path

import selfies as sf

from ledger import (
    get_global_best as ledger_get_global_best,
    init_database as ledger_init_database,
    insert_cycle as ledger_insert_cycle,
    insert_molecule_events,
)
from provenance import build_run_record, default_snapshot_dir, make_run_id, seed_everything

def init_database(db_path: str):
    """Initialize the run ledger schema."""
    ledger_init_database(db_path)


def get_global_best(db_path: str) -> tuple:
    """Get the best molecule across all workers."""
    return ledger_get_global_best(db_path)


# ---------------------------------------------------------------------------
# Parallel ligand preparation (CPU-bound, runs in process pool)
# ---------------------------------------------------------------------------

def _prepare_one_ligand(args):
    """
    Prepare a single ligand for docking: SMILES -> 3D conformer -> PDBQT string.
    Runs in a worker process to parallelize CPU-bound 3D generation.
    Returns (index, smiles, prep_payload_or_None).
    """
    idx, smiles, output_dir, random_seed = args
    try:
        from score import prepare_ligand_for_docking

        pdbqt_path = os.path.join(output_dir, f"mol_{idx:06d}.pdbqt")
        prepared = prepare_ligand_for_docking(smiles, pdbqt_path, random_seed=random_seed)
        return (idx, smiles, prepared)
    except Exception:
        return (idx, smiles, None)


def _event_seed(worker_seed: int, cycle_id: int, generation_id: int, index: int) -> int:
    return int(worker_seed) + cycle_id * 1_000_000 + generation_id * 10_000 + index


def _make_event(
    *,
    run_id: str,
    worker_id: int,
    cycle_id: int,
    generation_id: int,
    event_status: str,
    smiles: str | None,
    selfies_str: str | None,
    props: dict | None = None,
    composite_score: float | None = None,
    docking_score: float | None = None,
    herg_toxicity: float | None = None,
    warhead_score: float | None = None,
    selected_pose_rank: int | None = None,
    pose_count: int | None = None,
    orientation_score: float | None = None,
    reference_pose_score: float | None = None,
    sg_distance: float | None = None,
    approach_angle_degrees: float | None = None,
    mapping_status: str | None = None,
    attack_atom_serial: int | None = None,
    reference_atom_serial: int | None = None,
    attack_mapping_distance: float | None = None,
    reference_mapping_distance: float | None = None,
) -> dict:
    props = props or {}
    return {
        "run_id": run_id,
        "worker_id": worker_id,
        "cycle_id": cycle_id,
        "generation_id": generation_id,
        "event_status": event_status,
        "smiles": smiles,
        "selfies": selfies_str,
        "composite_score": composite_score,
        "docking_score": docking_score,
        "qed": props.get("qed"),
        "sa_score": props.get("sa_score"),
        "lipinski_violations": props.get("lipinski_violations"),
        "logp": props.get("logp"),
        "mw": props.get("mw"),
        "herg_toxicity": herg_toxicity,
        "warhead_score": warhead_score,
        "selected_pose_rank": selected_pose_rank,
        "pose_count": pose_count,
        "orientation_score": orientation_score,
        "reference_pose_score": reference_pose_score,
        "sg_distance": sg_distance,
        "approach_angle_degrees": approach_angle_degrees,
        "mapping_status": mapping_status,
        "attack_atom_serial": attack_atom_serial,
        "reference_atom_serial": reference_atom_serial,
        "attack_mapping_distance": attack_mapping_distance,
        "reference_mapping_distance": reference_mapping_distance,
        "warhead_type": props.get("warhead_type"),
        "has_warhead": props.get("has_warhead"),
        "tpsa": props.get("tpsa"),
        "hba": props.get("hba"),
        "hbd": props.get("hbd"),
        "rotatable_bonds": props.get("rotatable_bonds"),
        "rings": props.get("rings"),
        "num_heavy_atoms": props.get("num_heavy_atoms"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Worker cycle (pipelined: CPU prepares batch N+1 while GPU docks batch N)
# ---------------------------------------------------------------------------

def run_one_cycle(
    gpu_id: int,
    db_path: str,
    cycle_id: int,
    config: dict,
    fragment_library: list,
    population: list = None,
    run_context: dict | None = None,
) -> tuple:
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

    from score import (
        DEFAULT_ORIENTATION_PARAMS,
        DEFAULT_REFERENCE_POSE_PARAMS,
        DOCK_SCORE_FLOOR,
        MAX_LIPINSKI_VIOLATIONS,
        MAX_MW,
        MIN_MW,
        SCORING_VERSION_LEGACY,
        SCORING_VERSION_POSE_AWARE,
        W_ORIENTATION,
        W_REFERENCE_POSE,
        compute_composite_score,
        compute_properties,
        compute_warhead_score,
        dock_prepared_ligand,
        evaluate_pose_panel,
        predict_herg_toxicity,
    )
    from pose_metrics import load_reference_ligand_context, materialize_pose_records
    from search import (initialize_population, evolve_one_generation,
                        selfies_to_smiles, population_diversity,
                        POPULATION_SIZE)

    run_context = run_context or {}
    run_id = run_context.get("run_id", "legacy-run")
    worker_seeds = run_context.get("worker_seeds") or {}
    worker_seed = int(worker_seeds.get(gpu_id, run_context.get("seed", 0)))

    bs = config["binding_site"]
    center = (bs["center_x"], bs["center_y"], bs["center_z"])
    box_size = (bs["size_x"], bs["size_y"], bs["size_z"])
    docking_cfg = config.get("docking", {})
    exhaustiveness = docking_cfg.get("exhaustiveness", 32)
    num_modes = max(1, int(docking_cfg.get("num_modes", 1)))
    time_budget = config.get("search", {}).get("time_budget_seconds", 300)
    receptor_pdbqt = config.get("_receptor_pdbqt", "")
    scoring_cfg = config.get("scoring", {})
    scoring_version = scoring_cfg.get("version", SCORING_VERSION_LEGACY)
    orientation_cfg = scoring_cfg.get("orientation") or {}
    reference_pose_cfg = scoring_cfg.get("reference_pose") or {}
    orientation_params = {**DEFAULT_ORIENTATION_PARAMS, **orientation_cfg}
    reference_pose_params = {**DEFAULT_REFERENCE_POSE_PARAMS, **reference_pose_cfg}
    orientation_weight = float(orientation_cfg.get("weight", W_ORIENTATION))
    reference_pose_weight = float(reference_pose_cfg.get("weight", W_REFERENCE_POSE))
    reference_context = None
    if scoring_version == SCORING_VERSION_POSE_AWARE:
        pdb_id = config["target"]["pdb_id"].lower()
        source_pdb_path = Path(__file__).resolve().parents[1] / "data" / "receptor" / f"{pdb_id}.pdb"
        if source_pdb_path.exists():
            reference_context = load_reference_ligand_context(
                source_pdb_path,
                residue_name=config["target"].get("reference_ligand_resname"),
            )
    receptor_structure_path = config.get("_receptor_structure_path")
    if receptor_structure_path is None:
        pdb_id = config["target"]["pdb_id"].lower()
        clean_path = Path(__file__).resolve().parents[1] / "data" / "receptor" / f"{pdb_id}_clean.pdb"
        raw_path = Path(__file__).resolve().parents[1] / "data" / "receptor" / f"{pdb_id}.pdb"
        if clean_path.exists():
            receptor_structure_path = str(clean_path)
        elif raw_path.exists():
            receptor_structure_path = str(raw_path)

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
    event_rows = []

    while time.time() - t_start < time_budget:
        # --- STAGE 1: Convert + Filter (fast, single-threaded) ---
        smiles_list = []
        valid_indices = []
        for i, sel in enumerate(population):
            smi = selfies_to_smiles(sel)
            if smi is None:
                all_scores[i] = float("-inf")
                event_rows.append(
                    _make_event(
                        run_id=run_id,
                        worker_id=gpu_id,
                        cycle_id=cycle_id,
                        generation_id=generation,
                        event_status="invalid_selfies",
                        smiles=None,
                        selfies_str=sel,
                    )
                )
                continue
            smiles_list.append(smi)
            valid_indices.append(i)

        if not smiles_list:
            print(f"  [Worker {gpu_id}] WARNING: no valid molecules in population!")
            break

        # Fast CPU property filter (microseconds per molecule)
        dock_candidates = []  # (smiles, props, pop_idx, event_seed)
        for j, smi in enumerate(smiles_list):
            pop_idx = valid_indices[j]
            selfies_str = population[pop_idx]
            props = compute_properties(smi)
            if props is None:
                all_scores[pop_idx] = float("-inf")
                event_rows.append(
                    _make_event(
                        run_id=run_id,
                        worker_id=gpu_id,
                        cycle_id=cycle_id,
                        generation_id=generation,
                        event_status="invalid_smiles",
                        smiles=smi,
                        selfies_str=selfies_str,
                    )
                )
                continue
            if props["lipinski_violations"] > MAX_LIPINSKI_VIOLATIONS:
                all_scores[pop_idx] = float("-inf")
                total_scored += 1
                event_rows.append(
                    _make_event(
                        run_id=run_id,
                        worker_id=gpu_id,
                        cycle_id=cycle_id,
                        generation_id=generation,
                        event_status="filtered_pre_dock",
                        smiles=smi,
                        selfies_str=selfies_str,
                        props=props,
                        composite_score=float("-inf"),
                    )
                )
                continue
            if props["mw"] > MAX_MW or props["mw"] < MIN_MW:
                all_scores[pop_idx] = float("-inf")
                total_scored += 1
                event_rows.append(
                    _make_event(
                        run_id=run_id,
                        worker_id=gpu_id,
                        cycle_id=cycle_id,
                        generation_id=generation,
                        event_status="filtered_pre_dock",
                        smiles=smi,
                        selfies_str=selfies_str,
                        props=props,
                        composite_score=float("-inf"),
                    )
                )
                continue
            dock_candidates.append((smi, props, pop_idx, _event_seed(worker_seed, cycle_id, generation, pop_idx)))

        # --- STAGE 2: Parallel ligand preparation (CPU-bound, use all cores) ---
        if dock_candidates:
            with tempfile.TemporaryDirectory() as tmpdir:
                ligand_dir = os.path.join(tmpdir, "ligands")
                output_dir = os.path.join(tmpdir, "outputs")
                os.makedirs(ligand_dir)
                os.makedirs(output_dir)

                # Prepare args for parallel execution
                prep_args = [
                    (k, smi, ligand_dir, event_seed)
                    for k, (smi, props, pop_idx, event_seed) in enumerate(dock_candidates)
                ]

                # Parallelize 3D conformer generation across CPU cores
                # This is the main CPU bottleneck (~100-200ms per molecule serial)
                # With 8 cores: 8x speedup on ligand prep
                prepared = []
                with multiprocessing.Pool(processes=n_cpu_workers) as pool:
                    prepared = pool.map(_prepare_one_ligand, prep_args, chunksize=8)

                # Collect successfully prepared ligands and exact mapping metadata.
                ready_for_dock = []  # (dock_idx, prepared_payload)
                prepared_ok = set()
                prepared_payloads = {}
                for (k, smi, prepared_payload) in prepared:
                    if prepared_payload is not None and prepared_payload.get("ligand_input_path"):
                        ready_for_dock.append((k, prepared_payload))
                        prepared_payloads[k] = prepared_payload
                        prepared_ok.add(k)

                # --- STAGE 3: GPU docking (send full batch at once) ---
                # UniDock processes ALL ligands in one GPU kernel launch
                # This maximizes GPU occupancy -- one big batch, not many small ones
                pose_panels = {}
                if ready_for_dock and shutil.which("unidock"):
                    list_file = os.path.join(tmpdir, "ligands.txt")
                    with open(list_file, "w") as f:
                        for (k, prepared_payload) in ready_for_dock:
                            f.write(prepared_payload["ligand_input_path"] + "\n")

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
                        "--num_modes", str(num_modes),
                        "--dir", output_dir,
                    ]
                    try:
                        subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=max(60, time_budget))
                    except subprocess.TimeoutExpired:
                        pass

                    # Collect GPU results
                    for (k, prepared_payload) in ready_for_dock:
                        ligand_path = prepared_payload["ligand_input_path"]
                        basename = os.path.basename(ligand_path).replace(".pdbqt", "_out.pdbqt")
                        out_path = os.path.join(output_dir, basename)
                        pose_records = []
                        if os.path.exists(out_path):
                            pose_records = materialize_pose_records(
                                out_path,
                                os.path.join(output_dir, f"mol_{k:06d}_poses"),
                                score_floor=DOCK_SCORE_FLOOR,
                            )
                        pose_panels[k] = evaluate_pose_panel(
                            pose_records=pose_records,
                            receptor_pdbqt=receptor_pdbqt,
                            receptor_structure_path=receptor_structure_path,
                            reactive_geometry=prepared_payload.get("reactive_geometry"),
                            reactive_site=config["target"].get("reactive_site"),
                            reference_context=reference_context,
                            scoring_version=scoring_version,
                            orientation_params=orientation_params,
                            reference_pose_params=reference_pose_params,
                            orientation_weight=orientation_weight,
                            reference_pose_weight=reference_pose_weight,
                        )
                elif ready_for_dock:
                    # Vina CPU fallback: still benefits from parallel prep above
                    for (k, prepared_payload) in ready_for_dock:
                        docked = dock_prepared_ligand(
                            prepared_payload["ligand_input_path"],
                            receptor_pdbqt,
                            center,
                            box_size,
                            exhaustiveness=exhaustiveness,
                            random_seed=dock_candidates[k][3],
                            num_modes=num_modes,
                            output_path=os.path.join(output_dir, f"mol_{k:06d}_out.pdbqt"),
                        )
                        pose_panels[k] = evaluate_pose_panel(
                            pose_records=docked.get("pose_records", []),
                            receptor_pdbqt=receptor_pdbqt,
                            receptor_structure_path=receptor_structure_path,
                            reactive_geometry=prepared_payload.get("reactive_geometry"),
                            reactive_site=config["target"].get("reactive_site"),
                            reference_context=reference_context,
                            scoring_version=scoring_version,
                            orientation_params=orientation_params,
                            reference_pose_params=reference_pose_params,
                            orientation_weight=orientation_weight,
                            reference_pose_weight=reference_pose_weight,
                        )

                total_docked += len(ready_for_dock)

                # --- STAGE 4: Score and collect results ---
                for k, (smi, props, pop_idx, event_seed) in enumerate(dock_candidates):
                    pose_panel = pose_panels.get(k, {})
                    dock_score = pose_panel.get("docking_score")
                    herg_tox = predict_herg_toxicity(smi)
                    warhead_sc = compute_warhead_score(
                        smi, props.get("has_warhead", False), props.get("warhead_type"))
                    composite = compute_composite_score(
                        dock_score, props["qed"], props["sa_score"],
                        props["lipinski_violations"], herg_tox, props["mw"],
                        props.get("has_warhead", False), props.get("warhead_type"), smi,
                        scoring_version=scoring_version,
                        orientation_score=pose_panel.get("orientation_score"),
                        reference_pose_score=pose_panel.get("reference_pose_score"),
                        orientation_weight=orientation_weight,
                        reference_pose_weight=reference_pose_weight,
                    )
                    all_scores[pop_idx] = composite
                    total_scored += 1

                    if composite > best_score:
                        best_score = composite
                        best_smiles = smi

                    if k not in prepared_ok:
                        event_status = "prep_failed"
                    elif dock_score is None:
                        event_status = "dock_failed"
                    elif composite > 0:
                        event_status = "scored_positive"
                    else:
                        event_status = "scored_nonpositive"

                    event_rows.append(
                        _make_event(
                            run_id=run_id,
                            worker_id=gpu_id,
                            cycle_id=cycle_id,
                            generation_id=generation,
                            event_status=event_status,
                            smiles=smi,
                            selfies_str=population[pop_idx],
                            props=props,
                            composite_score=composite,
                            docking_score=dock_score,
                            herg_toxicity=herg_tox,
                            warhead_score=warhead_sc,
                            selected_pose_rank=pose_panel.get("selected_pose_rank"),
                            pose_count=pose_panel.get("pose_count"),
                            orientation_score=pose_panel.get("orientation_score"),
                            reference_pose_score=pose_panel.get("reference_pose_score"),
                            sg_distance=pose_panel.get("sg_distance"),
                            approach_angle_degrees=pose_panel.get("approach_angle_degrees"),
                            mapping_status=pose_panel.get("mapping_status") or prepared_payloads.get(k, {}).get("mapping_status"),
                            attack_atom_serial=pose_panel.get("attack_atom_serial"),
                            reference_atom_serial=pose_panel.get("reference_atom_serial"),
                            attack_mapping_distance=pose_panel.get("attack_mapping_distance"),
                            reference_mapping_distance=pose_panel.get("reference_mapping_distance"),
                        )
                    )

        # --- STAGE 5: Evolve population for next generation ---
        population = evolve_one_generation(population, all_scores, fragment_library)
        all_scores = [0.0] * len(population)
        generation += 1

        elapsed = time.time() - t_start
        remaining = max(0, time_budget - elapsed)
        print(f"\r  [Worker {gpu_id}] gen {generation} | "
              f"best: {best_score:.4f} | scored: {total_scored} | "
              f"docked: {total_docked} | remaining: {remaining:.0f}s    ",
              end="", flush=True)

    print()  # newline after \r

    wall_time = time.time() - t_start
    diversity = population_diversity(population)

    # Summarise mapping status across the cycle so operators can gauge
    # whether the 0.25 A coordinate-matching tolerance is appropriate.
    mapping_counts: dict[str | None, int] = {}
    for ev in event_rows:
        status = ev.get("mapping_status")
        mapping_counts[status] = mapping_counts.get(status, 0) + 1
    mapping_failed = mapping_counts.get("mapping_failed", 0)
    mapping_total = sum(v for k, v in mapping_counts.items() if k is not None)
    if mapping_total > 0:
        fail_pct = 100.0 * mapping_failed / mapping_total
        print(f"  [Worker {gpu_id}] mapping stats: {dict(mapping_counts)}")
        if fail_pct > 20.0:
            print(f"  [Worker {gpu_id}] WARNING: {fail_pct:.0f}% of mappings failed — consider reviewing coordinate tolerance")

    insert_molecule_events(db_path, event_rows)
    ledger_insert_cycle(
        db_path,
        run_id=run_id,
        worker_id=gpu_id,
        cycle_id=cycle_id,
        seed=worker_seed,
        generations=generation,
        molecules_scored=total_scored,
        molecules_docked=total_docked,
        best_score=best_score,
        best_smiles=best_smiles,
        diversity=diversity,
        wall_time=wall_time,
    )

    stats = {
        "generations": generation,
        "molecules_scored": total_scored,
        "molecules_docked": total_docked,
        "best_composite_score": best_score,
        "best_smiles": best_smiles,
        "population_diversity": diversity,
        "wall_time_seconds": wall_time,
        "mapping_status_counts": mapping_counts,
    }

    return population, best_score, best_smiles, stats


# ---------------------------------------------------------------------------
# Worker main loop
# ---------------------------------------------------------------------------

def worker_loop(gpu_id: int, db_path: str, config: dict,
                max_cycles: int = -1, run_context: dict | None = None):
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

    run_context = dict(run_context or {})
    run_context.setdefault("run_id", "legacy-run")
    run_context.setdefault("seed", 0)
    worker_seeds = dict(run_context.get("worker_seeds") or {})
    worker_seeds.setdefault(gpu_id, int(run_context["seed"]) + gpu_id)
    run_context["worker_seeds"] = worker_seeds
    worker_seed = worker_seeds[gpu_id]
    seed_everything(worker_seed)

    # Set receptor path in config
    pdb_id = config["target"]["pdb_id"].lower()
    config["_receptor_pdbqt"] = os.path.join(RECEPTOR_DIR, f"{pdb_id}.pdbqt")
    clean_structure = os.path.join(RECEPTOR_DIR, f"{pdb_id}_clean.pdb")
    raw_structure = os.path.join(RECEPTOR_DIR, f"{pdb_id}.pdb")
    if os.path.exists(clean_structure):
        config["_receptor_structure_path"] = clean_structure
    elif os.path.exists(raw_structure):
        config["_receptor_structure_path"] = raw_structure

    # Load or initialize population
    pop_dir = os.path.join(PROJECT_ROOT, "results", "populations", run_context["run_id"])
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
    print(f"[Worker {gpu_id}] Run ID: {run_context['run_id']}")
    print(f"[Worker {gpu_id}] Worker seed: {worker_seed}")
    print()

    while max_cycles == -1 or cycle < max_cycles:
        t0 = time.time()

        try:
            population, best_score, best_smiles, stats = run_one_cycle(
                gpu_id, db_path, cycle, config, fragment_library, population, run_context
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
    db_best_smiles, db_best_score = ledger_get_global_best(db_path, run_context["run_id"])
    print()
    print("---")
    print(f"best_composite_score: {db_best_score:.6f}")
    print(f"best_smiles:          {db_best_smiles}")
    print(f"total_cycles:         {cycle}")
    print(f"worker_id:            {gpu_id}")
    print(f"run_id:               {run_context['run_id']}")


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
    parser.add_argument("--run-id", type=str, default=None, help="Run identifier for provenance tracking")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed for reproducible execution")
    parser.add_argument("--snapshot-dir", type=str, default=None,
                        help="Optional external snapshot directory for this run")
    args = parser.parse_args()

    import yaml
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    frag_path = os.path.join(_project_root, "data", "fragments", "fragments.pkl")
    pdb_id = config["target"]["pdb_id"].lower()
    receptor_path = os.path.join(_project_root, "data", "receptor", f"{pdb_id}.pdbqt")
    benchmark_path = os.path.join(_project_root, "data", "receptor", "reference_scores.json")
    run_id = args.run_id or make_run_id(config["target"]["name"], args.seed)
    snapshot_dir = args.snapshot_dir or default_snapshot_dir(run_id)
    worker_seeds = {args.gpu_id: int(args.seed)}
    run_record = build_run_record(
        run_id=run_id,
        seed=args.seed,
        config_path=args.config,
        fragment_path=frag_path,
        receptor_path=receptor_path,
        benchmark_path=benchmark_path if os.path.exists(benchmark_path) else None,
        snapshot_dir=snapshot_dir,
        worker_seeds=worker_seeds,
        status="running",
    )
    from ledger import register_run, update_run_status

    init_database(args.db)
    register_run(args.db, run_record)

    try:
        worker_loop(
            args.gpu_id,
            args.db,
            config,
            args.cycles,
            {
                "run_id": run_id,
                "seed": args.seed,
                "snapshot_dir": snapshot_dir,
                "worker_seeds": worker_seeds,
            },
        )
        update_run_status(args.db, run_id, "completed")
    except KeyboardInterrupt:
        update_run_status(args.db, run_id, "interrupted")
        raise


if __name__ == "__main__":
    main()
