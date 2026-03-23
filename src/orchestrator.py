"""
Multi-GPU orchestrator for autonomous drug discovery.
Launches workers, manages island model migration, monitors GPU utilization,
and detects stagnation to trigger adaptive responses.

The orchestrator is the "brain" that watches everything:
  - GPU utilization per device (nvidia-smi)
  - Throughput per worker (molecules docked per cycle)
  - Score improvement rate (are we still finding better molecules?)
  - Population diversity (are we converging too early?)

When it detects problems, it takes meaningful corrective action --
not random noise, but targeted interventions based on what the data says.

Usage:
    python orchestrator.py --num-gpus 4 --strategy island
"""

import os
import sys
import time
import signal
import pickle
import random
import sqlite3
import json
import argparse
import subprocess
import multiprocessing
from datetime import datetime, timezone
from collections import defaultdict

import yaml


# ---------------------------------------------------------------------------
# GPU Monitor -- tracks utilization and throughput
# ---------------------------------------------------------------------------

class GPUMonitor:
    """
    Monitors GPU utilization and worker throughput.
    Triggers corrective actions when resources are underutilized.
    """

    def __init__(self, num_gpus: int, db_path: str, run_id: str):
        self.num_gpus = num_gpus
        self.db_path = db_path
        self.run_id = run_id
        # History for trend detection
        self.gpu_util_history = defaultdict(list)   # gpu_id -> [util%, ...]
        self.throughput_history = defaultdict(list)  # gpu_id -> [mols_docked, ...]
        self.score_history = []                      # [(timestamp, best_score), ...]
        self.diversity_history = defaultdict(list)   # gpu_id -> [diversity, ...]
        # Thresholds
        self.LOW_GPU_UTIL = 40          # % -- below this, GPU is underutilized
        self.STAGNATION_CYCLES = 10     # cycles with no improvement = stagnant
        self.LOW_DIVERSITY = 0.3        # population diversity below this = converging
        self.LOW_THROUGHPUT = 50        # molecules per cycle below this = bottleneck
        # Action log
        self.actions_taken = []

    def query_gpu_utilization(self) -> dict:
        """
        Query nvidia-smi for per-GPU utilization.
        Returns {gpu_id: utilization_%} or empty dict if nvidia-smi unavailable.
        """
        try:
            result = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode != 0:
                return {}

            gpu_stats = {}
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpu_id = int(parts[0])
                    util = float(parts[1])
                    mem_used = float(parts[2])
                    mem_total = float(parts[3])
                    gpu_stats[gpu_id] = {
                        "utilization": util,
                        "memory_used_mb": mem_used,
                        "memory_total_mb": mem_total,
                        "memory_pct": 100 * mem_used / mem_total if mem_total > 0 else 0,
                    }
            return gpu_stats
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return {}

    def query_worker_stats(self) -> dict:
        """
        Query database for recent worker performance.
        Returns per-worker stats from last few cycles.
        """
        try:
            conn = sqlite3.connect(self.db_path)

            # Last 5 cycles per worker
            rows = conn.execute("""
                SELECT worker_id, cycle_id, molecules_docked, best_composite_score,
                       population_diversity, wall_time_seconds
                FROM cycles
                WHERE run_id = ?
                AND id IN (
                    SELECT id FROM cycles WHERE run_id = ? ORDER BY id DESC LIMIT ?
                )
                ORDER BY worker_id, cycle_id
            """, (self.run_id, self.run_id, self.num_gpus * 5,)).fetchall()

            # Global best over time
            best_rows = conn.execute("""
                SELECT timestamp, best_composite_score
                FROM cycles WHERE run_id = ?
                ORDER BY id DESC LIMIT 20
            """, (self.run_id,)).fetchall()

            conn.close()

            worker_stats = defaultdict(list)
            for wid, cid, docked, best, diversity, wt in rows:
                worker_stats[wid].append({
                    "cycle": cid, "docked": docked, "best": best,
                    "diversity": diversity, "wall_time": wt,
                })

            return dict(worker_stats), best_rows
        except Exception:
            return {}, []

    def diagnose(self) -> list:
        """
        Run diagnostics and return list of (problem, severity, recommended_action) tuples.
        Only returns actionable findings, not noise.
        """
        problems = []

        # 1. Check GPU utilization
        gpu_stats = self.query_gpu_utilization()
        for gpu_id, stats in gpu_stats.items():
            util = stats["utilization"]
            self.gpu_util_history[gpu_id].append(util)
            # Only flag if consistently low (last 3 checks)
            history = self.gpu_util_history[gpu_id][-3:]
            if len(history) >= 3 and all(u < self.LOW_GPU_UTIL for u in history):
                avg_util = sum(history) / len(history)
                problems.append({
                    "type": "low_gpu_utilization",
                    "gpu_id": gpu_id,
                    "severity": "high",
                    "avg_util": avg_util,
                    "action": "increase_batch_size",
                    "reason": f"GPU {gpu_id} averaging {avg_util:.0f}% utilization "
                              f"over last 3 checks. CPU ligand prep is the bottleneck.",
                })

        # 2. Check throughput and stagnation
        worker_stats, best_rows = self.query_worker_stats()
        for wid, cycles in worker_stats.items():
            if not cycles:
                continue

            # Low throughput check
            recent_docked = [c["docked"] for c in cycles[-3:]]
            if recent_docked and max(recent_docked) < self.LOW_THROUGHPUT:
                problems.append({
                    "type": "low_throughput",
                    "worker_id": wid,
                    "severity": "medium",
                    "avg_docked": sum(recent_docked) / len(recent_docked),
                    "action": "check_ligand_prep",
                    "reason": f"Worker {wid} docking <{self.LOW_THROUGHPUT} "
                              f"molecules/cycle. Ligand prep may be failing.",
                })

            # Diversity collapse check
            recent_diversity = [c["diversity"] for c in cycles[-3:] if c["diversity"]]
            if recent_diversity and all(d < self.LOW_DIVERSITY for d in recent_diversity):
                avg_div = sum(recent_diversity) / len(recent_diversity)
                problems.append({
                    "type": "diversity_collapse",
                    "worker_id": wid,
                    "severity": "high",
                    "avg_diversity": avg_div,
                    "action": "inject_fresh_fragments",
                    "reason": f"Worker {wid} population diversity at {avg_div:.2f}. "
                              f"GA is converging prematurely. Need fresh genetic material.",
                })

        # 3. Score stagnation (global)
        if best_rows:
            recent_bests = [score for _, score in best_rows[:self.STAGNATION_CYCLES]]
            if len(recent_bests) >= self.STAGNATION_CYCLES:
                best_of_recent = max(recent_bests)
                worst_of_recent = min(recent_bests)
                improvement = best_of_recent - worst_of_recent
                if improvement < 0.001:  # Less than 0.1% improvement
                    problems.append({
                        "type": "score_stagnation",
                        "severity": "high",
                        "best_score": best_of_recent,
                        "improvement": improvement,
                        "cycles_checked": self.STAGNATION_CYCLES,
                        "action": "diversify_search",
                        "reason": f"Best score stuck at {best_of_recent:.4f} for "
                                  f"{self.STAGNATION_CYCLES} cycles. Search has plateaued.",
                    })

        return problems

    def take_action(self, problem: dict, pop_dir: str, fragment_library: list,
                    config: dict):
        """
        Take corrective action based on diagnosis.
        Each action is targeted and meaningful -- not random perturbation.
        """
        action = problem["action"]
        timestamp = datetime.now().strftime("%H:%M:%S")

        if action == "increase_batch_size":
            # Tell the worker to increase its population size
            # This sends more molecules to GPU per batch, improving utilization
            gpu_id = problem["gpu_id"]
            print(f"  [{timestamp}] ACTION: GPU {gpu_id} underutilized "
                  f"({problem['avg_util']:.0f}%). Increasing batch density.")
            # Write a signal file the worker checks between generations
            signal_path = os.path.join(pop_dir, f"worker_{gpu_id}_signal.json")
            with open(signal_path, "w") as f:
                json.dump({
                    "action": "increase_population",
                    "factor": 1.5,
                    "reason": problem["reason"],
                    "timestamp": timestamp,
                }, f)
            self.actions_taken.append(("increase_batch_size", gpu_id, timestamp))

        elif action == "inject_fresh_fragments":
            # Population is converging -- inject diverse fragments
            wid = problem["worker_id"]
            pop_file = os.path.join(pop_dir, f"worker_{wid}_pop.pkl")
            if os.path.exists(pop_file):
                try:
                    with open(pop_file, "rb") as f:
                        population = pickle.load(f)

                    # Replace bottom 30% with fresh mutated fragments
                    n_replace = max(10, len(population) * 3 // 10)
                    for i in range(n_replace):
                        idx = len(population) - 1 - i
                        if idx >= 0:
                            fresh = random.choice(fragment_library)
                            # Apply 1-3 mutations to each fresh fragment
                            from search import mutate_selfies
                            for _ in range(random.randint(1, 3)):
                                fresh = mutate_selfies(fresh)
                            population[idx] = fresh

                    with open(pop_file, "wb") as f:
                        pickle.dump(population, f)

                    print(f"  [{timestamp}] ACTION: Worker {wid} diversity low "
                          f"({problem['avg_diversity']:.2f}). "
                          f"Injected {n_replace} fresh fragments.")
                    self.actions_taken.append(("inject_fragments", wid, timestamp))
                except Exception as e:
                    print(f"  [{timestamp}] ACTION FAILED: {e}")

        elif action == "diversify_search":
            # Scores stagnated globally -- aggressive intervention
            print(f"  [{timestamp}] ACTION: Score stagnation detected "
                  f"(best={problem['best_score']:.4f} for "
                  f"{problem['cycles_checked']} cycles).")
            print(f"  [{timestamp}]   Triggering cross-pollination + fragment injection "
                  f"across ALL workers.")

            # 1. Force migration between all workers (not just neighbors)
            pop_files = sorted([
                f for f in os.listdir(pop_dir)
                if f.startswith("worker_") and f.endswith("_pop.pkl")
            ])
            if len(pop_files) >= 2:
                # Shuffle top molecules across all populations
                all_populations = {}
                for pf in pop_files:
                    wid = int(pf.split("_")[1])
                    try:
                        with open(os.path.join(pop_dir, pf), "rb") as f:
                            all_populations[wid] = pickle.load(f)
                    except Exception:
                        pass

                if len(all_populations) >= 2:
                    # Collect top 20% from each population
                    top_pool = []
                    for wid, pop in all_populations.items():
                        n_top = max(5, len(pop) // 5)
                        top_pool.extend(pop[:n_top])

                    # Distribute random top molecules to bottom 20% of each pop
                    for wid, pop in all_populations.items():
                        n_inject = max(5, len(pop) // 5)
                        injections = random.sample(top_pool, min(n_inject, len(top_pool)))
                        for i, mol in enumerate(injections):
                            idx = len(pop) - 1 - i
                            if idx >= 0:
                                pop[idx] = mol

                    # Save back
                    for wid, pop in all_populations.items():
                        pf = os.path.join(pop_dir, f"worker_{wid}_pop.pkl")
                        with open(pf, "wb") as f:
                            pickle.dump(pop, f)

                    print(f"  [{timestamp}]   Cross-pollinated {len(all_populations)} "
                          f"workers with {len(top_pool)} top molecules.")

            # 2. Inject completely fresh fragments to all workers
            for pf in pop_files:
                full_path = os.path.join(pop_dir, pf)
                try:
                    with open(full_path, "rb") as f:
                        pop = pickle.load(f)
                    n_fresh = max(10, len(pop) // 10)
                    from search import mutate_selfies
                    for i in range(n_fresh):
                        idx = len(pop) - 1 - i
                        if idx >= 0:
                            fresh = random.choice(fragment_library)
                            for _ in range(random.randint(2, 5)):
                                fresh = mutate_selfies(fresh)
                            pop[idx] = fresh
                    with open(full_path, "wb") as f:
                        pickle.dump(pop, f)
                except Exception:
                    pass

            print(f"  [{timestamp}]   Injected fresh fragments into all populations.")
            self.actions_taken.append(("diversify_all", None, timestamp))

        elif action == "check_ligand_prep":
            wid = problem.get("worker_id", "?")
            print(f"  [{timestamp}] WARNING: Worker {wid} low throughput "
                  f"({problem['avg_docked']:.0f} mols/cycle). "
                  f"Possible ligand preparation failures or slow docking.")
            self.actions_taken.append(("warn_throughput", wid, timestamp))


# ---------------------------------------------------------------------------
# Island model migration
# ---------------------------------------------------------------------------

def migrate_top_molecules(pop_dir: str, source_gpu: int, dest_gpu: int, n: int = 10):
    """
    Island model migration: copy n random molecules from source population
    into destination population, replacing random individuals.
    """
    source_pop_file = os.path.join(pop_dir, f"worker_{source_gpu}_pop.pkl")
    dest_pop_file = os.path.join(pop_dir, f"worker_{dest_gpu}_pop.pkl")

    if not os.path.exists(source_pop_file) or not os.path.exists(dest_pop_file):
        return False

    try:
        with open(source_pop_file, "rb") as f:
            source_pop = pickle.load(f)
        with open(dest_pop_file, "rb") as f:
            dest_pop = pickle.load(f)

        n_actual = min(n, len(source_pop), len(dest_pop))
        if n_actual == 0:
            return False

        migrants = random.sample(source_pop, n_actual)
        replace_start = len(dest_pop) // 5
        for migrant in migrants:
            idx = random.randint(replace_start, len(dest_pop) - 1)
            dest_pop[idx] = migrant

        with open(dest_pop_file, "wb") as f:
            pickle.dump(dest_pop, f)

        return True
    except Exception as e:
        print(f"  Migration {source_gpu}->{dest_gpu} failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------

def report_progress(db_path: str, num_gpus: int, run_id: str, monitor: GPUMonitor = None):
    """Print global progress report with GPU utilization."""
    try:
        conn = sqlite3.connect(db_path)
        row = conn.execute(
            """
            SELECT smiles, composite_score
            FROM molecule_best_per_run
            WHERE run_id = ?
            ORDER BY composite_score DESC, id DESC
            LIMIT 1
            """,
            (run_id,),
        ).fetchone()
        total = conn.execute(
            "SELECT COUNT(*) FROM molecule_events WHERE run_id = ?",
            (run_id,),
        ).fetchone()[0]
        per_worker = conn.execute(
            """
            SELECT worker_id, COUNT(*), MAX(composite_score)
            FROM molecule_events
            WHERE run_id = ?
            GROUP BY worker_id
            """,
            (run_id,),
        ).fetchall()
        recent = conn.execute(
            """
            SELECT worker_id, cycle_id, best_composite_score, molecules_docked, wall_time_seconds
            FROM cycles
            WHERE run_id = ?
            ORDER BY id DESC LIMIT 5
            """,
            (run_id,),
        ).fetchall()
        conn.close()

        print("\n" + "=" * 70)
        print(f"  AUTODOCK PROGRESS REPORT  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        if row:
            print(f"  Global best:  {row[1]:.6f}  |  {row[0][:60]}")
        print(f"  Run ID: {run_id}")
        print(f"  Total event rows: {total:,}")

        # GPU utilization
        if monitor:
            gpu_stats = monitor.query_gpu_utilization()
            if gpu_stats:
                print(f"\n  GPU Utilization:")
                for gpu_id in sorted(gpu_stats):
                    s = gpu_stats[gpu_id]
                    bar_len = int(s["utilization"] / 5)
                    bar = "#" * bar_len + "." * (20 - bar_len)
                    print(f"    GPU {gpu_id}: [{bar}] {s['utilization']:.0f}%  "
                          f"VRAM: {s['memory_used_mb']:.0f}/{s['memory_total_mb']:.0f} MB")

        if per_worker:
            print(f"\n  Per-worker summary:")
            for wid, count, best in per_worker:
                print(f"    Worker {wid}: {count:,} molecules, best={best:.4f}")

        if recent:
            print(f"\n  Recent cycles:")
            for wid, cid, best, docked, wt in recent:
                throughput = docked / wt * 60 if wt > 0 else 0
                print(f"    Worker {wid} cycle {cid}: best={best:.4f}, "
                      f"docked={docked} ({throughput:.0f}/min), time={wt:.0f}s")

        if monitor and monitor.actions_taken:
            print(f"\n  Recent actions taken ({len(monitor.actions_taken)} total):")
            for action, target, ts in monitor.actions_taken[-5:]:
                print(f"    [{ts}] {action}" + (f" (worker {target})" if target is not None else ""))

        print("=" * 70 + "\n")
    except Exception as e:
        print(f"  Report error: {e}")


# ---------------------------------------------------------------------------
# Worker process wrapper
# ---------------------------------------------------------------------------

def worker_process(gpu_id: int, db_path: str, config_path: str, max_cycles: int,
                   run_context: dict | None = None):
    """Entry point for worker subprocess."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    from worker import worker_loop
    config["_config_path"] = config_path
    worker_loop(gpu_id, db_path, config, max_cycles, run_context)


# ---------------------------------------------------------------------------
# Orchestrator main
# ---------------------------------------------------------------------------

def run_orchestrator(num_gpus: int, strategy: str, db_path: str,
                     config_path: str, max_cycles: int = -1,
                     migration_interval: int = 600,
                     migration_size: int = 10,
                     run_context: dict | None = None,
                     gpu_ids: list[int] | None = None):
    """
    Launch workers and coordinate with active monitoring.

    The orchestrator continuously:
    1. Monitors GPU utilization (nvidia-smi)
    2. Tracks worker throughput and diversity
    3. Detects score stagnation
    4. Takes corrective action when problems are found
    """
    from ledger import init_database
    init_database(db_path)

    run_context = dict(run_context or {})
    run_id = run_context.get("run_id", "legacy-run")
    gpu_ids = list(gpu_ids or range(num_gpus))
    project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    pop_dir = os.path.join(project_root, "results", "populations", run_id)
    os.makedirs(pop_dir, exist_ok=True)

    # Load fragment library for injection actions
    frag_path = os.path.join(project_root, "data", "fragments", "fragments.pkl")
    fragment_library = []
    if os.path.exists(frag_path):
        with open(frag_path, "rb") as f:
            fragment_library = pickle.load(f)

    with open(config_path) as f:
        config = yaml.safe_load(f)
    config["_config_path"] = config_path

    # Initialize monitor
    monitor = GPUMonitor(num_gpus, db_path, run_id)

    print(f"AutoDock Orchestrator")
    print(f"  GPUs: {num_gpus}")
    print(f"  Strategy: {strategy}")
    print(f"  Database: {db_path}")
    print(f"  Config: {config_path}")
    print(f"  Run ID: {run_id}")
    print(f"  Max cycles: {'infinite' if max_cycles == -1 else max_cycles}")
    print(f"  Active monitoring: ON")
    print(f"    GPU utilization threshold: {monitor.LOW_GPU_UTIL}%")
    print(f"    Stagnation detection: {monitor.STAGNATION_CYCLES} cycles")
    print(f"    Diversity floor: {monitor.LOW_DIVERSITY}")
    if strategy == "island":
        print(f"  Migration interval: {migration_interval}s")
        print(f"  Migration size: {migration_size}")
    print()

    # Launch workers
    processes = []
    for gpu_id in gpu_ids:
        p = multiprocessing.Process(
            target=worker_process,
            args=(gpu_id, db_path, config_path, max_cycles, run_context),
            name=f"worker-gpu{gpu_id}",
            daemon=True,
        )
        p.start()
        processes.append(p)
        print(f"  Launched worker on GPU {gpu_id} (PID {p.pid})")

    print(f"\n  All {num_gpus} workers launched. Monitoring active.\n")

    # Graceful shutdown
    shutdown_requested = False
    def handle_signal(signum, frame):
        nonlocal shutdown_requested
        shutdown_requested = True
        print("\n  Shutdown requested. Waiting for workers to finish current cycle...")
    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # Orchestrator loop
    last_migration = time.time()
    last_report = time.time()
    last_diagnosis = time.time()
    DIAGNOSIS_INTERVAL = 60  # Check health every 60 seconds

    try:
        while not shutdown_requested:
            time.sleep(10)

            # Check worker health -- restart crashed workers
            for idx, p in enumerate(processes):
                gpu_id = gpu_ids[idx]
                if not p.is_alive() and not shutdown_requested:
                    print(f"  WARNING: Worker {gpu_id} (PID {p.pid}) died! Restarting...")
                    p = multiprocessing.Process(
                        target=worker_process,
                        args=(gpu_id, db_path, config_path, max_cycles, run_context),
                        name=f"worker-gpu{gpu_id}",
                        daemon=True,
                    )
                    p.start()
                    processes[idx] = p
                    print(f"  Restarted worker {gpu_id} (PID {p.pid})")

            now = time.time()

            # --- Active monitoring and diagnosis ---
            if now - last_diagnosis >= DIAGNOSIS_INTERVAL:
                problems = monitor.diagnose()
                for problem in problems:
                    monitor.take_action(problem, pop_dir, fragment_library, config)
                last_diagnosis = now

            # --- Island migration ---
            if strategy == "island" and now - last_migration >= migration_interval:
                print("  Running island migration...")
                for i, source_gpu in enumerate(gpu_ids):
                    dest_gpu = gpu_ids[(i + 1) % len(gpu_ids)]
                    ok = migrate_top_molecules(pop_dir, source_gpu, dest_gpu, migration_size)
                    if ok:
                        print(f"    Migrated {migration_size} molecules: "
                              f"worker {source_gpu} -> worker {dest_gpu}")
                last_migration = now

            # --- Progress report ---
            if now - last_report >= 300:
                report_progress(db_path, num_gpus, run_id, monitor)
                last_report = now

            # Check if all workers finished
            if max_cycles != -1:
                if all(not p.is_alive() for p in processes):
                    print("  All workers completed.")
                    break

    except KeyboardInterrupt:
        pass

    # Final report
    report_progress(db_path, num_gpus, run_id, monitor)

    for p in processes:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()

    print("Orchestrator shutdown complete.")


def main():
    parser = argparse.ArgumentParser(description="Multi-GPU drug discovery orchestrator")
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--strategy", choices=["independent", "island"],
                        default="island")
    parser.add_argument("--db", type=str, default="results/results.db")
    parser.add_argument("--config", type=str, default="configs/kras_g12c.yaml")
    parser.add_argument("--cycles", type=int, default=-1)
    parser.add_argument("--migration-interval", type=int, default=600)
    parser.add_argument("--migration-size", type=int, default=10)
    args = parser.parse_args()

    run_orchestrator(
        args.num_gpus, args.strategy, args.db, args.config,
        args.cycles, args.migration_interval, args.migration_size,
    )


if __name__ == "__main__":
    main()
