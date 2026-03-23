"""
AutoDock entry point -- click-and-go autonomous drug discovery.

Usage:
    python run.py --gpus 0                  # Single GPU
    python run.py --gpus 0,1,2,3            # 4 GPUs, island model
    python run.py --gpus 0 --cycles 1       # Single test cycle
    python run.py --gpus all                # All available GPUs
"""

import os
import sys
import argparse

# Add src/ to path so internal imports (score, search, worker, etc.) work
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import yaml


def detect_gpus() -> list:
    """Detect available NVIDIA GPUs."""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return [int(x.strip()) for x in result.stdout.strip().split("\n") if x.strip()]
    except Exception:
        pass
    return [0]  # Default to GPU 0


def main():
    parser = argparse.ArgumentParser(
        description="AutoDock: Autonomous Drug Discovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run.py --gpus 0                  # Single GPU search
    python run.py --gpus 0,1,2,3            # 4 GPUs with island migration
    python run.py --gpus all                # All available GPUs
    python run.py --gpus 0 --cycles 1       # Single test cycle (for agent)
    python run.py --gpus 0 --target configs/kras_g12c.yaml
        """,
    )
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU IDs (comma-separated) or 'all'")
    parser.add_argument("--target", type=str, default="configs/kras_g12c.yaml",
                        help="Target config YAML")
    parser.add_argument("--cycles", type=int, default=-1,
                        help="Max cycles per worker (-1 = infinite)")
    parser.add_argument("--strategy", choices=["independent", "island"],
                        default="island", help="Multi-GPU strategy")
    parser.add_argument("--db", type=str, default="results/results.db",
                        help="Database path")
    args = parser.parse_args()

    # Resolve GPU list
    if args.gpus == "all":
        gpu_ids = detect_gpus()
    else:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(",")]

    num_gpus = len(gpu_ids)
    print(f"AutoDock: Autonomous Drug Discovery System")
    print(f"  GPUs: {gpu_ids}")
    print(f"  Target: {args.target}")
    print(f"  Strategy: {args.strategy if num_gpus > 1 else 'single-gpu'}")
    print()

    # Verify preparation
    config_path = os.path.join(PROJECT_ROOT, args.target)
    if not os.path.exists(config_path):
        print(f"ERROR: Config not found: {config_path}")
        print("Run: python prepare.py first")
        sys.exit(1)

    frag_path = os.path.join(PROJECT_ROOT, "data", "fragments", "fragments.pkl")
    if not os.path.exists(frag_path):
        print("ERROR: Fragment library not found.")
        print("Run: python prepare.py first")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    pdb_id = config["target"]["pdb_id"].lower()
    receptor_path = os.path.join(PROJECT_ROOT, "data", "receptor", f"{pdb_id}.pdbqt")
    if not os.path.exists(receptor_path):
        print(f"ERROR: Receptor not prepared: {receptor_path}")
        print("Run: python prepare.py first")
        sys.exit(1)

    # Single GPU: run worker directly
    if num_gpus == 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        from worker import worker_loop, init_database
        init_database(args.db)
        worker_loop(gpu_ids[0], args.db, config, args.cycles)
    else:
        # Multi-GPU: run orchestrator
        from orchestrator import run_orchestrator
        run_orchestrator(
            num_gpus=num_gpus,
            strategy=args.strategy,
            db_path=args.db,
            config_path=config_path,
            max_cycles=args.cycles,
        )


if __name__ == "__main__":
    main()
