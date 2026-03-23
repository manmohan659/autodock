"""
Results visualization for autonomous drug discovery.
Generates plots from the results database, mirroring autoresearch's analysis.ipynb.

Usage:
    python analysis.py                          # Generate all plots
    python analysis.py --db results/results.db  # Specify database
"""

import os
import sys
import argparse
import sqlite3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ledger import resolve_run_id


def load_data(db_path: str, run_id: str = None) -> tuple:
    """Load molecules and cycles from database."""
    conn = sqlite3.connect(db_path)
    resolved_run_id = resolve_run_id(db_path, run_id)

    molecules_df = pd.read_sql_query(
        "SELECT * FROM molecule_best_per_run WHERE run_id = ? ORDER BY composite_score DESC",
        conn,
        params=(resolved_run_id,),
    )

    cycles_df = pd.read_sql_query(
        "SELECT * FROM cycles WHERE run_id = ? ORDER BY id",
        conn,
        params=(resolved_run_id,),
    )

    strategy_df = pd.read_sql_query(
        "SELECT * FROM strategy_log WHERE run_id = ? ORDER BY id",
        conn,
        params=(resolved_run_id,),
    )

    conn.close()
    return resolved_run_id, molecules_df, cycles_df, strategy_df


def plot_best_score_over_time(cycles_df: pd.DataFrame, output_dir: str):
    """Running best composite score over cycles (the main progress chart)."""
    if cycles_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    for worker_id in cycles_df["worker_id"].unique():
        worker_data = cycles_df[cycles_df["worker_id"] == worker_id].copy()
        worker_data["running_best"] = worker_data["best_composite_score"].cummax()
        ax.plot(worker_data["cycle_id"], worker_data["running_best"],
                label=f"Worker {worker_id}", alpha=0.8, linewidth=2)
        ax.scatter(worker_data["cycle_id"], worker_data["best_composite_score"],
                   alpha=0.3, s=10)

    # Global running best
    all_sorted = cycles_df.sort_values("id")
    all_sorted["global_best"] = all_sorted["best_composite_score"].cummax()
    ax.plot(range(len(all_sorted)), all_sorted["global_best"],
            "k--", linewidth=2, label="Global best", alpha=0.7)

    ax.set_xlabel("Cycle")
    ax.set_ylabel("Composite Score")
    ax.set_title("AutoDock: Best Composite Score Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "progress.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved progress.png")


def plot_property_distributions(molecules_df: pd.DataFrame, output_dir: str):
    """Property distributions of top-100 molecules."""
    if molecules_df.empty:
        return

    top100 = molecules_df.head(100)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    props = [
        ("composite_score", "Composite Score"),
        ("docking_score", "Docking Score (kcal/mol)"),
        ("qed", "QED (Drug-likeness)"),
        ("sa_score", "SA Score (Synthesizability)"),
        ("mw", "Molecular Weight"),
        ("logp", "LogP"),
    ]

    for ax, (col, title) in zip(axes.flat, props):
        data = top100[col].dropna()
        if len(data) > 0:
            ax.hist(data, bins=20, color="steelblue", edgecolor="white", alpha=0.8)
            ax.axvline(data.median(), color="red", linestyle="--", label=f"median={data.median():.2f}")
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Count")

    fig.suptitle("Top 100 Molecules: Property Distributions", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "properties.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved properties.png")


def plot_throughput(cycles_df: pd.DataFrame, output_dir: str):
    """Molecules scored and docked per cycle."""
    if cycles_df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for worker_id in cycles_df["worker_id"].unique():
        wd = cycles_df[cycles_df["worker_id"] == worker_id]
        ax1.plot(wd["cycle_id"], wd["molecules_docked"], label=f"Worker {worker_id}", alpha=0.7)
        ax2.plot(wd["cycle_id"], wd["population_diversity"], label=f"Worker {worker_id}", alpha=0.7)

    ax1.set_xlabel("Cycle")
    ax1.set_ylabel("Molecules Docked")
    ax1.set_title("Throughput per Cycle")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Cycle")
    ax2.set_ylabel("Diversity (unique fraction)")
    ax2.set_title("Population Diversity")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "throughput.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved throughput.png")


def plot_strategy_log(strategy_df: pd.DataFrame, output_dir: str):
    """Agent strategy experiments: which changes helped?"""
    if strategy_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    colors = {"keep": "green", "discard": "red", "crash": "gray"}
    for _, row in strategy_df.iterrows():
        color = colors.get(row["status"], "blue")
        ax.scatter(row["id"], row["best_score_after"],
                   c=color, s=60, edgecolors="black", linewidth=0.5, zorder=3)

    # Running best
    strategy_df_sorted = strategy_df.sort_values("id")
    kept = strategy_df_sorted[strategy_df_sorted["status"] == "keep"]
    if not kept.empty:
        ax.plot(kept["id"], kept["best_score_after"].cummax(),
                "g-", linewidth=2, alpha=0.7, label="Running best (kept)")

    ax.set_xlabel("Experiment #")
    ax.set_ylabel("Composite Score")
    ax.set_title("AI Agent Strategy Experiments")

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label='Keep'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Discard'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8, label='Crash'),
    ]
    ax.legend(handles=legend_elements)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "strategy.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved strategy.png")


def print_top_molecules(molecules_df: pd.DataFrame, n: int = 20):
    """Print top N molecules to console."""
    if molecules_df.empty:
        print("  No molecules found.")
        return

    print(f"\n  Top {min(n, len(molecules_df))} Molecules:")
    print(f"  {'Rank':<5} {'Score':<8} {'Dock':<8} {'QED':<6} {'SA':<5} {'MW':<7} {'SMILES'}")
    print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*6} {'-'*5} {'-'*7} {'-'*40}")

    for i, row in molecules_df.head(n).iterrows():
        dock = f"{row['docking_score']:.1f}" if pd.notna(row.get('docking_score')) else "N/A"
        smi = row['smiles'][:50] + "..." if len(str(row['smiles'])) > 50 else row['smiles']
        print(f"  {molecules_df.index.get_loc(i)+1:<5} "
              f"{row['composite_score']:<8.4f} "
              f"{dock:<8} "
              f"{row['qed']:<6.3f} "
              f"{row['sa_score']:<5.1f} "
              f"{row['mw']:<7.1f} "
              f"{smi}")


def main():
    parser = argparse.ArgumentParser(description="AutoDock results analysis")
    parser.add_argument("--db", default=os.path.join(PROJECT_ROOT, "results", "results.db"),
                        help="Database path")
    parser.add_argument("--output", default=os.path.join(PROJECT_ROOT, "results", "plots"),
                        help="Output directory for plots")
    parser.add_argument("--run-id", default=None, help="Run identifier to analyze")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}")
        print("Run some cycles first: python run.py --gpus 0")
        return

    os.makedirs(args.output, exist_ok=True)

    print("AutoDock Analysis")
    print(f"  Database: {args.db}")
    print(f"  Output:   {args.output}")
    print()

    run_id, molecules_df, cycles_df, strategy_df = load_data(args.db, args.run_id)

    print(f"  Best-per-SMILES rows: {len(molecules_df):,}")
    print(f"  Total cycles:    {len(cycles_df):,}")
    print(f"  Strategy experiments: {len(strategy_df):,}")
    print(f"  Run ID:          {run_id}")

    # Generate plots
    print("\nGenerating plots...")
    plot_best_score_over_time(cycles_df, args.output)
    plot_property_distributions(molecules_df, args.output)
    plot_throughput(cycles_df, args.output)
    plot_strategy_log(strategy_df, args.output)

    # Print top molecules
    print_top_molecules(molecules_df)

    print(f"\nPlots saved to {args.output}/")


if __name__ == "__main__":
    main()
