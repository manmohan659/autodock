"""
Auto-report generator: creates charts + JSON report from results.db
Designed to be run periodically and committed to git as evidence.
"""
import sqlite3
import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_all(db_path=None, output_dir=None):
    if db_path is None:
        db_path = os.path.join(PROJECT_ROOT, "results", "results.db")
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "results", "reports")
    os.makedirs(output_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)

    # ---- DATA ----
    cycles = conn.execute("""
        SELECT cycle_id, best_composite_score, molecules_docked,
               population_diversity, wall_time_seconds
        FROM cycles ORDER BY id
    """).fetchall()

    top_hits = conn.execute("""
        SELECT smiles, composite_score, docking_score, qed, sa_score, mw
        FROM molecules WHERE composite_score > 0
        ORDER BY composite_score DESC LIMIT 50
    """).fetchall()

    all_docking = conn.execute("""
        SELECT docking_score FROM molecules
        WHERE docking_score IS NOT NULL AND docking_score > -50
    """).fetchall()

    total_mols = conn.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
    total_positive = conn.execute("SELECT COUNT(*) FROM molecules WHERE composite_score > 0").fetchone()[0]
    conn.close()

    if not cycles:
        print("No cycles yet.")
        return

    cycle_ids = [c[0] for c in cycles]
    best_scores = [c[1] if c[1] and c[1] > -1e10 else None for c in cycles]
    docked_counts = [c[2] for c in cycles]
    diversities = [c[3] for c in cycles]

    # Running best
    running_best = []
    current_best = -float("inf")
    for s in best_scores:
        if s is not None and s > current_best:
            current_best = s
        running_best.append(current_best if current_best > -float("inf") else None)

    # ---- CHART 1: Score progression ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("AutoDock: KRAS G12C Autonomous Search Results\n"
                 "Target: PDB 6OIM | GPU: NVIDIA H200 | %s" % datetime.now().strftime("%Y-%m-%d %H:%M"),
                 fontsize=13, fontweight="bold")

    # 1a: Running best score
    ax = axes[0, 0]
    valid_rb = [(i, s) for i, s in zip(cycle_ids, running_best) if s is not None]
    if valid_rb:
        ax.plot([x[0] for x in valid_rb], [x[1] for x in valid_rb],
                "b-", linewidth=2, label="Running best")
        # Per-cycle scores
        valid_cs = [(i, s) for i, s in zip(cycle_ids, best_scores) if s is not None and s > 0]
        if valid_cs:
            ax.scatter([x[0] for x in valid_cs], [x[1] for x in valid_cs],
                       c="lightblue", s=15, alpha=0.5, label="Per-cycle best")
        # Reference lines
        ax.axhline(y=0.6820, color="red", linestyle="--", alpha=0.7, label="Sotorasib (0.682)")
        ax.axhline(y=0.6797, color="orange", linestyle="--", alpha=0.7, label="Adagrasib (0.680)")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Composite Score")
    ax.set_title("Score Progression vs FDA-Approved Drugs")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 1b: Docking score distribution
    ax = axes[0, 1]
    dock_scores = [d[0] for d in all_docking if d[0] is not None and d[0] > -20]
    if dock_scores:
        ax.hist(dock_scores, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
        ax.axvline(x=-7.4, color="red", linestyle="--", label="Sotorasib (-7.4)")
        ax.axvline(x=-7.7, color="orange", linestyle="--", label="Adagrasib (-7.7)")
        if top_hits:
            best_dock = top_hits[0][2]
            if best_dock and best_dock > -20:
                ax.axvline(x=best_dock, color="green", linestyle="--",
                           label="Our best (%.1f)" % best_dock)
    ax.set_xlabel("Docking Score (kcal/mol)")
    ax.set_ylabel("Count")
    ax.set_title("Docking Score Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 1c: Throughput
    ax = axes[1, 0]
    if docked_counts:
        ax.bar(cycle_ids, docked_counts, color="teal", alpha=0.7)
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Molecules Docked")
        ax.set_title("Throughput per Cycle")
        ax.grid(True, alpha=0.3)

    # 1d: Population diversity
    ax = axes[1, 1]
    valid_div = [(i, d) for i, d in zip(cycle_ids, diversities) if d is not None]
    if valid_div:
        ax.plot([x[0] for x in valid_div], [x[1] for x in valid_div],
                "purple", linewidth=2)
        ax.axhline(y=0.3, color="red", linestyle=":", alpha=0.5, label="Diversity floor")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Diversity (unique fraction)")
    ax.set_title("Population Diversity")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "progress.png"), dpi=150)
    plt.close(fig)

    # ---- CHART 2: Top hits comparison ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Top Hits vs FDA-Approved KRAS G12C Drugs", fontsize=13, fontweight="bold")

    if top_hits:
        top10 = top_hits[:10]
        labels = ["Hit %d" % (i+1) for i in range(len(top10))] + ["Sotorasib", "Adagrasib"]

        # Composite scores
        ax = axes[0]
        scores = [h[1] for h in top10] + [0.6820, 0.6797]
        colors = ["steelblue"] * len(top10) + ["red", "orange"]
        bars = ax.barh(labels, scores, color=colors)
        ax.set_xlabel("Composite Score")
        ax.set_title("Composite Score")
        ax.grid(True, alpha=0.3, axis="x")

        # Docking scores
        ax = axes[1]
        docks = [h[2] if h[2] and h[2] > -20 else 0 for h in top10] + [-7.4, -7.7]
        ax.barh(labels, [-d for d in docks], color=colors)
        ax.set_xlabel("Binding Affinity (|kcal/mol|)")
        ax.set_title("Docking Score (higher = better)")
        ax.grid(True, alpha=0.3, axis="x")

        # QED
        ax = axes[2]
        qeds = [h[3] for h in top10] + [0.359, 0.358]
        ax.barh(labels, qeds, color=colors)
        ax.set_xlabel("QED (Drug-likeness)")
        ax.set_title("Drug-likeness")
        ax.grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "comparison.png"), dpi=150)
    plt.close(fig)

    # ---- JSON REPORT ----
    report = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "summary": {
            "total_cycles": len(cycles),
            "total_molecules_scored": total_mols,
            "total_positive_hits": total_positive,
            "best_composite_score": round(running_best[-1], 4) if running_best and running_best[-1] else None,
            "best_smiles": top_hits[0][0] if top_hits else None,
            "best_docking_score": round(top_hits[0][2], 1) if top_hits and top_hits[0][2] else None,
            "gpu": "NVIDIA H200 141GB",
            "target": "KRAS G12C (PDB 6OIM)",
        },
        "benchmarks": {
            "sotorasib": {"composite": 0.6820, "docking": -7.4, "qed": 0.359, "sa": 3.8, "mw": 560.6},
            "adagrasib": {"composite": 0.6797, "docking": -7.7, "qed": 0.358, "sa": 4.2, "mw": 604.1},
        },
        "top_hits": [
            {"rank": i+1, "smiles": h[0], "composite": round(h[1], 4),
             "docking": round(h[2], 1) if h[2] else None,
             "qed": round(h[3], 3), "sa": round(h[4], 1), "mw": round(h[5], 1)}
            for i, h in enumerate(top_hits[:20])
        ],
        "cycle_history": [
            {"cycle": c[0], "best_score": round(c[1], 4) if c[1] and c[1] > -1e10 else None,
             "docked": c[2], "diversity": round(c[3], 2) if c[3] else None}
            for c in cycles
        ],
    }

    with open(os.path.join(output_dir, "latest_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("Report: %d cycles, %d molecules, best=%.4f" % (
        len(cycles), total_mols, report["summary"]["best_composite_score"] or 0))
    print("Charts saved to %s/" % output_dir)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(PROJECT_ROOT, "results", "reports"))
    parser.add_argument("--db", default=os.path.join(PROJECT_ROOT, "results", "results.db"))
    args = parser.parse_args()
    generate_all(db_path=args.db, output_dir=args.output)
