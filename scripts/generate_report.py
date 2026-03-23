"""
Generate publication-grade reports from the run ledger.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ledger import load_run_record, update_run_manifest
from provenance import refresh_snapshot_manifest, utc_now_iso
from reporting import build_run_report_data


def _plot_progress(report: dict, output_path: str) -> None:
    cycle_history = report["cycle_history"]
    if not cycle_history:
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(
        "AutoDock Run Report\n"
        f"Run: {report['run']['run_id']} | Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        fontsize=13,
        fontweight="bold",
    )

    ax = axes[0]
    grouped = {}
    for row in cycle_history:
        grouped.setdefault(row["worker_id"], []).append(row)

    for worker_id, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: row["cycle"])
        running_best = []
        current = float("-inf")
        for row in ordered:
            value = row["best_score"]
            if value is not None and value > current:
                current = value
            running_best.append(current if current > float("-inf") else None)

        valid = [(row["cycle"], score) for row, score in zip(ordered, running_best) if score is not None]
        if valid:
            ax.plot(
                [item[0] for item in valid],
                [item[1] for item in valid],
                linewidth=2,
                label=f"Worker {worker_id}",
            )
    ax.set_title("Running Best Composite Score by Worker")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Internal Search Objective")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    for worker_id, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: row["cycle"])
        ax.plot(
            [row["cycle"] for row in ordered],
            [row["molecules_docked"] for row in ordered],
            label=f"Worker {worker_id} docked",
        )
    ax.set_title("Docking Throughput by Worker")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("Docking Events")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_comparison(report: dict, output_path: str) -> None:
    top_hits = report["top_hits"][:5]
    benchmark_scores = report["benchmarks"]["scores"]
    benchmark_names = list(benchmark_scores.keys())
    if not top_hits or not benchmark_names:
        return

    labels = [f"Hit {idx + 1}" for idx in range(len(top_hits))] + benchmark_names
    colors = ["steelblue"] * len(top_hits) + ["firebrick", "darkorange"][:len(benchmark_names)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Raw Metric Comparison With Approved KRAS G12C References", fontsize=13, fontweight="bold")

    comp_values = [hit["composite"] for hit in top_hits] + [
        benchmark_scores[name].get("composite_score") for name in benchmark_names
    ]
    axes[0].barh(labels, comp_values, color=colors)
    axes[0].set_title("Internal Search Objective")
    axes[0].grid(True, alpha=0.3, axis="x")

    docking_values = [abs(hit["docking"] or 0) for hit in top_hits] + [
        abs(benchmark_scores[name].get("docking_score") or 0) for name in benchmark_names
    ]
    axes[1].barh(labels, docking_values, color=colors)
    axes[1].set_title("|Docking Score|")
    axes[1].grid(True, alpha=0.3, axis="x")

    qed_values = [hit["qed"] or 0 for hit in top_hits] + [
        benchmark_scores[name].get("qed") or 0 for name in benchmark_names
    ]
    axes[2].barh(labels, qed_values, color=colors)
    axes[2].set_title("QED")
    axes[2].grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _write_report(report: dict, output_dir: str) -> tuple[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "report.json")
    latest_path = os.path.join(output_dir, "latest_report.json")
    text = json.dumps(report, indent=2, sort_keys=True)
    Path(report_path).write_text(text + "\n", encoding="utf-8")
    Path(latest_path).write_text(text + "\n", encoding="utf-8")
    return report_path, latest_path


def generate_all(db_path: str, output_dir: str, run_id: str | None = None) -> dict:
    report = build_run_report_data(db_path, run_id)
    report["timestamp"] = utc_now_iso()
    report["limitations"] = [
        "Composite score is an internal search objective, not a medicinal-chemistry truth metric.",
        "Docking remains a non-covalent approximation and cannot establish covalent pose correctness.",
        "hERG and warhead components remain heuristic until replaced by externally validated predictors.",
        "Fragment-sized hits must not be framed as better drugs than approved clinical compounds.",
    ]

    os.makedirs(output_dir, exist_ok=True)
    progress_path = os.path.join(output_dir, "progress.png")
    comparison_path = os.path.join(output_dir, "comparison.png")
    _plot_progress(report, progress_path)
    _plot_comparison(report, comparison_path)

    report_path, latest_path = _write_report(report, output_dir)

    run_record = load_run_record(db_path, report["run"]["run_id"])
    manifest = refresh_snapshot_manifest(
        snapshot_dir=output_dir,
        run_record=run_record,
        db_path=db_path,
        extra_artifacts=[
            ("report_json", report_path),
            ("progress_chart", progress_path),
            ("comparison_chart", comparison_path),
        ],
    )
    update_run_manifest(db_path, report["run"]["run_id"], manifest["manifest_path"], manifest["manifest_hash"])

    report["run"]["manifest_path"] = manifest["manifest_path"]
    report["run"]["manifest_hash"] = manifest["manifest_hash"]
    report["run"]["snapshot_dir"] = output_dir
    report["run"]["artifact_uris"].update(
        {
            "snapshot_manifest": manifest["manifest_path"],
            "report_json": report_path,
            "progress_chart": progress_path,
            "comparison_chart": comparison_path,
        }
    )
    report_path, latest_path = _write_report(report, output_dir)

    manifest = refresh_snapshot_manifest(
        snapshot_dir=output_dir,
        run_record=load_run_record(db_path, report["run"]["run_id"]),
        db_path=db_path,
        extra_artifacts=[
            ("report_json", report_path),
            ("progress_chart", progress_path),
            ("comparison_chart", comparison_path),
        ],
    )
    update_run_manifest(db_path, report["run"]["run_id"], manifest["manifest_path"], manifest["manifest_hash"])

    report["run"]["manifest_path"] = manifest["manifest_path"]
    report["run"]["manifest_hash"] = manifest["manifest_hash"]
    report["run"]["snapshot_dir"] = output_dir
    report["run"]["artifact_uris"]["snapshot_manifest"] = manifest["manifest_path"]
    _write_report(report, output_dir)

    print(
        "Report:",
        report["run"]["run_id"],
        f"events={report['summary']['total_event_count']}",
        f"best={report['summary']['best_composite_score']}",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=os.path.join(PROJECT_ROOT, "results", "reports"))
    parser.add_argument("--db", default=os.path.join(PROJECT_ROOT, "results", "results.db"))
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    generate_all(db_path=args.db, output_dir=args.output, run_id=args.run_id)
