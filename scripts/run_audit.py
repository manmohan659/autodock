"""Fail-closed audit for AutoDock run snapshots."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

from ledger import load_run_record, update_run_manifest
from provenance import refresh_snapshot_manifest, utc_now_iso
from reporting import build_run_report_data, validate_report_payload


def _chemical_checks(report: dict) -> tuple[list[str], list[str]]:
    errors = []
    lines = []
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem, Descriptors, QED
    except Exception as exc:
        return [f"RDKit is required for chemical audit checks: {exc}"], lines

    benchmark_scores = report["benchmarks"]["scores"]
    benchmark_fps = {}
    for name, row in benchmark_scores.items():
        smiles = row.get("smiles")
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is not None:
            benchmark_fps[name] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    lines.append("TOP HITS (RDKit cross-check):")
    for hit in report["top_hits"][:10]:
        smi = hit["smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            errors.append(f"Top hit is not RDKit-parseable: {smi}")
            continue

        mw_check = Descriptors.MolWt(mol)
        qed_check = QED.qed(mol)
        if hit.get("mw") is not None and abs(hit["mw"] - mw_check) > 1.0:
            errors.append(f"MW mismatch for {smi}")
        if hit.get("qed") is not None and abs(hit["qed"] - qed_check) > 0.02:
            errors.append(f"QED mismatch for {smi}")

        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        best_sim = 0.0
        best_name = None
        for name, benchmark_fp in benchmark_fps.items():
            sim = DataStructs.TanimotoSimilarity(fp, benchmark_fp)
            if sim > best_sim:
                best_sim = sim
                best_name = name

        lines.append(
            f"  rank={hit['rank']:>2} score={hit['composite']:.4f} "
            f"mw={mw_check:.1f} qed={qed_check:.3f} "
            f"max_tanimoto={best_sim:.3f} ref={best_name or 'n/a'}"
        )

    return errors, lines


def run_audit(db_path: str, run_id: str | None = None, report_path: str | None = None,
              audit_path: str | None = None, snapshot_dir: str | None = None) -> tuple[str, int]:
    derived = build_run_report_data(db_path, run_id)
    errors = validate_report_payload(derived)
    report_lines = [
        "AUTODOCK AUDIT REPORT",
        f"Generated: {utc_now_iso()}",
        "=" * 60,
        f"Run ID: {derived['run']['run_id']}",
        f"Total event rows: {derived['summary']['total_event_count']}",
        f"Total scored events: {derived['summary']['total_scored_events']}",
        f"Total docking events: {derived['summary']['total_docking_events']}",
        f"Positive event count: {derived['summary']['positive_event_count']}",
        f"Unique canonical SMILES: {derived['summary']['unique_canonical_smiles']}",
    ]

    if report_path:
        report_file = Path(report_path)
        if not report_file.exists():
            errors.append(f"Report file not found: {report_file}")
        else:
            rendered = json.loads(report_file.read_text(encoding="utf-8"))
            rendered_errors = validate_report_payload(rendered)
            errors.extend(rendered_errors)
            if rendered.get("summary", {}).get("best_composite_score") != derived["summary"]["best_composite_score"]:
                errors.append("Rendered report best_composite_score does not match ledger-derived value.")
            if rendered.get("summary", {}).get("best_smiles") != derived["summary"]["best_smiles"]:
                errors.append("Rendered report best_smiles does not match ledger-derived value.")

    chemical_errors, chemical_lines = _chemical_checks(derived)
    errors.extend(chemical_errors)
    report_lines.extend(["", *chemical_lines])

    benchmarks = derived["benchmarks"]
    report_lines.extend(
        [
            "",
            "BENCHMARK MANIFEST:",
            f"  path: {load_run_record(db_path, derived['run']['run_id']).get('benchmark_path')}",
            f"  config_hash: {benchmarks['metadata'].get('config_hash')}",
            f"  receptor_hash: {benchmarks['metadata'].get('receptor_hash')}",
            f"  git_sha: {benchmarks['metadata'].get('git_sha')}",
        ]
    )

    if errors:
        report_lines.extend(["", "FAILURES:"])
        for item in errors:
            report_lines.append(f"  - {item}")
    else:
        report_lines.extend(["", "STATUS:", "  PASS"])

    text = "\n".join(report_lines) + "\n"

    if audit_path:
        audit_file = Path(audit_path)
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        audit_file.write_text(text, encoding="utf-8")

    if snapshot_dir:
        run_record = load_run_record(db_path, derived["run"]["run_id"])
        manifest = refresh_snapshot_manifest(
            snapshot_dir=snapshot_dir,
            run_record=run_record,
            db_path=db_path,
            extra_artifacts=[
                ("report_json", report_path),
                ("audit_text", audit_path),
                ("progress_chart", Path(snapshot_dir) / "progress.png"),
                ("comparison_chart", Path(snapshot_dir) / "comparison.png"),
            ],
        )
        update_run_manifest(db_path, derived["run"]["run_id"], manifest["manifest_path"], manifest["manifest_hash"])

    return text, 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=os.path.join(PROJECT_ROOT, "results", "results.db"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--report", default=None)
    parser.add_argument("--audit-path", default=None)
    parser.add_argument("--snapshot-dir", default=None)
    args = parser.parse_args()

    audit_text, exit_code = run_audit(
        db_path=args.db,
        run_id=args.run_id,
        report_path=args.report,
        audit_path=args.audit_path,
        snapshot_dir=args.snapshot_dir,
    )
    sys.stdout.write(audit_text)
    raise SystemExit(exit_code)
