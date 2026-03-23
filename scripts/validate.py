"""
Validation: benchmark discovered molecules against known drugs.

Usage:
    python validate.py                          # Compare top hits vs known drugs
    python validate.py --db results/results.db
"""

import os
import sys
import json
import sqlite3
import argparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

import pandas as pd
import numpy as np

from ledger import resolve_run_id


def load_known_drugs(config_path: str = None) -> dict:
    if config_path is None:
        config_path = os.path.join(PROJECT_ROOT, "configs", "kras_g12c.yaml")
    """Load known drug SMILES from config."""
    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config.get("known_drugs", {})


def compute_tanimoto(smiles1: str, smiles2: str) -> float:
    """Compute Tanimoto similarity between two molecules using Morgan fingerprints."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import DataStructs

    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)
    if mol1 is None or mol2 is None:
        return 0.0

    fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=2048)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def get_murcko_scaffold(smiles: str) -> str:
    """Get Murcko scaffold (core ring system) of a molecule."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser(description="Validate autodock results")
    parser.add_argument("--db", default=os.path.join(PROJECT_ROOT, "results", "results.db"))
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "kras_g12c.yaml"))
    parser.add_argument("--run-id", default=None, help="Run identifier to validate")
    parser.add_argument("--top-n", type=int, default=20, help="Top N hits to analyze")
    parser.add_argument("--novelty-threshold", type=float, default=0.7,
                        help="Tanimoto threshold for novelty (< this = novel)")
    args = parser.parse_args()

    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}")
        return

    known_drugs = load_known_drugs(args.config)
    if not known_drugs:
        print("No known drugs in config for comparison.")
        return

    # Load top hits from database
    conn = sqlite3.connect(args.db)
    resolved_run_id = resolve_run_id(args.db, args.run_id)
    top_hits = pd.read_sql_query(
        f"SELECT * FROM molecule_best_per_run WHERE run_id = ? AND composite_score > 0 "
        f"ORDER BY composite_score DESC LIMIT {args.top_n}",
        conn,
        params=(resolved_run_id,),
    )
    total_molecules = conn.execute(
        "SELECT COUNT(*) FROM molecule_events WHERE run_id = ?",
        (resolved_run_id,),
    ).fetchone()[0]
    conn.close()

    print("=" * 70)
    print("  AUTODOCK VALIDATION REPORT")
    print("=" * 70)
    print(f"\n  Total event rows in run: {total_molecules:,}")
    print(f"  Run ID: {resolved_run_id}")
    print(f"  Top {args.top_n} hits analyzed")
    print()

    # Score known drugs for reference
    print("  Known Drug Benchmarks:")
    print(f"  {'Drug':<15} {'SMILES (truncated)':<40}")
    print(f"  {'-'*15} {'-'*40}")
    for name, smiles in known_drugs.items():
        smi_short = smiles[:37] + "..." if len(smiles) > 37 else smiles
        print(f"  {name:<15} {smi_short}")

    # Load reference scores if available
    ref_path = os.path.join(PROJECT_ROOT, "data", "receptor", "reference_scores.json")
    if os.path.exists(ref_path):
        with open(ref_path) as f:
            ref_scores = json.load(f)
        print(f"\n  Reference composite scores:")
        for name, data in ref_scores.get("scores", {}).items():
            if isinstance(data, dict) and "composite_score" in data:
                print(f"    {name}: {data['composite_score']:.4f}")

    # Analyze top hits
    if top_hits.empty:
        print("\n  No molecules found with positive composite score.")
        return

    print(f"\n  Top {min(len(top_hits), args.top_n)} Discovered Molecules:")
    print(f"  {'Rank':<5} {'Score':<8} {'Novel?':<8} {'Max Sim':<8} {'Scaffold':<30} {'SMILES'}")
    print(f"  {'-'*5} {'-'*8} {'-'*8} {'-'*8} {'-'*30} {'-'*40}")

    novel_count = 0
    scaffolds = {}

    for rank, (_, row) in enumerate(top_hits.iterrows(), 1):
        smiles = row["smiles"]

        # Compute similarity to all known drugs
        max_sim = 0.0
        most_similar = ""
        for name, known_smi in known_drugs.items():
            sim = compute_tanimoto(smiles, known_smi)
            if sim > max_sim:
                max_sim = sim
                most_similar = name

        is_novel = max_sim < args.novelty_threshold
        if is_novel:
            novel_count += 1

        # Get scaffold
        scaffold = get_murcko_scaffold(smiles)
        scaffolds[scaffold] = scaffolds.get(scaffold, 0) + 1

        smi_short = smiles[:37] + "..." if len(smiles) > 37 else smiles
        scaffold_short = scaffold[:27] + "..." if len(scaffold) > 27 else scaffold
        novel_str = "YES" if is_novel else f"no({most_similar[:3]})"

        print(f"  {rank:<5} {row['composite_score']:<8.4f} {novel_str:<8} "
              f"{max_sim:<8.3f} {scaffold_short:<30} {smi_short}")

    # Summary
    print(f"\n  Summary:")
    print(f"    Novel molecules (Tanimoto < {args.novelty_threshold}): "
          f"{novel_count}/{len(top_hits)} ({100*novel_count/len(top_hits):.0f}%)")
    print(f"    Unique scaffolds: {len(scaffolds)}")

    # Top scaffolds
    if scaffolds:
        print(f"\n  Most common scaffolds:")
        for scaffold, count in sorted(scaffolds.items(), key=lambda x: -x[1])[:5]:
            scaffold_short = scaffold[:50] if scaffold else "(none)"
            print(f"    {count:3d}x  {scaffold_short}")

    # Export top hits as SDF
    sdf_path = os.path.join(PROJECT_ROOT, "results", "molecules", "top_hits.sdf")
    os.makedirs(os.path.dirname(sdf_path), exist_ok=True)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        writer = Chem.SDWriter(sdf_path)
        for _, row in top_hits.iterrows():
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is not None:
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                mol.SetProp("composite_score", str(row["composite_score"]))
                mol.SetProp("docking_score", str(row.get("docking_score", "")))
                mol.SetProp("qed", str(row.get("qed", "")))
                writer.write(mol)
        writer.close()
        print(f"\n  Top hits exported to: {sdf_path}")
        print(f"  View in PyMOL: pymol {sdf_path}")
    except Exception as e:
        print(f"\n  Could not export SDF: {e}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
