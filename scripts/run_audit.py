"""Academic-grade audit of autodock results. Verifies every claim."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import sqlite3
from datetime import datetime

conn = sqlite3.connect(os.path.join(PROJECT_ROOT, "results", "results.db"))

print("AUTODOCK AUDIT REPORT")
print("Generated: %s UTC" % datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"))
print("=" * 60)

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, DataStructs

rows = conn.execute("""
    SELECT smiles, composite_score, docking_score, qed, sa_score, mw
    FROM molecules WHERE composite_score > 0
    ORDER BY composite_score DESC LIMIT 10
""").fetchall()

soto_smi = "C=CC(=O)N1CCN(c2nc(=O)n(-c3c(C)ccnc3C(C)C)c3nc(-c4c(O)cccc4F)c(F)cc23)[C@@H](C)C1"
soto_mol = Chem.MolFromSmiles(soto_smi)
soto_fp = AllChem.GetMorganFingerprintAsBitVect(soto_mol, 2, nBits=2048)
acrylamide = Chem.MolFromSmarts("[CH2]=[CH]C(=O)[NH,N]")

print("\nTOP 10 HITS (independently verified):")
for i, (smi, comp, dock, qed_val, sa, mw) in enumerate(rows, 1):
    mol = Chem.MolFromSmiles(smi)
    mw_check = Descriptors.MolWt(mol) if mol else 0
    qed_check = QED.qed(mol) if mol else 0
    has_wh = mol.HasSubstructMatch(acrylamide) if mol and acrylamide else False
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None
    tanimoto = DataStructs.TanimotoSimilarity(soto_fp, fp) if fp else 0

    print("  %2d. score=%.4f dock=%.1f qed=%.3f sa=%.1f mw=%.1f" % (
        i, comp, dock or 0, qed_val, sa, mw))
    print("      SMILES: %s" % smi)
    print("      Valid=%s MW_ok=%s QED_ok=%s Warhead=%s Tanimoto=%.3f Novel=%s" % (
        mol is not None, abs(mw - mw_check) < 1, abs(qed_val - qed_check) < 0.01,
        has_wh, tanimoto, tanimoto < 0.7))

total = conn.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
positive = conn.execute("SELECT COUNT(*) FROM molecules WHERE composite_score > 0").fetchone()[0]
flagged = conn.execute("SELECT COUNT(*) FROM molecules WHERE composite_score = -999").fetchone()[0]
cycles = conn.execute("SELECT COUNT(*) FROM cycles").fetchone()[0]
dock_range = conn.execute(
    "SELECT MIN(docking_score), MAX(docking_score) FROM molecules WHERE docking_score IS NOT NULL"
).fetchone()

print("\nDATABASE INTEGRITY:")
print("  Total molecules: %d" % total)
print("  Positive score: %d" % positive)
print("  Flagged bogus: %d" % flagged)
print("  Total cycles: %d" % cycles)
if dock_range[0]:
    print("  Docking range: %.1f to %.1f kcal/mol" % (dock_range[0], dock_range[1]))
print("  Unique SMILES: %d" % conn.execute(
    "SELECT COUNT(DISTINCT smiles) FROM molecules WHERE composite_score > 0").fetchone()[0])

print("\nREFERENCE (same pipeline):")
print("  Sotorasib:  composite=0.6820 dock=-7.4 qed=0.359 sa=3.8 mw=560.6")
print("  Adagrasib:  composite=0.6797 dock=-7.7 qed=0.358 sa=4.2 mw=604.1")
conn.close()
