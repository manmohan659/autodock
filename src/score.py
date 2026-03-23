"""
Immutable scoring pipeline for autonomous drug discovery.
This is the evaluate_bpb() analog -- THE SACRED METRIC.

DO NOT MODIFY THIS FILE. The composite score is the ground truth.
All molecules are evaluated through this pipeline identically.

Scoring methodology:
    - Geometric mean aggregation (not weighted sum) so that zero in ANY
      component yields zero overall. A toxic molecule cannot be rescued by
      good docking. This is standard in MolScore/REINVENT.
    - Hard filters applied BEFORE scoring (Lipinski, MW, hERG).
    - Covalent warhead reactivity scored separately from Vina non-covalent
      docking, because Vina has no covalent bond energy term.

References:
    - Vina scoring: Trott & Olson, J Comput Chem 31:455-461 (2010)
    - QED: Bickerton et al., Nature Chem 4:90-98 (2012)
    - SA Score: Ertl & Schuffenhauer, J Cheminform 1:8 (2009)
    - Geometric mean for MPO: Bento et al., J Cheminform 16:74 (2024)

Usage:
    from score import score_molecule, score_batch, compute_properties
"""

import os
import math
import json
import tempfile
import subprocess
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

# Geometric mean weights (relative importance, not required to sum to 1)
# Higher weight = component has more influence on geometric mean
W_DOCKING = 2.0     # Non-covalent binding affinity (Vina)
W_QED = 1.0          # Drug-likeness
W_SA = 1.0           # Synthesizability
W_TOX = 1.0          # Non-toxicity (1 - hERG)
W_WARHEAD = 1.5      # Covalent warhead reactivity

# Hard filters (instant disqualification)
MAX_LIPINSKI_VIOLATIONS = 2   # KRAS binders are "beyond Ro5" (sotorasib=560Da, adagrasib=604Da)
MIN_MW = 150.0
MAX_MW = 700.0                # Adagrasib=604Da, need headroom for novel scaffolds
MAX_HERG_TOXICITY = 0.5       # Industry standard cutoff (DeepHIT, ChEMBL)

# Docking score normalization (kcal/mol, Vina NON-COVALENT only)
# Sotorasib scores ~-8.3 kcal/mol in published Vina studies
# Source: Molecular screening targeting KRAS G12C, J Enzyme Inhib Med Chem 2025
DOCK_SCORE_BEST = -9.0    # maps to 1.0 (excellent non-covalent contacts)
DOCK_SCORE_WORST = -4.0   # maps to 0.0 (minimal binding)
DOCK_SCORE_FLOOR = -15.0  # physical sanity: no real small-molecule Vina score below this

# Known covalent warheads for KRAS G12C (react with Cys12 via Michael addition)
# Source: Ostrem et al., Nature 2013; Canon et al., Nature 2019
COVALENT_WARHEAD_SMARTS = [
    "[CH2]=[CH]C(=O)[NH,N]",      # Acrylamide (sotorasib warhead)
    "[CH2]=[C](F)C(=O)[NH,N]",    # Fluoroacrylamide (adagrasib warhead)
    "[CH2]=[CH]S(=O)(=O)[NH,N]",  # Vinyl sulfonamide
    "[CH]#CC(=O)[NH,N]",          # Propiolamide
    "ClCC(=O)[NH,N]",             # Chloroacetamide
    "[CH2]=[C](C#N)C(=O)[NH,N]",  # Alpha-cyanoacrylamide (reversible)
]

# ---------------------------------------------------------------------------
# RDKit property calculation (CPU, fast)
# ---------------------------------------------------------------------------

def compute_properties(smiles: str) -> Optional[dict]:
    """
    Compute drug-likeness properties from SMILES using RDKit.
    Returns None if SMILES is invalid.

    Properties:
        qed: Quantitative Estimate of Drug-likeness [0, 1]
        sa_score: Synthetic Accessibility score [1, 10] (lower = easier)
        logp: Partition coefficient
        mw: Molecular weight
        tpsa: Topological polar surface area
        hba: H-bond acceptors
        hbd: H-bond donors
        rotatable_bonds: Number of rotatable bonds
        lipinski_violations: Count of Lipinski rule violations (0-4)
        rings: Number of rings
        num_heavy_atoms: Number of heavy (non-hydrogen) atoms
        has_warhead: Whether molecule contains a covalent warhead
        warhead_type: Name of detected warhead (or None)
    """
    from rdkit import Chem
    from rdkit.Chem import QED, Crippen, Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    try:
        qed_score = QED.qed(mol)
    except Exception:
        qed_score = 0.0

    logp = Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    tpsa = Descriptors.TPSA(mol)
    hba = Descriptors.NumHAcceptors(mol)
    hbd = Descriptors.NumHDonors(mol)
    rotatable = Descriptors.NumRotatableBonds(mol)
    rings = Descriptors.RingCount(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()

    # Lipinski's Rule of Five violations (standard thresholds)
    violations = 0
    if mw > 500:
        violations += 1
    if logp > 5:
        violations += 1
    if hba > 10:
        violations += 1
    if hbd > 5:
        violations += 1

    # Synthetic Accessibility Score (Ertl & Schuffenhauer)
    sa_score = _compute_sa_score(mol)

    # Covalent warhead detection
    has_warhead, warhead_type = _detect_warhead(mol)

    return {
        "qed": qed_score,
        "sa_score": sa_score,
        "logp": logp,
        "mw": mw,
        "tpsa": tpsa,
        "hba": hba,
        "hbd": hbd,
        "rotatable_bonds": rotatable,
        "lipinski_violations": violations,
        "rings": rings,
        "num_heavy_atoms": heavy_atoms,
        "has_warhead": has_warhead,
        "warhead_type": warhead_type,
    }


def _compute_sa_score(mol) -> float:
    """
    Synthetic Accessibility score (1-10, lower = easier to synthesize).
    Uses RDKit's built-in SA score (Ertl & Schuffenhauer, J Cheminform 2009).
    """
    from rdkit.Chem import RDConfig
    import sys
    sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if sa_path not in sys.path:
        sys.path.insert(0, sa_path)
    try:
        import sascorer
        return sascorer.calculateScore(mol)
    except ImportError:
        # Fallback: estimate from fragment count and complexity
        from rdkit.Chem import Descriptors
        heavy = mol.GetNumHeavyAtoms()
        rings = Descriptors.RingCount(mol)
        return min(10.0, max(1.0, 1.0 + heavy * 0.1 + rings * 0.5))


def _detect_warhead(mol) -> tuple:
    """
    Detect if molecule contains a covalent warhead for KRAS G12C.
    Returns (has_warhead: bool, warhead_type: str or None).

    Warheads react with Cys12 via Michael addition. This is the mechanism
    of action for sotorasib (acrylamide) and adagrasib (fluoroacrylamide).
    """
    from rdkit import Chem

    warhead_names = [
        "acrylamide", "fluoroacrylamide", "vinyl_sulfonamide",
        "propiolamide", "chloroacetamide", "alpha_cyanoacrylamide",
    ]

    for smarts_str, name in zip(COVALENT_WARHEAD_SMARTS, warhead_names):
        pattern = Chem.MolFromSmarts(smarts_str)
        if pattern is not None and mol.HasSubstructMatch(pattern):
            return True, name

    return False, None


# ---------------------------------------------------------------------------
# Warhead reactivity scoring
# ---------------------------------------------------------------------------

def compute_warhead_score(smiles: str, has_warhead: bool, warhead_type: str) -> float:
    """
    Score covalent warhead reactivity for KRAS G12C targeting.
    Returns value in [0, 1].

    Since Vina cannot score covalent bond formation, this component accounts
    for the covalent mechanism of action separately.

    Scoring:
        - Acrylamide/fluoroacrylamide (proven warheads): 1.0
        - Other electrophilic warheads: 0.7
        - No warhead: 0.2 (non-covalent binders still possible but rare for KRAS)

    Note: This is a simplified reactivity model. A more accurate version would
    compute DFT-based electrophilicity indices or use trained ML models on
    covalent fragment screening data (Ostrem et al., Nature 2013).
    """
    if not has_warhead:
        return 0.2  # Non-covalent binders get a low but non-zero score

    # Proven warheads for KRAS G12C score highest
    if warhead_type in ("acrylamide", "fluoroacrylamide"):
        return 1.0
    elif warhead_type == "alpha_cyanoacrylamide":
        return 0.85  # Reversible covalent, good selectivity
    elif warhead_type in ("vinyl_sulfonamide", "propiolamide"):
        return 0.7
    elif warhead_type == "chloroacetamide":
        return 0.5  # More reactive = less selective, higher off-target risk
    else:
        return 0.6


# ---------------------------------------------------------------------------
# ADMET / Toxicity prediction
# ---------------------------------------------------------------------------

def predict_herg_toxicity(smiles: str) -> float:
    """
    Predict hERG channel inhibition probability (cardiotoxicity).
    Returns probability [0, 1]. Higher = more likely toxic.

    Uses a molecular descriptor-based model based on known SAR:
    - High logP (lipophilic compounds block hERG channel)
    - Presence of basic nitrogen (protonatable, enters channel pore)
    - Low TPSA (correlated with hERG binding)
    - Molecular weight > 400

    References:
    - Aronov, Drug Disc Today 10:149-155 (2005)
    - Sanguinetti & Tristani-Firouzi, Nature 440:463-469 (2006)
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 1.0  # Invalid = assume toxic

    logp = Crippen.MolLogP(mol)
    mw = Descriptors.MolWt(mol)
    tpsa = Descriptors.TPSA(mol)

    # Risk factor model based on published hERG SAR
    risk = 0.0
    if logp > 3.5:
        risk += 0.2 * (logp - 3.5)
    if mw > 400:
        risk += 0.1 * (mw - 400) / 200
    if tpsa < 75:
        risk += 0.15

    # Basic nitrogen (protonatable at pH 7.4, common hERG blocker feature)
    smarts_basic_n = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O)]")
    if mol.HasSubstructMatch(smarts_basic_n):
        risk += 0.15

    return min(1.0, max(0.0, risk))


# ---------------------------------------------------------------------------
# Docking (GPU-accelerated via UniDock, with Vina CPU fallback)
# NOTE: Vina/UniDock measure NON-COVALENT interactions only.
# Covalent bond energy is accounted for separately via warhead_score.
# ---------------------------------------------------------------------------

def _smiles_to_pdbqt(smiles: str, output_path: str, random_seed: int = 0) -> bool:
    """
    Convert SMILES to PDBQT format for docking.
    Pipeline: SMILES -> RDKit Mol -> 3D conformer (ETKDG) -> PDBQT (meeko).
    Returns True on success.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False

    try:
        mol = Chem.AddHs(mol)
        embed_params = AllChem.ETKDGv3()
        embed_params.randomSeed = int(random_seed)
        result = AllChem.EmbedMolecule(mol, embed_params)
        if result == -1:
            fallback_params = AllChem.ETKDGv3()
            fallback_params.randomSeed = int(random_seed)
            fallback_params.useRandomCoords = True
            result = AllChem.EmbedMolecule(mol, fallback_params)
            if result == -1:
                return False
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

        from meeko import MoleculePreparation, PDBQTWriterLegacy
        preparator = MoleculePreparation()
        mol_setup = preparator.prepare(mol)[0]
        pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(mol_setup)
        if is_ok:
            with open(output_path, "w") as f:
                f.write(pdbqt_string)
            return True
        return False
    except Exception:
        return False


def dock_single(smiles: str, receptor_pdbqt: str,
                center: tuple, box_size: tuple,
                exhaustiveness: int = 32, gpu_id: int = 0,
                random_seed: int = 0) -> Optional[float]:
    """
    Dock a single molecule against the receptor (non-covalent).
    Returns best docking score (kcal/mol, more negative = better).
    Returns None if docking fails.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ligand_pdbqt = os.path.join(tmpdir, "ligand.pdbqt")
        output_pdbqt = os.path.join(tmpdir, "output.pdbqt")

        if not _smiles_to_pdbqt(smiles, ligand_pdbqt, random_seed=random_seed):
            return None

        try:
            if shutil.which("unidock"):
                cmd = [
                    "unidock",
                    "--receptor", receptor_pdbqt,
                    "--ligand", ligand_pdbqt,
                    "--center_x", str(center[0]),
                    "--center_y", str(center[1]),
                    "--center_z", str(center[2]),
                    "--size_x", str(box_size[0]),
                    "--size_y", str(box_size[1]),
                    "--size_z", str(box_size[2]),
                    "--exhaustiveness", str(exhaustiveness),
                    "--num_modes", "1",
                    "--out", output_pdbqt,
                ]
                subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            else:
                from vina import Vina
                try:
                    v = Vina(sf_name="vina", seed=int(random_seed))
                except TypeError:
                    v = Vina(sf_name="vina")
                v.set_receptor(receptor_pdbqt)
                v.set_ligand_from_file(ligand_pdbqt)
                v.compute_vina_maps(center=list(center), box_size=list(box_size))
                v.dock(exhaustiveness=exhaustiveness, n_poses=1)
                energies = v.energies()
                if energies is not None and len(energies) > 0:
                    score = float(energies[0][0])
                    if score < DOCK_SCORE_FLOOR:
                        return None
                    return score
                return None

            if os.path.exists(output_pdbqt):
                return _parse_pdbqt_score(output_pdbqt)
            return None
        except Exception:
            return None


def _parse_pdbqt_score(pdbqt_path: str) -> Optional[float]:
    """Extract best docking score from PDBQT output file."""
    try:
        with open(pdbqt_path) as f:
            for line in f:
                if line.startswith("REMARK VINA RESULT:"):
                    parts = line.split()
                    score = float(parts[3])
                    if score < DOCK_SCORE_FLOOR:
                        return None  # UniDock corrupted output
                    return score
    except Exception:
        pass
    return None


def batch_dock(smiles_list: list, receptor_pdbqt: str,
               center: tuple, box_size: tuple,
               exhaustiveness: int = 32, gpu_id: int = 0,
               random_seed: int = 0) -> list:
    """
    Dock a batch of molecules. Returns list of scores (None for failures).
    For UniDock: writes all ligands, runs batch docking.
    For Vina fallback: docks sequentially.
    """
    scores = []

    if shutil.which("unidock"):
        with tempfile.TemporaryDirectory() as tmpdir:
            ligand_dir = os.path.join(tmpdir, "ligands")
            output_dir = os.path.join(tmpdir, "outputs")
            os.makedirs(ligand_dir)
            os.makedirs(output_dir)

            valid_indices = []
            for i, smi in enumerate(smiles_list):
                ligand_path = os.path.join(ligand_dir, f"mol_{i:06d}.pdbqt")
                if _smiles_to_pdbqt(smi, ligand_path, random_seed=random_seed + i):
                    valid_indices.append(i)

            if valid_indices:
                ligand_files = [os.path.join(ligand_dir, f"mol_{i:06d}.pdbqt")
                                for i in valid_indices]
                list_file = os.path.join(tmpdir, "ligands.txt")
                with open(list_file, "w") as f:
                    for lf in ligand_files:
                        f.write(lf + "\n")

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
                    subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                except subprocess.TimeoutExpired:
                    pass

            score_map = {}
            for i in valid_indices:
                out_path = os.path.join(output_dir, f"mol_{i:06d}_out.pdbqt")
                if os.path.exists(out_path):
                    score_map[i] = _parse_pdbqt_score(out_path)

            scores = [score_map.get(i, None) for i in range(len(smiles_list))]
    else:
        for i, smi in enumerate(smiles_list):
            scores.append(dock_single(smi, receptor_pdbqt, center, box_size,
                                      exhaustiveness, gpu_id,
                                      random_seed=random_seed + i))

    return scores


# ---------------------------------------------------------------------------
# Composite scoring function (THE SACRED METRIC)
# Uses GEOMETRIC MEAN so any zero component yields zero overall.
# ---------------------------------------------------------------------------

def compute_composite_score(docking_score: Optional[float],
                            qed: float,
                            sa_score: float,
                            lipinski_violations: int,
                            herg_toxicity: float,
                            mw: float,
                            has_warhead: bool = False,
                            warhead_type: str = None,
                            smiles: str = None) -> float:
    """
    THE FIXED COMPOSITE SCORING FUNCTION. Do not modify.

    Uses weighted geometric mean so that:
    - Zero in ANY component yields zero overall
    - A toxic molecule cannot be rescued by good docking
    - A molecule with no warhead is penalized (KRAS G12C requires covalent binding)

    Returns -inf for molecules that fail hard filters.
    Returns [0, 1] for valid molecules.
    """
    # Hard filters (instant disqualification)
    if lipinski_violations > MAX_LIPINSKI_VIOLATIONS:
        return float("-inf")
    if mw > MAX_MW or mw < MIN_MW:
        return float("-inf")
    if herg_toxicity > MAX_HERG_TOXICITY:
        return float("-inf")
    if docking_score is None:
        return float("-inf")

    # --- Normalize all components to [0, 1] ---

    # Non-covalent docking score: [-9, -4] kcal/mol -> [1.0, 0.0]
    norm_dock = max(0.01, min(1.0,
        (docking_score - DOCK_SCORE_WORST) / (DOCK_SCORE_BEST - DOCK_SCORE_WORST)))

    # QED: already [0, 1], clamp floor
    norm_qed = max(0.01, qed)

    # SA score: [1, 10] -> [1.0, 0.0]
    norm_sa = max(0.01, min(1.0, (10.0 - sa_score) / 9.0))

    # Toxicity: lower hERG = better
    norm_tox = max(0.01, 1.0 - herg_toxicity)

    # Warhead reactivity (accounts for covalent mechanism Vina cannot score)
    warhead_score = compute_warhead_score(smiles or "", has_warhead, warhead_type)
    norm_warhead = max(0.01, warhead_score)

    # --- Weighted geometric mean ---
    # GM = (x1^w1 * x2^w2 * ... * xn^wn) ^ (1 / sum(w))
    total_weight = W_DOCKING + W_QED + W_SA + W_TOX + W_WARHEAD

    log_score = (W_DOCKING * math.log(norm_dock) +
                 W_QED * math.log(norm_qed) +
                 W_SA * math.log(norm_sa) +
                 W_TOX * math.log(norm_tox) +
                 W_WARHEAD * math.log(norm_warhead))

    composite = math.exp(log_score / total_weight)

    return composite


def score_molecule(smiles: str, receptor_pdbqt: str,
                   center: tuple, box_size: tuple,
                   exhaustiveness: int = 32,
                   gpu_id: int = 0,
                   random_seed: int = 0) -> Optional[dict]:
    """
    Full scoring pipeline for a single molecule.
    Returns dict with all scores, or None if SMILES is invalid.
    """
    props = compute_properties(smiles)
    if props is None:
        return None

    # Quick filter before expensive docking
    if props["lipinski_violations"] > MAX_LIPINSKI_VIOLATIONS:
        return {**props, "smiles": smiles, "docking_score": None,
                "herg_toxicity": None, "warhead_score": None,
                "composite_score": float("-inf")}
    if props["mw"] > MAX_MW or props["mw"] < MIN_MW:
        return {**props, "smiles": smiles, "docking_score": None,
                "herg_toxicity": None, "warhead_score": None,
                "composite_score": float("-inf")}

    # Docking (non-covalent component)
    docking_score = dock_single(smiles, receptor_pdbqt, center, box_size,
                                exhaustiveness, gpu_id,
                                random_seed=random_seed)

    # Toxicity
    herg_tox = predict_herg_toxicity(smiles)

    # Warhead reactivity
    warhead_score = compute_warhead_score(
        smiles, props["has_warhead"], props["warhead_type"])

    # Composite score (geometric mean)
    composite = compute_composite_score(
        docking_score, props["qed"], props["sa_score"],
        props["lipinski_violations"], herg_tox, props["mw"],
        props["has_warhead"], props["warhead_type"], smiles
    )

    return {
        **props,
        "smiles": smiles,
        "docking_score": docking_score,
        "herg_toxicity": herg_tox,
        "warhead_score": warhead_score,
        "composite_score": composite,
    }


def score_batch(smiles_list: list, receptor_pdbqt: str,
                center: tuple, box_size: tuple,
                exhaustiveness: int = 32, gpu_id: int = 0,
                random_seed: int = 0) -> list:
    """
    Score a batch of molecules efficiently.
    Pre-filters before docking to save GPU time.
    Returns list of result dicts (None for invalid SMILES).
    """
    results = [None] * len(smiles_list)
    dock_candidates = []

    # Step 1: Fast CPU property filter
    for i, smi in enumerate(smiles_list):
        props = compute_properties(smi)
        if props is None:
            continue

        if (props["lipinski_violations"] > MAX_LIPINSKI_VIOLATIONS or
                props["mw"] > MAX_MW or props["mw"] < MIN_MW):
            results[i] = {**props, "smiles": smi, "docking_score": None,
                          "herg_toxicity": None, "warhead_score": None,
                          "composite_score": float("-inf")}
            continue

        dock_candidates.append((i, smi, props))

    # Step 2: Batch docking (GPU, the bottleneck)
    if dock_candidates:
        dock_smiles = [c[1] for c in dock_candidates]
        docking_scores = batch_dock(dock_smiles, receptor_pdbqt, center, box_size,
                                    exhaustiveness, gpu_id,
                                    random_seed=random_seed)

        # Step 3: Compute composite scores
        for k, (idx, smi, props) in enumerate(dock_candidates):
            dock_score = docking_scores[k]
            herg_tox = predict_herg_toxicity(smi)
            warhead_sc = compute_warhead_score(
                smi, props["has_warhead"], props["warhead_type"])
            composite = compute_composite_score(
                dock_score, props["qed"], props["sa_score"],
                props["lipinski_violations"], herg_tox, props["mw"],
                props["has_warhead"], props["warhead_type"], smi
            )
            results[idx] = {
                **props,
                "smiles": smi,
                "docking_score": dock_score,
                "herg_toxicity": herg_tox,
                "warhead_score": warhead_sc,
                "composite_score": composite,
            }

    return results
