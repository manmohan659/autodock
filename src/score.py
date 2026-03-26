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

from pose_metrics import (
    compute_covalent_geometry_metrics,
    compute_reference_pose_metrics,
    load_reference_ligand_context,
    materialize_pose_records,
    parse_pdbqt_atoms,
)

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
W_ORIENTATION = 2.5  # Attack-ready alignment to the reactive cysteine
W_REFERENCE_POSE = 0.5  # Soft prior: stay in the co-crystal ligand envelope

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

SCORING_VERSION_LEGACY = "legacy_v1"
SCORING_VERSION_POSE_AWARE = "pose_aware_v1"

DEFAULT_ORIENTATION_PARAMS = {
    "max_sg_distance": 4.0,
    "min_approach_angle_degrees": 90.0,
    "ideal_sg_distance": 3.0,
    "ideal_approach_angle_degrees": 180.0,
}

DEFAULT_REFERENCE_POSE_PARAMS = {
    "max_mean_nearest_reference_distance": 3.0,
    "max_centroid_distance": 5.0,
}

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

REACTION_GEOMETRY_PATTERNS = {
    "acrylamide": {"smarts": "[CH2:1]=[CH:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "fluoroacrylamide": {"smarts": "[CH2:1]=[C:2](F)C(=O)N", "attack_map": 1, "reference_map": 2},
    "vinyl_sulfonamide": {"smarts": "[CH2:1]=[CH:2]S(=O)(=O)N", "attack_map": 1, "reference_map": 2},
    "propiolamide": {"smarts": "[CH:1]#[C:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "alpha_cyanoacrylamide": {"smarts": "N#C[C:1]=[C:2]C(=O)N", "attack_map": 1, "reference_map": 2},
    "chloroacetamide": {"smarts": "[Cl:3][CH2:1]C(=O)N", "attack_map": 1, "reference_map": 3},
}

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


def _mapped_pattern_indices(mol, warhead_type: str | None) -> dict | None:
    if not warhead_type or warhead_type not in REACTION_GEOMETRY_PATTERNS:
        return None

    from rdkit import Chem

    pattern_spec = REACTION_GEOMETRY_PATTERNS[warhead_type]
    pattern = Chem.MolFromSmarts(pattern_spec["smarts"])
    if pattern is None:
        return None

    match = mol.GetSubstructMatch(pattern)
    if not match:
        return None

    mapped = {}
    for pattern_idx, mol_idx in enumerate(match):
        atom = pattern.GetAtomWithIdx(pattern_idx)
        if atom.GetAtomMapNum():
            mapped[atom.GetAtomMapNum()] = mol_idx

    if pattern_spec["attack_map"] not in mapped:
        return None

    attack_idx = mapped[pattern_spec["attack_map"]]
    reference_idx = mapped.get(pattern_spec["reference_map"])
    return {
        "warhead_type": warhead_type,
        "attack_atom_index": attack_idx,
        "reference_atom_index": reference_idx,
        "pattern_smarts": pattern_spec["smarts"],
    }


def infer_reactive_geometry(smiles: str) -> dict | None:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    has_warhead, warhead_type = _detect_warhead(mol)
    if not has_warhead:
        return None
    mapped = _mapped_pattern_indices(mol, warhead_type)
    if mapped is None:
        return None
    return {
        **mapped,
        "attack_atom_serial_guess": mapped["attack_atom_index"] + 1,
        "reference_atom_serial_guess": mapped["reference_atom_index"] + 1 if mapped["reference_atom_index"] is not None else None,
        "mapping_status": "serial_guess_only",
        "mapping_assumption": "rdkit_heavy_atom_index_to_pdbqt_serial",
    }


def _map_query_coords_to_pdbqt_serials(
    query_coords: list[tuple[int, tuple[float, float, float]]],
    pdbqt_path: str | os.PathLike,
    *,
    tolerance: float = 0.25,
) -> dict[int, dict]:
    pose_atoms = []
    for atom in parse_pdbqt_atoms(pdbqt_path):
        name = (atom.get("name") or "").strip().upper()
        if name.startswith("H") or (name[:1].isdigit() and len(name) > 1 and name[1] == "H"):
            continue
        pose_atoms.append(atom)

    if not pose_atoms:
        raise ValueError(f"No heavy atoms found in ligand PDBQT {pdbqt_path}")

    mapping: dict[int, dict] = {}
    used_serials: set[int] = set()
    for atom_index, coord in query_coords:
        ranked = sorted(
            (
                (
                    math.sqrt(
                        (atom["x"] - coord[0]) ** 2 +
                        (atom["y"] - coord[1]) ** 2 +
                        (atom["z"] - coord[2]) ** 2
                    ),
                    atom,
                )
                for atom in pose_atoms
                if atom["serial"] not in used_serials
            ),
            key=lambda item: item[0],
        )
        if not ranked:
            raise ValueError("No unmapped heavy atoms remain while mapping reactive geometry.")
        distance, atom = ranked[0]
        if distance > tolerance:
            raise ValueError(
                f"Coordinate-to-PDBQT mapping exceeded tolerance for atom index {atom_index}: {distance:.3f} A"
            )
        used_serials.add(atom["serial"])
        mapping[atom_index] = {
            "serial": atom["serial"],
            "name": atom.get("name"),
            "distance": distance,
        }
    return mapping


def prepare_ligand_for_docking(smiles: str, output_path: str, random_seed: int = 0) -> dict | None:
    """
    Prepare a docking-ready ligand PDBQT and, when possible, map reactive atoms
    from the RDKit molecule to exact PDBQT serials via coordinate matching.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol_no_h = Chem.Mol(mol)
    has_warhead, warhead_type = _detect_warhead(mol_no_h)
    mapped_pattern = _mapped_pattern_indices(mol_no_h, warhead_type) if has_warhead else None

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
                return None
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

        preparator = MoleculePreparation()
        mol_setup = preparator.prepare(mol)[0]
        pdbqt_string, is_ok, error_msg = PDBQTWriterLegacy.write_string(mol_setup)
        if not is_ok:
            return None

        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(pdbqt_string)

        reactive_geometry = None
        mapping_status = "no_reactive_geometry"
        if mapped_pattern is not None:
            conf = mol.GetConformer()
            query_coords = []
            attack_idx = mapped_pattern["attack_atom_index"]
            attack_pos = conf.GetAtomPosition(int(attack_idx))
            query_coords.append((attack_idx, (attack_pos.x, attack_pos.y, attack_pos.z)))
            reference_idx = mapped_pattern.get("reference_atom_index")
            if reference_idx is not None:
                reference_pos = conf.GetAtomPosition(int(reference_idx))
                query_coords.append((reference_idx, (reference_pos.x, reference_pos.y, reference_pos.z)))
            try:
                exact_map = _map_query_coords_to_pdbqt_serials(query_coords, output_path)
                reactive_geometry = {
                    **mapped_pattern,
                    "attack_atom_serial": exact_map[attack_idx]["serial"],
                    "reference_atom_serial": exact_map[reference_idx]["serial"] if reference_idx is not None else None,
                    "attack_atom_serial_guess": attack_idx + 1,
                    "reference_atom_serial_guess": reference_idx + 1 if reference_idx is not None else None,
                    "attack_mapping_distance": exact_map[attack_idx]["distance"],
                    "reference_mapping_distance": exact_map[reference_idx]["distance"] if reference_idx is not None else None,
                    "attack_atom_name": exact_map[attack_idx]["name"],
                    "reference_atom_name": exact_map[reference_idx]["name"] if reference_idx is not None else None,
                    "mapping_status": "exact_coordinate_match",
                    "mapping_assumption": "rdkit_to_input_pdbqt_coordinate_match",
                }
                mapping_status = "exact_coordinate_match"
            except Exception as exc:
                reactive_geometry = {
                    **mapped_pattern,
                    "attack_atom_serial": None,
                    "reference_atom_serial": None,
                    "attack_atom_serial_guess": attack_idx + 1,
                    "reference_atom_serial_guess": reference_idx + 1 if reference_idx is not None else None,
                    "mapping_status": "mapping_failed",
                    "mapping_error": str(exc),
                    "mapping_assumption": "rdkit_to_input_pdbqt_coordinate_match",
                }
                mapping_status = "mapping_failed"

        return {
            "smiles": smiles,
            "ligand_input_path": output_path,
            "warhead_type": warhead_type,
            "has_warhead": has_warhead,
            "reactive_geometry": reactive_geometry,
            "mapping_status": mapping_status,
        }
    except Exception:
        return None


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
    return prepare_ligand_for_docking(smiles, output_path, random_seed=random_seed) is not None


def normalize_docking_score(docking_score: Optional[float]) -> float:
    if docking_score is None:
        return 0.0
    return max(0.01, min(1.0, (docking_score - DOCK_SCORE_WORST) / (DOCK_SCORE_BEST - DOCK_SCORE_WORST)))


def compute_orientation_score(
    sg_distance: float | None,
    approach_angle_degrees: float | None,
    *,
    max_sg_distance: float = 4.0,
    min_approach_angle_degrees: float = 90.0,
    ideal_sg_distance: float = 3.0,
    ideal_approach_angle_degrees: float = 180.0,
) -> float:
    if sg_distance is None or approach_angle_degrees is None:
        return 0.0
    if sg_distance > max_sg_distance or approach_angle_degrees < min_approach_angle_degrees:
        return 0.0

    if sg_distance <= ideal_sg_distance:
        distance_score = 1.0
    else:
        span = max(1e-6, max_sg_distance - ideal_sg_distance)
        distance_score = max(0.0, min(1.0, (max_sg_distance - sg_distance) / span))

    angle_span = max(1e-6, ideal_approach_angle_degrees - min_approach_angle_degrees)
    angle_score = max(
        0.0,
        min(1.0, (approach_angle_degrees - min_approach_angle_degrees) / angle_span),
    )
    return math.sqrt(distance_score * angle_score)


def compute_reference_pose_score(
    *,
    mean_nearest_reference_distance: float | None,
    centroid_distance: float | None,
    fraction_atoms_within_2A: float | None = None,
    fraction_atoms_within_3A: float | None = None,
    max_mean_nearest_reference_distance: float = 3.0,
    max_centroid_distance: float = 5.0,
) -> float:
    if mean_nearest_reference_distance is None or centroid_distance is None:
        return 0.0

    mean_score = max(
        0.0,
        min(1.0, 1.0 - (mean_nearest_reference_distance / max_mean_nearest_reference_distance)),
    )
    centroid_score = max(
        0.0,
        min(1.0, 1.0 - (centroid_distance / max_centroid_distance)),
    )
    local_overlap = 0.0
    if fraction_atoms_within_2A is not None and fraction_atoms_within_3A is not None:
        local_overlap = 0.5 * max(0.0, min(1.0, fraction_atoms_within_2A)) + 0.5 * max(
            0.0, min(1.0, fraction_atoms_within_3A)
        )
    return max(0.0, min(1.0, 0.5 * local_overlap + 0.25 * mean_score + 0.25 * centroid_score))


def _pose_selection_utility(
    *,
    docking_score: float | None,
    scoring_version: str,
    orientation_score: float | None = None,
    reference_pose_score: float | None = None,
    orientation_weight: float = W_ORIENTATION,
    reference_pose_weight: float = W_REFERENCE_POSE,
) -> float:
    norm_dock = normalize_docking_score(docking_score)
    if scoring_version != SCORING_VERSION_POSE_AWARE:
        return norm_dock

    components = [(W_DOCKING, norm_dock), (orientation_weight, max(0.01, orientation_score or 0.0))]
    if reference_pose_score is not None and reference_pose_weight > 0.0:
        components.append((reference_pose_weight, max(0.01, reference_pose_score)))

    total_weight = sum(weight for weight, _ in components)
    log_score = sum(weight * math.log(value) for weight, value in components)
    return math.exp(log_score / total_weight)


def evaluate_pose_panel(
    *,
    pose_records: list[dict],
    receptor_pdbqt: str,
    receptor_structure_path: str | None = None,
    reactive_geometry: dict | None = None,
    reactive_site: dict | None = None,
    reference_context: dict | None = None,
    scoring_version: str = SCORING_VERSION_LEGACY,
    orientation_params: dict | None = None,
    reference_pose_params: dict | None = None,
    orientation_weight: float = W_ORIENTATION,
    reference_pose_weight: float = W_REFERENCE_POSE,
) -> dict:
    orientation_params = dict(orientation_params or {})
    reference_pose_params = dict(reference_pose_params or {})
    orientation_params.pop("weight", None)
    reference_pose_params.pop("weight", None)
    orientation_params = {**DEFAULT_ORIENTATION_PARAMS, **orientation_params}
    reference_pose_params = {**DEFAULT_REFERENCE_POSE_PARAMS, **reference_pose_params}
    reactive_site = reactive_site or {}
    pose_evaluations = []

    # Only exact ligand-input-to-PDBQT atom mapping is trusted for geometry scoring.
    attack_serial = reactive_geometry and reactive_geometry.get("attack_atom_serial")
    reference_serial = reactive_geometry and reactive_geometry.get("reference_atom_serial")

    for pose in pose_records:
        docking_score = pose.get("docking_score")
        if docking_score is None or not pose.get("pose_path"):
            continue
        evaluation = {
            "pose_rank": pose.get("pose_rank"),
            "pose_path": pose.get("pose_path"),
            "docking_score": docking_score,
        }
        if attack_serial is not None:
            geometry = compute_covalent_geometry_metrics(
                receptor_pdbqt=receptor_pdbqt,
                receptor_structure_path=receptor_structure_path,
                pose_pdbqt=pose["pose_path"],
                attack_serial=attack_serial,
                reference_serial=reference_serial,
                residue_name=reactive_site.get("residue_name", "CYS"),
                residue_number=int(reactive_site.get("residue_number", 12)),
                atom_name=reactive_site.get("atom_name", "SG"),
            )
            evaluation.update(geometry)
            evaluation["orientation_score"] = compute_orientation_score(
                geometry.get("sg_distance"),
                geometry.get("approach_angle_degrees"),
                **orientation_params,
            )
        else:
            evaluation["orientation_score"] = 0.0
            evaluation["sg_distance"] = None
            evaluation["approach_angle_degrees"] = None

        if reference_context is not None:
            reference_metrics = compute_reference_pose_metrics(reference_context["atoms"], pose["pose_path"])
            evaluation.update(reference_metrics)
            evaluation["reference_pose_score"] = compute_reference_pose_score(
                mean_nearest_reference_distance=reference_metrics.get("mean_nearest_reference_distance"),
                centroid_distance=reference_metrics.get("centroid_distance"),
                fraction_atoms_within_2A=reference_metrics.get("fraction_atoms_within_2A"),
                fraction_atoms_within_3A=reference_metrics.get("fraction_atoms_within_3A"),
                **reference_pose_params,
            )
        else:
            evaluation["reference_pose_score"] = None

        evaluation["selection_utility"] = _pose_selection_utility(
            docking_score=docking_score,
            scoring_version=scoring_version,
            orientation_score=evaluation.get("orientation_score"),
            reference_pose_score=evaluation.get("reference_pose_score"),
            orientation_weight=orientation_weight,
            reference_pose_weight=reference_pose_weight,
        )
        pose_evaluations.append(evaluation)

    if not pose_evaluations:
        return {
            "status": "no_valid_poses",
            "pose_count": len(pose_records),
            "selected_pose_rank": None,
            "selected_pose_path": None,
            "docking_score": None,
            "orientation_score": 0.0,
            "reference_pose_score": None,
            "sg_distance": None,
            "approach_angle_degrees": None,
            "pose_evaluations": [],
            "mapping_status": reactive_geometry and reactive_geometry.get("mapping_status"),
            "attack_atom_serial": attack_serial,
            "reference_atom_serial": reference_serial,
            "attack_mapping_distance": reactive_geometry and reactive_geometry.get("attack_mapping_distance"),
            "reference_mapping_distance": reactive_geometry and reactive_geometry.get("reference_mapping_distance"),
        }

    selected = max(
        pose_evaluations,
        key=lambda item: (
            item.get("selection_utility", 0.0),
            item.get("orientation_score", 0.0),
            item.get("reference_pose_score") is not None,
            item.get("reference_pose_score", -1.0) if item.get("reference_pose_score") is not None else -1.0,
            normalize_docking_score(item.get("docking_score")),
        ),
    )
    return {
        "status": "pose_selected",
        "pose_count": len(pose_records),
        "selected_pose_rank": selected.get("pose_rank"),
        "selected_pose_path": selected.get("pose_path"),
        "docking_score": selected.get("docking_score"),
        "orientation_score": selected.get("orientation_score", 0.0),
        "reference_pose_score": selected.get("reference_pose_score"),
        "sg_distance": selected.get("sg_distance"),
        "approach_angle_degrees": selected.get("approach_angle_degrees"),
        "pose_evaluations": pose_evaluations,
        "mapping_status": reactive_geometry and reactive_geometry.get("mapping_status"),
        "attack_atom_serial": attack_serial,
        "reference_atom_serial": reference_serial,
        "attack_mapping_distance": reactive_geometry and reactive_geometry.get("attack_mapping_distance"),
        "reference_mapping_distance": reactive_geometry and reactive_geometry.get("reference_mapping_distance"),
    }


def dock_single(smiles: str, receptor_pdbqt: str,
                center: tuple, box_size: tuple,
                exhaustiveness: int = 32, gpu_id: int = 0,
                random_seed: int = 0,
                num_modes: int = 1) -> Optional[float]:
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
                    "--num_modes", str(max(1, int(num_modes))),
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
                v.dock(exhaustiveness=exhaustiveness, n_poses=max(1, int(num_modes)))
                energies = v.energies()
                if energies is not None and len(energies) > 0:
                    valid_scores = [float(energy[0]) for energy in energies if float(energy[0]) >= DOCK_SCORE_FLOOR]
                    if valid_scores:
                        return min(valid_scores)
                return None

            if os.path.exists(output_pdbqt):
                pose_records = materialize_pose_records(
                    output_pdbqt,
                    os.path.join(tmpdir, "poses"),
                    score_floor=DOCK_SCORE_FLOOR,
                )
                valid_records = [record for record in pose_records if record.get("docking_score") is not None]
                if valid_records:
                    return min(record["docking_score"] for record in valid_records)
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


def dock_prepared_ligand(
    ligand_pdbqt: str,
    receptor_pdbqt: str,
    center: tuple,
    box_size: tuple,
    *,
    exhaustiveness: int = 32,
    random_seed: int = 0,
    num_modes: int = 1,
    output_path: str,
) -> dict:
    """
    Dock a prepared ligand PDBQT and return the parsed pose panel.
    """
    output_dir = os.path.dirname(output_path) or "."
    pose_dir = os.path.join(output_dir, "poses")
    result = {
        "status": "dock_failed",
        "engine": "unavailable",
        "pose_bundle_path": output_path,
        "pose_records": [],
        "returncode": None,
    }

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
                "--num_modes", str(max(1, int(num_modes))),
                "--out", output_path,
            ]
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            result["engine"] = "unidock"
            result["returncode"] = completed.returncode
        else:
            from vina import Vina

            try:
                vina = Vina(sf_name="vina", seed=int(random_seed))
            except TypeError:
                vina = Vina(sf_name="vina")
            vina.set_receptor(receptor_pdbqt)
            vina.set_ligand_from_file(ligand_pdbqt)
            vina.compute_vina_maps(center=list(center), box_size=list(box_size))
            vina.dock(exhaustiveness=exhaustiveness, n_poses=max(1, int(num_modes)))
            if hasattr(vina, "write_poses"):
                vina.write_poses(output_path, n_poses=max(1, int(num_modes)), overwrite=True)
            elif hasattr(vina, "write_pose"):
                vina.write_pose(output_path, overwrite=True)
            result["engine"] = "vina"

        if os.path.exists(output_path):
            pose_records = materialize_pose_records(output_path, pose_dir, score_floor=DOCK_SCORE_FLOOR)
            result["pose_records"] = pose_records
            if any(record.get("docking_score") is not None for record in pose_records):
                result["status"] = "redocked"
    except Exception as exc:
        result["error"] = str(exc)
    return result


def batch_dock(smiles_list: list, receptor_pdbqt: str,
               center: tuple, box_size: tuple,
               exhaustiveness: int = 32, gpu_id: int = 0,
               random_seed: int = 0,
               num_modes: int = 1) -> list:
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
                    "--num_modes", str(max(1, int(num_modes))),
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
                    pose_records = materialize_pose_records(
                        out_path,
                        os.path.join(output_dir, f"mol_{i:06d}_poses"),
                        score_floor=DOCK_SCORE_FLOOR,
                    )
                    valid_records = [record for record in pose_records if record.get("docking_score") is not None]
                    if valid_records:
                        score_map[i] = min(record["docking_score"] for record in valid_records)

            scores = [score_map.get(i, None) for i in range(len(smiles_list))]
    else:
        for i, smi in enumerate(smiles_list):
            scores.append(dock_single(smi, receptor_pdbqt, center, box_size,
                                      exhaustiveness, gpu_id,
                                      random_seed=random_seed + i,
                                      num_modes=num_modes))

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
                            smiles: str = None,
                            *,
                            scoring_version: str = SCORING_VERSION_LEGACY,
                            orientation_score: float | None = None,
                            reference_pose_score: float | None = None,
                            orientation_weight: float = W_ORIENTATION,
                            reference_pose_weight: float = W_REFERENCE_POSE) -> float:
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
    norm_dock = normalize_docking_score(docking_score)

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
    components = [
        (W_DOCKING, norm_dock),
        (W_QED, norm_qed),
        (W_SA, norm_sa),
        (W_TOX, norm_tox),
        (W_WARHEAD, norm_warhead),
    ]
    if scoring_version == SCORING_VERSION_POSE_AWARE:
        components.append((orientation_weight, max(0.01, orientation_score or 0.0)))
        if reference_pose_score is not None and reference_pose_weight > 0:
            components.append((reference_pose_weight, max(0.01, reference_pose_score)))

    total_weight = sum(weight for weight, _ in components)
    log_score = sum(weight * math.log(value) for weight, value in components)

    composite = math.exp(log_score / total_weight)

    return composite


def _resolve_reference_context(
    *,
    reference_context: dict | None = None,
    receptor_structure_path: str | None = None,
    reference_structure_path: str | None = None,
    reference_ligand_resname: str | None = None,
) -> dict | None:
    if reference_context is not None:
        return reference_context
    if not reference_ligand_resname:
        return None
    structure_path = reference_structure_path or receptor_structure_path
    if not structure_path:
        return None
    try:
        return load_reference_ligand_context(structure_path, residue_name=reference_ligand_resname)
    except Exception:
        return None


def score_molecule(smiles: str, receptor_pdbqt: str,
                   center: tuple, box_size: tuple,
                   exhaustiveness: int = 32,
                   gpu_id: int = 0,
                   random_seed: int = 0,
                   *,
                   num_modes: int = 1,
                   scoring_version: str = SCORING_VERSION_LEGACY,
                   reactive_site: dict | None = None,
                   receptor_structure_path: str | None = None,
                   reference_structure_path: str | None = None,
                   reference_ligand_resname: str | None = None,
                   reference_context: dict | None = None,
                   orientation_params: dict | None = None,
                   reference_pose_params: dict | None = None,
                   orientation_weight: float = W_ORIENTATION,
                   reference_pose_weight: float = W_REFERENCE_POSE) -> Optional[dict]:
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

    effective_num_modes = max(1, int(num_modes))
    pose_panel = {
        "selected_pose_rank": None,
        "pose_count": 0,
        "orientation_score": 0.0,
        "reference_pose_score": None,
        "sg_distance": None,
        "approach_angle_degrees": None,
        "mapping_status": None,
        "attack_atom_serial": None,
        "reference_atom_serial": None,
        "attack_mapping_distance": None,
        "reference_mapping_distance": None,
    }

    if scoring_version == SCORING_VERSION_POSE_AWARE or effective_num_modes > 1:
        reference_context = _resolve_reference_context(
            reference_context=reference_context,
            receptor_structure_path=receptor_structure_path,
            reference_structure_path=reference_structure_path,
            reference_ligand_resname=reference_ligand_resname,
        )
        docking_score = None
        with tempfile.TemporaryDirectory() as tmpdir:
            ligand_path = os.path.join(tmpdir, "ligand.pdbqt")
            prepared = prepare_ligand_for_docking(smiles, ligand_path, random_seed=random_seed)
            if prepared is not None:
                docked = dock_prepared_ligand(
                    prepared["ligand_input_path"],
                    receptor_pdbqt,
                    center,
                    box_size,
                    exhaustiveness=exhaustiveness,
                    random_seed=random_seed,
                    num_modes=effective_num_modes,
                    output_path=os.path.join(tmpdir, "docked_poses.pdbqt"),
                )
                pose_panel = evaluate_pose_panel(
                    pose_records=docked.get("pose_records", []),
                    receptor_pdbqt=receptor_pdbqt,
                    receptor_structure_path=receptor_structure_path,
                    reactive_geometry=prepared.get("reactive_geometry"),
                    reactive_site=reactive_site,
                    reference_context=reference_context,
                    scoring_version=scoring_version,
                    orientation_params=orientation_params,
                    reference_pose_params=reference_pose_params,
                    orientation_weight=orientation_weight,
                    reference_pose_weight=reference_pose_weight,
                )
                docking_score = pose_panel.get("docking_score")
    else:
        docking_score = dock_single(
            smiles,
            receptor_pdbqt,
            center,
            box_size,
            exhaustiveness,
            gpu_id,
            random_seed=random_seed,
            num_modes=effective_num_modes,
        )

    # Toxicity
    herg_tox = predict_herg_toxicity(smiles)

    # Warhead reactivity
    warhead_score = compute_warhead_score(
        smiles, props["has_warhead"], props["warhead_type"])

    # Composite score (geometric mean)
    composite = compute_composite_score(
        docking_score, props["qed"], props["sa_score"],
        props["lipinski_violations"], herg_tox, props["mw"],
        props["has_warhead"], props["warhead_type"], smiles,
        scoring_version=scoring_version,
        orientation_score=pose_panel.get("orientation_score"),
        reference_pose_score=pose_panel.get("reference_pose_score"),
        orientation_weight=orientation_weight,
        reference_pose_weight=reference_pose_weight,
    )

    return {
        **props,
        "smiles": smiles,
        "docking_score": docking_score,
        "herg_toxicity": herg_tox,
        "warhead_score": warhead_score,
        "composite_score": composite,
        "selected_pose_rank": pose_panel.get("selected_pose_rank"),
        "pose_count": pose_panel.get("pose_count"),
        "orientation_score": pose_panel.get("orientation_score"),
        "reference_pose_score": pose_panel.get("reference_pose_score"),
        "sg_distance": pose_panel.get("sg_distance"),
        "approach_angle_degrees": pose_panel.get("approach_angle_degrees"),
        "mapping_status": pose_panel.get("mapping_status"),
        "attack_atom_serial": pose_panel.get("attack_atom_serial"),
        "reference_atom_serial": pose_panel.get("reference_atom_serial"),
        "attack_mapping_distance": pose_panel.get("attack_mapping_distance"),
        "reference_mapping_distance": pose_panel.get("reference_mapping_distance"),
    }


def score_batch(smiles_list: list, receptor_pdbqt: str,
                center: tuple, box_size: tuple,
                exhaustiveness: int = 32, gpu_id: int = 0,
                random_seed: int = 0,
                *,
                num_modes: int = 1,
                scoring_version: str = SCORING_VERSION_LEGACY,
                reactive_site: dict | None = None,
                receptor_structure_path: str | None = None,
                reference_structure_path: str | None = None,
                reference_ligand_resname: str | None = None,
                reference_context: dict | None = None,
                orientation_params: dict | None = None,
                reference_pose_params: dict | None = None,
                orientation_weight: float = W_ORIENTATION,
                reference_pose_weight: float = W_REFERENCE_POSE) -> list:
    """
    Score a batch of molecules efficiently.
    Pre-filters before docking to save GPU time.
    Returns list of result dicts (None for invalid SMILES).
    """
    effective_num_modes = max(1, int(num_modes))
    # Pose-aware mode requires per-molecule docking -> pose panel -> reranking,
    # so we fall back to sequential score_molecule() calls.  The worker's
    # run_one_cycle() already handles batch docking separately; this path is
    # only hit by callers that use score_batch() directly (e.g. follow-up
    # selectivity screening).  Batch GPU docking + post-hoc panel evaluation
    # can be added here as a future optimisation.
    if scoring_version == SCORING_VERSION_POSE_AWARE or effective_num_modes > 1:
        return [
            score_molecule(
                smi,
                receptor_pdbqt,
                center,
                box_size,
                exhaustiveness=exhaustiveness,
                gpu_id=gpu_id,
                random_seed=random_seed + idx,
                num_modes=effective_num_modes,
                scoring_version=scoring_version,
                reactive_site=reactive_site,
                receptor_structure_path=receptor_structure_path,
                reference_structure_path=reference_structure_path,
                reference_ligand_resname=reference_ligand_resname,
                reference_context=reference_context,
                orientation_params=orientation_params,
                reference_pose_params=reference_pose_params,
                orientation_weight=orientation_weight,
                reference_pose_weight=reference_pose_weight,
            )
            for idx, smi in enumerate(smiles_list)
        ]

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
                                    random_seed=random_seed,
                                    num_modes=effective_num_modes)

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
