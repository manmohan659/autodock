"""
One-time data preparation for autonomous drug discovery.
Downloads protein structures, prepares receptor, builds fragment library.

THIS FILE IS IMMUTABLE. Do not modify during experiments.

Usage:
    python prepare.py                          # Full prep with default target
    python prepare.py --config configs/kras_g12c.yaml  # Specify target
    python prepare.py --fragments-only         # Only rebuild fragment library
"""

import os
import sys
import json
import time
import math
import pickle
import argparse
import tempfile
from pathlib import Path

from typing import Optional

import yaml
import requests

from provenance import collect_engine_versions, git_sha, scoring_code_hash, sha256_file

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE_DIR = os.path.join(PROJECT_ROOT, "data")
RECEPTOR_DIR = os.path.join(CACHE_DIR, "receptor")
FRAGMENT_DIR = os.path.join(CACHE_DIR, "fragments")
ADMET_DIR = os.path.join(CACHE_DIR, "admet_models")

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "kras_g12c.yaml")

# Fragment library parameters
FRAGMENT_MAX_MW = 300.0
FRAGMENT_MIN_QED = 0.3
FRAGMENT_MAX_ROTATABLE = 5
NUM_SEED_FRAGMENTS = 5000  # Number of fragments to keep

# Binding site constants (exported for use by worker.py)
BINDING_CENTER = None      # Set by load_config()
BINDING_BOX_SIZE = None    # Set by load_config()
RECEPTOR_PDBQT_PATH = None # Set by load_config()
TIME_BUDGET_SECONDS = 300
POPULATION_REPORT_SIZE = 50

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_config = None

def load_config(config_path: str = None) -> dict:
    """Load target configuration from YAML file."""
    global _config, BINDING_CENTER, BINDING_BOX_SIZE, RECEPTOR_PDBQT_PATH, TIME_BUDGET_SECONDS
    if config_path is None:
        config_path = DEFAULT_CONFIG
    with open(config_path) as f:
        _config = yaml.safe_load(f)

    bs = _config["binding_site"]
    BINDING_CENTER = (bs["center_x"], bs["center_y"], bs["center_z"])
    BINDING_BOX_SIZE = (bs["size_x"], bs["size_y"], bs["size_z"])
    RECEPTOR_PDBQT_PATH = os.path.join(RECEPTOR_DIR,
                                        f"{_config['target']['pdb_id'].lower()}.pdbqt")
    TIME_BUDGET_SECONDS = _config.get("search", {}).get("time_budget_seconds", 300)
    return _config


def get_config() -> dict:
    """Get loaded config, loading default if needed."""
    global _config
    if _config is None:
        load_config()
    return _config


# ---------------------------------------------------------------------------
# PDB Download and Receptor Preparation
# ---------------------------------------------------------------------------

def download_pdb(pdb_id: str) -> str:
    """Download PDB file from RCSB. Returns path to downloaded file."""
    os.makedirs(RECEPTOR_DIR, exist_ok=True)
    pdb_path = os.path.join(RECEPTOR_DIR, f"{pdb_id.lower()}.pdb")

    if os.path.exists(pdb_path):
        print(f"PDB: {pdb_id} already downloaded at {pdb_path}")
        return pdb_path

    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    print(f"PDB: downloading {pdb_id} from RCSB...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with open(pdb_path, "w") as f:
        f.write(response.text)
    print(f"PDB: saved to {pdb_path}")
    return pdb_path


def prepare_receptor(pdb_path: str, chain: str = "A") -> str:
    """
    Prepare receptor for docking:
    1. Extract protein chain
    2. Remove waters and ligands
    3. Add hydrogens
    4. Convert to PDBQT format

    Returns path to PDBQT file.
    """
    from Bio.PDB import PDBParser, PDBIO, Select

    pdb_id = Path(pdb_path).stem
    pdbqt_path = os.path.join(RECEPTOR_DIR, f"{pdb_id}.pdbqt")
    clean_pdb_path = os.path.join(RECEPTOR_DIR, f"{pdb_id}_clean.pdb")

    if os.path.exists(pdbqt_path):
        try:
            _validate_receptor_pdbqt(pdbqt_path)
            print(f"Receptor: PDBQT already prepared at {pdbqt_path}")
            return pdbqt_path
        except Exception as exc:
            print(f"Receptor: existing PDBQT failed validation ({exc}), rebuilding...")

    print(f"Receptor: preparing {pdb_id} chain {chain}...")

    # Parse PDB and extract protein-only atoms from specified chain
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_path)

    class ProteinSelect(Select):
        """Select only protein atoms from specified chain, no waters/ligands."""
        def accept_chain(self, c):
            return c.get_id() == chain
        def accept_residue(self, residue):
            hetflag = residue.get_id()[0]
            return hetflag == " "  # Only standard amino acids

    io = PDBIO()
    io.set_structure(structure)
    io.save(clean_pdb_path, ProteinSelect())
    print(f"Receptor: extracted chain {chain} protein atoms -> {clean_pdb_path}")

    # Convert to PDBQT using meeko or obabel
    try:
        _pdb_to_pdbqt_meeko(clean_pdb_path, pdbqt_path)
    except Exception as e:
        print(f"Receptor: meeko failed ({e}), trying obabel...")
        try:
            _pdb_to_pdbqt_obabel(clean_pdb_path, pdbqt_path)
        except Exception as obabel_exc:
            print(f"Receptor: obabel failed ({obabel_exc}), using internal fallback...")
            _simple_pdb_to_pdbqt(clean_pdb_path, pdbqt_path)

    _validate_receptor_pdbqt(pdbqt_path)

    print(f"Receptor: PDBQT ready at {pdbqt_path}")
    return pdbqt_path


def _pdb_to_pdbqt_meeko(pdb_path: str, pdbqt_path: str):
    """Convert receptor PDB to PDBQT using meeko/ADFR tools."""
    import subprocess
    import shutil

    # Try ADFR Suite's prepare_receptor
    prepare_receptor_bin = shutil.which("prepare_receptor")
    if prepare_receptor_bin:
        cmd = [prepare_receptor_bin, "-r", pdb_path, "-o", pdbqt_path, "-A", "hydrogens"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode == 0 and os.path.exists(pdbqt_path):
            return
        raise RuntimeError(f"prepare_receptor failed: {result.stderr}")

    raise RuntimeError("prepare_receptor binary not found")


def _pdb_to_pdbqt_obabel(pdb_path: str, pdbqt_path: str):
    """Convert PDB to PDBQT using Open Babel."""
    import subprocess
    import shutil

    obabel = shutil.which("obabel")
    if obabel is None:
        raise RuntimeError("Neither meeko/ADFR nor obabel found. Install one.")

    cmd = [obabel, pdb_path, "-O", pdbqt_path, "-xr", "-h"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"obabel failed: {result.stderr}")


def _simple_pdb_to_pdbqt(pdb_path: str, pdbqt_path: str):
    """
    Minimal PDB to PDBQT conversion.
    Adds basic Gasteiger charges and atom types for Vina.
    This is a fallback when no external tools are available.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    source_atoms = _load_pdb_atom_records(pdb_path)

    # Read PDB with RDKit
    mol = Chem.MolFromPDBFile(pdb_path, removeHs=False, sanitize=False)
    if mol is None:
        raise RuntimeError(f"RDKit could not parse {pdb_path}")
    if mol.GetNumAtoms() != len(source_atoms):
        raise RuntimeError(
            f"Fallback parser lost atom mapping for {pdb_path} "
            f"({mol.GetNumAtoms()} RDKit atoms vs {len(source_atoms)} PDB atoms). "
            "Install prepare_receptor or obabel for receptor preparation."
        )

    # Add hydrogens
    mol = Chem.AddHs(mol, addCoords=True)

    # Compute Gasteiger charges
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    # Write as PDBQT (simplified format)
    # Map common elements to AutoDock atom types
    ad_type_map = {
        "C": "C", "N": "N", "O": "OA", "S": "SA",
        "H": "HD", "F": "F", "Cl": "Cl", "Br": "Br",
        "P": "P", "I": "I", "Zn": "Zn", "Fe": "Fe",
    }

    lines = []
    lines.append("REMARK  Prepared by autodock prepare.py")
    conf = mol.GetConformer()
    hydrogen_counts = {}
    for i, atom in enumerate(mol.GetAtoms()):
        pos = conf.GetAtomPosition(i)
        elem = atom.GetSymbol()
        ad_type = ad_type_map.get(elem, elem)
        try:
            charge = float(atom.GetDoubleProp("_GasteigerCharge"))
            if math.isnan(charge):
                charge = 0.0
        except Exception:
            charge = 0.0

        record = _fallback_atom_metadata(atom, i, source_atoms, hydrogen_counts)
        line = (f"ATOM  {i+1:5d} {record['name']:<4s} {record['resname']:>3s} {record['chain'][:1] or 'A'}{record['resseq']:4d}    "
                f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}"
                f"  1.00  0.00    {charge:+6.3f} {ad_type:<2s}")
        lines.append(line)
    lines.append("END")

    with open(pdbqt_path, "w") as f:
        f.write("\n".join(lines))


def _load_pdb_atom_records(pdb_path: str) -> list[dict]:
    atoms = []
    with open(pdb_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            atoms.append(
                {
                    "serial": int(line[6:11].strip()),
                    "name": line[12:16].strip(),
                    "resname": line[17:20].strip(),
                    "chain": line[21].strip() or "A",
                    "resseq": int(line[22:26].strip()),
                }
            )
    if not atoms:
        raise RuntimeError(f"No atom records found in {pdb_path}")
    return atoms


def _fallback_atom_metadata(atom, atom_index: int, source_atoms: list[dict], hydrogen_counts: dict) -> dict:
    if atom_index < len(source_atoms):
        return source_atoms[atom_index]

    if atom.GetSymbol() != "H":
        raise RuntimeError(f"Unexpected non-hydrogen atom inserted at index {atom_index} during fallback conversion.")

    neighbors = [nbr for nbr in atom.GetNeighbors() if nbr.GetIdx() < len(source_atoms)]
    if not neighbors:
        raise RuntimeError(f"Could not map fallback hydrogen {atom_index} to a source residue.")

    anchor = source_atoms[neighbors[0].GetIdx()]
    key = (anchor["chain"], anchor["resseq"], anchor["resname"], anchor["name"])
    hydrogen_counts[key] = hydrogen_counts.get(key, 0) + 1
    suffix = hydrogen_counts[key]
    anchor_name = anchor["name"].strip() or "X"
    hydrogen_name = f"H{anchor_name[:2]}{suffix}"[:4]
    return {
        "serial": atom_index + 1,
        "name": hydrogen_name,
        "resname": anchor["resname"],
        "chain": anchor["chain"],
        "resseq": anchor["resseq"],
    }


def _iter_pdbqt_atoms(pdbqt_path: str):
    with open(pdbqt_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                yield {
                    "name": line[12:16].strip(),
                    "resname": line[17:20].strip(),
                    "chain": line[21].strip(),
                    "resseq": int(line[22:26].strip()),
                }
            except Exception:
                parts = line.split()
                if len(parts) < 6:
                    continue
                yield {
                    "name": parts[2],
                    "resname": parts[3],
                    "chain": parts[4] if len(parts[4]) == 1 else "",
                    "resseq": int(parts[5]) if parts[5].lstrip("-").isdigit() else 0,
                }


def _validate_receptor_pdbqt(pdbqt_path: str) -> None:
    residue_ids = set()
    atom_count = 0
    for atom in _iter_pdbqt_atoms(pdbqt_path):
        atom_count += 1
        residue_ids.add((atom["resname"], atom["chain"], atom["resseq"]))

    if atom_count == 0:
        raise RuntimeError(f"Prepared receptor has no ATOM records: {pdbqt_path}")
    if atom_count >= 100 and len(residue_ids) < 10:
        raise RuntimeError(
            f"Prepared receptor appears to have collapsed residue metadata "
            f"({len(residue_ids)} unique residues across {atom_count} atoms)."
        )


# ---------------------------------------------------------------------------
# Extract reference ligand
# ---------------------------------------------------------------------------

def extract_reference_ligand(pdb_path: str, pdb_id: str) -> Optional[str]:
    """Extract co-crystallized ligand SMILES from PDB for validation."""
    try:
        from Bio.PDB import PDBParser

        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(pdb_id, pdb_path)

        # Find HETATM residues (ligands)
        ligands = []
        for model in structure:
            for chain in model:
                for residue in chain:
                    hetflag = residue.get_id()[0]
                    if hetflag.startswith("H_"):
                        resname = residue.get_resname().strip()
                        if resname not in ("HOH", "WAT"):
                            ligands.append(resname)

        if ligands:
            ref_path = os.path.join(RECEPTOR_DIR, f"{pdb_id}_ligands.json")
            with open(ref_path, "w") as f:
                json.dump({"ligands_found": ligands}, f, indent=2)
            print(f"Receptor: found ligands: {ligands}")
            return ref_path
    except Exception as e:
        print(f"Receptor: could not extract ligand: {e}")
    return None


# ---------------------------------------------------------------------------
# Fragment Library
# ---------------------------------------------------------------------------

def build_fragment_library() -> str:
    """
    Build a fragment library for GA initialization.
    Sources:
    1. Drug-like fragments generated from simple SMILES patterns
    2. Known drug scaffolds from a curated set

    Returns path to saved fragment library.
    """
    os.makedirs(FRAGMENT_DIR, exist_ok=True)
    frag_path = os.path.join(FRAGMENT_DIR, "fragments.pkl")

    if os.path.exists(frag_path):
        with open(frag_path, "rb") as f:
            frags = pickle.load(f)
        print(f"Fragments: {len(frags)} fragments already built at {frag_path}")
        return frag_path

    print("Fragments: building fragment library...")

    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED

    import selfies as sf

    # Curated drug-like fragment SMILES
    # These cover common pharmacophores found in kinase inhibitors and KRAS binders
    seed_smiles = [
        # Aromatic rings
        "c1ccccc1", "c1ccncc1", "c1ccoc1", "c1ccsc1", "c1cnc2ccccc2n1",
        "c1ccc2[nH]ccc2c1", "c1ccc2ncccc2c1", "c1ccc2c(c1)ccn2",
        # Halogenated aromatics
        "c1cc(F)ccc1", "c1cc(Cl)ccc1", "c1cc(F)c(F)cc1", "c1cc(F)cc(F)c1",
        "c1cc(Cl)cc(F)c1",
        # Heterocycles (common in KRAS binders)
        "c1cnc(N)nc1", "c1cc(=O)[nH]c(=O)[nH]1", "c1ncc(N)cn1",
        "c1cnc2[nH]cnc2c1", "c1nnc(N)s1", "c1noc(N)c1",
        "C1CCNCC1", "C1CCNC1", "C1CCOCC1", "C1CCOC1",
        "C1CN2CCN1CC2", "C1CNCCN1", "c1nc(N)nc(N)n1",
        # Amides and ureas (common linkers)
        "CC(=O)N", "NC(=O)N", "CC(=O)NC", "CNC(=O)NC",
        # Sulfonamides
        "CS(=O)(=O)N", "NS(=O)(=O)c1ccccc1",
        # Functional groups
        "CC(=O)O", "CC#N", "CCO", "CCOC", "CCN", "CCNC",
        "C=CC(=O)N",  # Acrylamide (warhead for covalent KRAS binders like sotorasib)
        # Bicyclic systems
        "C1CC2CCCCC2C1", "c1ccc2ccccc2c1", "c1ccc2c(c1)CCCC2",
        "c1ccc2c(c1)CCC2", "c1ccc2[nH]c3ccccc3c2c1",
        # KRAS-relevant scaffolds (from sotorasib/adagrasib SAR studies)
        "C1CCN(CC1)C(=O)",         # piperazine amide (common linker)
        "c1ccc2c(c1)cccc2Cl",      # chloronaphthalene (adagrasib core)
        "c1cc(F)c2nc(=O)ncc2c1",   # fluoropyrimidone (sotorasib core)
        "c1c(C)ccnc1C(C)C",        # isopropylmethylpyridine (sotorasib)
        "c1c(O)cccc1F",            # 2-fluorophenol (sotorasib)
        # Covalent warheads for KRAS G12C (react with Cys12 via Michael addition)
        # Source: Ostrem et al., Nature 2013; Canon et al., Nature 2019
        # Source: Covalent fragment mapping of KRas G12C, Eur J Med Chem 2023
        "C=CC(=O)N",              # Acrylamide (sotorasib warhead)
        "C=CC(=O)NC",             # N-methyl acrylamide
        "C=C(F)C(=O)N",           # Fluoroacrylamide (adagrasib warhead)
        "C=C(F)C(=O)NC",          # N-methyl fluoroacrylamide
        "C=CS(=O)(=O)N",          # Vinyl sulfonamide
        "C#CC(=O)N",              # Propiolamide
        "ClCC(=O)N",              # Chloroacetamide
        "C=CC(=O)N1CCNCC1",       # Acrylamide-piperazine (sotorasib-like)
        "C=C(F)C(=O)N1CCNCC1",    # Fluoroacrylamide-piperazine (adagrasib-like)
    ]

    # Generate variations by combining fragments
    combo_smiles = []
    linkers = ["C", "CC", "CCC", "NC", "NCC", "OC", "OCC", "C(=O)N", "C(=O)NC"]

    for i, frag1 in enumerate(seed_smiles[:20]):
        for linker in linkers[:5]:
            for frag2 in seed_smiles[20:35]:
                combo = frag1 + linker + frag2
                mol = Chem.MolFromSmiles(combo)
                if mol is not None:
                    canonical = Chem.MolToSmiles(mol)
                    combo_smiles.append(canonical)

    all_smiles = list(set(seed_smiles + combo_smiles))
    print(f"Fragments: generated {len(all_smiles)} candidate fragments")

    # Filter for drug-likeness
    valid_fragments = []
    for smi in all_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        mw = Descriptors.MolWt(mol)
        if mw > FRAGMENT_MAX_MW or mw < 50:
            continue

        try:
            qed_score = QED.qed(mol)
        except Exception:
            continue

        rot = Descriptors.NumRotatableBonds(mol)
        if rot > FRAGMENT_MAX_ROTATABLE:
            continue

        # Convert to SELFIES
        try:
            selfies_str = sf.encoder(smi)
            if selfies_str is None:
                continue
            # Verify roundtrip
            decoded = sf.decoder(selfies_str)
            if decoded is None:
                continue
        except Exception:
            continue

        valid_fragments.append({
            "smiles": smi,
            "selfies": selfies_str,
            "mw": mw,
            "qed": qed_score,
        })

    # Sort by QED and take top N
    valid_fragments.sort(key=lambda x: x["qed"], reverse=True)
    valid_fragments = valid_fragments[:NUM_SEED_FRAGMENTS]

    # Save as list of SELFIES strings
    selfies_list = [f["selfies"] for f in valid_fragments]

    with open(frag_path, "wb") as f:
        pickle.dump(selfies_list, f)

    # Also save metadata
    meta_path = os.path.join(FRAGMENT_DIR, "fragments_meta.json")
    with open(meta_path, "w") as f:
        json.dump({
            "num_fragments": len(selfies_list),
            "source": "curated seed + combinatorial expansion",
            "filters": {
                "max_mw": FRAGMENT_MAX_MW,
                "min_qed": FRAGMENT_MIN_QED,
                "max_rotatable": FRAGMENT_MAX_ROTATABLE,
            },
            "examples": [{"smiles": v["smiles"], "selfies": v["selfies"],
                          "mw": round(v["mw"], 1), "qed": round(v["qed"], 3)}
                         for v in valid_fragments[:10]],
        }, f, indent=2)

    print(f"Fragments: saved {len(selfies_list)} fragments to {frag_path}")
    return frag_path


# ---------------------------------------------------------------------------
# Reference scoring (benchmark known drugs)
# ---------------------------------------------------------------------------

def score_known_drugs(config: dict, receptor_pdbqt: str) -> str:
    """
    Score known drugs through the full pipeline to establish baselines.
    Returns path to reference scores JSON.
    """
    from score import score_molecule

    ref_path = os.path.join(RECEPTOR_DIR, "reference_scores.json")

    known = config.get("known_drugs", {})
    if not known:
        print("Reference: no known drugs configured, skipping")
        return ref_path

    config_path = config.get("_config_path")
    current_config_hash = sha256_file(config_path)
    current_receptor_hash = sha256_file(receptor_pdbqt)
    current_scoring_hash = scoring_code_hash()

    if os.path.exists(ref_path):
        try:
            existing = json.loads(Path(ref_path).read_text(encoding="utf-8"))
            if (
                existing.get("metadata", {}).get("config_hash") == current_config_hash
                and existing.get("metadata", {}).get("receptor_hash") == current_receptor_hash
                and existing.get("metadata", {}).get("scoring_code_hash") == current_scoring_hash
            ):
                print(f"Reference: scores already computed at {ref_path}")
                return ref_path
        except Exception:
            pass

    bs = config["binding_site"]
    center = (bs["center_x"], bs["center_y"], bs["center_z"])
    box_size = (bs["size_x"], bs["size_y"], bs["size_z"])
    exhaustiveness = config.get("docking", {}).get("exhaustiveness", 32)
    num_modes = int(config.get("docking", {}).get("num_modes", 1))
    scoring_cfg = config.get("scoring", {})
    orientation_cfg = scoring_cfg.get("orientation") or {}
    reference_pose_cfg = scoring_cfg.get("reference_pose") or {}
    target_cfg = config.get("target", {})
    pdb_id = target_cfg["pdb_id"].lower()
    receptor_structure_path = os.path.join(RECEPTOR_DIR, f"{pdb_id}_clean.pdb")
    if not os.path.exists(receptor_structure_path):
        receptor_structure_path = os.path.join(RECEPTOR_DIR, f"{pdb_id}.pdb")
    if not os.path.exists(receptor_structure_path):
        receptor_structure_path = None

    results = {}
    for name, smiles in known.items():
        print(f"Reference: scoring {name}...")
        result = score_molecule(
            smiles,
            receptor_pdbqt,
            center,
            box_size,
            exhaustiveness,
            random_seed=0,
            num_modes=num_modes,
            scoring_version=scoring_cfg.get("version", "legacy_v1"),
            reactive_site=target_cfg.get("reactive_site"),
            receptor_structure_path=receptor_structure_path,
            reference_ligand_resname=target_cfg.get("reference_ligand_resname"),
            orientation_params=orientation_cfg,
            reference_pose_params=reference_pose_cfg,
            orientation_weight=float(orientation_cfg.get("weight", 2.5)),
            reference_pose_weight=float(reference_pose_cfg.get("weight", 0.5)),
        )
        if result is not None:
            results[name] = result
            print(f"  composite_score: {result['composite_score']:.4f}")
            print(f"  docking_score:   {result.get('docking_score', 'N/A')}")
            print(f"  qed:             {result['qed']:.4f}")
            print(f"  sa_score:        {result['sa_score']:.2f}")
        else:
            print(f"  FAILED to score {name}")

    payload = {
        "metadata": {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": git_sha(PROJECT_ROOT),
            "config_path": config_path,
            "config_hash": current_config_hash,
            "scoring_code_hash": current_scoring_hash,
            "receptor_path": receptor_pdbqt,
            "receptor_hash": current_receptor_hash,
            "engine_versions": collect_engine_versions(),
            "seed": 0,
            "notes": "Reference scores are generated by the same internal scoring pipeline and must be treated as benchmark manifests, not hard-coded literals.",
        },
        "scores": results,
    }

    with open(ref_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"Reference: saved to {ref_path}")
    return ref_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare data for autonomous drug discovery")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG,
                        help="Path to target config YAML")
    parser.add_argument("--fragments-only", action="store_true",
                        help="Only rebuild fragment library")
    parser.add_argument("--skip-reference", action="store_true",
                        help="Skip scoring known drugs (no GPU needed)")
    args = parser.parse_args()

    print(f"AutoDock Prepare")
    print(f"Config: {args.config}")
    print()

    # Load configuration
    config = load_config(args.config)
    config["_config_path"] = os.path.abspath(args.config)
    target = config["target"]
    print(f"Target: {target['name']} (PDB: {target['pdb_id']})")
    print(f"Description: {target['description']}")
    print()

    if args.fragments_only:
        build_fragment_library()
        print("\nDone! Fragment library rebuilt.")
        return

    # Step 1: Download PDB
    pdb_path = download_pdb(target["pdb_id"])
    print()

    # Step 2: Prepare receptor
    chain = target.get("chain", "A")
    receptor_pdbqt = prepare_receptor(pdb_path, chain)
    print()

    # Step 3: Extract reference ligand
    extract_reference_ligand(pdb_path, target["pdb_id"])
    print()

    # Step 4: Build fragment library
    build_fragment_library()
    print()

    # Step 5: Score known drugs (requires docking = GPU)
    if not args.skip_reference:
        print("Reference: scoring known drugs (requires docking engine)...")
        try:
            score_known_drugs(config, receptor_pdbqt)
        except Exception as e:
            print(f"Reference: skipped ({e}). Run again with GPU to compute baselines.")
    else:
        print("Reference: skipped (--skip-reference)")
    print()

    print("Done! Ready to search.")
    print(f"  Receptor: {receptor_pdbqt}")
    print(f"  Fragments: {os.path.join(FRAGMENT_DIR, 'fragments.pkl')}")
    print(f"  Config: {args.config}")
    print()
    print("Next steps:")
    print("  python run.py --gpus 0          # Single GPU search")
    print("  python run.py --gpus 0,1,2,3    # Multi-GPU search")


if __name__ == "__main__":
    main()
