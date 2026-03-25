"""
Shared pose parsing and geometry helpers for runtime scoring and follow-up analysis.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Callable


def _parse_float(raw: str) -> float:
    return float(raw.strip())


def _parse_pdbqt_score(path: str | os.PathLike, *, score_floor: float | None = None) -> float | None:
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.startswith("REMARK VINA RESULT:"):
                continue
            parts = line.split()
            score = float(parts[3])
            if score_floor is not None and score < score_floor:
                return None
            return score
    except Exception:
        return None
    return None


def parse_pdbqt_atoms(path: str | os.PathLike) -> list[dict]:
    atoms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            atom = {
                "serial": int(line[6:11].strip()),
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21].strip(),
                "resseq": int(line[22:26].strip()),
                "x": _parse_float(line[30:38]),
                "y": _parse_float(line[38:46]),
                "z": _parse_float(line[46:54]),
                "raw_line": line,
            }
        except Exception:
            parts = line.split()
            if len(parts) < 9:
                continue
            atom = {
                "serial": int(parts[1]),
                "name": parts[2],
                "resname": parts[3],
                "chain": parts[4] if len(parts[4]) == 1 else "",
                "resseq": int(parts[5]) if parts[5].lstrip("-").isdigit() else 0,
                "x": float(parts[6]),
                "y": float(parts[7]),
                "z": float(parts[8]),
                "raw_line": line,
            }
        atoms.append(atom)
    return atoms


def parse_pdb_atoms(path: str | os.PathLike) -> list[dict]:
    atoms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atoms.append(
            {
                "serial": int(line[6:11].strip()),
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21].strip(),
                "resseq": int(line[22:26].strip()),
                "x": _parse_float(line[30:38]),
                "y": _parse_float(line[38:46]),
                "z": _parse_float(line[46:54]),
                "raw_line": line,
            }
        )
    return atoms


def atom_record(pdbqt_path: str | os.PathLike, serial: int) -> dict | None:
    for atom in parse_pdbqt_atoms(pdbqt_path):
        if atom["serial"] == serial:
            return atom
    return None


def atom_coordinate(pdbqt_path: str | os.PathLike, serial: int) -> tuple[float, float, float]:
    record = atom_record(pdbqt_path, serial)
    if record is None:
        raise ValueError(f"Could not find atom serial {serial} in {pdbqt_path}")
    return (record["x"], record["y"], record["z"])


def residue_atom_coordinate(
    receptor_pdbqt: str | os.PathLike,
    *,
    residue_name: str = "CYS",
    residue_number: int = 12,
    atom_name: str = "SG",
    fallback_structure_path: str | os.PathLike | None = None,
) -> tuple[float, float, float]:
    for atom in parse_pdbqt_atoms(receptor_pdbqt):
        if atom["resname"] == residue_name and atom["resseq"] == residue_number and atom["name"] == atom_name:
            return (atom["x"], atom["y"], atom["z"])
    if fallback_structure_path is not None and Path(fallback_structure_path).exists():
        for atom in parse_pdb_atoms(fallback_structure_path):
            if atom["resname"] == residue_name and atom["resseq"] == residue_number and atom["name"] == atom_name:
                return (atom["x"], atom["y"], atom["z"])
    raise ValueError(
        f"Could not find {residue_name}{residue_number}:{atom_name} in receptor {receptor_pdbqt}"
    )


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def _angle(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    ba = tuple(left - right for left, right in zip(a, b))
    bc = tuple(left - right for left, right in zip(c, b))
    dot = sum(left * right for left, right in zip(ba, bc))
    norm_ba = math.sqrt(sum(value * value for value in ba))
    norm_bc = math.sqrt(sum(value * value for value in bc))
    if norm_ba == 0.0 or norm_bc == 0.0:
        raise ValueError("Cannot compute angle for zero-length vector.")
    cos_theta = max(-1.0, min(1.0, dot / (norm_ba * norm_bc)))
    return math.degrees(math.acos(cos_theta))


def compute_covalent_geometry_metrics(
    *,
    receptor_pdbqt: str | os.PathLike,
    receptor_structure_path: str | os.PathLike | None = None,
    pose_pdbqt: str | os.PathLike,
    attack_serial: int,
    reference_serial: int | None,
    residue_name: str = "CYS",
    residue_number: int = 12,
    atom_name: str = "SG",
) -> dict:
    sg = residue_atom_coordinate(
        receptor_pdbqt,
        residue_name=residue_name,
        residue_number=residue_number,
        atom_name=atom_name,
        fallback_structure_path=receptor_structure_path,
    )
    attack = atom_coordinate(pose_pdbqt, attack_serial)
    result = {
        "sg_distance": _distance(sg, attack),
        "attack_atom_serial": attack_serial,
        "reference_atom_serial": reference_serial,
    }
    if reference_serial is not None:
        reference = atom_coordinate(pose_pdbqt, reference_serial)
        result["approach_angle_degrees"] = _angle(sg, attack, reference)
    else:
        result["approach_angle_degrees"] = None
    return result


def _is_hydrogen_atom_name(name: str) -> bool:
    label = (name or "").strip().upper()
    if not label:
        return False
    return label.startswith("H") or (label[0].isdigit() and len(label) > 1 and label[1] == "H")


def _centroid(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    if not points:
        raise ValueError("Cannot compute centroid of empty point set.")
    count = float(len(points))
    return (
        sum(point[0] for point in points) / count,
        sum(point[1] for point in points) / count,
        sum(point[2] for point in points) / count,
    )


def load_reference_ligand_context(
    pdb_path: str | os.PathLike,
    *,
    residue_name: str | None = None,
) -> dict | None:
    residues: dict[tuple[str, str, int], list[dict]] = {}
    for line in Path(pdb_path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("HETATM"):
            continue
        resname = line[17:20].strip()
        if resname in {"HOH", "WAT"}:
            continue
        chain = line[21].strip()
        resseq = int(line[22:26].strip())
        key = (resname, chain, resseq)
        residues.setdefault(key, []).append(
            {
                "serial": int(line[6:11].strip()),
                "name": line[12:16].strip(),
                "x": _parse_float(line[30:38]),
                "y": _parse_float(line[38:46]),
                "z": _parse_float(line[46:54]),
            }
        )

    if not residues:
        return None

    if residue_name:
        matching = [(key, atoms) for key, atoms in residues.items() if key[0] == residue_name]
        if not matching:
            raise ValueError(f"Could not find reference ligand residue {residue_name} in {pdb_path}")
        key, atoms = max(matching, key=lambda item: len(item[1]))
        selection = "configured_residue_name"
    else:
        key, atoms = max(residues.items(), key=lambda item: len(item[1]))
        selection = "largest_non_water_hetatm_residue"

    return {
        "residue_name": key[0],
        "chain": key[1],
        "residue_number": key[2],
        "atom_count": len(atoms),
        "selection_method": selection,
        "atoms": atoms,
    }


def compute_reference_pose_metrics(reference_atoms: list[dict], pose_pdbqt: str | os.PathLike) -> dict:
    pose_atoms = [atom for atom in parse_pdbqt_atoms(pose_pdbqt) if not _is_hydrogen_atom_name(atom.get("name", ""))]
    if not pose_atoms:
        raise ValueError(f"No heavy atoms found in pose {pose_pdbqt}")
    if not reference_atoms:
        raise ValueError("Reference ligand atom list is empty.")

    reference_coords = [(atom["x"], atom["y"], atom["z"]) for atom in reference_atoms]
    pose_coords = [(atom["x"], atom["y"], atom["z"]) for atom in pose_atoms]
    nearest = []
    for pose_coord in pose_coords:
        nearest.append(min(_distance(pose_coord, ref_coord) for ref_coord in reference_coords))

    centroid_distance = _distance(_centroid(pose_coords), _centroid(reference_coords))
    return {
        "pose_heavy_atom_count": len(pose_atoms),
        "reference_atom_count": len(reference_atoms),
        "centroid_distance": centroid_distance,
        "mean_nearest_reference_distance": sum(nearest) / len(nearest),
        "max_nearest_reference_distance": max(nearest),
        "fraction_atoms_within_2A": sum(1 for value in nearest if value <= 2.0) / len(nearest),
        "fraction_atoms_within_3A": sum(1 for value in nearest if value <= 3.0) / len(nearest),
    }


def _finalize_pose_segment(segment_lines: list[str]) -> list[str]:
    cleaned = [line for line in segment_lines if line is not None]
    if not cleaned:
        return []
    if cleaned[-1].strip() not in ("END", "ENDMDL"):
        cleaned.append("END")
    return cleaned


def split_pose_segments(lines: list[str]) -> list[list[str]]:
    if not lines:
        return []

    if any(line.startswith("MODEL") for line in lines):
        segments = []
        current = []
        for line in lines:
            if line.startswith("MODEL"):
                if current:
                    finalized = _finalize_pose_segment(current)
                    if finalized:
                        segments.append(finalized)
                current = [line]
                continue
            if current:
                current.append(line)
                if line.startswith("ENDMDL"):
                    finalized = _finalize_pose_segment(current)
                    if finalized:
                        segments.append(finalized)
                    current = []
        if current:
            finalized = _finalize_pose_segment(current)
            if finalized:
                segments.append(finalized)
        return segments

    remark_count = sum(1 for line in lines if line.startswith("REMARK VINA RESULT:"))
    if remark_count > 1:
        segments = []
        current = []
        for line in lines:
            if line.startswith("REMARK VINA RESULT:") and current and any(
                item.startswith(("ATOM", "HETATM")) for item in current
            ):
                finalized = _finalize_pose_segment(current)
                if finalized:
                    segments.append(finalized)
                current = [line]
            else:
                current.append(line)
        if current:
            finalized = _finalize_pose_segment(current)
            if finalized:
                segments.append(finalized)
        return segments

    return [_finalize_pose_segment(lines)]


def materialize_pose_records(
    bundle_path: str | os.PathLike,
    output_dir: str | os.PathLike,
    *,
    prefix: str = "pose",
    score_floor: float | None = None,
    score_parser: Callable[[str], float | None] | None = None,
) -> list[dict]:
    bundle = Path(bundle_path)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    segments = split_pose_segments(bundle.read_text(encoding="utf-8").splitlines())
    parser = score_parser or (lambda path: _parse_pdbqt_score(path, score_floor=score_floor))
    records = []
    for pose_rank, segment in enumerate(segments, 1):
        pose_path = output_root / f"{prefix}_{pose_rank:02d}.pdbqt"
        pose_path.write_text("\n".join(segment) + "\n", encoding="utf-8")
        records.append(
            {
                "pose_rank": pose_rank,
                "pose_path": str(pose_path.resolve()),
                "docking_score": parser(str(pose_path)),
            }
        )
    return records
