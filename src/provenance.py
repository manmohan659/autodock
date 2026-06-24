"""
Shared provenance and snapshot helpers for publication-grade runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import site
import shutil
import sqlite3
import subprocess
import sys
import sysconfig
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_ROOT = PROJECT_ROOT.parent / "autodock_snapshots"
SCORING_CODE_FILES = (
    PROJECT_ROOT / "src" / "score.py",
    PROJECT_ROOT / "src" / "pose_metrics.py",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def json_sha256(data: dict) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def sha256_file(path: str | os.PathLike | None) -> str | None:
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        return None

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_path(path: str | os.PathLike | None) -> str | None:
    if path is None:
        return None
    return str(Path(path).expanduser().resolve())


def file_metadata(path: str | os.PathLike | None) -> dict | None:
    resolved = normalize_path(path)
    if resolved is None:
        return None
    file_path = Path(resolved)
    if not file_path.exists():
        return None
    return {
        "path": resolved,
        "sha256": sha256_file(file_path),
        "size_bytes": file_path.stat().st_size,
    }


def collect_engine_versions() -> dict:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
    }

    distribution_candidates = {
        "numpy": ("numpy",),
        "selfies": ("selfies",),
        "rdkit": ("rdkit", "rdkit-pypi"),
        "meeko": ("meeko",),
        "vina": ("vina",),
        "yaml": ("PyYAML", "pyyaml"),
        "pandas": ("pandas",),
        "matplotlib": ("matplotlib",),
    }

    for module_name, candidates in distribution_candidates.items():
        versions[module_name] = _safe_distribution_version(candidates)

    unidock_bin = shutil.which("unidock")
    versions["unidock_path"] = unidock_bin
    if unidock_bin:
        try:
            result = subprocess.run(
                [unidock_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            text = (result.stdout or result.stderr).strip()
            versions["unidock_version"] = text or None
        except Exception:
            versions["unidock_version"] = None
    else:
        versions["unidock_version"] = None

    return versions


def _normalized_package_name(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def _distribution_search_roots() -> list[Path]:
    roots: list[Path] = []
    for root in site.getsitepackages():
        roots.append(Path(root))
    user_site = site.getusersitepackages()
    if user_site:
        roots.append(Path(user_site))
    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        roots.append(Path(purelib))

    deduped: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        resolved = str(root.expanduser().resolve())
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(Path(resolved))
    return deduped


def _read_distribution_version(metadata_path: Path) -> str | None:
    try:
        with metadata_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("Version: "):
                    return line.split(":", 1)[1].strip() or None
    except Exception:
        return None
    return None


def _safe_distribution_version(candidates: Iterable[str]) -> str | None:
    normalized_candidates = {_normalized_package_name(item) for item in candidates}
    for root in _distribution_search_roots():
        if not root.exists() or not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except Exception:
            continue
        for child in children:
            if not (child.name.endswith(".dist-info") or child.name.endswith(".egg-info")):
                continue
            normalized_name = _normalized_package_name(child.name)
            if not any(candidate in normalized_name for candidate in normalized_candidates):
                continue
            metadata_path = child / "METADATA"
            if not metadata_path.exists():
                metadata_path = child / "PKG-INFO"
            if metadata_path.exists():
                version = _read_distribution_version(metadata_path)
                if version:
                    return version
    return None


def git_sha(project_root: str | os.PathLike | None = None) -> str | None:
    root = normalize_path(project_root) or str(PROJECT_ROOT)
    try:
        result = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def scoring_code_hash(paths: Iterable[str | os.PathLike] | None = None) -> str:
    files = []
    for path in paths or SCORING_CODE_FILES:
        resolved = Path(path).expanduser().resolve()
        try:
            display_path = str(resolved.relative_to(PROJECT_ROOT))
        except ValueError:
            display_path = str(resolved)
        files.append(
            {
                "path": display_path,
                "sha256": sha256_file(resolved),
            }
        )
    return json_sha256({"files": files})


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass


def make_run_id(target_name: str, seed: int) -> str:
    safe_target = "".join(ch.lower() if ch.isalnum() else "-" for ch in target_name).strip("-")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{safe_target}-{timestamp}-seed{seed}"


def default_snapshot_dir(run_id: str) -> str:
    return str((DEFAULT_SNAPSHOT_ROOT / run_id).resolve())


def build_run_record(
    *,
    run_id: str,
    seed: int,
    config_path: str,
    fragment_path: str,
    receptor_path: str,
    benchmark_path: str | None,
    snapshot_dir: str | None,
    worker_seeds: dict[int, int],
    status: str,
) -> dict:
    config_path = normalize_path(config_path)
    fragment_path = normalize_path(fragment_path)
    receptor_path = normalize_path(receptor_path)
    benchmark_path = normalize_path(benchmark_path)
    snapshot_dir = normalize_path(snapshot_dir) if snapshot_dir else None

    return {
        "run_id": run_id,
        "git_sha": git_sha(PROJECT_ROOT),
        "config_path": config_path,
        "config_hash": sha256_file(config_path),
        "scoring_code_hash": scoring_code_hash(),
        "fragment_path": fragment_path,
        "fragment_hash": sha256_file(fragment_path),
        "receptor_path": receptor_path,
        "receptor_hash": sha256_file(receptor_path),
        "benchmark_path": benchmark_path,
        "benchmark_hash": sha256_file(benchmark_path),
        "seed": int(seed),
        "snapshot_dir": snapshot_dir,
        "manifest_path": None,
        "manifest_hash": None,
        "worker_seeds_json": canonical_json({str(k): v for k, v in worker_seeds.items()}),
        "engine_versions_json": canonical_json(collect_engine_versions()),
        "status": status,
        "notes_json": canonical_json(
            {
                "docking_protocol": "stochastic unless the underlying docking engine exposes deterministic seed control",
                "population_dir_is_run_scoped": True,
            }
        ),
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
    }


def copy_artifact(src: str | os.PathLike | None, dest_dir: str | os.PathLike, dest_name: str | None = None) -> str | None:
    if src is None:
        return None
    source_path = Path(src)
    if not source_path.exists():
        return None
    target_dir = Path(dest_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / (dest_name or source_path.name)
    if source_path.resolve() != target_path.resolve():
        shutil.copy2(source_path, target_path)
    return str(target_path.resolve())


def _artifact_entry(label: str, path: str | os.PathLike | None) -> dict | None:
    meta = file_metadata(path)
    if meta is None:
        return None
    return {"label": label, **meta}


def refresh_snapshot_manifest(
    *,
    snapshot_dir: str,
    run_record: dict,
    db_path: str,
    extra_artifacts: Iterable[tuple[str, str | os.PathLike | None]] = (),
) -> dict:
    target_dir = Path(snapshot_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    copied_db = copy_artifact(db_path, target_dir, "results.db")
    copied_config = copy_artifact(run_record.get("config_path"), target_dir, "config.yaml")
    copied_fragment = copy_artifact(run_record.get("fragment_path"), target_dir, "fragments.pkl")
    copied_receptor = copy_artifact(run_record.get("receptor_path"), target_dir, "receptor.pdbqt")
    copied_benchmark = copy_artifact(run_record.get("benchmark_path"), target_dir, "reference_scores.json")

    manifest = {
        "generated_at": utc_now_iso(),
        "run": {
            "run_id": run_record.get("run_id"),
            "git_sha": run_record.get("git_sha"),
            "config_hash": run_record.get("config_hash"),
            "scoring_code_hash": run_record.get("scoring_code_hash"),
            "fragment_hash": run_record.get("fragment_hash"),
            "receptor_hash": run_record.get("receptor_hash"),
            "benchmark_hash": run_record.get("benchmark_hash"),
            "seed": run_record.get("seed"),
            "status": run_record.get("status"),
            "worker_seeds": json.loads(run_record.get("worker_seeds_json") or "{}"),
            "engine_versions": json.loads(run_record.get("engine_versions_json") or "{}"),
        },
        "artifacts": [],
    }

    base_artifacts = [
        ("results_db", copied_db),
        ("config", copied_config),
        ("fragment_library", copied_fragment),
        ("receptor_pdbqt", copied_receptor),
        ("benchmark_manifest", copied_benchmark),
    ]
    base_artifacts.extend(extra_artifacts)

    for label, path in base_artifacts:
        entry = _artifact_entry(label, path)
        if entry is not None:
            manifest["artifacts"].append(entry)

    manifest_path = target_dir / "snapshot_manifest.json"
    manifest_path.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return {
        **manifest,
        "manifest_path": str(manifest_path),
        "manifest_hash": sha256_file(manifest_path),
    }
