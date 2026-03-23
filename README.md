# AutoDock: Autonomous Computational Search for KRAS G12C

AutoDock is an autonomous molecular search system for KRAS G12C. It uses a genetic algorithm over SELFIES strings, a fixed internal search objective, and a provenance-first run ledger so every published report can be traced back to raw artifacts, code state, and benchmark inputs.

This repository is **not** framed as evidence of drug superiority or independent mechanism discovery. It is a reproducible computational search system for generating and ranking exploratory hits under a defined internal objective.

## What This Repository Demonstrates

- Run-scoped, append-only experiment tracking with immutable snapshot manifests
- Autonomous search over a **curated KRAS-seeded fragment library**
- Consistent scoring of discovered molecules and reference compounds through the same internal pipeline
- Report and audit generation from one shared source of truth

## What It Does Not Demonstrate

- Clinical or therapeutic superiority over approved KRAS G12C drugs
- Experimental binding, selectivity, ADMET, or in vivo efficacy
- Correct covalent geometry to Cys12 from non-covalent docking alone
- Mechanism discovery from a random or target-agnostic library

## Current Scientific Posture

The composite score in `src/score.py` is an **internal search objective**. QED and SA are standard descriptors, but the hERG and warhead terms remain heuristic. Approved-drug comparisons in reports are included as provenance-backed computational baselines, not as claims of clinical superiority.

Any publication-grade medicinal claim still requires:

1. Covalent pose validation against Cys12
2. Fixed-seed replicate runs and variance reporting
3. Size-matched and strategy-matched baselines
4. Novelty analysis against known KRAS G12C references
5. Explicit selectivity and ADMET follow-up outside this repo

## Run Model

Every run now has a top-level `run_id` and stores:

- git SHA
- config hash
- fragment-library hash
- receptor hash
- benchmark-manifest hash
- base seed and per-worker seeds
- engine versions
- snapshot manifest path/checksum

The database stores **molecule events**, not just deduplicated top hits. Reports are derived from:

- `runs`: provenance for each experiment
- `molecule_events`: one row per scoring event
- `molecule_best_per_run`: best retained event per canonical SMILES within a run
- `cycles`: cycle summaries keyed to `run_id`

## Quick Start

```bash
git clone https://github.com/manmohan659/autodock.git
cd autodock

conda create -n autodock python=3.11 -y
conda activate autodock
pip install rdkit-pypi selfies "meeko==0.5.0" biopython vina pyyaml "numpy<2" \
    pandas matplotlib requests scikit-learn

# Prepare receptor, fragment library, and benchmark manifest
python src/prepare.py

# Single GPU
python scripts/run.py --gpus 0 --run-id krasg12c-baseline --seed 7

# Multi GPU
python scripts/run.py --gpus 0,1,2,3 --strategy island --run-id krasg12c-island --seed 7
```

Important:

- `python src/prepare.py --skip-reference` is fine for local experimentation, but publication-grade reports require the generated benchmark manifest in `data/receptor/reference_scores.json`.
- Snapshot artifacts default outside the repo at `../autodock_snapshots/<run_id>/...`.

## Reporting and Snapshots

Generate a run-scoped report:

```bash
python scripts/generate_report.py --db results/results.db --run-id krasg12c-baseline --output ../autodock_snapshots/krasg12c-baseline/manual
python scripts/run_audit.py --db results/results.db --run-id krasg12c-baseline \
  --report ../autodock_snapshots/krasg12c-baseline/manual/report.json \
  --audit-path ../autodock_snapshots/krasg12c-baseline/manual/audit.txt \
  --snapshot-dir ../autodock_snapshots/krasg12c-baseline/manual
```

Each snapshot bundle contains:

- `results.db`
- `config.yaml`
- `receptor.pdbqt`
- `fragments.pkl`
- `reference_scores.json`
- `report.json`
- `progress.png`
- `comparison.png`
- `audit.txt`
- `snapshot_manifest.json`

The repo keeps only convenience copies in `results/reports/` such as `latest_report.json` and `latest_manifest.json`.

## Repository Structure

```text
autodock/
├── src/
│   ├── prepare.py
│   ├── score.py
│   ├── search.py
│   ├── worker.py
│   ├── orchestrator.py
│   ├── ledger.py
│   ├── provenance.py
│   └── reporting.py
├── scripts/
│   ├── run.py
│   ├── analysis.py
│   ├── validate.py
│   ├── generate_report.py
│   ├── run_audit.py
│   ├── log_result.py
│   └── auto_report.sh
├── configs/
├── docs/
├── known_drugs/
└── results/
```

## Target and Benchmark Facts

- KRAS G12C structure: [RCSB 6OIM](https://www.rcsb.org/structure/6OIM)
- Sotorasib FDA approval: [FDA announcement](https://www.fda.gov/drugs/resources-information-approved-drugs/fda-grants-accelerated-approval-sotorasib-kras-g12c-mutated-nsclc)
- Adagrasib FDA approval: [FDA announcement](https://www.fda.gov/drugs/resources-information-approved-drugs/fda-grants-accelerated-approval-adagrasib-kras-g12c-mutated-nsclc)

## Notes for Research Use

- The fragment library is curated and KRAS-aware.
- Approved-drug benchmark scores are generated manifests, not report literals.
- The latest checked-in report is a convenience artifact, not a substitute for the snapshot bundle it points to.
- Old snapshots generated before the provenance migration should be treated as historical, not publication evidence.

## License

MIT
