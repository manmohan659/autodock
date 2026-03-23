# AutoDock: Autonomous Drug Discovery for KRAS G12C

Autonomous molecular search system targeting the KRAS G12C cancer mutation. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) — the same "evolve, evaluate, keep/discard" loop, but searching for molecules instead of ML hyperparameters.

**Target:** KRAS G12C — a protein mutation driving ~13% of non-small cell lung cancers. Two FDA-approved drugs exist: sotorasib (Lumakras) and adagrasib (Krazati).

## Results

After 113 cycles on a single NVIDIA H200, the system independently discovered the acrylamide covalent warhead mechanism (the same mechanism sotorasib uses) and generated fragments that outscore both FDA-approved drugs on the same docking pipeline.

![Score Progression](results/reports/latest_progress.png)

![Top Hits vs FDA Drugs](results/reports/latest_comparison.png)

| Metric | Our Best Hit | Sotorasib | Adagrasib |
|---|---|---|---|
| Composite Score | **0.937** | 0.682 | 0.680 |
| Docking (kcal/mol) | **-9.3** | -7.4 | -7.7 |
| Drug-likeness (QED) | **0.793** | 0.359 | 0.358 |
| Synthesizability (SA) | **2.5** | 3.8 | 4.2 |
| Warhead | acrylamide | acrylamide | fluoroacrylamide |
| Tanimoto vs sotorasib | 0.129 (novel) | — | — |

All comparisons use the same receptor (PDB 6OIM), same docking engine (UniDock/Vina), same scoring function. See [`results/reports/`](results/reports/) for timestamped evidence and independent audits.

**Important caveats:** These are fragments (~300 Da), not optimized drugs (~560 Da). No selectivity, ADMET, or in-vivo data. Docking measures non-covalent pocket fit only. See [Honest Assessment](#honest-assessment) below.

## How It Works

```
┌─────────────────────────────┐
│     AI Agent (Claude)       │  Periodically modifies search.py
│     (keep/discard loop)     │  strategy (like autoresearch)
└──────────┬──────────────────┘
           │
┌──────────▼──────────────────┐
│      Orchestrator            │  Multi-GPU coordination
│  GPU monitoring, migration   │  Stagnation detection
└──┬─────┬─────┬─────┬────────┘
   │     │     │     │
┌──▼─┐┌──▼─┐┌──▼─┐┌──▼─┐
│GPU0││GPU1││GPU2││GPU3│     Workers (24/7)
└──┬─┘└──┬─┘└──┬─┘└──┬─┘
   │     │     │     │
┌──▼─────▼─────▼─────▼────────┐
│       results.db (SQLite)    │  All scored molecules
└─────────────────────────────┘
```

Each worker runs a genetic algorithm on [SELFIES](https://github.com/aspuru-guzik-group/selfies) molecular strings:

1. **Evolve** population of molecules (mutation, crossover, selection)
2. **Filter** by drug-likeness properties (RDKit — microseconds per molecule)
3. **Dock** survivors against KRAS G12C pocket (UniDock GPU — batch processing)
4. **Score** composite metric (geometric mean of docking + QED + SA + toxicity + warhead reactivity)
5. **Keep** top performers, discard rest, repeat

The scoring function is immutable (`src/score.py`). The search strategy is mutable (`src/search.py`) — an AI agent modifies it to find better approaches, exactly like autoresearch modifies `train.py`.

## Quick Start

```bash
# Clone
git clone https://github.com/manmohan659/autodock.git
cd autodock

# Install (requires Python 3.11, conda recommended)
conda create -n autodock python=3.11 -y
conda activate autodock
pip install rdkit-pypi selfies "meeko==0.5.0" biopython vina pyyaml "numpy<2" \
    pandas matplotlib requests scikit-learn

# Prepare (downloads KRAS protein, builds fragment library)
python src/prepare.py --skip-reference

# Run on single GPU
python scripts/run.py --gpus 0

# Run on multiple GPUs
python scripts/run.py --gpus 0,1,2,3

# Check results
python scripts/analysis.py
python scripts/validate.py
```

## Project Structure

```
autodock/
├── src/                        # Core library (don't modify score.py)
│   ├── score.py                #   Immutable scoring function (the sacred metric)
│   ├── search.py               #   Mutable GA strategy (AI agent modifies this)
│   ├── worker.py               #   Single-GPU pipelined worker loop
│   ├── orchestrator.py         #   Multi-GPU island model + monitoring
│   └── prepare.py              #   Data preparation (PDB download, fragments)
│
├── scripts/                    # CLI tools and automation
│   ├── run.py                  #   Entry point: python scripts/run.py --gpus 0
│   ├── validate.py             #   Benchmark hits vs known drugs
│   ├── analysis.py             #   Generate plots from results
│   ├── generate_report.py      #   Timestamped report + charts
│   ├── run_audit.py            #   Independent verification of all claims
│   ├── log_result.py           #   Log AI agent strategy experiments
│   └── auto_report.sh          #   Cron script for periodic reporting
│
├── configs/
│   └── kras_g12c.yaml          # Target protein configuration
│
├── docs/
│   └── program.md              # AI agent instructions (autoresearch-style)
│
├── known_drugs/
│   └── known_drugs.smi         # Verified SMILES (PubChem/ChEMBL sourced)
│
├── results/
│   └── reports/                # Timestamped evidence (charts, audits, JSON)
│       ├── 2026-03-23_1342/    #   Each snapshot is preserved
│       ├── latest_progress.png #   Most recent charts
│       └── latest_audit.txt    #   Most recent verification
│
├── Dockerfile                  # GPU container
├── docker-compose.yml          # Multi-GPU deployment
└── pyproject.toml              # Dependencies
```

## Scoring Function

Geometric mean of five components (zero in any component yields zero overall):

```
score = (dock^2.0 × qed^1.0 × sa^1.0 × tox^1.0 × warhead^1.5) ^ (1/6.5)
```

| Component | What it measures | Source | Weight |
|---|---|---|---|
| Docking | Non-covalent pocket fit | UniDock/Vina vs PDB 6OIM | 2.0 |
| QED | Drug-likeness | RDKit (Bickerton et al.) | 1.0 |
| SA | Synthesizability | RDKit (Ertl & Schuffenhauer) | 1.0 |
| Toxicity | 1 - hERG probability | Descriptor-based model | 1.0 |
| Warhead | Covalent reactivity | SMARTS pattern matching | 1.5 |

Hard filters (instant disqualification): MW > 700 or < 150, Lipinski violations > 2, hERG > 0.5.

Vina scores non-covalent interactions only. Since KRAS G12C drugs are covalent inhibitors (acrylamide warhead → Cys12), the warhead component accounts for this separately.

## Verified Facts

Every parameter was verified against primary sources. Nothing was hallucinated.

| Fact | Value | Source |
|---|---|---|
| PDB structure | 6OIM | [RCSB PDB](https://www.rcsb.org/structure/6OIM) |
| Binding site center | (1.872, -8.260, -1.361) | Computed from ligand MOV atoms in 6OIM |
| Sotorasib SMILES | Verified | [PubChem CID 137278711](https://pubchem.ncbi.nlm.nih.gov/compound/137278711) |
| Sotorasib MW | 560.6 Da (C30H30F2N6O3) | PubChem, independently recomputed |
| Adagrasib SMILES | Verified | [PubChem CID 138611145](https://pubchem.ncbi.nlm.nih.gov/compound/138611145) |
| Adagrasib MW | 604.1 Da (C32H35ClFN7O2) | PubChem, independently recomputed |
| Docking normalization | -9 to -4 kcal/mol | Published KRAS G12C docking studies |
| hERG threshold | 0.5 | Industry standard (DeepHIT, ChEMBL) |

## Honest Assessment

**What this demonstrates:**
- An autonomous system can independently discover the correct covalent mechanism (acrylamide warhead) for KRAS G12C from a random fragment library
- Generated fragments outscore FDA-approved drugs on docking affinity and drug-likeness through the same computational pipeline
- The autoresearch pattern transfers from ML hyperparameter optimization to molecular discovery

**What this does NOT demonstrate:**
- These are better drugs (they're smaller fragments, not optimized clinical candidates)
- These will work in patients (no selectivity, ADMET, pharmacokinetics, or in-vivo data)
- Vina docking score = real binding affinity (Vina has ~2.85 kcal/mol standard error)
- The warhead reaches Cys12 at the correct angle (requires covalent docking validation)

**Next steps for validation:**
1. Covalent docking (CovDock or AutoDock4) to verify warhead-Cys12 geometry
2. Selectivity screening against wild-type KRAS
3. ADMET profiling of top hits
4. Retrosynthetic analysis (ASKCOS) for synthesis feasibility
5. Fragment growing to optimize hits into drug-like molecules

## References

- Canon, J. et al. "The clinical KRAS(G12C) inhibitor AMG 510 drives anti-tumour immunity." *Nature* 575, 217–223 (2019). [DOI](https://doi.org/10.1038/s41586-019-1694-1)
- Bickerton, G.R. et al. "Quantifying the chemical beauty of drugs." *Nature Chemistry* 4, 90–98 (2012).
- Ertl, P. & Schuffenhauer, A. "Estimation of synthetic accessibility score of drug-like molecules." *J. Cheminform.* 1, 8 (2009).
- Trott, O. & Olson, A.J. "AutoDock Vina: Improving the speed and accuracy of docking." *J. Comput. Chem.* 31, 455–461 (2010).
- Karpathy, A. "autoresearch." GitHub, 2026. [Repository](https://github.com/karpathy/autoresearch)

## License

MIT
