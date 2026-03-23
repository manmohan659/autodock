# Publication Checklist

Use this checklist before treating any AutoDock output as publication evidence.

## Provenance

- Run has a stable `run_id`
- `runs` row exists with git SHA, config hash, fragment hash, receptor hash, benchmark hash, and seeds
- Snapshot bundle exists outside Git history
- `snapshot_manifest.json` includes checksums for DB, config, receptor, fragments, report, and audit
- Report and audit were generated from the same snapshot bundle

## Computational Reproducibility

- Baseline search was rerun with fixed seed
- At least three replicate runs were executed for each headline strategy
- Variance of best score and key raw metrics is reported
- Any non-deterministic docking behavior is disclosed explicitly

## Benchmarking

- Approved-drug scores come from a generated benchmark manifest, not literals
- Benchmark manifest matches the same config hash and receptor hash as the run
- Fragment-sized hits are not framed as better drugs than approved compounds
- Matched-size baselines are included

## Medicinal-Chemistry Claim Control

- README/report avoid claims of independent mechanism discovery
- README/report avoid calling the composite a ground-truth medicinal metric
- Novelty is reported against both known KRAS G12C references
- Limitations section explicitly states lack of selectivity, ADMET, and in vivo evidence

## Required Follow-Up Before Strong Claims

- Covalent docking or pose-geometry validation against Cys12
- External selectivity screen against wild-type KRAS or other relevant off-targets
- ADMET follow-up outside this repo
- Retrosynthetic feasibility review for top hits
