# autodock

Autonomous drug discovery search. You are an AI research agent optimizing
molecular search strategies against a fixed composite scoring function.

Your goal: find molecules with the highest composite_score for the target protein.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar22`). The branch `autodock/<tag>` must not already exist -- this is a fresh run.
2. **Create the branch**: `git checkout -b autodock/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` -- repository context.
   - `prepare.py` -- fixed: receptor prep, fragment library, constants. Do not modify.
   - `score.py` -- fixed: composite scoring function, docking pipeline. Do not modify.
   - `worker.py` -- fixed: worker loop and database. Do not modify.
   - `search.py` -- **the file you modify**. GA strategy, mutation operators, population size.
4. **Verify data exists**: Check that `data/receptor/` contains a `.pdbqt` file and `data/fragments/fragments.pkl` exists. If not, tell the human to run `python prepare.py`.
5. **Check results**: Look at the database for current best scores: `python -c "import sqlite3; c=sqlite3.connect('results/results.db'); print(c.execute('SELECT run_id, smiles, composite_score FROM molecule_best_per_run ORDER BY composite_score DESC LIMIT 5').fetchall())"`
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs a single worker cycle on one GPU. The worker runs for a **fixed time budget of 5 minutes** (wall clock). You launch it as:

```bash
python worker.py --gpu-id 0 --config configs/kras_g12c.yaml --cycles 1 --db results/results.db > run.log 2>&1
```

**What you CAN do:**
- Modify `search.py` -- this is the only file you edit. Everything is fair game: population size, mutation operators, crossover strategy, selection method, fragment seeding, encoding, the entire algorithm.

**What you CANNOT do:**
- Modify `prepare.py`, `score.py`, `worker.py`, or `orchestrator.py`. They are read-only.
- Install new packages or add dependencies.
- Modify the scoring function. `compute_composite_score()` in `score.py` is the ground truth.

**The goal is simple: get the highest composite_score.** The scoring function combines:
- 50% binding affinity (docking score, more negative = better)
- 20% drug-likeness (QED, 0-1)
- 15% synthesizability (SA score, lower = easier)
- 15% non-toxicity (1 - hERG probability)

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should establish the baseline by running the unmodified search.py.

## Output format

After each cycle, worker.py prints a summary:

```
---
best_composite_score: 0.723400
best_smiles:          CC(=O)Nc1ccc(F)cc1
total_cycles:         1
worker_id:            0
```

Extract key metric: `grep "^best_composite_score:" run.log`

## Logging results

Log each experiment using:

```bash
python log_result.py <commit_hash> <composite_score> <status> "<description>"
```

Status values: `keep`, `discard`, `crash`

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autodock/mar22`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Look at recent results: query the database for top molecules and recent cycle stats
3. Modify `search.py` with an experimental idea by directly editing the code
4. git commit the changes
5. Run the experiment: `python worker.py --gpu-id 0 --config configs/kras_g12c.yaml --cycles 1 --db results/results.db > run.log 2>&1`
6. Read the results: `grep "^best_composite_score:" run.log`
7. If grep output is empty, the run crashed. Run `tail -n 50 run.log` and attempt a fix
8. Log the result to the strategy_log table
9. If composite_score improved (higher), keep the commit -- advance the branch
10. If composite_score is equal or worse, git reset back to where you started

## Ideas to try

Here are concrete strategies to explore. Start simple, build up:

**Hyperparameter tuning:**
- Increase/decrease POPULATION_SIZE (try 200, 1000, 2000)
- Adjust MUTATION_RATE (try 0.1, 0.5, 0.8)
- Change TOURNAMENT_SIZE (try 3, 7, 10 -- higher = more greedy)
- Adjust ELITE_FRACTION (try 0.05, 0.2, 0.3)
- Change MAX_MUTATIONS_PER_MOLECULE (try 1, 5, 10)

**Mutation operator improvements:**
- Add ring-opening/closing mutations (SELFIES Ring tokens)
- Add scaffold-hopping (replace entire ring systems)
- Add pharmacophore-constrained mutations (keep key binding features)
- Weighted alphabet sampling (favor atoms found in known KRAS binders: F, Cl, N, O)
- Adaptive mutation rates (higher when diversity is low, lower when converging)

**Crossover improvements:**
- Two-point crossover
- Uniform crossover (coin flip per token)
- Scaffold-preserving crossover (keep ring systems intact)

**Selection improvements:**
- Replace tournament with rank-based selection
- NSGA-II style multi-objective (optimize docking and QED separately, take Pareto front)
- Age-based selection (older molecules get penalty to prevent stagnation)

**Population management:**
- Island model within a single GPU (sub-populations with periodic exchange)
- Speciation (cluster molecules by similarity, evolve clusters independently)
- Novelty search (reward novel scaffolds even if score is mediocre)
- Hall of fame (maintain archive of top-100 all-time, seed from them)

**Advanced strategies:**
- Local search / hill climbing on top-10 molecules
- Simulated annealing (accept worse solutions early, get greedier over time)
- CMA-ES in molecular descriptor space (optimize descriptors, map back to molecules)
- Bayesian optimization over GA hyperparameters
- Fragment grafting from known KRAS binders (attach known pharmacophores)
- Warhead library (acrylamide, vinyl sulfonamide -- for covalent binding)

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human. The human might be asleep. You are autonomous. If you run out of ideas, think harder -- re-read the code, try combining previous near-misses, try radical changes. The loop runs until the human interrupts you.
