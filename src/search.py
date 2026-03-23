"""
Molecular search strategy for autonomous drug discovery.
THIS FILE IS MODIFIED BY THE AI AGENT -- everything is fair game.

The genetic algorithm evolves a population of molecules (as SELFIES strings)
to maximize the composite scoring function in score.py.

Hyperparameters at the top are the primary tuning targets.
Mutation/crossover operators and selection strategy can be completely replaced.

Usage: imported by worker.py
"""

import random
import selfies as sf
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors

# ---------------------------------------------------------------------------
# Hyperparameters (agent tunes these)
# ---------------------------------------------------------------------------

POPULATION_SIZE = 500         # Number of molecules in population
TOURNAMENT_SIZE = 5           # Selection pressure (higher = more greedy)
MUTATION_RATE = 0.3           # Probability of mutating an offspring
CROSSOVER_RATE = 0.5          # Probability of crossover vs. copy
ELITE_FRACTION = 0.1          # Top fraction preserved unchanged
MAX_MUTATIONS_PER_MOLECULE = 3  # Max random mutations per mutate() call
NUM_GENERATIONS_PER_CYCLE = 10  # GA generations per 5-min worker cycle
MIN_SELFIES_TOKENS = 5       # Minimum molecule size
MAX_SELFIES_TOKENS = 80      # Maximum molecule size

# Scaffold diversity settings
NUM_SCAFFOLD_GROUPS = 8       # Explore this many different scaffold families per cycle
CANDIDATES_PER_GROUP = 50     # Top candidates per scaffold sent to GPU for docking

# ---------------------------------------------------------------------------
# SELFIES alphabet (drug-like tokens)
# ---------------------------------------------------------------------------

SELFIES_ALPHABET = [
    # Carbon
    "[C]", "[=C]", "[#C]",
    # Nitrogen
    "[N]", "[=N]", "[#N]", "[NH1]", "[NH2]",
    # Oxygen
    "[O]", "[=O]", "[OH1]",
    # Sulfur
    "[S]", "[=S]",
    # Halogens
    "[F]", "[Cl]", "[Br]",
    # Phosphorus
    "[P]",
    # Ring tokens
    "[Ring1]", "[Ring2]",
    # Branch tokens
    "[Branch1]", "[Branch2]", "[Branch3]",
    # Charged
    "[N+1]", "[O-1]",
    # Exotic but useful
    "[=N+1]", "[S@@]",
]


# ---------------------------------------------------------------------------
# Mutation operators
# ---------------------------------------------------------------------------

def mutate_selfies(selfies_str: str) -> str:
    """
    Mutate a SELFIES string by random token operations.
    SELFIES guarantees chemical validity after any mutation.
    """
    tokens = list(sf.split_selfies(selfies_str))
    if len(tokens) == 0:
        return selfies_str

    n_mutations = random.randint(1, MAX_MUTATIONS_PER_MOLECULE)
    for _ in range(n_mutations):
        op = random.choices(
            ["substitute", "insert", "delete", "swap"],
            weights=[0.4, 0.25, 0.2, 0.15],
            k=1
        )[0]

        if op == "substitute" and len(tokens) > 0:
            idx = random.randint(0, len(tokens) - 1)
            tokens[idx] = random.choice(SELFIES_ALPHABET)

        elif op == "insert" and len(tokens) < MAX_SELFIES_TOKENS:
            idx = random.randint(0, len(tokens))
            tokens.insert(idx, random.choice(SELFIES_ALPHABET))

        elif op == "delete" and len(tokens) > MIN_SELFIES_TOKENS:
            idx = random.randint(0, len(tokens) - 1)
            tokens.pop(idx)

        elif op == "swap" and len(tokens) > 1:
            i, j = random.sample(range(len(tokens)), 2)
            tokens[i], tokens[j] = tokens[j], tokens[i]

    new_selfies = "".join(tokens)

    # Verify it decodes to valid SMILES
    smiles = sf.decoder(new_selfies)
    if smiles is None:
        return selfies_str  # fallback to original

    # Check decoded molecule is valid in RDKit
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return selfies_str

    return new_selfies


def crossover_selfies(parent1: str, parent2: str) -> str:
    """
    Single-point crossover on SELFIES token sequences.
    Takes the head of parent1 and tail of parent2.
    """
    tokens1 = list(sf.split_selfies(parent1))
    tokens2 = list(sf.split_selfies(parent2))

    if len(tokens1) < 2 or len(tokens2) < 2:
        return parent1

    cut1 = random.randint(1, len(tokens1) - 1)
    cut2 = random.randint(1, len(tokens2) - 1)
    child_tokens = tokens1[:cut1] + tokens2[cut2:]

    # Enforce size limits
    if len(child_tokens) > MAX_SELFIES_TOKENS:
        child_tokens = child_tokens[:MAX_SELFIES_TOKENS]
    if len(child_tokens) < MIN_SELFIES_TOKENS:
        return parent1

    child_selfies = "".join(child_tokens)
    smiles = sf.decoder(child_selfies)
    if smiles is None:
        return parent1

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return parent1

    return child_selfies


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def tournament_select(population: list, scores: list,
                      k: int = TOURNAMENT_SIZE) -> int:
    """
    Tournament selection. Picks k random individuals, returns index of the best.
    Higher score = better.
    """
    candidates = random.sample(range(len(population)), min(k, len(population)))
    best = max(candidates, key=lambda i: scores[i])
    return best


# ---------------------------------------------------------------------------
# Population management
# ---------------------------------------------------------------------------

def initialize_population(fragment_library: list, size: int = POPULATION_SIZE) -> list:
    """
    Initialize population from fragment library.
    Each individual is a SELFIES string, seeded from a fragment
    with 0-2 random mutations applied.
    """
    population = []
    for _ in range(size):
        # Pick a random fragment
        base = random.choice(fragment_library)

        # Apply 0-2 initial mutations to create variety
        n_muts = random.randint(0, 2)
        for _ in range(n_muts):
            base = mutate_selfies(base)

        population.append(base)

    return population


def evolve_one_generation(population: list, scores: list,
                          fragment_library: list) -> list:
    """
    Run one generation of the genetic algorithm.
    Returns new population of the same size.

    Steps:
    1. Elite selection: top ELITE_FRACTION preserved unchanged
    2. Generate offspring via crossover + mutation
    3. Inject fresh fragments to maintain diversity (5% of population)
    """
    pop_size = len(population)
    n_elite = max(1, int(pop_size * ELITE_FRACTION))
    n_fresh = max(1, int(pop_size * 0.05))  # 5% fresh blood

    # Sort by score (highest first)
    sorted_indices = sorted(range(pop_size), key=lambda i: scores[i], reverse=True)

    # Keep elites
    new_population = [population[i] for i in sorted_indices[:n_elite]]

    # Generate offspring
    while len(new_population) < pop_size - n_fresh:
        if random.random() < CROSSOVER_RATE:
            p1_idx = tournament_select(population, scores)
            p2_idx = tournament_select(population, scores)
            child = crossover_selfies(population[p1_idx], population[p2_idx])
        else:
            p_idx = tournament_select(population, scores)
            child = population[p_idx]

        if random.random() < MUTATION_RATE:
            child = mutate_selfies(child)

        new_population.append(child)

    # Inject fresh fragments (diversity maintenance)
    for _ in range(n_fresh):
        fresh = random.choice(fragment_library)
        fresh = mutate_selfies(fresh)  # One mutation for variety
        new_population.append(fresh)

    return new_population[:pop_size]


# ---------------------------------------------------------------------------
# Scaffold-aware diverse candidate generation
# ---------------------------------------------------------------------------

def get_scaffold(smiles: str) -> str:
    """
    Get Murcko scaffold (core ring system) of a molecule.
    Standard method: Bemis & Murcko, J Med Chem 39:2887-2893 (1996).
    Built into RDKit — not our invention.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold)
    except Exception:
        return ""


def generate_diverse_candidates(population: list, scores: list,
                                fragment_library: list,
                                n_scaffold_groups: int = NUM_SCAFFOLD_GROUPS,
                                candidates_per_group: int = CANDIDATES_PER_GROUP,
                                ) -> tuple:
    """
    Two-phase diverse candidate generation for a single GPU.

    Phase 1 (CPU, fast):
      - Evolve population normally
      - Convert all to SMILES, compute Murcko scaffolds
      - Group by scaffold family
      - From each scaffold group, pick the top candidates by property score
        (QED + SA + warhead — NO docking, this is free)
      - Ensure at least n_scaffold_groups different scaffolds are represented

    Phase 2 (GPU):
      - Return the diverse candidate set for docking
      - The caller (worker.py) docks them all in one GPU batch

    Returns:
      (diverse_candidates, scaffold_stats)
      where diverse_candidates = [(selfies, smiles, props, pop_idx), ...]
      and scaffold_stats = {scaffold: count, ...}

    Why this is grounded:
      - Murcko scaffolds: standard since 1996, built into RDKit
      - Property scores: deterministic RDKit functions
      - We don't invent any new scoring — just use cheap scores to decide
        what's WORTH spending GPU time on
      - Every molecule that gets docked goes through the same score.py pipeline
    """
    from score import compute_properties

    pop_size = len(population)

    # Step 1: Evolve (standard GA, same as before)
    new_population = evolve_one_generation(population, scores, fragment_library)

    # Step 2: Convert and compute properties (CPU, microseconds per molecule)
    candidates_by_scaffold = {}  # scaffold -> [(property_score, selfies, smiles, props, idx)]

    for i, sel in enumerate(new_population):
        smi = selfies_to_smiles(sel)
        if smi is None:
            continue

        props = compute_properties(smi)
        if props is None:
            continue

        # Quick property score (no docking — this is the "free" screening)
        # Only uses QED + SA + warhead presence
        prop_score = props["qed"] * 0.4 + ((10 - props["sa_score"]) / 9) * 0.3
        if props.get("has_warhead", False):
            prop_score += 0.3  # Warhead bonus

        scaffold = get_scaffold(smi)
        if scaffold not in candidates_by_scaffold:
            candidates_by_scaffold[scaffold] = []
        candidates_by_scaffold[scaffold].append((prop_score, sel, smi, props, i))

    # Step 3: Diverse selection across scaffold families
    # Sort scaffolds by their best candidate's property score
    scaffold_ranking = sorted(
        candidates_by_scaffold.keys(),
        key=lambda s: max(c[0] for c in candidates_by_scaffold[s]),
        reverse=True
    )

    diverse_candidates = []
    scaffold_stats = {}

    # Round-robin: take top candidates from each scaffold group
    # This ensures no single scaffold dominates the docking batch
    slots_remaining = candidates_per_group * n_scaffold_groups
    scaffolds_used = scaffold_ranking[:n_scaffold_groups] if len(scaffold_ranking) >= n_scaffold_groups else scaffold_ranking

    for scaffold in scaffolds_used:
        group = sorted(candidates_by_scaffold[scaffold], key=lambda c: c[0], reverse=True)
        take = min(candidates_per_group, len(group))
        for j in range(take):
            prop_score, sel, smi, props, idx = group[j]
            diverse_candidates.append((sel, smi, props, idx))
        scaffold_stats[scaffold] = take
        slots_remaining -= take

    # Fill remaining slots from any scaffold (best property scores first)
    if slots_remaining > 0:
        all_remaining = []
        used_smiles = {c[1] for c in diverse_candidates}
        for scaffold, group in candidates_by_scaffold.items():
            for c in group:
                if c[2] not in used_smiles:
                    all_remaining.append(c)
        all_remaining.sort(key=lambda c: c[0], reverse=True)
        for c in all_remaining[:slots_remaining]:
            prop_score, sel, smi, props, idx = c
            diverse_candidates.append((sel, smi, props, idx))
            scaffold = get_scaffold(smi)
            scaffold_stats[scaffold] = scaffold_stats.get(scaffold, 0) + 1

    return diverse_candidates, scaffold_stats, new_population


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def selfies_to_smiles(selfies_str: str) -> str:
    """Convert SELFIES to canonical SMILES. Returns None if invalid."""
    try:
        smiles = sf.decoder(selfies_str)
        if smiles is None:
            return None
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)  # Canonical SMILES
    except Exception:
        return None


def population_diversity(population: list) -> float:
    """
    Compute population diversity as fraction of unique SMILES.
    Returns value in [0, 1]. Higher = more diverse.
    """
    smiles_set = set()
    for sel in population:
        smi = selfies_to_smiles(sel)
        if smi is not None:
            smiles_set.add(smi)
    if len(population) == 0:
        return 0.0
    return len(smiles_set) / len(population)
