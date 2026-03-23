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
MAX_ELITES_PER_SCAFFOLD = 2   # Prevent one scaffold family from monopolizing elites
SCAFFOLD_RARITY_BONUS = 0.05  # Small boost for underrepresented scaffold families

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
    scaffold_keys = _population_scaffold_keys(population)

    # Keep elites, but cap how many come from any one scaffold family.
    new_population = _select_scaffold_balanced_elites(
        population, scores, n_elite, scaffold_keys=scaffold_keys
    )

    # Generate offspring
    while len(new_population) < pop_size - n_fresh:
        if random.random() < CROSSOVER_RATE:
            p1_idx = scaffold_aware_tournament_select(
                population, scores, scaffold_keys=scaffold_keys
            )
            p2_idx = scaffold_aware_tournament_select(
                population, scores, scaffold_keys=scaffold_keys
            )
            child = crossover_selfies(population[p1_idx], population[p2_idx])
        else:
            p_idx = scaffold_aware_tournament_select(
                population, scores, scaffold_keys=scaffold_keys
            )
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
# Scaffold diversity helpers
# ---------------------------------------------------------------------------

def get_scaffold(smiles: str) -> str:
    """
    Get Murcko scaffold (core ring system) of a molecule.
    Standard method: Bemis & Murcko, J Med Chem 39:2887-2893 (1996).
    For acyclic molecules, fall back to canonical SMILES so they do not all
    collapse into one empty scaffold bucket.
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold_smiles = Chem.MolToSmiles(scaffold)
        if scaffold_smiles:
            return scaffold_smiles
        return f"acyclic:{Chem.MolToSmiles(mol)}"
    except Exception:
        return ""


def _population_scaffold_keys(population: list) -> list:
    """Map each individual to a scaffold bucket used for diversity-aware selection."""
    scaffold_keys = []
    for idx, sel in enumerate(population):
        smiles = selfies_to_smiles(sel)
        scaffold = get_scaffold(smiles) if smiles is not None else ""
        scaffold_keys.append(scaffold or f"invalid:{idx}")
    return scaffold_keys


def _select_scaffold_balanced_elites(population: list, scores: list, n_elite: int,
                                     scaffold_keys: list = None) -> list:
    """
    Keep the top molecules while capping duplicates from the same scaffold family.
    If the cap is too strict for the available chemistry, fill the remainder by score.
    """
    if scaffold_keys is None:
        scaffold_keys = _population_scaffold_keys(population)

    sorted_indices = sorted(range(len(population)), key=lambda i: scores[i], reverse=True)
    scaffold_counts = {}
    selected = []
    selected_set = set()

    for idx in sorted_indices:
        scaffold = scaffold_keys[idx]
        if scaffold_counts.get(scaffold, 0) >= MAX_ELITES_PER_SCAFFOLD:
            continue
        scaffold_counts[scaffold] = scaffold_counts.get(scaffold, 0) + 1
        selected.append(population[idx])
        selected_set.add(idx)
        if len(selected) == n_elite:
            return selected

    for idx in sorted_indices:
        if idx in selected_set:
            continue
        selected.append(population[idx])
        if len(selected) == n_elite:
            break

    return selected


def scaffold_aware_tournament_select(population: list, scores: list,
                                     k: int = TOURNAMENT_SIZE,
                                     scaffold_keys: list = None) -> int:
    """
    Tournament selection with a small bonus for underrepresented scaffolds.
    The bonus is intentionally small so docking score remains the primary signal.
    """
    if scaffold_keys is None:
        scaffold_keys = _population_scaffold_keys(population)

    scaffold_counts = {}
    for scaffold in scaffold_keys:
        scaffold_counts[scaffold] = scaffold_counts.get(scaffold, 0) + 1

    candidates = random.sample(range(len(population)), min(k, len(population)))

    def adjusted_score(idx: int) -> tuple:
        scaffold = scaffold_keys[idx]
        rarity_bonus = SCAFFOLD_RARITY_BONUS / scaffold_counts[scaffold]
        return (scores[idx] + rarity_bonus, scores[idx])

    return max(candidates, key=adjusted_score)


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
