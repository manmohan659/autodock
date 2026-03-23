import importlib.util
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path


SEARCH_PATH = Path(__file__).resolve().parents[1] / "src" / "search.py"
STUBBED_MODULES = [
    "selfies",
    "rdkit",
    "rdkit.Chem",
    "rdkit.Chem.Scaffolds",
    "rdkit.Chem.Scaffolds.MurckoScaffold",
]


@contextmanager
def load_search_module():
    backups = {name: sys.modules.get(name) for name in STUBBED_MODULES}

    selfies_mod = types.ModuleType("selfies")
    selfies_mod.split_selfies = lambda s: [s] if s else []
    selfies_mod.decoder = lambda s: s

    chem_mod = types.ModuleType("rdkit.Chem")
    chem_mod.MolFromSmiles = lambda s: s if s is not None else None
    chem_mod.MolToSmiles = lambda mol: mol
    chem_mod.AllChem = types.SimpleNamespace()
    chem_mod.Descriptors = types.SimpleNamespace()

    murcko_mod = types.ModuleType("rdkit.Chem.Scaffolds.MurckoScaffold")
    murcko_mod.GetScaffoldForMol = lambda mol: mol

    scaffolds_mod = types.ModuleType("rdkit.Chem.Scaffolds")
    scaffolds_mod.MurckoScaffold = murcko_mod

    rdkit_mod = types.ModuleType("rdkit")
    rdkit_mod.Chem = chem_mod

    sys.modules["selfies"] = selfies_mod
    sys.modules["rdkit"] = rdkit_mod
    sys.modules["rdkit.Chem"] = chem_mod
    sys.modules["rdkit.Chem.Scaffolds"] = scaffolds_mod
    sys.modules["rdkit.Chem.Scaffolds.MurckoScaffold"] = murcko_mod

    spec = importlib.util.spec_from_file_location("search_under_test", SEARCH_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    try:
        yield module
    finally:
        sys.modules.pop("search_under_test", None)
        for name, previous in backups.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


class SearchStrategyTests(unittest.TestCase):
    def test_balanced_elites_cap_repeated_scaffolds(self):
        with load_search_module() as search:
            search.MAX_ELITES_PER_SCAFFOLD = 1
            search.selfies_to_smiles = lambda s: s
            search.get_scaffold = lambda s: {
                "lead_a1": "A",
                "lead_a2": "A",
                "lead_b1": "B",
                "lead_c1": "C",
            }[s]

            population = ["lead_a1", "lead_a2", "lead_b1", "lead_c1"]
            scores = [0.99, 0.98, 0.97, 0.96]

            elites = search._select_scaffold_balanced_elites(population, scores, 3)

            self.assertEqual(elites, ["lead_a1", "lead_b1", "lead_c1"])

    def test_balanced_elites_fall_back_to_score_when_population_is_narrow(self):
        with load_search_module() as search:
            search.MAX_ELITES_PER_SCAFFOLD = 1
            search.selfies_to_smiles = lambda s: s
            search.get_scaffold = lambda s: "A"

            population = ["lead_a1", "lead_a2", "lead_a3"]
            scores = [0.99, 0.95, 0.90]

            elites = search._select_scaffold_balanced_elites(population, scores, 2)

            self.assertEqual(elites, ["lead_a1", "lead_a2"])

    def test_tournament_selection_prefers_rare_scaffold_when_scores_are_close(self):
        with load_search_module() as search:
            search.SCAFFOLD_RARITY_BONUS = 0.06
            search.selfies_to_smiles = lambda s: s
            search.get_scaffold = lambda s: {
                "lead_a1": "A",
                "lead_a2": "A",
                "lead_b1": "B",
            }[s]

            population = ["lead_a1", "lead_a2", "lead_b1"]
            scores = [0.80, 0.79, 0.79]
            original_sample = search.random.sample
            search.random.sample = lambda seq, k: [0, 1, 2]
            try:
                selected = search.scaffold_aware_tournament_select(population, scores, k=3)
            finally:
                search.random.sample = original_sample

            self.assertEqual(selected, 2)

    def test_get_scaffold_uses_canonical_fallback_for_acyclic_molecules(self):
        with load_search_module() as search:
            murcko = sys.modules["rdkit.Chem.Scaffolds"].MurckoScaffold
            murcko.GetScaffoldForMol = lambda mol: ""

            self.assertEqual(search.get_scaffold("CCO"), "acyclic:CCO")


if __name__ == "__main__":
    unittest.main()
