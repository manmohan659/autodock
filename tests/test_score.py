import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from score import (
    SCORING_VERSION_LEGACY,
    SCORING_VERSION_POSE_AWARE,
    _map_query_coords_to_pdbqt_serials,
    compute_composite_score,
    compute_orientation_score,
    compute_reference_pose_score,
    evaluate_pose_panel,
    prepare_ligand_for_docking,
)
import score as score_module


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_map_query_coords_to_pdbqt_serials_uses_exact_coordinate_match(self):
        ligand = self.root / "ligand_input.pdbqt"
        ligand.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       1.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       2.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      3  O1  LIG A   1       3.000   0.000   0.000  0.00  0.00    0.000 O",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        mapping = _map_query_coords_to_pdbqt_serials(
            [(7, (1.0, 0.0, 0.0)), (9, (2.0, 0.0, 0.0))],
            ligand,
        )

        self.assertEqual(mapping[7]["serial"], 1)
        self.assertEqual(mapping[9]["serial"], 2)
        self.assertAlmostEqual(mapping[7]["distance"], 0.0)

    def test_compute_orientation_score_zeroes_out_invalid_geometry(self):
        self.assertEqual(compute_orientation_score(5.1, 135.0), 0.0)
        self.assertEqual(compute_orientation_score(3.2, 80.0), 0.0)
        self.assertGreater(compute_orientation_score(3.2, 140.0), 0.0)

    def test_compute_reference_pose_score_rewards_local_overlap(self):
        good = compute_reference_pose_score(
            mean_nearest_reference_distance=0.5,
            centroid_distance=0.8,
            fraction_atoms_within_2A=1.0,
            fraction_atoms_within_3A=1.0,
        )
        bad = compute_reference_pose_score(
            mean_nearest_reference_distance=3.5,
            centroid_distance=6.0,
            fraction_atoms_within_2A=0.0,
            fraction_atoms_within_3A=0.1,
        )
        self.assertGreater(good, bad)

    def test_pose_aware_selection_prefers_attack_ready_pose_over_better_raw_dock(self):
        receptor = self.root / "receptor.pdbqt"
        pose_far = self.root / "pose_far.pdbqt"
        pose_close = self.root / "pose_close.pdbqt"
        receptor.write_text(
            "ATOM      1  SG  CYS A  12       0.000   0.000   0.000  0.00  0.00    0.000 S\nEND\n",
            encoding="utf-8",
        )
        pose_far.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       8.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       9.000   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        pose_close.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.100   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.100   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        panel = evaluate_pose_panel(
            pose_records=[
                {"pose_rank": 1, "pose_path": str(pose_far), "docking_score": -9.2},
                {"pose_rank": 2, "pose_path": str(pose_close), "docking_score": -8.0},
            ],
            receptor_pdbqt=str(receptor),
            reactive_geometry={"attack_atom_serial": 1, "reference_atom_serial": 2, "mapping_status": "exact_coordinate_match"},
            reactive_site={"residue_name": "CYS", "residue_number": 12, "atom_name": "SG"},
            scoring_version=SCORING_VERSION_POSE_AWARE,
        )

        self.assertEqual(panel["selected_pose_rank"], 2)
        self.assertGreater(panel["orientation_score"], 0.0)
        self.assertAlmostEqual(panel["docking_score"], -8.0)

    def test_pose_aware_selection_ignores_non_exact_mapping_guesses(self):
        receptor = self.root / "receptor_guess_only.pdbqt"
        pose = self.root / "pose_guess_only.pdbqt"
        receptor.write_text(
            "ATOM      1  SG  CYS A  12       0.000   0.000   0.000  0.00  0.00    0.000 S\nEND\n",
            encoding="utf-8",
        )
        pose.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.100   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.100   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        panel = evaluate_pose_panel(
            pose_records=[{"pose_rank": 1, "pose_path": str(pose), "docking_score": -8.0}],
            receptor_pdbqt=str(receptor),
            reactive_geometry={
                "attack_atom_serial_guess": 1,
                "reference_atom_serial_guess": 2,
                "mapping_status": "mapping_failed",
            },
            reactive_site={"residue_name": "CYS", "residue_number": 12, "atom_name": "SG"},
            scoring_version=SCORING_VERSION_POSE_AWARE,
        )

        self.assertEqual(panel["mapping_status"], "mapping_failed")
        self.assertEqual(panel["orientation_score"], 0.0)
        self.assertIsNone(panel["sg_distance"])
        self.assertIsNone(panel["attack_atom_serial"])

    def test_pose_aware_selection_accepts_config_dicts_with_weight_fields(self):
        receptor = self.root / "receptor_weighted_params.pdbqt"
        pose = self.root / "pose_weighted_params.pdbqt"
        receptor.write_text(
            "ATOM      1  SG  CYS A  12       0.000   0.000   0.000  0.00  0.00    0.000 S\nEND\n",
            encoding="utf-8",
        )
        pose.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.100   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.100   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        panel = evaluate_pose_panel(
            pose_records=[{"pose_rank": 1, "pose_path": str(pose), "docking_score": -8.0}],
            receptor_pdbqt=str(receptor),
            reactive_geometry={"attack_atom_serial": 1, "reference_atom_serial": 2, "mapping_status": "exact_coordinate_match"},
            reactive_site={"residue_name": "CYS", "residue_number": 12, "atom_name": "SG"},
            scoring_version=SCORING_VERSION_POSE_AWARE,
            orientation_params={"weight": 2.5, "max_sg_distance": 4.0},
            reference_pose_params={"weight": 0.5, "max_mean_nearest_reference_distance": 3.0},
        )

        self.assertEqual(panel["selected_pose_rank"], 1)
        self.assertGreater(panel["orientation_score"], 0.0)

    def test_pose_aware_composite_penalizes_missing_orientation(self):
        legacy = compute_composite_score(
            -8.5,
            0.6,
            2.5,
            0,
            0.1,
            350.0,
            True,
            "acrylamide",
            "C=CC(=O)NCC",
            scoring_version=SCORING_VERSION_LEGACY,
        )
        pose_aware = compute_composite_score(
            -8.5,
            0.6,
            2.5,
            0,
            0.1,
            350.0,
            True,
            "acrylamide",
            "C=CC(=O)NCC",
            scoring_version=SCORING_VERSION_POSE_AWARE,
            orientation_score=0.0,
            reference_pose_score=0.8,
        )
        self.assertLess(pose_aware, legacy)

    def test_score_molecule_pose_aware_uses_pose_panel_metrics(self):
        props = {
            "qed": 0.62,
            "sa_score": 2.4,
            "mw": 320.0,
            "has_warhead": True,
            "warhead_type": "acrylamide",
            "lipinski_violations": 0,
        }
        prepared = {
            "ligand_input_path": str(self.root / "ligand.pdbqt"),
            "reactive_geometry": {
                "attack_atom_serial": 11,
                "reference_atom_serial": 12,
                "mapping_status": "exact_coordinate_match",
            },
        }
        pose_panel = {
            "docking_score": -8.1,
            "selected_pose_rank": 3,
            "pose_count": 9,
            "orientation_score": 0.84,
            "reference_pose_score": 0.55,
            "sg_distance": 3.2,
            "approach_angle_degrees": 150.0,
            "mapping_status": "exact_coordinate_match",
            "attack_atom_serial": 11,
            "reference_atom_serial": 12,
            "attack_mapping_distance": 0.02,
            "reference_mapping_distance": 0.03,
        }

        with (
            mock.patch.object(score_module, "compute_properties", return_value=props),
            mock.patch.object(score_module, "prepare_ligand_for_docking", return_value=prepared),
            mock.patch.object(
                score_module,
                "dock_prepared_ligand",
                autospec=True,
                return_value={"pose_records": [{"pose_rank": 3, "pose_path": "/tmp/pose.pdbqt", "docking_score": -8.1}]},
            ) as dock_mock,
            mock.patch.object(score_module, "evaluate_pose_panel", return_value=pose_panel),
            mock.patch.object(score_module, "_resolve_reference_context", return_value={"atoms": []}),
            mock.patch.object(score_module, "predict_herg_toxicity", return_value=0.1),
            mock.patch.object(score_module, "compute_warhead_score", return_value=1.0),
        ):
            result = score_module.score_molecule(
                "C=CC(=O)NCC",
                "receptor.pdbqt",
                (0.0, 0.0, 0.0),
                (10.0, 10.0, 10.0),
                scoring_version=SCORING_VERSION_POSE_AWARE,
                num_modes=9,
                reactive_site={"residue_name": "CYS", "residue_number": 12, "atom_name": "SG"},
                receptor_structure_path="receptor_clean.pdb",
                reference_ligand_resname="MOV",
            )

        self.assertEqual(dock_mock.call_args.kwargs["exhaustiveness"], 32)
        self.assertEqual(dock_mock.call_args.kwargs["random_seed"], 0)
        self.assertEqual(dock_mock.call_args.kwargs["num_modes"], 9)
        self.assertTrue(dock_mock.call_args.kwargs["output_path"].endswith("docked_poses.pdbqt"))
        self.assertIsNotNone(result)
        self.assertEqual(result["selected_pose_rank"], 3)
        self.assertEqual(result["pose_count"], 9)
        self.assertAlmostEqual(result["orientation_score"], 0.84)
        self.assertAlmostEqual(result["reference_pose_score"], 0.55)
        self.assertAlmostEqual(result["sg_distance"], 3.2)
        self.assertEqual(result["mapping_status"], "exact_coordinate_match")
        self.assertGreater(result["composite_score"], 0.0)

    def test_resolve_reference_context_uses_keyword_residue_name(self):
        with mock.patch.object(
            score_module,
            "load_reference_ligand_context",
            autospec=True,
            return_value={"atoms": [{"name": "C1", "x": 0.0, "y": 0.0, "z": 0.0}]},
        ) as loader:
            resolved = score_module._resolve_reference_context(
                receptor_structure_path="/tmp/reference.pdb",
                reference_ligand_resname="MOV",
            )

        loader.assert_called_once_with("/tmp/reference.pdb", residue_name="MOV")
        self.assertIsNotNone(resolved)

    @unittest.skipUnless(
        importlib.util.find_spec("rdkit") is not None and importlib.util.find_spec("meeko") is not None,
        "RDKit and Meeko are required for ligand preparation",
    )
    def test_prepare_ligand_for_docking_returns_exact_reactive_serials(self):
        ligand_path = self.root / "prepared_ligand.pdbqt"
        prepared = prepare_ligand_for_docking("C=CC(=O)NCC", str(ligand_path), random_seed=7)

        self.assertIsNotNone(prepared)
        self.assertTrue(ligand_path.exists())
        self.assertEqual(prepared["mapping_status"], "exact_coordinate_match")
        self.assertIsNotNone(prepared["reactive_geometry"]["attack_atom_serial"])


if __name__ == "__main__":
    unittest.main()
