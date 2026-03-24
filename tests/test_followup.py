import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from followup import (
    build_covalent_geometry_payload,
    build_selectivity_payload,
    compute_covalent_geometry_metrics,
    export_candidates_from_db,
    infer_reactive_geometry,
)
from ledger import init_database, insert_molecule_events, register_run
from provenance import build_run_record, sha256_file


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.db_path = self.root / "results.db"
        self.config_path = self.root / "config.yaml"
        self.fragment_path = self.root / "fragments.pkl"
        self.receptor_path = self.root / "receptor.pdbqt"
        self.benchmark_path = self.root / "reference_scores.json"

        self.config_path.write_text(
            json.dumps(
                {
                    "target": {"name": "KRAS_G12C", "pdb_id": "6OIM"},
                    "binding_site": {
                        "center_x": 0.0,
                        "center_y": 0.0,
                        "center_z": 0.0,
                        "size_x": 10.0,
                        "size_y": 10.0,
                        "size_z": 10.0,
                    },
                    "docking": {"exhaustiveness": 8},
                }
            ),
            encoding="utf-8",
        )
        self.fragment_path.write_bytes(b"fragment-library")
        self.receptor_path.write_text("RECEPTOR", encoding="utf-8")
        self.benchmark_path.write_text(
            json.dumps({"metadata": {}, "scores": {"sotorasib": {}}}),
            encoding="utf-8",
        )

        init_database(str(self.db_path))
        run_record = build_run_record(
            run_id="test-run",
            seed=11,
            config_path=str(self.config_path),
            fragment_path=str(self.fragment_path),
            receptor_path=str(self.receptor_path),
            benchmark_path=str(self.benchmark_path),
            snapshot_dir=str(self.root / "snapshots" / "test-run"),
            worker_seeds={0: 11},
            status="running",
        )
        register_run(str(self.db_path), run_record)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_export_candidates_from_db_returns_ranked_panel(self):
        insert_molecule_events(
            str(self.db_path),
            [
                {
                    "run_id": "test-run",
                    "worker_id": 0,
                    "cycle_id": 0,
                    "generation_id": 0,
                    "event_status": "scored_positive",
                    "smiles": "CCO",
                    "composite_score": 0.9,
                    "docking_score": -8.1,
                    "qed": 0.5,
                    "sa_score": 3.0,
                    "mw": 46.0,
                },
                {
                    "run_id": "test-run",
                    "worker_id": 0,
                    "cycle_id": 1,
                    "generation_id": 0,
                    "event_status": "scored_positive",
                    "smiles": "CCN",
                    "composite_score": 0.8,
                    "docking_score": -7.1,
                    "qed": 0.4,
                    "sa_score": 2.5,
                    "mw": 45.0,
                },
                {
                    "run_id": "test-run",
                    "worker_id": 0,
                    "cycle_id": 2,
                    "generation_id": 0,
                    "event_status": "scored_nonpositive",
                    "smiles": "CCC",
                    "composite_score": 0.1,
                    "docking_score": -4.5,
                    "qed": 0.3,
                    "sa_score": 3.5,
                    "mw": 44.0,
                },
            ],
        )

        payload = export_candidates_from_db(str(self.db_path), "test-run", top_n=2, min_composite=0.5)

        self.assertEqual(payload["run"]["run_id"], "test-run")
        self.assertEqual(len(payload["candidates"]), 2)
        self.assertEqual(payload["candidates"][0]["smiles"], "CCO")
        self.assertEqual(payload["candidates"][1]["smiles"], "CCN")

    def test_build_selectivity_payload_uses_primary_vs_off_target_delta(self):
        candidates = {
            "generated_at": "2026-03-23T00:00:00Z",
            "run": {"run_id": "test-run", "target_name": "KRAS_G12C"},
            "candidates": [
                {"rank": 1, "candidate_slug": "rank_001_x", "smiles": "CCO", "composite_score": 0.9, "docking_score": -8.0},
            ],
        }
        targets = [
            {"target_name": "KRAS_G12C", "config_path": "/tmp/g12c.yaml", "receptor_path": "/tmp/g12c.pdbqt", "center": (0, 0, 0), "box_size": (1, 1, 1), "exhaustiveness": 8},
            {"target_name": "KRAS_WT", "config_path": "/tmp/wt.yaml", "receptor_path": "/tmp/wt.pdbqt", "center": (0, 0, 0), "box_size": (1, 1, 1), "exhaustiveness": 8},
        ]

        def fake_score(smiles, receptor_path, center, box_size, exhaustiveness=32, random_seed=0):
            docking = -8.5 if receptor_path.endswith("g12c.pdbqt") else -7.0
            return {
                "composite_score": 0.9 if receptor_path.endswith("g12c.pdbqt") else 0.6,
                "docking_score": docking,
                "qed": 0.4,
                "sa_score": 3.0,
                "mw": 46.0,
                "warhead_type": None,
                "has_warhead": False,
            }

        payload = build_selectivity_payload(candidates, targets, scorer=fake_score)

        entry = payload["candidates"][0]
        self.assertEqual(entry["best_off_target_name"], "KRAS_WT")
        self.assertAlmostEqual(entry["best_off_target_docking"], -7.0)
        self.assertAlmostEqual(entry["docking_delta_off_target_minus_primary"], 1.5)

    @unittest.skipUnless(importlib.util.find_spec("rdkit") is not None, "RDKit is required for warhead matching")
    def test_infer_reactive_geometry_identifies_acrylamide_like_warhead(self):
        geometry = infer_reactive_geometry("C=CC(=O)N")
        self.assertIsNotNone(geometry)
        self.assertEqual(geometry["warhead_type"], "acrylamide")
        self.assertEqual(geometry["attack_atom_serial_guess"], 1)
        self.assertEqual(geometry["reference_atom_serial_guess"], 2)

    def test_compute_covalent_geometry_metrics_measures_distance_and_angle(self):
        receptor = self.root / "receptor_check.pdbqt"
        pose = self.root / "pose_check.pdbqt"
        receptor.write_text(
            "ATOM      1  SG  CYS A  12       0.000   0.000   0.000  0.00  0.00    0.000 S\nEND\n",
            encoding="utf-8",
        )
        pose.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.000   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        metrics = compute_covalent_geometry_metrics(
            receptor_pdbqt=str(receptor),
            pose_pdbqt=str(pose),
            attack_serial=1,
            reference_serial=2,
        )

        self.assertAlmostEqual(metrics["sg_distance"], 3.0)
        self.assertAlmostEqual(metrics["approach_angle_degrees"], 180.0)

    def test_compute_covalent_geometry_metrics_can_fallback_to_clean_structure(self):
        receptor = self.root / "receptor_bad_labels.pdbqt"
        structure = self.root / "receptor_clean.pdb"
        pose = self.root / "pose_check_fallback.pdbqt"
        receptor.write_text(
            "ATOM      1  S93 LIG A   1       0.000   0.000   0.000  0.00  0.00    0.000 S\nEND\n",
            encoding="utf-8",
        )
        structure.write_text(
            "ATOM     93  SG  CYS A  12       0.000   0.000   0.000  1.00 26.89          S\nEND\n",
            encoding="utf-8",
        )
        pose.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.000   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        metrics = compute_covalent_geometry_metrics(
            receptor_pdbqt=str(receptor),
            receptor_structure_path=str(structure),
            pose_pdbqt=str(pose),
            attack_serial=1,
            reference_serial=2,
        )

        self.assertAlmostEqual(metrics["sg_distance"], 3.0)
        self.assertAlmostEqual(metrics["approach_angle_degrees"], 180.0)

    def test_build_covalent_geometry_payload_marks_geometry_pass(self):
        receptor = self.root / "receptor_eval.pdbqt"
        pose = self.root / "pose_eval.pdbqt"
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

        payload = build_covalent_geometry_payload(
            {
                "run": {"run_id": "test-run"},
                "target": {"receptor_path": str(receptor)},
                "results": [
                    {
                        "rank": 1,
                        "candidate_slug": "rank_001_x",
                        "smiles": "C=CC(=O)N",
                        "status": "redocked",
                        "pose_path": str(pose),
                        "reactive_geometry": {"attack_atom_serial_guess": 1, "reference_atom_serial_guess": 2},
                    }
                ],
            },
            max_distance=4.0,
            min_angle=120.0,
        )

        result = payload["results"][0]
        self.assertEqual(result["status"], "evaluated")
        self.assertTrue(result["passes_geometry"])

    def test_build_covalent_geometry_payload_uses_target_reactive_site(self):
        receptor = self.root / "receptor_site_eval.pdbqt"
        pose = self.root / "pose_site_eval.pdbqt"
        receptor.write_text(
            "\n".join(
                [
                    "ATOM      1  SG  CYS A  13       0.000   0.000   0.000  0.00  0.00    0.000 S",
                    "ATOM      2  SG  CYS A  12      20.000   0.000   0.000  0.00  0.00    0.000 S",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        pose.write_text(
            "\n".join(
                [
                    "ATOM      1  C1  LIG A   1       3.000   0.000   0.000  0.00  0.00    0.000 C",
                    "ATOM      2  C2  LIG A   1       4.000   0.000   0.000  0.00  0.00    0.000 C",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        payload = build_covalent_geometry_payload(
            {
                "run": {"run_id": "test-run"},
                "target": {
                    "receptor_path": str(receptor),
                    "reactive_site": {"residue_name": "CYS", "residue_number": 13, "atom_name": "SG"},
                },
                "results": [
                    {
                        "rank": 1,
                        "candidate_slug": "rank_001_x",
                        "smiles": "C=CC(=O)N",
                        "status": "redocked",
                        "pose_path": str(pose),
                        "reactive_geometry": {"attack_atom_serial_guess": 1, "reference_atom_serial_guess": 2},
                    }
                ],
            },
            max_distance=4.0,
            min_angle=120.0,
        )

        result = payload["results"][0]
        self.assertEqual(result["status"], "evaluated")
        self.assertAlmostEqual(result["sg_distance"], 3.0)
        self.assertEqual(payload["thresholds"]["residue_number"], 13)


if __name__ == "__main__":
    unittest.main()
