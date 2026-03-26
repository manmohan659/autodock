import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from ledger import init_database, insert_cycle, insert_molecule_events, register_run
from provenance import build_run_record, scoring_code_hash, sha256_file
from reporting import build_run_report_data, validate_report_payload


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.db_path = self.root / "results.db"
        self.config_path = self.root / "config.yaml"
        self.fragment_path = self.root / "fragments.pkl"
        self.receptor_path = self.root / "receptor.pdbqt"
        self.benchmark_path = self.root / "reference_scores.json"

        self.config_path.write_text("target: {name: KRAS_G12C}\n", encoding="utf-8")
        self.fragment_path.write_bytes(b"fragment-library")
        self.receptor_path.write_text("RECEPTOR", encoding="utf-8")
        self.benchmark_path.write_text(
            json.dumps(
                {
                    "metadata": {
                        "config_hash": sha256_file(self.config_path),
                        "scoring_code_hash": scoring_code_hash(),
                        "receptor_hash": sha256_file(self.receptor_path),
                        "git_sha": "deadbeef",
                    },
                    "scores": {
                        "sotorasib": {
                            "smiles": "C=CC(=O)N1CCNCC1",
                            "composite_score": 0.61,
                            "docking_score": -7.4,
                            "qed": 0.359,
                        },
                        "adagrasib": {
                            "smiles": "C=C(F)C(=O)N1CCNCC1",
                            "composite_score": 0.58,
                            "docking_score": -7.7,
                            "qed": 0.358,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )

        init_database(str(self.db_path))
        run_record = build_run_record(
            run_id="test-run",
            seed=7,
            config_path=str(self.config_path),
            fragment_path=str(self.fragment_path),
            receptor_path=str(self.receptor_path),
            benchmark_path=str(self.benchmark_path),
            snapshot_dir=str(self.root / "snapshots" / "test-run"),
            worker_seeds={0: 7},
            status="running",
        )
        register_run(str(self.db_path), run_record)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_best_per_run_uses_highest_event_score(self):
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
                    "selfies": "[C][C][O]",
                    "composite_score": 0.5,
                    "docking_score": -7.0,
                    "qed": 0.4,
                    "sa_score": 3.0,
                    "mw": 46.0,
                    "selected_pose_rank": 1,
                    "pose_count": 3,
                    "orientation_score": 0.35,
                    "reference_pose_score": 0.4,
                    "sg_distance": 4.2,
                    "approach_angle_degrees": 88.0,
                    "mapping_status": "exact_coordinate_match",
                },
                {
                    "run_id": "test-run",
                    "worker_id": 0,
                    "cycle_id": 1,
                    "generation_id": 2,
                    "event_status": "scored_positive",
                    "smiles": "CCO",
                    "selfies": "[C][C][O]",
                    "composite_score": 0.9,
                    "docking_score": -8.9,
                    "qed": 0.7,
                    "sa_score": 2.0,
                    "mw": 46.0,
                    "selected_pose_rank": 2,
                    "pose_count": 9,
                    "orientation_score": 0.91,
                    "reference_pose_score": 0.78,
                    "sg_distance": 3.2,
                    "approach_angle_degrees": 152.0,
                    "mapping_status": "exact_coordinate_match",
                },
                {
                    "run_id": "test-run",
                    "worker_id": 0,
                    "cycle_id": 1,
                    "generation_id": 2,
                    "event_status": "filtered_pre_dock",
                    "smiles": "CCN",
                    "selfies": "[C][C][N]",
                    "composite_score": float("-inf"),
                    "mw": 45.0,
                },
            ],
        )
        insert_cycle(
            str(self.db_path),
            run_id="test-run",
            worker_id=0,
            cycle_id=1,
            seed=7,
            generations=2,
            molecules_scored=2,
            molecules_docked=1,
            best_score=0.9,
            best_smiles="CCO",
            diversity=0.5,
            wall_time=12.3,
        )

        report = build_run_report_data(str(self.db_path), "test-run")
        self.assertEqual(report["summary"]["total_event_count"], 3)
        self.assertEqual(report["summary"]["total_scored_events"], 3)
        self.assertEqual(report["summary"]["total_docking_events"], 2)
        self.assertEqual(report["summary"]["orientation_evaluated_count"], 2)
        self.assertEqual(report["summary"]["geometry_ready_count"], 1)
        self.assertEqual(report["summary"]["best_smiles"], "CCO")
        self.assertEqual(report["summary"]["best_composite_score"], 0.9)
        self.assertEqual(report["summary"]["best_orientation_score"], 0.91)
        self.assertEqual(report["top_hits"][0]["composite"], 0.9)
        self.assertEqual(report["top_hits"][0]["selected_pose_rank"], 2)
        self.assertEqual(report["top_hits"][0]["pose_count"], 9)
        self.assertEqual(report["top_hits"][0]["mapping_status"], "exact_coordinate_match")
        self.assertEqual(report["summary"]["unique_canonical_smiles"], 2)
        self.assertEqual(validate_report_payload(report), [])

    def test_validate_report_payload_catches_summary_drift(self):
        report = {
            "run": {"run_id": "x", "config_hash": "a", "scoring_code_hash": "s", "receptor_hash": "b"},
            "summary": {
                "best_composite_score": 0.1,
                "best_smiles": "foo",
                "legacy_failure_sentinel_count": 0,
            },
            "benchmarks": {"metadata": {"config_hash": "a", "scoring_code_hash": "s", "receptor_hash": "b"}, "scores": {"sotorasib": {}}},
            "top_hits": [{"smiles": "bar", "composite": 0.2}],
        }
        errors = validate_report_payload(report)
        self.assertTrue(any("best_composite_score" in item for item in errors))
        self.assertTrue(any("best_smiles" in item for item in errors))


if __name__ == "__main__":
    unittest.main()
