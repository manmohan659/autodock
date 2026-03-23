import json
import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from provenance import build_run_record, refresh_snapshot_manifest, sha256_file


class ProvenanceTests(unittest.TestCase):
    def test_refresh_snapshot_manifest_copies_core_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "results.db"
            config_path = root / "config.yaml"
            fragment_path = root / "fragments.pkl"
            receptor_path = root / "receptor.pdbqt"
            benchmark_path = root / "reference_scores.json"
            report_path = root / "report.json"

            db_path.write_bytes(b"db")
            config_path.write_text("config", encoding="utf-8")
            fragment_path.write_bytes(b"fragments")
            receptor_path.write_text("receptor", encoding="utf-8")
            benchmark_path.write_text(json.dumps({"metadata": {}, "scores": {"sotorasib": {}}}), encoding="utf-8")
            report_path.write_text("{}", encoding="utf-8")

            run_record = build_run_record(
                run_id="run-a",
                seed=3,
                config_path=str(config_path),
                fragment_path=str(fragment_path),
                receptor_path=str(receptor_path),
                benchmark_path=str(benchmark_path),
                snapshot_dir=str(root / "snapshots" / "run-a"),
                worker_seeds={0: 3},
                status="running",
            )

            manifest = refresh_snapshot_manifest(
                snapshot_dir=str(root / "snapshots" / "run-a"),
                run_record=run_record,
                db_path=str(db_path),
                extra_artifacts=[("report_json", str(report_path))],
            )

            manifest_path = Path(manifest["manifest_path"])
            self.assertTrue(manifest_path.exists())
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            labels = {item["label"] for item in parsed["artifacts"]}
            self.assertIn("results_db", labels)
            self.assertIn("config", labels)
            self.assertIn("fragment_library", labels)
            self.assertIn("receptor_pdbqt", labels)
            self.assertIn("benchmark_manifest", labels)
            self.assertIn("report_json", labels)
            self.assertEqual(manifest["manifest_hash"], sha256_file(manifest_path))


if __name__ == "__main__":
    unittest.main()
