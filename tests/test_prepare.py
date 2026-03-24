import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_ROOT))

from prepare import _simple_pdb_to_pdbqt, _validate_receptor_pdbqt


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

    def tearDown(self):
        self.tmpdir.cleanup()

    @unittest.skipUnless(importlib.util.find_spec("rdkit") is not None, "RDKit is required for fallback receptor conversion")
    def test_simple_pdb_to_pdbqt_preserves_residue_metadata(self):
        pdb_path = self.root / "mini_receptor.pdb"
        pdbqt_path = self.root / "mini_receptor.pdbqt"
        pdb_path.write_text(
            "\n".join(
                [
                    "ATOM      1  N   GLY A   0      25.852  18.399   6.349  1.00 26.33           N",
                    "ATOM      2  CA  GLY A   0      25.417  17.671   5.132  1.00 25.60           C",
                    "ATOM      3  C   GLY A   0      24.080  16.992   5.343  1.00 25.10           C",
                    "ATOM      4  O   GLY A   0      23.337  17.337   6.257  1.00 24.32           O",
                    "ATOM      5  N   CYS A  12      -8.102  -4.165   0.872  1.00 25.50           N",
                    "ATOM      6  CA  CYS A  12      -7.001  -3.501   0.201  1.00 25.50           C",
                    "ATOM      7  CB  CYS A  12      -6.559  -4.164  -1.112  1.00 25.50           C",
                    "ATOM      8  SG  CYS A  12      -6.344  -3.260   0.409  1.00 26.89           S",
                    "TER",
                    "END",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        _simple_pdb_to_pdbqt(str(pdb_path), str(pdbqt_path))

        text = pdbqt_path.read_text(encoding="utf-8")
        self.assertIn(" SG  CYS A  12", text)
        self.assertIn(" CA  GLY A   0", text)

    def test_validate_receptor_pdbqt_rejects_collapsed_metadata(self):
        pdbqt_path = self.root / "collapsed_receptor.pdbqt"
        lines = [
            f"ATOM  {idx:5d}  C{idx % 10:<2d} LIG A   1    {float(idx):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00    +0.000 C"
            for idx in range(1, 121)
        ]
        pdbqt_path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "collapsed residue metadata"):
            _validate_receptor_pdbqt(str(pdbqt_path))

    def test_validate_receptor_pdbqt_requires_expected_site_atom(self):
        pdbqt_path = self.root / "site_check_receptor.pdbqt"
        lines = []
        for idx in range(1, 13):
            lines.append(
                f"ATOM  {idx:5d}  CA  GLY A{idx:4d}    {float(idx):8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00    +0.000 C"
            )
        pdbqt_path.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")

        with self.assertRaisesRegex(RuntimeError, "missing expected site atom"):
            _validate_receptor_pdbqt(
                str(pdbqt_path),
                site_check={"residue_name": "CYS", "residue_number": 12, "atom_name": "SG"},
            )


if __name__ == "__main__":
    unittest.main()
