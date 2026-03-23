import unittest
from pathlib import Path


README_PATH = Path(__file__).resolve().parents[1] / "README.md"


class ReadmeClaimTests(unittest.TestCase):
    def test_banned_overclaims_are_absent(self):
        text = README_PATH.read_text(encoding="utf-8").lower()
        banned_phrases = [
            "random fragment library",
            "independently discovered",
            "better drugs than sotorasib",
            "better than fda-approved drugs",
        ]
        for phrase in banned_phrases:
            self.assertNotIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
