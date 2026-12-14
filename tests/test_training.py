"""Regression checks for the inputs shared by the calibration trainers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scored_games import read_scores
from train_endgame import fit_endgame


class TrainingTests(unittest.TestCase):
    def test_cache_formats_and_order(self):
        rows = [{"played": "d2d4"}, {"played": "e2e4"}, {}]
        legacy = {"index": 1, "result": {"features": [[1]], "target": 0}}
        current = [0, {"moves": ["d2d4"], "baseline": [[2]], "target": 0}]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cache = folder / "positions.jsonl"
            records = [legacy, [2, {"error": "timeout"}], current]
            cache.write_text("\n".join(map(json.dumps, records)))
            self.assertEqual([(i, d["baseline"]) for i, d in read_scores(folder, rows)],
                             [(1, [[1]]), (0, [[2]])])
            rows[0]["played"] = "a2a4"
            with self.assertRaisesRegex(ValueError, "mismatch"):
                list(read_scores(folder, rows))

    def test_held_out_decisions_cannot_be_fitted(self):
        with self.assertRaisesRegex(ValueError, "Test decisions"):
            fit_endgame([{"split": "test"}], [], [], None)
