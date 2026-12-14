"""Check data separation and parity between style training, evaluation and play."""
import unittest

import chess
import numpy as np

from evaluate_repertoire_history import examples, score
from repertoire_corpus import HOLDOUT, accepted, player_holdout
from repertoire_policy import HistoryPolicy, move_token, score_board
from train_repertoire_history import game_segments


class RepertoireTests(unittest.TestCase):
    def test_player_split_and_training_quota(self):
        reserved, regular = (next(str(i) for i in range(1000) if player_holdout(str(i)) == held)
                             for held in (True, False))

        def game(idx, player, opponent, month="2025-01", speed="rapid", rating=2500):
            return month, idx, "white", player, opponent, rating, 2400, "d2d4", speed, "d2d4 d7d5"

        rows = [
            game(1, reserved, regular), game(2, regular, reserved),
            game(3, regular, regular), game(4, regular, regular),
            game(5, reserved, regular, HOLDOUT), game(6, reserved, regular, HOLDOUT, "blitz"),
            game(7, reserved, regular, HOLDOUT, rating=2499),
        ]
        picked = [(row[1], row[3]) for row in accepted(rows, {"white": 1})]
        self.assertEqual(picked, [(3, "train"), (5, "test")])

    def test_overlap_scores_each_move_once_with_matching_history(self):
        transcript = "g1f3 g8f6 f3g1 f6g8 " * 43
        for side in ("white", "black"):
            rows = examples(1, side, 2500, 2500, transcript)
            segments = game_segments([(side, 2500, 2500, "rapid", transcript)])
            for previous, targets, mask, *_ in segments:
                for i in np.flatnonzero(mask):
                    history, _, move, *_ = next(rows)
                    np.testing.assert_array_equal(previous[:i+1], history)
                    np.testing.assert_array_equal(targets[i], move_token(move))
            self.assertIsNone(next(rows, None))

    def test_board_and_batched_evaluator_agree(self):
        model = HistoryPolicy().eval()
        transcript = "d2d4 g7g6 c1f4 f8g7"
        for side in ("white", "black"):
            rows = list(examples(1, side, 2500, 2500, transcript))
            board = chess.Board()
            if side == "black":
                board.push_uci("d2d4")
            moves, probabilities = score_board(model, board)
            self.assertEqual(moves, rows[0][1])
            self.assertAlmostEqual(probabilities.sum(), 1, places=5)
            np.testing.assert_allclose(probabilities, np.exp(next(score(model, rows, "cpu"))), atol=1e-6)
