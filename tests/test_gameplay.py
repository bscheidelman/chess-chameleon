"""Fast sampler checks without Stockfish or the large local style checkpoint."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import chess.pgn
import numpy as np

import gameplay
import server
import self_play_combined
from winning_policy import load_winning_policy, predict


class GameplayTests(unittest.TestCase):
    def test_phase_routing_and_display(self):
        for phase, board in (
            ("opening", chess.Board()),
            ("middle", chess.Board(chess.STARTING_FEN.replace(" 0 1", " 0 13"))),
            ("end", chess.Board("7k/8/8/8/8/3K4/8/R7 w - - 0 30")),
        ):
            moves = list(board.legal_moves)
            style = np.linspace(1, 2, len(moves))
            style /= style.sum()
            scores = {m: chess.engine.Cp(420 - 15*i) for i, m in enumerate(moves)}
            with self.subTest(phase=phase), patch.object(gameplay, "repertoire_policy"), \
                    patch.object(gameplay, "score_board", return_value=(moves, style)), \
                    patch.object(gameplay, "get_stockfish_evaluations", return_value=scores):
                move, a = gameplay.get_engine_move(board)
                _, _, _, p = self_play_combined.score(board, None, 14)
                self.assertAlmostEqual(sum(p), 1, places=6)
                self.assertTrue(np.all(p > 0))
                self.assertAlmostEqual(a["move_probability"], p[moves.index(move)])
                self.assertEqual(a["winning_adjustment"] is None, phase == "opening")
                self.assertEqual(a["endgame_adjustment"] is not None, phase == "end")
                total = (1/len(moves) + a["style_contribution"] + a["tactics"]["contribution"]
                         + (a["endgame_adjustment"] or 0) + (a["winning_adjustment"] or 0))
                self.assertAlmostEqual(total, a["move_probability"])
                _, _, _, shallow = self_play_combined.score(board, None, 5)
                if phase == "opening":
                    np.testing.assert_array_equal(p, shallow)
                else:
                    self.assertFalse(np.allclose(p, shallow))

    def test_mate_distance_leaves_alternatives(self):
        p = predict(load_winning_policy(), [9999, 9996, 830], [-2, -2, -2],
                    np.full(3, 1/3), False)
        self.assertTrue(np.all(p > 0))
        self.assertGreater(p[0], p[1])
        self.assertAlmostEqual(p.sum(), 1)

    def test_save_sampler_and_retry(self):
        payload = dict(id=str(uuid4()), moves=["d2d4", "d7d5"], player_color="w", ending="review")
        with tempfile.TemporaryDirectory() as folder, patch.object(server, "PLAYED_GAMES_DIR", Path(folder)):
            client = server.app.test_client()
            for _ in range(2):
                self.assertEqual(client.post("/api/completed-game", json=payload).status_code, 200)
            file, = Path(folder).glob("*.pgn")
            with file.open() as stream:
                game = chess.pgn.read_game(stream)
            self.assertEqual(game.headers["Sampler"], server.COMBINED_POLICY_NAME)
            self.assertEqual(game.headers["Review"], "poor model play")
            payload["moves"] = ["e2e4"]
            self.assertEqual(client.post("/api/completed-game", json=payload).status_code, 409)

    def test_invalid_move_history_never_runs_the_sampler(self):
        client = server.app.test_client()
        board = chess.Board()
        board.push_uci("d2d4")
        with patch.object(server, "get_engine_move") as sampler:
            for moves in (None, [], ["e2e4"], ["d2d5"], ["0000"], [42]):
                data = {"fen": board.fen()}
                if moves is not None:
                    data["moves"] = moves
                with self.subTest(moves=moves):
                    self.assertEqual(client.post("/api/get-move", json=data).status_code, 400)
            sampler.assert_not_called()

    def test_board_endings_and_invalid_records(self):
        client = server.app.test_client()
        cases = [
            (["f2f3", "e7e5", "g2g4", "d8h4"], "0-1", "checkmate"),
            (["g1f3", "g8f6", "f3g1", "f6g8"] * 2, "1/2-1/2", "threefold repetition"),
        ]
        with tempfile.TemporaryDirectory() as folder, patch.object(server, "PLAYED_GAMES_DIR", Path(folder)):
            for moves, result, termination in cases:
                data = dict(id=str(uuid4()), moves=moves, player_color="b", ending="board", undos=2)
                response = client.post("/api/completed-game", json=data)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["result"], result)
                self.assertEqual(response.json["termination"], termination)
                with (Path(folder) / response.json["filename"]).open() as stream:
                    saved = chess.pgn.read_game(stream)
                self.assertEqual(saved.headers["Undos"], "2")
                self.assertEqual([move.uci() for move in saved.mainline_moves()], moves)
            for moves in (["d2d4"], ["0000"], [12], cases[0][0] + ["a2a3"]):
                data = dict(id=str(uuid4()), moves=moves, player_color="w", ending="board")
                self.assertEqual(client.post("/api/completed-game", json=data).status_code, 400)
            self.assertEqual(len(list(Path(folder).iterdir())), 2)
