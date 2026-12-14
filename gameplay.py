"""The sampler used by the board, self-play and offline evaluation."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chess.engine
import numpy as np

from endgame_policy import candidate_record, endgame_probabilities, load_endgame_policy
from engine_scores import get_stockfish_evaluations
from human_moves import (
    PHASE_COEFFICIENTS, CONTEXT_STYLE_INDEXES, CONTEXT_TACTIC_INDEXES,
    combined_play_probabilities, game_phase, move_features, sample_move,
)
from repertoire_policy import load_policy, score_board
from winning_policy import load_winning_policy, predict

PROJECT_DIR = Path(__file__).resolve().parent
REPERTOIRE_CHECKPOINT = PROJECT_DIR / "models/repertoire-4000000.pt"
BOARD_ANALYSIS_DEPTH = 14
BASELINE_POLICY_NAME = "policy-4000000-stockfish-d14-phase-refit-taper0.5"
COMBINED_POLICY_NAME = "policy-4000000-stockfish-d14-mistake-frequency-winning-distance-v1"
ENDGAME_POLICY_NAME = "mistake-frequency-endgame"


@lru_cache(maxsize=1)
def repertoire_policy():
    return load_policy(REPERTOIRE_CHECKPOINT)[0]


def load_models(depth=BOARD_ANALYSIS_DEPTH):
    repertoire_policy()
    if depth == BOARD_ANALYSIS_DEPTH:
        load_endgame_policy()
        load_winning_policy()


@dataclass
class Candidates:
    moves: list[chess.Move]
    losses: np.ndarray
    style: dict[chess.Move, float]
    raw: dict[chess.Move, int]
    typed: dict[chess.Move, chess.engine.Score]
    context: np.ndarray

    def record(self, board):
        return candidate_record(board, self.moves, self.losses,
                                self.context, self.typed, max(self.raw.values()))


def score_candidates(board, engine=None, depth=BOARD_ANALYSIS_DEPTH):
    legal, style = score_board(repertoire_policy(), board)
    style_by_move = dict(zip(legal, style, strict=True))
    # The style model sees history. Stockfish searches only the current FEN.
    typed = get_stockfish_evaluations(chess.Board(board.fen()), depth, engine)
    if typed.keys() != style_by_move.keys():
        raise chess.engine.EngineError("Stockfish did not score every legal move")
    raw = {move: value.score(mate_score=10000) for move, value in typed.items()}
    moves, losses, context = move_features(board, raw, style_by_move)
    return Candidates(moves, losses, style_by_move, raw, typed, context)


@dataclass
class Distribution:
    candidates: Candidates
    base: np.ndarray
    probabilities: np.ndarray
    endgame: bool
    learned: bool


def gameplay_distribution(board, engine=None, *, depth=BOARD_ANALYSIS_DEPTH):
    scores = score_candidates(board, engine, depth)
    phase = game_phase(board)
    endgame = depth == BOARD_ANALYSIS_DEPTH and phase == "endgame"
    learned = depth == BOARD_ANALYSIS_DEPTH and phase != "opening"
    if endgame:
        base = endgame_probabilities(scores.record(board))
    else:
        base = combined_play_probabilities(scores.context)
    probabilities = base
    if learned:
        probabilities = predict(load_winning_policy(), [scores.raw[m] for m in scores.moves],
                                scores.context[:, 0], base, endgame)
    return Distribution(scores, base, probabilities, endgame, learned)


def get_engine_move(board: chess.Board):
    distribution = gameplay_distribution(board)
    scores = distribution.candidates
    moves, features = scores.moves, scores.context
    base, probabilities = distribution.base, distribution.probabilities
    adjusted, learned = distribution.endgame, distribution.learned
    move = sample_move(moves, probabilities)
    played_index = moves.index(move)
    alternatives = sorted(
        (index for index in range(len(moves)) if index != played_index and probabilities[index] > 0),
        key=lambda index: -probabilities[index],
    )[:3]
    best = max(scores.raw, key=scores.raw.__getitem__)
    score = scores.typed[move]
    style_indexes = CONTEXT_STYLE_INDEXES
    tactic_indexes = CONTEXT_TACTIC_INDEXES
    coefficients = PHASE_COEFFICIENTS
    style_only = combined_play_probabilities(
        features[:, style_indexes], coefficients[style_indexes]
    )[played_index]
    tactic_probabilities = combined_play_probabilities(
        features[:, tactic_indexes], coefficients[tactic_indexes]
    )
    tactic_only = tactic_probabilities[played_index]
    baseline = 1 / len(moves)
    old_probability = combined_play_probabilities(features)[played_index] if adjusted else base[played_index]
    # Average each baseline input's effect when added first and when added second.
    style_contribution = ((style_only - baseline) + (old_probability - tactic_only)) / 2
    tactic_contribution = old_probability - baseline - style_contribution
    return move, {
        "sampler": COMBINED_POLICY_NAME,
        "move_policy": (ENDGAME_POLICY_NAME if adjusted else BASELINE_POLICY_NAME) + ("+winning-distance-v1" if learned else ""),
        "winning_adjustment": float(probabilities[played_index] - base[played_index]) if learned else None,
        "endgame_adjustment": float(base[played_index] - old_probability) if adjusted else None,
        "move_probability": float(probabilities[played_index]),
        "style_probability": float(scores.style[move]),
        "style_contribution": float(style_contribution),
        "style_log_weight": float(features[played_index, style_indexes] @ coefficients[style_indexes]),
        "tactics": {
            "depth": BOARD_ANALYSIS_DEPTH,
            "probability": float(tactic_only),
            "contribution": float(tactic_contribution),
            "centipawns": score.score(),
            "mate": score.mate(),
            "best_move": board.san(best),
            "centipawn_loss": int(scores.losses[played_index])
            if not score.is_mate() and not scores.typed[best].is_mate() else None,
            "log_weight": float(features[played_index, tactic_indexes] @ coefficients[tactic_indexes]),
        },
        "played": {"san": board.san(move)},
        "rank": 1 + int((probabilities > probabilities[played_index]).sum()),
        "legal_move_count": len(moves),
        "alternatives": [
            {"san": board.san(moves[index]), "probability": float(probabilities[index])}
            for index in alternatives
        ],
    }
