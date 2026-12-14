"""Learn and sample human move frequencies on the full legal move set."""

import json
from pathlib import Path
import random

import chess
import numpy as np

LARGE_LOSS_CP = 100
PLAY_PROBABILITY_CUTOFF = 0.005
CONTEXT_STYLE_INDEXES = [0, 4, 5, 6, 10]
CONTEXT_TACTIC_INDEXES = [1, 2, 3, 7, 8, 9, 11, 12, 13]
PHASE_COEFFICIENTS = np.array(json.loads(Path(__file__).with_name("models").joinpath("phase.json").read_text()))
PHASE_MATERIAL = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def move_features(board, engine_scores, style_scores):
    moves = list(engine_scores)
    scores = np.array(list(engine_scores.values()))
    losses = scores.max() - scores
    style = np.log([max(style_scores.get(move, 1e-8), 1e-8) for move in moves])
    tactic = -np.log1p(losses / 25)
    phase = game_phase(board)
    opening = phase == "opening"
    middlegame = phase == "middlegame"
    endgame = phase == "endgame"
    black = board.turn == chess.BLACK
    competitive = abs(scores.max()) < 200
    tail = -np.clip((losses - LARGE_LOSS_CP) / 100, 0, 10)
    return moves, losses, np.column_stack((
        style, tactic, tail, -(losses >= 9000).astype(float),
        style * opening, style * middlegame, style * endgame,
        tactic * opening, tactic * middlegame, tactic * endgame,
        style * black, tactic * black, tactic * competitive, tail * competitive,
    ))


def move_probabilities(features, coefficients):
    logits = features @ coefficients
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()


def is_material_endgame(board):
    return sum(
        value * (len(board.pieces(piece, chess.WHITE)) + len(board.pieces(piece, chess.BLACK)))
        for piece, value in PHASE_MATERIAL.items()
    ) <= 26


def game_phase(board):
    if is_material_endgame(board):
        return "endgame"
    return "opening" if board.fullmove_number <= 12 else "middlegame"


def apply_play_taper(probabilities):
    tapered = probabilities * np.minimum(probabilities / PLAY_PROBABILITY_CUTOFF, 1)
    return tapered / tapered.sum()


def combined_play_probabilities(features, coefficients=PHASE_COEFFICIENTS):
    return apply_play_taper(move_probabilities(features, coefficients))


def sample_move(moves, probabilities, rng=random):
    return rng.choices(moves, weights=probabilities, k=1)[0]
