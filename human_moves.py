"""Learn and sample human move frequencies on the full legal move set."""

import random

import chess
import numpy as np

FEATURE_COUNT = 8
LARGE_LOSS_CP = 100
PLAY_PROBABILITY_CUTOFF = 0.005
CONTEXT_STYLE_INDEXES = [0, 4, 5, 6, 10]
CONTEXT_TACTIC_INDEXES = [1, 2, 3, 7, 8, 9, 11, 12, 13]
# Fit on all 5,004 rapid decisions at depth 8 after verifying transfer to depth 14.
# Columns match position_context_features and the curve-audit-5000 exporter.
CONTEXT_COEFFICIENTS = np.array([
    0.17649255666158248, 1.441370301280552, 0.06531859028857746, 0.0,
    0.03480943333558604, 0.004423851146045627, 0.0, 0.25749443085992374,
    0.04092048027857942, 0.0, 0.024244299813128662, 0.01804330740561201,
    0.3398032655510213, 0.0,
])
# Phase refit selected on the repertoire development split.
CHALLENGER_COEFFICIENTS = np.array([
    0.3401245799814182, 1.3910202777871696, 0.06531859028857746,
    0.0, 0.3690989220768619, -0.02106466186807369,
    -0.14516895240732047, 0.235929302882719, 0.11020517900004172,
    -0.09806959423763957, 0.024244299813128662, 0.01804330740561201,
    0.3398032655510213, 0.0,
])
PHASE_MATERIAL = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def move_features(board, engine_scores, style_scores):
    moves = list(engine_scores)
    scores = np.array(list(engine_scores.values()))
    losses = scores.max() - scores
    style = np.log([max(style_scores.get(move, 1e-8), 1e-8) for move in moves])
    cost = np.log1p(losses / 25)
    phase = min(board.fullmove_number, 50) / 50
    gap = min(sorted(losses)[1], 200) / 200 if len(moves) > 1 else 0
    return moves, losses, np.column_stack((
        style, cost, losses >= LARGE_LOSS_CP, losses >= 300,
        style * phase, cost * phase, cost * gap, losses >= 9000,
    ))


def move_probabilities(features, coefficients, adjustment=0):
    logits = features @ coefficients + adjustment
    probabilities = np.exp(logits - logits.max())
    return probabilities / probabilities.sum()


def position_context_features(board, features, losses, best_score):
    material = sum(
        value * (len(board.pieces(piece, chess.WHITE)) + len(board.pieces(piece, chess.BLACK)))
        for piece, value in PHASE_MATERIAL.items()
    )
    endgame = material <= 26
    opening = not endgame and board.fullmove_number <= 12
    middlegame = not endgame and not opening
    black = board.turn == chess.BLACK
    competitive = abs(best_score) < 200
    style = features[:, 0]
    tactic = -features[:, 1]
    tail = -np.clip((losses - LARGE_LOSS_CP) / 100, 0, 10)
    return np.column_stack((
        style, tactic, tail, -(losses >= 9000).astype(float),
        style * opening, style * middlegame, style * endgame,
        tactic * opening, tactic * middlegame, tactic * endgame,
        style * black, tactic * black, tactic * competitive, tail * competitive,
    ))


def apply_play_cutoff(probabilities):
    eligible = probabilities >= PLAY_PROBABILITY_CUTOFF
    if not eligible.any():
        eligible = probabilities == probabilities.max()
    retained = np.where(eligible, probabilities, 0)
    return retained / retained.sum()


def apply_play_taper(probabilities):
    tapered = probabilities * np.minimum(probabilities / PLAY_PROBABILITY_CUTOFF, 1)
    return tapered / tapered.sum()


def sample_move(moves, probabilities):
    return random.choices(moves, weights=probabilities, k=1)[0]
