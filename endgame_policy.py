"""Features and inference for the validated endgame sampler."""

from functools import lru_cache
from pathlib import Path

import chess
import numpy as np
import torch
from torch import nn

from human_moves import PHASE_COEFFICIENTS

# The frozen anchor consumes 26 per-move inputs plus the mover rating.
WIDTH = 27
ANCHOR_CONFIG = dict(name="board tactics / mover rating", board=18, engine=3,
                     hidden=16, residual=True, taper=False, rating=1, alternate_style=False)
MISTAKE_SPEC = dict(name="group MLP and within-band scorer", hidden=16, tune_within=True)


def candidate_features(board, move, log_style, cp, mate, loss, search):
    count, best, gap, competitive = search
    piece = board.piece_type_at(move.from_square) or 0
    captured = board.piece_type_at(move.to_square) or int(board.is_en_passant(move))
    source_rank, target_rank = chess.square_rank(move.from_square), chess.square_rank(move.to_square)
    source_file, target_file = chess.square_file(move.from_square), chess.square_file(move.to_square)
    mate_flag = 0 if mate is None else (1 if mate > 0 else -1)
    return [
        log_style, log_style ** 2 / 25, int(board.turn),
        piece / 6, (target_rank - source_rank) / 7, (target_file - source_file) / 7,
        min(target_file, 7 - target_file, target_rank, 7 - target_rank) / 3,
        captured / 6, int(board.gives_check(move)), (move.promotion or 0) / 6,
        int(board.is_castling(move)), int(board.is_check()), min(board.fullmove_number, 75) / 75,
        len(board.attackers(not board.turn, move.to_square)) / 5,
        len(board.attackers(board.turn, move.to_square)) / 5,
        len(board.attackers(not board.turn, move.from_square)) / 5,
        board.halfmove_clock / 100, count,
        np.log1p(loss / 25), int(loss >= 300), best,
        0 if cp is None else np.clip(cp / 400, -5, 5), mate_flag,
        0 if mate is None else np.log1p(abs(mate)), gap, competitive,
    ]


MODEL_DIR = Path(__file__).resolve().parent / "models"
ANCHOR_PATH = MODEL_DIR / "endgame-anchor.pt"
MISTAKE_PATH = MODEL_DIR / "endgame-mistake-frequency.pt"


def candidate_record(board, moves, loss, context, typed, best):
    cp = [typed[move].score() for move in moves]
    mate = [typed[move].mate() for move in moves]
    search = (
        min(len(moves), 80) / 80,
        np.clip(best / 400, -5, 5),
        min(sorted(loss)[1], 400) / 400 if len(moves) > 1 else 0,
        np.mean(loss <= 25),
    )
    candidates = zip(moves, context[:, 0], cp, mate, loss, strict=True)
    rich = [candidate_features(board, *candidate, search) for candidate in candidates]
    return dict(moves=[move.uci() for move in moves], loss=loss.tolist(), baseline=context.tolist(),
                x=np.asarray(rich).tolist(), cp=cp, mate=mate)


class Anchor(nn.Module):
    """Add learned candidate logits to the phase model before tapering."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, base, mask):
        logits = self.layers(x).squeeze(-1) + base
        return logits.masked_fill(~mask, -torch.inf)


class MistakeHead(nn.Module):
    """Predict the mass in each loss band and the move split within it."""

    def __init__(self):
        super().__init__()
        self.group_adjustment = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 4))
        self.per_move = nn.Linear(WIDTH, 1, bias=False)
        nn.init.zeros_(self.group_adjustment[-1].weight)
        nn.init.zeros_(self.group_adjustment[-1].bias)
        nn.init.zeros_(self.per_move.weight)

    def forward(self, x, mask, groups, summary, anchor):
        one_hot = nn.functional.one_hot(groups, 4).bool() & mask[..., None]
        safe = torch.finfo(x.dtype).min
        base = torch.logsumexp(anchor.masked_fill(~mask, safe)[..., None].masked_fill(~one_hot, safe), 1)
        group_logp = (base + self.group_adjustment(summary)).log_softmax(-1)
        within = anchor + self.per_move(x).squeeze(-1)
        within_mass = torch.logsumexp(within[..., None].masked_fill(~one_hot, safe), 1)
        logp = group_logp.gather(1, groups) + within - within_mass.gather(1, groups)
        return logp.masked_fill(~mask, -torch.inf)


def pack(rows, scores):
    """Pad a batch of legal move sets. Ratings are fixed at 2500 during play."""
    width = max(len(score["moves"]) for score in scores)
    shape = (len(rows), width)
    x = np.zeros((*shape, WIDTH), np.float32)
    base = np.full(shape, -np.inf, np.float32)
    mask = np.zeros(shape, bool)
    groups = np.zeros(shape, np.int64)
    for i, (row, score) in enumerate(zip(rows, scores, strict=True)):
        n = len(score["moves"])
        x[i, :n, :-1] = score["x"]
        x[i, :n, -1] = (row["rating"] - 2500) / 300
        base[i, :n] = np.asarray(score["baseline"]) @ PHASE_COEFFICIENTS
        mask[i, :n] = True
        groups[i, :n] = np.digitize(score["loss"], [25, 100, 300])
    return tuple(torch.from_numpy(tensor) for tensor in (x, base, mask, groups))


@torch.no_grad()
def mistake_inputs(rows, data, anchor):
    x, base, mask, groups = data
    # The cache puts the best Stockfish candidate first. These indicators are
    # identical for every candidate in a given position.
    first = x[:, 0]
    summary = torch.column_stack((
        first[:, 2], first[:, 11], first[:, 12], first[:, 17], first[:, 20],
        first[:, 24], first[:, 25], first[:, 26],
        torch.tensor([row["phase"] == "endgame" for row in rows]),
        torch.tensor([row["phase"] == "opening" for row in rows]),
    ))
    return x, mask, groups, summary, anchor(x, base, mask)


@lru_cache(maxsize=1)
def load_endgame_policy():
    anchor, head = Anchor(), MistakeHead()
    for path, model, key, expected in (
        (ANCHOR_PATH, anchor, "config", ANCHOR_CONFIG),
        (MISTAKE_PATH, head, "spec", MISTAKE_SPEC),
    ):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights[key] != expected:
            raise ValueError(f"Unexpected model configuration in {path}")
        model.load_state_dict(weights["model"])
        model.eval()
    return anchor, head


@torch.inference_mode()
def endgame_probabilities(record):
    anchor, head = load_endgame_policy()
    rows = [{"phase": "endgame", "rating": 2500}]
    inputs = mistake_inputs(rows, pack(rows, [record]), anchor)
    probability = head(*inputs).exp()[0].numpy()
    return probability / probability.sum()
