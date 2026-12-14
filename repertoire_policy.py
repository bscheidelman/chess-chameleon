"""Sequence policy shared by training, evaluation, and the local board."""

import chess
import torch
from torch import nn

START_TOKEN = (64, 64, 0)
CONTEXT = 96
OVERLAP = 32
STRIDE = CONTEXT - OVERLAP
PROMOTIONS = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


class HistoryPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        width = 96
        self.from_embedding = nn.Embedding(65, width, padding_idx=64)
        self.to_embedding = nn.Embedding(65, width, padding_idx=64)
        self.promotion = nn.Embedding(len(PROMOTIONS), width)
        self.position = nn.Embedding(CONTEXT, width)
        self.repertoire = nn.Embedding(2, width)
        self.speed = nn.Embedding(2, width)
        self.rating = nn.Linear(2, width)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 192, dropout=0.1, batch_first=True, norm_first=True),
            3, norm=nn.LayerNorm(width), enable_nested_tensor=False,
        )
        self.origin = nn.Linear(width, 64)
        self.destination = nn.Linear(width, 64)
        self.promote = nn.Linear(width, len(PROMOTIONS))

    def encode(self, previous, side, ratings, rapid):
        length = previous.shape[1]
        positions = torch.arange(length, device=previous.device)
        prefix = self.from_embedding(previous[..., 0]) + self.to_embedding(previous[..., 1])
        prefix = prefix + self.promotion(previous[..., 2]) + self.position(positions)
        prefix = prefix + self.repertoire(side)[:, None] + self.rating(ratings)[:, None]
        prefix = prefix + self.speed(rapid)[:, None]
        mask = torch.ones((length, length), dtype=torch.bool, device=previous.device).triu(1)
        return self.layers(prefix, mask=mask, is_causal=True)

    def forward(self, previous, targets, side, ratings, rapid):
        state = self.encode(previous, side, ratings, rapid)
        from_square = state + self.from_embedding(targets[..., 0])
        to_square = from_square + self.to_embedding(targets[..., 1])
        return self.origin(state), self.destination(from_square), self.promote(to_square)


def load_policy(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not checkpoint["complete"]:
        raise ValueError(f"Training is incomplete for {path}")
    model = HistoryPolicy()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint["limits"]


def normalized_ratings(pairs, device):
    return (torch.tensor(pairs, dtype=torch.float32, device=device) - 2200) / 400


def move_token(move):
    return move.from_square, move.to_square, PROMOTIONS[move.promotion]


def history_start(ply):
    """First input in the training window that scores this ply exactly once."""
    return max(0, (ply - OVERLAP) // STRIDE * STRIDE)


def board_history(board):
    start = history_start(len(board.move_stack))
    history = [] if start else [START_TOKEN]
    history.extend(move_token(move) for move in board.move_stack[max(0, start - 1):])
    return history


def legal_log_probabilities(model, state, moves):
    origin, destination, promotion = torch.tensor(
        [move_token(move) for move in moves], device=state.device,
    ).unbind(-1)
    from_state = state + model.from_embedding(origin)
    to_state = from_state + model.to_embedding(destination)
    logits = (
        model.origin(state).log_softmax(-1)[origin]
        + model.destination(from_state).log_softmax(-1).gather(1, destination[:, None]).squeeze(1)
        + model.promote(to_state).log_softmax(-1).gather(1, promotion[:, None]).squeeze(1)
    )
    return logits.log_softmax(0)


@torch.inference_mode()
def score_board(model, board):
    moves = list(board.legal_moves)
    device = model.position.weight.device
    previous = torch.tensor([board_history(board)], device=device)
    side = torch.tensor([int(board.turn == chess.BLACK)], device=device)
    ratings = normalized_ratings([(2500, 2500)], device)
    state = model.encode(previous, side, ratings, torch.ones_like(side))[0, -1]
    return moves, legal_log_probabilities(model, state, moves).exp().cpu().numpy()
