"""Sequence policy shared by training, evaluation, and the local board."""

import chess
import torch
from torch import nn

CONTEXT = 96
OVERLAP = 32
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


def move_token(move):
    return move.from_square, move.to_square, PROMOTIONS[move.promotion]


def history_start(ply):
    return max(0, (ply - OVERLAP) // (CONTEXT - OVERLAP) * (CONTEXT - OVERLAP))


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
    ply = len(board.move_stack)
    start = history_start(ply)
    history = [move_token(move) for move in board.move_stack[max(0, start - 1):]]
    if start == 0:
        history.insert(0, (64, 64, 0))
    previous = torch.tensor([history])
    side = torch.tensor([int(board.turn == chess.BLACK)])
    state = model.encode(previous, side, torch.full((1, 2), 0.75), torch.ones_like(side))[0, -1]
    return moves, legal_log_probabilities(model, state, moves).exp().numpy()
