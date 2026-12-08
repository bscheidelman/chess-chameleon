"""Serve the local chess board and score moves for offline experiments."""

import json
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from human_moves import (
    CHALLENGER_COEFFICIENTS, CONTEXT_STYLE_INDEXES, CONTEXT_TACTIC_INDEXES,
    FEATURE_COUNT, apply_play_taper, move_features, move_probabilities,
    position_context_features, sample_move,
)
from repertoire_policy import HistoryPolicy, score_board

PROJECT_DIR = Path(__file__).resolve().parent
PLAYED_GAMES_DIR = PROJECT_DIR / ".black-training" / "played-games"
LOCAL_STOCKFISH = PROJECT_DIR / ".stockfish" / "stockfish"
STOCKFISH_PATH = os.environ.get(
    "STOCKFISH_PATH", str(LOCAL_STOCKFISH) if LOCAL_STOCKFISH.is_file() else "stockfish"
)
PERSONALITY_MODEL_PATH = PROJECT_DIR / "models" / "chess_imitator_final.pth"
HUMANITY_MODEL_PATH = PROJECT_DIR / "models" / "humanity_model_resnet_v5.pth"

# Opening preferences for the first Black move. Stockfish scores every candidate.
MODERN_FIRST_MOVE_POSITIONS = {
    (chess.E4, chess.Piece(chess.PAWN, chess.WHITE)),
    (chess.D4, chess.Piece(chess.PAWN, chess.WHITE)),
    (chess.C4, chess.Piece(chess.PAWN, chess.WHITE)),
    (chess.F3, chess.Piece(chess.KNIGHT, chess.WHITE)),
}

STOCKFISH_DEPTH = 18
BOARD_ANALYSIS_DEPTH = 14
COMBINED_POLICY_NAME = "policy-4000000-stockfish-d14-phase-refit-taper0.5"
# The original fitted sampler coefficients, recovered from the pilot's audit.
PILOT_COEFFICIENTS = {
    chess.WHITE: np.array([
        0.4196857515995889, -1.1637484191432952, 0.08885018698691335, -0.4098129716948477,
        0.03230822211934465, -0.3515336537212608, -0.07643214978476429, -0.005367677684078312,
    ]),
    chess.BLACK: np.array([
        0.3361828799183665, -1.27510159678816, -0.3474072161894371, -0.24903235191034537,
        0.08300842900915609, -0.3294211993885443, -0.07783673250573941, -0.0004322837592680761,
    ]),
}
NUM_CHANNELS = 16
BLACK_POLICY_CONFIG = {"num_blocks": 3, "num_filters": 48}
REPERTOIRE_CHECKPOINT = PROJECT_DIR / ".black-training/repertoire-history-2200/policy-4000000.pt"


def load_human_moves_model(path):
    model = json.loads(Path(path).read_text())
    for color in ("white", "black"):
        values = np.asarray(model["coefficients"][color], dtype=float)
        if values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid human move coefficients for {color}")
        model["coefficients"][color] = values
    return model


black_checkpoint = os.environ.get("BLACK_POLICY_PATH")

PIECE_TO_CHANNEL = {
    (chess.PAWN, chess.WHITE): 0, (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4, (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6, (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11,
}

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        return self.relu(residual + x)


class BoardResNet(nn.Module):
    def __init__(self, in_channels, num_blocks, num_filters):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(in_channels, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU(inplace=True),
        )
        self.residual_tower = nn.Sequential(
            *(ResidualBlock(num_filters) for _ in range(num_blocks))
        )

    def encode(self, x):
        return self.residual_tower(self.initial_conv(x))


def square_head(num_filters):
    return nn.Sequential(
        nn.Conv2d(num_filters, 2, kernel_size=1),
        nn.BatchNorm2d(2),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(2 * 8 * 8, 64),
    )


class ImitationResNet(BoardResNet):
    def __init__(self, in_channels=16, num_blocks=8, num_filters=128):
        super().__init__(in_channels, num_blocks, num_filters)
        self.from_head = square_head(num_filters)
        self.to_head = square_head(num_filters)

    def forward(self, x):
        features = self.encode(x)
        return self.from_head(features), self.to_head(features)


class HumanityResNet(BoardResNet):
    def __init__(self, in_channels=16, num_blocks=8, num_filters=128):
        super().__init__(in_channels, num_blocks, num_filters)
        self.regression_head = nn.Sequential(
            nn.Conv2d(num_filters, 4, kernel_size=1),
            nn.BatchNorm2d(4),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.regression_head(self.encode(x))


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    tensor = np.zeros((NUM_CHANNELS, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        rank, file = chess.square_rank(square), chess.square_file(square)
        channel = PIECE_TO_CHANNEL[(piece.piece_type, piece.color)]
        tensor[channel, rank, file] = 1
    for color, rank in ((chess.WHITE, 0), (chess.BLACK, 7)):
        tensor[12, rank, 7] = board.has_kingside_castling_rights(color)
        tensor[12, rank, 0] = board.has_queenside_castling_rights(color)
    tensor[13] = board.turn
    if board.ep_square is not None:
        rank, file = chess.square_rank(board.ep_square), chess.square_file(board.ep_square)
        tensor[14, rank, file] = 1.0
    tensor[15] = board.fullmove_number / 100.0
    return torch.from_numpy(tensor).unsqueeze(0)


def load_weights(model, state):
    model.load_state_dict(state)
    return model.eval()


# Historical evaluation helpers load assets only when called.
black_personality_model = None
if black_checkpoint and Path(black_checkpoint).is_file():
    policy = torch.load(black_checkpoint, map_location="cpu", weights_only=True)
    black_personality_model = load_weights(ImitationResNet(**policy["config"]), policy["model"])


@lru_cache(maxsize=1)
def old_white_policy():
    return load_weights(ImitationResNet(), torch.load(PERSONALITY_MODEL_PATH, map_location="cpu"))


@lru_cache(maxsize=1)
def old_humanity_model():
    return load_weights(HumanityResNet(), torch.load(HUMANITY_MODEL_PATH, map_location="cpu"))


@lru_cache(maxsize=1)
def repertoire_policy():
    checkpoint = torch.load(REPERTOIRE_CHECKPOINT, map_location="cpu", weights_only=True)
    if not checkpoint["complete"]:
        raise ValueError("The board checkpoint must be complete")
    return load_weights(HistoryPolicy(), checkpoint["model"])


def get_stockfish_weights(board: chess.Board, depth: int, engine=None) -> dict:
    engine_context = nullcontext(engine) if engine is not None else chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    with engine_context as active_engine:
        infos = active_engine.analyse(
            board,
            chess.engine.Limit(depth=depth),
            multipv=board.legal_moves.count(),
            game=object(),
        )
    return {
        info["pv"][0]: info["score"].relative.score(mate_score=10000)
        for info in infos
    }


def modern_preference(board, legal_moves):
    if board.fullmove_number == 1 and any(
        board.piece_at(square) == piece for square, piece in MODERN_FIRST_MOVE_POSITIONS
    ):
        preference = chess.Move.from_uci("g7g6")
    elif board.fullmove_number == 2 and board.piece_at(chess.G6) == chess.Piece(chess.PAWN, chess.BLACK):
        preference = chess.Move.from_uci("f8g7")
    else:
        return {}
    return {preference: 1.0} if preference in legal_moves else {}


def get_style_scores(board, board_tensor, legal_moves):
    if board.turn == chess.BLACK and (board.fullmove_number == 1 or black_personality_model is None):
        return modern_preference(board, legal_moves)

    policy_model = old_white_policy() if board.turn == chess.WHITE else black_personality_model
    from_logits, to_logits = policy_model(board_tensor)
    from_probs = torch.softmax(from_logits, dim=1).squeeze(0)
    to_probs = torch.softmax(to_logits, dim=1).squeeze(0)
    scores = {
        move: from_probs[move.from_square].item() * to_probs[move.to_square].item()
        for move in legal_moves
    }
    total = sum(scores.values())
    return {move: score / total for move, score in scores.items()} if total else {}


def score_position(board: chess.Board, depth: int = STOCKFISH_DEPTH, engine=None):
    raw_scores = get_stockfish_weights(board, depth, engine)
    legal_moves = list(raw_scores)
    if not legal_moves:
        raise chess.engine.EngineError("Stockfish returned no scored moves")
    board_tensor = board_to_tensor(board)
    with torch.no_grad():
        humanity_score = old_humanity_model()(board_tensor).item()
        style_scores = get_style_scores(board, board_tensor, legal_moves)

    scaled = max(0.0, (humanity_score - 0.4) / 0.6)
    weight = 0.2 + (3 * scaled**2 - 2 * scaled**3) * 0.65 if style_scores else 0.0
    values = np.array([raw_scores[move] for move in legal_moves], dtype=float)
    exp_scores = np.exp((values - values.max()) / 40.0)
    tactic_scores = dict(zip(legal_moves, exp_scores / exp_scores.sum()))

    return raw_scores, style_scores, tactic_scores, humanity_score, weight


def select_move(board, raw_scores, style_scores, tactic_scores, weight):
    candidates = list(raw_scores)
    if board.turn == chess.BLACK and style_scores:
        # Keep opening preferences within half a pawn of the tactical best.
        best_score = max(raw_scores.values())
        candidates = [move for move in candidates if best_score - raw_scores[move] <= 50]
    return max(
        candidates,
        key=lambda move: weight * style_scores.get(move, 0.0) + (1 - weight) * tactic_scores[move],
    )


def combined_move_scores(board: chess.Board, engine=None, *, depth=BOARD_ANALYSIS_DEPTH):
    legal_moves, style = score_board(repertoire_policy(), board)
    # Keep the pilot's FEN-only tactical search and pass full history to the style model.
    raw_scores = get_stockfish_weights(chess.Board(board.fen()), depth, engine)
    style_by_move = dict(zip(legal_moves, style, strict=True))
    if raw_scores.keys() != style_by_move.keys():
        raise chess.engine.EngineError("Stockfish did not score every legal move")
    moves, losses, features = move_features(board, raw_scores, style_by_move)
    coefficients = PILOT_COEFFICIENTS[board.turn]
    return moves, losses, features, coefficients, style_by_move, raw_scores


def combined_play_scores(board, engine=None, *, depth=BOARD_ANALYSIS_DEPTH):
    moves, losses, features, _, style_by_move, raw_scores = combined_move_scores(board, engine, depth=depth)
    context = position_context_features(board, features, losses, max(raw_scores.values()))
    return moves, losses, context, style_by_move, raw_scores


def combined_play_probabilities(features, coefficients=CHALLENGER_COEFFICIENTS):
    return apply_play_taper(move_probabilities(features, coefficients))


def get_engine_move(board: chess.Board):
    moves, losses, features, style_by_move, raw_scores = combined_play_scores(board)
    probabilities = combined_play_probabilities(features)
    move = sample_move(moves, probabilities)
    played_index = moves.index(move)
    alternatives = sorted(
        (index for index in range(len(moves)) if index != played_index and probabilities[index] > 0),
        key=lambda index: -probabilities[index],
    )[:3]
    score = raw_scores[move]
    best = max(raw_scores, key=raw_scores.__getitem__)
    # The pilot's mate encoding reserves values near +/-10000.
    mate = int(np.sign(score)) * (10000 - abs(score)) if abs(score) >= 9000 else None
    style_indexes = CONTEXT_STYLE_INDEXES
    tactic_indexes = CONTEXT_TACTIC_INDEXES
    coefficients = CHALLENGER_COEFFICIENTS
    style_only = combined_play_probabilities(
        features[:, style_indexes], coefficients[style_indexes]
    )[played_index]
    tactic_probabilities = combined_play_probabilities(
        features[:, tactic_indexes], coefficients[tactic_indexes]
    )
    tactic_only = tactic_probabilities[played_index]
    baseline = 1 / len(moves)
    # Average each input's effect when added first and when added second.
    style_contribution = ((style_only - baseline) + (probabilities[played_index] - tactic_only)) / 2
    tactic_contribution = probabilities[played_index] - baseline - style_contribution
    return move, {
        "sampler": COMBINED_POLICY_NAME,
        "move_probability": float(probabilities[played_index]),
        "style_probability": float(style_by_move[move]),
        "style_contribution": float(style_contribution),
        "style_log_weight": float(features[played_index, style_indexes] @ coefficients[style_indexes]),
        "tactics": {
            "depth": BOARD_ANALYSIS_DEPTH,
            "probability": float(tactic_only),
            "contribution": float(tactic_contribution),
            "centipawns": score if mate is None else None,
            "mate": mate,
            "best_move": board.san(best),
            "centipawn_loss": int(losses[played_index]) if mate is None and abs(raw_scores[best]) < 9000 else None,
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


app = Flask(__name__)
CORS(app)


@app.get("/")
def local_board():
    return send_from_directory(PROJECT_DIR, "index.html")


@app.post("/api/completed-game")
def save_completed_game():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a game record."), 400
    try:
        game_id = str(UUID(data.get("id", "")))
    except (AttributeError, TypeError, ValueError):
        return jsonify(error="Invalid game ID."), 400
    player_color = data.get("player_color")
    ending = data.get("ending")
    moves = data.get("moves")
    undos = data.get("undos", 0)
    if (
        player_color not in ("w", "b") or ending not in ("board", "resignation", "draw", "review")
        or not isinstance(moves, list) or len(moves) > 2000
        or type(undos) is not int or not 0 <= undos <= 10000
    ):
        return jsonify(error="Invalid game record."), 400

    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    try:
        for uci in moves:
            if not isinstance(uci, str) or board.is_game_over():
                raise ValueError("Invalid move sequence")
            move = board.parse_uci(uci)
            if not move:
                raise ValueError("Null move")
            node = node.add_variation(move)
            board.push(move)
    except ValueError:
        return jsonify(error="Game contains an invalid move sequence."), 400

    outcome = board.outcome()
    if outcome:
        result, termination = outcome.result(), outcome.termination.name.lower().replace("_", " ")
    elif board.is_repetition(3) or board.is_fifty_moves():
        result = "1/2-1/2"
        termination = "threefold repetition" if board.is_repetition(3) else "fifty moves"
    elif ending == "resignation":
        result, termination = ("0-1" if player_color == "w" else "1-0"), "human resignation"
    elif ending in ("draw", "review") and moves:
        result, termination = "1/2-1/2", "draw declared by player"
    else:
        return jsonify(error="The game is still in progress."), 400

    game.headers.update({
        "Event": "Chess Chameleon local play",
        "Site": "Local",
        "Date": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
        "White": "Human" if player_color == "w" else "Chess Chameleon",
        "Black": "Human" if player_color == "b" else "Chess Chameleon",
        "Result": result,
        "Termination": termination,
        "GameId": game_id,
        "Undos": str(undos),
        "Sampler": COMBINED_POLICY_NAME,
    })
    if ending == "review":
        game.headers["Review"] = "poor model play"
    record = f"{game}\n"
    target = PLAYED_GAMES_DIR / f"{game_id}.pgn"
    try:
        PLAYED_GAMES_DIR.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=PLAYED_GAMES_DIR, mode="w", encoding="utf-8", delete=False) as staged:
            staged.write(record)
        try:
            os.link(staged.name, target)
        except FileExistsError:
            with target.open(encoding="utf-8") as saved:
                existing = chess.pgn.read_game(saved)
            if (existing.headers.get("Review"), existing.headers["Result"], existing.headers["Termination"], existing.headers["White"],
                list(existing.mainline_moves()), existing.headers["Undos"]) != (
                game.headers.get("Review"), result, termination, game.headers["White"], list(game.mainline_moves()), str(undos)
            ):
                return jsonify(error="This game ID already belongs to another record."), 409
        finally:
            Path(staged.name).unlink()
    except OSError:
        app.logger.exception("Could not save completed game")
        return jsonify(error="Could not save the completed game."), 503
    return jsonify(filename=target.name, result=result, termination=termination, review=game.headers.get("Review"))


@app.post("/api/get-move", defaults={"tactics": False})
@app.post("/api/move-tactics", defaults={"tactics": True})
def get_move_api(tactics):
    data = request.get_json(silent=True)
    fen = data.get("fen") if isinstance(data, dict) else None
    if not isinstance(fen, str) or not fen:
        return jsonify({"error": "FEN string not provided"}), 400

    try:
        board = chess.Board(fen)
    except ValueError:
        return jsonify({"error": "Invalid FEN string"}), 400

    if not board.is_valid():
        return jsonify({"error": "Invalid chess position"}), 400

    if "moves" in data:
        moves = data["moves"]
        if not isinstance(moves, list) or len(moves) > 2000:
            return jsonify(error="Invalid move history."), 400
        replay = chess.Board()
        try:
            for uci in moves:
                if not isinstance(uci, str) or not replay.push_uci(uci):
                    raise ValueError("Invalid move")
        except ValueError:
            return jsonify(error="Invalid move history."), 400
        if replay.fen() != board.fen():
            return jsonify(error="Move history does not match the FEN."), 400
        # FEN producers can omit en passant targets when no legal capture exists.
        replay.ep_square = board.ep_square
        board = replay

    if tactics:
        return move_tactics(board, data.get("move"))

    if board.is_game_over():
        return jsonify({"best_move": None, "analysis": {}, "message": "Game is over."})

    if "moves" not in data and board.fen() != chess.STARTING_FEN:
        return jsonify(error="Move history is required for positions after the starting position."), 400

    try:
        best_move, analysis = get_engine_move(board)
    except (OSError, RuntimeError, ValueError, TimeoutError, chess.engine.EngineError):
        app.logger.exception("Repertoire policy could not score the position")
        return jsonify(error="Repertoire policy is unavailable."), 503

    if not best_move:
        return jsonify({"error": "Could not determine a best move."}), 500
    return jsonify({"best_move": best_move.uci(), "analysis": analysis})


def move_tactics(board, uci):
    try:
        move = board.parse_uci(uci)
        if not move:
            raise ValueError("Null move")
    except (TypeError, ValueError, AttributeError):
        return jsonify(error="Expected a legal move."), 400

    limit = chess.engine.Limit(depth=BOARD_ANALYSIS_DEPTH)
    try:
        with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
            best = engine.analyse(board, limit)
            best_move = best["pv"][0]
            played = best if move == best_move else engine.analyse(board, limit, root_moves=[move])
    except (OSError, TimeoutError, chess.engine.EngineError):
        app.logger.exception("Stockfish could not evaluate the move")
        return jsonify(error="Stockfish analysis is unavailable."), 503

    score = played["score"].relative
    centipawns = score.score()
    best_centipawns = best["score"].relative.score()
    return jsonify(
        depth=BOARD_ANALYSIS_DEPTH,
        centipawns=centipawns,
        mate=score.mate(),
        best_move=board.san(best_move),
        centipawn_loss=max(0, best_centipawns - centipawns)
        if best_centipawns is not None and centipawns is not None else None,
    )


if __name__ == '__main__':
    torch.set_num_threads(2)
    repertoire_policy()
    app.run(port=int(os.environ.get("PORT", "8000")))

