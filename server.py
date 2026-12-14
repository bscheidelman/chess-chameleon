"""HTTP interface to the local chess board."""

import os
from pathlib import Path

import chess.engine
import torch
from flask import Flask, jsonify, request, send_from_directory

from game_records import completed_game, replay, save_game
from gameplay import COMBINED_POLICY_NAME, get_engine_move, load_models

PROJECT_DIR = Path(__file__).resolve().parent
PLAYED_GAMES_DIR = PROJECT_DIR / ".black-training" / "played-games"
app = Flask(__name__)


@app.get("/")
def local_board():
    return send_from_directory(PROJECT_DIR, "index.html")


@app.post("/api/completed-game")
def save_completed_game():
    try:
        game = completed_game(request.get_json(silent=True), COMBINED_POLICY_NAME)
        target = save_game(game, PLAYED_GAMES_DIR)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except FileExistsError:
        return jsonify(error="This game ID already belongs to another record."), 409
    except OSError:
        app.logger.exception("Could not save completed game")
        return jsonify(error="Could not save the completed game."), 503
    return jsonify(filename=target.name, result=game.headers["Result"],
                   termination=game.headers["Termination"], review=game.headers.get("Review"))


@app.post("/api/get-move")
def get_move_api():
    data = request.get_json(silent=True)
    fen = data.get("fen") if isinstance(data, dict) else None
    if not isinstance(fen, str) or not fen:
        return jsonify(error="FEN string not provided"), 400
    try:
        board = chess.Board(fen)
    except ValueError:
        return jsonify(error="Invalid FEN string"), 400
    if not board.is_valid():
        return jsonify(error="Invalid chess position"), 400
    if "moves" in data:
        try:
            history = replay(data["moves"])
        except ValueError:
            return jsonify(error="Invalid move history."), 400
        if history.fen() != board.fen():
            return jsonify(error="Move history does not match the FEN."), 400
        board = history
    if board.is_game_over():
        return jsonify(best_move=None, analysis={}, message="Game is over.")
    if "moves" not in data and board.fen() != chess.STARTING_FEN:
        return jsonify(error="Move history is required for positions after the starting position."), 400
    try:
        move, analysis = get_engine_move(board)
    except (OSError, RuntimeError, ValueError, TimeoutError, chess.engine.EngineError):
        app.logger.exception("Repertoire policy could not score the position")
        return jsonify(error="Repertoire policy is unavailable."), 503
    return jsonify(best_move=move.uci(), analysis=analysis)


if __name__ == "__main__":
    torch.set_num_threads(2)
    load_models()
    app.run(port=int(os.environ.get("PORT", "8000")))
