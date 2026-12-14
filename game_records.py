"""Replay local moves, adjudicate games and store immutable practice PGNs."""

from datetime import datetime, timezone
import os
from tempfile import NamedTemporaryFile
from uuid import UUID

import chess.pgn


def replay(moves):
    if not isinstance(moves, list) or len(moves) > 2000:
        raise ValueError("Invalid move history.")
    board = chess.Board()
    for uci in moves:
        if not isinstance(uci, str) or board.is_game_over() or not board.push_uci(uci):
            raise ValueError("Invalid move sequence.")
    return board


def board_result(board):
    outcome = board.outcome()
    if outcome:
        return outcome.result(), outcome.termination.name.lower()
    if board.is_repetition(3):
        return "1/2-1/2", "threefold_repetition"
    if board.is_fifty_moves():
        return "1/2-1/2", "fifty_moves"
    return None


def completed_game(data, sampler):
    if not isinstance(data, dict):
        raise ValueError("Expected a game record.")
    try:
        game_id = str(UUID(data.get("id", "")))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("Invalid game ID.") from exc
    color = data.get("player_color")
    ending = data.get("ending")
    undos = data.get("undos", 0)
    if (color not in ("w", "b") or ending not in ("board", "resignation", "draw", "review")
            or type(undos) is not int or not 0 <= undos <= 10000):
        raise ValueError("Invalid game record.")

    board = replay(data.get("moves"))
    outcome = board_result(board)
    if outcome:
        result, termination = outcome
    elif ending == "resignation":
        result, termination = ("0-1" if color == "w" else "1-0"), "human resignation"
    elif ending in ("draw", "review") and board.move_stack:
        result, termination = "1/2-1/2", "draw declared by player"
    else:
        raise ValueError("The game is still in progress.")

    game = chess.pgn.Game.from_board(board)
    game.headers.update({
        "Event": "Chess Chameleon local play",
        "Site": "Local",
        "Date": datetime.now(timezone.utc).strftime("%Y.%m.%d"),
        "White": "Human" if color == "w" else "Chess Chameleon",
        "Black": "Human" if color == "b" else "Chess Chameleon",
        "Result": result,
        "Termination": termination.replace("_", " "),
        "GameId": game_id,
        "Undos": str(undos),
        "Sampler": sampler,
    })
    if ending == "review":
        game.headers["Review"] = "poor model play"
    return game


def save_game(game, directory):
    """Publish a complete PGN exactly once, allowing retries after lost responses."""
    target = directory / f"{game.headers['GameId']}.pgn"
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as staged:
        staged.write(f"{game}\n")
        staged.flush()
        try:
            os.link(staged.name, target)
        except FileExistsError:
            with target.open(encoding="utf-8") as saved:
                existing = chess.pgn.read_game(saved)
            fields = ("Review", "Result", "Termination", "White", "Undos")
            if (existing is None or any(existing.headers.get(k) != game.headers.get(k) for k in fields)
                    or list(existing.mainline_moves()) != list(game.mainline_moves())):
                raise
    return target
