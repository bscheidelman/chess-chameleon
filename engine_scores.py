"""Stockfish access shared by the board and historical benchmarks."""
from contextlib import nullcontext
import os
from pathlib import Path

import chess.engine

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_STOCKFISH = PROJECT_DIR / ".stockfish" / "stockfish"
STOCKFISH_PATH = os.environ.get(
    "STOCKFISH_PATH", str(LOCAL_STOCKFISH) if LOCAL_STOCKFISH.is_file() else "stockfish"
)


def get_stockfish_evaluations(board: chess.Board, depth: int, engine=None) -> dict:
    engine_context = nullcontext(engine) if engine is not None else chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    with engine_context as active_engine:
        infos = active_engine.analyse(
            board,
            chess.engine.Limit(depth=depth),
            multipv=board.legal_moves.count(),
            game=object(),
        )
    return {info["pv"][0]: info["score"].relative for info in infos}
