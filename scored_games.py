"""Join scored legal moves to the human decisions that produced them."""
import json
from pathlib import Path

ROOT = Path(".black-training")


def read_scores(folder, rows):
    """Preserve scoring order. Older phase caches store an object per line."""
    seen = set()
    with (folder / "positions.jsonl").open() as stream:
        for line in stream:
            entry = json.loads(line)
            if isinstance(entry, dict):
                index, data = entry["index"], entry["result"]
            else:
                index, data = entry
            if "error" in data or data.get("timeout"):
                continue
            if index in seen or not 0 <= index < len(rows):
                raise ValueError(f"{folder}: invalid or duplicate sample index {index}")
            seen.add(index)
            if "features" in data:
                data["baseline"] = data.pop("features")
            if "moves" in data and data["moves"][data["target"]] != rows[index]["played"]:
                raise ValueError(f"{folder}: human move mismatch at sample {index}")
            yield index, data


def score_sample(sample, output):
    """Rebuild legal-move inputs from retained UCI histories into a new cache."""
    import chess.engine
    from engine_scores import STOCKFISH_PATH
    from game_records import replay
    from gameplay import score_candidates

    rows = json.loads(sample.read_text())
    with output.open("x") as stream, chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        for i, row in enumerate(rows):
            board = replay(row["history"])
            candidates = score_candidates(board, engine)
            data = candidates.record(board)
            data["target"] = data["moves"].index(row["played"])
            stream.write(json.dumps([i, data]) + "\n")
            stream.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=score_sample.__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score_sample(args.sample, args.output)
