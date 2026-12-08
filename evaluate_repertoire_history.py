"""Compare history checkpoints on identical legal rapid moves and opening probes."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import chess
import numpy as np
import torch

from repertoire_corpus import ROOT
from repertoire_policy import HistoryPolicy, history_start, legal_log_probabilities, move_token


def examples(game_id, side, rating, opponent, transcript):
    board = chess.Board()
    history = [(64, 64, 0)]
    moves = [chess.Move.from_uci(uci) for uci in transcript.split()]
    for ply, move in enumerate(moves):
        if len(moves) >= 4 and board.turn == (side == "white"):
            start = history_start(ply)
            yield history[start:], list(board.legal_moves), move, side, rating, opponent, game_id
        board.push(move)
        history.append(move_token(move))


def opening_probes():
    yield "London 1.d4", "white", "", "d2d4"
    yield "London after 1.d4 d5", "white", "d2d4 d7d5", "c1f4"
    yield "London after Nf3", "white", "d2d4 d7d5 g1f3 g8f6", "c1f4"
    for first, reply in (("e2e4", "d2d4"), ("d2d4", "c2c4"), ("c2c4", "b1c3"), ("g1f3", "d2d4")):
        yield f"Modern after {first}", "black", first, "g7g6"
        yield f"Fianchetto after {first}", "black", f"{first} g7g6 {reply}", "f8g7"


def score(model, rows, device):
    with torch.inference_mode():
        for start in range(0, len(rows), 48):
            batch = rows[start:start + 48]
            lengths = [len(row[0]) for row in batch]
            previous = torch.zeros((len(batch), max(lengths), 3), dtype=torch.long, device=device)
            for index, row in enumerate(batch):
                previous[index, :lengths[index]] = torch.tensor(row[0], device=device)
            side = torch.tensor([row[3] == "black" for row in batch], dtype=torch.long, device=device)
            ratings = torch.tensor([row[4:6] for row in batch], dtype=torch.float32, device=device)
            encoded = model.encode(previous, side, (ratings - 2200) / 400, torch.ones_like(side))
            states = encoded[torch.arange(len(batch), device=device), torch.tensor(lengths, device=device) - 1]
            for row, state in zip(batch, states, strict=True):
                yield legal_log_probabilities(model, state, row[1]).cpu().numpy()


def evaluate(path, rows, probes, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not checkpoint["complete"]:
        raise ValueError(f"Training is incomplete for {path.name}")
    model = HistoryPolicy().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    series = {"white": [], "black": []}
    results = iter(score(model, rows + [row for _, row in probes], device))
    for row in rows:
        probabilities = next(results)
        chosen = row[1].index(row[2])
        series[row[3]].append((row[6], -float(probabilities[chosen]), int(probabilities.argmax() == chosen)))
    openings = {}
    for label, row in probes:
        probabilities = next(results)
        openings[label] = {
            "expected": row[2].uci(),
            "probability": float(np.exp(probabilities[row[1].index(row[2])])),
            "top_move": row[1][probabilities.argmax()].uci(),
        }
    return {"training_games": checkpoint["limits"], "opening_probes": openings}, series


def comparison(baseline, candidate):
    results = {}
    for side in ("white", "black"):
        groups = defaultdict(list)
        for before, after in zip(baseline[side], candidate[side], strict=True):
            assert before[0] == after[0]
            groups[before[0]].append(after[1] - before[1])
        game_losses = np.array([sum(group) for group in groups.values()])
        game_sizes = np.array([len(group) for group in groups.values()])
        draws = np.random.default_rng(917).integers(len(groups), size=(5000, len(groups)))
        changes = game_losses[draws].sum(axis=1) / game_sizes[draws].sum(axis=1)
        entry = {
            "games": len(groups), "decisions": int(game_sizes.sum()),
            "delta_game_bootstrap_95pct": np.percentile(changes, [2.5, 97.5]).tolist(),
        }
        for label, series in (("baseline", baseline[side]), ("candidate", candidate[side])):
            entry[label] = {
                "legal_log_loss": float(np.mean([row[1] for row in series])),
                "top1": float(np.mean([row[2] for row in series])),
            }
        results[side] = entry
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    with closing(sqlite3.connect(f"{(args.root / 'games.sqlite').resolve().as_uri()}?mode=ro", uri=True)) as db:
        games = db.execute("""
            SELECT rowid, side, rating, opponent_rating, moves FROM games
            WHERE split='test' AND speed='rapid' ORDER BY rowid
        """).fetchall()
    rows = [row for game in games for row in examples(*game)]
    probes = []
    for label, side, transcript, expected in opening_probes():
        board = chess.Board()
        history = [(64, 64, 0)]
        for uci in transcript.split():
            move = board.push_uci(uci)
            history.append(move_token(move))
        probes.append((label, (history, list(board.legal_moves), chess.Move.from_uci(expected), side, 2500, 2500, None)))
    baseline_report, baseline = evaluate(args.baseline, rows, probes, device)
    candidate_report, candidate = evaluate(args.candidate, rows, probes, device)
    report = {"baseline": baseline_report, "candidate": candidate_report, "comparison": comparison(baseline, candidate)}
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report["comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
