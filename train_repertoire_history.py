"""Train a causal move policy as the London and Modern corpus reaches each milestone."""
import argparse
from contextlib import closing
import fcntl
from itertools import islice, zip_longest
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import chess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from repertoire_corpus import ROOT, status

from repertoire_policy import CONTEXT, OVERLAP, PROMOTIONS, HistoryPolicy, move_token

BATCH = 32
MILESTONES = (10_000, 100_000, 1_000_000)


def game_segments(rows):
    for side, rating, opponent_rating, speed, text in rows:
        moves = [chess.Move.from_uci(uci) for uci in text.split()]
        if len(moves) < 4:
            continue
        tokens = np.asarray([move_token(move) for move in moves], dtype=np.int64)
        player = int(side == "black")
        for offset in range(0, len(tokens), CONTEXT - OVERLAP):
            stop = min(offset + CONTEXT, len(tokens))
            target = tokens[offset:stop]
            preceding = tokens[max(0, offset - 1):stop - 1]
            if offset == 0:
                preceding = np.concatenate((np.array([[64, 64, 0]]), preceding))
            score = np.arange(offset, stop) % 2 == player
            if offset:
                score[:OVERLAP] = False
            if score.any():
                yield preceding, target, score, player, (rating, opponent_rating), int(speed == "rapid")
            if stop == len(tokens):
                break


def batches(rows):
    examples = game_segments(rows)
    while batch := list(islice(examples, BATCH)):
        yield batch


def batch_loss(model, batch, device):
    length = max(len(example[1]) for example in batch)
    previous = np.zeros((len(batch), length, 3), dtype=np.int64)
    previous[..., :2] = 64
    targets = np.zeros_like(previous)
    score = np.zeros((len(batch), length), dtype=bool)
    for index, (history, moves, valid, _, _, _) in enumerate(batch):
        previous[index, :len(history)] = history
        targets[index, :len(moves)] = moves
        score[index, :len(moves)] = valid
    previous, targets, score = (torch.from_numpy(value).to(device) for value in (previous, targets, score))
    side = torch.tensor([example[3] for example in batch], device=device)
    ratings = (torch.tensor([example[4] for example in batch], device=device, dtype=torch.float32) - 2200) / 400
    rapid = torch.tensor([example[5] for example in batch], device=device)
    parts = model(previous, targets, side, ratings, rapid)
    scored = score.sum()
    loss = sum((F.cross_entropy(logits.transpose(1, 2), targets[..., field], reduction="none") * score).sum()
               for field, logits in enumerate(parts))
    return loss / scored, scored


def fetch_games(db, split, side, cutoff, limit):
    # The cutoff freezes the training cohort even while acquisition adds new rows.
    return db.execute("""
        SELECT side, rating, opponent_rating, speed, moves FROM games
        WHERE split = ? AND side = ? AND rowid <= ? ORDER BY rowid LIMIT ?
    """, (split, side, cutoff, limit))


def interleave(white, black):
    for pair in zip_longest(white, black):
        yield from (row for row in pair if row is not None)


def evaluate(model, db, cutoff, device):
    model.eval()
    results = {}
    with torch.inference_mode():
        for side in ("white", "black"):
            total, positions = 0.0, 0
            for batch in batches(fetch_games(db, "test", side, cutoff, 1000)):
                average, count = batch_loss(model, batch, device)
                count = int(count.item())
                total += float(average.item()) * count
                positions += count
            if positions:
                results[side] = {"log_loss": total / positions, "positions": positions}
    return results


def persist(target, checkpoint):
    temp = target.with_suffix(".tmp")
    torch.save(checkpoint, temp)
    temp.replace(target)


def train(root, db, target, limits, device, resume):
    model = HistoryPolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    cutoff = resume["cutoff"] if resume else db.execute("SELECT max(rowid) FROM games").fetchone()[0]
    limits = resume.get("limits", limits) if resume else limits
    completed = resume["batch"] if resume else 0
    positions = resume["positions"] if resume else 0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if resume.get("complete"):
            return
    model.train()
    batch_number = completed

    def save(complete=False, evaluation=None):
        persist(target, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "cutoff": cutoff,
            "batch": batch_number, "positions": positions, "complete": complete,
            "evaluation": evaluation, "context": CONTEXT, "limits": limits,
        })

    rows = interleave(*(fetch_games(db, "train", side, cutoff, limits[side]) for side in ("white", "black")))
    cohort = f"{limits['white']:,} White and {limits['black']:,} Black games"
    for batch_number, batch in enumerate(islice(batches(rows), completed, None), completed + 1):
        optimizer.zero_grad()
        loss, count = batch_loss(model, batch, device)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        positions += int(count.item())
        if batch_number == 1 or batch_number % 25 == 0:
            detail = f"{cohort} · {positions:,} decisions trained · batch {batch_number:,} · {device}"
            status(root, "training", stage="Training causal policy", detail=detail, recent_batch_loss=float(loss.item()))
            print(detail, flush=True)
        if batch_number % 100 == 0:
            save()
    status(root, "training", stage="Evaluating 2500+ holdout", detail=cohort)
    report = evaluate(model, db, cutoff, device)
    save(True, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--milestones", type=int, nargs="+", default=MILESTONES)
    parser.add_argument("--balanced", action="store_true", help="Wait for both colors at each size")
    parser.add_argument("--evaluate-against", type=Path, help="Compare the completed policy with this checkpoint")
    args = parser.parse_args()
    if min(args.milestones) <= 0:
        parser.error("milestones must be positive")
    args.root.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    evaluation = ""
    with (args.root / "training.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        milestones = sorted(set(args.milestones))
        last_limits = {}
        last_checkpoint = None
        queue = [(str(value), value, value if args.balanced else max(milestones[0], (value + 3) // 4))
                 for value in milestones]
        if not args.balanced and 100_000 in milestones and len(milestones) > 1:
            index = milestones.index(100_000) + 1
            queue.insert(index, ("100000-balanced", 100_000, 100_000))
        for label, milestone, minimum in (*queue, ("final", milestones[-1], 1)):
            while True:
                try:
                    with closing(sqlite3.connect(f"file:{args.root / 'games.sqlite'}?mode=ro", uri=True)) as db:
                        counts = dict(db.execute("SELECT side, count(*) FROM games WHERE split='train' GROUP BY side"))
                        receipt = args.root / "acquisition.json"
                        stage = json.loads(receipt.read_text())["stage"] if receipt.exists() else ""
                        sides = ("white", "black")
                        limits = {side: min(milestone, counts.get(side, 0)) for side in sides}
                        finished = stage in ("Source exhausted", "Target reached")
                        enough = max(limits.values()) >= milestone and min(limits.values()) >= minimum
                        name = f"{milestone}-final" if label == "final" and milestone != MILESTONES[-1] else label
                        target = args.root / f"policy-{name}.pt"
                        if label == "final" and finished and limits == last_limits:
                            break
                        if finished and label != "final" and not enough and not target.exists():
                            break
                        ready = finished if label == "final" else enough
                        if target.exists() or (ready and min(limits.values()) > 0):
                            resume = torch.load(target, map_location=device, weights_only=True) if target.exists() else None
                            train(args.root, db, target, limits, device, resume)
                            checkpoint = torch.load(target, map_location="cpu", weights_only=True)
                            last_checkpoint = target
                            last_limits = checkpoint.get("limits", {side: milestone for side in sides})
                            evaluation = " · ".join(
                                f"{side.title()} raw loss {value['log_loss']:.3f} on {value['positions']:,} moves"
                                for side, value in checkpoint["evaluation"].items()
                            )
                            break
                        if finished:
                            status(args.root, "training", stage="Insufficient games", detail="Source exhausted before both colors had training games")
                            return
                except sqlite3.OperationalError as error:
                    if "no such table" not in str(error) and "unable to open database" not in str(error):
                        raise
                    counts = {}
                threshold = "Final corpus pass after acquisition" if label == "final" else (
                    f"Next milestone {milestone:,} · smaller side needs {minimum:,}"
                )
                status(args.root, "training", stage="Queued for training", evaluation=evaluation,
                       detail=f"{threshold} · White {counts.get('white', 0):,} · Black {counts.get('black', 0):,}")
                time.sleep(20)
        if args.evaluate_against and last_checkpoint:
            output = args.root / f"scale-{milestones[-1]}-legal-evaluation.json"
            status(args.root, "training", stage="Comparing legal moves and opening lines",
                   detail=last_checkpoint.name, evaluation=evaluation)
            try:
                subprocess.run([
                    sys.executable, str(Path(__file__).with_name("evaluate_repertoire_history.py")),
                    "--root", str(args.root), "--baseline", str(args.evaluate_against),
                    "--candidate", str(last_checkpoint), "--output", str(output),
                ], check=True)
            except subprocess.CalledProcessError:
                status(args.root, "training", stage="Evaluation interrupted", detail=last_checkpoint.name,
                       evaluation=evaluation)
                raise
            comparison = json.loads(output.read_text())["comparison"]
            evaluation = " · ".join(
                f"{side.title()} legal log loss {scores['baseline']['legal_log_loss']:.3f} → "
                f"{scores['candidate']['legal_log_loss']:.3f} on {scores['decisions']:,} rapid moves"
                for side, scores in comparison.items()
            )
        status(args.root, "training", stage="Training queue complete", evaluation=evaluation)


if __name__ == "__main__":
    main()
