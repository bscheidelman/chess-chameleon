"""Train on the acquired London and Modern games, resuming each requested size."""
import argparse
from contextlib import closing
import fcntl
from itertools import islice, zip_longest
from pathlib import Path
import sqlite3

import chess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from repertoire_corpus import ROOT
from repertoire_policy import CONTEXT, OVERLAP, START_TOKEN, STRIDE, HistoryPolicy, load_policy, move_token, normalized_ratings

BATCH = 32
SIDES = ("white", "black")


def game_segments(rows):
    for side, rating, opponent_rating, speed, text in rows:
        moves = text.split()
        if len(moves) < 4:
            continue
        encoded = [move_token(chess.Move.from_uci(uci)) for uci in moves]
        tokens = np.asarray([START_TOKEN, *encoded], dtype=np.int64)
        player = int(side == "black")
        for offset in range(0, len(moves), STRIDE):
            stop = min(offset + CONTEXT, len(moves))
            preceding = tokens[offset:stop]
            target = tokens[offset + 1:stop + 1]
            score = np.arange(offset, stop) % 2 == player
            if offset:
                score[:OVERLAP] = False
            if score.any():
                yield preceding, target, score, player, (rating, opponent_rating), int(speed == "rapid")
            if stop == len(moves):
                break


def batches(rows):
    examples = game_segments(rows)
    while batch := list(islice(examples, BATCH)):
        yield batch


def batch_loss(model, batch, device):
    length = max(len(example[1]) for example in batch)
    previous = np.empty((len(batch), length, 3), dtype=np.int64)
    previous[:] = START_TOKEN
    targets = np.zeros_like(previous)
    score = np.zeros((len(batch), length), dtype=bool)
    for index, (history, moves, valid, _, _, _) in enumerate(batch):
        previous[index, :len(history)] = history
        targets[index, :len(moves)] = moves
        score[index, :len(moves)] = valid
    previous, targets, score = (torch.from_numpy(value).to(device) for value in (previous, targets, score))
    side = torch.tensor([example[3] for example in batch], device=device)
    ratings = normalized_ratings([example[4] for example in batch], device)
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
        for side in SIDES:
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


def train(db, target, limits, device):
    resume = torch.load(target, map_location=device, weights_only=True) if target.exists() else None
    if resume and resume["limits"] != limits:
        raise ValueError(f"{target} covers {resume['limits']}, expected {limits}")
    if resume and resume["complete"]:
        print(f"{target} already complete")
        return
    model = HistoryPolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    cutoff = resume["cutoff"] if resume else db.execute("SELECT max(rowid) FROM games").fetchone()[0]
    completed = resume["batch"] if resume else 0
    positions = resume["positions"] if resume else 0
    if resume:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
    model.train()
    batch_number = completed

    def save(complete=False, evaluation=None):
        persist(target, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "cutoff": cutoff,
            "batch": batch_number, "positions": positions, "complete": complete,
            "evaluation": evaluation, "context": CONTEXT, "limits": limits,
        })

    rows = interleave(*(fetch_games(db, "train", side, cutoff, limits[side]) for side in SIDES))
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
            print(f"{detail} · batch loss {loss.item():.4f}", flush=True)
        if batch_number % 100 == 0:
            save()
    report = evaluate(model, db, cutoff, device)
    save(True, report)
    print(f"{target} complete · raw loss by side {report}", flush=True)


def export_policy(checkpoint, output):
    """Keep optimizer state and training metadata out of the board bundle."""
    model, limits = load_policy(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    persist(output, {"model": model.state_dict(), "complete": True, "limits": limits})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--milestones", type=int, nargs="+", default=[4_000_000])
    parser.add_argument("--balanced", action="store_true", help="Require the full quota for both colors")
    parser.add_argument("--evaluate-against", type=Path, help="Compare the largest policy with this checkpoint")
    parser.add_argument("--export", type=Path, help="Write a play-only copy of the largest trained checkpoint")
    args = parser.parse_args()
    milestones = sorted(set(args.milestones))
    if milestones[0] <= 0:
        parser.error("milestones must be positive")
    database = args.root / "games.sqlite"
    if not database.exists():
        parser.error(f"Run repertoire_corpus.py first to create {database}")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.set_num_threads(4)
    with (args.root / "training.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
            counts = dict(db.execute("SELECT side, count(*) FROM games WHERE split='train' GROUP BY side"))
            available = [counts.get(side, 0) for side in SIDES]
            capacity = min(available) if args.balanced else max(available)
            if min(available) == 0 or capacity < milestones[-1]:
                parser.error(f"Insufficient training games {counts}. Finish acquisition or lower --milestones")
            for milestone in milestones:
                target = args.root / f"policy-{milestone}.pt"
                limits = {side: min(milestone, counts[side]) for side in SIDES}
                train(db, target, limits, device)
        if args.export:
            if args.export.resolve() in {(args.root / f"policy-{m}.pt").resolve() for m in milestones}:
                parser.error("Export to a separate file to preserve resumable checkpoints")
            export_policy(target, args.export)
        if args.evaluate_against:
            from evaluate_repertoire_history import compare_checkpoints
            output = args.root / f"scale-{milestones[-1]}-legal-evaluation.json"
            compare_checkpoints(args.root, args.evaluate_against, target, output, device)


if __name__ == "__main__":
    main()
