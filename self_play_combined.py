"""Play resumable local games with the board's combined sampler on both sides."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import random
from threading import Lock

import chess
import chess.engine
import torch

from human_moves import CHALLENGER_COEFFICIENTS, PLAY_PROBABILITY_CUTOFF
from server import (
    BOARD_ANALYSIS_DEPTH, COMBINED_POLICY_NAME, REPERTOIRE_CHECKPOINT,
    STOCKFISH_PATH, combined_play_probabilities, combined_play_scores, repertoire_policy,
)

ROOT = REPERTOIRE_CHECKPOINT.parent
PLY_LIMIT = 240
OPENING_CACHE_LOCKS = [Lock() for _ in range(32)]
OPENING_CACHE = [{} for _ in OPENING_CACHE_LOCKS]


def score(board, engine, depth):
    moves, losses, features, style, _ = combined_play_scores(board, engine, depth=depth)
    probabilities = combined_play_probabilities(features)
    return moves, losses, style, probabilities


def opening_scores(board, history, engine, depth):
    key = (depth, tuple(history))
    bucket = hash(key) % len(OPENING_CACHE)
    with OPENING_CACHE_LOCKS[bucket]:
        cache = OPENING_CACHE[bucket]
        if key in cache:
            return cache[key]
        if len(cache) < 128:
            result = score(board, engine, depth)
            cache[key] = result
            return result
    return score(board, engine, depth)


def play(job, seed, depth):
    start, prefix, index = job
    rng = random.Random(f"{seed}:{start}:{index}")
    board = chess.Board()
    for san in prefix.split():
        board.push_san(san)
    history = [move.uci() for move in board.move_stack]
    prefix_length = len(history)
    decisions = []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        while True:
            if board.ply() < 24:
                moves, losses, style, probabilities = opening_scores(board, history, engine, depth)
            else:
                moves, losses, style, probabilities = score(board, engine, depth)
            selected = rng.choices(range(len(moves)), probabilities, k=1)[0]
            move = moves[selected]
            uci = move.uci()
            decisions.append({
                "move": uci, "probability": float(probabilities[selected]),
                "style_probability": float(style[move]), "tactical_loss": int(losses[selected]),
            })
            history.append(uci)
            board.push(move)
            outcome = board.outcome()
            if outcome:
                result, termination = outcome.result(), outcome.termination.name.lower()
            elif board.is_repetition(3) or board.is_fifty_moves():
                result = "1/2-1/2"
                termination = "threefold_repetition" if board.is_repetition(3) else "fifty_moves"
            elif board.ply() >= PLY_LIMIT:
                result, termination = "*", "ply_cap"
            else:
                continue
            return {"start": start, "game": index, "prefix": history[:prefix_length],
                    "decisions": decisions, "result": result, "termination": termination}


def write_json(path, payload):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=2) + "\n")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, default=ROOT / "self-play-500/config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "self-play-phase-refit-taper0.5")
    parser.add_argument("--games-per-start", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--depth", type=int, default=BOARD_ANALYSIS_DEPTH)
    parser.add_argument("--seed", type=int, default=402614)
    args = parser.parse_args()
    if min(args.games_per_start, args.workers, args.depth) < 1:
        parser.error("Games per start, workers, and depth must be positive")
    torch.set_num_threads(1)
    repertoire_policy()
    starts = json.loads(args.starts.read_text())["starts"]
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("This output directory already has a running job")
    games_dir = args.output / "games"
    games_dir.mkdir(exist_ok=True)
    config = {
        "sampler": COMBINED_POLICY_NAME.replace(f"stockfish-d{BOARD_ANALYSIS_DEPTH}", f"stockfish-d{args.depth}"),
        "checkpoint_sha256": hashlib.sha256(REPERTOIRE_CHECKPOINT.read_bytes()).hexdigest(),
        "tactical_depth": args.depth,
        "probability_taper": PLAY_PROBABILITY_CUTOFF,
        "coefficients": CHALLENGER_COEFFICIENTS.tolist(),
        "seed": args.seed, "max_plies": PLY_LIMIT, "games_per_start": args.games_per_start, "starts": starts,
    }
    config_path = args.output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        parser.error("Existing results use a different configuration")
    write_json(config_path, config)
    jobs = [(start, prefix, index) for index in range(args.games_per_start) for start, prefix in starts.items()]
    paths = {job: games_dir / f"{job[0]}-{job[2]:04}.json" for job in jobs}
    results = [json.loads(path.read_text()) for path in paths.values() if path.exists()]
    pending = [job for job, path in paths.items() if not path.exists()]
    counts = Counter(game["termination"] for game in results)
    outcomes = Counter(game["result"] for game in results)

    def report(stage):
        write_json(args.output / "status.json", {
            "stage": stage, "completed": sum(counts.values()), "planned": len(jobs),
            "terminations": dict(counts), "outcomes": dict(outcomes),
        })

    report("running")
    print(f"Starting {len(pending)} games across {len(starts)} positions at depth {args.depth}", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(play, job, args.seed, args.depth): job for job in pending}
            for future in as_completed(futures):
                try:
                    game = future.result()
                except Exception:
                    for queued in futures:
                        queued.cancel()
                    raise
                write_json(paths[futures[future]], game)
                counts[game["termination"]] += 1
                outcomes[game["result"]] += 1
                report("running")
                print(f"{sum(counts.values())}/{len(jobs)} {game['start']} {game['result']} {game['termination']}", flush=True)
    except Exception:
        report("failed")
        raise
    report("complete")


if __name__ == "__main__":
    main()
