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

from human_moves import PHASE_COEFFICIENTS, PLAY_PROBABILITY_CUTOFF, sample_move
from endgame_policy import ANCHOR_PATH, MISTAKE_PATH
from winning_policy import MODEL_PATH
from engine_scores import STOCKFISH_PATH
from game_records import board_result
from gameplay import (
    BASELINE_POLICY_NAME, BOARD_ANALYSIS_DEPTH, COMBINED_POLICY_NAME, REPERTOIRE_CHECKPOINT,
    gameplay_distribution, load_models,
)

ROOT = Path(__file__).resolve().parent / ".black-training/repertoire-history-2200"
PLY_LIMIT = 240
# Keep the original regression positions available independently of past runs.
DEFAULT_STARTS = {
    "standard": "",
    "london_d5": "d4 d5 Bf4",
    "london_nf6": "d4 Nf6 Nf3 d5 Bf4",
    "london_qga_deviation": "d4 d5 c4 dxc4 Nf3 b5 Nc3 c6",
    "modern_e4": "e4 g6 d4 Bg7 Nc3 d6",
    "modern_d4": "d4 g6 c4 Bg7 Nc3 d6",
    "modern_c4": "c4 g6 Nc3 Bg7",
    "modern_nf3": "Nf3 g6 g3 Bg7",
    "black_review_position": "e4 g6 d4 Bg7 Nc3 c5 Nf3 cxd4 Nxd4 Nc6 Be3 Nf6 f3 O-O Bc4 d5 exd5",
    "white_review_position": "d4 d5 c4 dxc4 Nf3 b5 Nc3 c6 Bf4 e6 e3 a5 Be2 Na6 a3 Bb7 O-O Qb6 b4 a4 Nxa4 bxa4 Nd2 Nf6 g4 Be7 Qc1 Nd5 Nxc4 Qd8 h3 Bh4"
}
OPENING_CACHE_LOCKS = [Lock() for _ in range(32)]
OPENING_CACHE = [{} for _ in OPENING_CACHE_LOCKS]


def score(board, engine, depth):
    distribution = gameplay_distribution(board, engine, depth=depth)
    scores = distribution.candidates
    return scores.moves, scores.losses, scores.style, distribution.probabilities


def opening_scores(board, engine, depth):
    key = (depth, tuple(board.move_stack))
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
    decisions = []
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH) as engine:
        while True:
            if board.ply() < 24:
                moves, losses, style, probabilities = opening_scores(board, engine, depth)
            else:
                moves, losses, style, probabilities = score(board, engine, depth)
            selected = sample_move(range(len(moves)), probabilities, rng)
            move = moves[selected]
            uci = move.uci()
            decisions.append({
                "move": uci, "probability": float(probabilities[selected]),
                "style_probability": float(style[move]), "tactical_loss": int(losses[selected]),
            })
            board.push(move)
            outcome = board_result(board)
            if outcome:
                result, termination = outcome
            elif board.ply() >= PLY_LIMIT:
                result, termination = "*", "ply_cap"
            else:
                continue
            return {"start": start, "game": index, "prefix": history,
                    "decisions": decisions, "result": result, "termination": termination}


def write_json(path, payload):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=2) + "\n")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=Path, help="JSON file with a starts mapping from position name to SAN prefix")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--games-per-start", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--depth", type=int, default=BOARD_ANALYSIS_DEPTH)
    parser.add_argument("--seed", type=int, default=402614)
    args = parser.parse_args()
    use_endgame_head = args.depth == BOARD_ANALYSIS_DEPTH
    if args.output is None:
        suffix = "winning-distance-v1" if use_endgame_head else f"phase-refit-taper0.5-d{args.depth}"
        args.output = ROOT / f"self-play-{suffix}"
    if min(args.games_per_start, args.workers, args.depth) < 1:
        parser.error("Games per start, workers, and depth must be positive")
    torch.set_num_threads(1)
    load_models(args.depth)
    starts = json.loads(args.starts.read_text())["starts"] if args.starts else DEFAULT_STARTS
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("This output directory already has a running job")
    games_dir = args.output / "games"
    games_dir.mkdir(exist_ok=True)
    config = {
        "sampler": (COMBINED_POLICY_NAME if use_endgame_head else BASELINE_POLICY_NAME.replace(
            f"stockfish-d{BOARD_ANALYSIS_DEPTH}", f"stockfish-d{args.depth}")),
        "checkpoint_sha256": hashlib.sha256(REPERTOIRE_CHECKPOINT.read_bytes()).hexdigest(),
        "tactical_depth": args.depth,
        "probability_taper": PLAY_PROBABILITY_CUTOFF,
        "coefficients": PHASE_COEFFICIENTS.tolist(),
        "seed": args.seed, "max_plies": PLY_LIMIT, "games_per_start": args.games_per_start, "starts": starts,
    }
    if use_endgame_head:
        config["winning_sha256"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        config["endgame_checkpoints_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (ANCHOR_PATH, MISTAKE_PATH)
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
