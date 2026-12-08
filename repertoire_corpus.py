"""Build a resumable London and Modern corpus from compact Lichess-derived Parquet."""
import argparse
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import time
import re
import tempfile

import duckdb

ROOT = Path(".black-training/repertoire-history-2200")
SOURCE = "LegumMagister/chsm8-pre-training"
HUB = f"https://huggingface.co/datasets/{SOURCE}"
API = f"https://huggingface.co/api/datasets/{SOURCE}"
SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    month TEXT NOT NULL, row_idx INTEGER NOT NULL, side TEXT NOT NULL,
    split TEXT NOT NULL, rating INTEGER NOT NULL, opponent_rating INTEGER NOT NULL,
    first_move TEXT NOT NULL, speed TEXT NOT NULL, moves TEXT NOT NULL,
    PRIMARY KEY (month, row_idx, side)
);
CREATE TABLE IF NOT EXISTS shards (
    path TEXT PRIMARY KEY, source_bytes INTEGER NOT NULL, scanned INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS expansions (target INTEGER PRIMARY KEY, prior_target INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS backfill (
    target INTEGER NOT NULL, path TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (target, path)
);
"""
QUERY = """
WITH candidate AS (
    SELECT month, row_idx, white, black, white_elo, black_elo, moves,
           string_split(moves, ' ') AS plies,
           CASE WHEN tc_base + 40 * tc_increment >= 480 THEN 'rapid' ELSE 'blitz' END AS speed
    FROM read_parquet(?)
    WHERE tc_base + 40 * tc_increment BETWEEN 180 AND 1499
      AND white_elo >= 1800 AND black_elo >= 1800
      AND coalesce(white_title, '') <> 'BOT' AND coalesce(black_title, '') <> 'BOT'
)
SELECT month, row_idx, 'white', white, black, white_elo, black_elo, plies[1], speed, moves
FROM candidate
WHERE plies[1] = 'd2d4' AND white_elo >= 2200
  AND 'c1f4' IN (plies[3], plies[5], plies[7], plies[9])
UNION ALL
SELECT month, row_idx, 'black', black, white, black_elo, white_elo, plies[1], speed, moves
FROM candidate
WHERE black_elo >= 2200 AND plies[1] IN ('e2e4', 'd2d4', 'c2c4', 'g1f3') AND plies[2] = 'g7g6'
  AND 'f8g7' IN (plies[4], plies[6], plies[8], plies[10])
ORDER BY 1, 2, 3
"""
HOLDOUT = "2026-06"


def status(root, name, **data):
    target = root / f"{name}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"updated": time.time(), **data}, indent=2) + "\n")
    temporary.replace(target)


def fetch_json(url):
    response = subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "30",
        "--retry", "4", "--retry-delay", "5", url,
    ])
    return json.loads(response)


def player_holdout(name):
    return int.from_bytes(hashlib.blake2b(name.casefold().encode(), digest_size=4).digest(), "big") % 10 == 0


def accepted(rows, remaining):
    for month, row_idx, side, player, opponent, rating, opponent_rating, first, speed, moves in rows:
        if month == HOLDOUT:
            if speed != "rapid" or not player_holdout(player) or rating < 2500:
                continue
            split = "test"
        elif remaining[side] <= 0 or player_holdout(player) or player_holdout(opponent):
            continue
        else:
            split = "train"
            remaining[side] -= 1
        yield month, row_idx, side, split, rating, opponent_rating, first, speed, moves


def totals(db):
    return [dict(zip(("side", "split", "rating_band", "first_move", "speed", "games"), row))
            for row in db.execute("""
                SELECT side, split,
                       CASE WHEN rating >= 2500 THEN '2500+' WHEN rating >= 2200 THEN '2200–2499'
                            ELSE '1800–2199' END,
                       first_move, speed, count(*)
                FROM games GROUP BY 1, 2, 3, 4, 5 ORDER BY 1, 2, 3, 4, 5
            """)]


def plan_backfill(db, target, prior_target):
    if prior_target is None or db.execute("SELECT 1 FROM expansions WHERE target=?", (target,)).fetchone():
        return
    boundaries = []
    for side in ("white", "black"):
        row = db.execute("""
            SELECT month, row_idx FROM games WHERE split='train' AND side=?
            ORDER BY rowid LIMIT 1 OFFSET ?
        """, (side, prior_target - 1)).fetchone()
        if row is None:
            raise ValueError(f"{side} has fewer than {prior_target:,} games")
        boundaries.append(row)
    # CHSM8's row_idx is zero-based within each month, and parts are in row order.
    offsets = Counter()
    paths = []
    for path, size in db.execute("SELECT path, scanned FROM shards ORDER BY path"):
        month = Path(path).parent.name
        end = offsets[month] + size
        if any(month < boundary_month or (month == boundary_month and end > boundary_row)
               for boundary_month, boundary_row in boundaries):
            paths.append((target, path))
        offsets[month] = end
    with db:
        db.execute("INSERT INTO expansions VALUES (?, ?)", (target, prior_target))
        db.executemany("INSERT INTO backfill (target,path) VALUES (?, ?)", paths)
    print(f"Queued {len(paths)} previously scanned shards affected by the old cap", flush=True)


def manifest(root, revision):
    path = root / f"manifest-{revision}.json"
    if not path.exists():
        url = f"{API}/tree/{revision}/data?recursive=true&limit=1000"
        files = []
        while url:
            with tempfile.NamedTemporaryFile() as headers:
                raw = subprocess.check_output([
                    "curl", "-fsSL", "--retry", "5", "--max-time", "45", "-D", headers.name, url,
                ])
                headers.seek(0)
                links = re.findall(r'<([^>]+)>;\s*rel="next"', headers.read().decode())
            files.extend(item for item in json.loads(raw) if item["path"].endswith(".parquet"))
            url = links[-1] if links else None
        if not files:
            raise ValueError("Source manifest contains no Parquet shards")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(files))
        temporary.replace(path)
    entries = json.loads(path.read_text())
    # Stable sort keeps part numbers ascending within a descending month.
    return sorted(sorted(entries, key=lambda entry: entry["path"]),
                  key=lambda entry: Path(entry["path"]).parent.name, reverse=True)


def group_key(row):
    return tuple(row[field] for field in ("side", "split", "rating_band", "first_move", "speed"))


def acquire(root, db, target, prior_target=None):
    revision_file = root / "source.json"
    if not revision_file.exists():
        info = fetch_json(API)
        status(root, "source", dataset=SOURCE, revision=info["sha"])
    revision = json.loads(revision_file.read_text())["revision"]
    plan_backfill(db, target, prior_target)
    pending = {row[0] for row in db.execute("SELECT path FROM backfill WHERE target=? AND done=0", (target,))}
    completed = {row[0] for row in db.execute("SELECT path FROM shards")}
    counts = totals(db)
    groups = {group_key(row): row for row in counts}
    scanned, source_bytes = db.execute(
        "SELECT coalesce(sum(scanned),0), coalesce(sum(source_bytes),0) FROM shards"
    ).fetchone()
    train = {side: sum(r["games"] for r in counts if r["side"] == side and r["split"] == "train")
             for side in ("white", "black")}

    def publish(stage, **detail):
        status(root, "acquisition", stage=stage, target_per_side=target, games=counts,
               scanned=scanned, source_bytes=source_bytes, shards=len(completed),
               backfill_remaining=len(pending), **detail)

    if all(count >= target for count in train.values()):
        publish("Target reached")
        return

    publish("Preparing source manifest")
    entries = manifest(root, revision)
    engine = duckdb.connect(config={"threads": 3})
    for item in entries:
        path = item["path"]
        replaying = path in pending
        if path in completed and not replaying:
            continue
        # Keep at most one upstream file on disk alongside the filtered corpus.
        stage = root / "staging" / Path(path).parent.name
        stage.mkdir(parents=True, exist_ok=True)
        partial = stage / Path(path).name
        publish("Downloading", active=path, active_total=item["size"], partial=str(partial))
        if not partial.exists() or partial.stat().st_size != item["size"]:
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                            "--retry", "5", "--retry-delay", "10", "--connect-timeout", "30",
                            "--speed-time", "90", "--speed-limit", "1024", "--continue-at", "-",
                            "--output", str(partial), f"{HUB}/resolve/{revision}/{path}"], check=True)
        if partial.stat().st_size != item["size"]:
            raise ValueError(f"Unexpected shard size for {path}")
        with partial.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["lfs"]["oid"]:
            raise ValueError(f"Shard checksum mismatch for {path}")
        publish("Filtering", active=path, active_total=item["size"])
        rows = engine.execute(QUERY, [str(partial)]).fetchall()
        if replaying and rows:
            existing = set(db.execute("""
                SELECT row_idx,side FROM games WHERE month=? AND row_idx BETWEEN ? AND ?
            """, (rows[0][0], rows[0][1], rows[-1][1])))
            rows = [row for row in rows if (row[1], row[2]) not in existing]
        records = tuple(accepted(rows, {side: target - count for side, count in train.items()}))
        raw = 0 if replaying else engine.execute("SELECT count(*) FROM read_parquet(?)", [str(partial)]).fetchone()[0]
        with db:
            db.executemany("INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", records)
            if replaying:
                db.execute("UPDATE backfill SET done=1 WHERE target=? AND path=?", (target, path))
            else:
                db.execute("INSERT INTO shards VALUES (?, ?, ?)", (path, item["size"], raw))
        partial.unlink()
        completed.add(path)
        pending.discard(path)
        scanned += raw
        if not replaying:
            source_bytes += item["size"]
        for _, _, side, split, rating, _, first, speed, _ in records:
            band = "2500+" if rating >= 2500 else "2200–2499"
            key = (side, split, band, first, speed)
            if key not in groups:
                row = dict(side=side, split=split, rating_band=band, first_move=first, speed=speed, games=0)
                groups[key] = row
                counts.append(row)
            groups[key]["games"] += 1
            if split == "train":
                train[side] += 1
        if all(count >= target for count in train.values()):
            publish("Target reached")
            return
        publish("Shard committed", active=path)
        print(path, "training games", train, flush=True)
    publish("Source exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--target-per-side", type=int, default=1_000_000)
    parser.add_argument("--expand-from", type=int, help="Backfill committed shards skipped by this previous quota")
    args = parser.parse_args()
    if args.target_per_side <= 0:
        parser.error("target must be positive")
    if args.expand_from is not None and not 0 < args.expand_from < args.target_per_side:
        parser.error("the previous quota must be positive and smaller than the new target")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "acquire.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(args.root / "games.sqlite", timeout=60)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            try:
                acquire(args.root, db, args.target_per_side, args.expand_from)
            except Exception as error:
                target = args.root / "acquisition.json"
                last = json.loads(target.read_text()) if target.exists() else {}
                last.update(stage="Interrupted", error=str(error))
                status(args.root, "acquisition", **last)
                raise


if __name__ == "__main__":
    main()
