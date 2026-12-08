"""Serve the local repertoire experiment dashboard and read-only progress API."""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
RUN = ROOT / ".black-training/repertoire-experiment"


def read_json(name):
    try:
        return json.loads((RUN / name).read_text())
    except FileNotFoundError:
        return None


def live_match():
    final = read_json("match.json")
    if final:
        return final
    path = RUN / "pairs.jsonl"
    if not path.exists():
        return None
    pairs = []
    for line in path.read_text().splitlines(keepends=True):
        if line.endswith("\n"):
            result = json.loads(line)["result"]
            if isinstance(result, list) and len(result) == 2:
                pairs.append(result)
    resolved = [pair for pair in pairs if all(game["points"] is not None for game in pair)]
    points = sum(game["points"] for pair in resolved for game in pair)
    return dict(pairs=len(pairs), resolved_pairs=len(resolved),
                points_per_game=points / (2 * len(resolved)) if resolved else None,
                terminations=dict(Counter(game["termination"] for pair in pairs for game in pair)))


def cohort():
    rows = read_json("sample.json")
    if not rows:
        return None
    test = [row for row in rows if row["split"] == "test"]
    return dict(total=len(rows), development=len(rows) - len(test), test=len(test),
                black_first_moves=dict(Counter(row["first"] for row in test if row["color"] == "black")))


def observed_rate(path, completed, minimum=5):
    """Use task output timestamps so dashboard reloads preserve the estimate."""
    if completed < minimum:
        return None
    try:
        stats = path.stat()
    except FileNotFoundError:
        return None
    started = getattr(stats, "st_birthtime", None)
    if started is None or stats.st_mtime - started < 20:
        return None
    return completed / (stats.st_mtime - started)


def estimate_finish(progress, rate, now, budget=None):
    if not progress or now - progress["updated"] > 90:
        return None
    count, total = progress["completed"], progress["total"]
    if budget is not None and now >= budget - 900:
        return dict(at=budget if now < budget else None, mode="draining")
    if rate and total:
        finish = now + max(total - count, 0) / rate
        if budget is None or finish <= budget - 900:
            return dict(at=finish, mode="throughput")
    if budget is not None:
        return dict(at=budget, mode="budget")
    return None


def estimates(progress, run, match, holdout, scoring, now):
    base = None
    previous = read_json("sample.json")
    if previous and progress and progress["stage"] != "Score positions":
        base = observed_rate(RUN / "positions.jsonl", len(previous))
    match_eta = None
    if run and progress and progress["stage"] == "Play paired games":
        count = max(progress["completed"], match["pairs"] if match else 0)
        rate = observed_rate(RUN / "pairs.jsonl", count)
        deadline = run["started"] + run["hours"] * 3600
        match_eta = estimate_finish({**progress, "completed": count}, rate, now, deadline)

    holdout_eta = None
    if holdout and holdout["stage"].endswith("queued") and base:
        duration = sum(holdout["counts"].values()) / base
        match_end = match_eta["at"] if match_eta else None
        holdout_eta = dict(at=match_end + duration if match_end else None,
                           duration=duration, mode="queued")
    elif holdout and holdout["stage"].startswith("Scoring") and scoring:
        path = "holdout-1000/split-benchmark/positions.jsonl" if "split" in holdout["stage"] else "holdout-1000/positions.jsonl"
        rate = observed_rate(RUN / path, scoring["completed"]) or base
        holdout_eta = estimate_finish(scoring, rate, now)
    return dict(match=match_eta, holdout=holdout_eta)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = (ROOT / "rapid_dashboard.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        elif self.path == "/api/progress":
            progress = read_json("progress.json")
            run = read_json("run.json")
            match = live_match()
            holdout = read_json("holdout-1000/coverage.json")
            scoring = (read_json("holdout-1000/split-benchmark/progress.json")
                       or read_json("holdout-1000/progress.json"))
            now = time.time()
            pause = read_json("match-pause.json")
            body = json.dumps(dict(progress=progress, run=run, cohort=cohort(), match=match,
                                   comparison=read_json("comparison.json"), holdout=holdout,
                                   holdout_scoring=scoring, holdout_report=read_json("holdout-1000/comparison.json"),
                                   eta=estimates(progress, None if pause else run, match, holdout, scoring, now),
                                   match_pause=pause, now=now)).encode()
            content_type = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Repertoire experiment dashboard at http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
