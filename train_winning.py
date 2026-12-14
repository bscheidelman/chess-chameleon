"""Fit and compare residual move models on cached human choices."""
import hashlib
import json
from typing import NamedTuple

import numpy as np
import torch

from endgame_policy import endgame_probabilities
from human_moves import combined_play_probabilities
from scored_games import ROOT, read_scores
from winning_policy import adjusted_logits, features

OUT = ROOT / "refit"
SIZES = {"baseline": 0, "temperature": 4, "tradeoff": 12, "distance": 18}


def load(folder, name):
    return json.loads((ROOT / folder / (name + ".json")).read_text())


def records():
    folder = "repertoire-experiment/holdout-1000/split-benchmark"
    rows = load(folder, "sample")
    for i, data in read_scores(ROOT / folder, rows):
        row = rows[i]
        if row["phase"] == "middlegame" and row["rating"] >= 2500 and "baseline" in data:
            yield row, data, "elite"
    for folder, name in [("optimization", "sample"), ("optimization-v2", "sealed-manifest"),
                         ("optimization-shipping", "sealed")]:
        rows = load(folder, name)
        if name == "sealed-manifest":
            lookup = {r["game"]: r for part in ("june-holdout", "may-supplement", "full-pgn-candidates")
                      for r in load(folder, part)}
            rows = [lookup[r["game"]] for r in rows]
        for i, data in read_scores(ROOT / folder, rows):
            r = rows[i]
            if r["rating"] < 2500 or "target" not in data or r["phase"] == "opening":
                continue
            if folder == "optimization" and r["phase"] != "middlegame":
                continue
            yield r, data, folder


class Decision(NamedTuple):
    split: str
    player: str
    endgame: bool
    source: str
    scores: np.ndarray
    base: np.ndarray
    target: int
    design: np.ndarray
    color: str


def dataset():
    held = {r["player"].lower() for r in load("optimization-shipping", "sealed") if r["phase"] == "endgame"}
    games = set()
    rows = []
    for r, d, source in records():
        player = r["player"].lower()
        bucket = int(hashlib.sha256(("winning-v1:" + player).encode()).hexdigest(), 16) % 10
        split = "test" if player in held or bucket < 2 else "dev" if bucket < 4 else "train"
        if r["game"] in games:
            continue
        games.add(r["game"])
        end = r["phase"] == "endgame"
        f = np.asarray(d["baseline"])
        p = endgame_probabilities(d) if end else combined_play_probabilities(f)
        p = p.astype(float)
        p /= p.sum()
        if "best" in d:
            s = d["best"] - np.asarray(d["loss"])
        else:
            s = np.array([v if v is not None else (10000 - m if m > 0 else -10000 - m)
                          for v, m in zip(d["cp"], d["mate"])])
        rows.append(Decision(split, player, end, source, s, p, d["target"],
                             features(s, f[:, 0], p, end), r["color"]))
    return rows


def fit(rows, n, penalty):
    if not n:
        return []
    pad = torch.nn.utils.rnn.pad_sequence
    x = pad([torch.tensor(r.design[:, :n]) for r in rows], batch_first=True)
    base = pad([torch.tensor(np.log(np.maximum(r.base, 1e-30))) for r in rows],
               batch_first=True, padding_value=-1e6)
    y = torch.tensor([r.target for r in rows])
    w = torch.zeros(n, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(base + x @ w, y, reduction="sum") + penalty * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().tolist()


def evaluate(rows, weights):
    groups = {}
    for _, player, end, source, s, base, t, x, color in rows:
        z = adjusted_logits(base, x, weights)
        p = np.exp(z - z.max())
        p /= p.sum()
        phase = "end" if end else "mid"
        labels = ["all", phase]
        if s.max() >= 200:
            labels.extend(["winning", phase + "_winning", phase + "_winning_" + color])
            if s.max() >= 500:
                labels.append("large_advantage")
            if s.max() > 9000:
                labels.append("forced_mate")
            if source == "optimization-shipping":
                labels.append("full_pgn_winning")
            if s.max() < 9000:
                labels.append(phase + "_cp")
        else:
            labels.append("other")
        if s.max() == 9999:
            labels.extend(["mate1", phase + "_mate1"])
        for label in labels:
            # Only mate groups count immediate finishes. CP groups omit forced mates.
            if label.endswith("mate1"):
                mask = s == 9999
            elif label == "forced_mate":
                mask = s > 9000
            else:
                mask = s.max() - s >= 100
            groups.setdefault(label, []).append([-np.log(p[t]), float(mask[t]), p[mask].sum()])
    return {k: dict(n=len(v), nll=float(np.mean(v, axis=0)[0]),
                    observed=int(np.sum(v, axis=0)[1]), expected=float(np.sum(v, axis=0)[2]))
            for k, v in groups.items()}


def bootstrap(test, weights):
    """Resample whole movers, keeping all their paired decisions together."""
    rng = np.random.default_rng(701)
    groups = {}
    for _, player, end, source, s, base, t, x, _ in test:
        z = adjusted_logits(base, x, weights)
        delta = np.logaddexp.reduce(z) - z[t] + np.log(max(base[t], 1e-30))
        labels = ["all"]
        if s.max() >= 200:
            labels += ["winning", "end_winning" if end else "mid_winning"]
            if source == "optimization-shipping":
                labels.append("full_pgn_winning")
        for k in labels:
            groups.setdefault(k, {}).setdefault(player, []).append(delta)
    report = {}
    for label, players in groups.items():
        total, count = np.array([(sum(v), len(v)) for v in players.values()]).T
        picks = rng.integers(len(count), size=(4000, len(count)))
        means = total[picks].sum(1) / count[picks].sum(1)
        report[label] = dict(players=len(count), delta=total.sum()/count.sum(),
                             ci95=np.quantile(means, [.025, .975]).tolist())
    return report


def main(output_dir=OUT):
    torch.set_num_threads(1)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = dataset()
    train, dev, test = [[r for r in rows if r.split == split] for split in ("train", "dev", "test")]
    print("sample", len(train), len(dev), len(test), flush=True)
    results = {}
    for name, n in SIZES.items():
        for penalty in ([0] if not n else [0.5, 5.0]):
            w = fit(train, n, penalty)
            m = evaluate(dev, w)
            results[f"{name}-{penalty}"] = dict(weights=w, dev=m)
            print(name, penalty, *(round(m[k]["nll"], 5) for k in ("winning", "all", "other")), flush=True)
    choice = min(results, key=lambda k: results[k]["dev"]["winning"]["nll"])
    model = dict(name=choice, weights=results[choice]["weights"])
    (output_dir / "winning-distance.json").write_text(json.dumps(model, indent=2))
    print("selected", choice, flush=True)
    for value in results.values():
        value["test"] = evaluate(test, value["weights"])
    report = dict(selected=choice, results=results, bootstrap=bootstrap(test, model["weights"]))
    (output_dir / "winning-comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
