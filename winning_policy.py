"""Frozen residual calibration shared by local gameplay and human evaluation."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "winning-distance.json"


@lru_cache(maxsize=1)
def load_winning_policy():
    model = json.loads(MODEL_PATH.read_text())
    weights = np.asarray(model["weights"], dtype=float)
    if model["name"] != "distance-0.5" or weights.shape != (18,) or not np.isfinite(weights).all():
        raise ValueError("Unexpected winning-distance model")
    return model


def features(scores, style, p, end):
    scores = np.asarray(scores, dtype=float)
    best = scores.max()
    logp = np.log(np.maximum(p, 1e-30))
    # Smooth exposure to advantage, shared across phases plus phase interactions.
    edge = np.tanh(best / 400)
    entropy = -np.dot(p, logp)
    cost = np.log1p((best - scores) / 25)
    style = np.asarray(style)
    # Stockfish encodes winning mate in n as 10000-n. Decode every distance.
    distance = np.where(scores > 9000, 10000 - scores, np.inf)
    near = 1 / distance
    mate = np.isfinite(distance).astype(float)
    return np.column_stack([
        logp, logp * edge, logp * end, logp * edge * end,
        style, style * edge, style * end, style * edge * end,
        cost, cost * edge, cost * end, cost * edge * end,
        near, near * end, mate, mate * end, near * entropy, near * near,
    ])


def adjusted_logits(base, design, weights):
    """Shorter training variants use a prefix of the same design matrix."""
    return np.log(np.maximum(base, 1e-30)) + design[:, :len(weights)] @ weights


def predict(model, scores, style, p, end):
    logits = adjusted_logits(p, features(scores, style, p, end), model["weights"])
    prob = np.exp(logits - logits.max())
    return prob / prob.sum()
