"""Refit phase effects on the frozen development sample, before tapering."""
import json

import numpy as np
from scipy.optimize import minimize

from human_moves import move_probabilities
from scored_games import ROOT, read_scores

# Fit on all 5,004 rapid decisions at depth 8 after verifying transfer to depth 14.
# Columns match move_features and the curve-audit-5000 exporter.
CONTEXT_COEFFICIENTS = np.array([
    0.17649255666158248, 1.441370301280552, 0.06531859028857746, 0.0,
    0.03480943333558604, 0.004423851146045627, 0.0, 0.25749443085992374,
    0.04092048027857942, 0.0, 0.024244299813128662, 0.01804330740561201,
    0.3398032655510213, 0.0,
])

# Update overall and phase-specific style and tactical terms. Retain the
# original loss, color and evaluation coefficients from the rapid audit.
FREE = [0, 1, 4, 5, 6, 7, 8, 9]


def fit_phase(examples):
    if not examples:
        raise ValueError("No scored development decisions")
    beta = CONTEXT_COEFFICIENTS.copy()
    prior = beta[FREE]

    def objective(weights):
        beta[FREE] = weights
        gradient = np.zeros_like(beta)
        loss = 0.
        for features, target in examples:
            p = move_probabilities(features, beta)
            loss -= np.log(max(p[target], 1e-300))
            gradient += p @ features - features[target]
        delta = weights - prior
        return (loss / len(examples) + .02 * (delta @ delta),
                gradient[FREE] / len(examples) + .04 * delta)

    result = minimize(objective, prior, jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    beta[FREE] = result.x
    return beta


def main():
    folder = ROOT / "repertoire-experiment"
    rows = json.loads((folder / "sample.json").read_text())
    examples = [(np.asarray(data["baseline"]), data["target"])
                for i, data in read_scores(folder, rows) if rows[i]["split"] == "development"]
    output = ROOT / "refit" / "phase.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fit_phase(examples).tolist(), indent=2) + "\n")


if __name__ == "__main__":
    main()
