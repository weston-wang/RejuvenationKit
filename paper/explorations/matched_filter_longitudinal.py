"""Tested and rejected: matched-filter tests for repeated-visit treatment effects.

Hypothesis: when a treatment's response follows a known shape over visits s
(a ramp or a saturating curve) and visit-to-visit noise has covariance Sigma,
the matched-filter score w'y with w proportional to Sigma^-1 s maximizes
signal-to-noise and should beat testing the last visit or the visit average.

Simulation: 6 visits, AR(1) noise (rho = 0.7) plus an animal-level offset,
response 0.9 x template, 8 or 15 animals per arm, two-sided alpha 0.05.

Findings from this script:
- Even with the true Sigma, the matched filter only slightly beats the last-visit
  test (power 0.336 vs 0.314 at 8 per arm; 0.609 vs 0.576 at 15).
- With Sigma from 30 historical controls it loses (0.279 vs 0.310 at 8 per arm).
- A wrong template roughly halves power (0.166 at 8 per arm).
Estimating Sigma from the trial itself is worse still: the weights then depend on
the data being tested, and an ordinary t-test on the filtered scores no longer
holds its size.
Strongly correlated visit noise leaves little independent information in extra
visits, so a prespecified final-visit endpoint is close to optimal and robust.

Run: python paper/explorations/matched_filter_longitudinal.py
"""

from __future__ import annotations

import numpy as np
from scipy import stats

VISITS = np.arange(1, 7)
TEMPLATES = {
    "ramp": VISITS / VISITS[-1],
    "saturating": 1 - np.exp(-VISITS / 2),
    "late step": (VISITS >= 4).astype(float),
}


def main(replicates: int = 2000, seed: int = 0) -> None:
    """Print power and size for each strategy."""
    random = np.random.default_rng(seed)
    covariance = 0.7 ** np.abs(np.subtract.outer(VISITS, VISITS)) + 0.25
    factor = np.linalg.cholesky(covariance)

    def arms(n: int, effect: float) -> tuple[np.ndarray, np.ndarray]:
        treated = random.standard_normal((n, len(VISITS))) @ factor.T + effect * TEMPLATES["ramp"]
        control = random.standard_normal((n, len(VISITS))) @ factor.T
        return treated, control

    def p_value(first: np.ndarray, second: np.ndarray) -> float:
        return float(stats.ttest_ind(first, second, equal_var=False).pvalue)

    for history in (30, 100, None):
        for n in (8, 15):
            power = {"last visit": 0, "matched filter": 0, "wrong template": 0}
            size = 0
            for _ in range(replicates):
                if history is None:
                    estimate = covariance
                else:
                    controls = random.standard_normal((history, len(VISITS))) @ factor.T
                    estimate = np.cov(controls, rowvar=False)
                weights = np.linalg.solve(estimate, TEMPLATES["ramp"])
                wrong = np.linalg.solve(estimate, TEMPLATES["late step"])
                treated, control = arms(n, 0.9)
                power["last visit"] += p_value(treated[:, -1], control[:, -1]) < 0.05
                power["matched filter"] += p_value(treated @ weights, control @ weights) < 0.05
                power["wrong template"] += p_value(treated @ wrong, control @ wrong) < 0.05
                null_treated, null_control = arms(n, 0.0)
                size += p_value(null_treated @ weights, null_control @ weights) < 0.05
            source = "true covariance" if history is None else f"{history} historical controls"
            summary = ", ".join(f"{name} {count / replicates:.3f}" for name, count in power.items())
            print(f"{source}, {n} per arm: {summary}; matched-filter size {size / replicates:.3f}")


if __name__ == "__main__":
    main()
