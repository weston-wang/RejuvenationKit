"""Validation for the synergy model.

The model is not fitted to combination outcomes, so it cannot be validated by held-out
error. Three weaker checks are available, and each is reported with what it cannot show.

1. **Calibration of the one free parameter.** The saturation gain decides how far up the
   saturating curve a single agent sits, and with it the overall size of predicted
   departures. The NIA Interventions Testing Program gives the one mammalian lifespan
   combination benchmark with enough animals to be worth matching: rapamycin with
   metformin added 98 to 101 days inside the 1,050-day horizon and departed from additivity
   by -12 days in females and +14 in males, neither significant. The gain is set so that the
   model's predicted departure ratio for that pair matches that measured ratio. One data
   point sets one parameter; it fixes the scale, not the ranking.

2. **Recovery of combinations that exist.** The catalog contains blends and tested
   combinations whose components are themselves catalog entries. If co-formulation tracked
   mechanistic complementarity, those component pairs would rank above random pairs. The
   permutation null preserves how often each agent appears in a combination, so an agent
   that is simply popular cannot inflate the result. A result near 0.5 says that
   co-formulation and mechanism are unrelated, which is itself worth knowing.

3. **Ablation.** Dropping a layer and re-running the recovery test shows which layer the
   ranking actually depends on.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from rejuvenatekit.synergy.catalog import AgentRecord
from rejuvenatekit.synergy.scoring import PairPrediction


@dataclass(frozen=True)
class CombinationBenchmark:
    """A measured combination result used to calibrate the model's saturation gain."""

    pair: tuple[str, str]
    departure_days_female: float
    departure_days_male: float
    combination_gain_days: float
    source: str

    @property
    def target_ratio(self) -> float:
        """Measured departure as a fraction of the combination's own effect."""
        return self.departure_days_female / self.combination_gain_days


# Interventions Testing Program cohort C2011, rapamycin plus metformin, 1,050-day horizon.
ITP_BENCHMARK = CombinationBenchmark(
    pair=("142-rapamycin", "141-metformin-acarbose-sglt2-inhibitors"),
    departure_days_female=-12.0,
    departure_days_male=14.0,
    combination_gain_days=99.5,
    source="NIA Interventions Testing Program C2011; see docs/itp-lifespan-reanalysis.md",
)

__all__ = [
    "ITP_BENCHMARK",
    "RecoveryResult",
    "calibrate_gain",
    "known_combination_pairs",
    "rank_correlation",
    "recovery_auc",
]


@dataclass(frozen=True)
class RecoveryResult:
    """Outcome of the combination-recovery test."""

    auc: float
    null_mean: float
    null_low: float
    null_high: float
    positives: int
    candidates: int
    permutations: int

    @property
    def exceeds_null(self) -> bool:
        """Whether the observed AUC sits above the degree-preserving null interval."""
        return self.auc > self.null_high


def calibrate_gain(
    ratio_for_gain: Callable[[float], float],
    target_ratio: float | None = None,
    bracket: tuple[float, float] = (0.1, 1.5),
    tolerance: float = 0.005,
    max_iterations: int = 40,
) -> float:
    """Find the saturation gain whose predicted departure ratio matches the benchmark.

    ``ratio_for_gain`` returns the model's predicted departure ratio for the benchmark pair
    at a given gain. The default target is the ITP departure of -12 days against a 99.5-day
    combination gain. The ratio is monotone in the gain over the bracket, so a bisection is
    enough.
    """
    if target_ratio is None:
        target_ratio = ITP_BENCHMARK.target_ratio
    low, high = bracket
    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        value = ratio_for_gain(middle)
        if abs(value - target_ratio) <= tolerance:
            return middle
        # The departure ratio falls as the gain rises: more saturation, more redundancy.
        if value > target_ratio:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def known_combination_pairs(
    agents: dict[str, AgentRecord], candidates: Iterable[tuple[str, str]]
) -> set[tuple[str, str]]:
    """Component pairs of catalog blends and tested combinations, as unordered pairs.

    Only pairs whose two components are themselves scorable candidates are returned.
    """
    candidate_set = {_key(*pair) for pair in candidates}
    positives: set[tuple[str, str]] = set()
    for agent in agents.values():
        components = [c for c in agent.components if c in agents]
        for index, first in enumerate(components):
            for second in components[index + 1 :]:
                pair = _key(first, second)
                if pair in candidate_set:
                    positives.add(pair)
    return positives


def _auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based area under the ROC curve, ties shared."""
    score_array = np.asarray(scores, dtype=float)
    label_array = np.asarray(labels, dtype=int)
    positives = int(label_array.sum())
    negatives = int(label_array.size - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score_array, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, score_array.size + 1, dtype=float)
    # average ranks within tied groups
    sorted_scores = score_array[order]
    start = 0
    for position in range(1, sorted_scores.size + 1):
        if position == sorted_scores.size or sorted_scores[position] != sorted_scores[start]:
            ranks[order[start:position]] = ranks[order[start:position]].mean()
            start = position
    positive_rank_sum = ranks[label_array == 1].sum()
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def recovery_auc(
    predictions: Sequence[PairPrediction],
    positives: set[tuple[str, str]],
    score: Callable[[PairPrediction], float] | None = None,
    permutations: int = 200,
    seed: int = 0,
) -> RecoveryResult:
    """Test whether component pairs of real combinations rank above other pairs.

    The null redraws the positive set while preserving how many combinations each agent
    appears in, using degree-preserving double edge swaps on the co-formulation graph.
    """
    score_fn = score or (lambda prediction: prediction.ratio_median)
    keys = [_key(p.first_id, p.second_id) for p in predictions]
    scores = [score_fn(p) for p in predictions]
    index = dict.fromkeys(keys, 0)
    labels = [1 if key in positives else 0 for key in keys]
    observed = _auc(scores, labels)

    rng = np.random.default_rng(seed)
    null_values: list[float] = []
    for _ in range(permutations):
        null_pairs = _degree_preserving_swap(positives, rng)
        null_pairs &= set(index)
        if not null_pairs:
            continue
        null_labels = [1 if key in null_pairs else 0 for key in keys]
        null_values.append(_auc(scores, null_labels))
    null_array = np.asarray(null_values, dtype=float)
    return RecoveryResult(
        auc=observed,
        null_mean=float(np.mean(null_array)) if null_array.size else float("nan"),
        null_low=float(np.quantile(null_array, 0.025)) if null_array.size else float("nan"),
        null_high=float(np.quantile(null_array, 0.975)) if null_array.size else float("nan"),
        positives=int(sum(labels)),
        candidates=len(predictions),
        permutations=int(null_array.size),
    )


def _key(first: str, second: str) -> tuple[str, str]:
    """Order a pair so that it can be compared and hashed."""
    return (first, second) if first <= second else (second, first)


def _degree_preserving_swap(
    pairs: set[tuple[str, str]], rng: np.random.Generator, rounds: int = 4
) -> set[tuple[str, str]]:
    """Rewire a set of pairs while keeping how often each agent appears.

    Two pairs (a, b) and (c, d) become (a, d) and (c, b) when that creates neither a
    self-pair nor a duplicate. Each agent keeps its count of appearances, so the null
    cannot be beaten by an agent that is simply popular to co-formulate.
    """
    edges = [list(pair) for pair in sorted(pairs)]
    if len(edges) < 2:
        return set(pairs)
    present = {_key(*edge) for edge in edges}
    for _ in range(rounds * len(edges)):
        first, second = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[int(first)]
        c, d = edges[int(second)]
        if len({a, b, c, d}) < 4:
            continue
        new_first, new_second = _key(a, d), _key(c, b)
        if new_first in present or new_second in present:
            continue
        present.discard(_key(a, b))
        present.discard(_key(c, d))
        present.add(new_first)
        present.add(new_second)
        edges[int(first)] = list(new_first)
        edges[int(second)] = list(new_second)
    return present


def rank_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Return the Spearman correlation between two score sequences.

    Used to check that a parameter change did not reorder the ranking.
    """
    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)
    if first_array.size != second_array.size:
        raise ValueError("sequences must be the same length")
    first_ranks = np.argsort(np.argsort(first_array)).astype(float)
    second_ranks = np.argsort(np.argsort(second_array)).astype(float)
    first_ranks -= first_ranks.mean()
    second_ranks -= second_ranks.mean()
    denominator = np.sqrt((first_ranks**2).sum() * (second_ranks**2).sum())
    if denominator == 0:
        return float("nan")
    return float((first_ranks * second_ranks).sum() / denominator)
