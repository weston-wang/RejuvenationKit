from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from rejuvenatekit.design_graph import CohortAllocation, DesignGraph, interaction_contrast

INTERACTION = interaction_contrast("AB", "A", "B", "ctl")


def ols_contrast_variance(cohorts: list[CohortAllocation], contrast: dict[str, float]) -> float:
    treatments = sorted({name for cohort in cohorts for name in cohort.animals})
    rows = [
        (block, name)
        for block, cohort in enumerate(cohorts)
        for name, count in cohort.animals.items()
        for _ in range(count)
    ]
    design = np.zeros((len(rows), len(treatments) + len(cohorts)))
    for row, (block, name) in enumerate(rows):
        design[row, treatments.index(name)] = 1
        design[row, len(treatments) + block] = 1
    vector = np.zeros(design.shape[1])
    for name, weight in contrast.items():
        vector[treatments.index(name)] = weight
    return float(vector @ np.linalg.pinv(design.T @ design) @ vector)


@pytest.mark.parametrize("seed", range(5))
def test_laplacian_variance_equals_block_fixed_effects_least_squares(seed: int) -> None:
    random = np.random.default_rng(seed)
    cohorts = [
        CohortAllocation(name="c1", animals={"ctl": int(random.integers(2, 9)), "A": 3, "B": 4}),
        CohortAllocation(name="c2", animals={"AB": int(random.integers(2, 9)), "A": 2, "ctl": 5}),
        CohortAllocation(name="c3", animals={"B": int(random.integers(2, 9)), "AB": 3}),
    ]
    graph = DesignGraph(cohorts)
    assert graph.contrast_variance(INTERACTION) == pytest.approx(
        ols_contrast_variance(cohorts, INTERACTION), rel=1e-9
    )
    assert graph.effective_resistance("A", "B") == pytest.approx(
        ols_contrast_variance(cohorts, {"A": 1, "B": -1}), rel=1e-9
    )


def test_single_cohort_reduces_to_textbook_formulas() -> None:
    pair = DesignGraph([CohortAllocation(name="x", animals={"a": 5, "b": 7})])
    assert pair.effective_resistance("a", "b") == pytest.approx(1 / 5 + 1 / 7)
    factorial = DesignGraph(
        [CohortAllocation(name="x", animals={"ctl": 10, "A": 10, "B": 10, "AB": 10})]
    )
    assert factorial.contrast_variance(INTERACTION, residual_variance=2.0) == pytest.approx(
        2.0 * 4 / 10
    )


def test_staged_designs_pair_the_combination_with_a_single_agent_not_the_control() -> None:
    first = CohortAllocation(name="c1", animals={"ctl": 20, "A": 20, "B": 20})

    def variance(second: dict[str, int]) -> float:
        graph = DesignGraph([first, CohortAllocation(name="c2", animals=second)])
        return graph.contrast_variance(INTERACTION) * 20

    assert variance({"AB": 20, "ctl": 20}) == pytest.approx(8.0)
    assert variance({"AB": 20, "A": 20}) == pytest.approx(4.0)
    assert variance({"AB": 20, "A": 20, "B": 20}) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="not estimable"):
        variance({"AB": 20})


def test_components_and_validation() -> None:
    graph = DesignGraph(
        [
            CohortAllocation(name="c1", animals={"a": 3, "b": 3}),
            CohortAllocation(name="c2", animals={"c": 3, "d": 3}),
        ]
    )
    assert sorted(sorted(item) for item in graph.components()) == [["a", "b"], ["c", "d"]]
    with pytest.raises(ValueError, match="not estimable"):
        graph.effective_resistance("a", "c")
    with pytest.raises(ValueError, match="sum to zero"):
        graph.contrast_variance({"a": 1.0})
    with pytest.raises(ValueError, match="not in the design"):
        graph.contrast_variance({"a": 1.0, "z": -1.0})
    with pytest.raises(ValueError, match="at least one cohort"):
        DesignGraph([])
    with pytest.raises(ValueError, match="unique"):
        DesignGraph([CohortAllocation(name="x", animals={"a": 1})] * 2)
    with pytest.raises(ValidationError, match="positive"):
        CohortAllocation(name="x", animals={"a": 0})
    with pytest.raises(ValidationError, match="at least one"):
        CohortAllocation(name="x", animals={})
    with pytest.raises(ValueError, match="distinct"):
        interaction_contrast("a", "a", "b", "c")
