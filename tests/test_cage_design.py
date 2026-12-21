from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import ttest_ind

from rejuvenatekit.cage_design import (
    cage_randomized_power,
    design_effect,
    recommend_cages_per_arm,
)


def test_design_effect_and_independent_limit() -> None:
    assert design_effect(4, 0.3) == pytest.approx(1.9)
    assert design_effect(1, 0.9) == 1
    independent = recommend_cages_per_arm(
        animals_per_cage=1, standardized_effect=1.0, intraclass_correlation=0.0
    )
    # Classic two-sample t: 17 per arm for d = 1 at 80% power.
    assert independent.cages_per_arm == 17


def test_recommendations_match_documented_table() -> None:
    expected = {(0.1, 2): 10, (0.1, 4): 7, (0.3, 2): 12, (0.3, 4): 9, (0.3, 8): 8}
    for (rho, per_cage), cages in expected.items():
        design = recommend_cages_per_arm(
            animals_per_cage=per_cage, standardized_effect=1.0, intraclass_correlation=rho
        )
        assert design.cages_per_arm == cages
        assert design.power >= 0.8
        assert design.degrees_of_freedom == 2 * cages - 2
        shorter = cage_randomized_power(
            cages_per_arm=cages - 1,
            animals_per_cage=per_cage,
            standardized_effect=1.0,
            intraclass_correlation=rho,
        )
        assert shorter < 0.8


def test_power_matches_simulated_cage_mean_t_test() -> None:
    random = np.random.default_rng(1)
    rho, per_cage, cages = 0.3, 4, 10
    rejections = 0
    simulations = 4_000
    for _ in range(simulations):
        arms = [
            (
                random.normal(0, np.sqrt(rho), (cages, 1))
                + random.normal(0, np.sqrt(1 - rho), (cages, per_cage))
            ).mean(axis=1)
            for _ in range(2)
        ]
        rejections += ttest_ind(arms[0] + 1.0, arms[1]).pvalue < 0.05
    exact = cage_randomized_power(
        cages_per_arm=cages,
        animals_per_cage=per_cage,
        standardized_effect=1.0,
        intraclass_correlation=rho,
    )
    assert rejections / simulations == pytest.approx(exact, abs=0.02)


def test_inputs_are_validated() -> None:
    with pytest.raises(ValueError):
        design_effect(0, 0.1)
    with pytest.raises(ValueError):
        design_effect(2, 1.5)
    with pytest.raises(ValueError):
        cage_randomized_power(
            cages_per_arm=1, animals_per_cage=2, standardized_effect=1, intraclass_correlation=0
        )
    with pytest.raises(ValueError):
        recommend_cages_per_arm(
            animals_per_cage=2, standardized_effect=0, intraclass_correlation=0.1
        )
    with pytest.raises(ValueError, match="not reachable"):
        recommend_cages_per_arm(
            animals_per_cage=2,
            standardized_effect=0.01,
            intraclass_correlation=0.1,
            maximum_cages_per_arm=3,
        )
