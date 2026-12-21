from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from rejuvenatekit.many_to_one import (
    compare_arms_to_control,
    recommend_shared_control_allocation,
    square_root_rule_ratio,
)


def test_matches_scipy_dunnett_and_reports_differences() -> None:
    random = np.random.default_rng(0)
    arms = {"gene_a": random.normal(1.0, 1, 8), "gene_b": random.normal(0.0, 1, 8)}
    control = random.normal(0.0, 1, 12)
    result = compare_arms_to_control(arms, control, random_seed=3)
    reference = stats.dunnett(
        *arms.values(), control=control, random_state=np.random.default_rng(3)
    )
    interval = reference.confidence_interval(0.95)
    for index, comparison in enumerate(result.comparisons):
        assert comparison.adjusted_p_value == pytest.approx(reference.pvalue[index])
        assert comparison.confidence_interval == pytest.approx(
            (interval.low[index], interval.high[index])
        )
        assert comparison.mean_difference == pytest.approx(
            arms[comparison.arm].mean() - control.mean()
        )
    assert result.control_subjects == 12


def test_dunnett_controls_familywise_error_unlike_separate_t_tests() -> None:
    random = np.random.default_rng(1)
    dunnett_rejections = separate_rejections = 0
    replicates = 200
    for replicate in range(replicates):
        arms = {f"arm{index}": random.normal(0, 1, 8) for index in range(4)}
        control = random.normal(0, 1, 12)
        result = compare_arms_to_control(arms, control, random_seed=replicate)
        dunnett_rejections += any(item.adjusted_p_value < 0.05 for item in result.comparisons)
        separate_rejections += any(
            stats.ttest_ind(values, control).pvalue < 0.05 for values in arms.values()
        )
    assert dunnett_rejections / replicates < 0.09
    assert separate_rejections / replicates > 0.10


def test_allocation_matches_exhaustive_search_and_square_root_rule() -> None:
    for arms, total in ((1, 20), (2, 60), (4, 60), (4, 40), (6, 100)):
        plan = recommend_shared_control_allocation(total, arms)
        best = min(
            (1 / n + 1 / (total - arms * n), n) for n in range(2, total) if total - arms * n >= 2
        )
        assert plan.per_treatment_arm == best[1]
        assert plan.control_animals + arms * plan.per_treatment_arm + plan.unused_animals == total
        ratio = plan.control_animals / plan.per_treatment_arm
        assert ratio == pytest.approx(square_root_rule_ratio(arms), rel=0.25)
        assert plan.variance_relative_to_equal_allocation <= 1.0 + 1e-12
    assert recommend_shared_control_allocation(60, 4).control_animals == 20


def test_inputs_are_validated() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compare_arms_to_control({}, [1.0, 2.0])
    with pytest.raises(ValueError, match="two observations"):
        compare_arms_to_control({"a": [1.0]}, [1.0, 2.0])
    with pytest.raises(ValueError, match="non-finite"):
        compare_arms_to_control({"a": [1.0, float("nan")]}, [1.0, 2.0])
    with pytest.raises(ValueError, match="confidence_level"):
        compare_arms_to_control({"a": [1.0, 2.0]}, [1.0, 2.0], confidence_level=1.0)
    with pytest.raises(ValueError, match="two animals"):
        recommend_shared_control_allocation(5, 4)
    with pytest.raises(ValueError, match="at least one"):
        recommend_shared_control_allocation(10, 0)
    with pytest.raises(ValueError, match="at least one"):
        square_root_rule_ratio(0)
