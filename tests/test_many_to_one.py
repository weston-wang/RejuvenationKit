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


def test_cage_means_agree_with_hand_computed_group_means() -> None:
    arms = {"treated": [1.0, 3.0, 10.0, 12.0]}
    control = [0.0, 2.0, 4.0, 6.0]
    labels = {"treated": ["a", "a", "b", "b"]}
    control_labels = ["c", "c", "d", "d"]

    result = compare_arms_to_control(
        arms, control, clusters=labels, control_clusters=control_labels
    )

    comparison = result.comparisons[0]
    assert comparison.subjects == 4
    assert comparison.clusters == 2
    assert result.control_clusters == 2
    # Cage means are (2, 11) and (1, 5): the difference of the cage-mean averages.
    assert comparison.mean_difference == pytest.approx(6.5 - 3.0)
    assert result.balanced_clusters is True
    assert result.cluster_unit == "cage"
    assert "cage means" in result.method


def test_clustered_comparison_widens_what_the_animal_level_test_reports() -> None:
    generator = np.random.default_rng(17)
    cages, animals, icc = 5, 4, 0.3
    labels, values = {}, {}
    for name in ("arm1", "arm2"):
        shared = generator.normal(0, np.sqrt(icc), cages)
        values[name] = list(
            np.repeat(shared, animals) + generator.normal(0, np.sqrt(1 - icc), cages * animals)
        )
        labels[name] = [f"{name}-cage{index}" for index in range(cages) for _ in range(animals)]
    shared = generator.normal(0, np.sqrt(icc), cages)
    control = list(
        np.repeat(shared, animals) + generator.normal(0, np.sqrt(1 - icc), cages * animals)
    )
    control_labels = [f"control-cage{index}" for index in range(cages) for _ in range(animals)]

    naive = compare_arms_to_control(values, control)
    clustered = compare_arms_to_control(
        values, control, clusters=labels, control_clusters=control_labels
    )

    for first, second in zip(naive.comparisons, clustered.comparisons, strict=True):
        naive_width = first.confidence_interval[1] - first.confidence_interval[0]
        clustered_width = second.confidence_interval[1] - second.confidence_interval[0]
        assert clustered_width > naive_width
        assert second.clusters == cages
    assert naive.comparisons[0].clusters is None
    assert naive.cluster_unit is None


def test_unequal_cage_sizes_are_allowed_and_reported() -> None:
    arms = {"treated": [1.0, 2.0, 3.0, 9.0]}
    control = [0.0, 1.0, 2.0, 3.0]
    result = compare_arms_to_control(
        arms,
        control,
        clusters={"treated": ["a", "a", "a", "b"]},
        control_clusters=["c", "c", "d", "d"],
    )
    assert result.balanced_clusters is False


def test_clustered_inputs_are_checked() -> None:
    arms = {"treated": [1.0, 2.0, 3.0, 4.0]}
    control = [0.0, 1.0, 2.0, 3.0]
    labels = {"treated": ["a", "a", "b", "b"]}
    control_labels = ["c", "c", "d", "d"]

    with pytest.raises(ValueError, match="must be given together"):
        compare_arms_to_control(arms, control, clusters=labels)
    with pytest.raises(ValueError, match="cluster labels are missing for arms"):
        compare_arms_to_control(
            arms, control, clusters={"other": labels["treated"]}, control_clusters=control_labels
        )
    with pytest.raises(ValueError, match="one cluster label per observation"):
        compare_arms_to_control(
            arms, control, clusters={"treated": ["a", "b"]}, control_clusters=control_labels
        )
    with pytest.raises(ValueError, match="needs at least two"):
        compare_arms_to_control(
            arms,
            control,
            clusters={"treated": ["a", "a", "a", "a"]},
            control_clusters=control_labels,
        )
    with pytest.raises(ValueError, match="blank cluster label"):
        compare_arms_to_control(
            arms,
            control,
            clusters={"treated": ["a", "a", " ", "b"]},
            control_clusters=control_labels,
        )


def test_animal_level_dunnett_overrejects_under_cage_effects() -> None:
    """A true null with four arms, one shared control and real cage effects."""
    generator = np.random.default_rng(29)
    cages, animals, icc = 4, 4, 0.2
    names = tuple(f"arm{index}" for index in range(4))
    labels = {
        name: [f"{name}-cage{cage}" for cage in range(cages) for _ in range(animals)]
        for name in names
    }
    control_labels = [f"control-cage{cage}" for cage in range(cages) for _ in range(animals)]

    def draw() -> list[float]:
        shared = generator.normal(0, np.sqrt(icc), cages)
        return list(
            np.repeat(shared, animals) + generator.normal(0, np.sqrt(1 - icc), cages * animals)
        )

    replicates = 100
    naive_hits = clustered_hits = 0
    for _ in range(replicates):
        arms = {name: draw() for name in names}
        control = draw()
        naive = compare_arms_to_control(arms, control)
        clustered = compare_arms_to_control(
            arms, control, clusters=labels, control_clusters=control_labels
        )
        naive_hits += int(any(item.adjusted_p_value < 0.05 for item in naive.comparisons))
        clustered_hits += int(any(item.adjusted_p_value < 0.05 for item in clustered.comparisons))

    # Loose bounds for 120 replicates; table 15 measures this at 600.
    assert naive_hits / replicates > 0.10
    assert clustered_hits / replicates < 0.09
