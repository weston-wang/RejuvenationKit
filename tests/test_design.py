"""The design module: sample support, variance budgets, batch confounding, dispersion."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import (
    adaptive_processing_affordable,
    assert_batch_not_confounded,
    dispersion_test,
    measure_variance_budget,
)


def _residuals(subjects: int, reps: int, between: float, within: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return {
        f"s{i}": list(rng.normal(0.0, between) + rng.normal(0.0, within, reps))
        for i in range(subjects)
    }


def test_the_mouse_cohort_cannot_afford_adaptive_weighting() -> None:
    """Eleven animals for six tissues is refused, though the textbook rule would allow it."""
    verdict = adaptive_processing_affordable(11, 6)
    assert not verdict.affordable
    assert verdict.recommended_snapshots == 12
    assert verdict.loss_db < 3.0  # the rule predicts only 2.34 dB, and MVDR still lost
    assert "plain averaging" in verdict.verdict()
    assert "26% worse" in verdict.verdict()


def test_a_cohort_twice_the_channel_count_is_affordable() -> None:
    """The Reed-Mallett-Brennan 3 dB point sits near two snapshots per channel."""
    assert adaptive_processing_affordable(24, 6).affordable
    assert adaptive_processing_affordable(200, 6).loss_db < 0.2
    with pytest.raises(ValueError, match="at least one"):
        adaptive_processing_affordable(0, 6)


def test_the_budget_splits_planted_variance() -> None:
    """A known between/within split comes back."""
    budget = measure_variance_budget(_residuals(60, 6, 0.05, 0.03), name="planted")
    assert budget.between_subject == pytest.approx(0.05**2, rel=0.6)
    assert budget.within_subject == pytest.approx(0.03**2, rel=0.6)
    assert 0.5 < budget.common_mode_share < 0.95
    assert "never passes it" in budget.verdict()


def test_averaging_replicates_cannot_pass_the_between_subject_floor() -> None:
    """More tissues approach the floor and stop; pairing removes it."""
    budget = measure_variance_budget(_residuals(60, 6, 0.05, 0.03), name="floor")
    many = budget.per_subject_variance(10_000)
    assert many == pytest.approx(budget.between_subject, rel=0.01)
    assert budget.per_subject_variance(6, paired=True) < budget.per_subject_variance(6)
    wide = budget.detectable_effect(treated=13, control=13)
    paired = budget.detectable_effect(treated=13, control=13, paired=True)
    assert paired < wide


def test_a_budget_that_cannot_reproduce_its_contrast_refuses_to_plan() -> None:
    """In-sample components understated the real mouse contrast sevenfold; say so."""
    budget = measure_variance_budget(
        _residuals(20, 6, 0.01, 0.01), observed_contrast_se=0.09, name="in-sample"
    )
    assert not budget.trustworthy
    assert "DO NOT PLAN WITH THIS" in budget.verdict()
    honest = measure_variance_budget(
        _residuals(20, 6, 0.05, 0.03, seed=3), observed_contrast_se=None, name="unchecked"
    )
    assert honest.agreement is None


def test_a_batch_that_is_all_one_arm_is_refused() -> None:
    """The mouse 4F age group whose three animals were both arms' extremes."""
    with pytest.raises(ValueError, match="confounded with batch"):
        assert_batch_not_confounded(
            ["a", "a", "a", "b", "b", "b"], [True, True, True, False, False, False], name="4F"
        )
    assert_batch_not_confounded(
        ["a", "a", "b", "b", "c", "c"], [True, False, True, False, True, False]
    )
    with pytest.raises(ValueError, match="at least four"):
        assert_batch_not_confounded(["a", "b"], [True, False])


def test_dispersion_is_found_when_it_is_really_there() -> None:
    """A treated arm with genuinely wider spread is detected and survives the jackknife."""
    rng = np.random.default_rng(5)
    result = dispersion_test(
        list(rng.normal(0, 0.09, 14)),
        list(rng.normal(0, 0.02, 14)),
        draws=2000,
        seed=1,
        name="planted",
    )
    assert result.variance_ratio > 3
    assert result.p_value < 0.05
    assert result.robust
    assert "survives" in result.verdict()


def test_a_dispersion_carried_by_one_subject_is_not_robust() -> None:
    """The real mouse 4F readings: 11.6x at p=0.048, but two animals carry it."""
    treated = [-0.1670, -0.1503, -0.0810, -0.0019, 0.0022, 0.0102, 0.0173, 0.0176, 0.0940]
    control = [
        -0.0632,
        -0.0297,
        -0.0198,
        -0.0136,
        -0.0066,
        -0.0031,
        0.0116,
        0.0129,
        0.0149,
        0.0177,
        0.0190,
    ]
    result = dispersion_test(treated, control, draws=4000, seed=3, name="4F")
    assert result.variance_ratio == pytest.approx(11.6, rel=0.15)
    assert result.p_value < 0.08
    assert result.jackknife_worst_p > result.p_value
    assert not result.robust
    assert result.mean_p_value > 0.3  # the mean says nothing, which is how we got here


def test_dispersion_reports_the_mean_alongside_the_spread() -> None:
    """A spread test reached after a mean test must show both."""
    rng = np.random.default_rng(9)
    result = dispersion_test(
        list(rng.normal(0, 0.03, 10)), list(rng.normal(0, 0.03, 10)), draws=1000, name="null"
    )
    assert result.p_value > 0.05
    assert "No dispersion effect" in result.verdict()
    with pytest.raises(ValueError, match="at least three"):
        dispersion_test([1.0, 2.0], [1.0, 2.0, 3.0], draws=1000)
    with pytest.raises(ValueError, match="at least 200"):
        dispersion_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], draws=10)


def test_the_budget_matches_the_arms_it_is_asked_about() -> None:
    """Arm sizes given, the prediction is for those arms rather than an assumed split."""
    res = _residuals(30, 6, 0.05, 0.03, seed=4)
    wide = measure_variance_budget(res, observed_contrast_se=0.03, arms=(4, 4), name="small")
    narrow = measure_variance_budget(res, observed_contrast_se=0.03, arms=(40, 40), name="large")
    assert wide.predicted_contrast_se > narrow.predicted_contrast_se
    with pytest.raises(ValueError, match="at least two subjects"):
        measure_variance_budget(res, observed_contrast_se=0.03, arms=(1, 9))


def test_an_unequal_treated_arm_is_named_as_the_reason() -> None:
    """The 4F treated arm stayed about fourfold wider after the bad batch was dropped."""
    budget = measure_variance_budget(
        _residuals(14, 6, 0.01, 0.02, seed=6),
        treated_residuals=_residuals(12, 6, 0.09, 0.02, seed=7),
        observed_contrast_se=0.09,
        arms=(12, 14),
        name="4F",
    )
    assert budget.arm_variance_ratio is not None
    assert budget.arms_differ
    assert not budget.trustworthy
    assert "treated arm carries" in budget.verdict()
    quiet = measure_variance_budget(_residuals(14, 6, 0.05, 0.03, seed=8), name="no contrast")
    assert quiet.arm_variance_ratio is None
    assert not quiet.arms_differ
