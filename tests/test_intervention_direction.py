"""Rejuvenation against compression, checked on both and on the real GLP-1 readings."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import assess_intervention_direction


def _arm(mean: float, n: int, seed: int, sd: float = 0.07) -> list[float]:
    return [float(v) for v in np.random.default_rng(seed).normal(mean, sd, n)]


def test_the_real_glp1_readings_are_called_compression() -> None:
    """Aged -0.129 and young +0.192 must not be reported as rejuvenation."""
    result = assess_intervention_direction(
        _arm(0.011, 22, 1),
        _arm(0.203, 8, 2, sd=0.045),
        _arm(1.001, 14, 3, sd=0.054),
        _arm(0.872, 13, 4, sd=0.073),
        draws=4000,
        seed=11,
        name="exenatide",
    )
    assert result.arms_move_oppositely
    assert not result.verdict_is_rejuvenation
    assert result.interaction_p_value < 0.01
    assert result.compression > 0.2
    assert result.aged_shift < 0 < result.young_shift
    assert result.young_arm_share > 1.0  # the young arm moves further than the aged arm
    verdict = result.verdict()
    assert "COMPRESSION, NOT REJUVENATION" in verdict
    assert "reads as rejuvenation" in verdict


def test_genuine_reversal_passes() -> None:
    """Aged arm improves, young arm stays put: that is what reversal looks like."""
    result = assess_intervention_direction(
        _arm(0.0, 20, 5),
        _arm(0.01, 20, 6),
        _arm(1.0, 20, 7),
        _arm(0.6, 20, 8),
        draws=4000,
        seed=12,
        name="real reversal",
    )
    assert result.verdict_is_rejuvenation
    assert not result.arms_move_oppositely
    assert result.aged_shift < -0.2
    # a genuine reversal also shrinks the separation, so the interaction is significant here:
    # it is the young arm's small share, not the interaction, that rules out compression
    assert result.interaction_p_value < 0.05
    assert abs(result.young_arm_share) < result.compression_share_threshold
    verdict = result.verdict()
    assert "CONSISTENT WITH REJUVENATION" in verdict
    assert "does not establish" in verdict


def test_an_intervention_that_does_nothing_for_the_aged_is_not_a_benefit() -> None:
    """No movement in the aged arm is reported as no benefit, whatever the young arm does."""
    result = assess_intervention_direction(
        _arm(0.0, 15, 9),
        _arm(0.0, 15, 10),
        _arm(1.0, 15, 11),
        _arm(1.02, 15, 12),
        draws=4000,
        seed=13,
        name="inert",
    )
    assert not result.verdict_is_rejuvenation
    assert "NO BENEFIT" in result.verdict()


def test_compression_is_measured_against_the_control_separation() -> None:
    """Halving the gap must read as about half the separation removed."""
    result = assess_intervention_direction(
        [0.0] * 10,
        [0.25] * 10,
        [1.0] * 10,
        [0.75] * 10,
        draws=2000,
        seed=14,
        name="half",
    )
    assert result.control_separation == pytest.approx(1.0)
    assert result.treated_separation == pytest.approx(0.5)
    assert result.compression == pytest.approx(0.5)
    assert result.arms_move_oppositely


def test_a_uniform_shift_in_both_arms_is_not_compression() -> None:
    """Both arms moving the same way keeps the separation, so it is not convergence."""
    result = assess_intervention_direction(
        _arm(0.0, 18, 15),
        _arm(-0.3, 18, 16),
        _arm(1.0, 18, 17),
        _arm(0.7, 18, 18),
        draws=4000,
        seed=19,
        name="parallel shift",
    )
    assert not result.arms_move_oppositely
    assert abs(result.compression) < 0.15
    assert result.verdict_is_rejuvenation


def test_it_refuses_a_design_without_a_young_treated_arm() -> None:
    """The young arm is the discriminator, so too few of it is refused rather than guessed."""
    with pytest.raises(ValueError, match="young_treated needs at least three"):
        assess_intervention_direction(
            _arm(0.0, 20, 20),
            [0.1],
            _arm(1.0, 20, 21),
            _arm(0.87, 20, 22),
            draws=500,
            seed=23,
            name="no young arm",
        )
    with pytest.raises(ValueError, match="aged_treated needs at least three"):
        assess_intervention_direction(
            _arm(0.0, 20, 24),
            _arm(0.2, 20, 25),
            _arm(1.0, 20, 26),
            [0.9, 0.8],
            draws=500,
            seed=27,
            name="thin aged arm",
        )
    with pytest.raises(ValueError, match="must be all finite"):
        assess_intervention_direction(
            _arm(0.0, 20, 28),
            [0.2, float("nan"), 0.1, 0.3],
            _arm(1.0, 20, 29),
            _arm(0.87, 20, 30),
            draws=500,
            seed=31,
            name="nan",
        )
