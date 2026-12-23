"""Orthogonal age axes, and the asymmetry in what their agreement is worth."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import assess_axis_consistency


def _readings(
    n_treated: int,
    n_control: int,
    axes: int,
    shift: float,
    *,
    seed: int,
    shared: float = 0.0,
    per_axis_shift: list[float] | None = None,
) -> tuple[list[list[float]], list[bool]]:
    """Build per-subject readings with a controllable shared-subject error component."""
    rng = np.random.default_rng(seed)
    n = n_treated + n_control
    common = rng.normal(scale=shared, size=(n, 1)) if shared else np.zeros((n, 1))
    block = rng.normal(scale=0.05, size=(n, axes)) + common
    flags = [True] * n_treated + [False] * n_control
    for axis in range(axes):
        step = shift if per_axis_shift is None else per_axis_shift[axis]
        block[:n_treated, axis] += step
    return block.tolist(), flags


def test_axes_pointing_different_ways_are_reported_as_disagreement() -> None:
    """Independent readings of one quantity should not point opposite ways."""
    readings, flags = _readings(9, 11, 4, 0.0, seed=1, per_axis_shift=[0.4, -0.4, 0.35, -0.35])
    result = assess_axis_consistency(readings, flags, draws=2000, seed=2, name="split")
    assert not result.all_same_sign
    assert result.axes_disagree
    assert "THE AXES DISAGREE" in result.verdict()


def test_agreement_is_discounted_by_the_shared_subject_error() -> None:
    """Correlated errors mean agreeing axes are worth fewer independent readings."""
    readings, flags = _readings(13, 15, 6, -0.09, seed=3, shared=0.08)
    result = assess_axis_consistency(readings, flags, draws=2000, seed=4, name="4F liver")
    assert result.all_same_sign
    assert not result.axes_disagree
    assert result.cross_axis_error_correlation > 0.3
    assert result.independent_confirmations < result.axes
    verdict = result.verdict()
    assert "weaker half of this test" in verdict
    assert "does not multiply the evidence" in verdict


def test_uncorrelated_axes_are_worth_their_full_count() -> None:
    """With no shared error, agreeing axes do each confirm the result."""
    readings, flags = _readings(12, 12, 5, -0.3, seed=5, shared=0.0)
    result = assess_axis_consistency(readings, flags, draws=2000, seed=6, name="clean")
    assert result.independent_confirmations > 3.0
    assert result.all_same_sign


def test_scatter_beyond_the_axes_own_noise_counts_as_disagreement() -> None:
    """Same sign is not enough; the spread must fit the per-axis error."""
    readings, flags = _readings(10, 10, 4, 0.0, seed=7, per_axis_shift=[0.35, 0.9, 0.40, 1.5])
    result = assess_axis_consistency(readings, flags, draws=2000, seed=8, name="scattered")
    assert result.all_same_sign
    assert result.spread_over_noise > 2.0
    assert result.axes_disagree


def test_it_refuses_input_it_cannot_judge() -> None:
    """Shape, axis count, flag length, finiteness and arm sizes are checked."""
    readings, flags = _readings(5, 5, 3, 0.1, seed=9)
    with pytest.raises(ValueError, match="two-dimensional"):
        assess_axis_consistency([1.0, 2.0], [True, False], draws=100)  # type: ignore[list-item]
    with pytest.raises(ValueError, match="two axes"):
        assess_axis_consistency([[1.0]] * 6, [True] * 3 + [False] * 3, draws=100)
    with pytest.raises(ValueError, match="treatment flags"):
        assess_axis_consistency(readings, flags[:-1], draws=100)
    with pytest.raises(ValueError, match="finite"):
        bad = [row[:] for row in readings]
        bad[0][0] = float("nan")
        assess_axis_consistency(bad, flags, draws=100)
    with pytest.raises(ValueError, match="three subjects"):
        few, ff = _readings(2, 8, 3, 0.1, seed=10)
        assess_axis_consistency(few, ff, draws=100)
