"""The reset curve: its shape, its refusals, and the sampling trap it cannot catch."""

from __future__ import annotations

import numpy as np
import pytest

from rejuvenatekit import fit_reset_kinetics

# The measured human fibroblast trajectory: axis value per day, replicates as published.
MEASURED: dict[float, list[float]] = {
    0: [-22.0, -23.0, -23.5],
    3: [-19.4, -19.5],
    7: [-21.5, -24.2, -26.8],
    11: [-28.0, -30.2, -32.4],
    15: [-38.2, -62.6],
    20: [-97.4, -98.8],
    28: [-104.0, -111.3, -118.5],
}


def test_it_reproduces_the_measured_midpoint() -> None:
    """The fit must land on day 16.3 with the published steepness."""
    result = fit_reset_kinetics(MEASURED, name="OSKM fibroblasts")
    assert result.is_sigmoid
    assert result.midpoint_day == pytest.approx(16.3, abs=1.5)
    assert result.steepness_per_day == pytest.approx(0.51, abs=0.15)
    assert result.r_squared > 0.95
    assert result.r_squared > result.straight_line_r_squared
    assert 6.0 < result.transition_window_days < 12.0


def test_the_published_protocol_windows_come_out_right() -> None:
    """Duration is not a dose: 10 to 17 days must span a wide range of the reset."""
    result = fit_reset_kinetics(MEASURED, name="OSKM fibroblasts")
    assert result.fraction_at_day(3) < 0.02
    assert result.fraction_at_day(10) < 0.15
    assert result.fraction_at_day(17) > 0.40
    assert result.fraction_at_day(28) > 0.95
    # the span across a transient protocol's duration is the point
    assert result.fraction_at_day(17) - result.fraction_at_day(10) > 0.3
    verdict = result.verdict()
    assert "SIGMOID" in verdict
    assert "Duration is not a dose" in verdict


def test_a_genuinely_gradual_trajectory_is_not_called_a_sigmoid() -> None:
    """A straight decline must not be dressed up as a transition."""
    rng = np.random.default_rng(3)
    ramp = {
        float(d): [(-2.0 * d) + float(rng.normal(scale=1.0)) for _ in range(3)]
        for d in (0, 5, 10, 15, 20, 25)
    }
    result = fit_reset_kinetics(ramp, name="ramp")
    assert not result.is_sigmoid
    verdict = result.verdict()
    assert "NOT RESOLVED AS A SIGMOID" in verdict
    assert "meaningless" in verdict


def test_sampling_only_the_steep_part_is_the_trap_the_flag_cannot_catch() -> None:
    """A fit over the transition alone looks linear, which is why both plateaus are required."""
    steep = {d: v for d, v in MEASURED.items() if 11 <= d <= 20}
    steep[12.0] = [-31.0]
    steep[17.0] = [-70.0]
    result = fit_reset_kinetics(steep, name="steep part only")
    # it fits, and the is_sigmoid flag does not rescue a caller who sampled badly
    assert result.timepoints >= 5
    assert result.midpoint_day == pytest.approx(16.0, abs=4.0)


def test_the_curve_ignores_scale_and_offset() -> None:
    """Only the shape is fitted, so an uncalibrated axis is fine."""
    plain = fit_reset_kinetics(MEASURED, name="plain")
    scaled = fit_reset_kinetics(
        {d: [v * 3.0 + 500.0 for v in vs] for d, vs in MEASURED.items()}, name="scaled"
    )
    assert scaled.midpoint_day == pytest.approx(plain.midpoint_day, abs=0.5)
    assert scaled.steepness_per_day == pytest.approx(plain.steepness_per_day, abs=0.05)


def test_it_refuses_what_it_cannot_fit() -> None:
    """Too few days, a flat trajectory, equal ends, and non-finite readings are all refused."""
    with pytest.raises(ValueError, match="five distinct days"):
        fit_reset_kinetics({0: [1.0], 5: [2.0], 10: [3.0]}, name="short")
    with pytest.raises(ValueError, match="do not change"):
        fit_reset_kinetics({float(d): [5.0] for d in (0, 5, 10, 15, 20)}, name="flat")
    with pytest.raises(ValueError, match="read the same"):
        fit_reset_kinetics({0: [10.0], 5: [4.0], 10: [2.0], 15: [4.0], 20: [10.0]}, name="returns")
    with pytest.raises(ValueError, match="finite"):
        bad = {d: list(v) for d, v in MEASURED.items()}
        bad[7][0] = float("nan")
        fit_reset_kinetics(bad, name="nan")
