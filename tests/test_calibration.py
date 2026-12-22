from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.calibration import (
    clock_calibration_spread,
    combine_calibration_and_donor_error,
    precision_floor_units,
)
from rejuvenatekit.clock_fitting import fit_clock
from rejuvenatekit.reprogramming import (
    LinearClock,
    ReprogrammingContrast,
    summarize_retained_rejuvenation,
)

CPGS = [f"cg{index:08d}" for index in range(120)]


def reference_cohort(
    random: np.random.Generator, *, animals: int, noise: float = 0.02
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Reference animals whose profiles drift linearly with age."""
    direction = random.normal(0.0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for index in range(animals):
        age = 0.5 + 2.0 * index / max(animals - 1, 1)
        name = f"ref{index:03d}"
        columns[name] = baseline + age * direction + random.normal(0.0, noise, len(CPGS))
        ages[name] = age
        groups[name] = name
    return pd.DataFrame(columns, index=CPGS), ages, groups


def mean_prediction(frame: pd.DataFrame, columns: list[str]):
    """An estimate closure: the clock's mean predicted age over some profiles."""

    def estimate(clock: LinearClock) -> float:
        return float(clock.predicted_age(frame)[columns].mean())

    return estimate


def donor_report(values: list[float], *, clock: str = "clock") -> object:
    """A retained-rejuvenation report over one contrast per donor."""
    contrasts = [
        ReprogrammingContrast(
            label=f"animal{index}",
            unit=f"animal{index}",
            control_age=2.0,
            treated_age=2.0 + value,
            total_years=value,
            axis_progress=0.0,
            dedifferentiation_years=0.0,
            retained_years=value,
            shared_cpgs=len(CPGS),
        )
        for index, value in enumerate(values)
    ]
    return summarize_retained_rejuvenation(contrasts, clock=clock, axis="axis")


def test_calibration_spread_falls_as_the_reference_cohort_grows() -> None:
    random = np.random.default_rng(701)
    spreads = []
    for animals in (6, 24):
        frame, ages, groups = reference_cohort(random, animals=animals)
        fitted = fit_clock(frame, ages=ages, name="clock", groups=groups)
        held = [name for name in frame.columns][:4]
        spread = clock_calibration_spread(
            frame,
            ages=ages,
            groups=groups,
            estimate=mean_prediction(frame, held),
            name="clock",
            penalty=fitted.penalty,
            resamples=60,
            random_state=7,
        )
        assert spread.reference_groups == animals
        assert spread.resamples <= 60
        spreads.append(spread.spread)
    # The whole claim of the module: the clock's own error is a property of the
    # reference cohort, and it is bought down by enlarging that cohort.
    assert spreads[1] < spreads[0]


def test_calibration_spread_reports_the_point_estimate_and_its_interval() -> None:
    random = np.random.default_rng(709)
    frame, ages, groups = reference_cohort(random, animals=12)
    fitted = fit_clock(frame, ages=ages, name="clock", groups=groups)
    held = list(frame.columns)[:3]
    estimate = mean_prediction(frame, held)
    spread = clock_calibration_spread(
        frame,
        ages=ages,
        groups=groups,
        estimate=estimate,
        name="clock",
        penalty=fitted.penalty,
        resamples=80,
    )
    # The point estimate is the full-cohort refit at the same penalty, not a resample.
    direct = clock_calibration_spread(
        frame,
        ages=ages,
        groups=groups,
        estimate=estimate,
        name="clock",
        penalty=fitted.penalty,
        resamples=2,
        random_state=99,
    )
    assert spread.estimate == pytest.approx(direct.estimate, abs=1e-9)
    assert spread.interval[0] <= spread.estimate <= spread.interval[1]
    assert abs(spread.bias) < 3.0 * spread.spread


def test_combined_interval_adds_the_two_variances() -> None:
    report = donor_report([-0.5, -0.4, -0.6, -0.45, -0.55])
    spread = _spread_with(0.2)
    combined = combine_calibration_and_donor_error(report, spread)
    assert combined.units == 5
    assert combined.calibration_standard_error == pytest.approx(0.2)
    assert combined.combined_standard_error == pytest.approx(
        np.hypot(combined.donor_standard_error, 0.2)
    )
    # Widening is the point: the donor interval conditions on the clock.
    donor_width = report.retained_years_interval[1] - report.retained_years_interval[0]
    assert combined.interval[1] - combined.interval[0] > donor_width
    assert combined.p_value > report.retained_years_p_value
    assert combined.calibration_share > 0.5
    assert combined.limited_by_the_clock


def test_combined_interval_leaves_a_well_calibrated_clock_alone() -> None:
    report = donor_report([-0.5, -0.4, -0.6, -0.45, -0.55])
    combined = combine_calibration_and_donor_error(report, _spread_with(0.0))
    donor_width = report.retained_years_interval[1] - report.retained_years_interval[0]
    assert combined.interval[1] - combined.interval[0] == pytest.approx(donor_width, rel=1e-6)
    assert combined.calibration_share == 0.0
    assert not combined.limited_by_the_clock
    assert precision_floor_units(combined) is None


def test_precision_floor_says_when_more_animals_stop_helping() -> None:
    report = donor_report([-0.5, -0.4, -0.6, -0.45, -0.55])
    tight = combine_calibration_and_donor_error(report, _spread_with(0.02))
    loose = combine_calibration_and_donor_error(report, _spread_with(0.4))
    # A clock that contributes little leaves room for many more animals to help; a clock
    # that dominates means the study is already at its floor.
    assert precision_floor_units(tight) > precision_floor_units(loose)
    assert precision_floor_units(loose) >= 2
    # A looser tolerance is reached sooner.
    assert precision_floor_units(tight, tolerance=0.5) < precision_floor_units(tight)


def test_calibration_guards_its_inputs() -> None:
    random = np.random.default_rng(719)
    frame, ages, _groups = reference_cohort(random, animals=8)
    estimate = mean_prediction(frame, list(frame.columns)[:2])
    with pytest.raises(ValueError, match="at least two resamples"):
        clock_calibration_spread(
            frame, ages=ages, estimate=estimate, name="x", penalty=1.0, resamples=1
        )
    with pytest.raises(ValueError, match="no columns for samples"):
        clock_calibration_spread(
            frame, ages={**ages, "ghost": 1.0}, estimate=estimate, name="x", penalty=1.0
        )
    with pytest.raises(ValueError, match="penalty must be positive"):
        clock_calibration_spread(frame, ages=ages, estimate=estimate, name="x", penalty=0.0)
    with pytest.raises(ValueError, match="no rows for"):
        clock_calibration_spread(
            frame, ages=ages, estimate=estimate, name="x", penalty=1.0, cpgs=["cg99999999"]
        )
    with pytest.raises(ValueError, match="at least two reference groups"):
        clock_calibration_spread(
            frame,
            ages=ages,
            groups=dict.fromkeys(ages, "one"),
            estimate=estimate,
            name="x",
            penalty=1.0,
        )
    broken = frame.copy()
    broken.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        clock_calibration_spread(broken, ages=ages, estimate=estimate, name="x", penalty=1.0)
    combined = combine_calibration_and_donor_error(
        donor_report([-0.5, -0.4, -0.6]), _spread_with(0.1)
    )
    with pytest.raises(ValueError, match="tolerance must lie"):
        precision_floor_units(combined, tolerance=0.0)
    with pytest.raises(ValueError, match="interval must be ordered"):
        _spread_with(0.1).model_copy(update={"interval": (1.0, -1.0)}).validate_interval()


def test_calibration_refuses_a_degenerate_reference_set() -> None:
    random = np.random.default_rng(727)
    frame, ages, groups = reference_cohort(random, animals=4)
    # Every animal at the same age: no fit can carry an age contrast at all.
    flat = dict.fromkeys(ages, 2.0)
    with pytest.raises(ValueError, match="reference ages must not all be equal"):
        clock_calibration_spread(
            frame,
            ages=flat,
            groups=groups,
            estimate=mean_prediction(frame, list(frame.columns)[:2]),
            name="x",
            penalty=1.0,
            resamples=5,
        )


def _spread_with(value: float):
    """A CalibrationSpread standing in for a measured one, with a chosen spread."""
    from rejuvenatekit.calibration import CalibrationSpread

    return CalibrationSpread(
        name="clock",
        resamples=200,
        reference_groups=12,
        penalty=1.0,
        estimate=-0.5,
        spread=value,
        interval=(-0.5 - value, -0.5 + value),
        bias=0.0,
    )


def resolution_with(slope: float, *, slope_error: float = 0.0):
    """A ClockResolution standing in for a measured one, with a chosen slope."""
    from rejuvenatekit.clock_fitting import ClockResolution

    return ClockResolution(
        name="clock in [1, 3]",
        samples=12,
        age_window=(1.0, 3.0),
        held_out_error=0.2,
        acceleration_sd=0.25,
        chronological_spread=0.5,
        bias=0.0,
        slope=slope,
        slope_standard_error=slope_error,
    )


def test_attenuation_correction_divides_the_shrinkage_out() -> None:
    from rejuvenatekit.calibration import correct_for_attenuation

    correction = correct_for_attenuation(-0.30, 0.05, resolution_with(0.75), clock="clock")
    assert correction.corrected == pytest.approx(-0.40)
    assert correction.observed == pytest.approx(-0.30)
    assert correction.inflation == pytest.approx(4.0 / 3.0)
    assert correction.trustworthy
    # With a perfectly known slope the interval is the observed one, rescaled.
    assert correction.standard_error == pytest.approx(0.05 / 0.75)


def test_attenuation_correction_carries_the_slope_s_own_error() -> None:
    from rejuvenatekit.calibration import correct_for_attenuation

    tight = correct_for_attenuation(-0.30, 0.05, resolution_with(0.75), clock="clock")
    loose = correct_for_attenuation(
        -0.30, 0.05, resolution_with(0.75, slope_error=0.15), clock="clock"
    )
    assert loose.corrected == pytest.approx(tight.corrected)
    # A weakly determined slope must widen the interval, not quietly inflate the estimate.
    assert loose.standard_error > tight.standard_error
    assert loose.interval[0] < tight.interval[0]
    assert loose.interval[1] > tight.interval[1]


def test_attenuation_correction_refuses_a_slope_too_small_to_divide_by() -> None:
    from rejuvenatekit.calibration import correct_for_attenuation

    with pytest.raises(ValueError, match=r"below 0\.50"):
        correct_for_attenuation(-0.30, 0.05, resolution_with(0.2), clock="clock")
    # The caller can insist, and is told the result is not to be trusted.
    anyway = correct_for_attenuation(
        -0.30, 0.05, resolution_with(0.2), clock="clock", refuse_below_minimum=False
    )
    assert not anyway.trustworthy
    assert anyway.corrected == pytest.approx(-1.5)
    with pytest.raises(ValueError, match="does not track age in this window"):
        correct_for_attenuation(-0.30, 0.05, resolution_with(0.0), clock="clock")
    with pytest.raises(ValueError, match="standard error must not be negative"):
        correct_for_attenuation(-0.30, -1.0, resolution_with(0.9), clock="clock")
    with pytest.raises(ValueError, match="minimum_slope must lie"):
        correct_for_attenuation(-0.30, 0.05, resolution_with(0.9), clock="clock", minimum_slope=1.0)


def test_resolution_slope_reads_the_shrinkage_of_a_narrow_cohort() -> None:
    """A clock fitted on a narrow age band is shrunk; a wide one is not."""
    from rejuvenatekit.clock_fitting import clock_resolution

    slopes = []
    for spread in (0.3, 3.0):
        random = np.random.default_rng(733)
        direction = random.normal(0.0, 0.05, len(CPGS))
        baseline = random.uniform(0.3, 0.7, len(CPGS))
        columns: dict[str, np.ndarray] = {}
        ages: dict[str, float] = {}
        for index in range(16):
            age = 2.0 + spread * (index / 15 - 0.5)
            name = f"ref{index:02d}"
            columns[name] = baseline + age * direction + random.normal(0.0, 0.02, len(CPGS))
            ages[name] = age
        frame = pd.DataFrame(columns, index=CPGS)
        fitted = fit_clock(frame, ages=ages, name="clock")
        slopes.append(clock_resolution(fitted, window=(0.0, 10.0)).slope)
    assert slopes[0] < 0.6 < slopes[1]
    assert slopes[1] == pytest.approx(1.0, abs=0.2)


def test_clock_gain_measures_the_clock_in_hand_not_the_fold_clocks() -> None:
    """Cross-validated slope describes clocks fitted on less data, so it reads lower."""
    from rejuvenatekit.calibration import clock_gain
    from rejuvenatekit.clock_fitting import clock_resolution

    random = np.random.default_rng(751)
    frame, ages, groups = reference_cohort(random, animals=30, noise=0.05)
    held_out = dict(list(ages.items())[:10])
    trained = {k: v for k, v in ages.items() if k not in held_out}
    fitted = fit_clock(
        frame,
        ages=trained,
        groups={k: v for k, v in groups.items() if k in trained},
        name="clock",
    )
    cross_validated = clock_resolution(fitted, window=(0.0, 10.0)).slope
    measured = clock_gain(fitted.clock, frame, ages=held_out, name="gain")
    assert measured.samples == len(held_out)
    assert measured.slope_standard_error > 0
    # Both describe the same signal, but the fold clocks saw four fifths of the cohort, so
    # the cross-validated figure understates the gain of the clock actually returned.
    assert measured.slope > cross_validated
    # And the correction accepts either, taking the slope from whichever it is given.
    from rejuvenatekit.calibration import correct_for_attenuation

    by_gain = correct_for_attenuation(-1.0, 0.1, measured, clock="clock")
    assert by_gain.corrected == pytest.approx(-1.0 / measured.slope)


def test_clock_gain_guards_its_inputs() -> None:
    from rejuvenatekit.calibration import clock_gain

    random = np.random.default_rng(757)
    frame, ages, groups = reference_cohort(random, animals=10)
    fitted = fit_clock(frame, ages=ages, groups=groups, name="clock")
    with pytest.raises(ValueError, match="no columns for samples"):
        clock_gain(fitted.clock, frame, ages={"ghost": 1.0})
    with pytest.raises(ValueError, match="age window must be non-empty"):
        clock_gain(fitted.clock, frame, ages=ages, window=(3.0, 1.0))
    with pytest.raises(ValueError, match="three are required"):
        clock_gain(fitted.clock, frame, ages=ages, window=(100.0, 200.0))
    with pytest.raises(ValueError, match="ages must not all be equal"):
        clock_gain(fitted.clock, frame, ages=dict.fromkeys(ages, 2.0))


def test_attenuation_bracket_holds_the_two_estimates() -> None:
    from rejuvenatekit.calibration import correct_for_attenuation

    correction = correct_for_attenuation(-0.30, 0.05, resolution_with(0.6), clock="clock")
    low, high = correction.bracket
    assert low == pytest.approx(-0.5)
    assert high == pytest.approx(-0.30)
    assert low <= correction.observed <= high
    assert low <= correction.corrected <= high
    # A positive estimate brackets the other way round, still ordered.
    rising = correct_for_attenuation(0.30, 0.05, resolution_with(0.6), clock="clock")
    assert rising.bracket == (pytest.approx(0.30), pytest.approx(0.5))


def test_clock_gain_flags_an_inverted_clock_like_a_resolution_does() -> None:
    """Both accepted types must expose the same inversion flag and both must be refused."""
    from rejuvenatekit.calibration import ClockGain, correct_for_attenuation

    inverted = ClockGain(
        name="inverted gain",
        samples=30,
        age_window=(40.0, 80.0),
        slope=-0.68,
        slope_standard_error=0.09,
        bias=0.0,
    )
    assert inverted.reads_backwards
    forwards = inverted.model_copy(update={"slope": 0.68})
    assert not forwards.reads_backwards
    # A small but positive gain is attenuated, not inverted: a different condition.
    assert not inverted.model_copy(update={"slope": 0.05}).reads_backwards

    # The refusal must not depend on the flag a caller chooses to pass.
    for refuse in (True, False):
        with pytest.raises(ValueError, match="does not track age"):
            correct_for_attenuation(
                -5.0, 1.0, inverted, clock="inverted gain", refuse_below_minimum=refuse
            )
    # And the forward-running one still corrects, so the guard is not over-broad.
    corrected = correct_for_attenuation(-5.0, 1.0, forwards, clock="forward gain")
    assert corrected.corrected == pytest.approx(-5.0 / 0.68, rel=1e-9)


def test_group_balance_catches_an_age_gap_masquerading_as_an_effect() -> None:
    """The real in vivo case: a resolved p-value that was entirely a control age gap."""
    from rejuvenatekit.calibration import compare_group_balance

    # Muscle, as published: transgene-only controls spanning the lifespan against dox-only
    # controls sitting at one old age. The observed difference looked like an effect.
    balance = compare_group_balance(
        -0.760,
        treated_ages=[0.25, 0.25, 1.0, 1.0, 1.75, 2.24, 2.24, 2.24, 2.24],
        control_ages=[2.08, 2.08],
        slope=0.652,
        name="muscle, dox-only versus transgene-only",
    )
    assert balance.age_gap < 0
    # The age gap alone predicts most of what was measured, so this cannot be read causally.
    assert balance.confounded
    assert balance.explained_share > 0.5
    assert abs(balance.residual) < abs(balance.observed)

    # A properly matched comparison leaves the observation intact.
    matched = compare_group_balance(
        -0.760,
        treated_ages=[2.0, 2.1, 2.0, 2.1],
        control_ages=[2.05, 2.05],
        slope=0.652,
        name="matched",
    )
    assert not matched.confounded
    assert abs(matched.explained) < 0.05
    assert matched.residual == pytest.approx(matched.observed, abs=0.05)


def test_group_balance_guards_its_inputs() -> None:
    """An empty group has no mean age, so there is nothing to balance against."""
    from rejuvenatekit.calibration import compare_group_balance

    with pytest.raises(ValueError, match="at least one age"):
        compare_group_balance(1.0, treated_ages=[], control_ages=[2.0], slope=1.0, name="x")
    with pytest.raises(ValueError, match="at least one age"):
        compare_group_balance(1.0, treated_ages=[2.0], control_ages=[], slope=1.0, name="x")
    # A zero observation has no share to explain, and must not divide by zero.
    zero = compare_group_balance(
        0.0, treated_ages=[1.0], control_ages=[2.0], slope=1.0, name="zero"
    )
    assert zero.explained_share == 0.0
    assert zero.residual == pytest.approx(1.0)


def test_group_balance_treats_an_overwhelming_age_gap_as_confounded() -> None:
    """A signed ratio exempts the worst case; magnitude does not."""
    from rejuvenatekit.calibration import compare_group_balance

    # An age gap predicting +26 years against an observed -1.2 gives a share of -21.7,
    # which passes any `>= 0.5` test while being the most corrupted case there is.
    swamped = compare_group_balance(
        -1.196,
        treated_ages=[50.0, 51.0, 52.0],
        control_ages=[18.0, 19.0, 20.0],
        slope=0.8,
        name="age gap swamping the observation",
    )
    assert swamped.explained_share < 0  # the signed ratio is misleading here
    assert swamped.confounded  # but the magnitude test catches it
    # A gap predicting the opposite sign is confounded too, not exempt.
    opposed = compare_group_balance(
        -2.0, treated_ages=[60.0], control_ages=[50.0], slope=0.8, name="opposed"
    )
    assert opposed.explained > 0 > opposed.observed
    assert opposed.confounded
