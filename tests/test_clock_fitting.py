from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.clock_fitting import (
    calibrate_in_experiment,
    clock_resolution,
    fit_clock,
    fit_shared_slope_clock,
)

CPGS = tuple(f"cg{index:08d}" for index in range(60))


def ageing_frame(
    random: np.random.Generator,
    *,
    animals: int = 12,
    arrays_per_animal: int = 3,
    animal_offset: float = 0.0,
    noise: float = 0.01,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Profiles whose methylation drifts linearly with age, plus a per-animal offset."""
    direction = random.normal(0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    offsets = random.normal(0, 1, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for animal in range(animals):
        age = 0.25 + 2.0 * animal / max(animals - 1, 1)
        shift = animal_offset * offsets * random.normal()
        for array in range(arrays_per_animal):
            name = f"animal{animal}_array{array}"
            columns[name] = baseline + age * direction + shift + random.normal(0, noise, len(CPGS))
            ages[name] = age
            groups[name] = f"animal{animal}"
    return pd.DataFrame(columns, index=list(CPGS)), ages, groups


def test_fit_clock_recovers_a_linear_age_signal() -> None:
    random = np.random.default_rng(601)
    frame, ages, groups = ageing_frame(random)
    fitted = fit_clock(frame, ages=ages, name="test clock", groups=groups)
    assert fitted.training_samples == len(ages)
    assert fitted.training_groups == 12
    assert fitted.beats_the_mean
    assert fitted.cross_validated_error < 0.25 * fitted.naive_error
    assert fitted.cross_validated_correlation > 0.9
    assert fitted.age_range == pytest.approx((0.25, 2.25))
    assert len(fitted.held_out_predictions) == len(ages)
    # The clock it returns is usable, and reads the training samples sensibly.
    predicted = fitted.clock.predicted_age(frame)
    truth = pd.Series(ages)
    assert float(np.abs(predicted[truth.index] - truth).mean()) < fitted.cross_validated_error


def test_fit_clock_grouping_prevents_a_flattering_error() -> None:
    random = np.random.default_rng(607)
    # A large per-animal offset is learnable from a sibling array, but tells nothing
    # about an unseen animal. Ignoring the grouping should therefore look better.
    frame, ages, groups = ageing_frame(random, animal_offset=0.02, noise=0.002)
    grouped = fit_clock(frame, ages=ages, name="grouped", groups=groups)
    ungrouped = fit_clock(frame, ages=ages, name="ungrouped")
    assert ungrouped.cross_validated_error < grouped.cross_validated_error
    # Both see the same data; only the fold structure differs.
    assert grouped.training_samples == ungrouped.training_samples


def test_fit_clock_reports_an_honest_failure_on_noise() -> None:
    random = np.random.default_rng(613)
    frame = pd.DataFrame(
        {f"animal{index}_array0": random.uniform(0.2, 0.8, len(CPGS)) for index in range(10)},
        index=list(CPGS),
    )
    ages = {column: float(index) for index, column in enumerate(frame.columns)}
    fitted = fit_clock(frame, ages=ages, name="noise", folds=5)
    # Nothing in the data predicts age, so the clock must not claim to.
    assert not fitted.beats_the_mean or fitted.cross_validated_error > 0.5 * fitted.naive_error


def test_fit_clock_guards_its_inputs() -> None:
    random = np.random.default_rng(617)
    frame, ages, groups = ageing_frame(random, animals=5, arrays_per_animal=2)
    with pytest.raises(ValueError, match="at least two folds"):
        fit_clock(frame, ages=ages, name="x", groups=groups, folds=1)
    with pytest.raises(ValueError, match="penalties must be positive"):
        fit_clock(frame, ages=ages, name="x", groups=groups, penalties=[0.0])
    with pytest.raises(ValueError, match="no columns for samples"):
        fit_clock(frame, ages={**ages, "ghost": 1.0}, name="x")
    with pytest.raises(ValueError, match="at least four reference samples"):
        fit_clock(frame, ages=dict(list(ages.items())[:3]), name="x")
    with pytest.raises(ValueError, match="no rows for"):
        fit_clock(frame, ages=ages, name="x", cpgs=["cg99999999"])
    with pytest.raises(ValueError, match="at least two CpGs"):
        fit_clock(frame, ages=ages, name="x", cpgs=[CPGS[0]])
    broken = frame.copy()
    broken.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        fit_clock(broken, ages=ages, name="x")
    single = dict.fromkeys(ages, "one-animal")
    with pytest.raises(ValueError, match="at least two groups"):
        fit_clock(frame, ages=ages, name="x", groups=single)


def test_fit_clock_validates_its_report() -> None:
    random = np.random.default_rng(619)
    frame, ages, groups = ageing_frame(random, animals=6, arrays_per_animal=2)
    fitted = fit_clock(frame, ages=ages, name="x", groups=groups)
    with pytest.raises(ValueError, match="one held-out prediction"):
        fitted.model_copy(update={"training_samples": 99}).validate_fit()
    with pytest.raises(ValueError, match="age range must be non-empty"):
        fitted.model_copy(update={"age_range": (2.0, 1.0)}).validate_fit()


def two_band_frame(
    random: np.random.Generator, *, within_band_signal: float
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Young and old animals, with a tunable amount of signal inside the old band.

    Age drives methylation only through the band it falls in unless ``within_band_signal``
    is raised, which is the situation of a two-timepoint mouse design: a clock can split
    young from old perfectly and still know nothing about age among the old.
    """
    direction = random.normal(0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for index in range(20):
        old = index >= 10
        age = (1.75 + 0.05 * (index - 10)) if old else 0.25
        carried = (2.0 if old else 0.0) + within_band_signal * (age - 1.75) / 0.05
        name = f"animal{index}"
        columns[name] = baseline + carried * direction + random.normal(0, 0.004, len(CPGS))
        ages[name] = age
        groups[name] = name
    return pd.DataFrame(columns, index=list(CPGS)), ages, groups


def test_clock_resolution_rejects_a_clock_that_only_splits_the_bands() -> None:
    random = np.random.default_rng(631)
    frame, ages, groups = two_band_frame(random, within_band_signal=0.0)
    fitted = fit_clock(frame, ages=ages, name="two-band clock", groups=groups)
    # Across the whole range the clock looks excellent: the bands are a year and a half
    # apart and it separates them cleanly.
    assert fitted.beats_the_mean
    assert fitted.cross_validated_correlation > 0.9
    resolution = clock_resolution(fitted, window=(1.5, 2.5))
    assert resolution.samples == 10
    # Inside the old band it carries nothing, so it cannot order those animals by age.
    assert not resolution.resolves_the_window
    assert resolution.acceleration_sd > resolution.chronological_spread
    # And the effect it could find there is far larger than the band is wide.
    assert resolution.detectable_effect(6) > resolution.chronological_spread


def test_clock_resolution_accepts_a_clock_with_within_band_signal() -> None:
    random = np.random.default_rng(641)
    frame, ages, groups = two_band_frame(random, within_band_signal=0.9)
    fitted = fit_clock(frame, ages=ages, name="resolving clock", groups=groups)
    resolution = clock_resolution(fitted, window=(1.5, 2.5))
    assert resolution.resolves_the_window
    assert resolution.held_out_error < resolution.chronological_spread
    assert abs(resolution.bias) < resolution.chronological_spread


def test_clock_resolution_detectable_effect_shrinks_with_animals() -> None:
    random = np.random.default_rng(643)
    frame, ages, groups = two_band_frame(random, within_band_signal=0.9)
    resolution = clock_resolution(fit_clock(frame, ages=ages, name="x", groups=groups))
    small = resolution.detectable_effect(5)
    large = resolution.detectable_effect(50)
    assert large < small
    # The one-sample t-test's threshold falls roughly as the square root of the count.
    assert 2.0 < small / large < 5.0
    # A stricter demand costs more animals' worth of effect.
    assert resolution.detectable_effect(10, power=0.95) > resolution.detectable_effect(10)
    assert resolution.detectable_effect(10, alpha=0.01) > resolution.detectable_effect(10)


def test_clock_resolution_guards_its_inputs() -> None:
    random = np.random.default_rng(647)
    frame, ages, groups = two_band_frame(random, within_band_signal=0.5)
    fitted = fit_clock(frame, ages=ages, name="x", groups=groups)
    with pytest.raises(ValueError, match="age window must be non-empty"):
        clock_resolution(fitted, window=(2.0, 1.0))
    with pytest.raises(ValueError, match="at least two are required"):
        clock_resolution(fitted, window=(5.0, 6.0))
    resolution = clock_resolution(fitted, window=(1.5, 2.5))
    with pytest.raises(ValueError, match="at least two units"):
        resolution.detectable_effect(1)
    with pytest.raises(ValueError, match="power must lie"):
        resolution.detectable_effect(6, power=1.0)
    with pytest.raises(ValueError, match="alpha must lie"):
        resolution.detectable_effect(6, alpha=0.0)
    with pytest.raises(ValueError, match="age window must be non-empty"):
        resolution.model_copy(update={"age_window": (2.0, 1.0)}).validate_window()
    # A perfect clock inside the window has no noise floor left to beat.
    assert resolution.model_copy(update={"acceleration_sd": 0.0}).detectable_effect(6) == 0.0


def test_decomposition_stays_linear_in_the_number_of_cpgs() -> None:
    """A whole-array decomposition must not rebuild its membership set per CpG.

    The guard is a wall-clock budget because the defect it catches is quadratic: at the
    20,000 CpGs of a mammalian array the naive form took minutes, where the correct one
    takes milliseconds. The budget is loose enough that only that failure trips it.
    """
    import time

    from rejuvenatekit.reprogramming import (
        LinearClock,
        decompose_contrast_subspace,
        identity_subspace,
    )

    random = np.random.default_rng(653)
    cpgs = [f"cg{index:08d}" for index in range(20_000)]
    control = pd.Series(random.uniform(0.2, 0.8, len(cpgs)), index=cpgs)
    direction = pd.Series(random.normal(0, 0.05, len(cpgs)), index=cpgs)
    profiles = pd.DataFrame({"origin": control, "target": control + direction}, index=cpgs)
    clock = LinearClock(
        name="wide clock",
        coefficients=tuple(zip(cpgs, random.normal(0, 0.01, len(cpgs)), strict=True)),
        intercept=0.0,
    )
    subspace = identity_subspace(
        profiles,
        directions=[{"name": "axis", "origin": ["origin"], "target": ["target"]}],
        cpgs=cpgs,
        name="wide subspace",
    )
    started = time.perf_counter()
    contrast = decompose_contrast_subspace(
        clock,
        subspace,
        control=control,
        treated=control + 0.3 * direction,
        label="one",
        unit="unit",
    )
    assert time.perf_counter() - started < 5.0
    assert contrast.identity_years == pytest.approx(contrast.total_years, rel=1e-9)


def test_a_clock_that_reads_backwards_never_resolves_its_window() -> None:
    """A negative slope reverses a contrast's sign, so it must fail regardless of spread."""
    from rejuvenatekit.clock_fitting import ClockResolution

    # The spread test on its own would pass this clock: its age-acceleration spread is
    # comfortably below the chronological spread. But the slope is negative, so held-out
    # predictions FALL as true age rises and any contrast read through it has its sign
    # reversed. Before this guard the package certified such a clock as resolving.
    inverted = ClockResolution(
        name="inverted tissue clock",
        samples=20,
        age_window=(1.7, 2.3),
        held_out_error=0.3,
        acceleration_sd=0.10,
        chronological_spread=0.20,
        bias=0.0,
        slope=-0.766,
        slope_standard_error=0.2,
    )
    assert inverted.reads_backwards
    assert not inverted.resolves_the_window
    assert inverted.acceleration_sd < inverted.chronological_spread

    forwards = inverted.model_copy(update={"slope": 0.766})
    assert not forwards.reads_backwards
    assert forwards.resolves_the_window

    # A clock that merely fails the spread test is not "backwards", which is a different
    # and worse condition: attenuation understates, inversion reverses.
    noisy = inverted.model_copy(update={"slope": 0.2, "acceleration_sd": 0.9})
    assert not noisy.reads_backwards
    assert not noisy.resolves_the_window


def test_attenuation_correction_refuses_an_inverted_clock_either_way() -> None:
    """Dividing by a negative slope flips the sign, so no flag may permit it."""
    from rejuvenatekit.calibration import correct_for_attenuation
    from rejuvenatekit.clock_fitting import ClockResolution

    inverted = ClockResolution(
        name="inverted tissue clock",
        samples=20,
        age_window=(1.7, 2.3),
        held_out_error=0.3,
        acceleration_sd=0.4,
        chronological_spread=0.2,
        bias=0.0,
        slope=-0.766,
        slope_standard_error=0.2,
    )
    for refuse in (True, False):
        with pytest.raises(ValueError, match="does not track age"):
            correct_for_attenuation(
                -0.16,
                0.11,
                inverted,
                clock="inverted tissue clock",
                refuse_below_minimum=refuse,
            )


def _stratified_cohort(
    samples: int = 90,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Three strata sharing one age direction but sitting at different offsets."""
    rng = np.random.default_rng(5)
    probes = [f"cg{index:06d}" for index in range(40)]
    direction = rng.normal(0.0, 1.0, len(probes))
    direction /= np.linalg.norm(direction)
    names = ["liver", "skin", "spleen"]
    columns, ages, strata, values = [], {}, {}, []
    for index in range(samples):
        stratum = names[index % len(names)]
        age = float(rng.uniform(0.1, 2.5))
        offset = {"liver": 0.0, "skin": 0.12, "spleen": -0.08}[stratum]
        column = f"s{index}"
        values.append(0.5 + offset + direction * age * 0.05 + rng.normal(0, 0.004, len(probes)))
        columns.append(column)
        ages[column] = age
        strata[column] = stratum
    frame = pd.DataFrame(np.column_stack(values), index=probes, columns=columns)
    return frame, ages, strata


def test_a_shared_clock_recovers_age_across_strata() -> None:
    """One weight vector plus per-stratum intercepts beats the offsets."""
    frame, ages, strata = _stratified_cohort()
    fitted = fit_shared_slope_clock(frame, ages=ages, strata=strata, penalty=0.01, name="shared")
    assert fitted.size == 40
    assert fitted.strata == ("liver", "skin", "spleen")
    assert fitted.held_out_correlation > 0.9
    assert fitted.held_out_error < 0.3
    # The intercepts separate, since the strata really do sit at different offsets.
    assert fitted.offset_for("skin") != fitted.offset_for("spleen")
    assert "borrow the age signal" in fitted.verdict()


def test_an_unknown_stratum_has_no_intercept() -> None:
    """Asking for a stratum the clock never saw is an error, not a zero."""
    frame, ages, strata = _stratified_cohort()
    fitted = fit_shared_slope_clock(frame, ages=ages, strata=strata, penalty=0.01)
    with pytest.raises(ValueError, match="not among the strata"):
        fitted.offset_for("kidney")


def test_a_shared_fit_needs_more_than_one_stratum() -> None:
    """With one stratum there is nothing to share, so an ordinary clock is the answer."""
    frame, ages, strata = _stratified_cohort()
    single = dict.fromkeys(strata, "liver")
    with pytest.raises(ValueError, match="at least two strata"):
        fit_shared_slope_clock(frame, ages=ages, strata=single, penalty=0.01)
    with pytest.raises(ValueError, match="at least two folds"):
        fit_shared_slope_clock(frame, ages=ages, strata=strata, penalty=0.01, folds=1)


def _calibration_fixture(
    slope: float = 0.95, span: tuple[float, float] = (0.3, 2.3), samples: int = 12
) -> tuple[dict[str, float], dict[str, float], dict[str, str], list[str]]:
    """Readings that track age with a known slope, in two strata."""
    rng = np.random.default_rng(23)
    readings, ages, strata, reference = {}, {}, {}, []
    for index in range(samples):
        for stratum in ("liver", "muscle"):
            key = f"{stratum}_{index}"
            age = float(rng.uniform(*span))
            readings[key] = slope * age + 0.1 + float(rng.normal(0.0, 0.03))
            ages[key] = age
            strata[key] = stratum
            reference.append(key)
    return readings, ages, strata, reference


def test_calibration_recovers_the_slope_in_the_experiment_at_hand() -> None:
    """The measured slope matches the planted one, per stratum."""
    readings, ages, strata, reference = _calibration_fixture(slope=0.95)
    out = calibrate_in_experiment(readings, ages=ages, strata=strata, reference_samples=reference)
    assert set(out) == {"liver", "muscle"}
    for calibration in out.values():
        assert calibration.slope == pytest.approx(0.95, abs=0.08)
        assert calibration.resolves
        assert not calibration.inverted
        assert "of age on" in calibration.verdict()


def test_a_backwards_clock_is_named_as_such() -> None:
    """One mouse clock ran backwards; a contrast read with it comes back sign-reversed."""
    readings, ages, strata, reference = _calibration_fixture(slope=-0.4)
    out = calibrate_in_experiment(readings, ages=ages, strata=strata, reference_samples=reference)
    for calibration in out.values():
        assert calibration.inverted
        assert not calibration.resolves
        assert "BACKWARDS" in calibration.verdict()
        assert "sign-reversed" in calibration.verdict()


def test_a_narrow_age_range_cannot_calibrate() -> None:
    """A slope fitted across a narrow range is mostly noise, so it is refused."""
    readings, ages, strata, reference = _calibration_fixture(span=(1.0, 1.1))
    with pytest.raises(ValueError, match="cannot be measured here"):
        calibrate_in_experiment(readings, ages=ages, strata=strata, reference_samples=reference)


def test_calibration_needs_readings_ages_and_strata_together() -> None:
    """All three are required, and three samples is the floor for a slope."""
    readings, ages, strata, reference = _calibration_fixture()
    with pytest.raises(ValueError, match="at least three samples"):
        calibrate_in_experiment(
            readings,
            ages=ages,
            strata=strata,
            reference_samples=reference,
            minimum_samples=2,
        )
    with pytest.raises(ValueError, match="needs all three"):
        calibrate_in_experiment(readings, ages=ages, strata=strata, reference_samples=["nobody"])
