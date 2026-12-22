"""The error a fitted clock contributes to every contrast at once.

A retained-rejuvenation interval is computed across treated animals, and it answers one
question: how much would this estimate move if the treated animals had been different
ones? When the clock was fitted rather than published, there is a second question nobody
asks, and it has a different answer: how much would the estimate move if the *reference*
animals -- the ones the clock was fitted on -- had been different ones?

The two errors behave differently, and the difference matters for how a study is designed.

Read the clock as a matched filter. The retained estimate is the filter's output after
the identity directions have been projected out. Noise on an animal's own profile enters
each contrast independently and averages down as the treated arm grows. Error in the
filter itself does not: the same weights are applied to every animal, so a clock whose
coefficients are tilted tilts every contrast the same way. In the donor-level interval
that error is invisible, because the interval conditions on the clock. Adding treated
animals narrows the donor interval towards zero width while leaving the calibration
component exactly where it was.

So there is a floor on the precision of a fitted-clock study that no number of treated
animals reaches, and it moves only by fitting the clock better: more reference animals,
or reference animals spread more widely across the window the study occupies.

This module measures that floor and combines it with the donor interval.

It also corrects a bias that travels with it. A clock fitted on a narrow band of reference
age has its coefficients shrunk, so a year of real biological change registers as less than
a year of clock change, and every estimate read off that clock is pulled towards zero. The
shrinkage is measurable -- it is the slope of held-out predicted age on true age among the
reference individuals -- and :func:`correct_for_attenuation` divides it out. On synthetic
cohorts spanning 8 to 40 reference animals and 0.25 to 2.0 years of reference age spread,
the observed attenuation of a known retained effect tracked that slope closely: where the
slope was 0.8 or above the corrected estimate recovered the truth to within 8%, and at 0.6
and above to within 21%. Below about 0.5 the correction over-corrects, by up to 70% at a
slope of 0.14, because dividing by a small and noisy slope is unstable; the correction
refuses there by default.

One caution the same validation produced. :attr:`ClockResolution.slope` is measured from
cross-validated predictions, which come from clocks fitted on a fraction of the reference
cohort and are therefore more shrunk than the clock a study actually uses. It is a *lower*
bound on the real gain, so dividing by it over-corrects. On GSE40279 the fold clocks'
slope was 0.523 while the clock fitted on every reference scored 0.679 on samples it had
never seen, and the observed attenuation of known age shifts was 0.70 to 0.77. Where a
study can spare reference individuals the clock never trains on, :func:`clock_gain`
measures the gain of the clock it will actually use, which is the quantity wanted. Where
it cannot, the observed estimate and the over-corrected one bracket the truth, and
:attr:`AttenuationCorrection.bracket` returns that pair.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from rejuvenatekit.clock_fitting import ClockResolution, _ridge_weights
from rejuvenatekit.reprogramming import AgeTransform, LinearClock, RetainedRejuvenationReport

__all__ = [
    "AttenuationCorrection",
    "CalibrationSpread",
    "ClockGain",
    "CombinedRetainedInterval",
    "GroupBalance",
    "clock_calibration_spread",
    "clock_gain",
    "combine_calibration_and_donor_error",
    "compare_group_balance",
    "correct_for_attenuation",
    "precision_floor_units",
]


class GroupBalance(BaseModel):
    """How much of two groups' clock difference is explained by their age difference alone.

    A contrast between two groups is only an effect if the groups are matched on age. When
    they are not, a clock that works correctly will report their age gap, and it will look
    exactly like a treatment effect: same sign, same scale, a small standard error, and a
    convincing p-value.

    This is not hypothetical. Measuring the comparator effect in a published in vivo series
    gave a difference of -0.573 years across four tissues, 95 per cent interval (-0.785,
    -0.361), p = 0.0033, the same sign in every tissue -- and all of it was the age gap
    between the two control arms, which differed by 0.72 to 0.86 years because one spanned
    the lifespan and the other sat at a single old age. Multiplying that gap by each clock's
    slope reproduced the finding almost exactly.

    ``explained`` is that product: the clock-year difference the age gap alone predicts.
    ``residual`` is what is left of the observed difference once it is removed, which is the
    most that could be an effect. ``confounded`` is true when ``explained`` is at least half
    of ``observed`` IN MAGNITUDE, which means the comparison cannot carry a causal reading
    whatever its p-value. Magnitude rather than a signed ratio: a gap predicting a change
    larger than, or opposite to, the one observed is the worst case, not an exempt one.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    observed: float
    age_gap: float
    slope: float
    treated_samples: int = Field(ge=1)
    control_samples: int = Field(ge=1)

    @property
    def explained(self) -> float:
        """The clock-year difference predicted by the age gap alone."""
        return self.age_gap * self.slope

    @property
    def residual(self) -> float:
        """What remains of the observed difference once the age gap is removed."""
        return self.observed - self.explained

    @property
    def explained_share(self) -> float:
        """The fraction of the observed difference the age gap accounts for."""
        if self.observed == 0.0:
            return 0.0
        return self.explained / self.observed

    @property
    def confounded(self) -> bool:
        """Whether the age gap is large enough to account for what was observed.

        Compared on MAGNITUDE, not as a signed ratio. A gap predicting +26 years against an
        observed -1.2 gives a share of -21.7, which passes any ``>= 0.5`` test while being
        the most corrupted case there is: the gap does not merely explain the observation,
        it swamps and reverses it. Sign agreement is not required for a confound.
        """
        if self.observed == 0.0:
            return self.explained != 0.0
        return abs(self.explained) >= 0.5 * abs(self.observed)


def compare_group_balance(
    observed: float,
    *,
    treated_ages: Sequence[float],
    control_ages: Sequence[float],
    slope: float,
    name: str,
) -> GroupBalance:
    """Report how much of ``observed`` the two groups' age difference already explains.

    Call this before reading any between-group clock difference as an effect. It needs the
    ages of both groups and the clock's held-out slope against age, and it answers the
    question a p-value cannot: whether the groups were comparable in the first place.
    """
    if not treated_ages or not control_ages:
        raise ValueError("both groups need at least one age")
    treated = np.asarray(treated_ages, dtype=np.float64)
    control = np.asarray(control_ages, dtype=np.float64)
    return GroupBalance(
        name=name,
        observed=float(observed),
        age_gap=float(treated.mean() - control.mean()),
        slope=float(slope),
        treated_samples=len(treated),
        control_samples=len(control),
    )


MINIMUM_TRUSTWORTHY_SLOPE = 0.5
"""Below this held-out slope the attenuation correction over-corrects; see the module docs."""


class CalibrationSpread(BaseModel):
    """How far an estimate moves when the clock's reference cohort is resampled.

    ``spread`` is the standard deviation of the estimate across clocks refitted on
    bootstrap resamples of the reference individuals. It is a standard error of the
    estimate, but a shared one: it applies to the study as a whole rather than per
    treated animal, and no number of treated animals reduces it.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    resamples: int = Field(ge=2)
    reference_groups: int = Field(ge=2)
    penalty: float = Field(gt=0)
    estimate: float
    spread: float = Field(ge=0)
    interval: tuple[float, float]
    bias: float

    @model_validator(mode="after")
    def validate_interval(self) -> CalibrationSpread:
        """Require an ordered interval."""
        if self.interval[1] < self.interval[0]:
            raise ValueError("the interval must be ordered")
        return self


class CombinedRetainedInterval(BaseModel):
    """A retained-years interval that accounts for the clock as well as the animals.

    ``calibration_share`` is the fraction of the total variance contributed by the
    clock. Above about a half, the study is limited by how the clock was fitted and not
    by how many animals were treated, and more treated animals will not help.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: str = Field(min_length=1)
    retained_years: float
    units: int = Field(ge=2)
    donor_standard_error: float = Field(ge=0)
    calibration_standard_error: float = Field(ge=0)
    combined_standard_error: float = Field(ge=0)
    confidence_level: float = Field(gt=0.5, lt=1)
    degrees_of_freedom: float = Field(gt=0)
    interval: tuple[float, float]
    p_value: float = Field(gt=0, le=1)

    @property
    def calibration_share(self) -> float:
        """The fraction of the total variance that the clock contributes."""
        total = self.combined_standard_error**2
        return float(self.calibration_standard_error**2 / total) if total > 0 else 0.0

    @property
    def limited_by_the_clock(self) -> bool:
        """Whether refitting the clock would help more than treating more animals."""
        return self.calibration_share > 0.5


def _bootstrap_clock_weights(
    design: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    labels: Sequence[str],
    penalty: float,
    random: np.random.Generator,
) -> tuple[npt.NDArray[np.float64], float] | None:
    """Refit at a fixed penalty on a bootstrap resample of whole groups."""
    order = sorted({str(item) for item in labels})
    members = {name: [i for i, item in enumerate(labels) if str(item) == name] for name in order}
    drawn = random.choice(len(order), size=len(order), replace=True)
    rows: list[int] = []
    for position in drawn:
        rows.extend(members[order[int(position)]])
    if len({float(target[row]) for row in rows}) < 2:
        return None
    return _ridge_weights(design[rows], target[rows], penalty)


def clock_calibration_spread(
    profiles: pd.DataFrame,
    *,
    ages: Mapping[str, float],
    estimate: Callable[[LinearClock], float],
    name: str,
    penalty: float,
    groups: Mapping[str, str] | None = None,
    cpgs: Sequence[str] | None = None,
    transform: AgeTransform = "identity",
    resamples: int = 200,
    confidence_level: float = 0.95,
    random_state: int = 0,
) -> CalibrationSpread:
    """Resample the reference cohort, refit the clock, and re-run ``estimate``.

    ``estimate`` takes a clock and returns the one number whose stability is in question
    -- usually the retained years of a decomposition, as a closure over the contrasts.
    It is called once per resample, so keep it to the decomposition itself.

    The penalty is held at the value the full fit chose rather than reselected inside
    each resample. That is deliberate: what is being propagated is the sampling error of
    the reference cohort at a fixed estimator, and reselecting would fold in a second,
    much smaller effect at many times the cost. Pass ``FittedClock.penalty``.

    Groups are resampled whole, so several arrays from one animal move together; drawing
    arrays independently would understate the spread for exactly the reason folds are
    formed over animals in the first place.
    """
    if resamples < 2:
        raise ValueError("at least two resamples are required")
    samples = [str(sample) for sample in ages]
    missing = [sample for sample in samples if sample not in profiles.columns]
    if missing:
        raise ValueError(f"the matrix has no columns for samples {missing[:5]}")
    if penalty <= 0:
        raise ValueError("the penalty must be positive")
    selected = list(profiles.index if cpgs is None else cpgs)
    absent = [cpg for cpg in selected if cpg not in profiles.index]
    if absent:
        raise ValueError(f"the matrix has no rows for {absent[:5]}")
    labels = [str(groups[sample]) if groups is not None else str(sample) for sample in samples]
    distinct = len(set(labels))
    if distinct < 2:
        raise ValueError("at least two reference groups are required")

    design = profiles.loc[selected, samples].to_numpy(dtype=np.float64).T
    if not np.isfinite(design).all():
        raise ValueError("the methylation matrix holds missing or infinite values")
    target = np.asarray([float(ages[sample]) for sample in samples], dtype=np.float64)
    if len(set(target.tolist())) < 2:
        raise ValueError("the reference ages must not all be equal")

    def clock_from(weights: npt.NDArray[np.float64], intercept: float) -> LinearClock:
        return LinearClock(
            name=name,
            coefficients=tuple(
                (cpg, float(weight)) for cpg, weight in zip(selected, weights, strict=True)
            ),
            intercept=float(intercept),
            transform=transform,
        )

    weights, intercept = _ridge_weights(design, target, penalty)
    point = float(estimate(clock_from(weights, intercept)))

    random = np.random.default_rng(random_state)
    draws: list[float] = []
    for _ in range(resamples):
        refitted = _bootstrap_clock_weights(design, target, labels, penalty, random)
        if refitted is None:
            continue
        draws.append(float(estimate(clock_from(*refitted))))
    if len(draws) < 2:
        raise ValueError("too few usable resamples; check the reference ages and grouping")
    values = np.asarray(draws, dtype=np.float64)
    tail = 0.5 * (1.0 - confidence_level)
    return CalibrationSpread(
        name=name,
        resamples=len(draws),
        reference_groups=distinct,
        penalty=float(penalty),
        estimate=point,
        spread=float(values.std(ddof=1)),
        interval=(
            float(np.quantile(values, tail)),
            float(np.quantile(values, 1.0 - tail)),
        ),
        bias=float(values.mean() - point),
    )


class ClockGain(BaseModel):
    """One clock's measured gain: how much of a real age change it registers.

    Unlike :attr:`ClockResolution.slope`, which is measured from cross-validated
    predictions and so describes the fold clocks rather than the clock in hand, this is
    measured for a given clock on individuals it never trained on. It is the quantity the
    attenuation correction wants.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    samples: int = Field(ge=3)
    age_window: tuple[float, float]
    slope: float
    slope_standard_error: float = Field(ge=0)
    bias: float

    @property
    def reads_backwards(self) -> bool:
        """Whether the clock is anti-correlated with age on the samples it was measured on.

        The same condition, and the same consequence, as
        :attr:`ClockResolution.reads_backwards`: a negative gain means a contrast read
        through this clock has its sign reversed rather than its scale shrunk, so a
        rejuvenation reading means the tissue aged. :func:`correct_for_attenuation` refuses
        such a clock whatever ``refuse_below_minimum`` says, but that refusal only fires if
        a correction is asked for, so the flag is carried here too for a caller who reads
        the gain directly.
        """
        return self.slope < 0.0


def clock_gain(
    clock: LinearClock,
    profiles: pd.DataFrame,
    *,
    ages: Mapping[str, float],
    window: tuple[float, float] | None = None,
    name: str | None = None,
) -> ClockGain:
    """Measure ``clock``'s gain on individuals of known age that it never trained on.

    ``ages`` names those individuals. They must be outside the clock's training set --
    nothing here can check that, and a clock scored on its own training samples reports a
    gain near one whatever it would do in the field.

    Hold a slice of the reference cohort out of the fit for this. It costs a few arrays
    and it replaces a factor the correction would otherwise have to guess at from the
    fold clocks, which are more shrunk than the clock being used.
    """
    missing = [sample for sample in ages if sample not in profiles.columns]
    if missing:
        raise ValueError(f"the matrix has no columns for samples {missing[:5]}")
    low, high = window if window is not None else (-np.inf, np.inf)
    if high < low:
        raise ValueError("the age window must be non-empty")
    chosen = {sample: float(value) for sample, value in ages.items() if low <= float(value) <= high}
    if len(chosen) < 3:
        raise ValueError(
            f"only {len(chosen)} of the supplied individuals fall in the window; at least "
            "three are required to measure a gain"
        )
    predicted = clock.predicted_age(profiles)
    true = np.asarray(list(chosen.values()), dtype=np.float64)
    estimated = np.asarray([float(predicted[sample]) for sample in chosen], dtype=np.float64)
    centred = true - true.mean()
    spread = float(centred @ centred)
    if spread <= 0:
        raise ValueError("the supplied ages must not all be equal")
    slope = float((centred @ (estimated - estimated.mean())) / spread)
    residuals = estimated - (estimated.mean() + slope * centred)
    variance = float((residuals**2).sum() / max(len(chosen) - 2, 1))
    return ClockGain(
        name=name if name is not None else f"{clock.name} gain",
        samples=len(chosen),
        age_window=(float(true.min()), float(true.max())),
        slope=slope,
        slope_standard_error=float(np.sqrt(variance / spread)),
        bias=float((estimated - true).mean()),
    )


class AttenuationCorrection(BaseModel):
    """A retained-years estimate with the clock's shrinkage divided out.

    ``slope`` is the clock's held-out regression slope on true age inside the study's age
    window, and ``corrected`` is the estimate divided by it. The interval propagates the
    slope's own uncertainty through the ratio, so a weakly determined slope widens the
    interval rather than silently inflating the estimate.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: str = Field(min_length=1)
    observed: float
    corrected: float
    slope: float = Field(gt=0)
    slope_standard_error: float = Field(ge=0)
    standard_error: float = Field(ge=0)
    confidence_level: float = Field(gt=0.5, lt=1)
    interval: tuple[float, float]
    trustworthy: bool

    @property
    def inflation(self) -> float:
        """How much larger the corrected estimate is than the observed one."""
        return float(self.corrected / self.observed) if self.observed != 0 else 1.0

    @property
    def bracket(self) -> tuple[float, float]:
        """The observed and corrected estimates, ordered, as a bracket on the truth.

        With a slope taken from cross-validated predictions the correction over-corrects,
        because the fold clocks it describes are more shrunk than the clock in hand. The
        observed estimate then understates the effect and the corrected one overstates
        it, so the truth lies between them. Validated on known age shifts in GSE40279,
        where the bracket covered the truth at both -5 and -10 years. It says nothing
        useful about an effect near zero, where both ends are small.

        With a slope from :func:`clock_gain`, measured on individuals the clock in hand
        never trained on, the corrected value is the estimate and the bracket is only a
        sanity check.
        """
        return (min(self.observed, self.corrected), max(self.observed, self.corrected))


def correct_for_attenuation(
    estimate: float,
    standard_error: float,
    resolution: ClockResolution | ClockGain,
    *,
    clock: str,
    confidence_level: float = 0.95,
    minimum_slope: float = MINIMUM_TRUSTWORTHY_SLOPE,
    refuse_below_minimum: bool = True,
) -> AttenuationCorrection:
    """Divide a fitted clock's shrinkage out of an estimate on its own scale.

    ``estimate`` and ``standard_error`` are a retained-years estimate and its standard
    error -- from :func:`combine_calibration_and_donor_error`, whose
    ``combined_standard_error`` is the right input, or from a donor report alone. The
    correction divides by ``resolution.slope`` and widens the interval by the delta
    method for a ratio, which is where the slope's own error enters.

    The correction is only as good as the slope. Below ``minimum_slope`` it over-corrects
    and the call raises; pass ``refuse_below_minimum=False`` to get the number anyway,
    marked ``trustworthy=False``. A clock whose slope needs correcting by more than about
    a factor of two is better refitted on a wider reference cohort than patched here.
    """
    if standard_error < 0:
        raise ValueError("the standard error must not be negative")
    if not 0.0 < minimum_slope < 1.0:
        raise ValueError("minimum_slope must lie strictly between 0 and 1")
    slope = resolution.slope
    if slope <= 0:
        raise ValueError(
            f"the clock's held-out slope in {resolution.name!r} is {slope:.3f}; it does "
            "not track age in this window at all and no correction is meaningful"
        )
    trustworthy = slope >= minimum_slope
    if not trustworthy and refuse_below_minimum:
        raise ValueError(
            f"the clock's held-out slope is {slope:.3f}, below {minimum_slope:.2f}; "
            "correcting here over-corrects, so refit the clock on reference individuals "
            "spread more widely across the window, or pass refuse_below_minimum=False"
        )
    corrected = estimate / slope
    variance = (standard_error / slope) ** 2 + (
        corrected * resolution.slope_standard_error / slope
    ) ** 2
    error = float(np.sqrt(variance))
    critical = float(stats.norm.ppf(0.5 * (1.0 + confidence_level)))
    return AttenuationCorrection(
        clock=clock,
        observed=float(estimate),
        corrected=float(corrected),
        slope=float(slope),
        slope_standard_error=float(resolution.slope_standard_error),
        standard_error=error,
        confidence_level=confidence_level,
        interval=(corrected - critical * error, corrected + critical * error),
        trustworthy=trustworthy,
    )


def combine_calibration_and_donor_error(
    report: RetainedRejuvenationReport,
    calibration: CalibrationSpread,
    *,
    confidence_level: float | None = None,
) -> CombinedRetainedInterval:
    """Widen a donor-level retained interval by the clock's own standard error.

    The reference animals the clock was fitted on and the treated animals the contrasts
    were built from are disjoint, so the two errors are independent and their variances
    add. Degrees of freedom are combined by Satterthwaite's rule, which leaves the
    interval close to the donor t-interval when the clock contributes little and close
    to a normal interval when it dominates.

    The donor standard error is recovered from the report's own interval, so the two
    halves are on the same footing: the report must have been built at the confidence
    level used here.
    """
    level = confidence_level if confidence_level is not None else report.confidence_level
    donor_degrees = float(report.degrees_of_freedom)
    multiplier = float(stats.t.ppf(0.5 * (1.0 + report.confidence_level), donor_degrees))
    low, high = report.retained_years_interval
    donor_error = (high - low) / (2.0 * multiplier)
    clock_error = calibration.spread
    combined = float(np.hypot(donor_error, clock_error))
    if combined == 0.0:
        degrees = donor_degrees
    else:
        denominator = donor_error**4 / max(donor_degrees, 1.0) + clock_error**4 / max(
            calibration.resamples - 1, 1
        )
        degrees = (combined**4 / denominator) if denominator > 0 else donor_degrees
    critical = float(stats.t.ppf(0.5 * (1.0 + level), degrees))
    centre = report.retained_years_mean
    statistic = abs(centre) / combined if combined > 0 else np.inf
    p_value = float(2.0 * stats.t.sf(statistic, degrees)) if np.isfinite(statistic) else 1e-300
    return CombinedRetainedInterval(
        clock=report.clock,
        retained_years=centre,
        units=len(report.units),
        donor_standard_error=float(donor_error),
        calibration_standard_error=float(clock_error),
        combined_standard_error=combined,
        confidence_level=level,
        degrees_of_freedom=float(degrees),
        interval=(centre - critical * combined, centre + critical * combined),
        p_value=min(max(p_value, 1e-300), 1.0),
    )


def precision_floor_units(
    combined: CombinedRetainedInterval, *, tolerance: float = 0.1
) -> int | None:
    """How many treated animals it takes to reach within ``tolerance`` of the floor.

    The floor is the interval half-width that remains once the donor term has been
    driven to nothing, which is set by the clock alone. Beyond the count returned here,
    treating more animals buys less than ``tolerance`` of the half-width, and the money
    belongs in the reference cohort instead. ``None`` means the clock contributes
    nothing measurable and the usual donor calculation applies.

    The donor standard error is taken to fall as the square root of the count, from the
    per-animal spread the report implies.
    """
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie strictly between 0 and 1")
    if combined.calibration_standard_error == 0.0:
        return None
    per_animal = combined.donor_standard_error * np.sqrt(combined.units)
    if per_animal == 0.0:
        return 2
    ratio = (1.0 + tolerance) ** 2 - 1.0
    needed = per_animal**2 / (ratio * combined.calibration_standard_error**2)
    return max(2, int(np.ceil(needed)))
