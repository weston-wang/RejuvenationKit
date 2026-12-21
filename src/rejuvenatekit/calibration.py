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
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from rejuvenatekit.clock_fitting import _ridge_weights
from rejuvenatekit.reprogramming import AgeTransform, LinearClock, RetainedRejuvenationReport

__all__ = [
    "CalibrationSpread",
    "CombinedRetainedInterval",
    "clock_calibration_spread",
    "combine_calibration_and_donor_error",
    "precision_floor_units",
]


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
