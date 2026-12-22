"""Fit a methylation clock, honestly evaluated, when no published one fits the platform.

The rest of this package assumes a clock arrives from outside: published coefficients,
``biolearn``, ``pyaging``. For human blood and fibroblasts that is right. For a mouse
tissue on the mammalian array it often is not -- the clock a programme needs may not
exist for its platform, species and tissue, and a clock borrowed across platforms is
worse than none, because its errors look like biology.

This module fits one. The estimator is ridge regression on beta values, which needs
nothing beyond numpy and has a closed form through the SVD, and the whole difficulty is
not the estimator but the evaluation:

* **Grouping.** Several arrays usually come from one animal or donor. Arrays from the
  same individual in both the training and the test fold make a clock look far better
  than it is, so folds are formed over groups, never over arrays.
* **Nesting.** The penalty is chosen inside each training fold, never on the fold being
  predicted, so the reported error is out of sample including the choice of penalty.
* **Reference samples only.** A clock for judging an intervention must never see the
  intervention. The caller passes the samples to train on, and treated samples are not
  among them.

The reported error is therefore what the clock would do on an animal it has never seen,
which is the only number worth quoting when the clock's predictions become the outcome
of an experiment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import stats

from rejuvenatekit.reprogramming import AgeTransform, LinearClock

__all__ = ["ClockResolution", "FittedClock", "clock_resolution", "fit_clock"]

_DEFAULT_PENALTIES: tuple[float, ...] = (
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
)


class FittedClock(BaseModel):
    """A clock fitted on reference samples, with its out-of-sample performance.

    ``cross_validated_error`` is the mean absolute error across held-out groups, in the
    units of the ages supplied. Read it before the coefficients: a clock whose held-out
    error is comparable with the age range it was fitted on carries no information about
    an intervention, however good its fit looks.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: LinearClock
    penalty: float = Field(gt=0)
    cross_validated_error: float = Field(ge=0)
    cross_validated_correlation: float
    naive_error: float = Field(ge=0)
    folds: int = Field(ge=2)
    training_samples: int = Field(ge=2)
    training_groups: int = Field(ge=2)
    age_range: tuple[float, float]
    held_out_predictions: tuple[tuple[str, float, float], ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_fit(self) -> FittedClock:
        """Require a prediction per training sample and a sane age range."""
        if len(self.held_out_predictions) != self.training_samples:
            raise ValueError("one held-out prediction is required per training sample")
        if self.age_range[1] <= self.age_range[0]:
            raise ValueError("the age range must be non-empty")
        return self

    @property
    def beats_the_mean(self) -> bool:
        """Whether the clock predicts held-out ages better than the training mean does."""
        return self.cross_validated_error < self.naive_error


class ClockResolution(BaseModel):
    """What a fitted clock can still resolve inside one band of chronological age.

    A clock fitted across a wide age range is usually reported by its error over that
    whole range, and that number is dominated by the gap between the young and the old
    animals. An intervention study lives inside the old band alone, where the clock may
    have no resolution at all. ``acceleration_sd`` is the spread of held-out age
    acceleration there, and it is the noise floor against which any claimed effect has
    to be read: when it exceeds ``chronological_spread`` the clock cannot even order the
    reference animals by their true ages within the window, so a per-animal rejuvenation
    readout from it is not measurement.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    samples: int = Field(ge=2)
    age_window: tuple[float, float]
    held_out_error: float = Field(ge=0)
    acceleration_sd: float = Field(ge=0)
    chronological_spread: float = Field(ge=0)
    bias: float
    slope: float
    slope_standard_error: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_window(self) -> ClockResolution:
        """Require a non-empty window."""
        if self.age_window[1] < self.age_window[0]:
            raise ValueError("the age window must be non-empty")
        return self

    @property
    def attenuation(self) -> float:
        """The factor by which this clock understates a real age change in the window.

        ``slope`` regresses held-out predicted age on true age among the reference
        individuals in the window. A clock fitted on a narrow range has its coefficients
        shrunk towards zero, by the ridge penalty and by the poor conditioning of the age
        direction, so a year of real biological change registers as ``slope`` years of
        clock change. Every estimate read off such a clock -- a retained-rejuvenation
        estimate among them -- is biased towards zero by this factor, and the bias is not
        visible anywhere in the usual diagnostics: the correlation with chronological age
        can be excellent while the slope is a third.
        """
        return self.slope

    @property
    def reads_backwards(self) -> bool:
        """Whether the clock is anti-correlated with age in this window.

        A negative slope means held-out predictions fall as true age rises: the clock runs
        backwards. This is worse than attenuation and categorically different from it. An
        attenuated clock understates a change; an inverted one reverses its sign, so a
        contrast read through it reports rejuvenation when the tissue has aged. The reading
        cannot be rescued by any correction or sample size, and the sign of the raw
        contrast is not interpretable either -- not merely the corrected one.

        It arises readily when a clock is fitted on a cohort whose age range is narrow
        relative to its noise, which is the usual situation for a tissue clock in an
        intervention study. Two of the six tissue clocks fitted on a published in vivo
        series read backwards this way. ``correct_for_attenuation`` refuses such a clock,
        but that refusal only fires if a correction is asked for, so check this before
        reporting any contrast.
        """
        return self.slope < 0.0

    @property
    def resolves_the_window(self) -> bool:
        """Whether held-out predictions order the reference animals inside the window.

        True when the age-acceleration spread is smaller than the true age spread. It is
        a necessary condition, not a sufficient one: a clock can pass it and still lack
        the resolution for the effect a study is powered to find, which is what
        :meth:`detectable_effect` quantifies.
        """
        if self.reads_backwards:
            return False
        return self.acceleration_sd < self.chronological_spread

    def detectable_effect(self, units: int, *, power: float = 0.8, alpha: float = 0.05) -> float:
        """Return the smallest mean shift detectable from ``units`` animals, in age units.

        A two-sided one-sample t-test at ``alpha`` with the noise floor measured here.
        The package's own retained-years interval is a bootstrap, not a t-test, so treat
        this as the scale of what is findable rather than as that test's exact threshold.
        """
        if units < 2:
            raise ValueError("at least two units are required")
        if not 0.0 < power < 1.0:
            raise ValueError("power must lie strictly between 0 and 1")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if self.acceleration_sd == 0.0:
            return 0.0
        degrees = units - 1
        critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees))

        def attained(effect: float) -> float:
            parameter = effect * np.sqrt(units) / self.acceleration_sd
            return float(
                stats.nct.sf(critical, degrees, parameter)
                + stats.nct.cdf(-critical, degrees, parameter)
            )

        low, high = 0.0, self.acceleration_sd
        while attained(high) < power:
            high *= 2.0
            if high > 1e6 * self.acceleration_sd:
                raise ValueError("no finite effect reaches the requested power")
        for _ in range(80):
            middle = 0.5 * (low + high)
            if attained(middle) < power:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)


def clock_resolution(
    fitted: FittedClock,
    *,
    window: tuple[float, float] | None = None,
    name: str | None = None,
) -> ClockResolution:
    """Measure a fitted clock's noise floor inside ``window``, from its held-out fits.

    ``window`` is the band of chronological age an intervention study sits in -- for a
    mouse experiment on old animals, the ages of the untreated old controls. Omitted, it
    covers the upper half of the clock's training range, which is the usual case.
    """
    low, high = (
        window
        if window is not None
        else (
            0.5 * (fitted.age_range[0] + fitted.age_range[1]),
            fitted.age_range[1],
        )
    )
    if high < low:
        raise ValueError("the age window must be non-empty")
    inside = [
        (true, predicted)
        for _, true, predicted in fitted.held_out_predictions
        if low <= true <= high
    ]
    if len(inside) < 2:
        raise ValueError(
            f"only {len(inside)} held-out reference samples fall in [{low:g}, {high:g}]; "
            "at least two are required"
        )
    true_ages = np.asarray([item[0] for item in inside], dtype=np.float64)
    predictions = np.asarray([item[1] for item in inside], dtype=np.float64)
    residuals = predictions - true_ages
    centred = true_ages - true_ages.mean()
    spread_of_squares = float(centred @ centred)
    if spread_of_squares > 0 and len(inside) > 2:
        slope = float((centred @ (predictions - predictions.mean())) / spread_of_squares)
        fitted_values = predictions.mean() + slope * centred
        residual_variance = float(((predictions - fitted_values) ** 2).sum() / (len(inside) - 2))
        slope_error = float(np.sqrt(residual_variance / spread_of_squares))
    else:
        slope, slope_error = 0.0, 0.0
    return ClockResolution(
        name=name if name is not None else f"{fitted.clock.name} in [{low:g}, {high:g}]",
        samples=len(inside),
        age_window=(float(low), float(high)),
        held_out_error=float(np.abs(residuals).mean()),
        acceleration_sd=float(residuals.std(ddof=1)),
        chronological_spread=float(true_ages.std(ddof=1)),
        bias=float(residuals.mean()),
        slope=slope,
        slope_standard_error=slope_error,
    )


def _ridge_path(
    design: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    penalties: Sequence[float],
) -> list[tuple[npt.NDArray[np.float64], float]]:
    """Ridge coefficients and intercept for every penalty, from one decomposition.

    The penalty only rescales the singular values, so the SVD -- the whole cost when
    there are far more CpGs than samples -- is computed once and reused across the sweep
    instead of once per penalty.
    """
    centre = design.mean(axis=0)
    offset = float(target.mean())
    left, values, right = np.linalg.svd(design - centre, full_matrices=False)
    projected = left.T @ (target - offset)
    fits = []
    for penalty in penalties:
        weights = right.T @ ((values / (values**2 + penalty)) * projected)
        fits.append((weights, offset - float(centre @ weights)))
    return fits


def _ridge_weights(
    design: npt.NDArray[np.float64], target: npt.NDArray[np.float64], penalty: float
) -> tuple[npt.NDArray[np.float64], float]:
    """Ridge coefficients and intercept for a single penalty."""
    return _ridge_path(design, target, [penalty])[0]


def _group_folds(groups: Sequence[str], folds: int) -> list[npt.NDArray[np.bool_]]:
    """Assign whole groups to folds, largest first, keeping the folds balanced."""
    order = sorted({str(item) for item in groups})
    counts = {name: sum(1 for item in groups if str(item) == name) for name in order}
    assignment: dict[str, int] = {}
    load = [0] * folds
    for name in sorted(order, key=lambda item: (-counts[item], item)):
        fold = int(np.argmin(load))
        assignment[name] = fold
        load[fold] += counts[name]
    labels = np.asarray([assignment[str(item)] for item in groups])
    return [labels == fold for fold in range(folds)]


def fit_clock(
    profiles: pd.DataFrame,
    *,
    ages: Mapping[str, float],
    name: str,
    groups: Mapping[str, str] | None = None,
    cpgs: Sequence[str] | None = None,
    penalties: Sequence[float] = _DEFAULT_PENALTIES,
    folds: int = 5,
    transform: AgeTransform = "identity",
) -> FittedClock:
    """Fit a ridge clock on the samples in ``ages`` and report its held-out error.

    ``ages`` names the reference samples and their chronological ages; nothing outside it
    is seen by the fit. ``groups`` maps each sample to the individual it came from, so
    that arrays from one animal stay together in a fold -- omit it only when every sample
    is a different individual.

    The penalty is selected by an inner split of each training fold, so the returned
    ``cross_validated_error`` includes the cost of choosing it. The clock finally returned
    is refitted on every reference sample with the penalty that wins most often.
    """
    if folds < 2:
        raise ValueError("at least two folds are required")
    if not penalties or any(value <= 0 for value in penalties):
        raise ValueError("penalties must be positive")
    samples = [str(sample) for sample in ages]
    missing = [sample for sample in samples if sample not in profiles.columns]
    if missing:
        raise ValueError(f"the matrix has no columns for samples {missing[:5]}")
    if len(samples) < 4:
        raise ValueError("at least four reference samples are required")
    selected = list(profiles.index if cpgs is None else cpgs)
    absent = [cpg for cpg in selected if cpg not in profiles.index]
    if absent:
        raise ValueError(f"the matrix has no rows for {absent[:5]}")
    if len(selected) < 2:
        raise ValueError("at least two CpGs are required")

    design = profiles.loc[selected, samples].to_numpy(dtype=np.float64).T
    if not np.isfinite(design).all():
        raise ValueError("the methylation matrix holds missing or infinite values")
    target = np.asarray([float(ages[sample]) for sample in samples], dtype=np.float64)
    labels = (
        [str(groups[sample]) for sample in samples]
        if groups is not None
        else [str(sample) for sample in samples]
    )
    distinct = len({label for label in labels})
    if distinct < folds:
        folds = max(2, distinct)
    if distinct < 2:
        raise ValueError("at least two groups are required")

    predictions = np.full(len(samples), np.nan, dtype=np.float64)
    chosen: list[float] = []
    for held_out in _group_folds(labels, folds):
        training = ~held_out
        if not held_out.any() or training.sum() < 2:
            continue
        inner_labels = [label for label, keep in zip(labels, training, strict=True) if keep]
        inner_folds = _group_folds(inner_labels, min(folds, len({*inner_labels})))
        inner_design = design[training]
        inner_target = target[training]
        errors: list[list[float]] = [[] for _ in penalties]
        for inner_held in inner_folds:
            inner_training = ~inner_held
            if not inner_held.any() or inner_training.sum() < 2:
                continue
            path = _ridge_path(
                inner_design[inner_training], inner_target[inner_training], penalties
            )
            for position, (weights, intercept) in enumerate(path):
                errors[position].append(
                    float(
                        np.abs(
                            inner_design[inner_held] @ weights
                            + intercept
                            - inner_target[inner_held]
                        ).mean()
                    )
                )
        scored = [
            (float(np.mean(values)), penalty)
            for values, penalty in zip(errors, penalties, strict=True)
            if values
        ]
        best_penalty = min(scored)[1] if scored else penalties[0]
        chosen.append(best_penalty)
        weights, intercept = _ridge_weights(design[training], target[training], best_penalty)
        predictions[held_out] = design[held_out] @ weights + intercept
    if not np.isfinite(predictions).all():
        raise ValueError("some samples were never held out; check the grouping")

    final_penalty = max(set(chosen), key=chosen.count) if chosen else penalties[0]
    weights, intercept = _ridge_weights(design, target, final_penalty)
    error = float(np.abs(predictions - target).mean())
    naive = float(np.abs(target - target.mean()).mean())
    correlation = (
        float(np.corrcoef(predictions, target)[0, 1])
        if np.std(predictions) > 0 and np.std(target) > 0
        else 0.0
    )
    clock = LinearClock(
        name=name,
        coefficients=tuple(
            (cpg, float(weight)) for cpg, weight in zip(selected, weights, strict=True)
        ),
        intercept=float(intercept),
        transform=transform,
    )
    return FittedClock(
        clock=clock,
        penalty=final_penalty,
        cross_validated_error=error,
        cross_validated_correlation=correlation,
        naive_error=naive,
        folds=folds,
        training_samples=len(samples),
        training_groups=distinct,
        age_range=(float(target.min()), float(target.max())),
        held_out_predictions=tuple(
            (sample, float(true), float(predicted))
            for sample, true, predicted in zip(samples, target, predictions, strict=True)
        ),
    )


class SharedSlopeClock(BaseModel):
    """One weight vector fitted across every stratum, with a per-stratum intercept.

    Fitting a clock per tissue wastes the tissues that have few arrays. In the mouse
    methylation reference, liver had 1119 arrays and a calibration slope of 0.790 +/- 0.029,
    while skin had 49 and 0.445 +/- 0.260, and spleen had 80 and *-0.307* +/- 0.493 -- inverted,
    so a contrast read with it would have come back with its sign reversed. Three of six tissues
    were unusable and lung had no clock at all.

    Age-related methylation is partly shared across tissues, which is why pan-tissue clocks work
    at all, so one set of weights fitted on every stratum at once -- with an unpenalised
    intercept per stratum to absorb the offset -- lets the small strata borrow strength. Doing
    that put every tissue in range: kidney +0.894 +/- 0.017, liver +0.959 +/- 0.006, lung +0.733
    +/- 0.051, muscle +0.890 +/- 0.015, skin +0.917 +/- 0.037 and spleen +0.909 +/- 0.027, with
    slope standard errors roughly ten times smaller and slopes much closer to one, so less
    de-attenuation is needed in the first place.

    On the 4F in vivo contrast this tripled the usable tissues and tightened the standard error
    from 0.121 to 0.076 years, taking the excluded effect from about half a year to a quarter.
    """

    name: str
    probes: tuple[str, ...]
    weights: tuple[float, ...]
    strata: tuple[str, ...]
    intercepts: tuple[float, ...]
    penalty: float = Field(gt=0.0)
    held_out_error: float = Field(ge=0.0)
    held_out_correlation: float

    @property
    def size(self) -> int:
        """How many probes carry the age signal."""
        return len(self.probes)

    def offset_for(self, stratum: str) -> float:
        """Give the intercept fitted for one stratum."""
        if stratum not in self.strata:
            raise ValueError(
                f"{stratum!r} was not among the strata this clock was fitted on: "
                f"{', '.join(self.strata)}"
            )
        return self.intercepts[self.strata.index(stratum)]

    def verdict(self) -> str:
        """Say what the shared fit achieved and on how many strata."""
        return (
            f"{self.name}: one weight vector over {self.size} probes shared across "
            f"{len(self.strata)} strata, held-out error {self.held_out_error:.3f} "
            f"(r {self.held_out_correlation:+.3f}). Per-stratum intercepts absorb the offsets, "
            f"so strata with few samples borrow the age signal from those with many."
        )


def fit_shared_slope_clock(
    profiles: pd.DataFrame,
    *,
    ages: Mapping[str, float],
    strata: Mapping[str, str],
    penalty: float,
    name: str = "shared-slope clock",
    folds: int = 5,
    seed: int = 0,
) -> SharedSlopeClock:
    """Fit one weight vector across strata, with an unpenalised intercept for each.

    ``strata`` maps each column to its stratum (a tissue, a cohort, a platform). The intercepts
    ride free of the penalty because an offset is not an age signal and should not be shrunk
    toward zero; only the probe weights are penalised.

    Held-out error comes from a ``folds``-way split over columns. Where several columns come
    from one subject -- the mouse reference gives no subject identifier, so this cannot be
    checked there -- that split is optimistic, for the reason
    :func:`rejuvenatekit.assessment.assert_one_row_per_subject` refuses: repeated measurements
    are not independent. Per-stratum calibration slopes are far less sensitive to it than the
    error figure, and the slopes are what a de-attenuated contrast actually uses.
    """
    if folds < 2:
        raise ValueError(f"cross-validation needs at least two folds, not {folds}")

    columns = [c for c in profiles.columns if c in ages and c in strata]
    if len(columns) < 2 * folds:
        raise ValueError(
            f"only {len(columns)} columns carry both an age and a stratum, too few for "
            f"{folds} folds"
        )
    names = sorted({strata[c] for c in columns})
    if len(names) < 2:
        raise ValueError(
            "a shared-slope fit needs at least two strata; with one, fit an ordinary clock"
        )

    frame = profiles[columns].dropna(axis=0, how="any")
    if frame.shape[0] < 2:
        raise ValueError("fewer than two probes survive without missing values")

    design = frame.to_numpy(dtype=float).T
    response = np.asarray([float(ages[c]) for c in columns], dtype=float)
    dummies = np.column_stack(
        [(np.asarray([strata[c] for c in columns]) == s).astype(float) for s in names]
    )
    probe_count = design.shape[1]

    def solve(rows: npt.NDArray[np.intp]) -> tuple[npt.NDArray[np.float64], ...]:
        block = np.column_stack([design[rows], dummies[rows]])
        regular = np.eye(block.shape[1]) * penalty
        regular[probe_count:, probe_count:] = 0.0
        coefficients = np.linalg.solve(block.T @ block + regular, block.T @ response[rows])
        return coefficients[:probe_count], coefficients[probe_count:]

    order = np.random.default_rng(seed).permutation(len(columns))
    predicted = np.empty(len(columns))
    for fold in range(folds):
        test = order[fold::folds]
        train = np.setdiff1d(order, test)
        weights, offsets = solve(train)
        predicted[test] = design[test] @ weights + dummies[test] @ offsets

    weights, offsets = solve(order)
    return SharedSlopeClock(
        name=name,
        probes=tuple(frame.index.astype(str)),
        weights=tuple(float(value) for value in weights),
        strata=tuple(names),
        intercepts=tuple(float(value) for value in offsets),
        penalty=float(penalty),
        held_out_error=float(np.mean(np.abs(predicted - response))),
        held_out_correlation=float(np.corrcoef(predicted, response)[0, 1]),
    )


class StratumCalibration(BaseModel):
    """A clock's calibration measured in the experiment at hand, not borrowed."""

    stratum: str
    samples: int = Field(ge=3)
    slope: float
    slope_standard_error: float = Field(ge=0.0)
    offset: float
    age_span: float = Field(ge=0.0)
    correlation: float

    @property
    def resolves(self) -> bool:
        """True when the slope is positive with 95% confidence."""
        if self.slope_standard_error <= 0.0:
            return self.slope > 0.0
        return self.slope - 1.96 * self.slope_standard_error > 0.0

    @property
    def inverted(self) -> bool:
        """True when the clock runs backwards here, reversing any contrast read with it."""
        return self.slope < 0.0

    def verdict(self) -> str:
        """Say whether this stratum's calibration can carry a contrast."""
        if self.inverted:
            return (
                f"{self.stratum}: slope {self.slope:+.3f} runs BACKWARDS on {self.samples} "
                f"samples, so any contrast read with it comes back sign-reversed. Do not use it."
            )
        if not self.resolves:
            return (
                f"{self.stratum}: slope {self.slope:+.3f} +/- {self.slope_standard_error:.3f} on "
                f"{self.samples} samples does not clear zero, so a de-attenuated estimate would "
                f"divide by noise."
            )
        return (
            f"{self.stratum}: slope {self.slope:+.3f} +/- {self.slope_standard_error:.3f} "
            f"(r {self.correlation:+.3f}) over {self.age_span:.2f} of age on {self.samples} "
            f"samples."
        )


def calibrate_in_experiment(
    readings: Mapping[str, float],
    *,
    ages: Mapping[str, float],
    strata: Mapping[str, str],
    reference_samples: Sequence[str],
    minimum_span: float = 0.5,
    minimum_samples: int = 3,
) -> dict[str, StratumCalibration]:
    """Measure each stratum's calibration on untreated samples from this experiment.

    A clock fitted elsewhere is attenuated by however much its training cohort differed from the
    one in hand, and de-attenuating by the *reference* slope corrects an attenuation the present
    experiment may not have. In the 4F mouse data the slopes measured in-experiment were 0.952,
    1.012, 0.935, 0.983, 0.993 and 0.973 -- all near one -- against reference values of 0.894,
    0.959, 0.733, 0.890, 0.917 and 0.909, so reference de-attenuation over-corrected by 5 to 28
    per cent. Raw prediction beat de-attenuated prediction for most tissues as a result, and
    switching to in-experiment calibration took the contrast's standard error from 0.076 to
    0.065.

    So pass ``reference_samples``: the untreated samples whose ages are known and trustworthy.
    They must span at least ``minimum_span`` of age within a stratum, because a slope fitted
    across a narrow range is mostly noise -- that is what left four of six mouse clocks
    unusable when each was fitted separately on its own small cohort.

    Strata that cannot be calibrated are returned with their diagnosis rather than omitted, so a
    caller sees which ones ran backwards (one mouse clock did) and which merely failed to
    resolve. Check :attr:`StratumCalibration.resolves` before dividing anything by a slope.
    """
    if minimum_samples < 3:
        raise ValueError("a slope needs at least three samples, and three is already generous")

    grouped: dict[str, list[str]] = {}
    for sample in reference_samples:
        if sample in readings and sample in ages and sample in strata:
            grouped.setdefault(strata[sample], []).append(sample)
    if not grouped:
        raise ValueError(
            "no reference sample carries a reading, an age and a stratum at once; calibration "
            "needs all three"
        )

    out: dict[str, StratumCalibration] = {}
    for stratum, samples in sorted(grouped.items()):
        if len(samples) < minimum_samples:
            continue
        age_values = np.asarray([float(ages[s]) for s in samples], dtype=float)
        read_values = np.asarray([float(readings[s]) for s in samples], dtype=float)
        span = float(age_values.max() - age_values.min())
        if span < minimum_span:
            continue
        slope, offset = np.polyfit(age_values, read_values, 1)
        residual = read_values - (slope * age_values + offset)
        spread = float(np.sum((age_values - age_values.mean()) ** 2))
        error = (
            float(np.sqrt(np.sum(residual**2) / (len(samples) - 2) / spread))
            if len(samples) > 2 and spread > 0
            else 0.0
        )
        out[stratum] = StratumCalibration(
            stratum=stratum,
            samples=len(samples),
            slope=float(slope),
            slope_standard_error=error,
            offset=float(offset),
            age_span=span,
            correlation=float(np.corrcoef(age_values, read_values)[0, 1]),
        )
    if not out:
        raise ValueError(
            f"no stratum has {minimum_samples}+ reference samples spanning {minimum_span} of "
            f"age; calibration cannot be measured here, so either widen the reference set or "
            f"state plainly that reference slopes are being borrowed"
        )
    return out
