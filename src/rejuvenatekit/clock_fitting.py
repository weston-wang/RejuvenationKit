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
