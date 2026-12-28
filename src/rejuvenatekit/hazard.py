"""Cox proportional hazards for studies that prespecify a hazard ratio.

:mod:`rejuvenatekit.survival` argues for restricted mean survival time, and that argument
stands: a hazard ratio assumes the treatment's effect is proportional over the whole
lifespan, which late-acting and converging aging interventions violate, and it is reported
on a scale nobody can act on. But a protocol that prespecified a hazard ratio has to be
analysed as it was prespecified, and switching estimands after seeing the curves is worse
than using the weaker one.

So this module fits the model, and ships the check that decides whether its estimate means
anything:

- ties are handled by Efron's approximation by default, Breslow on request;
- the proportional-hazards assumption is tested from Schoenfeld residuals, per covariate
  and globally, and :func:`assert_proportional_hazards` refuses a fit that fails it;
- ``cluster`` gives a Lin-Wei robust sandwich over cages or litters, with the cluster count
  setting the degrees of freedom, because the hazard model has the same clustering problem
  as everything else in a cage-housed study.

Not supported, deliberately: stratified baselines, time-varying covariates, and
left-truncation. A design needing those is past what a small preclinical study can support
from one fit, and silently accepting the arguments without fitting them would be worse than
refusing.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

TieHandling = Literal["efron", "breslow"]
TimeTransform = Literal["rank", "identity", "log"]

__all__ = [
    "CoxCoefficient",
    "CoxModelFit",
    "ProportionalHazardsTest",
    "TieHandling",
    "TimeTransform",
    "assert_proportional_hazards",
    "fit_cox_model",
]


class CoxCoefficient(BaseModel):
    """One covariate's log hazard ratio, with the uncertainty the fit supports.

    ``standard_error`` is the model-based one, from the inverse observed information.
    ``robust_standard_error`` is the sandwich, present when ``cluster`` was given; the
    confidence interval and p-value use it whenever it is present, because a study whose
    animals share cages has no business reporting the model-based one.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    covariate: str = Field(min_length=1)
    coefficient: float
    standard_error: float = Field(gt=0)
    robust_standard_error: float | None = Field(default=None, gt=0)
    hazard_ratio: float = Field(gt=0)
    confidence_interval: tuple[float, float]
    confidence_level: float = Field(gt=0.5, lt=1)
    statistic: float
    p_value: float = Field(ge=0, le=1)
    degrees_of_freedom: float | None = Field(default=None, gt=0)

    @property
    def hazard_ratio_interval(self) -> tuple[float, float]:
        """The confidence interval on the hazard-ratio scale."""
        low, high = self.confidence_interval
        return float(np.exp(low)), float(np.exp(high))


class ProportionalHazardsTest(BaseModel):
    """Whether one covariate's effect drifts with time.

    Under proportional hazards the Schoenfeld residuals -- the difference between a dying
    animal's covariate and the risk set's weighted mean at that moment -- have mean zero
    at every event time. If the effect grows or fades, they trend. The statistic is the
    squared weighted sum of residuals against transformed time, divided by its null
    variance accumulated from the per-event information, which is a score-type test with
    one degree of freedom (Grambsch and Therneau 1994). It is not identical to R's
    ``cox.zph``, which uses the scaled residuals and the full covariance; its calibration
    and its power against a time-varying effect are measured in table 16 of
    ``paper/reproduce.py`` rather than assumed.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    covariate: str = Field(min_length=1)
    transform: TimeTransform
    correlation: float = Field(ge=-1, le=1)
    statistic: float = Field(ge=0)
    p_value: float = Field(ge=0, le=1)


class CoxModelFit(BaseModel):
    """A fitted Cox model with its assumption check attached.

    Read ``proportional_hazards`` before the coefficients. A hazard ratio from a fit that
    fails it is an average of an effect that changed, weighted by a risk set that also
    changed, and the number it reports belongs to no period of the study.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    subjects: int = Field(ge=2)
    events: int = Field(ge=1)
    ties: TieHandling
    iterations: int = Field(ge=1)
    log_likelihood: float
    null_log_likelihood: float
    coefficients: tuple[CoxCoefficient, ...] = Field(min_length=1)
    score_statistic: float = Field(ge=0)
    score_p_value: float = Field(ge=0, le=1)
    clusters: int | None = Field(default=None, ge=2)
    cluster_unit: str | None = None
    proportional_hazards: tuple[ProportionalHazardsTest, ...] = Field(min_length=1)
    global_proportional_hazards_p_value: float = Field(ge=0, le=1)

    @property
    def hazard_ratios(self) -> dict[str, float]:
        """Hazard ratio per covariate."""
        return {item.covariate: item.hazard_ratio for item in self.coefficients}


def _ordered_inputs(
    times: npt.ArrayLike, events: npt.ArrayLike, covariates: pd.DataFrame
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
    """Validate the inputs and return them sorted by time, earliest first."""
    time = np.asarray(times, dtype=np.float64)
    event = np.asarray(events)
    if time.ndim != 1:
        raise ValueError("times must be one-dimensional")
    if event.shape != time.shape:
        raise ValueError("events must match times")
    if len(covariates) != len(time):
        raise ValueError("covariates must have one row per subject")
    if covariates.shape[1] < 1:
        raise ValueError("at least one covariate is required")
    if not np.isfinite(time).all() or np.any(time <= 0):
        raise ValueError("times must be finite and positive")
    event = event.astype(bool)
    if not event.any():
        raise ValueError("a Cox model needs at least one event")
    matrix = covariates.to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("covariates must be finite")
    order = np.argsort(time, kind="stable")
    return time[order], event[order], matrix[order]


def _partial_likelihood(
    time: npt.NDArray[np.float64],
    event: npt.NDArray[np.bool_],
    matrix: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
    ties: TieHandling,
) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the log partial likelihood, its gradient and the observed information."""
    weights = np.exp(matrix @ beta)
    width = matrix.shape[1]
    value = 0.0
    gradient = np.zeros(width, dtype=np.float64)
    information = np.zeros((width, width), dtype=np.float64)
    for moment in np.unique(time[event]):
        at_risk = time >= moment
        dying = event & (time == moment)
        risk_weights = weights[at_risk]
        risk_rows = matrix[at_risk]
        sum0_risk = float(risk_weights.sum())
        sum1_risk = risk_rows.T @ risk_weights
        sum2_risk = risk_rows.T @ (risk_rows * risk_weights[:, np.newaxis])
        dying_rows = matrix[dying]
        dying_weights = weights[dying]
        sum0_dying = float(dying_weights.sum())
        sum1_dying = dying_rows.T @ dying_weights
        sum2_dying = dying_rows.T @ (dying_rows * dying_weights[:, np.newaxis])
        tied = int(dying.sum())
        value += float(dying_rows.sum(axis=0) @ beta)
        gradient += dying_rows.sum(axis=0)
        for position in range(tied):
            share = position / tied if ties == "efron" else 0.0
            sum0 = sum0_risk - share * sum0_dying
            sum1 = sum1_risk - share * sum1_dying
            sum2 = sum2_risk - share * sum2_dying
            if sum0 <= 0:
                raise ValueError("the risk set has no weight: covariates may be degenerate")
            mean = sum1 / sum0
            value -= float(np.log(sum0))
            gradient -= mean
            information += sum2 / sum0 - np.outer(mean, mean)
    return value, gradient, information


def _score_residuals(
    time: npt.NDArray[np.float64],
    event: npt.NDArray[np.bool_],
    matrix: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return one score residual row per subject, on the Breslow baseline.

    The residual is ``integral (x_i - xbar(t)) dM_i(t)``: what the subject contributed to
    the score. Summed over a cluster it is the cluster's contribution, which is what the
    Lin-Wei sandwich squares.
    """
    weights = np.exp(matrix @ beta)
    residuals = np.zeros_like(matrix)
    for moment in np.unique(time[event]):
        at_risk = time >= moment
        dying = event & (time == moment)
        risk_weights = weights[at_risk]
        sum0 = float(risk_weights.sum())
        mean = (matrix[at_risk].T @ risk_weights) / sum0
        deaths = float(dying.sum())
        residuals[dying] += matrix[dying] - mean
        increment = deaths / sum0
        residuals[at_risk] -= increment * weights[at_risk][:, np.newaxis] * (matrix[at_risk] - mean)
    return residuals


def _schoenfeld_tests(
    time: npt.NDArray[np.float64],
    event: npt.NDArray[np.bool_],
    matrix: npt.NDArray[np.float64],
    beta: npt.NDArray[np.float64],
    names: Sequence[str],
    transform: TimeTransform,
) -> tuple[tuple[ProportionalHazardsTest, ...], float]:
    """Test each covariate's Schoenfeld residuals for a trend against time."""
    moments = np.unique(time[event])
    residuals, variances, event_times = [], [], []
    weights = np.exp(matrix @ beta)
    for moment in moments:
        at_risk = time >= moment
        dying = event & (time == moment)
        risk_weights = weights[at_risk]
        sum0 = float(risk_weights.sum())
        rows = matrix[at_risk]
        mean = (rows.T @ risk_weights) / sum0
        second = (rows.T @ (rows * risk_weights[:, np.newaxis])) / sum0
        variance = np.diag(second - np.outer(mean, mean))
        for row in matrix[dying]:
            residuals.append(row - mean)
            variances.append(variance)
            event_times.append(float(moment))
    residual_matrix = np.asarray(residuals, dtype=np.float64)
    variance_matrix = np.asarray(variances, dtype=np.float64)
    times = np.asarray(event_times, dtype=np.float64)
    if transform == "rank":
        scale = np.argsort(np.argsort(times)).astype(np.float64) + 1
    elif transform == "log":
        scale = np.log(times)
    else:
        scale = times
    centered = scale - scale.mean()
    tests: list[ProportionalHazardsTest] = []
    statistics: list[float] = []
    for index, name in enumerate(names):
        column = residual_matrix[:, index]
        numerator = float(centered @ column)
        denominator = float((centered**2) @ variance_matrix[:, index])
        statistic = numerator**2 / denominator if denominator > 0 else 0.0
        spread = float(np.sqrt((centered**2).sum() * (column**2).sum()))
        correlation = float(centered @ column / spread) if spread > 0 else 0.0
        tests.append(
            ProportionalHazardsTest(
                covariate=name,
                transform=transform,
                correlation=max(min(correlation, 1.0), -1.0),
                statistic=statistic,
                p_value=float(chi2.sf(statistic, 1)),
            )
        )
        statistics.append(statistic)
    # The per-covariate statistics are not independent, so the global p-value is a
    # Bonferroni bound rather than a chi-square on their sum: it is an upper bound on the
    # smallest p-value, which is the direction that does not overstate agreement.
    global_p = min(1.0, min(item.p_value for item in tests) * len(tests))
    return tuple(tests), global_p


def fit_cox_model(
    times: npt.ArrayLike,
    events: npt.ArrayLike,
    covariates: pd.DataFrame,
    *,
    ties: TieHandling = "efron",
    cluster: Sequence[str] | None = None,
    cluster_unit: str = "cage",
    confidence_level: float = 0.95,
    proportional_hazards_transform: TimeTransform = "rank",
    tolerance: float = 1e-9,
    maximum_iterations: int = 50,
) -> CoxModelFit:
    """Fit a Cox proportional hazards model by Newton-Raphson on the partial likelihood.

    ``covariates`` is a frame with one row per subject, in the same order as ``times`` and
    ``events``; its column names name the coefficients. A treatment indicator is the usual
    single column. ``events`` is true for a death and false for a censored animal.

    Pass ``cluster``, one label per subject, where animals share a cage or a litter: the
    standard errors then come from the Lin-Wei sandwich over cluster score sums and the
    tests use ``clusters - 1`` degrees of freedom rather than a normal approximation.

    The fit always carries its own assumption check; see :class:`ProportionalHazardsTest`
    and :func:`assert_proportional_hazards`.
    """
    if not 0.5 < confidence_level < 1:
        raise ValueError("confidence_level must lie in (0.5, 1)")
    time, event, matrix = _ordered_inputs(times, events, covariates)
    names = [str(name) for name in covariates.columns]
    beta = np.zeros(matrix.shape[1], dtype=np.float64)
    null_value, null_gradient, null_information = _partial_likelihood(
        time, event, matrix, beta, ties
    )
    try:
        score_statistic = float(null_gradient @ np.linalg.solve(null_information, null_gradient))
    except np.linalg.LinAlgError as error:
        raise ValueError("the covariates are collinear at the null: no score test") from error

    value = null_value
    iterations = 0
    for attempt in range(1, maximum_iterations + 1):
        iterations = attempt
        value, gradient, information = _partial_likelihood(time, event, matrix, beta, ties)
        try:
            step = np.linalg.solve(information, gradient)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "the observed information is singular: a covariate may be collinear or "
                "perfectly separate the deaths"
            ) from error
        beta = beta + step
        if float(np.max(np.abs(step))) < tolerance:
            break
    else:
        raise ValueError(
            f"the partial likelihood did not converge in {maximum_iterations} iterations; "
            "a covariate may separate the deaths completely"
        )
    value, gradient, information = _partial_likelihood(time, event, matrix, beta, ties)
    covariance = np.linalg.inv(information)
    model_errors = np.sqrt(np.diag(covariance))

    robust_errors: npt.NDArray[np.float64] | None = None
    clusters: int | None = None
    degrees: float | None = None
    if cluster is not None:
        labels = [str(item) for item in cluster]
        if len(labels) != len(time):
            raise ValueError("cluster must have one label per subject")
        if any(not item.strip() for item in labels):
            raise ValueError("cluster labels cannot be blank")
        order = np.argsort(np.asarray(times, dtype=np.float64), kind="stable")
        ordered_labels = [labels[position] for position in order]
        unique = sorted(set(ordered_labels))
        if len(unique) < 2:
            raise ValueError(
                f"robust inference needs at least two {cluster_unit} clusters; the data carry "
                f"{len(unique)}"
            )
        residuals = _score_residuals(time, event, matrix, beta)
        index_of = {label: position for position, label in enumerate(unique)}
        sums = np.zeros((len(unique), matrix.shape[1]), dtype=np.float64)
        for position, label in enumerate(ordered_labels):
            sums[index_of[label]] += residuals[position]
        meat = sums.T @ sums
        robust = covariance @ meat @ covariance
        robust_errors = np.sqrt(np.maximum(np.diag(robust), 0.0))
        if np.any(robust_errors <= 0):
            raise ValueError("the robust sandwich is degenerate: a cluster may carry no events")
        clusters = len(unique)
        degrees = float(clusters - 1)

    coefficients: list[CoxCoefficient] = []
    for index, name in enumerate(names):
        reported_error = (
            float(robust_errors[index]) if robust_errors is not None else float(model_errors[index])
        )
        statistic = float(beta[index]) / reported_error
        if degrees is not None:
            quantile = float(student_t.ppf(0.5 + confidence_level / 2, df=degrees))
            p_value = float(2 * student_t.sf(abs(statistic), df=degrees))
        else:
            quantile = float(norm.ppf(0.5 + confidence_level / 2))
            p_value = float(2 * norm.sf(abs(statistic)))
        coefficients.append(
            CoxCoefficient(
                covariate=name,
                coefficient=float(beta[index]),
                standard_error=float(model_errors[index]),
                robust_standard_error=(
                    float(robust_errors[index]) if robust_errors is not None else None
                ),
                hazard_ratio=float(np.exp(beta[index])),
                confidence_interval=(
                    float(beta[index] - quantile * reported_error),
                    float(beta[index] + quantile * reported_error),
                ),
                confidence_level=confidence_level,
                statistic=statistic,
                p_value=p_value,
                degrees_of_freedom=degrees,
            )
        )
    tests, global_p = _schoenfeld_tests(
        time, event, matrix, beta, names, proportional_hazards_transform
    )
    return CoxModelFit(
        subjects=len(time),
        events=int(event.sum()),
        ties=ties,
        iterations=iterations,
        log_likelihood=value,
        null_log_likelihood=null_value,
        coefficients=tuple(coefficients),
        score_statistic=score_statistic,
        score_p_value=float(chi2.sf(score_statistic, matrix.shape[1])),
        clusters=clusters,
        cluster_unit=cluster_unit if clusters is not None else None,
        proportional_hazards=tests,
        global_proportional_hazards_p_value=global_p,
    )


def assert_proportional_hazards(fit: CoxModelFit, *, minimum_p_value: float = 0.05) -> None:
    """Raise when a covariate's effect drifts with time.

    Put this between the fit and the report. A hazard ratio that fails this test is an
    average over a changing effect and a changing risk set, so the honest options are a
    restricted mean survival comparison
    (:func:`rejuvenatekit.survival.compare_survival_to_control`), which assumes nothing
    about proportionality, or a hazard ratio reported separately over prespecified
    periods. Reporting one number and a caveat is not one of them.
    """
    if not 0 < minimum_p_value < 1:
        raise ValueError("minimum_p_value must lie in (0, 1)")
    failures = [item for item in fit.proportional_hazards if item.p_value < minimum_p_value]
    if failures:
        worst = min(failures, key=lambda item: item.p_value)
        raise ValueError(
            f"covariate {worst.covariate!r} violates proportional hazards "
            f"(p = {worst.p_value:.4g} against {minimum_p_value:g}, Schoenfeld residual "
            f"correlation {worst.correlation:+.3f} with {worst.transform} time): its hazard "
            "ratio averages an effect that changed over the study"
        )
