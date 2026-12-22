"""Separate rejuvenation from dedifferentiation in partial-reprogramming experiments.

Partial reprogramming (OSK or OSKM delivered transiently) lowers methylation-clock
age, but a clock can fall for two different reasons. The cell may be genuinely
younger while remaining a fibroblast, or it may be moving toward pluripotency,
where every clock reads near zero by construction. Only the first is the goal;
the second is the dose-limiting hazard, because cells far enough along that path
do not come back and form teratomas. Published studies report the clock drop and
identity retention separately, so the field has no number for how much of a given
age reversal is attributable to loss of identity.

Any linear clock is a weight vector applied to methylation, so that question has
an exact algebraic answer. Let the clock have weights ``w`` on its CpGs and linear
predictor ``L(b) = w . b + intercept``, with age ``g(L)`` for a monotone ``g``.
Take a *dedifferentiation axis* ``u``, the direction from the parental cell type to
the fully reprogrammed state, measured on reference samples. For a
treated-minus-control contrast ``d`` the clock change splits exactly:

    w . d  =  s (w . u)  +  w . (d - s u),      s = (u . d) / (u . u),

where ``s`` is the fraction of the way to the reprogrammed state the contrast has
travelled. The first term is the clock change a cell ``s`` of the way to
pluripotency would show even with no rejuvenation at all. The second is
orthogonal to the axis: age reversal the axis cannot explain. Writing ``s`` and
``w . u`` separately also makes the clock's own exposure visible, since ``w . u`` is
the clock change of complete reprogramming and differs between clocks.

This is a projection, so it generalizes to an identity subspace of several
directions (proliferation and passage number, for instance) by least squares, and
it inherits the usual errors-in-variables caution: ``u`` is itself estimated, and
noise inflates ``u . u``, attenuating ``s`` toward zero. Given replicate samples the
inflation is estimable and is subtracted.

Validated on Gill et al. 2022 (GEO GSE165178/GSE165179), which this module's
documentation reanalyses: at day 15 of continuous reprogramming, 72% of a
46-year clock drop is attributable to the pluripotency axis, while in
maturation-phase transient reprogramming essentially none of a 10-year drop is.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import nct
from scipy.stats import t as student_t

__all__ = [
    "AxisAgreement",
    "BorrowedAxisBias",
    "CallableClock",
    "ClockExposure",
    "ClockFunction",
    "CompositionSubspaceFit",
    "ConfounderSensitivity",
    "ContrastPrecision",
    "ControlSubspaceFit",
    "DedifferentiationAxis",
    "DoseResponse",
    "IdentitySubspace",
    "InductionWindow",
    "LinearClock",
    "NoiseBudget",
    "ReprogrammingContrast",
    "RetainedRejuvenationReport",
    "SubspaceContrast",
    "SubspaceDirection",
    "VarianceComponents",
    "axis_agreement",
    "borrowed_axis_bias",
    "clock_exposure",
    "composition_subspace",
    "confounder_sensitivity",
    "contrast_precision",
    "contrasts_from_frame",
    "contrasts_from_frame_subspace",
    "control_subspace",
    "decompose_contrast",
    "decompose_contrast_counterfactual",
    "decompose_contrast_subspace",
    "decompose_contrasts_held_out_controls",
    "dedifferentiation_axis",
    "donors_needed_for_retained_rejuvenation",
    "dose_response",
    "identity_subspace",
    "recommend_induction_window",
    "retained_noise_budget",
    "retained_variance_components",
    "summarize_retained_rejuvenation",
    "summarize_subspace_contrasts",
]

AgeTransform = Literal["identity", "horvath_anti_log"]


def _anti_log_linear(
    values: npt.NDArray[np.float64], adult_age: float = 20.0
) -> npt.NDArray[np.float64]:
    """Horvath's inverse age transform: exponential below adult age, linear above."""
    return np.where(
        values < 0,
        (1 + adult_age) * np.exp(values) - 1,
        (1 + adult_age) * values + adult_age,
    )


class ClockFunction(Protocol):
    """Anything that can name its CpGs and predict an age for a profile frame."""

    @property
    def name(self) -> str:  # pragma: no cover - structural
        """A label for the clock."""
        ...

    @property
    def cpgs(self) -> tuple[str, ...]:  # pragma: no cover - structural
        """The CpGs the clock reads."""
        ...

    def predicted_age(self, profiles: pd.DataFrame) -> pd.Series:  # pragma: no cover
        """Predict one age per column of a CpG-by-sample frame."""
        ...


@dataclass(frozen=True)
class CallableClock:
    """Wrap any age predictor, linear or not, for counterfactual decomposition.

    A neural clock such as AltumAge has no weight vector, so the algebraic split does
    not apply to it. The counterfactual split does: the identity-attributable change
    is what the clock reads on the control profile moved along the identity directions
    by the contrast's own coordinates, and the rest of the observed change is retained.
    Only clock evaluations are needed, never gradients.

    ``predict`` receives a CpG-by-sample frame and returns one age per column.
    """

    name: str
    cpgs: tuple[str, ...]
    predict: Callable[[pd.DataFrame], pd.Series]

    def predicted_age(self, profiles: pd.DataFrame) -> pd.Series:
        """Predict ages, checking the shape of what the wrapped callable returns."""
        result = self.predict(profiles)
        if not isinstance(result, pd.Series):
            result = pd.Series(np.asarray(result, dtype=np.float64), index=profiles.columns)
        if list(result.index) != list(profiles.columns):
            raise ValueError(f"clock {self.name!r} returned ages for different samples")
        return result.astype(float)


class LinearClock(BaseModel):
    """A linear methylation clock: weights on CpGs, an intercept and a transform.

    Coefficients come from the published clock, for example through
    ``biolearn``'s model gallery. RejuvenateKit does not ship clock coefficients.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    coefficients: tuple[tuple[str, float], ...] = Field(min_length=2)
    intercept: float = 0.0
    transform: AgeTransform = "identity"

    @model_validator(mode="after")
    def validate_coefficients(self) -> LinearClock:
        """Require unique CpG identifiers and at least one nonzero weight."""
        names = [name for name, _ in self.coefficients]
        if len(names) != len(set(names)):
            raise ValueError("clock coefficients must name each CpG once")
        if not any(value != 0 for _, value in self.coefficients):
            raise ValueError("clock coefficients must not all be zero")
        return self

    @property
    def cpgs(self) -> tuple[str, ...]:
        """CpG identifiers in coefficient order."""
        return tuple(name for name, _ in self.coefficients)

    def weights(self, cpgs: Sequence[str]) -> npt.NDArray[np.float64]:
        """Return the weight vector restricted and ordered to ``cpgs``."""
        lookup = dict(self.coefficients)
        missing = [item for item in cpgs if item not in lookup]
        if missing:
            raise ValueError(f"clock {self.name!r} has no weight for {missing[0]!r}")
        return np.asarray([lookup[item] for item in cpgs], dtype=np.float64)

    def to_years(self, linear_predictor: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Map linear-predictor values to years."""
        values = np.asarray(linear_predictor, dtype=np.float64)
        if self.transform == "horvath_anti_log":
            return _anti_log_linear(values)
        return values

    def predicted_age(self, profiles: pd.DataFrame) -> pd.Series:
        """Predict age for every column of a CpG-by-sample methylation frame."""
        cpgs = _shared_cpgs(profiles.index, self.cpgs, "clock")
        weights = self.weights(cpgs)
        block = profiles.loc[list(cpgs)].to_numpy(dtype=np.float64)
        linear = block.T @ weights + self.intercept
        return pd.Series(self.to_years(linear), index=profiles.columns, dtype=float)


class DedifferentiationAxis(BaseModel):
    """Direction from a parental cell type to its fully reprogrammed state."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    cpgs: tuple[str, ...] = Field(min_length=2)
    direction: tuple[float, ...] = Field(min_length=2)
    squared_norm: float = Field(gt=0)
    raw_squared_norm: float = Field(gt=0)
    origin_samples: int = Field(ge=1)
    target_samples: int = Field(ge=1)
    noise_variance_removed: float = Field(ge=0)
    variance_per_cpg: tuple[float, ...] = ()

    @model_validator(mode="after")
    def validate_axis(self) -> DedifferentiationAxis:
        """Require one coordinate per CpG and a noise correction that holds up."""
        if len(self.direction) != len(self.cpgs):
            raise ValueError("axis direction must have one coordinate per CpG")
        if len(set(self.cpgs)) != len(self.cpgs):
            raise ValueError("axis CpGs must be unique")
        if self.squared_norm > self.raw_squared_norm + 1e-12:
            raise ValueError("noise-corrected squared norm cannot exceed the raw value")
        if self.variance_per_cpg and len(self.variance_per_cpg) != len(self.cpgs):
            raise ValueError("per-CpG variances must have one entry per CpG")
        return self

    @property
    def vector(self) -> npt.NDArray[np.float64]:
        """The axis as an array in CpG order."""
        return np.asarray(self.direction, dtype=np.float64)

    def restricted(self, cpgs: Sequence[str]) -> npt.NDArray[np.float64]:
        """Return the axis coordinates for ``cpgs``, in that order."""
        lookup = dict(zip(self.cpgs, self.direction, strict=True))
        missing = [item for item in cpgs if item not in lookup]
        if missing:
            raise ValueError(f"axis {self.name!r} does not cover {missing[0]!r}")
        return np.asarray([lookup[item] for item in cpgs], dtype=np.float64)


def _ordered_intersection(wanted: Sequence[str], offered: Sequence[str]) -> list[str]:
    """``wanted``'s members that ``offered`` also carries, in ``wanted``'s order.

    The membership set is built once rather than per item: at array scale the naive
    comprehension is quadratic and dominates a decomposition's whole running time.
    """
    available = frozenset(offered)
    return [item for item in wanted if item in available]


def _shared_cpgs(
    available: pd.Index,
    wanted: Sequence[str],
    role: str,
    *,
    minimum: int = 2,
) -> tuple[str, ...]:
    offered = set(available)
    present = [item for item in wanted if item in offered]
    if len(present) < minimum:
        raise ValueError(
            f"only {len(present)} {role} CpGs are present in the methylation frame; "
            f"at least {minimum} are required"
        )
    return tuple(present)


def _replicate_variance_per_cpg(
    profiles: pd.DataFrame,
    cpgs: Sequence[str],
    replicate_pairs: Sequence[tuple[str, str]],
) -> npt.NDArray[np.float64]:
    """Per-CpG sampling variance of one profile, from replicates of the same state."""
    if not replicate_pairs:
        return np.zeros(len(cpgs), dtype=np.float64)
    differences = []
    for first, second in replicate_pairs:
        for column in (first, second):
            if column not in profiles.columns:
                raise ValueError(f"replicate column {column!r} is not in the frame")
        differences.append(
            profiles.loc[list(cpgs), first].to_numpy(dtype=np.float64)
            - profiles.loc[list(cpgs), second].to_numpy(dtype=np.float64)
        )
    matrix = np.asarray(differences, dtype=np.float64)
    # Var(a - b) = 2 sigma^2 for independent replicates of the same state.
    return np.asarray((matrix**2).mean(axis=0) / 2, dtype=np.float64)


def _replicate_noise_variance(
    profiles: pd.DataFrame,
    cpgs: Sequence[str],
    replicate_pairs: Sequence[tuple[str, str]],
) -> float:
    """Estimate the summed per-CpG sampling variance of one profile from replicates."""
    return float(_replicate_variance_per_cpg(profiles, cpgs, replicate_pairs).sum())


def dedifferentiation_axis(
    profiles: pd.DataFrame,
    *,
    origin_columns: Sequence[str],
    target_columns: Sequence[str],
    cpgs: Sequence[str],
    name: str = "fibroblast to pluripotent",
    replicate_pairs: Sequence[tuple[str, str]] = (),
) -> DedifferentiationAxis:
    """Estimate the axis from parental (``origin``) and reprogrammed (``target``) samples.

    ``profiles`` is a CpG-by-sample methylation frame. ``cpgs`` restricts the axis to
    the space the clock acts on, normally the clock's own CpGs, because the
    decomposition is only exact within that space.

    ``replicate_pairs`` names pairs of columns that measure the same biological
    state. Their differences estimate the per-CpG sampling variance, and the
    expected noise contribution ``sum(sigma^2) (1/n_origin + 1/n_target)`` is
    subtracted from the squared axis length. Without it, axis progress is biased
    toward zero whenever the axis is short relative to assay noise.
    """
    if not origin_columns or not target_columns:
        raise ValueError("the axis needs at least one origin and one target sample")
    if set(origin_columns) & set(target_columns):
        raise ValueError("origin and target samples must be disjoint")
    selected = _shared_cpgs(profiles.index, cpgs, "axis")
    for column in (*origin_columns, *target_columns):
        if column not in profiles.columns:
            raise ValueError(f"sample {column!r} is not in the methylation frame")
    block = profiles.loc[list(selected)]
    origin = block[list(origin_columns)].to_numpy(dtype=np.float64).mean(axis=1)
    target = block[list(target_columns)].to_numpy(dtype=np.float64).mean(axis=1)
    direction = target - origin
    raw = float(direction @ direction)
    if raw <= 0:
        raise ValueError("origin and target profiles are identical; the axis is undefined")
    variance = _replicate_variance_per_cpg(profiles, selected, replicate_pairs)
    noise = float(variance.sum()) * (1 / len(origin_columns) + 1 / len(target_columns))
    corrected = raw - noise
    if corrected <= 0:
        raise ValueError(
            "the estimated axis is no longer than assay noise; use more origin or "
            "target samples, or a longer transition"
        )
    return DedifferentiationAxis(
        name=name,
        cpgs=selected,
        direction=tuple(float(value) for value in direction),
        squared_norm=corrected,
        raw_squared_norm=raw,
        origin_samples=len(origin_columns),
        target_samples=len(target_columns),
        noise_variance_removed=float(noise),
        variance_per_cpg=tuple(float(value) for value in variance) if replicate_pairs else (),
    )


class AxisAgreement(BaseModel):
    """How far a dedifferentiation axis measured elsewhere can stand in for your own.

    Measuring a fibroblast-to-iPSC axis costs reference arrays a programme may not want
    to spend, so the practical question is whether someone else's axis will do. Two
    numbers answer it. The cosine says how far the directions agree. The attenuation
    factor says what substituting one for the other does to the progress estimate: for a
    contrast that moves purely along the native axis ``u``, a substitute ``v`` reports

        s_v / s_u = cos(u, v) * |u| / |v|,

    so a borrowed axis generally *under*-reports progress. That is the dangerous
    direction for induction-window decisions, which is why the factor is reported
    separately from the cosine rather than left implied by it.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    native: str = Field(min_length=1)
    substitute: str = Field(min_length=1)
    shared_cpgs: int = Field(ge=2)
    cosine: float = Field(ge=-1, le=1)
    native_length: float = Field(gt=0)
    substitute_length: float = Field(gt=0)
    progress_attenuation: float
    clock_exposure_ratio: float | None = None


def axis_agreement(
    native: DedifferentiationAxis,
    substitute: DedifferentiationAxis,
    *,
    clock: LinearClock | None = None,
) -> AxisAgreement:
    """Compare two independently measured axes on the CpGs they share.

    ``native`` is the axis the contrasts actually move along, ``substitute`` the one that
    would be used in its place. Lengths are taken after the errors-in-variables
    correction when the axes carry one, since an uncorrected length inflates the
    denominator and flatters the substitute.

    Pass ``clock`` to compare what complete reprogramming would read on each axis. A
    ratio near 1 means the clock-exposure diagnostic is a property of the clock rather
    than of the dataset it was measured in, and can be quoted once per clock.
    """
    offered = set(substitute.cpgs)
    shared = [cpg for cpg in native.cpgs if cpg in offered]
    if len(shared) < 2:
        raise ValueError("the axes share fewer than two CpGs")
    first = native.restricted(shared)
    second = substitute.restricted(shared)
    native_length = float(np.linalg.norm(first))
    substitute_length = float(np.linalg.norm(second))
    if native_length <= 0 or substitute_length <= 0:
        raise ValueError("an axis restricted to the shared CpGs has zero length")
    cosine = float(first @ second / (native_length * substitute_length))
    ratio: float | None = None
    if clock is not None:
        weights = clock.weights(shared)
        exposure = float(weights @ first)
        if exposure == 0:
            raise ValueError("the clock has no exposure to the native axis")
        ratio = float(weights @ second / exposure)
    return AxisAgreement(
        native=native.name,
        substitute=substitute.name,
        shared_cpgs=len(shared),
        cosine=cosine,
        native_length=native_length,
        substitute_length=substitute_length,
        progress_attenuation=cosine * native_length / substitute_length,
        clock_exposure_ratio=ratio,
    )


class BorrowedAxisBias(BaseModel):
    """What a borrowed axis costs the attribution, and so the retained estimate.

    Borrowing an axis rescales the attributable term by
    ``progress_attenuation * clock_exposure_ratio``: the first factor shrinks the
    estimated progress, the second grows the clock change credited to each unit of it,
    and they partly cancel. For the two axes measured in independent labs here, 0.837
    and 1.119 multiply to 0.937, so the years attributed are considerably more robust
    than the progress -- which is why a borrowed axis can be fit for the retained
    estimate while being unfit for window decisions.

    Whatever the attribution loses, the retained term gains, so a scale below one means
    the retained rejuvenation is overstated.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    scale: float
    estimated_attributable_linear: float
    corrected_attributable_linear: float
    bias_linear: float
    bias_years: float | None = None


def borrowed_axis_bias(
    agreement: AxisAgreement,
    *,
    estimated_attributable_linear: float,
    clock: LinearClock | None = None,
    control_linear_predictor: float | None = None,
) -> BorrowedAxisBias:
    """Correct an attribution made with a borrowed axis, given its agreement.

    Exact for a contrast that moves purely along the native axis. A real contrast also
    has an off-axis part, which the borrowed axis reads as progress of its own:
    ``s_v = (s u^T v + v^T d_perp) / v^T v``. Where that leakage is small beside the
    axis term -- the regime in which any of this matters, since a contrast with almost
    no axis movement has almost nothing to attribute -- the scale holds. Checked against
    the independent time course, the predicted 0.937 matched observed ratios of 0.92 to
    0.95 once the contrast was axis-dominated, and failed badly (0.11) on the day-3
    contrast, which was almost entirely off-axis.

    Pass ``clock`` and ``control_linear_predictor`` to convert the bias into years at
    the control's operating point, which matters because a saturating transform
    compresses a large linear bias into a small one in years.
    """
    if agreement.progress_attenuation == 0:
        raise ValueError("the axes are orthogonal; no attribution can be corrected")
    if agreement.clock_exposure_ratio is None:
        raise ValueError("pass a clock to axis_agreement to obtain the exposure ratio")
    scale = agreement.progress_attenuation * agreement.clock_exposure_ratio
    if scale == 0:
        raise ValueError("the borrowed axis carries no clock exposure")
    corrected = estimated_attributable_linear / scale
    bias_linear = corrected - estimated_attributable_linear
    years: float | None = None
    if clock is not None and control_linear_predictor is not None:
        points = np.asarray(
            [
                control_linear_predictor + estimated_attributable_linear,
                control_linear_predictor + corrected,
            ],
            dtype=np.float64,
        )
        ages = _anti_log_linear(points) if clock.transform == "horvath_anti_log" else points
        years = float(ages[1] - ages[0])
    return BorrowedAxisBias(
        scale=scale,
        estimated_attributable_linear=estimated_attributable_linear,
        corrected_attributable_linear=corrected,
        bias_linear=bias_linear,
        bias_years=years,
    )


class ClockExposure(BaseModel):
    """How much a clock's weights align with the dedifferentiation axis."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    shared_cpgs: int = Field(ge=2)
    cosine: float = Field(ge=-1, le=1)
    full_transition_linear_change: float
    full_transition_years: float | None = None


def clock_exposure(
    clock: LinearClock,
    axis: DedifferentiationAxis,
    *,
    reference_profile: pd.Series | None = None,
) -> ClockExposure:
    """Report the clock change implied by complete reprogramming.

    ``full_transition_linear_change`` is ``w . u``: what the clock's linear predictor
    does when a cell travels the whole axis. With ``reference_profile``, a starting
    methylation profile, the change is also expressed in years at that point.
    A clock with a larger magnitude here converts a given amount of identity loss
    into a larger apparent age reversal.
    """
    shared = _shared_cpgs(pd.Index(axis.cpgs), clock.cpgs, "shared")
    weights = clock.weights(shared)
    direction = axis.restricted(shared)
    norm = float(np.sqrt((weights @ weights) * (direction @ direction)))
    change = float(weights @ direction)
    years: float | None = None
    if reference_profile is not None:
        start = float(
            reference_profile.loc[list(shared)].to_numpy(dtype=np.float64) @ weights
            + clock.intercept
        )
        years = float(clock.to_years(start + change) - clock.to_years(start))
    return ClockExposure(
        clock=clock.name,
        axis=axis.name,
        shared_cpgs=len(shared),
        cosine=float(np.clip(change / norm, -1.0, 1.0)) if norm > 0 else 0.0,
        full_transition_linear_change=change,
        full_transition_years=years,
    )


class ReprogrammingContrast(BaseModel):
    """One treated-minus-control contrast split into axis and retained parts."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    label: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    duration: float | None = None
    control_age: float
    treated_age: float
    total_years: float
    axis_progress: float
    dedifferentiation_years: float
    retained_years: float
    shared_cpgs: int = Field(ge=2)

    @model_validator(mode="after")
    def validate_decomposition(self) -> ReprogrammingContrast:
        """Require the two parts to add up to the total age change."""
        total = self.dedifferentiation_years + self.retained_years
        if not np.isclose(total, self.total_years, rtol=1e-9, atol=1e-9):
            raise ValueError("dedifferentiation and retained years must sum to the total")
        if not np.isclose(self.total_years, self.treated_age - self.control_age, atol=1e-9):
            raise ValueError("total years must equal treated age minus control age")
        return self


def decompose_contrast(
    clock: LinearClock,
    axis: DedifferentiationAxis,
    *,
    control: pd.Series,
    treated: pd.Series,
    label: str,
    unit: str,
    duration: float | None = None,
) -> ReprogrammingContrast:
    """Split one contrast's clock change into axis-attributable and retained years.

    ``control`` and ``treated`` are methylation profiles indexed by CpG; pair them
    within a donor and timepoint so that donor and batch differences cancel.

    Years are reported by evaluating the clock's transform at the control's own
    operating point: the axis-attributable change is
    ``g(L_control + s (w . u)) - g(L_control)``, and the retained change is the rest
    of the observed difference. For a nonlinear transform this attributes the
    curvature to the retained term, so prefer comparing contrasts whose controls
    sit at similar predicted ages.
    """
    shared = _shared_cpgs(
        control.index.intersection(treated.index),
        _ordered_intersection(clock.cpgs, axis.cpgs),
        "shared",
    )
    weights = clock.weights(shared)
    direction = axis.restricted(shared)
    control_values = control.loc[list(shared)].to_numpy(dtype=np.float64)
    treated_values = treated.loc[list(shared)].to_numpy(dtype=np.float64)
    difference = treated_values - control_values
    progress = float(direction @ difference / axis.squared_norm)
    control_linear = float(control_values @ weights + clock.intercept)
    treated_linear = float(treated_values @ weights + clock.intercept)
    control_age = float(clock.to_years(control_linear))
    treated_age = float(clock.to_years(treated_linear))
    axis_change = float(weights @ direction)
    dedifferentiation = float(clock.to_years(control_linear + progress * axis_change) - control_age)
    total = treated_age - control_age
    return ReprogrammingContrast(
        label=label,
        unit=unit,
        duration=duration,
        control_age=control_age,
        treated_age=treated_age,
        total_years=total,
        axis_progress=progress,
        dedifferentiation_years=dedifferentiation,
        retained_years=total - dedifferentiation,
        shared_cpgs=len(shared),
    )


class RetainedRejuvenationReport(BaseModel):
    """Donor-level summary of retained and axis-attributable age change."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: str = Field(min_length=1)
    axis: str = Field(min_length=1)
    units: tuple[str, ...] = Field(min_length=2)
    contrasts: tuple[ReprogrammingContrast, ...] = Field(min_length=2)
    confidence_level: float = Field(gt=0.5, lt=1)
    total_years_mean: float
    retained_years_mean: float
    retained_years_interval: tuple[float, float]
    retained_years_p_value: float = Field(gt=0, le=1)
    dedifferentiation_years_mean: float
    axis_progress_mean: float
    axis_progress_interval: tuple[float, float]
    share_attributable_to_axis: float | None = None
    degrees_of_freedom: int = Field(ge=1)

    def unit_frame(self) -> pd.DataFrame:
        """Per-unit means of the quantities the report averages."""
        frame = pd.DataFrame(
            [
                {
                    "unit": item.unit,
                    "total_years": item.total_years,
                    "axis_progress": item.axis_progress,
                    "dedifferentiation_years": item.dedifferentiation_years,
                    "retained_years": item.retained_years,
                }
                for item in self.contrasts
            ]
        )
        return frame.groupby("unit", as_index=False).mean(numeric_only=True)


def _one_sample_interval(
    values: npt.NDArray[np.float64], confidence_level: float
) -> tuple[float, float, float, int]:
    count = len(values)
    degrees_of_freedom = count - 1
    mean = float(values.mean())
    error = float(values.std(ddof=1) / np.sqrt(count))
    if error == 0:
        return mean, mean, 1.0, degrees_of_freedom
    critical = float(student_t.ppf(0.5 + confidence_level / 2, degrees_of_freedom))
    p_value = float(2 * student_t.sf(abs(mean / error), degrees_of_freedom))
    return (
        mean - critical * error,
        mean + critical * error,
        max(p_value, 1e-300),
        (degrees_of_freedom),
    )


def summarize_retained_rejuvenation(
    contrasts: Sequence[ReprogrammingContrast],
    *,
    clock: str,
    axis: str,
    confidence_level: float = 0.95,
) -> RetainedRejuvenationReport:
    """Average contrasts within each unit, then across units.

    Replicates and durations within a donor are not independent experiments, so
    they are averaged first and inference is carried out across donors with
    ``units - 1`` degrees of freedom. With the three donors typical of a
    reprogramming study the interval is wide; that is the honest width, and
    :func:`donors_needed_for_retained_rejuvenation` says what it would take to
    narrow it.
    """
    if len(contrasts) < 2:
        raise ValueError("at least two contrasts are required")
    frame = pd.DataFrame(
        [
            {
                "unit": item.unit,
                "total_years": item.total_years,
                "axis_progress": item.axis_progress,
                "dedifferentiation_years": item.dedifferentiation_years,
                "retained_years": item.retained_years,
            }
            for item in contrasts
        ]
    )
    by_unit = frame.groupby("unit", as_index=False).mean(numeric_only=True)
    if len(by_unit) < 2:
        raise ValueError(
            "contrasts span one unit only; inference needs at least two independent "
            "donors or cell lines"
        )
    retained = by_unit["retained_years"].to_numpy(dtype=np.float64)
    progress = by_unit["axis_progress"].to_numpy(dtype=np.float64)
    low, high, p_value, degrees_of_freedom = _one_sample_interval(retained, confidence_level)
    progress_low, progress_high, _, _ = _one_sample_interval(progress, confidence_level)
    total_mean = float(by_unit["total_years"].mean())
    dedifferentiation_mean = float(by_unit["dedifferentiation_years"].mean())
    share = dedifferentiation_mean / total_mean if total_mean != 0 else None
    return RetainedRejuvenationReport(
        clock=clock,
        axis=axis,
        units=tuple(by_unit["unit"].astype(str)),
        contrasts=tuple(contrasts),
        confidence_level=confidence_level,
        total_years_mean=total_mean,
        retained_years_mean=float(retained.mean()),
        retained_years_interval=(low, high),
        retained_years_p_value=p_value,
        dedifferentiation_years_mean=dedifferentiation_mean,
        axis_progress_mean=float(progress.mean()),
        axis_progress_interval=(progress_low, progress_high),
        share_attributable_to_axis=share,
        degrees_of_freedom=degrees_of_freedom,
    )


class InductionWindow(BaseModel):
    """Longest induction duration whose axis progress stays under a ceiling."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    maximum_axis_progress: float = Field(gt=0, lt=1)
    recommended_duration: float | None = None
    retained_years_at_recommended: float | None = None
    durations: tuple[float, ...] = Field(min_length=1)
    axis_progress_by_duration: tuple[float, ...] = Field(min_length=1)
    retained_years_by_duration: tuple[float, ...] = Field(min_length=1)
    first_exceeding_duration: float | None = None


def recommend_induction_window(
    contrasts: Sequence[ReprogrammingContrast],
    *,
    maximum_axis_progress: float = 0.1,
) -> InductionWindow:
    """Find the longest duration that stays within an identity-loss ceiling.

    Axis progress is monotone in induction time in practice, so the recommendation
    is the largest duration whose mean progress is at or below the ceiling. The
    whole curve is returned, because the gap between the last safe duration and
    the first exceeding one is where the transition happens and where the next
    experiment should sample.
    """
    if not 0 < maximum_axis_progress < 1:
        raise ValueError("maximum_axis_progress must lie in (0, 1)")
    timed = [(item, float(item.duration)) for item in contrasts if item.duration is not None]
    if not timed:
        raise ValueError("induction-window planning needs contrasts with durations")
    frame = pd.DataFrame(
        [
            {
                "duration": duration,
                "axis_progress": item.axis_progress,
                "retained_years": item.retained_years,
            }
            for item, duration in timed
        ]
    )
    curve = (
        frame.groupby("duration", as_index=False).mean(numeric_only=True).sort_values("duration")
    )
    safe = curve[curve["axis_progress"] <= maximum_axis_progress]
    exceeding = curve[curve["axis_progress"] > maximum_axis_progress]
    recommended = float(safe["duration"].iloc[-1]) if len(safe) else None
    retained = float(safe["retained_years"].iloc[-1]) if len(safe) else None
    return InductionWindow(
        maximum_axis_progress=maximum_axis_progress,
        recommended_duration=recommended,
        retained_years_at_recommended=retained,
        durations=tuple(curve["duration"].astype(float)),
        axis_progress_by_duration=tuple(curve["axis_progress"].astype(float)),
        retained_years_by_duration=tuple(curve["retained_years"].astype(float)),
        first_exceeding_duration=(float(exceeding["duration"].iloc[0]) if len(exceeding) else None),
    )


class SubspaceDirection(BaseModel):
    """One named direction of an identity subspace, with its sample weights."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    coordinates: tuple[float, ...] = Field(min_length=2)
    sample_weights: tuple[tuple[str, float], ...] = Field(min_length=2)

    @property
    def vector(self) -> npt.NDArray[np.float64]:
        """The direction as an array in subspace CpG order."""
        return np.asarray(self.coordinates, dtype=np.float64)


class IdentitySubspace(BaseModel):
    """Several confounding directions projected out together.

    One axis answers "is this cell becoming pluripotent?". Real cultures move for
    other reasons at the same time: days in culture, passage number, selection
    pressure, exposure to the delivery vector without reprogramming. Each is a
    direction in methylation space, and a change orthogonal to the pluripotency
    axis alone can still lie inside one of them.

    With directions as the columns of ``U``, the contrast's coordinates come from
    least squares, ``a = G^-1 U^T d`` with ``G = U^T U``, and the attributable clock
    change is ``w^T U a``. For one direction this reduces exactly to the single-axis
    projection. ``G`` is corrected for the sampling noise of the directions
    themselves, including the covariance induced where two directions share a
    reference sample.

    Directions that nearly coincide make the split between them arbitrary, so
    ``condition_number`` is reported and should be read before the per-direction
    attributions are. It is the condition number of the correlation matrix, so it
    measures angles between directions rather than the harmless scale difference
    between a long axis and a short one.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    cpgs: tuple[str, ...] = Field(min_length=2)
    directions: tuple[SubspaceDirection, ...] = Field(min_length=1)
    gram: tuple[tuple[float, ...], ...] = Field(min_length=1)
    raw_gram: tuple[tuple[float, ...], ...] = Field(min_length=1)
    condition_number: float = Field(ge=1)
    noise_variance_per_cpg: float = Field(ge=0)
    variance_per_cpg: tuple[float, ...] = ()

    @model_validator(mode="after")
    def validate_subspace(self) -> IdentitySubspace:
        """Require square Gram matrices sized to the directions and matching CpGs."""
        size = len(self.directions)
        for matrix, label in ((self.gram, "gram"), (self.raw_gram, "raw_gram")):
            if len(matrix) != size or any(len(row) != size for row in matrix):
                raise ValueError(f"{label} must be square with one row per direction")
        if len(set(self.cpgs)) != len(self.cpgs):
            raise ValueError("subspace CpGs must be unique")
        names = [item.name for item in self.directions]
        if len(set(names)) != len(names):
            raise ValueError("subspace directions must have unique names")
        for item in self.directions:
            if len(item.coordinates) != len(self.cpgs):
                raise ValueError("each direction needs one coordinate per CpG")
        if self.variance_per_cpg and len(self.variance_per_cpg) != len(self.cpgs):
            raise ValueError("per-CpG variances must have one entry per CpG")
        return self

    @property
    def direction_names(self) -> tuple[str, ...]:
        """Direction names in column order."""
        return tuple(item.name for item in self.directions)

    def matrix(self, cpgs: Sequence[str]) -> npt.NDArray[np.float64]:
        """Return the CpG-by-direction matrix restricted and ordered to ``cpgs``."""
        index = {cpg: position for position, cpg in enumerate(self.cpgs)}
        missing = [item for item in cpgs if item not in index]
        if missing:
            raise ValueError(f"subspace {self.name!r} does not cover {missing[0]!r}")
        rows = [index[item] for item in cpgs]
        return np.column_stack([item.vector[rows] for item in self.directions])


def identity_subspace(
    profiles: pd.DataFrame,
    *,
    directions: Sequence[Mapping[str, object]],
    cpgs: Sequence[str],
    name: str = "identity subspace",
    replicate_pairs: Sequence[tuple[str, str]] = (),
) -> IdentitySubspace:
    """Build a subspace from several named ``{name, origin, target}`` transitions.

    Each entry gives a direction's reference samples, for example the pluripotency
    axis from parental fibroblasts to iPSC, a vector-exposure direction from
    untreated controls to cells that received the protocol without reprogramming,
    and a culture-duration direction between early and late untreated controls.

    The estimated directions carry sampling noise. Writing each direction as a
    weighted sum of sample columns with weights ``C``, the noise contribution to the
    Gram matrix is ``sigma^2 (C^T C)``, which covers both the diagonal inflation and
    the covariance between directions that share a reference sample. It is estimated
    from ``replicate_pairs`` and subtracted.
    """
    if not directions:
        raise ValueError("at least one direction is required")
    selected = _shared_cpgs(profiles.index, cpgs, "subspace")
    block = profiles.loc[list(selected)]
    built: list[SubspaceDirection] = []
    weights_by_sample: list[dict[str, float]] = []
    for entry in directions:
        label = str(entry["name"])
        origin = [str(item) for item in cast(Sequence[object], entry["origin"])]
        target = [str(item) for item in cast(Sequence[object], entry["target"])]
        if not origin or not target:
            raise ValueError(f"direction {label!r} needs origin and target samples")
        if set(origin) & set(target):
            raise ValueError(f"direction {label!r} reuses a sample on both sides")
        for column in (*origin, *target):
            if column not in profiles.columns:
                raise ValueError(f"sample {column!r} is not in the methylation frame")
        weights: dict[str, float] = {}
        for column in target:
            weights[column] = weights.get(column, 0.0) + 1 / len(target)
        for column in origin:
            weights[column] = weights.get(column, 0.0) - 1 / len(origin)
        coordinates = block[target].to_numpy(dtype=np.float64).mean(axis=1) - block[
            origin
        ].to_numpy(dtype=np.float64).mean(axis=1)
        built.append(
            SubspaceDirection(
                name=label,
                coordinates=tuple(float(value) for value in coordinates),
                sample_weights=tuple(sorted(weights.items())),
            )
        )
        weights_by_sample.append(weights)
    return _assemble_subspace(
        profiles,
        built=built,
        weights_by_sample=weights_by_sample,
        selected=selected,
        name=name,
        replicate_pairs=replicate_pairs,
    )


def _assemble_subspace(
    profiles: pd.DataFrame,
    *,
    built: Sequence[SubspaceDirection],
    weights_by_sample: Sequence[Mapping[str, float]],
    selected: tuple[str, ...],
    name: str,
    replicate_pairs: Sequence[tuple[str, str]],
) -> IdentitySubspace:
    """Correct the Gram matrix for sampling noise and validate the subspace.

    Each direction is a weighted sum of sample columns with weights ``C``, so the
    noise contribution to the Gram matrix is ``sigma^2 (C^T C)``: diagonal inflation
    plus the covariance between directions that share a reference sample.
    """
    matrix = np.column_stack([item.vector for item in built])
    raw_gram = matrix.T @ matrix
    variance = _replicate_variance_per_cpg(profiles, selected, replicate_pairs)
    noise = float(variance.sum())
    samples = sorted({name for weights in weights_by_sample for name in weights})
    coefficients = np.asarray(
        [[weights.get(sample, 0.0) for sample in samples] for weights in weights_by_sample],
        dtype=np.float64,
    )
    gram = raw_gram - noise * (coefficients @ coefficients.T)
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues.min() <= 0:
        lengths = {
            item.name: float(gram[position, position]) for position, item in enumerate(built)
        }
        unusable = sorted(name for name, value in lengths.items() if value <= 0)
        detail = (
            f"shorter than assay noise: {unusable}"
            if unusable
            else "collinear once their sampling noise is accounted for"
        )
        raise ValueError(
            f"the noise-corrected Gram matrix is not positive definite; directions are {detail}"
        )
    # Condition the correlation matrix, not the Gram: a short direction beside a long
    # one is badly scaled, which is harmless, while a small angle between directions
    # is what makes their separation arbitrary.
    scale = np.sqrt(np.diag(gram))
    correlation = gram / np.outer(scale, scale)
    correlation_eigenvalues = np.linalg.eigvalsh(correlation)
    if correlation_eigenvalues.min() <= 0:
        raise ValueError("the noise-corrected directions are collinear")
    return IdentitySubspace(
        name=name,
        cpgs=selected,
        directions=tuple(built),
        gram=tuple(tuple(float(value) for value in row) for row in gram),
        raw_gram=tuple(tuple(float(value) for value in row) for row in raw_gram),
        condition_number=float(correlation_eigenvalues.max() / correlation_eigenvalues.min()),
        noise_variance_per_cpg=float(noise),
        variance_per_cpg=tuple(float(value) for value in variance) if replicate_pairs else (),
    )


class CompositionSubspaceFit(BaseModel):
    """Cell-type composition as an identity subspace, for tissue experiments.

    In culture the confounder is the cell becoming something else. In tissue it is the
    *sample* becoming something else: an intervention that shifts the proportions of the
    cell types in a biopsy moves every clock, with no cell having aged or rejuvenated.
    Reported clock reversals in vivo are routinely argued about on exactly this point.

    Under a linear mixture model a profile is ``b = sum_k p_k m_k`` over cell-type mean
    profiles ``m_k`` with proportions summing to one. Fixing one type as the baseline,
    the differences ``m_k - m_baseline`` span every movement a composition change can
    produce, so the ordinary subspace projection applies and the coordinates it returns
    *are* the estimated proportion changes, one per non-baseline type. That makes them
    checkable against biology: they should lie in ``[-1, 1]``, and the implied baseline
    change is minus their sum.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    subspace: IdentitySubspace
    baseline: str = Field(min_length=1)
    cell_types: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_fit(self) -> CompositionSubspaceFit:
        """Require one direction per non-baseline cell type."""
        if self.baseline in self.cell_types:
            raise ValueError("the baseline cell type must not also be a direction")
        if len(self.cell_types) != len(self.subspace.directions):
            raise ValueError("one direction is required per non-baseline cell type")
        return self

    def proportion_changes(self, contrast: SubspaceContrast) -> tuple[tuple[str, float], ...]:
        """Return the estimated proportion change of every cell type, baseline included.

        The baseline's change is minus the sum of the others, because proportions sum to
        one. A set of changes that leaves ``[-1, 1]``, or that implies a negative
        proportion, means the reference profiles do not describe these samples.
        """
        changes = dict(contrast.progress)
        ordered = [(name, float(changes[name])) for name in self.cell_types]
        return (*ordered, (self.baseline, -float(sum(value for _, value in ordered))))


def composition_subspace(
    profiles: pd.DataFrame,
    *,
    references: Mapping[str, Sequence[str]],
    cpgs: Sequence[str],
    baseline: str | None = None,
    name: str = "cell composition",
    replicate_pairs: Sequence[tuple[str, str]] = (),
) -> CompositionSubspaceFit:
    """Build composition directions from reference profiles of each cell type.

    ``references`` maps each cell type to the columns holding its purified reference
    samples. One type is held as the baseline -- the first key, or ``baseline`` if given
    -- and a direction is built from the baseline to each other type.

    The same errors-in-variables correction applies, since each direction is a weighted
    sum of reference samples, and the same refusal: a cell type whose profile is not
    further from the baseline than assay noise is not estimable and is named.
    """
    if len(references) < 2:
        raise ValueError("at least two cell types are required")
    names = list(references)
    chosen = names[0] if baseline is None else baseline
    if chosen not in references:
        raise ValueError(f"baseline {chosen!r} is not among the reference cell types")
    others = [item for item in names if item != chosen]
    directions = [
        {"name": item, "origin": list(references[chosen]), "target": list(references[item])}
        for item in others
    ]
    subspace = identity_subspace(
        profiles,
        directions=directions,
        cpgs=cpgs,
        name=name,
        replicate_pairs=replicate_pairs,
    )
    return CompositionSubspaceFit(subspace=subspace, baseline=chosen, cell_types=tuple(others))


class ControlSubspaceFit(BaseModel):
    """An identity subspace estimated from control samples, with its spectrum.

    ``squared_lengths`` and ``null_thresholds`` are reported for every component the
    controls can support, kept or not, so the order selection can be inspected rather
    than taken on trust.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    subspace: IdentitySubspace
    rank: int = Field(ge=1)
    degrees_of_freedom: int = Field(ge=1)
    squared_lengths: tuple[float, ...] = Field(min_length=1)
    null_thresholds: tuple[float, ...] = Field(min_length=1)
    null_quantile: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def validate_fit(self) -> ControlSubspaceFit:
        """Require one threshold per component and a rank the subspace matches."""
        if len(self.squared_lengths) != len(self.null_thresholds):
            raise ValueError("one null threshold is required per component")
        if self.rank != len(self.subspace.directions):
            raise ValueError("rank must match the number of retained directions")
        if self.rank > len(self.squared_lengths):
            raise ValueError("rank cannot exceed the number of components")
        return self


def _centering_matrix(
    columns: Sequence[str], group_labels: Mapping[str, str] | None
) -> tuple[npt.NDArray[np.float64], int]:
    """Return the centering operator on sample columns and its degrees of freedom."""
    count = len(columns)
    operator = np.eye(count, dtype=np.float64)
    if group_labels is None:
        operator -= np.full((count, count), 1 / count, dtype=np.float64)
        return operator, count - 1
    missing = [column for column in columns if column not in group_labels]
    if missing:
        raise ValueError(f"no group label for control sample {missing[0]!r}")
    labels = [group_labels[column] for column in columns]
    for label in set(labels):
        members = [position for position, item in enumerate(labels) if item == label]
        for row in members:
            for column in members:
                operator[row, column] -= 1 / len(members)
    return operator, count - len(set(labels))


def control_subspace(
    profiles: pd.DataFrame,
    *,
    control_columns: Sequence[str],
    cpgs: Sequence[str],
    replicate_pairs: Sequence[tuple[str, str]],
    name: str = "control subspace",
    group_labels: Mapping[str, str] | None = None,
    maximum_rank: int | None = None,
    null_draws: int = 200,
    null_quantile: float = 0.95,
    random_state: int = 0,
) -> ControlSubspaceFit:
    """Estimate the identity subspace from the control samples themselves.

    ``identity_subspace`` needs a reference transition for every confounder, which
    is the method's sharpest limit: a culture effect nobody thought to sample is
    still reported as retained rejuvenation. The controls, however, already contain
    the answer. Whatever direction untreated cells move along over the course of the
    experiment is, by construction, not something the treatment did. Projecting the
    clock orthogonal to the span of that movement removes it without anyone having
    to name it first. This is interference cancellation with the interference
    subspace estimated from signal-free snapshots, rather than from a template.

    The control matrix is centered (within ``group_labels`` when donors are the
    nuisance, so that donor identity is removed instead of being mistaken for a
    culture effect) and decomposed. Each component is a weighted sum of control
    samples, so the same noise correction applies exactly, and its squared length is
    scaled per degree of freedom to be the mean square movement of controls along it.

    Order selection is the whole difficulty: the leading components of a pure-noise
    matrix are not small. A parametric null is drawn instead of assumed — matrices of
    the same shape with the per-CpG replicate variances, centered the same way — and
    components are kept while they exceed the ``null_quantile`` of the corresponding
    null component. The first failure stops the search, since the spectrum is ordered.

    The result is conservative on purpose. If a real rejuvenation effect happens to
    lie along a direction the controls also move in, it is removed with the
    confounder, so the retained estimate is a lower bound.
    """
    if not control_columns:
        raise ValueError("at least two control samples are required")
    if not replicate_pairs:
        raise ValueError("replicate_pairs are required to calibrate the noise floor")
    if not 0 < null_quantile < 1:
        raise ValueError("null_quantile must lie strictly between 0 and 1")
    if null_draws < 1:
        raise ValueError("null_draws must be at least 1")
    columns = [str(column) for column in control_columns]
    if len(set(columns)) != len(columns):
        raise ValueError("control samples must be unique")
    for column in columns:
        if column not in profiles.columns:
            raise ValueError(f"sample {column!r} is not in the methylation frame")
    selected = _shared_cpgs(profiles.index, cpgs, "subspace")
    operator, degrees = _centering_matrix(columns, group_labels)
    if degrees < 1:
        raise ValueError("the control samples leave no degrees of freedom after centering")
    block = profiles.loc[list(selected), columns].to_numpy(dtype=np.float64)
    centered = block @ operator
    _, values, right = np.linalg.svd(centered, full_matrices=False)
    available = min(degrees, int(np.count_nonzero(values > 0)))
    if available < 1:
        raise ValueError("the control samples carry no variation")
    limit = available if maximum_rank is None else min(available, maximum_rank)
    if limit < 1:
        raise ValueError("maximum_rank must be at least 1")
    squared = (values[:available] ** 2) / degrees

    variance = _replicate_variance_per_cpg(profiles, selected, replicate_pairs)
    generator = np.random.default_rng(random_state)
    deviations = np.sqrt(variance)[:, None]
    draws = np.empty((null_draws, available), dtype=np.float64)
    for draw in range(null_draws):
        noise = generator.standard_normal((len(selected), len(columns))) * deviations
        spectrum = np.linalg.svd(noise @ operator, compute_uv=False)
        padded = np.zeros(available, dtype=np.float64)
        padded[: min(available, len(spectrum))] = spectrum[:available] ** 2 / degrees
        draws[draw] = padded
    thresholds = np.quantile(draws, null_quantile, axis=0)

    rank = 0
    while rank < limit and squared[rank] > thresholds[rank]:
        rank += 1
    if rank == 0:
        raise ValueError(
            "no control direction exceeds the assay noise floor; the controls move no "
            "further than replicate arrays of one sample do"
        )
    built: list[SubspaceDirection] = []
    weights_by_sample: list[Mapping[str, float]] = []
    scaling = float(np.sqrt(degrees))
    for component in range(rank):
        weights = (operator @ right[component]) / scaling
        coordinates = centered @ right[component] / scaling
        built.append(
            SubspaceDirection(
                name=f"control component {component + 1}",
                coordinates=tuple(float(value) for value in coordinates),
                sample_weights=tuple(
                    (column, float(weight)) for column, weight in zip(columns, weights, strict=True)
                ),
            )
        )
        weights_by_sample.append(dict(zip(columns, (float(w) for w in weights), strict=True)))
    subspace = _assemble_subspace(
        profiles,
        built=built,
        weights_by_sample=weights_by_sample,
        selected=selected,
        name=name,
        replicate_pairs=replicate_pairs,
    )
    return ControlSubspaceFit(
        subspace=subspace,
        rank=rank,
        degrees_of_freedom=degrees,
        squared_lengths=tuple(float(value) for value in squared),
        null_thresholds=tuple(float(value) for value in thresholds),
        null_quantile=null_quantile,
    )


def decompose_contrasts_held_out_controls(
    clock: ClockFunction,
    profiles: pd.DataFrame,
    pairs: Sequence[Mapping[str, object]],
    *,
    control_columns: Sequence[str],
    cpgs: Sequence[str] | None = None,
    replicate_pairs: Sequence[tuple[str, str]],
    group_labels: Mapping[str, str] | None = None,
    maximum_rank: int | None = None,
    null_draws: int = 200,
    null_quantile: float = 0.95,
    random_state: int = 0,
    counterfactual: bool = False,
) -> tuple[SubspaceContrast, ...]:
    """Decompose each contrast against a control subspace fitted without its control.

    ``control_subspace`` estimated from every control and then applied to contrasts
    built on those same controls is mildly circular: the leading component is chosen
    partly to fit the very control deviation it then removes, which narrows intervals
    for a reason that is not biology. Holding each contrast's control sample out of
    the fit removes that path entirely, at the cost of one subspace fit per contrast.

    Report this estimate rather than the in-sample one. The difference between them is
    itself the diagnostic: a large gap means the subspace was fitting its own controls.
    """
    selected = tuple(clock.cpgs) if cpgs is None else tuple(str(item) for item in cpgs)
    results: list[SubspaceContrast] = []
    for entry in pairs:
        control = str(entry["control"])
        remaining = [column for column in control_columns if column != control]
        if len(remaining) < 2:
            raise ValueError("holding out a control leaves too few control samples")
        fit = control_subspace(
            profiles,
            control_columns=remaining,
            cpgs=selected,
            replicate_pairs=replicate_pairs,
            name="control subspace (control held out)",
            group_labels=group_labels,
            maximum_rank=maximum_rank,
            null_draws=null_draws,
            null_quantile=null_quantile,
            random_state=random_state,
        )
        duration = entry.get("duration")
        arguments = {
            "control": profiles[control],
            "treated": profiles[str(entry["treated"])],
            "label": str(entry.get("label", entry["treated"])),
            "unit": str(entry["unit"]),
            "duration": None if duration is None else float(cast(float, duration)),
        }
        if counterfactual:
            results.append(
                decompose_contrast_counterfactual(clock, fit.subspace, **arguments)  # type: ignore[arg-type]
            )
        else:
            if not isinstance(clock, LinearClock):
                raise TypeError("the algebraic route needs a LinearClock; pass counterfactual=True")
            results.append(
                decompose_contrast_subspace(clock, fit.subspace, **arguments)  # type: ignore[arg-type]
            )
    return tuple(results)


class SubspaceContrast(BaseModel):
    """A contrast decomposed against several identity directions at once."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    label: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    duration: float | None = None
    control_age: float
    treated_age: float
    total_years: float
    progress: tuple[tuple[str, float], ...] = Field(min_length=1)
    attributable_years: tuple[tuple[str, float], ...] = Field(min_length=1)
    identity_years: float
    retained_years: float
    condition_number: float = Field(ge=1)
    shared_cpgs: int = Field(ge=2)
    clipped_values: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_subspace_decomposition(self) -> SubspaceContrast:
        """Require the identity and retained parts to add up to the total."""
        if not np.isclose(self.identity_years + self.retained_years, self.total_years, atol=1e-9):
            raise ValueError("identity and retained years must sum to the total")
        if tuple(name for name, _ in self.progress) != tuple(
            name for name, _ in self.attributable_years
        ):
            raise ValueError("progress and attribution must name the same directions")
        return self


def decompose_contrast_subspace(
    clock: LinearClock,
    subspace: IdentitySubspace,
    *,
    control: pd.Series,
    treated: pd.Series,
    label: str,
    unit: str,
    duration: float | None = None,
) -> SubspaceContrast:
    """Project a contrast onto every identity direction before reading the clock.

    ``progress`` gives each direction's coordinate, comparable to the single-axis
    ``axis_progress``. ``attributable_years`` splits the identity-attributable change
    between directions at the control's operating point; because the transform is
    nonlinear the per-direction years are evaluated sequentially and sum exactly to
    ``identity_years``. Read ``condition_number`` first: with nearly parallel
    directions the total is stable but its division between them is not.
    """
    shared = _shared_cpgs(
        control.index.intersection(treated.index),
        _ordered_intersection(clock.cpgs, subspace.cpgs),
        "shared",
    )
    weights = clock.weights(shared)
    matrix = subspace.matrix(shared)
    control_values = control.loc[list(shared)].to_numpy(dtype=np.float64)
    treated_values = treated.loc[list(shared)].to_numpy(dtype=np.float64)
    difference = treated_values - control_values
    gram = np.asarray(subspace.gram, dtype=np.float64)
    coordinates = np.linalg.solve(gram, matrix.T @ difference)
    control_linear = float(control_values @ weights + clock.intercept)
    control_age = float(clock.to_years(control_linear))
    treated_age = float(clock.to_years(treated_values @ weights + clock.intercept))
    running = control_linear
    attributions = []
    for position, name in enumerate(subspace.direction_names):
        step = float(coordinates[position] * (weights @ matrix[:, position]))
        before = float(clock.to_years(running))
        running += step
        attributions.append((name, float(clock.to_years(running) - before)))
    identity_years = float(clock.to_years(running) - control_age)
    total = treated_age - control_age
    return SubspaceContrast(
        label=label,
        unit=unit,
        duration=duration,
        control_age=control_age,
        treated_age=treated_age,
        total_years=total,
        progress=tuple(
            (name, float(coordinates[position]))
            for position, name in enumerate(subspace.direction_names)
        ),
        attributable_years=tuple(attributions),
        identity_years=identity_years,
        retained_years=total - identity_years,
        condition_number=subspace.condition_number,
        shared_cpgs=len(shared),
    )


def decompose_contrast_counterfactual(
    clock: ClockFunction,
    subspace: IdentitySubspace,
    *,
    control: pd.Series,
    treated: pd.Series,
    label: str,
    unit: str,
    duration: float | None = None,
    clip_to_unit_interval: bool = True,
) -> SubspaceContrast:
    """Decompose a contrast for any clock, including nonlinear and neural ones.

    The contrast's coordinates on the identity subspace are geometric and do not
    involve the clock. The identity-attributable change is then what the clock reads
    on a counterfactual profile: the control moved along the identity directions by
    exactly those coordinates. The retained change is the rest of the observed
    difference.

    For a linear clock this is algebraically identical to
    :func:`decompose_contrast_subspace`. For a nonlinear clock it is exact where the
    algebraic split would need a linearization, because the clock itself evaluates
    the counterfactual.

    Methylation fractions live in [0, 1], and a counterfactual profile can leave that
    range for CpGs near the bounds. With ``clip_to_unit_interval`` they are clipped and
    the fraction affected is reported, since a clock evaluated outside its training
    domain is not meaningful. Per-direction attributions are evaluated by adding the
    directions one at a time, so they sum exactly to ``identity_years``.
    """
    shared = _shared_cpgs(
        control.index.intersection(treated.index),
        _ordered_intersection(clock.cpgs, subspace.cpgs),
        "shared",
    )
    matrix = subspace.matrix(shared)
    control_values = control.loc[list(shared)].to_numpy(dtype=np.float64)
    treated_values = treated.loc[list(shared)].to_numpy(dtype=np.float64)
    difference = treated_values - control_values
    gram = np.asarray(subspace.gram, dtype=np.float64)
    coordinates = np.linalg.solve(gram, matrix.T @ difference)

    columns = {"control": control_values, "treated": treated_values}
    running = control_values.copy()
    names = subspace.direction_names
    for position, name in enumerate(names):
        running = running + coordinates[position] * matrix[:, position]
        columns[f"counterfactual::{name}"] = running.copy()
    frame = pd.DataFrame(columns, index=list(shared))
    if clip_to_unit_interval:
        outside = int((frame.to_numpy() < 0).sum() + (frame.to_numpy() > 1).sum())
        frame = frame.clip(lower=0.0, upper=1.0)
    else:
        outside = 0
    ages = clock.predicted_age(frame)
    control_age = float(ages["control"])
    treated_age = float(ages["treated"])
    attributions = []
    previous = control_age
    for name in names:
        current = float(ages[f"counterfactual::{name}"])
        attributions.append((name, current - previous))
        previous = current
    identity_years = previous - control_age
    total = treated_age - control_age
    return SubspaceContrast(
        label=label,
        unit=unit,
        duration=duration,
        control_age=control_age,
        treated_age=treated_age,
        total_years=total,
        progress=tuple((name, float(coordinates[position])) for position, name in enumerate(names)),
        attributable_years=tuple(attributions),
        identity_years=identity_years,
        retained_years=total - identity_years,
        condition_number=subspace.condition_number,
        shared_cpgs=len(shared),
        clipped_values=outside,
    )


class ConfounderSensitivity(BaseModel):
    """How a direction the subspace does not contain would split if it were present.

    The usual claim about this decomposition is that a confounder nobody measured is
    reported as retained. That holds only for a direction orthogonal to the measured
    ones. A confounder correlated with them is partly absorbed by the identity term, so
    it biases *both* halves: the identity term moves by its projection, and only the
    remainder reaches the retained term.

    ``retained_share`` is the fraction of the direction's clock effect that would reach
    the retained term, and ``retained_years_per_unit`` puts it in years at a reference
    operating point. Use it to answer a reviewer who asks what an unmeasured confounder
    could do: a direction worth ten years, two thirds absorbed by the axis, still puts
    three years into the number being reported.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    clock: str = Field(min_length=1)
    subspace: str = Field(min_length=1)
    shared_cpgs: int = Field(ge=2)
    linear_effect: float
    identity_share: float
    retained_share: float
    cosines: tuple[tuple[str, float], ...]
    identity_years_per_unit: float | None = None
    retained_years_per_unit: float | None = None

    @model_validator(mode="after")
    def validate_shares(self) -> ConfounderSensitivity:
        """Require the two shares to account for the whole effect."""
        if not np.isclose(self.identity_share + self.retained_share, 1.0, atol=1e-9):
            raise ValueError("the identity and retained shares must sum to one")
        return self

    @property
    def absorbed_by_the_subspace(self) -> bool:
        """Whether the subspace would hide most of this direction's effect."""
        return self.identity_share > 0.5


class DoseResponse(BaseModel):
    """Whether a retained effect grows with induction, and whether only where it worked.

    A treated-against-control mean difference cannot tell reprogramming apart from the
    protocol that delivers it -- transfection, selection, culture stress all land in the
    treated arm too. Induction *duration* can, because the protocol's burden is roughly
    constant across durations while reprogramming accumulates. If the effect is
    reprogramming, retained years grow with duration where reprogramming succeeded and not
    where it failed, which is an arm-by-duration interaction.

    Donor enters as a fixed effect, so the slope is estimated from within-donor variation
    across durations rather than from a handful of donor means. That is both better powered
    and a different question: a dose-response holds within a donor.

    ``interaction`` is the difference in slope between the arms, in units per unit of
    duration. A flat slope in both arms with a non-zero offset is the signature of the
    protocol rather than the intervention.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    contrasts: int = Field(ge=4)
    residual_degrees_of_freedom: int = Field(ge=1)
    residual_sd: float = Field(gt=0.0)
    treated_slope: float
    treated_slope_standard_error: float = Field(gt=0.0)
    treated_contrasts: int = Field(ge=2)
    comparator_slope: float | None = None
    comparator_slope_standard_error: float | None = None
    comparator_contrasts: int | None = None
    interaction: float | None = None
    interaction_standard_error: float | None = None
    offset: float | None = None
    offset_standard_error: float | None = None

    def _probability(self, estimate: float, error: float) -> float:
        return float(2.0 * student_t.sf(abs(estimate / error), self.residual_degrees_of_freedom))

    @property
    def treated_slope_p_value(self) -> float:
        """Two-sided p-value for the treated arm's slope being zero."""
        return self._probability(self.treated_slope, self.treated_slope_standard_error)

    @property
    def interaction_p_value(self) -> float | None:
        """Two-sided p-value for the two arms sharing one slope."""
        if self.interaction is None or self.interaction_standard_error is None:
            return None
        return self._probability(self.interaction, self.interaction_standard_error)

    @property
    def shows_a_dose_response(self) -> bool:
        """Whether the treated slope is resolved and points the way the effect does."""
        return (
            self.treated_slope_p_value < 0.05
            and abs(self.treated_slope) > self.treated_slope_standard_error
        )

    def samples_per_cell(
        self, slope: float, *, durations: Sequence[float], power: float = 0.8, alpha: float = 0.05
    ) -> int:
        """Return the samples per donor per duration needed to resolve ``slope``.

        Uses this study's own residual spread, so it answers the design question a null
        result raises: was the experiment capable of seeing a dose-response at all?
        """
        if slope == 0.0:
            raise ValueError("a slope of zero cannot be detected")
        values = np.asarray(durations, dtype=np.float64)
        if values.size < 3:
            raise ValueError("a dose-response needs at least three durations")
        spread = float(((values - values.mean()) ** 2).sum())
        if spread <= 0.0:
            raise ValueError("the durations must not all be equal")
        for count in range(1, 10001):
            error = self.residual_sd / np.sqrt(count * spread)
            degrees = count * values.size - values.size
            if degrees < 1:
                continue
            critical = float(student_t.ppf(1.0 - alpha / 2.0, degrees))
            noncentrality = abs(slope) / error
            attained = float(
                1.0
                - nct.cdf(critical, degrees, noncentrality)
                + nct.cdf(-critical, degrees, noncentrality)
            )
            if attained >= power:
                return count
        raise ValueError("no practical sample size reaches that power")


def dose_response(
    contrasts: Sequence[ReprogrammingContrast] | Sequence[SubspaceContrast],
    *,
    durations: Mapping[str, float],
    donors: Mapping[str, str],
    arms: Mapping[str, str] | None = None,
    treated_arm: str = "treated",
    name: str = "dose-response",
) -> DoseResponse:
    """Regress retained years on induction duration, within donor, by arm.

    ``durations``, ``donors`` and ``arms`` map each contrast's ``unit`` to its induction
    duration, its donor, and which arm it belongs to. With ``arms`` omitted every contrast
    is treated as the treated arm and only its slope is returned.

    The comparator arm should be samples that received the same protocol without the
    intervention taking hold -- cells that failed to reprogram, vector-only controls -- not
    untreated cells, which differ by the protocol as well as by the intervention.
    """
    if len(contrasts) < 4:
        raise ValueError("a dose-response needs at least four contrasts")
    units = [contrast.unit for contrast in contrasts]
    missing = sorted({unit for unit in units if unit not in durations or unit not in donors})
    if missing:
        raise ValueError(f"no duration or donor for {missing[:3]}")
    labels = [arms.get(unit, treated_arm) if arms else treated_arm for unit in units]
    if treated_arm not in labels:
        raise ValueError(f"no contrast belongs to the treated arm {treated_arm!r}")
    values = np.array([float(contrast.retained_years) for contrast in contrasts])
    day = np.array([float(durations[unit]) for unit in units])
    if float(((day - day.mean()) ** 2).sum()) <= 0.0:
        raise ValueError("the induction durations must not all be equal")
    centred = day - day.mean()
    treated = np.array([1.0 if label == treated_arm else 0.0 for label in labels], dtype=np.float64)
    blocks: list[npt.NDArray[np.float64]] = [np.ones(len(values), dtype=np.float64)]
    names = ["intercept"]
    for donor in sorted({donors[unit] for unit in units})[1:]:
        blocks.append(
            np.array([1.0 if donors[unit] == donor else 0.0 for unit in units], dtype=np.float64)
        )
        names.append(f"donor[{donor}]")
    two_arms = bool(arms) and len(set(labels)) > 1
    blocks.append(centred)
    names.append("duration")
    if two_arms:
        blocks += [treated, centred * treated]
        names += ["treated", "duration x treated"]
    matrix = np.column_stack(blocks)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, values, rcond=None)
    degrees = len(values) - rank
    if degrees < 1:
        raise ValueError("too few contrasts for the donors and arms given")
    residual = values - matrix @ coefficients
    variance = float((residual**2).sum()) / degrees
    if variance <= 0.0:
        raise ValueError("the contrasts are fitted exactly: nothing is left to test against")
    covariance = variance * np.linalg.pinv(matrix.T @ matrix)

    def term(label: str) -> tuple[float, float]:
        index = names.index(label)
        return float(coefficients[index]), float(np.sqrt(covariance[index, index]))

    duration_estimate, duration_error = term("duration")
    if two_arms:
        interaction, interaction_error = term("duration x treated")
        offset, offset_error = term("treated")
        treated_slope = duration_estimate + interaction
        # Variance of a sum of two coefficients, covariance included.
        first, second = names.index("duration"), names.index("duration x treated")
        treated_error = float(
            np.sqrt(
                covariance[first, first]
                + covariance[second, second]
                + 2.0 * covariance[first, second]
            )
        )
        return DoseResponse(
            name=name,
            contrasts=len(values),
            residual_degrees_of_freedom=degrees,
            residual_sd=float(np.sqrt(variance)),
            treated_slope=treated_slope,
            treated_slope_standard_error=treated_error,
            treated_contrasts=int(treated.sum()),
            comparator_slope=duration_estimate,
            comparator_slope_standard_error=duration_error,
            comparator_contrasts=int(len(values) - treated.sum()),
            interaction=interaction,
            interaction_standard_error=interaction_error,
            offset=offset,
            offset_standard_error=offset_error,
        )
    return DoseResponse(
        name=name,
        contrasts=len(values),
        residual_degrees_of_freedom=degrees,
        residual_sd=float(np.sqrt(variance)),
        treated_slope=duration_estimate,
        treated_slope_standard_error=duration_error,
        treated_contrasts=len(values),
    )


class VarianceComponents(BaseModel):
    r"""The residual spread of a set of contrasts, split into clock noise and biology.

    A residual spread decides an experiment's budget, but only once it is broken apart.
    A technical component -- the clock reading the same material twice and disagreeing --
    falls as :math:`1/\sqrt{r}` when ``r`` arrays are averaged. A biological component,
    well-to-well and donor-to-donor variation in the response itself, does not.

    Replicate pairs measure the technical part directly: in a pair that shares donor, arm
    and duration, everything biological is held fixed, so the difference between the two
    readings is twice the technical variance and nothing else.

    The trap this exists to expose is that averaging ``r`` arrays *costs* ``r`` arrays. The
    :math:`1/\sqrt{r}` gain in spread is exactly cancelled by the r-fold price, so
    replication does not reduce the arrays a design needs -- ``arrays_per_donor`` shows it
    flat or rising. Per-array precision does, and quadratically, because the requirement
    scales with the square of the spread. Halving a clock's noise is worth four times as
    many arrays; no amount of replication is worth any.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    pairs: int = Field(ge=2)
    total_sd: float = Field(gt=0.0)
    technical_sd: float = Field(ge=0.0)

    @property
    def biological_sd(self) -> float:
        """What is left once clock noise is removed, floored at zero."""
        return float(np.sqrt(max(self.total_sd**2 - self.technical_sd**2, 0.0)))

    @property
    def technical_share(self) -> float:
        """The fraction of the residual variance the clock itself contributes."""
        return float(min(self.technical_sd**2 / self.total_sd**2, 1.0))

    @property
    def dominated_by_clock_noise(self) -> bool:
        """Whether the clock, not the biology, is what limits this design."""
        return self.technical_share >= 0.5

    def effective_sd(self, replicates: int = 1) -> float:
        """Return the spread of a mean of ``replicates`` arrays of one material."""
        if replicates < 1:
            raise ValueError("replicates must be at least one")
        return float(np.sqrt(self.biological_sd**2 + self.technical_sd**2 / replicates))

    def arrays_per_donor(
        self,
        slope: float,
        *,
        durations: Sequence[float],
        replicates: int = 1,
        power: float = 0.8,
        alpha: float = 0.05,
    ) -> int:
        """Total arrays one donor must contribute to resolve ``slope`` per unit duration.

        This counts arrays, not samples, so it charges replication its real price. Compare
        it across ``replicates`` to see that the price cancels the benefit, and across
        clocks of different precision to see that precision does not.
        """
        if slope == 0.0:
            raise ValueError("a slope of zero cannot be detected")
        values = np.asarray(durations, dtype=np.float64)
        if values.size < 3:
            raise ValueError("a dose-response needs at least three durations")
        spread = float(((values - values.mean()) ** 2).sum())
        if spread <= 0.0:
            raise ValueError("the durations must not all be equal")
        deviation = self.effective_sd(replicates)
        if deviation <= 0.0:
            raise ValueError("there is no residual spread left to power against")
        for count in range(1, 100001):
            degrees = count * values.size - values.size
            if degrees < 1:
                continue
            error = deviation / np.sqrt(count * spread)
            critical = float(student_t.ppf(1.0 - alpha / 2.0, degrees))
            noncentrality = abs(slope) / error
            attained = float(
                1.0
                - nct.cdf(critical, degrees, noncentrality)
                + nct.cdf(-critical, degrees, noncentrality)
            )
            if attained >= power:
                return int(count * replicates * values.size)
        raise ValueError("no practical number of arrays reaches that power")


def retained_variance_components(
    contrasts: Sequence[ReprogrammingContrast] | Sequence[SubspaceContrast],
    *,
    replicate_pairs: Sequence[tuple[str, str]],
    total_sd: float,
    name: str = "residual spread",
) -> VarianceComponents:
    """Split a residual spread into clock noise and biology using replicate pairs.

    ``replicate_pairs`` names pairs of contrast ``unit`` values that share donor, arm and
    induction duration and differ only in which run measured them. ``total_sd`` is the
    residual spread the design's own model reports -- :attr:`DoseResponse.residual_sd`, for
    instance -- so that the two numbers refer to the same quantity.
    """
    if len(replicate_pairs) < 2:
        raise ValueError("at least two replicate pairs are required")
    if total_sd <= 0.0:
        raise ValueError("the total spread must be positive")
    retained = {contrast.unit: float(contrast.retained_years) for contrast in contrasts}
    differences = []
    for first, second in replicate_pairs:
        if first not in retained or second not in retained:
            raise ValueError(f"no contrast for the replicate pair ({first!r}, {second!r})")
        if first == second:
            raise ValueError("a replicate pair must name two different contrasts")
        differences.append(retained[first] - retained[second])
    values = np.asarray(differences, dtype=np.float64)
    technical = float(np.sqrt(float((values**2).sum()) / (2.0 * values.size)))
    return VarianceComponents(
        name=name, pairs=values.size, total_sd=float(total_sd), technical_sd=technical
    )


class ContrastPrecision(BaseModel):
    r"""How well a clock measures a contrast, as opposed to how well it predicts age.

    These are different objectives and the field selects on the wrong one. A clock's
    error against chronological age rewards a tight fit in a reference cohort. What an
    intervention study needs is the noise of a *contrast* once it has been put on a years
    scale, which is the per-array technical spread divided by the clock's slope against
    true age -- both scale together, so neither alone is comparable across clocks.

    The per-array noise of a linear clock goes as :math:`\lVert w \rVert \sigma` while
    its signal goes as :math:`w^\top d`, so spreading the same age sensitivity over more
    probes improves the ratio. A clock with a worse age error can therefore be a markedly
    better instrument, and on real fibroblast replicates one is: Horvath's multi-tissue
    clock predicts age better than a wide ridge clock and measures contrasts 2.7 times
    worse.

    ``precision`` is in years and is directly comparable between clocks: it is the standard
    deviation of a single contrast's retained estimate after attenuation correction.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str
    clock: str = Field(min_length=1)
    probes: int = Field(ge=1)
    pairs: int = Field(ge=2)
    technical_sd: float = Field(gt=0.0)
    slope: float

    @model_validator(mode="after")
    def validate_slope(self) -> ContrastPrecision:
        """Reject a clock with no age sensitivity, which cannot measure anything."""
        if self.slope == 0.0:
            raise ValueError("a clock with zero slope against age measures nothing")
        return self

    @property
    def precision(self) -> float:
        """The spread of one contrast in corrected years: the figure to compare."""
        return float(self.technical_sd / abs(self.slope))

    def arrays_relative_to(self, other: ContrastPrecision) -> float:
        """How many arrays this clock needs for every one ``other`` needs.

        The requirement scales with the square of the precision, so a clock twice as
        precise needs a quarter of the arrays. Below one, this clock is the cheaper
        instrument.
        """
        return float((self.precision / other.precision) ** 2)


def contrast_precision(
    contrasts: Sequence[ReprogrammingContrast] | Sequence[SubspaceContrast],
    *,
    replicate_pairs: Sequence[tuple[str, str]],
    slope: float,
    probes: int,
    clock: str,
    name: str = "contrast precision",
) -> ContrastPrecision:
    """Measure a clock as an instrument for contrasts rather than as an age predictor.

    ``replicate_pairs`` names contrast ``unit`` values measuring the same material twice,
    so their disagreement is the clock's own noise. ``slope`` is the clock's slope against
    true age, from :func:`clock_resolution` or :func:`clock_gain`, measured on a reference
    cohort over the clock's own probe set -- a slope read from a subset of its probes
    describes a different clock and makes the comparison meaningless.
    """
    components = retained_variance_components(
        contrasts,
        replicate_pairs=replicate_pairs,
        # Only the technical half is wanted here, so the total is set to match it; the
        # biological half plays no part in an instrument's precision.
        total_sd=max(
            float(
                np.sqrt(
                    sum(
                        (
                            float(
                                {c.unit: c.retained_years for c in contrasts}[first]
                                - {c.unit: c.retained_years for c in contrasts}[second]
                            )
                            ** 2
                        )
                        for first, second in replicate_pairs
                    )
                    / (2.0 * len(replicate_pairs))
                )
            ),
            1e-12,
        ),
        name=name,
    )
    return ContrastPrecision(
        name=name,
        clock=clock,
        probes=probes,
        pairs=components.pairs,
        technical_sd=components.technical_sd,
        slope=float(slope),
    )


def confounder_sensitivity(
    clock: LinearClock,
    subspace: IdentitySubspace,
    direction: pd.Series,
    *,
    name: str = "candidate confounder",
    reference_profile: pd.Series | None = None,
) -> ConfounderSensitivity:
    """Split a candidate confounder's clock effect the way a contrast would be split.

    ``direction`` is one unit of the confounder, as a CpG-indexed series -- the
    difference between two states, on the same scale as the profiles. Supply
    ``reference_profile`` to get the split in years as well as on the linear scale; the
    transform is nonlinear, so years depend on where the clock is reading.

    Nothing about the treated samples enters this: it is a property of the clock, the
    subspace and the direction, so it can be computed before an experiment runs.
    """
    shared = _shared_cpgs(
        direction.index, _ordered_intersection(clock.cpgs, subspace.cpgs), "shared"
    )
    weights = clock.weights(shared)
    matrix = subspace.matrix(shared)
    vector = direction.loc[list(shared)].to_numpy(dtype=np.float64)
    gram = np.asarray(subspace.gram, dtype=np.float64)
    coordinates = np.linalg.solve(gram, matrix.T @ vector)
    projected = matrix @ coordinates
    total = float(vector @ weights)
    if total == 0.0:
        raise ValueError(
            f"the direction has no effect on {clock.name!r}: there is nothing to split"
        )
    identity = float(projected @ weights)
    identity_share = identity / total
    cosines = tuple(
        (
            name_of_direction,
            float(column @ vector / np.sqrt(float(column @ column) * float(vector @ vector))),
        )
        for name_of_direction, column in zip(subspace.direction_names, matrix.T, strict=True)
    )
    identity_years: float | None = None
    retained_years: float | None = None
    if reference_profile is not None:
        base = reference_profile.loc[list(shared)].to_numpy(dtype=np.float64)
        start = float(base @ weights) + clock.intercept
        at_identity = float(clock.to_years(start + identity))
        at_total = float(clock.to_years(start + total))
        baseline = float(clock.to_years(start))
        identity_years = at_identity - baseline
        retained_years = at_total - at_identity
    return ConfounderSensitivity(
        name=name,
        clock=clock.name,
        subspace=subspace.name,
        shared_cpgs=len(shared),
        linear_effect=total,
        identity_share=identity_share,
        retained_share=1.0 - identity_share,
        cosines=cosines,
        identity_years_per_unit=identity_years,
        retained_years_per_unit=retained_years,
    )


def summarize_subspace_contrasts(
    contrasts: Sequence[SubspaceContrast],
    *,
    clock: str,
    subspace: str,
    confidence_level: float = 0.95,
) -> RetainedRejuvenationReport:
    """Average subspace contrasts within unit, then across units, as for one axis.

    The report's ``axis_progress`` fields describe the whole identity subspace:
    the mean is the fraction of the subspace-attributable clock change relative to
    complete movement along the first direction, so read ``unit_frame`` and the
    per-direction attributions on the contrasts for the detail.
    """
    if len(contrasts) < 2:
        raise ValueError("at least two contrasts are required")
    equivalent = [
        ReprogrammingContrast(
            label=item.label,
            unit=item.unit,
            duration=item.duration,
            control_age=item.control_age,
            treated_age=item.treated_age,
            total_years=item.total_years,
            axis_progress=dict(item.progress)[item.progress[0][0]],
            dedifferentiation_years=item.identity_years,
            retained_years=item.retained_years,
            shared_cpgs=item.shared_cpgs,
        )
        for item in contrasts
    ]
    return summarize_retained_rejuvenation(
        equivalent, clock=clock, axis=subspace, confidence_level=confidence_level
    )


class NoiseBudget(BaseModel):
    """How much of a study's scatter is assay noise rather than biology."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    units: int = Field(ge=2)
    observed_standard_deviation: float = Field(ge=0)
    technical_standard_deviation: float = Field(ge=0)
    biological_standard_deviation: float = Field(ge=0)
    technical_share_of_variance: float = Field(ge=0, le=1)
    donors_for_target: int | None = None
    replicate_arrays_for_target: int | None = None


def retained_noise_budget(
    clock: LinearClock,
    subspace: IdentitySubspace,
    contrasts: Sequence[SubspaceContrast] | Sequence[ReprogrammingContrast],
    *,
    replicates_per_profile: int = 1,
    target_retained_years: float | None = None,
    alpha: float = 0.05,
    target_power: float = 0.8,
) -> NoiseBudget:
    r"""Split the scatter of retained-years estimates into assay noise and biology.

    The retained estimate is \(w_\perp^\top d\) with
    \(w_\perp = w - U G^{-1} U^\top w\), so with per-CpG sampling variance
    \(\sigma_j^2\) and two independent profiles per contrast its technical variance is
    \(2 \sum_j w_{\perp,j}^2 \sigma_j^2 / r\) for ``r`` replicate arrays per profile,
    converted to years at the mean control's operating point. Subtracting that from the
    observed between-unit variance leaves the biological part.

    The distinction decides the next experiment. Scatter that is mostly technical is cut
    by averaging more arrays per profile, which is cheap; scatter that is mostly
    biological is cut only by more donors. With ``target_retained_years`` both counts are
    reported: donors needed at the current array count, and arrays per profile needed to
    bring the technical floor low enough for the donors already in hand.
    ``replicate_arrays_for_target`` is ``None`` when no number of arrays would do, because
    the biological scatter alone already exceeds what the current unit count can detect.
    """
    if not subspace.variance_per_cpg:
        raise ValueError("the subspace carries no per-CpG variances; build it with replicate_pairs")
    if replicates_per_profile < 1:
        raise ValueError("replicates_per_profile must be at least 1")
    if len(contrasts) < 2:
        raise ValueError("at least two contrasts are required")
    shared = _shared_cpgs(pd.Index(subspace.cpgs), clock.cpgs, "shared")
    index = {cpg: position for position, cpg in enumerate(subspace.cpgs)}
    rows = [index[item] for item in shared]
    weights = clock.weights(shared)
    matrix = subspace.matrix(shared)
    gram = np.asarray(subspace.gram, dtype=np.float64)
    orthogonal = weights - matrix @ np.linalg.solve(gram, matrix.T @ weights)
    variance = np.asarray(subspace.variance_per_cpg, dtype=np.float64)[rows]
    linear_variance = 2 * float((orthogonal**2) @ variance) / replicates_per_profile

    frame = pd.DataFrame(
        [{"unit": item.unit, "retained": item.retained_years} for item in contrasts]
    )
    by_unit = frame.groupby("unit", as_index=False).mean(numeric_only=True)
    if len(by_unit) < 2:
        raise ValueError("at least two units are required")
    observed = float(by_unit["retained"].std(ddof=1))
    mean_control = float(np.mean([item.control_age for item in contrasts]))
    # Convert a linear-predictor variance to years with the transform's local slope.
    if clock.transform == "identity":
        slope = 1.0
    else:
        step = 1e-4
        start = float(np.asarray(clock.to_years(_inverse_years(clock, mean_control))))
        upper = float(np.asarray(clock.to_years(_inverse_years(clock, mean_control) + step)))
        slope = (upper - start) / step
    technical = float(np.sqrt(linear_variance)) * abs(slope)
    # Contrasts are averaged within unit, so the technical floor on a unit mean shrinks.
    per_unit = frame.groupby("unit").size().to_numpy(dtype=np.float64)
    technical = technical * float(np.sqrt((1 / per_unit).mean()))
    biological = float(np.sqrt(max(observed**2 - technical**2, 0.0)))
    share = float(min(technical**2 / observed**2, 1.0)) if observed > 0 else 1.0
    donors = None
    arrays = None
    if target_retained_years is not None:
        donors = donors_needed_for_retained_rejuvenation(
            retained_years=target_retained_years,
            donor_standard_deviation=observed,
            alpha=alpha,
            target_power=target_power,
        )
        needed = _standard_deviation_for_power(
            abs(target_retained_years), len(by_unit), alpha, target_power
        )
        if needed is not None and needed > biological:
            budget = needed**2 - biological**2
            arrays = max(int(np.ceil(technical**2 / budget)), 1)
    return NoiseBudget(
        units=len(by_unit),
        observed_standard_deviation=observed,
        technical_standard_deviation=technical,
        biological_standard_deviation=biological,
        technical_share_of_variance=share,
        donors_for_target=donors,
        replicate_arrays_for_target=arrays,
    )


def _inverse_years(clock: LinearClock, years: float) -> float:
    """Invert the clock's age transform, for locating a local slope."""
    if clock.transform == "identity":
        return years
    adult_age = 20.0
    if years < 0:
        return float(np.log((years + 1) / (1 + adult_age)))
    return float((years - adult_age) / (1 + adult_age))


def _standard_deviation_for_power(
    effect: float, units: int, alpha: float, target_power: float
) -> float | None:
    """Largest per-unit SD at which ``units`` reach ``target_power`` for ``effect``."""
    if units < 2:
        return None
    degrees_of_freedom = units - 1
    critical = float(student_t.ppf(1 - alpha / 2, degrees_of_freedom))
    low, high = 1e-9, max(effect * 100, 1.0)
    for _ in range(200):
        middle = (low + high) / 2
        noncentrality = effect / middle * np.sqrt(units)
        power = float(
            nct.sf(critical, degrees_of_freedom, noncentrality)
            + nct.cdf(-critical, degrees_of_freedom, noncentrality)
        )
        if power >= target_power:
            low = middle
        else:
            high = middle
    return low


def contrasts_from_frame_subspace(
    clock: LinearClock,
    subspace: IdentitySubspace,
    profiles: pd.DataFrame,
    pairs: Sequence[Mapping[str, object]],
) -> tuple[SubspaceContrast, ...]:
    """Decompose many contrasts against a subspace, as :func:`contrasts_from_frame` does."""
    output = []
    for row in pairs:
        treated = str(row["treated"])
        control = str(row["control"])
        duration = row.get("duration")
        output.append(
            decompose_contrast_subspace(
                clock,
                subspace,
                control=profiles[control],
                treated=profiles[treated],
                label=str(row.get("label", f"{treated} vs {control}")),
                unit=str(row["unit"]),
                duration=None if duration is None else float(duration),  # type: ignore[arg-type]
            )
        )
    return tuple(output)


def donors_needed_for_retained_rejuvenation(
    *,
    retained_years: float,
    donor_standard_deviation: float,
    alpha: float = 0.05,
    target_power: float = 0.8,
    maximum_donors: int = 1_000,
) -> int:
    """Donors needed to detect a retained age reversal, by exact noncentral-t power.

    ``donor_standard_deviation`` is the spread of the per-donor retained-years
    estimate, which includes assay noise in both profiles of each contrast. On the
    Gill et al. transient-reprogramming data, replicate control profiles differ by
    about 3.4 years of Horvath age, and the per-donor retained estimates scatter by
    far more, so a study powered on biological effect size alone will be
    underpowered.
    """
    if retained_years == 0:
        raise ValueError("retained_years must be nonzero")
    if donor_standard_deviation <= 0:
        raise ValueError("donor_standard_deviation must be positive")
    if not 0 < target_power < 1 or not 0 < alpha < 1:
        raise ValueError("alpha and target_power must lie in (0, 1)")
    effect = abs(retained_years) / donor_standard_deviation
    for donors in range(2, maximum_donors + 1):
        degrees_of_freedom = donors - 1
        noncentrality = effect * np.sqrt(donors)
        critical = float(student_t.ppf(1 - alpha / 2, degrees_of_freedom))
        power = float(
            nct.sf(critical, degrees_of_freedom, noncentrality)
            + nct.cdf(-critical, degrees_of_freedom, noncentrality)
        )
        if power >= target_power:
            return donors
    raise ValueError("target power is not reachable within maximum_donors")


def contrasts_from_frame(
    clock: LinearClock,
    axis: DedifferentiationAxis,
    profiles: pd.DataFrame,
    pairs: Sequence[Mapping[str, object]],
) -> tuple[ReprogrammingContrast, ...]:
    """Decompose many contrasts given ``{treated, control, unit, duration?, label?}`` rows."""
    output = []
    for row in pairs:
        treated = str(row["treated"])
        control = str(row["control"])
        duration = row.get("duration")
        output.append(
            decompose_contrast(
                clock,
                axis,
                control=profiles[control],
                treated=profiles[treated],
                label=str(row.get("label", f"{treated} vs {control}")),
                unit=str(row["unit"]),
                duration=None if duration is None else float(duration),  # type: ignore[arg-type]
            )
        )
    return tuple(output)
