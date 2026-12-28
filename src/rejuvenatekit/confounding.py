"""How large an unmeasured direction has to be to erase a retained-rejuvenation claim.

The subspace decomposition in :mod:`rejuvenatekit.reprogramming` splits a clock change
into the part the measured identity directions explain and the part left over, and the
left-over part is what gets reported as retained rejuvenation. A direction nobody
measured lands in that part in full. :func:`~rejuvenatekit.reprogramming.confounder_sensitivity`
answers what a *named* candidate would do to the split; this module answers the version
of the question that needs no name, which is the version a reviewer asks.

The retained term is a fixed linear functional of the contrast. With clock weights
``w``, identity directions as the columns of ``U`` and Gram ``G``, it is ``r @ d`` for

    r = w - U G^-1 U^T w

so a confounder contributing ``a * c`` to the contrast, for a unit direction ``c``,
moves the retained reading by ``a * (r @ c)``. Erasing a retained reading therefore
costs at least

    a* = |r @ d| / ||r||

and the cheapest direction is ``r`` itself. Restricted to directions orthogonal to the
measured ones -- the directions the caveat is actually about -- the cost is
``|r @ d| / ||P_perp r||``, attained along ``r`` projected off ``U``. Both are closed
form: no search, no priors and no extra data, and both are worst cases over every
direction of that size rather than over the ones somebody thought to list.

What comes back is a robustness statement in the sense of an omitted-variable bound. A
retained estimate that needs a confounder several times the size of everything else the
experiment left unexplained is hard to dismiss. One that needs a confounder smaller than
the assay's own per-CpG noise is not a result, and no amount of extra samples repairs
it, because more samples estimate the same biased quantity more precisely.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import nct, norm
from scipy.stats import t as student_t

from rejuvenatekit.reprogramming import (
    IdentitySubspace,
    LinearClock,
    _ordered_intersection,
    _shared_cpgs,
    decompose_contrast_subspace,
)

__all__ = [
    "CandidateConfounder",
    "ConfounderBound",
    "ConfounderDetectability",
    "ConfounderRanking",
    "assert_retained_survives_confounding",
    "bound_unmeasured_confounding",
    "confounder_detectability",
    "rank_candidate_confounders",
]


class ConfounderBound(BaseModel):
    """The smallest unmeasured direction that would erase a retained reading.

    ``required_norm`` is the Euclidean norm, in the methylation units of the profiles,
    of the contribution such a direction must make to the contrast. It is a floor over
    all directions. ``required_norm_unmeasured`` is the same floor restricted to
    directions orthogonal to the measured ones, which is never smaller and is the figure
    to quote, since a direction correlated with a measured one is partly absorbed by the
    identity term and therefore has to be larger still.

    The remaining fields put that norm into units somebody can judge:

    - ``share_of_unexplained`` -- the robustness value. The required contribution as a
      fraction of the observed movement that the measured directions do not explain. At
      0.2 a fifth of the unexplained movement has to be one coherent hidden direction;
      above 1 the confounder has to be larger than everything left over, which is a
      strong result.
    - ``share_of_contrast`` -- the same against the whole observed change.
    - ``noise_multiple`` -- the required per-CpG root-mean-square displacement divided by
      the assay's per-CpG noise SD. Below 1 the confounder hides under the noise floor
      of every QC the study could have run.
    - ``cosine_with_clock`` -- how closely the least-favourable direction aligns with the
      clock's own weights. It is high by construction: the cheapest confounder is the one
      the clock reads most efficiently, which is why naming plausible biological
      directions and checking them one at a time understates the risk.

    Nothing here is an estimate of a confounder. It is the size one would have to have.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    label: str = Field(min_length=1)
    clock: str = Field(min_length=1)
    subspace: str = Field(min_length=1)
    shared_cpgs: int = Field(ge=2)
    retained_years: float
    retained_linear: float
    target_retained_years: float
    required_linear_change: float = Field(ge=0.0)
    required_norm: float = Field(ge=0.0)
    required_norm_unmeasured: float = Field(ge=0.0)
    contrast_norm: float = Field(gt=0.0)
    unexplained_norm: float = Field(ge=0.0)
    share_of_contrast: float = Field(ge=0.0)
    share_of_unexplained: float | None = None
    rms_per_cpg: float = Field(ge=0.0)
    noise_sd_per_cpg: float | None = None
    noise_multiple: float | None = None
    cosine_with_clock: float
    direction: tuple[tuple[str, float], ...] = Field(min_length=2)

    @model_validator(mode="after")
    def validate_bound(self) -> ConfounderBound:
        """Require the restricted floor to be at least the unrestricted one."""
        if self.required_norm_unmeasured < self.required_norm - 1e-9:
            raise ValueError(
                "the floor over unmeasured directions cannot be below the floor over all of them"
            )
        if len({name for name, _ in self.direction}) != len(self.direction):
            raise ValueError("the least-favourable direction must name each CpG once")
        return self

    @property
    def hides_under_assay_noise(self) -> bool:
        """Whether the required confounder is smaller per CpG than the assay's noise.

        ``True`` means no quality check on these arrays could have ruled it out, so the
        retained reading rests on the assumption that no such direction exists rather
        than on evidence that it does not.
        """
        return self.noise_multiple is not None and self.noise_multiple < 1.0

    def as_series(self) -> pd.Series:
        """Return the least-favourable unmeasured direction as a CpG-indexed series."""
        names = [name for name, _ in self.direction]
        values = [value for _, value in self.direction]
        return pd.Series(values, index=names, dtype=float, name="least_favourable")


class ConfounderDetectability(BaseModel):
    """The power a reference arm would have had to see a confounder of the bounded size.

    Read what this is not. A hidden direction that moves *with* the treatment is not
    identified by the treated-versus-control contrast at any sample size, because it is
    part of that contrast by construction. More animals estimate the same confounded
    quantity more precisely. What separates it is an arm in which it varies on its own --
    vehicle, vector-only, protocol-matched, or a culture-duration series -- and this is
    the power of that comparison, with ``control_samples`` and ``treated_samples`` read as
    the two arms being contrasted.

    The power is also for a direction known in advance, which the bound supplies and an
    experiment does not. Treat a high power as saying the extra arm is worth running, and
    a low one as saying that even the extra arm could not settle it.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    required_norm: float = Field(ge=0.0)
    control_samples: int = Field(ge=2)
    treated_samples: int = Field(ge=2)
    noise_sd_per_cpg: float = Field(gt=0.0)
    standard_error: float = Field(gt=0.0)
    noncentrality: float = Field(ge=0.0)
    degrees_of_freedom: int = Field(ge=1)
    alpha: float = Field(gt=0.0, lt=1.0)
    power: float = Field(ge=0.0, le=1.0)

    @property
    def would_have_been_seen(self) -> bool:
        """Whether that direction reaches 80% power at these sample sizes."""
        return self.power >= 0.8


class CandidateConfounder(BaseModel):
    """What one named direction would have to do to erase the retained reading.

    ``multiple_of_supplied`` is the interpretable number: how many times the magnitude of
    the direction *as supplied* it would have to occur at. A culture-adaptation direction
    measured between passage 2 and passage 20, coming back at 0.4, says that two fifths
    of that much extra culture time explains the whole retained effect.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    supplied_norm: float = Field(gt=0.0)
    required_norm: float = Field(ge=0.0)
    multiple_of_supplied: float = Field(ge=0.0)
    retained_share: float
    cosine_with_least_favourable: float


class ConfounderRanking(BaseModel):
    """Named candidate directions ordered by how easily each could erase the reading.

    ``jointly_required_norm`` is the floor over the whole span of the candidates, so a
    combination of them is allowed to be cheaper than any one alone. Comparing it with
    ``bound.required_norm_unmeasured`` says how much of the worst case this library of
    candidates actually covers: if the span gets nowhere near the floor, the library is
    not the thing to worry about.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    label: str = Field(min_length=1)
    candidates: tuple[CandidateConfounder, ...] = Field(min_length=1)
    jointly_required_norm: float = Field(ge=0.0)
    span_coverage: float = Field(ge=0.0, le=1.0)

    @property
    def most_dangerous(self) -> CandidateConfounder:
        """The candidate needing the smallest multiple of its supplied magnitude."""
        return self.candidates[0]


def _shared_axis(
    clock: LinearClock,
    subspace: IdentitySubspace,
    control: pd.Series,
    treated: pd.Series,
) -> tuple[str, ...]:
    """Return the CpGs the clock, the subspace and both profiles all carry."""
    return _shared_cpgs(
        control.index.intersection(treated.index),
        _ordered_intersection(clock.cpgs, subspace.cpgs),
        "shared",
    )


def _retained_functional(
    clock: LinearClock, subspace: IdentitySubspace, shared: tuple[str, ...]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the retained functional, its unmeasured part, and the direction matrix.

    The functional is ``w - U G^-1 U^T w``, using the noise-corrected Gram that the
    decomposition itself uses. Its unmeasured part projects that off the directions with
    the plain Gram, because orthogonality is a geometric property of the directions as
    measured and must not inherit the errors-in-variables correction.
    """
    weights = clock.weights(shared)
    matrix = subspace.matrix(shared)
    gram = np.asarray(subspace.gram, dtype=np.float64)
    functional = weights - matrix @ np.linalg.solve(gram, matrix.T @ weights)
    raw_gram = np.asarray(subspace.raw_gram, dtype=np.float64)
    unmeasured = functional - matrix @ np.linalg.solve(raw_gram, matrix.T @ functional)
    return functional, unmeasured, matrix


def _assay_noise_sd(subspace: IdentitySubspace, shared: tuple[str, ...]) -> float | None:
    """Return the per-CpG assay noise SD the subspace measured, if it measured one.

    ``IdentitySubspace.noise_variance_per_cpg`` is the variance of a whole profile,
    summed over the subspace's CpGs, and ``variance_per_cpg`` is the per-CpG vector
    behind it. Prefer the vector restricted to the CpGs in play; fall back to the summed
    figure spread over the subspace's own CpG count.
    """
    if subspace.variance_per_cpg:
        position = {cpg: index for index, cpg in enumerate(subspace.cpgs)}
        variances = np.asarray(
            [subspace.variance_per_cpg[position[cpg]] for cpg in shared], dtype=np.float64
        )
        mean = float(variances.mean())
        return float(np.sqrt(mean)) if mean > 0 else None
    if subspace.noise_variance_per_cpg > 0:
        return float(np.sqrt(subspace.noise_variance_per_cpg / len(subspace.cpgs)))
    return None


def _linear_change_for_years(clock: LinearClock, base_linear: float, years: float) -> float:
    """Return the linear-predictor change that moves the clock by ``years`` from a base.

    The age transform is not linear, so a target stated in years depends on where the
    clock is reading. ``base_linear`` is the operating point after the identity
    directions have been accounted for, matching how
    :func:`~rejuvenatekit.reprogramming.decompose_contrast_subspace` evaluates the split.
    """
    base_years = float(clock.to_years(base_linear))
    target_years = base_years + years
    if clock.transform == "identity":
        return float(target_years - base_years)
    adult_age = 20.0
    if target_years < 0:
        target_linear = float(np.log((target_years + 1) / (1 + adult_age)))
    else:
        target_linear = float((target_years - adult_age) / (1 + adult_age))
    return target_linear - base_linear


def bound_unmeasured_confounding(
    clock: LinearClock,
    subspace: IdentitySubspace,
    *,
    control: pd.Series,
    treated: pd.Series,
    label: str = "contrast",
    target_retained_years: float = 0.0,
    noise_sd_per_cpg: float | None = None,
) -> ConfounderBound:
    """Bound what an unmeasured direction must be to pull the retained reading to a target.

    ``target_retained_years`` defaults to zero: the confounder has to erase the retained
    effect outright. Set it to a detection limit, or to the smallest effect that would
    change a decision, to ask the weaker and often more useful question of what it takes
    to push the reading below the line that matters.

    ``noise_sd_per_cpg`` defaults to the subspace's own replicate-based estimate, when it
    carries one, so ``noise_multiple`` comes from the study's own arrays rather than from
    an assumption.

    Raises ``ValueError`` when the clock's weights lie inside the measured directions, as
    there is then no retained term for a confounder to move.
    """
    shared = _shared_axis(clock, subspace, control, treated)
    functional, unmeasured, _ = _retained_functional(clock, subspace, shared)
    norm = float(np.linalg.norm(functional))
    unmeasured_norm = float(np.linalg.norm(unmeasured))
    if unmeasured_norm <= 1e-12 * max(norm, 1.0):
        raise ValueError(
            f"clock {clock.name!r} lies inside subspace {subspace.name!r}: the retained "
            "term is identically zero, so no confounder can move it"
        )
    control_values = control.loc[list(shared)].to_numpy(dtype=np.float64)
    treated_values = treated.loc[list(shared)].to_numpy(dtype=np.float64)
    difference = treated_values - control_values
    retained_linear = float(functional @ difference)
    split = decompose_contrast_subspace(
        clock,
        subspace,
        control=control,
        treated=treated,
        label=label,
        unit="contrast",
    )
    weights = clock.weights(shared)
    base_linear = float(control_values @ weights + clock.intercept)
    # The identity directions are accounted for first, matching the decomposition, so
    # the retained term is read from there rather than from the control's own reading.
    operating_point = base_linear + float(difference @ weights) - retained_linear
    allowed = _linear_change_for_years(clock, operating_point, target_retained_years)
    required_linear = abs(retained_linear - allowed)
    required_norm = required_linear / norm
    required_norm_unmeasured = required_linear / unmeasured_norm
    direction = unmeasured / unmeasured_norm
    if retained_linear < 0:
        direction = -direction
    contrast_norm = float(np.linalg.norm(difference))
    if contrast_norm == 0.0:
        raise ValueError("the contrast is identically zero: there is nothing to confound")
    matrix = subspace.matrix(shared)
    raw_gram = np.asarray(subspace.raw_gram, dtype=np.float64)
    unexplained = difference - matrix @ np.linalg.solve(raw_gram, matrix.T @ difference)
    unexplained_norm = float(np.linalg.norm(unexplained))
    noise_sd = noise_sd_per_cpg
    if noise_sd is None:
        noise_sd = _assay_noise_sd(subspace, shared)
    rms = required_norm_unmeasured / np.sqrt(len(shared))
    return ConfounderBound(
        label=label,
        clock=clock.name,
        subspace=subspace.name,
        shared_cpgs=len(shared),
        retained_years=split.retained_years,
        retained_linear=retained_linear,
        target_retained_years=target_retained_years,
        required_linear_change=required_linear,
        required_norm=required_norm,
        required_norm_unmeasured=required_norm_unmeasured,
        contrast_norm=contrast_norm,
        unexplained_norm=unexplained_norm,
        share_of_contrast=required_norm_unmeasured / contrast_norm,
        share_of_unexplained=(
            required_norm_unmeasured / unexplained_norm if unexplained_norm > 0 else None
        ),
        rms_per_cpg=float(rms),
        noise_sd_per_cpg=noise_sd,
        noise_multiple=float(rms / noise_sd) if noise_sd else None,
        cosine_with_clock=float(
            direction @ weights / np.sqrt(float(weights @ weights) * float(direction @ direction))
        ),
        direction=tuple(zip(shared, (float(value) for value in direction), strict=True)),
    )


def confounder_detectability(
    bound: ConfounderBound,
    *,
    control_samples: int,
    treated_samples: int,
    noise_sd_per_cpg: float | None = None,
    alpha: float = 0.05,
) -> ConfounderDetectability:
    """Compute the power a reference arm would have had to see the bounded confounder.

    The displacement along a unit direction is estimated with standard error
    ``sd * sqrt(1/n_control + 1/n_treated)`` under per-CpG noise of equal variance, which
    is the assumption the replicate-based noise correction already makes. Because the
    direction is matched rather than searched, the error of that estimate does not grow
    with the number of CpGs, which is why a displacement well under the per-CpG noise
    floor is still detectable by an arm that isolates it. Power comes from the noncentral
    t distribution at ``n_control + n_treated - 2`` degrees of freedom.

    The arms here are the ones that isolate the direction, not the treated and control
    arms of the main contrast; see :class:`ConfounderDetectability`.
    """
    noise_sd = noise_sd_per_cpg if noise_sd_per_cpg is not None else bound.noise_sd_per_cpg
    if noise_sd is None or noise_sd <= 0:
        raise ValueError(
            "a positive per-CpG noise SD is required; neither the bound nor this call carries one"
        )
    if control_samples < 2 or treated_samples < 2:
        raise ValueError("at least two samples per arm are required to estimate the noise")
    degrees = control_samples + treated_samples - 2
    standard_error = noise_sd * float(np.sqrt(1 / control_samples + 1 / treated_samples))
    noncentrality = bound.required_norm_unmeasured / standard_error
    critical = float(student_t.ppf(1 - alpha / 2, degrees))
    power = float(
        1 - nct.cdf(critical, degrees, noncentrality) + nct.cdf(-critical, degrees, noncentrality)
    )
    if not np.isfinite(power):
        # The noncentral t overflows well past the point where the answer is in doubt;
        # the normal approximation is exact enough where it does.
        power = float(norm.sf(critical - noncentrality) + norm.cdf(-critical - noncentrality))
    return ConfounderDetectability(
        required_norm=bound.required_norm_unmeasured,
        control_samples=control_samples,
        treated_samples=treated_samples,
        noise_sd_per_cpg=noise_sd,
        standard_error=standard_error,
        noncentrality=noncentrality,
        degrees_of_freedom=degrees,
        alpha=alpha,
        power=min(max(power, 0.0), 1.0),
    )


def rank_candidate_confounders(
    clock: LinearClock,
    subspace: IdentitySubspace,
    *,
    control: pd.Series,
    treated: pd.Series,
    candidates: pd.DataFrame,
    label: str = "contrast",
    target_retained_years: float = 0.0,
) -> ConfounderRanking:
    """Rank named directions by how little of each would erase the retained reading.

    ``candidates`` is a CpG-indexed frame, one column per named direction, on the same
    scale as the profiles -- typically the difference between two reference states, so
    that one unit of a column is one occurrence of the thing it names.

    Candidates are ordered by ``multiple_of_supplied``, smallest first, so the first
    entry is the cheapest way to lose the result. ``jointly_required_norm`` is the floor
    over every mixture of them, which can be below any single candidate's requirement.
    """
    bound = bound_unmeasured_confounding(
        clock,
        subspace,
        control=control,
        treated=treated,
        label=label,
        target_retained_years=target_retained_years,
    )
    shared = _shared_axis(clock, subspace, control, treated)
    missing = [cpg for cpg in shared if cpg not in candidates.index]
    if missing:
        raise ValueError(f"candidate frame does not cover {missing[0]!r}")
    if candidates.shape[1] == 0:
        raise ValueError("at least one candidate direction is required")
    functional, unmeasured, _ = _retained_functional(clock, subspace, shared)
    least_favourable = unmeasured / float(np.linalg.norm(unmeasured))
    block = candidates.loc[list(shared)].to_numpy(dtype=np.float64)
    weights = clock.weights(shared)
    entries = []
    for position, name in enumerate(candidates.columns):
        column = block[:, position]
        supplied_norm = float(np.linalg.norm(column))
        if supplied_norm == 0.0:
            raise ValueError(f"candidate direction {name!r} is identically zero")
        unit = column / supplied_norm
        reach = float(functional @ unit)
        if abs(reach) <= 1e-12 * float(np.linalg.norm(functional)):
            raise ValueError(
                f"candidate direction {name!r} has no effect on the retained term: "
                "it lies inside the measured directions"
            )
        required = bound.required_linear_change / abs(reach)
        total_effect = float(unit @ weights)
        entries.append(
            CandidateConfounder(
                name=str(name),
                supplied_norm=supplied_norm,
                required_norm=required,
                multiple_of_supplied=required / supplied_norm,
                retained_share=reach / total_effect if total_effect != 0 else 1.0,
                cosine_with_least_favourable=float(unit @ least_favourable),
            )
        )
    entries.sort(key=lambda item: item.multiple_of_supplied)
    projection = block @ np.linalg.lstsq(block, functional, rcond=None)[0]
    reach_in_span = float(np.linalg.norm(projection))
    jointly_required = (
        bound.required_linear_change / reach_in_span if reach_in_span > 0 else float("inf")
    )
    if not np.isfinite(jointly_required):
        raise ValueError("the candidate span cannot move the retained term at all")
    return ConfounderRanking(
        label=label,
        candidates=tuple(entries),
        jointly_required_norm=jointly_required,
        span_coverage=min(reach_in_span / float(np.linalg.norm(unmeasured)), 1.0),
    )


def assert_retained_survives_confounding(
    bound: ConfounderBound,
    *,
    minimum_noise_multiple: float = 1.0,
    minimum_share_of_unexplained: float | None = None,
) -> None:
    """Raise unless the retained reading needs a confounder large enough to notice.

    Put this after a decomposition whose retained term is about to be reported. It
    enforces what the prose version of the caveat cannot: that the claim is not resting
    on a direction too small for the experiment to have excluded.
    """
    if bound.noise_multiple is not None and bound.noise_multiple < minimum_noise_multiple:
        raise ValueError(
            f"retained {bound.retained_years:.3g} y on {bound.label!r} is erased by an "
            f"unmeasured direction at {bound.noise_multiple:.2f}x the per-CpG assay noise, "
            f"below the required {minimum_noise_multiple:.2f}x: the arrays cannot exclude it"
        )
    if (
        minimum_share_of_unexplained is not None
        and bound.share_of_unexplained is not None
        and bound.share_of_unexplained < minimum_share_of_unexplained
    ):
        raise ValueError(
            f"retained {bound.retained_years:.3g} y on {bound.label!r} is erased by "
            f"{bound.share_of_unexplained:.1%} of the movement the subspace leaves "
            f"unexplained, below the required {minimum_share_of_unexplained:.1%}"
        )
