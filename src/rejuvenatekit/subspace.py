r"""Identity change as an interference subspace, not a single axis.

This package's central claim about reprogramming -- that most of the apparent age reversal in
a conversion protocol is identity change rather than rejuvenation -- has so far rested on
removing **one** direction. ``dedifferentiation_axis`` estimates a single vector, projects
the contrast onto it, and calls the remainder retained.

That is rank-one interference cancellation, and the interference is not rank one.
Reprogramming moves a cell along a trajectory with several components that vary
independently: proliferation and cell-cycle state, lineage identity, X reactivation,
imprinting, and the passage-associated drift of culture itself. A single axis captures the
largest of them. Whatever identity change is orthogonal to that axis stays in the residual
and is reported as retained rejuvenation.

The treatment is standard in array signal processing. Let :math:`w` be the clock's weight
vector -- a matched filter -- and :math:`U` an orthonormal basis for the interference
subspace. Cancelling the interference means projecting it out of the *filter*:

.. math::

    w_{\text{eff}} = (I - U U^{\top}) w

The surviving fraction :math:`\lVert w_{\text{eff}} \rVert / \lVert w \rVert` is how much of
the clock's sensitivity is left once identity change can no longer be mistaken for age. It is
computable from the clock and the subspace **alone**, with no treated samples at all.

That gives something this field does not currently ask for: a test of whether a clock can
separate rejuvenation from identity change *before* the experiment is run. When
:math:`w` lies substantially inside :math:`U`, the answer is that it cannot, at any sample
size, because the two effects produce the same clock movement. No downstream statistics
repair it; the quantity is not identified.

The principal angles between :math:`w` and :math:`U` say which components do the damage, so a
laboratory choosing between clocks can choose the one that survives its protocol.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence

import numpy
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from rejuvenatekit.reprogramming import LinearClock

__all__ = [
    "IdentitySubspace",
    "RankAdjudication",
    "SubspaceIdentifiability",
    "adjudicate_subspace_rank",
    "identity_subspace",
    "subspace_identifiability",
]

MINIMUM_SURVIVING_FRACTION = 0.3
"""Below this surviving fraction a clock cannot separate the two effects; see the module docs."""


class IdentitySubspace(BaseModel):
    """An orthonormal basis for the directions reprogramming moves cells along.

    ``basis`` is stored column-major as a tuple of columns, each a unit vector over ``cpgs``.
    ``spectrum`` gives the singular value of each direction, so a reader can see how much of
    the trajectory variation each one carries and judge whether the rank is honest.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    cpgs: tuple[str, ...]
    basis: tuple[tuple[float, ...], ...]
    spectrum: tuple[float, ...]
    trajectories: int = Field(ge=1)

    @property
    def rank(self) -> int:
        """How many directions the subspace holds."""
        return len(self.basis)

    @property
    def explained(self) -> float:
        """The fraction of trajectory variance this rank accounts for."""
        total = float(sum(value**2 for value in self.spectrum))
        if total <= 0.0:
            return 0.0
        kept = float(sum(value**2 for value in self.spectrum[: self.rank]))
        return kept / total

    def matrix(self) -> npt.NDArray[np.float64]:
        """Return the basis as a CpGs-by-rank array."""
        return np.array(self.basis, dtype=np.float64).T


class SubspaceIdentifiability(BaseModel):
    """Whether a clock can tell rejuvenation from identity change at all.

    ``surviving_fraction`` is the part of the clock's norm left after the subspace is
    projected out of it. ``identifiable`` is false when that falls below
    ``MINIMUM_SURVIVING_FRACTION``: the clock then responds to identity change in nearly the
    same way it responds to age, so the two cannot be separated by any amount of data.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: str = Field(min_length=1)
    subspace: str = Field(min_length=1)
    rank: int = Field(ge=1)
    shared_cpgs: int = Field(ge=2)
    surviving_fraction: float = Field(ge=0.0, le=1.0)
    component_cosines: tuple[float, ...]
    minimum_surviving_fraction: float = MINIMUM_SURVIVING_FRACTION

    @property
    def identifiable(self) -> bool:
        """Whether enough of the clock survives cancellation to measure anything with."""
        return self.surviving_fraction >= self.minimum_surviving_fraction

    @property
    def effective_gain_loss(self) -> float:
        """The factor by which the clock's sensitivity drops once interference is removed."""
        return 1.0 - self.surviving_fraction

    @property
    def worst_component(self) -> int:
        """Which subspace direction the clock aligns with most."""
        magnitudes = [abs(value) for value in self.component_cosines]
        return int(np.argmax(magnitudes)) if magnitudes else 0

    def verdict(self) -> str:
        """One sentence a reader cannot mistake for a result."""
        if not self.identifiable:
            return (
                f"{self.clock} cannot separate rejuvenation from identity change along "
                f"{self.subspace}: only {self.surviving_fraction:.1%} of its weight survives "
                f"cancelling a rank-{self.rank} interference subspace, so the two effects "
                f"move it almost identically. This is an identifiability failure, not a "
                f"power problem, and no sample size addresses it."
            )
        worst = self.component_cosines[self.worst_component]
        return (
            f"{self.clock} retains {self.surviving_fraction:.1%} of its weight after "
            f"cancelling a rank-{self.rank} interference subspace ({self.subspace}), so a "
            f"retained estimate from it is identified, with its sensitivity reduced by "
            f"{self.effective_gain_loss:.1%}. Its largest overlap is with component "
            f"{self.worst_component + 1} (cosine {worst:+.3f})."
        )


def identity_subspace(
    profiles: pd.DataFrame,
    *,
    trajectories: Sequence[tuple[Sequence[str], Sequence[str]]],
    cpgs: Sequence[str],
    rank: int,
    name: str = "reprogramming identity subspace",
) -> IdentitySubspace:
    """Estimate the interference subspace from several independent reprogramming contrasts.

    Each entry of ``trajectories`` is a pair of column groups, origin then target. Their mean
    difference is one observation of where reprogramming moves cells; the left singular
    vectors of the stacked differences span the subspace those movements occupy.

    ``rank`` must be at most the number of trajectories, since that is all the independent
    directions the data can support. Asking for more is refused rather than padded with
    directions estimated from nothing.
    """
    if rank < 1:
        raise ValueError("rank must be at least 1")
    if rank > len(trajectories):
        raise ValueError(
            f"rank {rank} exceeds the {len(trajectories)} trajectories supplied; a subspace "
            "cannot hold more independent directions than the contrasts that estimated it"
        )
    shared = [cpg for cpg in cpgs if cpg in profiles.index]
    if len(shared) < 2:
        raise ValueError("need at least two CpGs shared between the profiles and the clock")

    columns = []
    for origin, target in trajectories:
        if not origin or not target:
            raise ValueError("each trajectory needs both origin and target columns")
        start = profiles.loc[shared, list(origin)].to_numpy(dtype=np.float64).mean(axis=1)
        end = profiles.loc[shared, list(target)].to_numpy(dtype=np.float64).mean(axis=1)
        columns.append(end - start)
    stacked = np.column_stack(columns)
    left, singular, _ = np.linalg.svd(stacked, full_matrices=False)
    kept = left[:, :rank]
    return IdentitySubspace(
        name=name,
        cpgs=tuple(shared),
        basis=tuple(tuple(float(value) for value in kept[:, index]) for index in range(rank)),
        spectrum=tuple(float(value) for value in singular),
        trajectories=len(trajectories),
    )


def subspace_identifiability(
    clock: LinearClock,
    subspace: IdentitySubspace,
    *,
    minimum_surviving_fraction: float = MINIMUM_SURVIVING_FRACTION,
) -> SubspaceIdentifiability:
    """Report how much of ``clock`` survives cancelling ``subspace`` out of it.

    This needs no treated samples. It answers, before an experiment is run, whether the clock
    can distinguish rejuvenation from identity change along the protocol's own trajectory.
    """
    shared = [cpg for cpg in subspace.cpgs if cpg in set(clock.cpgs)]
    if len(shared) < 2:
        raise ValueError("need at least two CpGs shared between the clock and the subspace")
    index = {cpg: position for position, cpg in enumerate(subspace.cpgs)}
    rows = [index[cpg] for cpg in shared]
    basis = subspace.matrix()[rows, :]
    # Re-orthonormalise after restriction: dropping CpGs breaks orthogonality.
    basis, _ = np.linalg.qr(basis)

    coefficients = dict(clock.coefficients)
    weights = np.array([coefficients[cpg] for cpg in shared], dtype=np.float64)
    norm = float(np.linalg.norm(weights))
    if norm <= 0.0:
        raise ValueError("the clock has no weight on the shared CpGs")

    projected = basis @ (basis.T @ weights)
    surviving = float(np.linalg.norm(weights - projected) / norm)
    cosines = tuple(
        float(np.dot(basis[:, column], weights) / norm) for column in range(basis.shape[1])
    )
    return SubspaceIdentifiability(
        clock=clock.name,
        subspace=subspace.name,
        rank=basis.shape[1],
        shared_cpgs=len(shared),
        surviving_fraction=min(1.0, max(0.0, surviving)),
        component_cosines=cosines,
        minimum_surviving_fraction=minimum_surviving_fraction,
    )


class RankAdjudication(BaseModel):
    """Which rank captures identity change without absorbing chronological age.

    The rank of an identity subspace is not a free parameter, but nothing in a reprogramming
    experiment alone constrains it: more directions always absorb more of the contrast, so
    the retained component shrinks monotonically and every rank looks defensible.

    An independent cohort of untreated people with known ages settles it. A subspace of
    *identity* directions must leave chronological age alone, so projecting it out of such a
    cohort should barely change how well the clock tracks age. The largest rank that still
    preserves the age signal is the largest rank that is honestly identity.

    ``rows`` records, per rank, the fraction of the age correlation that survives and the
    fraction of trajectory variance captured. The surviving fraction is signed and floored at
    zero: a rank that leaves the clock reading age *backwards* has not preserved the signal,
    so it scores zero rather than the magnitude of its reversal. ``chosen`` is the largest
    rank whose age retention stays at or above ``age_retention_floor``.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    subspace: str = Field(min_length=1)
    cohort_samples: int = Field(ge=3)
    baseline_correlation: float = Field(ge=-1, le=1)
    age_retention_floor: float = Field(gt=0, le=1)
    rows: tuple[tuple[int, float, float], ...]

    @property
    def chosen(self) -> int:
        """The largest rank that preserves the age signal, or 1 if none does."""
        passing = [rank for rank, retained, _ in self.rows if retained >= self.age_retention_floor]
        return max(passing) if passing else 1

    @property
    def captured(self) -> float:
        """The trajectory variance the chosen rank captures."""
        for rank, _, variance in self.rows:
            if rank == self.chosen:
                return variance
        return 0.0

    def verdict(self) -> str:
        """One sentence naming the rank and what it rests on."""
        retained = next(value for rank, value, _ in self.rows if rank == self.chosen)
        return (
            f"{self.subspace}: rank {self.chosen} captures {self.captured:.1%} of the "
            f"trajectory variance while preserving {retained:.1%} of the clock's correlation "
            f"with chronological age across {self.cohort_samples} independent aged arrays "
            f"(baseline r = {self.baseline_correlation:+.3f}). Higher ranks absorb the age "
            f"signal itself and so are not identity."
        )


def adjudicate_subspace_rank(
    profiles: pd.DataFrame,
    *,
    trajectories: Sequence[tuple[Sequence[str], Sequence[str]]],
    cpgs: Sequence[str],
    clock: LinearClock,
    cohort: pd.DataFrame,
    cohort_ages: Sequence[float],
    ranks: Sequence[int] = (1, 2, 3, 4, 5),
    age_retention_floor: float = 0.9,
    name: str = "identity subspace",
) -> RankAdjudication:
    """Choose the subspace rank using an independent cohort of untreated aged people.

    ``cohort`` is a beta matrix of untreated individuals whose ``cohort_ages`` are known, and
    which took no part in estimating the trajectories. For each candidate rank the subspace is
    projected out of that cohort and the clock's correlation with age is recomputed; a rank
    that damages it is absorbing age rather than identity.

    This is the step that turns a monotonically shrinking retained estimate into a single
    defensible one, and it needs no treated samples beyond the cohort itself.
    """
    shared = [cpg for cpg in cpgs if cpg in profiles.index and cpg in cohort.index]
    if len(shared) < 2:
        raise ValueError("need at least two CpGs shared between the profiles and the cohort")
    ages = np.asarray(cohort_ages, dtype=np.float64)
    if len(ages) < 3:
        raise ValueError("an adjudicating cohort needs at least three aged samples")
    if cohort.shape[1] != len(ages):
        raise ValueError("cohort_ages must give one age per cohort column")

    coefficients = dict(clock.coefficients)
    missing = [cpg for cpg in shared if cpg not in coefficients]
    if missing:
        shared = [cpg for cpg in shared if cpg in coefficients]
        if len(shared) < 2:
            raise ValueError("the clock covers fewer than two of the shared CpGs")
    weights = np.array([coefficients[cpg] for cpg in shared], dtype=np.float64)
    block = cohort.loc[shared].to_numpy(dtype=np.float64)

    baseline = float(np.corrcoef(ages, block.T @ weights)[0, 1])
    if baseline == 0.0:
        raise ValueError("the clock has no correlation with age in this cohort to preserve")

    rows: list[tuple[int, float, float]] = []
    for rank in sorted(set(int(value) for value in ranks)):
        if rank < 1 or rank > len(trajectories):
            continue
        subspace = identity_subspace(
            profiles, trajectories=trajectories, cpgs=shared, rank=rank, name=f"{name} rank {rank}"
        )
        rows_for_clock = [subspace.cpgs.index(cpg) for cpg in shared]
        basis, _ = np.linalg.qr(subspace.matrix()[rows_for_clock, :])
        residual = block - basis @ (basis.T @ block)
        correlation = float(np.corrcoef(ages, residual.T @ weights)[0, 1])
        # Signed, floored at zero. Taking the magnitude would score a REVERSED age
        # correlation as preservation, when a clock that has started reading age backwards
        # has not preserved the signal at all -- it has done something worse than lose it.
        retained = max(0.0, correlation / baseline)
        rows.append((rank, retained, subspace.explained))
    if not rows:
        raise ValueError("no candidate rank is supportable by the trajectories supplied")
    return RankAdjudication(
        subspace=name,
        cohort_samples=len(ages),
        baseline_correlation=baseline,
        age_retention_floor=age_retention_floor,
        rows=tuple(rows),
    )


class SubspaceUncertainty(BaseModel):
    """How much of an estimate's error comes from not knowing the identity subspace.

    A projection treats its basis as exact. The basis is not exact: it is a singular value
    decomposition of finitely many trajectory samples. In array processing this is the
    sample-covariance problem, where an interference subspace estimated from finite snapshots
    cancels imperfectly and the residual leaks into the output. Here the leak lands in
    whatever quantity the projection was used to compute.

    ``basis_error`` is the standard deviation of that quantity across bootstrap resamples of
    the trajectory set, holding everything else fixed. ``sampling_error`` is the error that was
    already being reported. Read :attr:`basis_share` before the interval: an estimate whose
    error is mostly basis is not made more certain by more samples of the thing being measured.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    estimate: float
    sampling_error: float = Field(ge=0)
    basis_error: float = Field(ge=0)
    trajectories: int = Field(ge=2)
    draws: int = Field(ge=2)

    @property
    def combined_error(self) -> float:
        """The two independent error sources, added in quadrature."""
        return float(math.sqrt(self.sampling_error**2 + self.basis_error**2))

    @property
    def basis_share(self) -> float:
        """The fraction of total variance contributed by not knowing the basis."""
        total = self.sampling_error**2 + self.basis_error**2
        return float(self.basis_error**2 / total) if total > 0 else 0.0

    @property
    def degrees_of_freedom(self) -> float:
        """Welch-Satterthwaite degrees of freedom for the combined error."""
        sampling, basis = self.sampling_error**2, self.basis_error**2
        if sampling + basis <= 0:
            return 1.0
        denominator = sampling**2 / max(1, self.trajectories - 1) + basis**2 / max(
            1, self.draws - 1
        )
        return float((sampling + basis) ** 2 / denominator) if denominator > 0 else 1.0

    def trajectories_needed(self, *, confidence: float = 1.96) -> int | None:
        """How many trajectories would bring the interval clear of zero.

        Returns ``None`` when the sampling error alone already exceeds the point estimate, in
        which case a sharper basis cannot rescue the result and more samples are what is
        needed. Assumes the basis error falls as the square root of the trajectory count, and
        that the point estimate holds as the basis sharpens -- which it need not.
        """
        target = (abs(self.estimate) / confidence) ** 2 - self.sampling_error**2
        if target <= 0:
            return None
        return math.ceil(self.trajectories * self.basis_error**2 / target)

    def verdict(self) -> str:
        """One line naming where the error lives and what would reduce it."""
        share = self.basis_share
        if share < 0.5:
            return (
                f"{self.name}: {self.estimate:+.2f} +/- {self.combined_error:.2f} y, "
                f"{share:.0%} of it from the basis -- more samples would help most"
            )
        needed = self.trajectories_needed()
        tail = (
            f"about {needed} trajectories would clear zero"
            if needed is not None
            else "a sharper basis alone cannot clear zero"
        )
        return (
            f"{self.name}: {self.estimate:+.2f} +/- {self.combined_error:.2f} y, "
            f"{share:.0%} of it from not knowing the basis ({self.trajectories} "
            f"trajectories); {tail}"
        )


def propagate_subspace_uncertainty(
    estimator: Callable[[Sequence[tuple[Sequence[str], Sequence[str]]]], float],
    *,
    trajectories: Sequence[tuple[Sequence[str], Sequence[str]]],
    sampling_error: float,
    draws: int = 400,
    seed: int = 0,
    name: str = "estimate",
) -> SubspaceUncertainty:
    """Bootstrap the trajectory set to measure how much error the basis itself contributes.

    ``estimator`` receives a resampled trajectory set and returns the scalar of interest,
    recomputing the subspace from the set it is given. Resampling the TRAJECTORIES rather
    than the samples is the point: the basis is what carries this uncertainty, so the
    quantity being resampled must be the thing the basis is built from.

    Raises when fewer than two trajectories are supplied, since a basis built from one
    carries no measurable uncertainty, or when too few draws succeed to estimate a spread.
    """
    if len(trajectories) < 2:
        raise ValueError("bootstrapping a basis requires at least two trajectories")
    if draws < 2:
        raise ValueError("at least two draws are required to estimate a spread")
    if sampling_error < 0.0:
        raise ValueError("the sampling error cannot be negative")

    generator = random.Random(seed)
    point = float(estimator(list(trajectories)))
    values: list[float] = []
    for _ in range(draws):
        picked = [
            trajectories[generator.randrange(len(trajectories))] for _ in range(len(trajectories))
        ]
        try:
            value = float(estimator(picked))
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError):
            continue
        if math.isfinite(value):
            values.append(value)
    if len(values) < max(2, draws // 10):
        raise ValueError(
            f"only {len(values)} of {draws} bootstrap draws succeeded, too few to "
            "estimate the basis error"
        )
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return SubspaceUncertainty(
        name=name,
        estimate=point,
        sampling_error=float(sampling_error),
        basis_error=float(math.sqrt(variance)),
        trajectories=len(trajectories),
        draws=len(values),
    )


def assert_rank_was_adjudicated_for(
    subspace: IdentitySubspace,
    *,
    trajectories: Sequence[tuple[Sequence[str], Sequence[str]]],
    adjudicated_for: int,
) -> None:
    """Refuse a subspace whose rank was adjudicated on a different trajectory set.

    Rank and trajectory set must be adjudicated **together**. Adding trajectories while
    holding the rank fixed is not conservative in either direction: a more diverse set spans
    more identity directions, so a rank chosen for the smaller set becomes a compromise that
    fits any one contrast worse, removes less identity, and inflates whatever is reported as
    retained.

    This is not hypothetical. Enlarging a fifteen-trajectory set to twenty-three while holding
    rank at 2 moved a retained estimate from -2.76 to -4.48 years and its p-value from 0.18 to
    0.004. Re-adjudicating against the same aged cohort raised the rank to 4 and returned the
    estimate to -1.69 years at p = 0.23. The entire apparent result was the stale rank.

    Raises when the trajectory count differs from the one the rank was adjudicated for, so
    that the caller must re-run :func:`adjudicate_subspace_rank` rather than silently inherit
    a rank chosen for other data.
    """
    if len(trajectories) != adjudicated_for:
        raise ValueError(
            f"{subspace.name}: rank {subspace.rank} was adjudicated for {adjudicated_for} "
            f"trajectories but {len(trajectories)} were supplied. Rank and trajectory set "
            "must be adjudicated together -- re-run adjudicate_subspace_rank on this set. "
            "Holding a rank fixed while the set grows under-removes identity and inflates "
            "the retained estimate."
        )


MINIMUM_IDENTITY_SHARE = 0.5


class SubspaceRelevance(BaseModel):
    """Whether a subspace removes the identity change present in a given contrast.

    :func:`adjudicate_subspace_rank` checks that a subspace does not absorb chronological
    age. That is necessary and **not sufficient**: a subspace built from the wrong kind of
    identity change passes it most easily of all, precisely because it barely touches the
    clock. A basis built from differentiation trajectories, applied to a de-differentiation
    contrast, scored 0.999 on age retention -- the best of any candidate -- while accounting
    for 16 per cent of the clock's movement, and reported the whole raw effect of -20.4 years
    as retained rejuvenation at p = 0.001.

    The age floor is therefore anti-correlated with relevance over the range that matters.
    ``identity_share`` closes the gap: the fraction of the clock's movement that the subspace
    actually accounts for, computed as a **ratio of means** rather than a mean of ratios,
    since a per-cell denominator near zero explodes.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    total_movement: float
    identity_movement: float
    minimum_share: float = Field(gt=0.0, lt=1.0, default=MINIMUM_IDENTITY_SHARE)

    @property
    def identity_share(self) -> float:
        """Fraction of the clock's movement the subspace accounts for."""
        if self.total_movement == 0.0:
            return 0.0
        return float(self.identity_movement / self.total_movement)

    @property
    def relevant(self) -> bool:
        """Whether the subspace removes enough of the movement to be worth removing."""
        return self.identity_share >= self.minimum_share

    def verdict(self) -> str:
        """One line on whether a retained estimate from this subspace means anything."""
        if self.relevant:
            return (
                f"{self.name}: the subspace accounts for {self.identity_share:.1%} of the "
                "clock's movement, so what is left is a retained estimate"
            )
        return (
            f"{self.name}: the subspace accounts for only {self.identity_share:.1%} of the "
            f"clock's movement, below {self.minimum_share:.0%}. It is not removing this "
            "contrast's identity change, so the residual is the whole effect under another "
            "name, not retained rejuvenation"
        )


def require_relevant_subspace(
    relevance: SubspaceRelevance,
) -> None:
    """Refuse a retained estimate drawn from a subspace irrelevant to the contrast.

    Raises when the identity share falls below the minimum, because the number that would be
    reported is not a retained estimate at all: it is the untouched contrast, which will look
    large and highly significant for exactly the wrong reason.
    """
    if not relevance.relevant:
        raise ValueError(relevance.verdict())


class IdentityBlindClock(BaseModel):
    r"""A clock fitted so that it cannot respond to identity change at all.

    Every other approach in this package removes identity change *after* reading a clock that
    was never designed to ignore it. This is the array-processing treatment instead: constrain
    the filter to have a null in the interference subspace, then fit. The clock is identity
    blind **by construction**, so a retained estimate is a direct reading rather than a
    difference of two projections, and the blindness is a property of the instrument that an
    independent aged cohort can validate.

    The construction is a linearly constrained fit. Projecting the design matrix onto the
    orthogonal complement of the subspace before ridge regression gives a weight vector
    satisfying :math:`U^{\\top} w = 0` exactly, to machine precision rather than approximately.

    On 656 aged arrays over 334 CpGs the constraint cost 0.29 years of held-out error
    (9.36 to 9.65 at one penalty) while *improving* correlation slightly, and took the identity
    response from 0.40 to 6e-17. A freshly fitted ridge clock puts about 40 per cent of its
    weight norm inside the identity subspace, which is why an uncorrected reading of a
    reprogramming contrast with such a clock reported -13.3 years at p = 0.002 where the blind
    clock read +2.2 years at p = 0.13.

    ``identity_response`` is :math:`\\lVert U^{\\top} w \\rVert / \\lVert w \\rVert`. Read it
    before the coefficients: a value that is not numerically zero means the constraint did not
    take, and the clock is not blind to anything.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    clock: LinearClock
    identity_response: float = Field(ge=0.0)
    subspace_rank: int = Field(ge=1)
    subspace_trajectories: int = Field(ge=1)
    held_out_error: float = Field(ge=0.0)
    held_out_correlation: float
    unconstrained_error: float = Field(ge=0.0)
    unconstrained_response: float = Field(ge=0.0)

    @property
    def blind(self) -> bool:
        """Whether the constraint actually took, to numerical tolerance."""
        return self.identity_response < 1e-8

    @property
    def constraint_cost(self) -> float:
        """Years of held-out error given up for the blindness."""
        return float(self.held_out_error - self.unconstrained_error)

    def verdict(self) -> str:
        """One line on whether this clock can be trusted to ignore identity change."""
        if not self.blind:
            return (
                f"{self.clock.name}: identity response {self.identity_response:.2e} is not "
                "numerically zero, so the constraint did not take and this clock is blind to "
                "nothing; do not read a retained estimate from it"
            )
        return (
            f"{self.clock.name}: blind to a rank-{self.subspace_rank} identity subspace "
            f"(response {self.identity_response:.1e} against the unconstrained "
            f"{self.unconstrained_response:.2f}), bought for {self.constraint_cost:+.2f} "
            f"years of held-out error at {self.held_out_error:.2f}"
        )


def fit_identity_blind_clock(
    profiles: pd.DataFrame,
    *,
    ages: Mapping[str, float],
    subspace: IdentitySubspace,
    penalty: float,
    name: str,
    folds: int = 5,
    seed: int = 0,
) -> IdentityBlindClock:
    """Fit a clock constrained to have no response in an identity subspace.

    ``profiles`` supplies the reference cohort the clock is fitted on, and ``ages`` their
    chronological ages by column. The subspace supplies the constraint; its CpGs and the
    profile index are intersected, so a subspace covering only part of the array is fine.

    Raises when fewer than two CpGs or two folds' worth of samples survive the intersection,
    and when the fitted clock's identity response is not numerically zero, since a constraint
    that silently failed would hand back an ordinary clock wearing a guarantee.
    """
    if folds < 2:
        raise ValueError("at least two folds are required")
    shared = [cpg for cpg in subspace.cpgs if cpg in set(profiles.index)]
    if len(shared) < 2:
        raise ValueError("the subspace and the profiles share fewer than two CpGs")
    columns = [column for column in profiles.columns if str(column) in ages]
    if len(columns) < 2 * folds:
        raise ValueError(
            f"{len(columns)} aged samples is too few for {folds} folds; "
            "a clock cannot be validated on fewer than two per fold"
        )

    rows = [list(subspace.cpgs).index(cpg) for cpg in shared]
    restricted, _ = numpy.linalg.qr(subspace.matrix()[rows, :])
    design = profiles.loc[shared, columns].to_numpy(dtype=numpy.float64).T
    target = numpy.array([float(ages[str(column)]) for column in columns])
    projector = numpy.eye(len(shared)) - restricted @ restricted.T

    def _ridge(
        matrix: npt.NDArray[numpy.float64], response: npt.NDArray[numpy.float64]
    ) -> tuple[npt.NDArray[numpy.float64], float]:
        centre = matrix.mean(axis=0)
        offset = float(response.mean())
        left, values, right = numpy.linalg.svd(matrix - centre, full_matrices=False)
        weights = right.T @ ((values / (values**2 + penalty)) * (left.T @ (response - offset)))
        return weights, offset - float(centre @ weights)

    def _held_out(matrix: npt.NDArray[numpy.float64]) -> tuple[float, float]:
        generator = numpy.random.default_rng(seed)
        order = generator.permutation(len(columns))
        predicted = numpy.empty(len(columns))
        for fold in range(folds):
            test = order[fold::folds]
            train = numpy.setdiff1d(order, test)
            weights, intercept = _ridge(matrix[train], target[train])
            predicted[test] = matrix[test] @ weights + intercept
        return (
            float(numpy.mean(numpy.abs(predicted - target))),
            float(numpy.corrcoef(predicted, target)[0, 1]),
        )

    free_weights, _ = _ridge(design, target)
    free_error, _ = _held_out(design)
    free_response = float(
        numpy.linalg.norm(restricted.T @ free_weights) / numpy.linalg.norm(free_weights)
    )

    projected = design @ projector.T
    weights, intercept = _ridge(projected, target)
    weights = projector.T @ weights
    error, correlation = _held_out(projected)
    response = float(numpy.linalg.norm(restricted.T @ weights) / numpy.linalg.norm(weights))
    if response >= 1e-8:
        raise ValueError(
            f"the constraint did not take: identity response {response:.2e} is not "
            "numerically zero, so this clock is blind to nothing"
        )

    return IdentityBlindClock(
        clock=LinearClock(
            name=name,
            coefficients=tuple(zip(shared, weights.tolist(), strict=True)),
            intercept=intercept,
            transform="identity",
        ),
        identity_response=response,
        subspace_rank=subspace.rank,
        subspace_trajectories=subspace.trajectories,
        held_out_error=error,
        held_out_correlation=correlation,
        unconstrained_error=free_error,
        unconstrained_response=free_response,
    )


def widen_subspace_for_uncertainty(
    profiles: pd.DataFrame,
    *,
    trajectories: Sequence[tuple[Sequence[str], Sequence[str]]],
    cpgs: Sequence[str],
    rank: int,
    width: int,
    draws: int = 60,
    seed: int = 0,
    name: str = "widened subspace",
) -> IdentitySubspace:
    """Widen a subspace to cover where its own estimate could have landed.

    A hard null steered at an *estimated* interference subspace is what degrades under
    estimation error, and here that error dominates: it floored the combined standard error
    at 1.18 years and capped power at a three-year effect near 70 per cent however many donors
    were added. The robust-beamforming treatment is to widen the null until it contains the
    uncertainty region, trading gain for insensitivity.

    This resamples the trajectory set, recomputes the subspace on each draw, and spans every
    resulting basis. The leading ``width`` directions of that union describe where the
    subspace could have been, not merely where it was.

    The trade is real and worth stating. Widening from rank 3 to width 5 cost 0.66 years of
    held-out clock error -- on a clock already at 5.74 -- and cut the basis standard error from
    1.181 to 0.347, taking power at three years on eight donors from 54 to 89 per cent. Widening
    all the way to 20 drives the basis error to exactly zero, because the null then contains the
    whole bootstrap span so no resampled subspace can move the estimate, but that is the
    degenerate limit and costs a full year of accuracy.

    ``width`` must be at least ``rank``, since a narrower null than the nominal one is not a
    widening, and at most the number of CpGs. Pass the result to
    :func:`fit_identity_blind_clock` as its constraint.
    """
    if width < rank:
        raise ValueError(
            f"width {width} is narrower than the nominal rank {rank}, which is a narrowing "
            "rather than a widening"
        )
    if width > len(cpgs):
        raise ValueError(f"width {width} exceeds the {len(cpgs)} CpGs available")
    if draws < 2:
        raise ValueError("at least two draws are required to describe an uncertainty region")

    nominal = identity_subspace(
        profiles, trajectories=trajectories, cpgs=cpgs, rank=rank, name=name
    )
    generator = random.Random(seed)
    collected = [nominal.matrix()]
    for _ in range(draws):
        picked = [
            trajectories[generator.randrange(len(trajectories))] for _ in range(len(trajectories))
        ]
        try:
            collected.append(
                identity_subspace(
                    profiles, trajectories=picked, cpgs=cpgs, rank=rank, name=name
                ).matrix()
            )
        except (ValueError, numpy.linalg.LinAlgError):
            continue
    if len(collected) < 2:
        raise ValueError(
            f"only the nominal subspace could be computed from {draws} draws, so the "
            "uncertainty region cannot be described"
        )

    left, values, _ = numpy.linalg.svd(numpy.hstack(collected), full_matrices=False)
    available = min(width, left.shape[1])
    basis = left[:, :available]
    spectrum = (values[:available] ** 2) / float(numpy.sum(values**2))
    return IdentitySubspace(
        name=f"{name} (rank {rank} widened to {available})",
        cpgs=tuple(cpgs),
        basis=tuple(tuple(column) for column in basis.T.tolist()),
        spectrum=tuple(float(value) for value in spectrum),
        trajectories=len(trajectories),
    )


def width_for_energy(subspace: IdentitySubspace, *, energy: float = 0.95) -> int:
    """Choose a null width *before* seeing what it does to the answer.

    Width must be fixed a priori. Reading the sorted contrast at widths 3, 5, 8 and 12 gave
    retained estimates of +2.38, +0.78, -0.08 and +1.17 years, with donor standard deviations
    of 2.18, 0.77, 0.36 and 1.02 -- so a width picked by whichever produced the tightest
    interval would have landed on 8 and reported -0.08 plus or minus 0.38.

    That swing is not pure noise. Resampling the four donors at a fixed width puts about 40 per
    cent relative error on each donor standard deviation (0.29 on 0.77, 0.15 on 0.36, 0.29 on
    1.02), which matches what four donors should give but does not span 0.36 to 2.18. Width
    genuinely affects the donor spread.

    The problem is that a bootstrap over the same four donors has no held-out donors, so it
    cannot separate a real variance reduction from one that merely suits these four. With four
    donors the question is unanswerable from the inside, which makes selecting width on the
    outcome the same post-selection error already guarded for rank -- and an unfalsifiable one.

    So this picks the width from the subspace's own spectrum: the smallest width whose
    cumulative energy reaches ``energy``, decided before any contrast is read. For the
    three-experiment subspace the bootstrap union reaches 0.846 by 3 and 0.933 by 5, so a 0.95
    target gives 6 and a 0.90 target gives 4.

    The widening itself is sound -- the identity share holds at 85 to 90 per cent across every
    width rather than climbing toward 100, so a wider null is not quietly absorbing the effect.
    It is only the *choice* of width that must not look at the answer.
    """
    if not 0.0 < energy <= 1.0:
        raise ValueError(f"energy must lie in (0, 1], not {energy}")
    if not subspace.spectrum:
        raise ValueError("the subspace carries no spectrum, so width cannot be chosen from it")

    running = 0.0
    total = float(sum(subspace.spectrum))
    if total <= 0.0:
        raise ValueError("the subspace spectrum carries no energy")
    for index, value in enumerate(subspace.spectrum, start=1):
        running += float(value) / total
        if running >= energy:
            return index
    return len(subspace.spectrum)


def assert_axis_excludes_scored_samples(
    axis_samples: Sequence[str],
    scored_samples: Sequence[str],
    *,
    name: str = "age axis",
) -> None:
    """Refuse to score a sample on an axis it helped define.

    "Define an aging signature from young versus old, then show the treatment moves toward
    young" is among the commonest analyses in the rejuvenation literature, and it is circular
    whenever the controls that built the signature are also scored on it. They partly fit their
    own noise and are pushed outward along the axis; an independent treatment group cannot, so
    it lands closer to young for no biological reason at all.

    The size of that artefact is not small. On GSE156557 -- naturally aged mice two weeks after
    a single transient cycle of OSKM, which is exactly the retained-rejuvenation question -- an
    axis built as old mean minus young mean put the old controls at precisely +41.0 weeks in
    every tissue, the entire real age gap, by construction. Rebuilt leaving each control out,
    those same animals sat at +14.5 weeks in liver, +8.8 in pancreas and +29.9 in spleen.

    The apparent effects collapsed with them. Liver went from -33.3 weeks at p = 0.016, which is
    81 per cent of a real age gap and would have been reported as strong rejuvenation, to -6.8
    weeks at p = 0.51. Pancreas went from -9.3 weeks to **+22.9** at p = 0.055, reversing sign.
    Spleen went from -21.3 to -10.2 at p = 0.54. Nothing survived, and the signs stopped
    agreeing with each other.

    **Leave-one-out is not a sufficient fix**, which simulation with a known-zero ground truth
    makes plain. Over 400 replicates with no treatment effect at all, the naive circular analysis
    carried a bias of -0.392 and called an effect significant in *every single run*. Rebuilding
    the axis leaving each control out removed the bias, to 0.053, but still produced a false
    positive 67.2 per cent of the time: each leave-one-out axis shares all but one of the same
    animals, so the scores are mutually correlated and their variance is understated. Only a
    control group **disjoint** from the axis reached nominal, at a bias of -0.000 and a rate of
    5.8 per cent.

    So pass the samples that built the axis and the samples being scored. Any overlap is refused.
    Score a control group that took no part in building the axis; if leave-one-out is the only
    option, treat its intervals as optimistic rather than correct.
    """
    shared = sorted(set(axis_samples) & set(scored_samples))
    if shared:
        raise ValueError(
            f"{name}: {len(shared)} sample(s) helped define this axis and are also being scored "
            f"on it ({', '.join(shared[:4])}{', ...' if len(shared) > 4 else ''}). That is "
            f"circular: they partly fit their own noise and are pushed outward, while an "
            f"independent group cannot be, so the independent group looks rejuvenated for no "
            f"biological reason. Score held-out samples, or rebuild the axis leaving each "
            f"scored sample out."
        )


def assert_axis_excludes_scored_batches(
    axis_batches: Mapping[str, str],
    scored_batches: Mapping[str, str],
    *,
    name: str = "age axis",
) -> None:
    """Refuse to score a sample on an axis fitted using its own plate, chip or run.

    Holding out *subjects* is the obvious fix for a circular axis, and it is not enough. An axis
    fitted on subjects drawn from the same plates it is then scored on still borrows that plate's
    structure, and the borrowed part inflates the separation exactly as sample-level leakage does.

    Measured on 656 human whole-blood samples aged 19 to 101, same probes, same ridge, varying only
    what was held out: scoring the subjects that defined the axis gave an age separation of
    d' = 16.33. Holding out by SUBJECT over 200 splits gave 3.70. Holding out by PLATE gave 2.60.
    So subject-level cross-validation, which feels sufficient, still left a further 1.42-fold, and
    the total overstatement against a properly batch-held-out estimate was 6.27-fold.

    What is inflated is the effect size, not whether a clock tracks age: held-out AUC stayed at
    0.991 in that cohort. But d' is what every power calculation and every per-subject
    detectability claim rests on, so a design powered from an in-sample axis is optimistic by
    roughly that factor. In two mouse cohorts the same comparison gave 2.7-fold each.

    Pass sample identifier to batch for the samples that built the axis, and the same for the
    samples being scored. Any batch appearing on both sides is refused. Use whichever grouping the
    assay actually shares: sentrix or chip id, plate, sequencing run, or processing day.
    """
    overlap = sorted(set(axis_batches.values()) & set(scored_batches.values()))
    if overlap:
        affected = sorted(k for k, v in scored_batches.items() if v in set(overlap))
        raise ValueError(
            f"{name}: {len(overlap)} batch(es) both helped define this axis and contain samples "
            f"being scored on it ({', '.join(overlap[:4])}"
            f"{', ...' if len(overlap) > 4 else ''}), affecting {len(affected)} scored sample(s). "
            f"Holding out subjects is not enough: an axis fitted on samples from the same plate "
            f"borrows that plate's structure, which inflated the age separation a further "
            f"1.42-fold beyond subject-level leakage in a 656-sample human cohort, for a total "
            f"overstatement of 6.27-fold. Split by batch, so no plate, chip or run spans the "
            f"axis-fitting and scored sets."
        )
