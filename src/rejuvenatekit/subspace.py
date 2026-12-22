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

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from rejuvenatekit.reprogramming import LinearClock

__all__ = [
    "IdentitySubspace",
    "SubspaceIdentifiability",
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
