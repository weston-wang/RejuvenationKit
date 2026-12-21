"""Plan multi-cohort and multi-site studies as weighted graphs.

Treatments tested across separate cohorts (or sites, or batches) are compared
through the arms the cohorts share. If each cohort has its own nuisance level,
the information available about treatment effects is a weighted graph
Laplacian. Treatments are nodes, and every pair of treatments run in the same
cohort is joined by an edge of weight ``n_g n_h / N`` (group sizes over the
cohort total):

    L = sum over cohorts b of [diag(n_b) - n_b n_b^T / N_b]

For any contrast ``c`` (weights summing to zero) the variance of its
least-squares estimate is ``sigma^2 c^T L^+ c``, and for a simple difference
between two treatments that is ``sigma^2`` times the effective resistance between
them, exactly as in an electrical network. A contrast is estimable only if the
treatments it involves are connected. So a cross-cohort comparison is possible
only through a shared arm, and its precision is set by how much current the
shared arms carry.

This turns staged program planning, such as which single agent to repeat
alongside a combination in the next cohort, into a calculation that can be done
before any animal is enrolled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CohortAllocation(BaseModel):
    """Animals per treatment in one cohort, site or batch with its own nuisance level."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    animals: Mapping[str, int]

    @model_validator(mode="after")
    def validate_animals(self) -> CohortAllocation:
        """Require positive group sizes and at least one treatment."""
        if not self.animals:
            raise ValueError("a cohort needs at least one treatment")
        if any(count < 1 for count in self.animals.values()):
            raise ValueError("group sizes must be positive")
        return self


class DesignGraph:
    """Information Laplacian of a block design across cohorts."""

    def __init__(self, cohorts: Sequence[CohortAllocation]) -> None:
        """Build the Laplacian from cohort allocations."""
        if not cohorts:
            raise ValueError("at least one cohort is required")
        names = [item.name for item in cohorts]
        if len(set(names)) != len(names):
            raise ValueError("cohort names must be unique")
        self.cohorts = tuple(cohorts)
        self.treatments = tuple(sorted({name for item in cohorts for name in item.animals}))
        index = {name: position for position, name in enumerate(self.treatments)}
        laplacian = np.zeros((len(self.treatments), len(self.treatments)))
        for cohort in cohorts:
            counts = np.zeros(len(self.treatments))
            for name, count in cohort.animals.items():
                counts[index[name]] = count
            laplacian += np.diag(counts) - np.outer(counts, counts) / counts.sum()
        self.laplacian: npt.NDArray[np.float64] = laplacian
        self._index = index

    def components(self) -> list[set[str]]:
        """Return groups of treatments that can be compared with each other."""
        remaining = set(self.treatments)
        groups: list[set[str]] = []
        while remaining:
            start = remaining.pop()
            component = {start}
            frontier = [start]
            while frontier:
                node = frontier.pop()
                row = self.laplacian[self._index[node]]
                for other in list(remaining):
                    if row[self._index[other]] < 0:
                        remaining.remove(other)
                        component.add(other)
                        frontier.append(other)
            groups.append(component)
        return groups

    def contrast_variance(
        self,
        contrast: Mapping[str, float],
        *,
        residual_variance: float = 1.0,
    ) -> float:
        """Return the variance of the least-squares estimate of a treatment contrast.

        ``contrast`` maps treatment names to weights that sum to zero, for
        example ``{"AB": 1, "A": -1, "B": -1, "control": 1}`` for an interaction.
        Raises if the contrast is not estimable from this design.
        """
        unknown = set(contrast).difference(self.treatments)
        if unknown:
            raise ValueError(f"treatments not in the design: {sorted(unknown)}")
        if abs(sum(contrast.values())) > 1e-9:
            raise ValueError("contrast weights must sum to zero")
        vector = np.zeros(len(self.treatments))
        for name, weight in contrast.items():
            vector[self._index[name]] = weight
        for component in self.components():
            members = [self._index[name] for name in component]
            if abs(vector[members].sum()) > 1e-9:
                raise ValueError(
                    "contrast is not estimable: it compares treatments that no cohort links "
                    f"(separate groups: {[sorted(item) for item in self.components()]})"
                )
        pseudo_inverse = np.linalg.pinv(self.laplacian)
        return float(residual_variance * vector @ pseudo_inverse @ vector)

    def effective_resistance(self, first: str, second: str) -> float:
        """Variance of the difference between two treatments, per unit residual variance."""
        return self.contrast_variance({first: 1.0, second: -1.0})


def interaction_contrast(
    combination: str,
    first: str,
    second: str,
    control: str,
) -> dict[str, float]:
    """Return the 2 x 2 departure-from-additivity contrast weights."""
    names = [combination, first, second, control]
    if len(set(names)) != 4:
        raise ValueError("the four treatments must be distinct")
    return {combination: 1.0, first: -1.0, second: -1.0, control: 1.0}
