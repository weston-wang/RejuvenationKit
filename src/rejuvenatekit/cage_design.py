"""Sample-size planning when treatment is assigned to whole cages or litters.

Animals that share a cage share food, microbiota, handling and position on the rack, so their
outcomes are correlated. With ``m`` animals per cage and intraclass correlation ``rho``, the
variance of an arm mean is ``sigma^2 (1 + (m - 1) rho) / (G m)`` for ``G`` cages: the design
effect ``1 + (m - 1) rho`` inflates the variance, and the analysis has ``2G - 2`` degrees of
freedom, not ``2Gm - 2``. As ``m`` grows the variance approaches ``sigma^2 rho / G``, so beyond
a few animals per cage only more cages buy precision.
"""

from __future__ import annotations

from math import sqrt

from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import nct
from scipy.stats import t as student_t


class CageDesign(BaseModel):
    """Smallest cage-randomized two-arm design reaching the target power."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    cages_per_arm: int = Field(ge=2)
    animals_per_cage: int = Field(ge=1)
    animals_per_arm: int = Field(ge=2)
    design_effect: float = Field(ge=1)
    effective_animals_per_arm: float = Field(gt=0)
    power: float = Field(ge=0, le=1)
    degrees_of_freedom: int = Field(ge=2)


def design_effect(animals_per_cage: int, intraclass_correlation: float) -> float:
    """Return the variance inflation ``1 + (m - 1) rho`` of an arm mean."""
    if animals_per_cage < 1:
        raise ValueError("animals_per_cage must be at least 1")
    if not 0 <= intraclass_correlation <= 1:
        raise ValueError("intraclass_correlation must lie in [0, 1]")
    return 1 + (animals_per_cage - 1) * intraclass_correlation


def cage_randomized_power(
    *,
    cages_per_arm: int,
    animals_per_cage: int,
    standardized_effect: float,
    intraclass_correlation: float,
    alpha: float = 0.05,
) -> float:
    """Exact power of a two-sided t test on cage means with equal cage sizes.

    ``standardized_effect`` is the treated-minus-control difference divided by the total
    animal-level standard deviation. The test statistic is the two-sample t on cage means,
    which is exact for equal cage sizes under normality.
    """
    if cages_per_arm < 2:
        raise ValueError("cages_per_arm must be at least 2")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    inflation = design_effect(animals_per_cage, intraclass_correlation)
    degrees_of_freedom = 2 * cages_per_arm - 2
    noncentrality = standardized_effect / sqrt(2 * inflation / (cages_per_arm * animals_per_cage))
    critical = float(student_t.ppf(1 - alpha / 2, degrees_of_freedom))
    return float(
        nct.sf(critical, degrees_of_freedom, noncentrality)
        + nct.cdf(-critical, degrees_of_freedom, noncentrality)
    )


def recommend_cages_per_arm(
    *,
    animals_per_cage: int,
    standardized_effect: float,
    intraclass_correlation: float,
    alpha: float = 0.05,
    target_power: float = 0.8,
    maximum_cages_per_arm: int = 10_000,
) -> CageDesign:
    """Return the fewest cages per arm whose exact power reaches ``target_power``."""
    if standardized_effect == 0:
        raise ValueError("standardized_effect must be nonzero")
    if not 0 < target_power < 1:
        raise ValueError("target_power must lie in (0, 1)")
    inflation = design_effect(animals_per_cage, intraclass_correlation)
    for cages in range(2, maximum_cages_per_arm + 1):
        power = cage_randomized_power(
            cages_per_arm=cages,
            animals_per_cage=animals_per_cage,
            standardized_effect=standardized_effect,
            intraclass_correlation=intraclass_correlation,
            alpha=alpha,
        )
        if power >= target_power:
            animals = cages * animals_per_cage
            return CageDesign(
                cages_per_arm=cages,
                animals_per_cage=animals_per_cage,
                animals_per_arm=animals,
                design_effect=inflation,
                effective_animals_per_arm=animals / inflation,
                power=power,
                degrees_of_freedom=2 * cages - 2,
            )
    raise ValueError("target power is not reachable within maximum_cages_per_arm")


class FactorialCageDesign(BaseModel):
    """Smallest cage-randomized two-by-two design reaching the target power."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    cages_per_cell: int = Field(ge=2)
    animals_per_cage: int = Field(ge=1)
    animals_per_cell: int = Field(ge=2)
    design_effect: float = Field(ge=1)
    effective_animals_per_cell: float = Field(gt=0)
    power: float = Field(ge=0, le=1)
    degrees_of_freedom: int = Field(ge=4)


def cage_randomized_factorial_power(
    *,
    cages_per_cell: int,
    animals_per_cage: int,
    standardized_interaction: float,
    intraclass_correlation: float,
    alpha: float = 0.05,
) -> float:
    """Exact power of the two-by-two interaction test when cages are assigned to cells.

    The interaction contrast is ``mean(11) - mean(10) - mean(01) + mean(00)``, so it adds
    the variance of four cell means rather than two: its standard error is
    ``2 sigma sqrt(D / (G m))`` for ``G`` cages of ``m`` animals per cell and design effect
    ``D = 1 + (m - 1) rho``. That is twice the standard error of a single arm contrast at
    the same cost, which is why an interaction is the expensive estimand in a cage-housed
    study and why borrowing a control from an earlier cohort is tempting and wrong
    (see :mod:`rejuvenatekit.design_graph`).

    Degrees of freedom are ``4G - 4``, counted in cages. With ``m = 1`` this reduces
    exactly to the unclustered planner in :mod:`rejuvenatekit.combinations`.

    ``standardized_interaction`` is the target interaction divided by the total
    animal-level standard deviation.
    """
    if cages_per_cell < 2:
        raise ValueError("cages_per_cell must be at least 2")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    inflation = design_effect(animals_per_cage, intraclass_correlation)
    degrees_of_freedom = 4 * cages_per_cell - 4
    standard_error = 2 * sqrt(inflation / (cages_per_cell * animals_per_cage))
    noncentrality = abs(standardized_interaction) / standard_error
    critical = float(student_t.ppf(1 - alpha / 2, degrees_of_freedom))
    return float(
        nct.sf(critical, degrees_of_freedom, noncentrality)
        + nct.cdf(-critical, degrees_of_freedom, noncentrality)
    )


def recommend_cages_per_cell(
    *,
    animals_per_cage: int,
    standardized_interaction: float,
    intraclass_correlation: float,
    alpha: float = 0.05,
    target_power: float = 0.8,
    maximum_cages_per_cell: int = 10_000,
) -> FactorialCageDesign:
    """Return the fewest cages per cell whose exact interaction power reaches the target."""
    if standardized_interaction == 0:
        raise ValueError("standardized_interaction must be nonzero")
    if not 0 < target_power < 1:
        raise ValueError("target_power must lie in (0, 1)")
    inflation = design_effect(animals_per_cage, intraclass_correlation)
    for cages in range(2, maximum_cages_per_cell + 1):
        power = cage_randomized_factorial_power(
            cages_per_cell=cages,
            animals_per_cage=animals_per_cage,
            standardized_interaction=standardized_interaction,
            intraclass_correlation=intraclass_correlation,
            alpha=alpha,
        )
        if power >= target_power:
            animals = cages * animals_per_cage
            return FactorialCageDesign(
                cages_per_cell=cages,
                animals_per_cage=animals_per_cage,
                animals_per_cell=animals,
                design_effect=inflation,
                effective_animals_per_cell=animals / inflation,
                power=power,
                degrees_of_freedom=4 * cages - 4,
            )
    raise ValueError("target power is not reachable within maximum_cages_per_cell")
