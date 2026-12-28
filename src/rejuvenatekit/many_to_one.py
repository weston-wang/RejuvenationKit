"""Compare several treatment arms with one shared control group.

Testing k arms against one control with separate t-tests inflates the chance of
at least one false positive (16.5% in simulation for four arms of eight animals against
twelve controls, at alpha 0.05), and the
comparisons are correlated because they share the control mean. Dunnett's
procedure accounts for both and gives simultaneous confidence intervals. The
computation is delegated to ``scipy.stats.dunnett``; this module adds the
study-facing result type and allocation planning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import sqrt
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import dunnett


class ArmComparison(BaseModel):
    """One arm's difference from control with simultaneous inference."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    arm: str = Field(min_length=1)
    subjects: int = Field(ge=2)
    clusters: int | None = Field(default=None, ge=2)
    mean_difference: float
    confidence_interval: tuple[float, float]
    adjusted_p_value: float = Field(ge=0, le=1)


class ManyToOneResult(BaseModel):
    """Dunnett comparisons of every arm with the shared control."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    control_label: str
    control_subjects: int = Field(ge=2)
    control_clusters: int | None = Field(default=None, ge=2)
    confidence_level: float = Field(gt=0, lt=1)
    alternative: Literal["two-sided", "less", "greater"]
    comparisons: tuple[ArmComparison, ...] = Field(min_length=1)
    cluster_unit: str | None = None
    balanced_clusters: bool | None = None
    method: str = "Dunnett simultaneous inference (scipy.stats.dunnett), pooled variance"


class SharedControlAllocation(BaseModel):
    """Animals per treatment arm and in the control group for a fixed total."""

    model_config = ConfigDict(frozen=True)

    treatment_arms: int = Field(ge=1)
    total_animals: int = Field(ge=4)
    per_treatment_arm: int = Field(ge=2)
    control_animals: int = Field(ge=2)
    unused_animals: int = Field(ge=0)
    variance_relative_to_equal_allocation: float = Field(gt=0)


def _cluster_means(
    values: npt.NDArray[np.float64], labels: Sequence[str], group: str
) -> tuple[npt.NDArray[np.float64], list[int]]:
    """Collapse a group's observations to one mean per cluster."""
    if len(labels) != len(values):
        raise ValueError(f"group {group!r} needs one cluster label per observation")
    order: list[str] = []
    buckets: dict[str, list[float]] = {}
    for label, value in zip(labels, values, strict=True):
        if not str(label).strip():
            raise ValueError(f"group {group!r} has a blank cluster label")
        if label not in buckets:
            buckets[label] = []
            order.append(label)
        buckets[label].append(float(value))
    if len(order) < 2:
        raise ValueError(
            f"group {group!r} has {len(order)} cluster(s); clustered inference needs at least two"
        )
    means = np.asarray([float(np.mean(buckets[label])) for label in sorted(order)])
    sizes = [len(buckets[label]) for label in sorted(order)]
    return means, sizes


def compare_arms_to_control(
    arms: Mapping[str, Sequence[float]],
    control: Sequence[float],
    *,
    control_label: str = "control",
    confidence_level: float = 0.95,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    clusters: Mapping[str, Sequence[str]] | None = None,
    control_clusters: Sequence[str] | None = None,
    cluster_unit: str = "cage",
    random_seed: int = 0,
) -> ManyToOneResult:
    """Compare each arm's mean with the shared control using Dunnett's procedure.

    Intervals are simultaneous: with 95% confidence, all of them cover their true
    differences together. ``random_seed`` fixes the numerical integration scipy uses for
    the multivariate t distribution.

    Dunnett's procedure assumes independent observations. Where treatment is given in food
    or water it is assigned to whole cages, and cage-mates are not independent: a nominal
    5% familywise error then runs far above 5%, for the same reason measured for factorial
    interactions in :mod:`rejuvenatekit.combinations`. Pass ``clusters`` and
    ``control_clusters``, one label per observation, and the comparison is made on cluster
    means. With equal cluster sizes that is exact rather than approximate -- the cluster
    means are independent within an arm, with variance ``sigma^2 (1 + (m-1) rho) / m`` --
    and the test then carries cluster-level degrees of freedom.

    Unequal cluster sizes are allowed and reported in ``balanced_clusters``, but the
    unweighted cluster mean is then no longer the minimum-variance estimate of the arm
    mean, and the pooled-variance assumption across groups is approximate.
    """
    if not arms:
        raise ValueError("at least one treatment arm is required")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie in (0, 1)")
    if (clusters is None) != (control_clusters is None):
        raise ValueError("clusters and control_clusters must be given together")
    samples = {name: np.asarray(values, dtype=np.float64) for name, values in arms.items()}
    reference = np.asarray(control, dtype=np.float64)
    for name, values in (*samples.items(), (control_label, reference)):
        if values.ndim != 1 or len(values) < 2:
            raise ValueError(f"group {name!r} needs at least two observations")
        if not np.isfinite(values).all():
            raise ValueError(f"group {name!r} contains non-finite values")

    subject_counts = {name: len(values) for name, values in samples.items()}
    control_subjects = len(reference)
    cluster_counts: dict[str, int] | None = None
    control_cluster_count: int | None = None
    balanced: bool | None = None
    if clusters is not None and control_clusters is not None:
        missing = set(samples).difference(clusters)
        if missing:
            raise ValueError(f"cluster labels are missing for arms: {sorted(missing)}")
        extra = set(clusters).difference(samples)
        if extra:
            raise ValueError(f"cluster labels name unknown arms: {sorted(extra)}")
        sizes: list[int] = []
        tested: dict[str, npt.NDArray[np.float64]] = {}
        cluster_counts = {}
        for name, values in samples.items():
            means, group_sizes = _cluster_means(values, clusters[name], name)
            tested[name] = means
            cluster_counts[name] = len(means)
            sizes.extend(group_sizes)
        control_means, control_sizes = _cluster_means(reference, control_clusters, control_label)
        sizes.extend(control_sizes)
        control_cluster_count = len(control_means)
        balanced = len(set(sizes)) == 1
        samples = tested
        reference = control_means

    result = dunnett(
        *samples.values(),
        control=reference,
        alternative=alternative,
        random_state=np.random.default_rng(random_seed),
    )
    interval = result.confidence_interval(confidence_level)
    comparisons = tuple(
        ArmComparison(
            arm=name,
            subjects=subject_counts[name],
            clusters=cluster_counts[name] if cluster_counts is not None else None,
            mean_difference=float(values.mean() - reference.mean()),
            confidence_interval=(float(interval.low[index]), float(interval.high[index])),
            adjusted_p_value=float(min(max(result.pvalue[index], 0.0), 1.0)),
        )
        for index, (name, values) in enumerate(samples.items())
    )
    method = (
        "Dunnett simultaneous inference (scipy.stats.dunnett), pooled variance"
        if cluster_counts is None
        else f"Dunnett simultaneous inference on {cluster_unit} means, pooled variance"
    )
    return ManyToOneResult(
        control_label=control_label,
        control_subjects=control_subjects,
        control_clusters=control_cluster_count,
        confidence_level=confidence_level,
        alternative=alternative,
        comparisons=comparisons,
        cluster_unit=cluster_unit if cluster_counts is not None else None,
        balanced_clusters=balanced,
        method=method,
    )


def recommend_shared_control_allocation(
    total_animals: int,
    treatment_arms: int,
) -> SharedControlAllocation:
    """Split a fixed number of animals between k arms and one shared control.

    Each arm-versus-control difference has variance proportional to
    ``1/n_arm + 1/n_control``. With ``n_control = total - k * n_arm``, the minimum
    is near ``n_control = sqrt(k) * n_arm``. This searches the integer allocations
    exactly and reports the variance relative to an equal split of the animals
    across all ``k + 1`` groups.
    """
    if treatment_arms < 1:
        raise ValueError("treatment_arms must be at least one")
    if total_animals < 2 * (treatment_arms + 1):
        raise ValueError("need at least two animals in every group")
    best: tuple[float, int, int] | None = None
    for per_arm in range(2, total_animals // treatment_arms + 1):
        control = total_animals - treatment_arms * per_arm
        if control < 2:
            break
        variance = 1 / per_arm + 1 / control
        if best is None or variance < best[0] - 1e-15:
            best = (variance, per_arm, control)
    assert best is not None
    equal = total_animals // (treatment_arms + 1)
    equal_variance = 2 / equal
    variance, per_arm, control = best
    return SharedControlAllocation(
        treatment_arms=treatment_arms,
        total_animals=total_animals,
        per_treatment_arm=per_arm,
        control_animals=control,
        unused_animals=total_animals - treatment_arms * per_arm - control,
        variance_relative_to_equal_allocation=variance / equal_variance,
    )


def square_root_rule_ratio(treatment_arms: int) -> float:
    """Return the continuous optimum ratio of control to per-arm animals, √k."""
    if treatment_arms < 1:
        raise ValueError("treatment_arms must be at least one")
    return sqrt(treatment_arms)
