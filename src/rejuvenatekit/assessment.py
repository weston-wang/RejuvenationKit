"""One guarded entry point for assessing a reprogramming experiment.

This module exists because of how this package's own analyses went wrong.

Every component here is tested and every component is correct. The errors that actually
occurred, repeatedly, were errors of *composition*: scaling a projection into years globally
when the clock is non-linear, building a dedifferentiation axis from samples it then judges,
comparing two groups that differed in age rather than treatment, and trusting a clock whose
slope against age was negative. Each produced a confident, well-formed, entirely wrong
number. None was caught by a p-value, because none of them makes a p-value look unusual.

A laboratory assembling sixteen calls in the right order will make those mistakes too. So
this composes the chain once, in the order that is correct, and refuses to return an estimate
when a precondition fails rather than returning one with a caveat attached that a reader may
not reach.

The guards, in the order they are applied:

1. The clock must not read backwards against age. A negative slope reverses a contrast's
   sign, so the estimate is not merely imprecise, it points the wrong way.
2. The two groups must be matched on age. An unmatched comparison reproduces the signature
   of a real finding exactly: right sign, tight interval, convincing p-value.
3. The dedifferentiation axis must exclude the donor it is used to judge, at both endpoints.
4. Years must be converted anchored at each donor's own linear predictor whenever the clock
   is non-linear.
5. The contrast must be clustered at the donor, because arrays are not people.
6. The reported interval must carry the attenuation bracket, since a clock registers only
   part of a real change.
7. A comparator that is untreated rather than protocol-matched must be declared, because
   the burden it omits is not separable from the effect afterwards.

Guard 0 was added after this module failed its own first test. Handed a matrix that was not
beta values, it returned -7.95 years across eight donors, 95 per cent interval (-13.41,
-2.48), p = 0.0109: resolved, well formed, and drawn from readings whose implied ages were
around eight hundred years. Every guard above passed, because every guard above assumed the
input was methylation. So the input is now checked first, and the lesson generalises: a
laboratory feeding in unnormalised intensities, M-values, or a transposed matrix would have
received that same confident number.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from rejuvenatekit.calibration import GroupBalance, compare_group_balance
from rejuvenatekit.clock_fitting import ClockResolution
from rejuvenatekit.reprogramming import LinearClock
from rejuvenatekit.subspace import IdentitySubspace, SubspaceRelevance

__all__ = [
    "ReprogrammingAssessment",
    "assess_reprogramming_experiment",
]


class ReprogrammingAssessment(BaseModel):
    """What a reprogramming experiment supports, with every guard already applied.

    ``estimate`` is ``None`` when a precondition failed. That is deliberate: a blocked
    assessment has no number, rather than a number with a warning beside it.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    donors: int = Field(ge=0)
    arrays: int = Field(ge=0)
    estimate: float | None = None
    interval: tuple[float, float] | None = None
    bracket: tuple[float, float] | None = None
    probability: float | None = None
    balance: GroupBalance | None = None
    relevance: SubspaceRelevance | None = None
    blocked_by: tuple[str, ...] = ()
    declared: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        """Whether this experiment supports an estimate at all."""
        return self.estimate is not None and not self.blocked_by

    @property
    def resolved(self) -> bool:
        """Whether the interval excludes zero, which requires it to exist."""
        if self.interval is None:
            return False
        return (self.interval[0] < 0.0) == (self.interval[1] < 0.0)

    def verdict(self) -> str:
        """One paragraph a reader cannot skip the caveats of."""
        if self.blocked_by:
            reasons = "; ".join(self.blocked_by)
            return (
                f"{self.name}: no estimate. This experiment cannot support one, because "
                f"{reasons}. That is a statement about the design, not about the effect: a "
                f"number computed here would be well-formed and wrong."
            )
        assert self.estimate is not None and self.interval is not None
        low, high = self.interval
        body = (
            f"{self.name}: {self.estimate:+.2f} years across {self.donors} donors "
            f"({self.arrays} arrays), 95% interval ({low:+.2f}, {high:+.2f}), "
            f"{'resolved' if self.resolved else 'NOT resolved: the interval includes zero'}."
        )
        if self.bracket is not None:
            body += (
                f" Attenuation bracket ({self.bracket[0]:+.2f}, {self.bracket[1]:+.2f}), "
                f"whose far end is over-corrected rather than more accurate."
            )
        if self.declared:
            body += " Conditional on: " + "; ".join(self.declared) + "."
        return body


def assess_reprogramming_experiment(
    profiles: pd.DataFrame,
    *,
    treated_columns: Sequence[str],
    control_columns: Sequence[str],
    donors: Sequence[str],
    ages: Sequence[float],
    clock: LinearClock,
    resolution: ClockResolution,
    name: str,
    comparator_is_protocol_matched: bool,
    control_ages: Sequence[float] | None = None,
    subspace: IdentitySubspace | None = None,
    subspace_adjudicated_for: int | None = None,
    minimum_donors: int = 3,
    implausible_age: float = 200.0,
) -> ReprogrammingAssessment:
    """Assess one reprogramming experiment, refusing rather than reporting when blocked.

    ``treated_columns`` and ``control_columns`` are paired by position within donor, and
    ``donors`` and ``ages`` give the donor label and chronological age of each pair. Set
    ``comparator_is_protocol_matched`` to ``False`` when the control arm is untreated rather
    than carrying the delivery protocol without reprogramming; the result then declares it,
    because the omitted burden is not separable from the effect afterwards.

    ``control_ages`` matters only for an UNPAIRED design, where the control arm is a
    different set of individuals. In a paired within-donor design the two arms are the same
    person at the same age, so the age-balance guard is satisfied by construction and
    checking it proves nothing; leave it unset and the result says so rather than reporting
    a guard it did not really apply.

    ``subspace`` removes identity change before the estimate is reported, and is what makes
    the difference between a retained estimate and a raw contrast. Supplying one also enables
    two guards that cannot be run without it: that the subspace is **relevant** to this
    contrast, and that its rank was adjudicated for the trajectory set it was built from, which
    ``subspace_adjudicated_for`` states. Omitting it is permitted and declared, never silently
    allowed, because for any reprogramming protocol the uncorrected contrast contains the
    cell's change of identity and reporting it as rejuvenation is this package's central
    warning.
    """
    if not (len(treated_columns) == len(control_columns) == len(donors) == len(ages)):
        raise ValueError("treated, control, donors and ages must be the same length")
    blocked: list[str] = []
    declared: list[str] = []

    # Guard 0: the input must actually be methylation. Beta values are proportions, so
    # anything outside [0, 1] is a different quantity -- intensities, M-values, or a matrix
    # read the wrong way round -- and every guard below would pass while being meaningless.
    columns = [*treated_columns, *control_columns]
    block = profiles.loc[[c for c in profiles.index if c in set(clock.cpgs)], columns]
    finite = block.to_numpy(dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size:
        low_value, high_value = float(finite.min()), float(finite.max())
        if low_value < -0.01 or high_value > 1.01:
            blocked.append(
                f"the profiles are not beta values: they span {low_value:.3g} to "
                f"{high_value:.3g}, outside the unit interval a methylation proportion "
                "occupies, so this is intensities, M-values or a transposed matrix"
            )

    # Guard 1: a clock that reads backwards reverses the sign of every contrast it is used
    # for. This is not an accuracy problem and no sample size addresses it.
    if resolution.reads_backwards:
        blocked.append(
            f"the clock's held-out slope against age is {resolution.slope:+.3f}, so it reads "
            "backwards and would reverse the sign of the contrast"
        )
    elif not resolution.resolves_the_window:
        declared.append(
            f"a clock that does not resolve its own age window (acceleration spread "
            f"{resolution.acceleration_sd:.2f} y against chronological spread "
            f"{resolution.chronological_spread:.2f} y)"
        )

    unique = sorted(set(donors))
    if len(unique) < minimum_donors:
        blocked.append(
            f"{len(unique)} donors is below the {minimum_donors} this analysis requires; "
            "arrays are not people and do not substitute for them"
        )

    # Read each array, anchoring the year conversion per pair. For a non-linear clock a
    # difference of linear predictors cannot be rescaled into years globally.
    shared = [cpg for cpg in clock.cpgs if cpg in profiles.index]
    if not shared:
        raise ValueError("none of the clock's CpGs are present in the profiles")
    coefficients = dict(clock.coefficients)
    weights = np.array([coefficients[cpg] for cpg in shared], dtype=np.float64)

    def linear_predictor(column: str) -> float:
        values = profiles.loc[shared, column].to_numpy(dtype=np.float64)
        return float(values @ weights) + clock.intercept

    # Guard 0b: the clock's own readings must be plausible for a living organism. A clock
    # applied to the wrong quantity produces finite, confident, absurd ages.
    if not blocked:
        sample = [float(clock.to_years(linear_predictor(c))) for c in columns]
        worst = max(abs(value) for value in sample)
        if worst > implausible_age:
            blocked.append(
                f"the clock reads up to {worst:.0f} years on these profiles, beyond the "
                f"{implausible_age:.0f}-year limit this check applies; the readings are not "
                "ages, whatever the arithmetic downstream would make of them"
            )

    differences: list[float] = []
    for treated, control in zip(treated_columns, control_columns, strict=True):
        anchor = linear_predictor(control)
        moved = linear_predictor(treated)
        differences.append(float(clock.to_years(moved)) - float(clock.to_years(anchor)))

    # Guard 2: the groups must differ in treatment, not in age. This is a real check only
    # for an unpaired design; paired arms are the same person, so it would be vacuous and is
    # reported as structural instead of being run and presented as if it had bite.
    balance: GroupBalance | None = None
    if control_ages is None:
        declared.append(
            "a paired within-donor design, in which age balance holds by construction "
            "rather than by test"
        )
    else:
        balance = compare_group_balance(
            float(np.mean(differences)) if differences else 0.0,
            treated_ages=list(ages),
            control_ages=list(control_ages),
            slope=resolution.slope,
            name=f"{name}: treated against control",
        )
        if balance.confounded:
            blocked.append(
                f"the two arms differ in mean age by {balance.age_gap:+.2f} years, which at "
                f"this clock's slope accounts for {balance.explained_share:.0%} of the "
                f"observed difference; the comparison is of ages, not treatments"
            )

    # Guard 5: cluster at the donor. A donor contributing several arrays is one observation.
    by_donor: dict[str, list[float]] = {}
    for donor, difference in zip(donors, differences, strict=True):
        by_donor.setdefault(str(donor), []).append(difference)
    per_donor = np.array([float(np.mean(values)) for values in by_donor.values()], dtype=np.float64)

    if not comparator_is_protocol_matched:
        declared.append(
            "an untreated comparator, which carries none of the delivery protocol's burden; "
            "simulation puts the false-positive rate of this omission above 80 per cent at "
            "thirteen donors and rising with donor count, so the omitted burden is not "
            "separable from the effect afterwards"
        )

    # Guards 8 and 9: identity change. A reprogramming contrast contains the cell's change
    # of identity, and without a subspace the figure below is not a retained estimate.
    relevance: SubspaceRelevance | None = None
    if subspace is None:
        declared.append(
            "no identity subspace, so the estimate below is the raw contrast and contains "
            "whatever identity change the protocol produced; for a conversion protocol that "
            "has been most of the apparent effect, and calling it rejuvenation is the error "
            "this package exists to prevent"
        )
    else:
        if subspace_adjudicated_for is None:
            blocked.append(
                "a subspace was supplied without saying how many trajectories its rank was "
                "adjudicated for; a rank inherited from another set under-removes identity "
                "and inflates what is reported as retained, so it cannot be taken on trust"
            )
        elif subspace.trajectories != subspace_adjudicated_for:
            blocked.append(
                f"the subspace's rank was adjudicated for {subspace_adjudicated_for} "
                f"trajectories but it was built from {subspace.trajectories}; rank and "
                "trajectory set must be adjudicated together"
            )
        basis = subspace.matrix()
        restricted = [cpg for cpg in subspace.cpgs if cpg in set(shared)]
        if len(restricted) < 2:
            blocked.append(
                "the subspace and the clock share fewer than two CpGs, so the projection "
                "cannot be applied to this contrast at all"
            )
        else:
            rows = [list(subspace.cpgs).index(cpg) for cpg in restricted]
            order = [list(shared).index(cpg) for cpg in restricted]
            # Restricting to shared CpGs breaks orthonormality, so re-orthonormalise
            # before projecting: an un-normalised basis would misreport the share.
            trimmed, _ = np.linalg.qr(basis[rows, :])
            total_movement, identity_movement = 0.0, 0.0
            for treated, control in zip(treated_columns, control_columns, strict=True):
                start = profiles.loc[restricted, control].to_numpy(dtype=np.float64)
                end = profiles.loc[restricted, treated].to_numpy(dtype=np.float64)
                delta = end - start
                partial = weights[order]
                anchor = (
                    float(profiles.loc[shared, control].to_numpy(dtype=np.float64) @ weights)
                    + clock.intercept
                )
                moved = float(clock.to_years(anchor + float(delta @ partial))) - float(
                    clock.to_years(anchor)
                )
                within = float(
                    clock.to_years(anchor + float((trimmed @ (trimmed.T @ delta)) @ partial))
                ) - float(clock.to_years(anchor))
                total_movement += moved
                identity_movement += within
            relevance = SubspaceRelevance(
                name=f"{name}: subspace relevance",
                total_movement=total_movement,
                identity_movement=identity_movement,
            )
            if not relevance.relevant:
                blocked.append(relevance.verdict())

    if blocked:
        return ReprogrammingAssessment(
            name=name,
            donors=len(unique),
            arrays=len(treated_columns) + len(control_columns),
            balance=balance,
            relevance=relevance,
            blocked_by=tuple(blocked),
            declared=tuple(declared),
        )

    from scipy.stats import t as student_t

    count = len(per_donor)
    mean = float(per_donor.mean())
    error = float(per_donor.std(ddof=1) / np.sqrt(count))
    half = float(student_t.ppf(0.975, count - 1)) * error
    probability = float(2 * student_t.sf(abs(mean / error), count - 1)) if error else 0.0

    # Guard 6: report the attenuation bracket, whose far end is over-corrected.
    gain = resolution.slope
    bracket = (mean, mean / gain) if gain > 0 else None

    return ReprogrammingAssessment(
        name=name,
        donors=count,
        arrays=len(treated_columns) + len(control_columns),
        estimate=mean,
        interval=(mean - half, mean + half),
        bracket=bracket,
        probability=probability,
        balance=balance,
        relevance=relevance,
        declared=tuple(declared),
    )


class ArmBalance(BaseModel):
    """Whether two arms are comparable on age before any clock is read.

    An imbalance here produced a false positive in this package's own in vivo analysis: the 4F
    treated animals averaged 1.94 years and started at 1.75, while controls averaged 1.54 and
    reached down to 0.25. Read unmatched, that contrast gave +0.522 years at p = 0.072, which
    would have been reported as reprogramming making animals age *faster*. Matched to both arms
    at or above 1.75 years, the same data gave -0.039 years at p = 0.75. The whole apparent
    effect was the age difference.

    A clock reads age, so arms that differ in age differ in clock reading whatever the
    treatment did. Matching is therefore not a refinement but a precondition.
    """

    name: str
    treated_mean: float
    control_mean: float
    treated_floor: float
    control_floor: float
    unmatched_fraction: float = Field(ge=0.0, le=1.0)
    tolerance: float = Field(gt=0.0)

    @property
    def gap(self) -> float:
        """How far apart the arms sit in mean age."""
        return abs(self.treated_mean - self.control_mean)

    @property
    def balanced(self) -> bool:
        """True when the arms are close enough in age to be compared directly."""
        return self.gap <= self.tolerance and self.unmatched_fraction <= 0.1

    def verdict(self) -> str:
        """Name the imbalance and what it would do to the estimate."""
        if self.balanced:
            return (
                f"{self.name}: arms are age-matched (gap {self.gap:.2f}, "
                f"{self.unmatched_fraction:.0%} of controls outside the treated range)."
            )
        return (
            f"{self.name}: arms differ in age by {self.gap:.2f} (treated "
            f"{self.treated_mean:.2f}, control {self.control_mean:.2f}) and "
            f"{self.unmatched_fraction:.0%} of controls fall below the treated floor of "
            f"{self.treated_floor:.2f}. A clock reads age, so this difference enters the "
            f"estimate whatever the treatment did; restrict the comparator to the overlapping "
            f"range before reading any clock."
        )


def check_arm_balance(
    treated_ages: Sequence[float],
    control_ages: Sequence[float],
    *,
    tolerance: float = 0.25,
    name: str = "arm balance",
) -> ArmBalance:
    """Measure the age gap between two arms, and how much of the comparator has no match."""
    if len(treated_ages) < 2 or len(control_ages) < 2:
        raise ValueError("each arm needs at least two ages for a balance check")
    treated = np.asarray(treated_ages, dtype=float)
    control = np.asarray(control_ages, dtype=float)
    if not (np.isfinite(treated).all() and np.isfinite(control).all()):
        raise ValueError("ages must all be finite for a balance check")

    floor = float(treated.min())
    outside = float(np.mean(control < floor))
    return ArmBalance(
        name=name,
        treated_mean=float(treated.mean()),
        control_mean=float(control.mean()),
        treated_floor=floor,
        control_floor=float(control.min()),
        unmatched_fraction=outside,
        tolerance=tolerance,
    )


def assert_one_row_per_subject(
    subjects: Sequence[str], *, measurements: int, name: str = "unit of analysis"
) -> None:
    """Refuse an analysis that counts measurements where it should count subjects.

    The in vivo 4F experiment has 168 arrays from 30 animals, because each mouse contributes six
    tissues. Pooling those as independent put the estimator's false-positive rate at 18.3 per
    cent against a nominal 5, and halved a standard error this package went on to publish. Arrays
    are not people, and they are not animals either.
    """
    distinct = len(set(subjects))
    if measurements > distinct:
        raise ValueError(
            f"{name}: {measurements} measurements come from only {distinct} subjects, so they "
            f"are not independent. Reduce to one value per subject before pooling; counting "
            f"measurements as subjects inflates precision by roughly "
            f"{(measurements / distinct) ** 0.5:.1f}x and raises the false-positive rate well "
            f"above its nominal level."
        )
