"""One dog, not an average dog.

The catalog number for an agent is a percentage of median lifespan for a dog that starts
a full adult course and whose mortality divides by cause the way the average dog's does.
No real dog is that dog. This module turns six facts about an animal into its own numbers:

* **age at start**, through a mortality curve, because an intervention cannot undo the
  damage already carried at the age it begins;
* **breed size**, through the mix of causes it will die of, because an agent is only
  credited for the causes it acts on;
* **biological age**, which displaces calendar age on the same curve;
* **existing conditions**, which have already spent part of an organ's reserve and so
  lower the threshold at which the next insult shows;
* **drug handling**, the MDR1 deletion and competition for CYP3A clearance, which change
  the blood level at the same dose and therefore move benefit and harm together;
* **sex**, as an exposure difference measured in mice and flagged as weak.

The start-age model is the part worth reading. Survival follows a Gompertz curve, hazard
rising exponentially with age, whose shape constant is fitted to the shape of a control
survival curve rather than assumed. An intervention can act in two ways that are easy to
confuse: it can **slow the rate**, so the hazard climbs more gently from the day it starts,
or it can **cut the level**, multiplying the hazard from that day. They differ exactly
where it matters here. Rate slowing pays less the later it starts, because less of the
climb is left to slow; a level cut pays nearly the same at any age, because it does not
care how much climbing has already happened.

The late-start mouse trials are the only data that separate them, and they barely do:
rapamycin from 9 months gained 10% in males and 18% in females
(`PMID 20974732 <https://doi.org/10.1093/gerona/glq178>`_) and from 600 days gained 9% and
14% at 90% mortality (`PMID 19587680 <https://doi.org/10.1038/nature08221>`_). Fitted to
the early result, the pure rate model predicts 7.0% and 12.5% late and the pure level model
7.3% and 13.2%; both are close and the sum of squares barely moves across the whole mixture.
So this module reports a **band** between the two structures rather than one curve, and the
band is the honest width of the answer for a dog that starts late.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, fsolve

from rejuvenatekit.synergy.toxicity import AgentToxicity, OrganRisk, hazard_from_moe

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

__all__ = [
    "CANCER_HAZARD_RATE",
    "GOMPERTZ_SHAPE",
    "INTERMITTENT_SCHEDULES",
    "REFERENCE_START_FRACTION",
    "Dog",
    "Gompertz",
    "IndividualFactors",
    "StartAgeBand",
    "TwoComponentMortality",
    "cancer_hazard_multiplier_for_share",
    "cause_weight",
    "exposure_multiplier",
    "individual_risks",
    "lifespan_percent_from_cancer_change",
    "non_cancer_hazard",
    "start_age_band",
    "time_above_threshold_margin",
]

# Agents given on a schedule rather than every day, with the blood half-life that decides
# how much of the interval is spent near the peak. Rapamycin's dog figure is a measured
# terminal half-life of 38.7 hours after a single 0.1 mg/kg oral dose (PMID 26709938,
# doi 10.2460/ajvr.77.1.65), which is why a weekly schedule is not simply a seventh of a
# daily one.
INTERMITTENT_SCHEDULES: dict[str, tuple[float, float]] = {
    "142-rapamycin": (168.0, 38.7),
}

# Gompertz shape, as the product of the hazard's exponential rate and the median lifespan.
# Fitted to the shape of a control survival curve, the ratio of the age at 90% mortality to
# the median (1150 days over 850 in UM-HET3 controls), not assumed. The same constant is
# carried to dogs on the usual assumption that the rate of ageing scales inversely with
# lifespan, which puts the mortality doubling time of a 14-year breed at 2.9 years: close
# to the figure usually quoted for dogs, which is a check rather than an input.
GOMPERTZ_SHAPE = 3.33

# How fast the cancer hazard climbs in dogs, per year: a doubling every 1.73 years, from
# the Agria insurance cohort's log-slope of 0.4006 over 353,125 dogs. It is steeper than
# the all-cause climb, which is why one curve times a fixed cancer share cannot describe
# both: see :class:`TwoComponentMortality`.
CANCER_HAZARD_RATE = 0.4006

# Where on the lifespan the catalog's percentages are anchored: the 9-month start in the
# mouse trials that the lifespan scale is fitted against, as a fraction of median lifespan.
REFERENCE_START_FRACTION = 0.32


@dataclass(frozen=True)
class Gompertz:
    """Mortality rising exponentially with age, fixed by a median lifespan alone."""

    median_years: float
    shape: float = GOMPERTZ_SHAPE

    @property
    def rate(self) -> float:
        """How fast the hazard climbs, per year."""
        return self.shape / self.median_years

    @property
    def level(self) -> float:
        """Hazard at birth, set so that half the dogs reach the median."""
        return float(self.rate * np.log(2.0) / float(np.expm1(self.rate * self.median_years)))

    def _cumulative(self, age: float) -> float:
        return float(self.level / self.rate * float(np.expm1(self.rate * age)))

    def age_at_mortality(
        self, quantile: float, start: float = 0.0, slowing: float = 1.0, level: float = 1.0
    ) -> float:
        """Give the age by which ``quantile`` of the dogs alive at ``start`` have died.

        ``slowing`` multiplies the rate of the climb from ``start`` onwards and ``level``
        multiplies the hazard itself: 1.0 for both is no intervention.
        """
        carried = self._cumulative(start)
        target = carried - float(np.log(1.0 - quantile))
        base = float(np.exp(self.rate * start))

        def reached(age: float) -> float:
            grown = float(np.exp(self.rate * (start + slowing * (age - start))))
            return float(
                carried + level * self.level / (self.rate * slowing) * (grown - base) - target
            )

        upper = start + 20.0 * self.median_years
        if reached(upper) < 0:
            return upper
        return float(brentq(reached, start, upper))


def _strength_for_percent(
    curve: Gompertz, percent: float, start: float, level_share: float
) -> float:
    """Solve for the effect strength that adds ``percent`` to median lifespan from ``start``.

    ``level_share`` splits the effect between cutting the hazard's level and slowing its
    rate: 1.0 is all level, 0.0 is all rate.
    """
    base = curve.age_at_mortality(0.5, start)
    want = base * (1.0 + percent / 100.0)

    def gap(strength: float) -> float:
        slowing = 1.0 - (1.0 - level_share) * strength
        level = 1.0 - level_share * strength
        return curve.age_at_mortality(0.5, start, slowing, level) - want

    if percent <= 0:
        return 0.0
    return float(brentq(gap, 1e-9, 0.9999))


@dataclass(frozen=True)
class StartAgeBand:
    """What an agent is worth to a dog that starts at a given age, under both structures."""

    start_age: float
    median_without: float
    rate_months: float
    level_months: float
    rate_percent_of_life: float
    level_percent_of_life: float
    rate_percent_of_remaining: float
    level_percent_of_remaining: float

    @property
    def months(self) -> tuple[float, float]:
        """The band, in months of extra life, smallest first."""
        return (min(self.rate_months, self.level_months), max(self.rate_months, self.level_months))

    @property
    def percent_of_life(self) -> tuple[float, float]:
        """The band as a percentage of median lifespan, smallest first."""
        low, high = sorted((self.rate_percent_of_life, self.level_percent_of_life))
        return (low, high)


def start_age_band(
    whole_course_percent: float,
    start_age: float,
    median_years: float,
    shape: float = GOMPERTZ_SHAPE,
) -> StartAgeBand:
    """Restate a whole-course percentage for a dog that starts at ``start_age``.

    The catalog percentage is taken to be what the agent is worth starting at
    :data:`REFERENCE_START_FRACTION` of life, which is where the trials behind the
    lifespan scale started. The effect strength that reproduces it is solved for under each
    structure, and then applied from this dog's age.
    """
    curve = Gompertz(median_years, shape)
    reference = REFERENCE_START_FRACTION * median_years
    start = min(start_age, 0.95 * median_years * 1.5)
    without = curve.age_at_mortality(0.5, start)
    out: dict[float, tuple[float, float, float]] = {}
    for level_share in (0.0, 1.0):
        strength = _strength_for_percent(curve, whole_course_percent, reference, level_share)
        slowing = 1.0 - (1.0 - level_share) * strength
        level = 1.0 - level_share * strength
        with_agent = curve.age_at_mortality(0.5, start, slowing, level)
        gained = with_agent - without
        remaining = max(without - start, 1e-6)
        out[level_share] = (
            gained * 12.0,
            gained / median_years * 100.0,
            gained / remaining * 100.0,
        )
    return StartAgeBand(
        start_age=start_age,
        median_without=without,
        rate_months=out[0.0][0],
        level_months=out[1.0][0],
        rate_percent_of_life=out[0.0][1],
        level_percent_of_life=out[1.0][1],
        rate_percent_of_remaining=out[0.0][2],
        level_percent_of_remaining=out[1.0][2],
    )


@dataclass(frozen=True)
class IndividualFactors:
    """The curated per-dog knowledge: causes by size, nodes to causes, conditions, exposure."""

    cause_shares_by_size: dict[str, dict[str, float]]
    size_classes: dict[str, tuple[float, float]]
    node_cause_weights: dict[str, dict[str, float]]
    condition_organ_reserve: dict[str, dict[str, float]]
    exposure_modifiers: dict[str, Any]
    transport_substrates: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, path: Path | None = None) -> IndividualFactors:
        """Read ``knowledge/individual_factors.json``."""
        payload: dict[str, Any] = json.loads(
            (path or KNOWLEDGE_DIR / "individual_factors.json").read_text(encoding="utf-8")
        )

        def numbers(block: dict[str, Any]) -> dict[str, dict[str, float]]:
            return {
                key: {k: float(v) for k, v in value.items()}
                for key, value in block.items()
                if isinstance(value, dict)
            }

        return cls(
            cause_shares_by_size=numbers(payload["cause_shares_by_size"]),
            size_classes={
                key: (float(value[0]), float(value[1]))
                for key, value in payload["size_classes"].items()
            },
            node_cause_weights=numbers(payload["node_cause_weights"]),
            condition_organ_reserve=numbers(payload["condition_organ_reserve"]),
            exposure_modifiers=payload["exposure_modifiers"],
            transport_substrates=payload["transport_substrates"],
        )

    def size_of(self, weight_kg: float) -> str:
        """Name the size class a weight falls in."""
        for name, (low, high) in self.size_classes.items():
            if low <= weight_kg < high:
                return name
        return "medium"


@dataclass(frozen=True)
class Dog:
    """One animal, as the model needs to see it."""

    weight_kg: float
    breed_median_years: float
    age_years: float
    sex: str = "unknown"
    biological_age_years: float | None = None
    conditions: tuple[str, ...] = ()
    mdr1: str = "wildtype"
    cyp3a_inhibitor_co_medication: str = "none"
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def effective_age(self) -> float:
        """Biological age where it is known, calendar age otherwise.

        Two ten-year-olds can be years apart on the curve, and everything the start-age
        model does depends on where the dog actually sits, not on its birthday.
        """
        return self.age_years if self.biological_age_years is None else self.biological_age_years


def cause_weight(
    node_effects: dict[str, float],
    dog: Dog,
    factors: IndividualFactors,
    reference_size: str = "medium",
) -> float:
    """How much more or less this dog's own causes of death reward an agent.

    An agent's effect on each mechanism node is spread over the causes that node bears on,
    which gives the share of mortality it addresses. That share is computed for this dog's
    size and for the reference size the catalog number was written for, and their ratio
    scales the percentage. A large breed dies of cancer more often than a toy breed, so an
    agent acting through mTOR and IGF-1 is worth more to it, and an agent acting on the
    heart or the kidney is worth less.
    """
    coverage: dict[str, float] = {}
    for node, effect in node_effects.items():
        weights = factors.node_cause_weights.get(node)
        if not weights:
            continue
        for cause, share in weights.items():
            coverage[cause] = coverage.get(cause, 0.0) + abs(effect) * share
    if not coverage:
        return 1.0
    mine = factors.cause_shares_by_size[factors.size_of(dog.weight_kg)]
    theirs = factors.cause_shares_by_size[reference_size]
    here = sum(coverage.get(cause, 0.0) * share for cause, share in mine.items())
    there = sum(coverage.get(cause, 0.0) * share for cause, share in theirs.items())
    if there <= 0:
        return 1.0
    return float(here / there)


def exposure_multiplier(agent_id: str, dog: Dog, factors: IndividualFactors) -> float:
    """How much more of an agent this dog sees at the same dose.

    Only for agents the knowledge file marks as handled by P-glycoprotein or cleared by
    CYP3A: an MDR1 deletion does nothing to a mineral. The multiplier scales the dose on the
    harm side and the exposure on the benefit side, because a dog who sees more of a drug
    gets more of both.
    """
    handled = factors.transport_substrates.get(agent_id, {})
    modifiers = factors.exposure_modifiers
    multiplier = 1.0
    if handled.get("pgp"):
        multiplier *= float(modifiers["mdr1"].get(dog.mdr1, 1.0))
    if handled.get("cyp3a"):
        multiplier *= float(
            modifiers["cyp3a_inhibitor_co_medication"].get(dog.cyp3a_inhibitor_co_medication, 1.0)
        )
    if handled:
        multiplier *= float(modifiers["sex"].get(dog.sex, 1.0))
    return multiplier


@dataclass(frozen=True)
class TwoComponentMortality:
    """Cancer and everything else as separate Gompertz components.

    One curve times a constant cancer share says cancer and non-cancer mortality climb at
    the same rate with age. They do not: the canine cancer hazard doubles about every 1.73
    years against roughly 2.9 for all causes, so a fixed share misplaces both, and the
    cancer-risk model that substituted a share-scaled curve came out with medians most of
    a year too long. Here the cancer component keeps its measured rate and the other
    component's level and rate are solved for, under three conditions: half the dogs reach
    the breed median, the lifetime share of deaths that are neoplastic matches the size
    class, and the whole curve keeps the shape a control survival curve has.
    """

    cancer_level: float
    other_level: float
    other_rate: float
    cancer_rate: float = CANCER_HAZARD_RATE

    def cumulative(self, age: float) -> float:
        """Integrated hazard from birth to ``age``."""
        return float(
            self.cancer_level / self.cancer_rate * float(np.expm1(self.cancer_rate * age))
            + self.other_level / self.other_rate * float(np.expm1(self.other_rate * age))
        )

    def age_at_mortality(self, quantile: float) -> float:
        """Give the age by which ``quantile`` of the dogs have died."""
        return float(
            brentq(lambda age: self.cumulative(age) + float(np.log(1.0 - quantile)), 1e-6, 200.0)
        )

    def cancer_share(self, upper: float = 60.0) -> float:
        """Share of deaths that are neoplastic over the whole life."""
        ages = np.linspace(0.0, upper, 20000)
        survival = np.exp([-self.cumulative(float(age)) for age in ages])
        hazard = self.cancer_level * np.exp(self.cancer_rate * ages)
        return float(np.trapezoid(survival * hazard, ages))

    def other_hazard(self, age: float) -> float:
        """Hazard per dog-year from everything except cancer."""
        return float(self.other_level * float(np.exp(self.other_rate * age)))

    @classmethod
    def for_breed(
        cls, median_years: float, cancer_share: float, shape_ratio: float = 1.353
    ) -> TwoComponentMortality:
        """Solve the two components for a breed's median and its share of cancer deaths."""

        def residuals(logs: npt.NDArray[np.float64]) -> list[float]:
            built = cls(*(float(value) for value in np.exp(logs)))
            median = built.age_at_mortality(0.5)
            return [
                median - median_years,
                built.cancer_share() - cancer_share,
                built.age_at_mortality(0.9) / median - shape_ratio,
            ]

        guess = np.log([0.002, 0.004, 0.35])
        solved = fsolve(residuals, guess)
        return cls(*(float(value) for value in np.exp(solved)))


def time_above_threshold_margin(
    average_margin: float,
    multiplier: float,
    interval_hours: float,
    half_life_hours: float,
) -> float:
    """Margin implied by how long an intermittent dose stays above the threshold.

    Spreading a weekly dose evenly over seven days, which is what dividing it by seven
    does, is right for a damage process that integrates exposure and wrong for one with a
    threshold. For a threshold process what matters is the share of the interval spent
    above it, and that share grows with the logarithm of the exposure multiplier until the
    whole interval is above, after which the excess grows in proportion again. The margin
    returned here is the reciprocal of that share: at a share of one in ten the organ is
    over its threshold a tenth of the time, which is a margin of ten.

    The caller takes whichever of this and the average-exposure margin is the stricter, so
    the model can never be made safer by the choice of metric.
    """
    decay = float(np.log(2.0)) / half_life_hours
    span = decay * interval_hours
    # Peak over average for a one-compartment decay across the interval.
    peak_over_average = span / (1.0 - float(np.exp(-span))) if span > 0 else 1.0
    peak_over_threshold = multiplier * peak_over_average / average_margin
    if peak_over_threshold <= 1.0:
        return float("inf")
    share = min(1.0, float(np.log(peak_over_threshold)) / float(span))
    return float(1.0 / share)


def non_cancer_hazard(age_years: float, adult_weight_kg: float) -> float:
    """Hazard per dog-year from everything except cancer, at an age and an adult weight.

    Taken from the two-component split, not from one curve times a share, so that the
    cancer and non-cancer parts are allowed the different age shapes they have. Median
    lifespan follows the usual linear fall with adult weight.
    """
    factors = IndividualFactors.load()
    median = max(6.0, 13.3 - 0.08 * adult_weight_kg)
    share = factors.cause_shares_by_size[factors.size_of(adult_weight_kg)]["neoplasia"]
    return TwoComponentMortality.for_breed(median, share).other_hazard(age_years)


def individual_risks(
    toxicity: AgentToxicity,
    agent_id: str,
    dog: Dog,
    factors: IndividualFactors,
) -> dict[str, OrganRisk]:
    """Organ risks for this dog: its own exposure, and its own spent reserve.

    The dose is multiplied by what this dog does to the blood level, and each organ's
    threshold is divided by what its conditions have already spent there. Both are the same
    arithmetic as an uncertainty factor, which is deliberate: they are reported as factors
    on the margin, not as a separate score.
    """
    dose = toxicity.dose
    if dose is None or toxicity.preparation_mismatch:
        return {}
    dose = dose * exposure_multiplier(agent_id, dog, factors)
    spent: dict[str, float] = {}
    for condition in dog.conditions:
        for organ, factor in factors.condition_organ_reserve.get(condition, {}).items():
            spent[organ] = max(spent.get(organ, 1.0), factor)
    out: dict[str, OrganRisk] = {}
    schedule = INTERMITTENT_SCHEDULES.get(agent_id)
    multiplier = exposure_multiplier(agent_id, dog, factors)
    for endpoint in toxicity.endpoints:
        margin = endpoint.margin_of_exposure(dose)
        if margin is None:
            continue
        margin /= spent.get(endpoint.node, 1.0)
        if schedule is not None:
            interval, half_life = schedule
            # A dose given weekly is not a seventh of a daily dose to an organ with a
            # threshold. Whichever metric is stricter is the one that counts.
            margin = min(
                margin,
                time_above_threshold_margin(margin * multiplier, multiplier, interval, half_life),
            )
        hazard = hazard_from_moe(margin)
        held = out.get(endpoint.node)
        if held is None or hazard > held.probability:
            out[endpoint.node] = OrganRisk(endpoint.node, hazard, margin, endpoint)
    return out


def cancer_hazard_multiplier_for_share(
    median_years: float, baseline_share: float, treated_share: float
) -> float:
    """Solve for the change in cancer hazard behind a change in the share of cancer deaths.

    The cancer-risk model reports what it can measure against: the proportion of dogs whose
    death is neoplastic, before and after. That is a lifetime cumulative quantity, and it is
    not the hazard. Competing risks make the mapping non-linear, because a dog spared a
    tumour does not become immortal: it dies of something else, so the share falls by less
    than the hazard does. This inverts the mapping inside the same two-component structure
    the rest of the individual model uses.
    """
    mortality = TwoComponentMortality.for_breed(median_years, baseline_share)

    def share_at(multiplier: float) -> float:
        scaled = TwoComponentMortality(
            cancer_level=mortality.cancer_level * multiplier,
            other_level=mortality.other_level,
            other_rate=mortality.other_rate,
            cancer_rate=mortality.cancer_rate,
        )
        return scaled.cancer_share()

    return float(brentq(lambda m: share_at(m) - treated_share, 1e-4, 50.0))


def lifespan_percent_from_cancer_change(
    median_years: float, baseline_share: float, treated_share: float
) -> float:
    """Turn a modelled change in cancer deaths into a change in median lifespan, in percent.

    This is the channel the mechanism graph does not have. Its 77 nodes carry no cancer
    node at all, so an agent that works by lowering cancer risk scores its lifespan effect
    through whatever else it touches, which is usually nothing. The conversion is worth
    knowing in its own right, because it is smaller than people expect: the canine cancer
    hazard doubles every 1.73 years, so holding it down shifts the curve by the logarithm of
    the multiplier divided by that rate, and the non-cancer hazard then takes over. A 13%
    relative fall in cancer deaths is worth about 1.2% of life in a 30 kg dog and 0.5% in a
    5 kg one; even halving the cancer hazard buys about 5%.
    """
    multiplier = cancer_hazard_multiplier_for_share(median_years, baseline_share, treated_share)
    mortality = TwoComponentMortality.for_breed(median_years, baseline_share)
    treated = TwoComponentMortality(
        cancer_level=mortality.cancer_level * multiplier,
        other_level=mortality.other_level,
        other_rate=mortality.other_rate,
        cancer_rate=mortality.cancer_rate,
    )
    return float((treated.age_at_mortality(0.5) / mortality.age_at_mortality(0.5) - 1.0) * 100.0)
