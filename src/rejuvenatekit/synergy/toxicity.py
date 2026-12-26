"""Harm as a margin of exposure, not as a count of worrying sentences.

The first harm layer read each entry's safety prose, scored hazard phrases into channels
and multiplied the result by a weight fitted to the catalog's own avoid verdicts. It
ranked agents by how long and how cautiously their safety section was written. The
mushroom blend was the case that made that undeniable: 63% of its hazard came from one
sentence, "reishi powder has rare human liver failure reports", with no dose attached, and
its score fell by a factor of three when that sentence was weighted differently.

This module replaces it with the quantity toxicology actually uses. For each agent and each
organ for which somebody measured a threshold, the margin of exposure is

    MOE = (measured threshold / uncertainty factor) / dose actually given

both in mg per kg of body weight per day, and the probability of harm at that organ is a
logistic function of log MOE. Nothing is read from prose, no parameter is fitted to the
catalog's verdicts, and the free weight that Wes kept flipping disappears, because a margin
of exposure is already dimensionless.

Three things follow from that, and all three are improvements:

- An agent with no measured threshold scores ``None``, not zero. Silence was previously
  indistinguishable from safety; now it is reportable as what it is.
- An agent whose threshold was measured in dogs is treated as better known than one
  measured in rats, through the uncertainty factor, rather than worse known because the
  measurement gave its safety section more to say.
- Harm across a regimen combines at the organ, as the complement of every agent sparing it:
  ``1 - prod(1 - h)``. An organ has one reserve and two insults to it are not two separate
  budgets, which is the asymmetry the old layer asserted by hand.

The uncertainty factors are the conventional ones: a tenfold interspecies allowance split
between rodents and dogs, a factor for reading a threshold off a dose that already produced
an effect, and a large factor for inferring chronic tolerance from a single lethal dose.
They are not fitted, and the sensitivity of a verdict to them should be reported with it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

__all__ = [
    "ANALOGUE_UNCERTAINTY",
    "ENDPOINT_FACTORS",
    "MOE_REFERENCE",
    "ORGAN_SEVERITY",
    "PREPARATION_UNCERTAINTY",
    "ROUTE_UNCERTAINTY",
    "SPECIES_FACTORS",
    "TAXON_UNCERTAINTY",
    "AgentToxicity",
    "OrganRisk",
    "ToxEndpoint",
    "hazard_from_moe",
    "load_toxicity",
    "regimen_risk",
]

# Interspecies allowance. A dog threshold needs none; rodent data carries the conventional
# factor; an in-vitro concentration is the weakest bridge to a swallowed dose.
SPECIES_FACTORS: dict[str, float] = {
    "dog": 1.0,
    "human": 2.0,
    "rat": 3.0,
    "mouse": 3.0,
    "in_vitro": 10.0,
    # Not a species: a threshold predicted from analogues rather than measured in the
    # substance itself. See rejuvenatekit.synergy.inference.read_across_toxicity.
    "read_across": 3.0,
}

# What kind of number the threshold is. A NOAEL is already a no-effect dose; a dose that
# produced a lesion is not, and a single lethal dose says little about daily dosing.
ENDPOINT_FACTORS: dict[str, float] = {
    "NOAEL": 1.0,
    "clinical_threshold": 1.0,
    "LOAEL": 3.0,
    "lesion_dose": 3.0,
    "MTD": 10.0,
    "LD50": 100.0,
    "IC50": 1.0,
    "Ki": 1.0,
    "EC50": 1.0,
}

# How much an injury at each organ matters, used only to add organs into one number. The
# per-organ probabilities are the primary output and do not depend on these.
ORGAN_SEVERITY: dict[str, float] = {
    "GENERAL_TOXICITY": 0.5,
    "HEPATOCYTE_INJURY": 0.7,
    "CHOLESTASIS": 0.5,
    "RENAL_TUBULAR_INJURY": 0.8,
    "PLATELET_INHIBITION": 0.4,
    "HEMOSTASIS_FAILURE": 0.8,
    "MARROW_SUPPRESSION": 0.9,
    "CNS_DEPRESSION": 0.3,
    "SEIZURE_RISK": 0.7,
    "GI_MUCOSAL_INJURY": 0.3,
    "PANCREATIC_INJURY": 0.7,
    "CARDIAC_REPOLARIZATION": 0.9,
    "HYPOGLYCEMIA": 0.6,
    "IMMUNOSUPPRESSION": 0.6,
    "THYROID_DISRUPTION": 0.4,
    "OXIDATIVE_HEMOLYSIS": 0.7,
    "HYPERCALCEMIA": 0.7,
    "LACTIC_ACIDOSIS": 0.8,
}

# Bridging a threshold measured by injection to a dose that is swallowed costs one more
# factor, on top of the species and endpoint ones: the oral fraction is itself a measured
# number with its own spread, and it is usually measured in another species.
ROUTE_UNCERTAINTY = 3.0

# Bridging a threshold measured on a weaker preparation of the same mushroom or plant costs
# the same kind of factor. A hot-water extract is the soluble part of several grams of dried
# material concentrated into one, so a NOAEL measured on the powder understates what the
# same weight of extract does by the extraction yield, and reading one off the other without
# the yield is the preparation error this model used to answer by scoring nothing at all.
PREPARATION_UNCERTAINTY = 3.0

# Reading a threshold measured on one species of a genus onto another costs the same kind of
# factor again. Cordyceps militaris and Cordyceps sinensis are not interchangeable: the
# nucleosides that carry militaris' toxicity, cordycepin and pentostatin, are what sinensis
# is poor in, and the product sells sinensis.
TAXON_UNCERTAINTY = 3.0

# Reading a threshold measured on one compound onto a close structural analogue costs a
# factor of the same size. Quercetin and fisetin are both flavonols differing by one
# hydroxyl, which is as near as a read-across gets, and it is still a different molecule
# with a different absorbed fraction: the cheapest honest way to use quercetin's two-year
# rodent kidney data on fisetin, which has no chronic study of its own, is to charge for
# the substitution rather than pretend the number was measured on fisetin.
ANALOGUE_UNCERTAINTY = 3.0

# A margin of ten between the adjusted threshold and the dose given is the usual
# intraspecies allowance, and is where this curve puts the probability of harm at one half.
MOE_REFERENCE = 10.0
MOE_SLOPE = 1.2


def hazard_from_moe(
    moe: float, reference: float = MOE_REFERENCE, slope: float = MOE_SLOPE
) -> float:
    """Probability of harm at an organ, as a logistic function of log margin of exposure.

    At the reference margin the probability is one half. It falls towards zero as the
    margin widens and towards one as the dose approaches the adjusted threshold. A margin
    at or below one means the dog is being given a dose at which the effect was measured.
    """
    if moe <= 0:
        return 1.0
    return float(1.0 / (1.0 + (moe / reference) ** slope))


@dataclass(frozen=True)
class ToxEndpoint:
    """One measured toxicity threshold for one agent at one organ."""

    node: str
    kind: str
    value: float
    species: str
    endpoint: str
    confidence: float
    basis: str
    pmids: tuple[str, ...] = ()
    route: str = "oral"
    oral_bioavailability: float | None = None
    bioavailability_basis: str = ""
    preparation: str = ""
    constituent: str = ""
    constituent_recovery: float | None = None
    mass_yield: float | None = None
    taxon_mismatch: bool = False
    analogue_mismatch: bool = False
    preparation_mismatch: bool = False
    analogue_of: str = ""
    concentration_factor_value: float | None = None
    concentration_basis: str = ""
    concentration_measured: bool = False
    component: str = ""
    component_dose_mg_per_kg_day: float | None = None
    baseline_load_mg_per_kg_day: float | None = None
    baseline_load_basis: str = ""

    @property
    def concentration_factor(self) -> float | None:
        """How much one gram of the extract concentrates the threshold's material.

        Not one number for the whole mushroom. An extract concentrates a constituent by the
        share of it that comes out in the water divided by the share of the mushroom's weight
        that comes out at all: a freely soluble nucleoside in a fruiting body that gives up a
        quarter of its weight to hot water is concentrated about fourfold, while a triterpene
        that mostly stays behind is barely concentrated at all, and a woody sclerotium that
        gives up a twenty-fifth of its weight concentrates whatever does dissolve far more.
        A flat tenfold for every powder threshold was the thing this replaces.
        """
        if self.constituent_recovery is not None and self.mass_yield:
            return self.constituent_recovery / self.mass_yield
        return self.concentration_factor_value

    @property
    def uncertainty_factor(self) -> float:
        """Combined interspecies, endpoint-type and route allowance applied to the threshold."""
        route = ROUTE_UNCERTAINTY if self.route != "oral" else 1.0
        preparation = (
            PREPARATION_UNCERTAINTY
            if self.concentration_factor is not None and not self.concentration_measured
            else 1.0
        )
        taxon = TAXON_UNCERTAINTY if self.taxon_mismatch else 1.0
        analogue = ANALOGUE_UNCERTAINTY if self.analogue_mismatch else 1.0
        return (
            SPECIES_FACTORS.get(self.species, 3.0)
            * ENDPOINT_FACTORS.get(self.endpoint, 3.0)
            * route
            * preparation
            * taxon
            * analogue
        )

    @property
    def oral_equivalent(self) -> float | None:
        """The threshold restated as the swallowed dose that would reach the same blood level.

        A dose given by injection reaches the blood whole. A swallowed dose reaches it
        multiplied by the oral fraction, so comparing an injected threshold with a
        swallowed dose directly is a route error, and for the two agents where this model
        made it the error was three orders of magnitude: berberine's oral fraction is
        0.26% in rats and curcumin's is under 1%, so a 5 mg/kg injected dose is the
        systemic equivalent of swallowing nearly 2 g/kg. Without a measured oral fraction
        the bridge cannot be built and the endpoint scores nothing at all.
        """
        concentration = self.concentration_factor or 1.0
        if self.route == "oral":
            return self.value / concentration
        if not self.oral_bioavailability:
            return None
        return self.value / self.oral_bioavailability / concentration

    @property
    def comparable(self) -> bool:
        """Whether this threshold was measured on something the dose can be compared with.

        The flag used to sit on the agent, which was right while every figure an agent
        carried was measured on the wrong preparation. It stopped being right as soon as
        one of them was not: fish oil's organ thresholds are for a purified DHA ethyl
        ester, but its platelet threshold was measured on fish oil, in dogs, and blocking
        that because of its neighbours threw away the only endpoint that matched.
        """
        return not self.preparation_mismatch

    @property
    def scores_risk(self) -> bool:
        """Whether this endpoint can carry a probability of harm at a daily dose.

        A median lethal dose cannot. It is a single-dose lethality statistic, and dividing
        it by a large factor to pretend it is a chronic no-effect dose produced the model's
        worst reading: SAMe, whose only datum is a rat LD50 of 4,650 mg/kg, came out at a
        96% chance of harm. LD50 figures are kept and reported, and they do not generate
        probabilities.
        """
        if self.kind != "dose_threshold_mg_per_kg_day" or self.endpoint == "LD50":
            return False
        return self.oral_equivalent is not None

    def dose_given(self, agent_dose_mg_per_kg_day: float) -> float:
        """Give the dose this endpoint is compared against.

        An entry can be a blend, and then the dose that matters at an organ is the dose of
        the one component that acts there, not the weight of the whole scoop. The mushroom
        blend is five extracts at 100 mg each per scoop, so every component is given at a
        fifth of the label dose and each carries its own threshold.
        """
        if self.component_dose_mg_per_kg_day is not None:
            return self.component_dose_mg_per_kg_day
        return agent_dose_mg_per_kg_day

    def margin_of_exposure(self, dose_mg_per_kg_day: float) -> float | None:
        """Divide the adjusted threshold by the dose given, or return nothing if it cannot form."""
        if not self.scores_risk:
            return None
        dose = self.dose_given(dose_mg_per_kg_day)
        if dose <= 0:
            return None
        threshold = self.oral_equivalent
        if threshold is None:
            return None
        baseline = self.baseline_load_mg_per_kg_day or 0.0
        return (threshold / self.uncertainty_factor) / (dose + baseline)

    def hazard(self, dose_mg_per_kg_day: float) -> float | None:
        """Probability of harm this endpoint charges the agent at that dose.

        For most endpoints that is the probability read off the margin of exposure. For a
        substance the body already carries a daily load of, it is the share of that
        probability the agent is responsible for, which is a different quantity. Oxalate is
        the case: a dog's kidney already clears roughly 1 to 7.5 mg/kg/day of it, almost
        all of it from its own metabolism and its food, and the chaga in a scoop of mushroom
        blend adds a few per cent to that. Comparing the few per cent with a threshold as
        though the dog started from zero reads the diet's risk onto the supplement, so the
        model charges the difference the supplement makes to the load, not the load.
        """
        margin = self.margin_of_exposure(dose_mg_per_kg_day)
        if margin is None:
            return None
        hazard = hazard_from_moe(margin)
        baseline = self.baseline_load_mg_per_kg_day
        if baseline:
            threshold = self.oral_equivalent
            if threshold is None:
                return None
            without = hazard_from_moe((threshold / self.uncertainty_factor) / baseline)
            hazard = max(hazard - without, 0.0)
        return hazard


@dataclass(frozen=True)
class OrganRisk:
    """Probability of harm at one organ, and the study that drives it."""

    node: str
    probability: float
    margin_of_exposure: float
    limiting: ToxEndpoint

    @property
    def severity(self) -> float:
        """How much an injury at this organ matters, from :data:`ORGAN_SEVERITY`."""
        return ORGAN_SEVERITY.get(self.node, 0.5)

    @property
    def expected_harm(self) -> float:
        """Probability times severity: the number to rank agents by.

        The bare probability treats a loose stool and an arrhythmia as the same event.
        Rapamycin's limiting organ is the gut lining, which is reversible and dose-paced
        (severity 0.3); berberine's is cardiac repolarisation, which is not (0.9). Ranking
        on the probability alone put them side by side.
        """
        return self.probability * self.severity


@dataclass(frozen=True)
class AgentToxicity:
    """Everything the harm model knows about one agent, which may be nothing."""

    agent_id: str
    dose_low: float | None
    dose_high: float | None
    dose_basis: str
    endpoints: tuple[ToxEndpoint, ...] = ()
    notes: tuple[str, ...] = ()
    preparation_mismatch: bool = False

    @property
    def dose(self) -> float | None:
        """The dose the model scores: the bottom of the recommended range.

        The bottom, not the top, because the ranges in this catalog mix what is usually
        given with the highest dose anybody has studied, and scoring the top charges an
        agent for a dose its label does not ask for. The risk at the top of the range is
        reported beside it by :meth:`risk_band`, which is the honest way to show a range.
        """
        return self.dose_low if self.dose_low is not None else self.dose_high

    @property
    def dose_ceiling(self) -> float | None:
        """The top of the recommended range, for the upper end of the risk band."""
        return self.dose_high if self.dose_high is not None else self.dose_low

    @property
    def measurable(self) -> bool:
        """Whether a margin of exposure can be formed at all for this agent.

        An entry whose threshold was measured on a different preparation from the one it
        sells is not measurable, however many figures it carries: the mushroom blend's
        thresholds are for reishi powder and cordyceps mycelium while its dose range is
        turkey tail extract, and dividing one by the other is arithmetic, not evidence.
        """
        if self.dose is None or self.preparation_mismatch:
            return False
        return any(
            endpoint.comparable and endpoint.margin_of_exposure(self.dose) is not None
            for endpoint in self.endpoints
        )

    def risk_band(self) -> tuple[float, float] | None:
        """Severity-weighted risk at the bottom and at the top of the dose range."""
        if not self.measurable:
            return None
        out: list[float] = []
        for dose in (self.dose, self.dose_ceiling):
            if dose is None:
                continue
            total = 0.0
            seen: dict[str, float] = {}
            for endpoint in self.endpoints:
                hazard = endpoint.hazard(dose) if endpoint.comparable else None
                if hazard is None:
                    continue
                seen[endpoint.node] = max(seen.get(endpoint.node, 0.0), hazard)
            for node, hazard in seen.items():
                total += ORGAN_SEVERITY.get(node, 0.5) * hazard
            out.append(total)
        return (min(out), max(out)) if out else None

    def organ_risks(self, rng: np.random.Generator | None = None) -> dict[str, OrganRisk]:
        """Probability of harm per organ, taking the limiting study at each.

        With ``rng``, each endpoint is kept with probability equal to its confidence, which
        is the same structural draw the benefit side takes over graph edges: an agent whose
        only threshold is a doubtful one then carries harm in some draws and not others.
        """
        dose = self.dose
        if dose is None or self.preparation_mismatch:
            return {}
        risks: dict[str, OrganRisk] = {}
        for endpoint in self.endpoints:
            if not endpoint.comparable:
                continue
            margin = endpoint.margin_of_exposure(dose)
            hazard = endpoint.hazard(dose)
            if margin is None or hazard is None:
                continue
            if rng is not None and rng.random() > endpoint.confidence:
                continue
            held = risks.get(endpoint.node)
            if held is None or hazard > held.probability:
                risks[endpoint.node] = OrganRisk(endpoint.node, hazard, margin, endpoint)
        return risks

    @property
    def worst(self) -> OrganRisk | None:
        """The organ that matters most at the dose given: probability times severity.

        Ranked on expected harm rather than on probability, because the organs are not
        interchangeable. A near-certain reversible gut effect is not the same finding as
        a one-in-three chance of an arrhythmia, and ranking on probability alone said it
        was.
        """
        risks = self.organ_risks()
        if not risks:
            return None
        return max(risks.values(), key=lambda risk: risk.expected_harm)


def load_toxicity(path: Path | None = None) -> dict[str, AgentToxicity]:
    """Read the measured toxicity thresholds collected for the catalog."""
    source = path or KNOWLEDGE_DIR / "toxicity_endpoints.json"
    if not source.exists():
        return {}
    payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    out: dict[str, AgentToxicity] = {}
    for agent_id, block in payload.get("agents", {}).items():
        dose = block.get("dog_dose_mg_per_kg_day") or {}
        out[str(agent_id)] = AgentToxicity(
            agent_id=str(agent_id),
            dose_low=dose.get("low"),
            dose_high=dose.get("high"),
            dose_basis=str(dose.get("basis") or ""),
            endpoints=tuple(
                ToxEndpoint(
                    node=str(item["node"]),
                    kind=str(item["kind"]),
                    value=float(item["value"]),
                    species=str(item["species"]),
                    endpoint=str(item["endpoint"]),
                    confidence=float(item["confidence"]),
                    basis=str(item.get("basis") or ""),
                    pmids=tuple(str(pmid) for pmid in item.get("pmids") or ()),
                    route=str(item.get("route") or "oral"),
                    oral_bioavailability=(
                        float(item["oral_bioavailability"])
                        if item.get("oral_bioavailability") is not None
                        else None
                    ),
                    bioavailability_basis=str(item.get("bioavailability_basis") or ""),
                    preparation=str(item.get("preparation") or ""),
                    constituent=str(item.get("constituent") or ""),
                    constituent_recovery=(
                        float(item["constituent_recovery"])
                        if item.get("constituent_recovery") is not None
                        else None
                    ),
                    mass_yield=(
                        float(item["mass_yield"]) if item.get("mass_yield") is not None else None
                    ),
                    taxon_mismatch=bool(item.get("taxon_mismatch", False)),
                    analogue_mismatch=bool(item.get("analogue_mismatch", False)),
                    preparation_mismatch=bool(
                        item.get("preparation_mismatch", block.get("preparation_mismatch", False))
                    ),
                    analogue_of=str(item.get("analogue_of", "")),
                    concentration_factor_value=(
                        float(item["concentration_factor"])
                        if item.get("concentration_factor") is not None
                        else None
                    ),
                    concentration_basis=str(item.get("concentration_basis") or ""),
                    concentration_measured=bool(item.get("concentration_measured", False)),
                    component=str(item.get("component") or ""),
                    component_dose_mg_per_kg_day=(
                        float(item["component_dose_mg_per_kg_day"])
                        if item.get("component_dose_mg_per_kg_day") is not None
                        else None
                    ),
                    baseline_load_mg_per_kg_day=(
                        float(item["baseline_load_mg_per_kg_day"])
                        if item.get("baseline_load_mg_per_kg_day") is not None
                        else None
                    ),
                    baseline_load_basis=str(item.get("baseline_load_basis") or ""),
                )
                for item in block.get("endpoints") or ()
            ),
            notes=tuple(str(note) for note in block.get("notes") or ()),
            preparation_mismatch=bool(block.get("preparation_mismatch", False)),
        )
    return out


@dataclass
class RegimenRisk:
    """Organ-by-organ probability of harm for a whole regimen."""

    probabilities: dict[str, float] = field(default_factory=dict)
    unmeasured: tuple[str, ...] = ()

    @property
    def weighted(self) -> float:
        """Severity-weighted sum over organs, for ordering regimens against each other."""
        return sum(
            ORGAN_SEVERITY.get(node, 0.5) * value for node, value in self.probabilities.items()
        )

    @property
    def worst(self) -> tuple[str, float] | None:
        """The organ most likely to be harmed, and that probability."""
        if not self.probabilities:
            return None
        return max(self.probabilities.items(), key=lambda item: item[1])


def regimen_risk(
    agent_ids: tuple[str, ...],
    toxicity: dict[str, AgentToxicity],
    rng: np.random.Generator | None = None,
) -> RegimenRisk:
    """Combine agents' organ risks the way an organ experiences them.

    One liver meets every agent in the regimen, so the probability it is harmed is the
    complement of every agent sparing it. Two agents with a 30% chance each leave a 51%
    chance, which is above either and below their sum: no saturation, no double counting,
    and no hand-set rule about whether harm adds.
    """
    spared: dict[str, float] = {}
    unmeasured: list[str] = []
    for agent_id in sorted(set(agent_ids)):
        found = toxicity.get(agent_id)
        if found is None or not found.measurable:
            unmeasured.append(agent_id)
            continue
        for node, risk in found.organ_risks(rng).items():
            spared[node] = spared.get(node, 1.0) * (1.0 - risk.probability)
    return RegimenRisk(
        probabilities={node: 1.0 - value for node, value in spared.items()},
        unmeasured=tuple(unmeasured),
    )
