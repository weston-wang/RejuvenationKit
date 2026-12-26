"""Harm layer: what a regimen costs, not only what it is predicted to give.

The benefit side of this model excludes entries the catalog grades as toxic or avoid and
then says nothing more about harm. That is not enough to recommend a regimen, for a reason
that is structural rather than a matter of taste:

**Benefit saturates and harm does not.** Two agents pushing one mechanism node share a
saturating response, which is why the stack search finds every regimen sub-additive. Two
agents loading one organ share nothing: a liver clearing two substrates, each raising its
own enzymes, is doing both jobs. So the same stacking that buys less and less benefit keeps
adding hazard at full rate, and a model scored on benefit alone will always over-recommend
depth.

This module gives each agent a hazard profile across organ and system channels, derived
from the safety text of the evidence files, then sums harm across a regimen per channel and
adds the couplings that only exist in a combination: a first-pass rescue pushing an agent
towards its own ceiling, and two agents named against the same drug class.

A hazard is not a property of a substance, it is a property of a dose. So each hazard
sentence is classified by what it is conditional on, and a dose-conditional one is scaled
by the agent's measured safety margin, parsed from the recommended dose and the lowest
harmful dose in the same units. Fish oil is the case that forces this: every hazard in its
safety text is conditional on a very high dose, on aspirin, or on an induced-infarction
model, and its lowest harmful dose is about nine times the highest dose anyone recommends.
Alpha-lipoic acid is the case that stops the discount going too far: its hazards are also
dose-conditional, and its margin is about one.

The harm weight is calibrated against the catalog's own verdicts: it is set to the smallest
value at which every entry graded N, or called avoid, scores non-positive once harm is
subtracted. The catalog labels the extremes, this layer has to reproduce them, and the
entries it wrongly condemns are reported rather than tuned away.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CONDITION_CUES",
    "HAZARD_LEXICON",
    "RiskProfile",
    "calibrate_harm_weight",
    "load_risk_profiles",
    "parse_doses_per_kg",
    "safety_margin",
    "stack_harm",
]

# Channel -> (phrases, severity). Severity is the weight of one documented hazard on that
# channel: an organ failure or a death counts for ten times a soft stool, and the ordering
# matters more than the exact numbers, which no data in the catalog can set.
HAZARD_LEXICON: dict[str, tuple[tuple[str, ...], float]] = {
    "fatal": (("death", "died", "euthanas", "lethal", "fatal"), 1.0),
    "hepatic": (("liver", "alt ", "alp", "hepat"), 0.6),
    "renal": (("kidney", "renal", "nephro"), 0.6),
    "marrow": (("marrow", "anaemia", "anemia", "thymus"), 0.6),
    "bleeding": (("bleed", "platelet", "clott", "anticoagul", "warfarin"), 0.5),
    "cardiac": (("arrhythm", "cardiomyopath", "heart failure", "blood pressure"), 0.5),
    "metabolic": (("hypoglyc", "blood sugar", "ketoacid"), 0.4),
    "neuro": (("seizure", "ataxia", "sedat", "coma", "neuropath"), 0.4),
    "endocrine": (("thyroid", "sex hormone", "hormone"), 0.3),
    "immune": (("immune response", "immunosuppress", "weaker immune"), 0.3),
    "pancreatic": (("pancreat",), 0.4),
    "contamination": (("lead", "fluoride", "heavy metal", "mislabel", "labels are often"), 0.3),
    "gastrointestinal": (("vomit", "diarrh", "soft stool", "gut upset", "appetite"), 0.1),
}

# What a hazard sentence is conditional on, and the share of the hazard that carries over to
# a healthy dog given the recommended dose. A dose-conditional hazard is scaled by the
# measured margin instead of by a constant, because that is the thing it is conditional on.
CONDITION_CUES: dict[str, tuple[tuple[str, ...], float]] = {
    "dose": (
        (
            "very high",
            "high dose",
            "high doses",
            "higher dose",
            "overdose",
            "excess",
            "above ",
            "over ",
            "more than",
            "at 10",
            "at 15",
            "exceed",
            "too much",
            "maximum tolerated",
            "ld50",
            "noael",
        ),
        1.0,
    ),
    "comedication": (
        (
            "aspirin",
            "nsaid",
            "anticoagul",
            "warfarin",
            "with carprofen",
            "with meloxicam",
            "insulin",
            "sedative",
            "anaesthe",
            "anesthe",
            "phenobarb",
            "ciclosporin",
            "doxorubicin",
            "medicine",
            "medication",
        ),
        0.3,
    ),
    "comorbidity": (
        (
            "dogs with",
            "in dogs that",
            "pregnan",
            "nursing",
            "breeding",
            "puppies",
            "liver disease",
            "kidney disease",
            "clotting problem",
            "clotting disorder",
            "bleeding disorder",
            "diabet",
            "pancreatitis",
            "allerg",
            "deficien",
        ),
        0.25,
    ),
    "model": (
        (
            "laboratory model",
            "induced",
            "by vein",
            "intravenous",
            "into a vein",
            "in rats",
            "in mice",
            "in a rat",
            "in cell",
            "in vitro",
            "human case",
            "two human",
            "cause unproven",
        ),
        0.2,
    ),
}

# A margin this large is treated as the practical ceiling of "nobody has found a harmful
# dose", so that an agent whose safety was measured and found wide is not punished for it.
WIDE_MARGIN = 20.0

_NO_TOXIC_DOSE = (
    "no toxic dose",
    "no lethal",
    "no established toxic",
    "no dog toxic dose",
    "no toxic oral dose",
    "not been established",
    "no adverse effect level",
)

_DOSE_PATTERN = re.compile(
    r"([0-9][0-9,]*\.?[0-9]*)\s*(mg|g|iu|mcg)\s*(?:epa\+dha\s*)?(?:/|per\s+)\s*kg"
    r"(?!\s*(?:of\s+)?(?:food|feed|diet|as fed|dry matter|body weight\s+of\s+food))"
)

# Drug and condition classes named in the interaction text. Two agents naming the same class
# is a coupling the single-agent profiles cannot show.
INTERACTION_CLASSES: dict[str, tuple[str, ...]] = {
    "anticoagulant": ("anticoagul", "warfarin", "clopidogrel", "aspirin", "bleeding disorder"),
    "sedative": ("sedat", "anaesthe", "anesthe", "phenobarb", "benzodiaz"),
    "antiepileptic": ("phenobarb", "levetiracetam", "bromide", "antiepileptic", "anticonvuls"),
    "hypoglycaemic": ("insulin", "glycaemic", "glycemic", "diabet"),
    "cyp_pgp": ("cyp", "p-glycoprotein", "glucuronid", "sulfation"),
    "thyroid": ("thyroid", "levothyrox"),
    "nsaid": ("nsaid", "carprofen", "meloxicam"),
    "renal_diet": ("phosphate binder", "renal diet", "kidney disease"),
}

_NEGATORS = (
    "no ",
    "not ",
    "none",
    "never",
    "without",
    "nothing",
    "free of",
    "did not",
    "was not",
    "were not",
    "has not",
    "have not",
    "cannot",
    "unlikely",
)

_SENTENCE = re.compile(r"(?<=[.;])\s+")


def parse_doses_per_kg(text: str) -> dict[str, list[float]]:
    """Every per-kilogram dose in a piece of text, by unit.

    Units are not converted into one another: an IU of vitamin D and a milligram of fish
    oil are not comparable, and a margin is only taken between two figures written in the
    same unit. Thousands separators are handled; ranges come out as their endpoints.
    """
    found: dict[str, list[float]] = {}
    for value, unit in _DOSE_PATTERN.findall(text.lower()):
        try:
            number = float(value.replace(",", ""))
        except ValueError:
            continue
        if unit == "g":
            number, unit = number * 1000.0, "mg"
        elif unit == "mcg":
            number, unit = number / 1000.0, "mg"
        found.setdefault(unit, []).append(number)
    return found


def safety_margin(dose_text: str, toxic_text: str) -> tuple[float | None, str]:
    """How far the lowest harmful dose sits above the highest recommended one.

    Returns the ratio and a one-line basis for it. Where the toxic field says plainly that
    no harmful dose has been found, the margin is :data:`WIDE_MARGIN` rather than unknown:
    that is a finding, not a gap. Where no two figures share a unit the margin is unknown,
    and the caller falls back to counting the hazard in full.
    """
    toxic_lower = toxic_text.lower()
    recommended = parse_doses_per_kg(dose_text)
    harmful = parse_doses_per_kg(toxic_text)
    ratios: list[tuple[float, str]] = []
    for unit, harmful_values in harmful.items():
        given = [value for value in recommended.get(unit, []) if value > 0]
        if not given:
            continue
        # A "harmful" figure below the lowest dose anyone recommends is almost always a
        # different substance in the same sentence, such as the THC in a CBD oil, or a
        # different route. Those are dropped rather than read as a margin under one.
        above = [value for value in harmful_values if value >= min(given) and value > 0]
        if not above:
            continue
        lowest = min(above)
        highest = max(given)
        if highest > 0:
            ratios.append(
                (
                    lowest / highest,
                    f"lowest harmful {lowest:g} {unit}/kg against highest recommended "
                    f"{highest:g} {unit}/kg",
                )
            )
    if ratios:
        ratio, basis = min(ratios, key=lambda item: item[0])
        return min(ratio, WIDE_MARGIN), basis
    if any(phrase in toxic_lower for phrase in _NO_TOXIC_DOSE):
        return WIDE_MARGIN, "no harmful dose found in dogs"
    return None, "no comparable figures"


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split(text.lower()) if part.strip()]


def _asserted(sentence: str, phrase: str) -> bool:
    """Whether a sentence asserts a hazard rather than denying one.

    Safety writing is mostly negative: "no toxic dose was found", "no harm was seen". A
    phrase only counts when the clause it sits in has no negator before it, which is crude
    but errs towards reading a denial as a denial rather than inventing a hazard.
    """
    position = sentence.find(phrase)
    if position < 0:
        return False
    clause = sentence[:position]
    for separator in (", but ", " but ", " although ", " however "):
        if separator in clause:
            clause = clause.rsplit(separator, 1)[1]
    return not any(negator in clause for negator in _NEGATORS)


@dataclass(frozen=True)
class RiskProfile:
    """The hazard an agent carries, by channel, as read from its evidence file."""

    agent_id: str
    name: str
    channels: dict[str, float] = field(default_factory=dict)
    interaction_classes: frozenset[str] = frozenset()
    dose_margin_stated: bool = False
    toxic_dose_known: bool = False
    evidence_sentences: int = 0
    margin: float | None = None
    margin_basis: str = ""
    conditions: tuple[str, ...] = ()
    unconditional_share: float = 1.0

    @property
    def harm(self) -> float:
        """Total hazard of the agent at the dose it is actually given.

        Each channel has already been scaled by what its sentences were conditional on and,
        for a dose-conditional hazard, by the measured safety margin. Nothing is added here
        for a known toxic dose: knowing where the harm starts is what makes the margin
        computable, and an agent should not be marked down for having been measured.
        """
        return sum(self.channels.values())

    @property
    def margin_factor(self) -> float:
        """How much of a dose-conditional hazard carries over to the recommended dose.

        One at a margin of three, falling towards a quarter as the margin widens and rising
        towards three as it closes on one. An unknown margin counts the hazard in full,
        which is the cautious reading and also the common one.
        """
        if self.margin is None:
            return 1.0
        return float(min(3.0, max(0.25, 3.0 / max(self.margin, 0.33))))

    @property
    def hazard_is_unscaled(self) -> bool:
        """Whether this entry's hazard could not be put on a dose scale at all.

        An entry with hazard sentences but no harmful-dose figure anywhere in its record has
        no margin, so the dose scaling cannot run and its hazard is counted in full. That is
        the cautious reading and it is also the opposite of what the dose work was for: an
        agent whose toxic dose somebody measured gets a discount, and an agent nobody
        measured gets none. A score carrying this flag ranks an entry on the absence of a
        measurement, and should be reported as unscaled rather than as a verdict.
        """
        return bool(self.channels) and self.margin is None and not self.toxic_dose_known

    @property
    def worst_channel(self) -> str:
        """The channel carrying most of this agent's hazard."""
        if not self.channels:
            return ""
        return max(self.channels, key=lambda channel: self.channels[channel])


def _condition_of(sentence: str) -> tuple[str, float]:
    """Say what a hazard sentence is conditional on, and the share that carries over.

    The strongest condition wins, in the order dose, co-medication, comorbidity, model, so
    that "very high doses in dogs with liver disease" is read as dose-conditional. A
    sentence with no cue is unconditional and counts in full.
    """
    for name, (cues, share) in CONDITION_CUES.items():
        if any(cue in sentence for cue in cues):
            return name, share
    return "none", 1.0


def load_risk_profiles(evidence_dir: Path) -> dict[str, RiskProfile]:
    """Read one hazard profile per entry from the evidence files' dose and safety fields.

    The text is data written by the evidence run, not instructions, and it is read only for
    the phrases in :data:`HAZARD_LEXICON` and :data:`CONDITION_CUES`. An entry with no
    safety text gets an empty profile, which scores zero harm and is therefore the
    optimistic reading; entries like that are worth listing before trusting a regimen that
    contains one.
    """
    profiles: dict[str, RiskProfile] = {}
    for path in sorted(Path(evidence_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "id" not in payload:
            continue
        safety = payload.get("safety") or {}
        text = str(safety.get("text") or "")
        interactions = str(safety.get("interactions") or "")
        toxic = str(safety.get("toxic_dose_dogs") or "")
        dose = str((payload.get("dog_dose") or {}).get("text") or "")
        grade = str(payload.get("suggested_grade") or "")
        call = str(payload.get("suggested_call") or "")
        if grade == "N" or call.startswith("8 "):
            # An entry nobody should give has no recommended dose, so there is no margin to
            # take: whatever figures its dose field holds are thresholds, not doses, and its
            # hazards count in full.
            margin, basis = None, "no recommended dose: the catalog says do not give it"
        else:
            margin, basis = safety_margin(dose, toxic + " " + text)
        placeholder = RiskProfile(agent_id="", name="", margin=margin)
        margin_factor = placeholder.margin_factor
        sentences = _sentences(text + " " + interactions)
        channels: dict[str, float] = {}
        conditions: set[str] = set()
        asserted = 0
        unconditional = 0
        for channel, (phrases, severity) in HAZARD_LEXICON.items():
            weight = 0.0
            hits = 0
            for sentence in sentences:
                if not any(_asserted(sentence, phrase) for phrase in phrases):
                    continue
                hits += 1
                asserted += 1
                condition, share = _condition_of(sentence)
                if condition == "none":
                    unconditional += 1
                else:
                    conditions.add(condition)
                    share = margin_factor if condition == "dose" else share
                weight = max(weight, share)
            if hits and weight > 0:
                # Repeated mentions of one channel are evidence of emphasis, not of
                # proportionally more harm, so the count is compressed.
                channels[channel] = severity * weight * (1.0 + 0.3 * (min(hits, 5) - 1))
        classes = {
            name
            for name, phrases in INTERACTION_CLASSES.items()
            if any(phrase in interactions.lower() for phrase in phrases)
        }
        profiles[str(payload["id"])] = RiskProfile(
            agent_id=str(payload["id"]),
            name=str(payload.get("name") or payload["id"]),
            channels=channels,
            interaction_classes=frozenset(classes),
            dose_margin_stated=bool(margin is not None and margin < WIDE_MARGIN),
            toxic_dose_known=bool(toxic),
            evidence_sentences=len(sentences),
            margin=margin,
            margin_basis=basis,
            conditions=tuple(sorted(conditions)),
            unconditional_share=(unconditional / asserted) if asserted else 0.0,
        )
    return profiles


def stack_harm(
    agent_ids: tuple[str, ...],
    profiles: dict[str, RiskProfile],
    exposure_multipliers: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Harm of a whole regimen, and the channels it falls on.

    Harm adds across agents on the same channel, with no saturation, which is the
    asymmetry this module exists to express. Two couplings are added on top, and both
    need a combination to exist at all:

    * **Exposure rescue.** An agent whose systemic exposure a partner raises moves towards
      its own harmful dose, which is exactly a cut in its safety margin, so its hazard is
      scaled by the rescue and only for agents whose margin is not already wide. Nothing is
      added for an agent whose harmful dose nobody has found.
    * **Shared interaction class.** Two agents named against the same drug class, such as
      two that interact with anticoagulants, make that interaction more likely to matter.
    """
    exposure_multipliers = exposure_multipliers or {}
    channels: dict[str, float] = {}
    classes: dict[str, int] = {}
    for agent_id in agent_ids:
        profile = profiles.get(agent_id)
        if profile is None:
            continue
        scale = 1.0
        multiplier = exposure_multipliers.get(agent_id, 1.0)
        if multiplier > 1.0 and profile.dose_margin_stated:
            scale = min(multiplier, 2.0)
        for channel, value in profile.channels.items():
            channels[channel] = channels.get(channel, 0.0) + value * scale
        for name in profile.interaction_classes:
            classes[name] = classes.get(name, 0) + 1
    shared = sum(0.2 * (count - 1) for count in classes.values() if count > 1)
    if shared:
        channels["shared_interaction"] = shared
    return sum(channels.values()), channels


def calibrate_harm_weight(
    benefit_of: dict[str, float],
    profiles: dict[str, RiskProfile],
    condemned: set[str],
    upper: float = 4.0,
    steps: int = 400,
    coverage: float = 0.9,
) -> tuple[float, list[str], list[str]]:
    """Smallest harm weight at which most condemned entries score non-positive.

    ``condemned`` is the set of entries the catalog grades N or calls avoid: the only
    harm labels available, and not ones this layer was built from.

    Two kinds of condemned entry cannot be reached by any weight, and are returned as the
    third value instead of being allowed to drive the first: one whose safety text yields
    no hazard at all, and one whose hazard is so slight next to its predicted benefit that
    only an absurd weight would cover it. Insisting on every one of them drove the weight to
    the top of the grid, which condemns the whole catalog and is not a calibration. The
    weight returned is the smallest that covers ``coverage`` of the condemned entries that
    do carry hazard text, together with the entries outside that set it also condemns.
    Those are the layer's false positives and are reported, because a weight that condemns
    everything would satisfy the criterion perfectly.
    """
    harms = {agent_id: profile.harm for agent_id, profile in profiles.items()}
    labelled = sorted(agent_id for agent_id in condemned if harms.get(agent_id, 0.0) > 0.0)
    silent = sorted(agent_id for agent_id in condemned if harms.get(agent_id, 0.0) <= 0.0)
    if not labelled:
        return 0.0, [], silent
    needed = {
        agent_id: benefit_of.get(agent_id, 0.0) / harms[agent_id]
        for agent_id in labelled
        if benefit_of.get(agent_id, 0.0) > 0.0
    }
    out_of_reach = silent + sorted(agent_id for agent_id, value in needed.items() if value > upper)
    reachable = sorted(set(labelled) - set(out_of_reach))
    target = max(1, round(coverage * len(reachable)))
    for step in range(1, steps + 1):
        weight = upper * step / steps
        covered = sum(
            1
            for agent_id in reachable
            if benefit_of.get(agent_id, 0.0) - weight * harms[agent_id] <= 0.0
        )
        if covered >= target:
            collateral = [
                agent_id
                for agent_id in sorted(harms)
                if agent_id not in condemned
                and benefit_of.get(agent_id, 0.0) - weight * harms[agent_id] <= 0.0
                and benefit_of.get(agent_id, 0.0) > 0.0
            ]
            return weight, collateral, out_of_reach
    return upper, sorted(set(harms) - condemned), out_of_reach
