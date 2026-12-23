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
    "HAZARD_LEXICON",
    "RiskProfile",
    "calibrate_harm_weight",
    "load_risk_profiles",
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

# Phrases that mark a dose ceiling close enough to a used dose to matter. An agent with a
# stated ceiling is not thereby dangerous; it is an agent whose dose has to be counted.
MARGIN_PHRASES: tuple[str, ...] = (
    "ceiling",
    "upper limit",
    "do not exceed",
    "narrow",
    "overdose",
    "toxic if overdosed",
    "stay below",
    "maximum tolerated",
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

    @property
    def harm(self) -> float:
        """Total hazard of the agent on its own.

        A stated ceiling or a known toxic dose raises the hazard by a quarter rather than
        creating one: it means the agent has a dose at which it hurts and somebody has
        found it, which is a reason for care and also a sign the agent has been studied.
        """
        total = sum(self.channels.values())
        if self.dose_margin_stated or self.toxic_dose_known:
            total *= 1.25
        return total

    @property
    def worst_channel(self) -> str:
        """The channel carrying most of this agent's hazard."""
        if not self.channels:
            return ""
        return max(self.channels, key=lambda channel: self.channels[channel])


def load_risk_profiles(evidence_dir: Path) -> dict[str, RiskProfile]:
    """Read one hazard profile per entry from the evidence files' safety fields.

    The text is data written by the evidence run, not instructions, and it is read only for
    the phrases in :data:`HAZARD_LEXICON`. An entry with no safety text gets an empty
    profile, which scores zero harm and is therefore the optimistic reading; entries like
    that are worth listing before trusting a regimen that contains one.
    """
    profiles: dict[str, RiskProfile] = {}
    for path in sorted(Path(evidence_dir).glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or "id" not in payload:
            continue
        safety = payload.get("safety") or {}
        text = str(safety.get("text") or "")
        interactions = str(safety.get("interactions") or "")
        sentences = _sentences(text + " " + interactions)
        channels: dict[str, float] = {}
        for channel, (phrases, severity) in HAZARD_LEXICON.items():
            hits = sum(
                1 for sentence in sentences for phrase in phrases if _asserted(sentence, phrase)
            )
            if hits:
                # Repeated mentions of one channel are evidence of emphasis, not of
                # proportionally more harm, so the count is compressed.
                channels[channel] = severity * (1.0 + 0.3 * (min(hits, 5) - 1))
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
            dose_margin_stated=any(
                phrase in (text + interactions).lower() for phrase in MARGIN_PHRASES
            ),
            toxic_dose_known=bool(safety.get("toxic_dose_dogs")),
            evidence_sentences=len(sentences),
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
      its own ceiling, so its hazard is scaled by the rescue, and only for agents with a
      ceiling or a known toxic dose. Nothing is added for an agent nobody has dosed to harm.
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
        if multiplier > 1.0 and (profile.dose_margin_stated or profile.toxic_dose_known):
            scale = min(multiplier, 2.0)
        factor = 1.25 if (profile.dose_margin_stated or profile.toxic_dose_known) else 1.0
        for channel, value in profile.channels.items():
            channels[channel] = channels.get(channel, 0.0) + value * factor * scale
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
) -> tuple[float, list[str]]:
    """Smallest harm weight at which every condemned entry scores non-positive.

    ``condemned`` is the set of entries the catalog grades N or calls avoid: the only
    harm labels available, and not ones this layer was built from. The returned weight is
    the smallest on a grid that drives all of them to zero or below, together with the
    entries outside that set which the same weight also condemns. Those are the layer's
    false positives and are reported, because a weight that condemns everything would
    satisfy the criterion perfectly.
    """
    harms = {agent_id: profile.harm for agent_id, profile in profiles.items()}
    for step in range(1, steps + 1):
        weight = upper * step / steps
        if all(
            benefit_of.get(agent_id, 0.0) - weight * harms.get(agent_id, 0.0) <= 0.0
            for agent_id in condemned
            if agent_id in harms
        ):
            collateral = [
                agent_id
                for agent_id in sorted(harms)
                if agent_id not in condemned
                and benefit_of.get(agent_id, 0.0) - weight * harms[agent_id] <= 0.0
                and benefit_of.get(agent_id, 0.0) > 0.0
            ]
            return weight, collateral
    return upper, sorted(set(harms) - condemned)
