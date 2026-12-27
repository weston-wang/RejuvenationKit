"""Score what is unknown instead of reporting that it is unknown.

Two gaps in this catalog have been filled with the word "unknown": an agent whose mechanism
nobody has published, and an agent whose toxicity nobody has measured. Both are statements
about the literature rather than about the agent, and both can be modelled, which is what
toxicology and pharmacology already do when the measurement does not exist.

**Mechanism, by marginalising over hypotheses.** An undisclosed agent is not a blank. What
is public usually constrains it to a short list of mechanisms, each of which can be written
out as a full annotation. Scoring the list under a prior and mixing the draws gives a
distribution that carries the uncertainty rather than discarding the agent: the mean lands
between the hypotheses and the interval is wide, which is the honest shape of "we know the
class but not the molecule". This is model averaging, and it sits on the same draws as the
graph's own structural uncertainty, so the two kinds of ignorance compound correctly.

**Toxicity, by read-across.** When no threshold exists for a substance, regulatory
toxicology predicts one from substances that resemble it. Here the resemblance is the
catalog's own category plus, where both are defined compounds, their molecular weight class,
and the prediction is the geometric mean of the neighbours' adjusted thresholds, carrying an
extra factor for the read-across itself. A predicted threshold is marked as predicted
everywhere it is used, and the spread of the neighbours becomes the interval, so an agent
with disagreeing analogues is reported as less certain rather than as safe.

Neither of these invents data. They state what the model believes given what is known about
similar things, with intervals wide enough to say how little that is.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rejuvenatekit.synergy.catalog import AgentRecord, TargetLink
from rejuvenatekit.synergy.toxicity import SPECIES_FACTORS, AgentToxicity, ToxEndpoint

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

# What a prediction from analogues costs on top of the usual allowances. Read-across is
# weaker evidence than a measurement in the substance itself, and this is where that is
# charged: it is registered in toxicity.SPECIES_FACTORS under "read_across", so a predicted
# threshold is divided by it wherever a margin of exposure is formed.
READ_ACROSS_FACTOR = SPECIES_FACTORS["read_across"]

__all__ = [
    "FOOD_G_PER_KG_BODY_WEIGHT",
    "FOOD_KCAL_PER_G_AS_FED",
    "MAINTENANCE_KCAL_PER_KG075",
    "READ_ACROSS_FACTOR",
    "REFERENCE_WEIGHT_KG",
    "HypothesisSet",
    "MechanismHypothesis",
    "category_hypotheses",
    "derive_dose_per_kg",
    "food_g_per_kg_body_weight",
    "load_hypotheses",
    "mixture_scores",
    "predict_margin",
    "read_across_toxicity",
]


@dataclass(frozen=True)
class MechanismHypothesis:
    """One candidate mechanism for an agent whose own mechanism is not published."""

    name: str
    prior: float
    targets: tuple[TargetLink, ...]
    basis: str = ""

    def applied_to(self, agent: AgentRecord) -> AgentRecord:
        """Return the agent as it would be if this hypothesis were the true mechanism."""
        return replace(agent, targets=self.targets, annotated=True)


@dataclass(frozen=True)
class HypothesisSet:
    """The candidate mechanisms for one agent, with the priors they are mixed under."""

    agent_id: str
    hypotheses: tuple[MechanismHypothesis, ...]
    basis: str = ""

    @property
    def weights(self) -> npt.NDArray[np.float64]:
        """Priors, normalised."""
        raw = np.array([hypothesis.prior for hypothesis in self.hypotheses], dtype=float)
        total = raw.sum()
        if total <= 0:
            raise ValueError(f"hypothesis priors for {self.agent_id} do not sum above zero")
        normalised: npt.NDArray[np.float64] = raw / total
        return normalised


def load_hypotheses(path: Path | None = None) -> dict[str, HypothesisSet]:
    """Read the candidate mechanisms curated for agents with no published mechanism."""
    source = path or KNOWLEDGE_DIR / "mechanism_hypotheses.json"
    if not source.exists():
        return {}
    payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    out: dict[str, HypothesisSet] = {}
    for agent_id, block in payload.get("agents", {}).items():
        out[str(agent_id)] = HypothesisSet(
            agent_id=str(agent_id),
            basis=str(block.get("basis") or ""),
            hypotheses=tuple(
                MechanismHypothesis(
                    name=str(item["name"]),
                    prior=float(item["prior"]),
                    basis=str(item.get("basis") or ""),
                    targets=tuple(
                        TargetLink(
                            str(link["node"]), int(link["sign"]), float(link["confidence"]), True
                        )
                        for link in item.get("targets") or ()
                    ),
                )
                for item in block.get("hypotheses") or ()
            ),
        )
    return out


def mixture_scores(
    agents: dict[str, AgentRecord],
    hypotheses: HypothesisSet,
    score: Callable[[dict[str, AgentRecord]], npt.NDArray[np.float64]],
    seed: int = 0,
) -> npt.NDArray[np.float64]:
    """Draws from the mixture over an agent's candidate mechanisms.

    ``score`` is called once per hypothesis with the catalog as it would be if that
    hypothesis were true, and returns that world's draws. The returned sample takes each
    draw from a hypothesis chosen under the priors, so the spread between hypotheses enters
    the interval alongside the spread within each of them. A mean taken over this sample is
    the prior-weighted expectation, which is the number to report when the mechanism is the
    thing in doubt.
    """
    worlds = []
    for hypothesis in hypotheses.hypotheses:
        local = dict(agents)
        local[hypotheses.agent_id] = hypothesis.applied_to(agents[hypotheses.agent_id])
        worlds.append(np.asarray(score(local), dtype=float))
    stacked = np.stack(worlds)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(worlds), size=stacked.shape[1], p=hypotheses.weights)
    mixed: npt.NDArray[np.float64] = stacked[chosen, np.arange(stacked.shape[1])]
    return mixed


def category_hypotheses(
    agents: dict[str, AgentRecord],
    agent_id: str,
    neighbours: int = 4,
    null_prior: float = 0.25,
) -> HypothesisSet | None:
    """Build candidate mechanisms for an unannotated agent from its annotated neighbours.

    This is read-across for mechanism rather than for toxicity. An entry nobody has worked
    out is not mechanismless; it is a member of a class whose other members have been
    worked out, and the honest statement is that it probably does one of those things. The
    neighbours are the annotated entries of the same catalog category, taken in order of
    evidence grade, and they are mixed with a null hypothesis so that the possibility of no
    mechanism at all keeps its weight.
    """
    agent = agents.get(agent_id)
    if agent is None:
        return None
    pool = [
        other
        for other in agents.values()
        if other.agent_id != agent_id
        and other.category == agent.category
        and other.annotated
        and other.targets
        and not other.is_blend
    ]
    if not pool:
        return None
    pool.sort(key=lambda other: other.evidence_weight, reverse=True)
    chosen = pool[:neighbours]
    share = (1.0 - null_prior) / len(chosen)
    return HypothesisSet(
        agent_id=agent_id,
        basis=(
            f"no published mechanism; drawn from {len(chosen)} annotated entries in "
            f"category {agent.category!r}"
        ),
        hypotheses=(
            *(
                MechanismHypothesis(
                    name=f"acts like {other.name}",
                    prior=share,
                    basis="mechanism read-across within the catalog category",
                    # Confidence is halved: that the neighbour acts this way is better
                    # supported than that this entry shares the neighbour's mechanism.
                    targets=tuple(
                        TargetLink(link.node, link.sign, link.confidence * 0.5, True)
                        for link in other.targets
                    ),
                )
                for other in chosen
            ),
            MechanismHypothesis(
                name="no mechanism that reaches an outcome",
                prior=null_prior,
                basis="the null that keeps the mixture honest",
                targets=(),
            ),
        ),
    )


# A dog to convert per-animal and per-diet doses against, and how much food such a dog eats
# a day. The old figure here was a flat 2% of body weight, taken from the rule of thumb and
# wrong twice over: a dog eats to meet an energy need, not a fraction of its weight, and
# that need scales with the three-quarter power of weight, so a fixed percentage overfeeds
# the big dogs and underfeeds the small ones. Intake is now derived:
#
#     grams a day = maintenance energy / energy density = 110 kcal x kg^0.75 / kcal per gram
#
# 110 kcal/kg^0.75 is the usual adult pet-dog maintenance figure (the range given is 95 to
# 130), and 3.8 kcal/g is ordinary dry food as fed. That gives 13.7 g/kg/day at the 20 kg
# reference dog rather than 20, so every dose read off a share of the diet was overstated by
# about a factor of 1.5 and every margin of exposure understated by the same.
#
# As fed, not dry matter: it is the conservative choice for a harm model, since a kibble at
# 90% dry matter and a cooked fresh diet at 5 kcal/g of dry matter would both give a smaller
# number. The band across those is roughly 11 to 15 g/kg/day at 20 kg.
REFERENCE_WEIGHT_KG = 20.0
MAINTENANCE_KCAL_PER_KG075 = 110.0
FOOD_KCAL_PER_G_AS_FED = 3.8


def food_g_per_kg_body_weight(
    weight_kg: float = REFERENCE_WEIGHT_KG,
    kcal_per_g: float = FOOD_KCAL_PER_G_AS_FED,
) -> float:
    """Give the grams of food a dog of this weight eats per kilogram of itself per day."""
    if weight_kg <= 0 or kcal_per_g <= 0:
        raise ValueError("weight and energy density must both be positive")
    grams_per_day = MAINTENANCE_KCAL_PER_KG075 * weight_kg**0.75 / kcal_per_g
    return float(grams_per_day / weight_kg)


# The value at the reference dog, which is what the dose conversions below use.
FOOD_G_PER_KG_BODY_WEIGHT = food_g_per_kg_body_weight()

_PER_DAY = re.compile(
    r"(\d[\d,.]*)\s*(mg|g|mcg|iu)\b(?![\s/]*/?\s*kg)[^.;]{0,60}?"
    r"(?:a day|per day|daily|once daily|q24)",
    re.IGNORECASE,
)
_PERCENT_OF_DIET = re.compile(
    r"(\d[\d,.]*)\s*%\s*(?:of\s+)?(?:the\s+)?(?:dry\s+|as\s+fed\s+|complete\s+)?"
    r"(?:diet|food|feed|ration|matter)",
    re.IGNORECASE,
)
_PER_KG_FOOD = re.compile(
    r"(\d[\d,.]*)\s*(mg|g|mcg)\s*(?:per|/)\s*kg\s*(?:of\s+)?(?:food|feed|diet|as fed|dry matter)",
    re.IGNORECASE,
)


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def derive_dose_per_kg(text: str) -> tuple[float, str] | None:
    """Turn a dose written per animal or per diet into one per kilogram of body weight.

    The catalog states doses three ways, and only one of them divides straight into a
    toxicity threshold. A dose per animal is converted against a reference dog, and a dose
    written as a share of the diet against what such a dog eats. Both conversions are
    reported in the basis, because a reference dog is an assumption: a 5 kg terrier on the
    same tablet is taking four times this figure.
    """
    found = _PER_KG_FOOD.search(text)
    if found:
        value = _number(found.group(1))
        if value is not None:
            milligrams = value * (1000.0 if found.group(2).lower() == "g" else 1.0)
            milligrams = milligrams / 1000.0 if found.group(2).lower() == "mcg" else milligrams
            per_kg = milligrams * FOOD_G_PER_KG_BODY_WEIGHT / 1000.0
            return per_kg, (
                f"{found.group(0)} converted at {FOOD_G_PER_KG_BODY_WEIGHT:.1f} g of food "
                "per kg of body weight a day"
            )
    found = _PERCENT_OF_DIET.search(text)
    if found:
        value = _number(found.group(1))
        if value is not None:
            per_kg = value / 100.0 * FOOD_G_PER_KG_BODY_WEIGHT * 1000.0
            return per_kg, (
                f"{found.group(0)} converted at {FOOD_G_PER_KG_BODY_WEIGHT:.1f} g of food "
                "per kg of body weight a day"
            )
    best: float | None = None
    phrase = ""
    for match in _PER_DAY.finditer(text):
        value = _number(match.group(1))
        if value is None:
            continue
        unit = match.group(2).lower()
        if unit == "iu":
            continue  # an international unit is not a mass and cannot be divided by a dose
        milligrams = value * 1000.0 if unit == "g" else value / 1000.0 if unit == "mcg" else value
        if best is None or milligrams > best:
            best, phrase = milligrams, match.group(0)
    if best is None:
        return None
    return best / REFERENCE_WEIGHT_KG, (
        f"{phrase} divided by a {REFERENCE_WEIGHT_KG:.0f} kg reference dog"
    )


@dataclass
class PredictedThreshold:
    """A margin of exposure inferred from analogues rather than measured."""

    value: float
    neighbours: tuple[str, ...]
    spread: float
    node: str = "GENERAL_TOXICITY"

    @property
    def confidence(self) -> float:
        """Lower when the analogues disagree, which is what the spread measures."""
        return float(max(0.1, min(0.4, 0.4 / max(self.spread, 1.0))))


def _adjusted(endpoint: ToxEndpoint) -> float | None:
    """Threshold in mg/kg/day after its own species and endpoint allowances."""
    if not endpoint.scores_risk:
        return None
    return endpoint.value / endpoint.uncertainty_factor


def predict_margin(
    agent_id: str,
    category_of: dict[str, str],
    measured: dict[str, AgentToxicity],
    minimum_neighbours: int = 3,
) -> PredictedThreshold | None:
    """Predict a margin of exposure for one agent from its measured analogues.

    The transferable quantity is the margin, not the threshold. A threshold is a property
    of a substance's potency, and this catalog's categories mix bulk nutrients dosed in
    grams per kilogram with compounds dosed in micrograms: predicting collagen peptides'
    threshold from a potent neighbour's put it at a margin of 0.012, which is an artefact of
    the arithmetic and not a finding about collagen. A margin is dimensionless and says
    something that does carry across a category: how far below its own threshold a product
    of this kind is usually dosed.

    The prediction is the geometric mean of the neighbours' margins, with the geometric
    standard deviation setting the confidence. Fewer than ``minimum_neighbours`` measured
    neighbours and nothing is predicted: a prediction from one analogue is an analogy.
    """
    category = category_of.get(agent_id, "")
    margins: list[float] = []
    names: list[str] = []
    for other_id, record in measured.items():
        if other_id == agent_id or category_of.get(other_id, "") != category:
            continue
        if record.preparation_mismatch or record.dose is None:
            continue
        found = [
            endpoint.margin_of_exposure(record.dose)
            for endpoint in record.endpoints
            if endpoint.margin_of_exposure(record.dose) is not None
        ]
        usable = [value for value in found if value is not None and value > 0]
        if not usable:
            continue
        margins.append(min(usable))
        names.append(other_id)
    if len(margins) < minimum_neighbours:
        return None
    logs = np.log(np.array(margins, dtype=float))
    return PredictedThreshold(
        value=float(np.exp(logs.mean())),
        neighbours=tuple(names),
        spread=float(np.exp(logs.std(ddof=1))) if len(margins) > 1 else 1.0,
    )


def read_across_toxicity(
    toxicity: dict[str, AgentToxicity],
    category_of: dict[str, str],
    doses: dict[str, float],
) -> dict[str, AgentToxicity]:
    """Fill every agent that has a dose but no usable threshold with a predicted one.

    The predicted endpoint carries ``species="read_across"`` so that nothing downstream can
    mistake it for a measurement, and :data:`READ_ACROSS_FACTOR` on top of the neighbours'
    own allowances. Agents already measured are returned unchanged.
    """
    measured = {
        agent_id: record
        for agent_id, record in toxicity.items()
        if record.measurable and not record.preparation_mismatch
    }
    out = dict(toxicity)
    for agent_id, dose in doses.items():
        held = toxicity.get(agent_id)
        if held is not None and held.measurable:
            continue
        predicted = predict_margin(agent_id, category_of, measured)
        if predicted is None or dose <= 0:
            continue
        # The predicted quantity is a margin; it becomes a threshold again by multiplying
        # by this agent's own dose, which keeps everything downstream unchanged while the
        # prediction itself stays dimensionless. The read-across factor is charged where
        # every other allowance is, through the endpoint's species field.
        endpoint = ToxEndpoint(
            node=predicted.node,
            kind="dose_threshold_mg_per_kg_day",
            value=predicted.value * dose * READ_ACROSS_FACTOR,
            species="read_across",
            endpoint="NOAEL",
            confidence=predicted.confidence,
            basis=(
                f"predicted from {len(predicted.neighbours)} measured entries in the same "
                f"category: their margins of exposure have a geometric mean of "
                f"{predicted.value:.3g} and a spread of {predicted.spread:.2g}x"
            ),
        )
        # Where the record carries no dose, the one supplied here is what makes the entry
        # scoreable at all, so it replaces the empty field rather than being ignored.
        has_dose = held is not None and held.dose is not None
        out[agent_id] = AgentToxicity(
            agent_id=agent_id,
            dose_low=held.dose_low if has_dose and held is not None else dose,
            dose_high=held.dose_high if has_dose and held is not None else dose,
            dose_basis=(
                held.dose_basis
                if has_dose and held is not None
                else "dose supplied from the catalog text"
            ),
            endpoints=((*held.endpoints, endpoint) if held else (endpoint,)),
            notes=((*held.notes, "threshold predicted by read-across") if held else ()),
            preparation_mismatch=False,
        )
    return out
