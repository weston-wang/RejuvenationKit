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
    "READ_ACROSS_FACTOR",
    "HypothesisSet",
    "MechanismHypothesis",
    "category_hypotheses",
    "load_hypotheses",
    "mixture_scores",
    "predict_threshold",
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


@dataclass
class PredictedThreshold:
    """A toxicity threshold inferred from analogues rather than measured."""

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


def predict_threshold(
    agent_id: str,
    category_of: dict[str, str],
    measured: dict[str, AgentToxicity],
    minimum_neighbours: int = 3,
) -> PredictedThreshold | None:
    """Predict a general toxicity threshold for one agent from its measured analogues.

    Neighbours are the entries in the same catalog category whose thresholds were measured
    and whose preparation matches what they sell. The prediction is the geometric mean of
    their adjusted thresholds, because these span orders of magnitude, and the spread is the
    geometric standard deviation, which is what makes the prediction more or less confident.
    An agent in a category with too few measured neighbours gets nothing: a prediction from
    one analogue is an analogy, not a model.
    """
    category = category_of.get(agent_id, "")
    values: list[float] = []
    names: list[str] = []
    for other_id, record in measured.items():
        if other_id == agent_id or category_of.get(other_id, "") != category:
            continue
        if record.preparation_mismatch:
            continue
        adjusted = [value for value in map(_adjusted, record.endpoints) if value is not None]
        if not adjusted:
            continue
        values.append(min(adjusted))
        names.append(other_id)
    if len(values) < minimum_neighbours:
        return None
    logs = np.log(np.array(values, dtype=float))
    return PredictedThreshold(
        value=float(np.exp(logs.mean())),
        neighbours=tuple(names),
        spread=float(np.exp(logs.std(ddof=1))) if len(values) > 1 else 1.0,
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
        predicted = predict_threshold(agent_id, category_of, measured)
        if predicted is None or dose <= 0:
            continue
        endpoint = ToxEndpoint(
            node=predicted.node,
            kind="dose_threshold_mg_per_kg_day",
            # Stored before the read-across allowance, which is applied where the margin
            # of exposure is formed, exactly as a rodent study's interspecies factor is.
            value=predicted.value,
            species="read_across",
            endpoint="NOAEL",
            confidence=predicted.confidence,
            basis=(
                f"predicted from {len(predicted.neighbours)} measured entries in the same "
                f"category, geometric mean {predicted.value:.3g} mg/kg/day, "
                f"spread {predicted.spread:.2g}x"
            ),
        )
        out[agent_id] = AgentToxicity(
            agent_id=agent_id,
            dose_low=held.dose_low if held else dose,
            dose_high=held.dose_high if held else dose,
            dose_basis=held.dose_basis if held else "",
            endpoints=((*held.endpoints, endpoint) if held else (endpoint,)),
            notes=((*held.notes, "threshold predicted by read-across") if held else ()),
            preparation_mismatch=False,
        )
    return out
