"""Put the lifespan outcome on a scale a dog owner can read: percent of median lifespan.

The network's LIFESPAN node carries an arbitrary unit. Nothing can be said about years
until that unit is tied to a measured lifespan result, and only one exists in dogs: the
Purina lifelong Labrador restriction study, where the restricted dogs' median lifespan was
13.0 years against 11.2, a gain of 16.1%.

That single trial fixes one scalar, and this module does no more than apply it. Percent is
the right unit for the reason breeds make it so: a Great Dane and a Chihuahua differ by
nearly a factor of two in median lifespan, so a gain stated in years is a statement about a
breed as much as about an intervention, while a proportional gain is comparable across
them. Years come back by multiplying the percentage by that breed's own median.

What the scale does not buy:

- It is one anchor, so it sets the size of the whole scale. An error in the Labrador
  result's transfer to other dogs moves every number here by the same factor, and the
  ordering between agents is far better determined than the absolute percentages.
- The map is linear while the network is saturating. Near the anchor that is what linear
  means; far above it the network's own saturation, not this scale, is what bends the
  curve, and a percentage read off an agent scoring many times the anchor should be
  treated as an extrapolation.
- A percentage here is a prediction about the mechanism graph, not a measured survival
  effect. The interval reported with it covers structural uncertainty in the graph alone:
  it is not a confidence interval on a trial that has not been run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rejuvenatekit.synergy.catalog import AgentRecord
from rejuvenatekit.synergy.scoring import SynergyModel

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

__all__ = [
    "ANCHOR_AGENT_ID",
    "ANCHOR_PERCENT",
    "LifespanAnchor",
    "LifespanEstimate",
    "LifespanScale",
    "lifespan_scores",
    "load_anchors",
    "strip_direct_lifespan_edges",
]

# Purina lifelong Labrador study: median 13.0 years restricted against 11.2 control.
ANCHOR_PERCENT = 100.0 * (13.0 - 11.2) / 11.2
ANCHOR_AGENT_ID = "003-keep-the-dog-lean-about-25-less-food-than-free-fee"


@dataclass(frozen=True)
class LifespanAnchor:
    """One intervention whose effect on median lifespan was measured."""

    agent_id: str
    percent: float
    species: str
    weight: float
    basis: str


def load_anchors(path: Path | None = None) -> tuple[LifespanAnchor, ...]:
    """Read the measured lifespan outcomes the mechanism paths are fitted to."""
    source = path or KNOWLEDGE_DIR / "lifespan_anchors.json"
    if not source.exists():
        return ()
    payload = json.loads(source.read_text(encoding="utf-8"))
    return tuple(
        LifespanAnchor(
            agent_id=str(item["agent_id"]),
            percent=float(item["percent"]),
            species=str(item.get("species") or ""),
            weight=float(item.get("weight", 1.0)),
            basis=str(item.get("basis") or ""),
        )
        for item in payload.get("anchors", ())
    )


def strip_direct_lifespan_edges(agents: dict[str, AgentRecord]) -> dict[str, AgentRecord]:
    """Remove every agent's direct annotation on the LIFESPAN node.

    A direct lifespan target is a measured outcome written into the graph as if it were a
    mechanism, and it short-circuits everything this model is for: an agent that carries one
    scores through it, while an agent with only a mechanism must cross a chain whose
    confidences multiply and whose saturation attenuates. Caloric restriction reached +16%
    chiefly through its own direct edge, while complete suppression of the insulin axis was
    worth +1.2%, which is a statement about that asymmetry and not about insulin.

    With the direct edges removed, every prediction is carried by mechanism alone, and the
    scale can be fitted against several measured outcomes rather than tied to one.
    """
    return {
        agent_id: replace(
            agent, targets=tuple(link for link in agent.targets if link.node != "LIFESPAN")
        )
        for agent_id, agent in agents.items()
    }


@dataclass(frozen=True)
class LifespanEstimate:
    """Predicted change in median lifespan, as a percentage, with its structural interval."""

    agent_ids: tuple[str, ...]
    percent_median: float
    percent_mean: float
    percent_low: float
    percent_high: float
    probability_positive: float
    extrapolation: bool

    @property
    def years_for(self) -> float:
        """Percent as a fraction, to multiply by a breed's own median lifespan in years."""
        return self.percent_median / 100.0


def lifespan_scores(model: SynergyModel, agent_ids: tuple[str, ...]) -> npt.NDArray[np.float64]:
    """Per-draw state of the LIFESPAN node when every agent in ``agent_ids`` is given.

    This is the lifespan node alone, not the weighted basket of outcomes that
    :meth:`SynergyModel.benefit_of` scores, because a percentage of lifespan cannot be read
    off a score that also contains joint pain and cognition.
    """
    from rejuvenatekit.synergy.stack import StackScorer

    state = StackScorer(model).states(agent_ids)
    scores: npt.NDArray[np.float64] = state[:, model.network.index["LIFESPAN"]]
    return scores


@dataclass
class LifespanScale:
    """The one scalar that turns LIFESPAN node units into percent of median lifespan."""

    model: SynergyModel
    percent_per_unit: float
    anchor_units: float

    @classmethod
    def calibrate(cls, model: SynergyModel, anchor_id: str = ANCHOR_AGENT_ID) -> LifespanScale:
        """Fit the scale so the anchor intervention predicts its measured gain.

        The anchor is caloric restriction, the only intervention with a randomised lifespan
        result in dogs. Everything else is read against it.
        """
        if anchor_id not in model.agents:
            raise KeyError(f"anchor agent {anchor_id!r} is not in the catalog")
        anchor_units = float(np.mean(lifespan_scores(model, (anchor_id,))))
        if anchor_units <= 0:
            raise ValueError("the anchor scores no lifespan effect; the scale is undefined")
        return cls(
            model=model,
            percent_per_unit=ANCHOR_PERCENT / anchor_units,
            anchor_units=anchor_units,
        )

    @classmethod
    def fit_to_outcomes(
        cls,
        model: SynergyModel,
        anchors: tuple[LifespanAnchor, ...] | None = None,
    ) -> tuple[LifespanScale, dict[str, float]]:
        """Fit one scale so mechanism alone reproduces every measured lifespan outcome.

        ``model`` must already be built on a catalog with the direct lifespan edges removed
        by :func:`strip_direct_lifespan_edges`, so that each anchor is predicted from its
        mechanism rather than from its own result written back into the graph. The scale is
        the weighted least-squares slope through the origin, which is the only free
        parameter: there is no intercept, because an agent that drives nothing must predict
        nothing.

        Returns the scale and the residual of each anchor in percentage points. The nulls
        matter most: they are what stops the slope from running away, and a positive
        residual on one of them is the model claiming an effect that was looked for and not
        found.
        """
        anchors = anchors if anchors is not None else load_anchors()
        present = [anchor for anchor in anchors if anchor.agent_id in model.agents]
        if not present:
            raise ValueError("no anchor agent is in this catalog")
        units = {
            anchor.agent_id: float(np.mean(lifespan_scores(model, (anchor.agent_id,))))
            for anchor in present
        }
        numerator = sum(
            anchor.weight * units[anchor.agent_id] * anchor.percent for anchor in present
        )
        denominator = sum(anchor.weight * units[anchor.agent_id] ** 2 for anchor in present)
        if denominator <= 0:
            raise ValueError("the anchors drive nothing; the scale is undefined")
        slope = numerator / denominator
        residuals = {
            anchor.agent_id: slope * units[anchor.agent_id] - anchor.percent for anchor in present
        }
        return (
            cls(model=model, percent_per_unit=slope, anchor_units=units[present[0].agent_id]),
            residuals,
        )

    def estimate(self, agent_ids: tuple[str, ...]) -> LifespanEstimate:
        """Predicted percent change in median lifespan for a regimen, with its interval."""
        key = tuple(sorted(set(agent_ids)))
        percent = lifespan_scores(self.model, key) * self.percent_per_unit
        return LifespanEstimate(
            agent_ids=key,
            percent_median=float(np.median(percent)),
            percent_mean=float(np.mean(percent)),
            percent_low=float(np.quantile(percent, 0.1)),
            percent_high=float(np.quantile(percent, 0.9)),
            probability_positive=float((percent > 0).mean()),
            # Above roughly twice the anchor the linear map is reading the saturating part
            # of the network through a straight line, and says more about the scale than
            # about the agent.
            extrapolation=bool(float(np.mean(percent)) > 2.0 * ANCHOR_PERCENT),
        )
