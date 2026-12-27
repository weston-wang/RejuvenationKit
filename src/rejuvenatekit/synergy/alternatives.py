"""Structural alternatives to the model's default assumptions, for testing a null.

The model says combinations in this catalog are almost never worth more than their parts.
That conclusion leans on three choices that are modelling, not biology: every node responds
through a concave saturation, lifespan is read off one node reached by a weighted sum of
paths, and an agent's harm does not depend on what it is taken with. Each choice pushes
towards sub-additivity, so the null has to be shown to survive their opposites.

This module holds the opposites.

* A **Hill node response** with cooperativity, which lives in
  :meth:`rejuvenatekit.synergy.network.MechanismNetwork.simulate` and is convex below its
  half-saturation point: two sub-threshold agents can then beat their own sum.
* A **competing-hazards lifespan readout**, where each hallmark of aging carries a share of
  mortality and an intervention cuts the share it acts on. Lifespan goes as the reciprocal
  of total mortality, which is convex, so two agents cutting *different* hazards compound
  rather than share a saturating node.
* **Harm cancellation**, where one agent relieves the organ hazard that limits another's
  dose, so the pair's net benefit can exceed the sum of the two net benefits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from rejuvenatekit.synergy.network import MechanismNetwork
from rejuvenatekit.synergy.toxicity import ORGAN_SEVERITY, AgentToxicity

__all__ = [
    "HALLMARK_MORTALITY_SHARES",
    "ORGAN_RELIEF",
    "CompetingHazards",
    "relieved_organ_risks",
]

# How the hallmarks of aging divide total mortality in an old dog. These are a prior, not a
# measurement: they are deliberately flat, so that no hallmark can dominate the readout by
# assumption, with a little more weight where canine mortality data is clearest (neoplasia
# and organ failure follow senescence, inflammation and mitochondrial decline).
HALLMARK_MORTALITY_SHARES: dict[str, float] = {
    "cellular_senescence": 0.15,
    "altered_intercellular_communication": 0.15,
    "mitochondrial_dysfunction": 0.15,
    "deregulated_nutrient_sensing": 0.12,
    "genomic_instability": 0.10,
    "loss_of_proteostasis": 0.08,
    "disabled_macroautophagy": 0.08,
    "stem_cell_exhaustion": 0.07,
    "epigenetic_alteration": 0.05,
    "telomere_attrition": 0.03,
    "dysbiosis": 0.02,
}

# An organ hazard and the mechanism node whose rise relieves it. Only where the relief is a
# mechanism the graph already carries: an antioxidant pool against oxidative injury, barrier
# integrity against gut-lining injury. An empty mapping would make harm cancellation
# untestable, and a generous one would manufacture the result.
ORGAN_RELIEF: dict[str, tuple[str, float]] = {
    "HEPATOCYTE_INJURY": ("GSH_POOL", 0.5),
    "OXIDATIVE_HEMOLYSIS": ("GSH_POOL", 0.5),
    "GI_MUCOSAL_INJURY": ("TIGHT_JUNCTION", 0.4),
    "RENAL_TUBULAR_INJURY": ("GSH_POOL", 0.3),
}


@dataclass(frozen=True)
class CompetingHazards:
    """Lifespan as the reciprocal of a sum of hallmark-specific mortality hazards.

    Each hallmark carries a share of total mortality. An intervention's effect on a
    hallmark is the average, over that hallmark's nodes, of the node's state signed by its
    polarity towards the outcome basket, which says whether a rise in that node is good.
    Cutting hazard ``r`` from a hallmark multiplies its share by ``1 - r``, and lifespan is
    the reciprocal of what is left.

    Two agents cutting the same hallmark share one share and are redundant. Two agents
    cutting different hallmarks compound: cutting two independent causes of death is worth
    more than the sum of cutting either, which is the structural opposite of a saturating
    node and the reason this readout is here.
    """

    network: MechanismNetwork
    shares: dict[str, float]
    ceiling: float = 0.9

    def hazard_reduction(
        self, states: npt.NDArray[np.float64], polarity: npt.NDArray[np.float64]
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Fractional cut in each hallmark's mortality, per draw."""
        signed = states * np.sign(polarity)
        out: dict[str, npt.NDArray[np.float64]] = {}
        for hallmark in self.shares:
            columns = [
                position for position, name in enumerate(self.network.hallmark) if name == hallmark
            ]
            if not columns:
                continue
            value = signed[:, columns].mean(axis=1)
            out[hallmark] = np.clip(value, 0.0, self.ceiling)
        return out

    def percent(
        self, states: npt.NDArray[np.float64], polarity: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Percentage change in median lifespan under the competing-hazards readout."""
        reductions = self.hazard_reduction(states, polarity)
        total = sum(self.shares.get(name, 0.0) for name in reductions)
        if total <= 0:
            return np.zeros(states.shape[0])
        remaining = sum(self.shares[name] * (1.0 - cut) for name, cut in reductions.items())
        gain: npt.NDArray[np.float64] = (total / np.clip(remaining, 1e-6, None)) - 1.0
        return gain


def relieved_organ_risks(
    agent: AgentToxicity,
    relief_state: dict[str, float],
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Organ risks for one agent after another agent's mechanism relieves what it can.

    ``relief_state`` is the steady state of the relieving nodes under everything else in the
    regimen. A node at state ``s`` cancels at most ``s`` times the organ's own relief
    ceiling, so a hazard can be softened but never argued away: there is no measurement
    behind complete cancellation, and the organ reserve is still being spent.
    """
    out: dict[str, float] = {}
    for organ, risk in agent.organ_risks(rng).items():
        mapped = ORGAN_RELIEF.get(organ)
        probability = risk.probability
        if mapped is not None:
            node, ceiling = mapped
            relief = float(np.clip(relief_state.get(node, 0.0), 0.0, 1.0)) * ceiling
            probability *= 1.0 - relief
        out[organ] = probability * ORGAN_SEVERITY.get(organ, 0.5)
    return out
