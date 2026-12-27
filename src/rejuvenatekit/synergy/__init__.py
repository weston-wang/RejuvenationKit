"""Predict which combinations of aging interventions depart from additivity.

The catalog this model reads scores single agents. Owners do not give single agents; they
give five at once, and no trial has tested those stacks. This package predicts the
direction and rough size of the departure from additivity for a pair, from three layers:

* :mod:`rejuvenatekit.synergy.pk` treats a dose schedule as a signal and asks whether two
  agents are present at a target at the same time, and whether a regimen covers a target
  that responds fast.
* :mod:`rejuvenatekit.synergy.network` propagates each agent's action through a signed,
  saturating mechanism graph in which a few nodes need two substrates at once.
* :mod:`rejuvenatekit.synergy.microbiome` covers substrates, converter taxa and first-pass
  metabolism, where the interaction is invisible in the host graph.

:mod:`rejuvenatekit.synergy.stack` lifts the same three layers from pairs to whole regimens,
which is the question an owner actually has: saturation is then shared across every agent
touching a node, and a substrate gate can take an input from a third agent.
:mod:`rejuvenatekit.synergy.lifespan` puts the lifespan outcome on a scale an owner can
read, percent of median lifespan, anchored on the one randomised lifespan result in dogs.
:mod:`rejuvenatekit.synergy.toxicity` scores harm as a margin of exposure: a measured
toxicity threshold over the dose actually given. It supersedes
:mod:`rejuvenatekit.synergy.risk`, which read hazard phrases out of each entry's safety
text and so ranked agents by how carefully that text was written.

Predictions are hypotheses for choosing what to test, not evidence that a combination
works. See :mod:`rejuvenatekit.synergy.evaluation` for what has and has not been checked.
"""

from rejuvenatekit.synergy.catalog import AgentRecord, TargetLink, load_agents
from rejuvenatekit.synergy.evaluation import (
    ITP_BENCHMARK,
    RecoveryResult,
    calibrate_gain,
    known_combination_pairs,
    rank_correlation,
    recovery_auc,
)
from rejuvenatekit.synergy.lifespan import (
    ANCHOR_PERCENT,
    LifespanEstimate,
    LifespanScale,
    lifespan_scores,
)
from rejuvenatekit.synergy.microbiome import MicrobialInteraction, MicrobialLayer
from rejuvenatekit.synergy.network import (
    OUTCOME_WEIGHTS,
    SUBSTRATE_GATES,
    MechanismNetwork,
    SampledNetwork,
)
from rejuvenatekit.synergy.pk import (
    ExposureSpectrum,
    Regimen,
    engagement_factor,
    exposure_spectrum,
    node_effect_signal,
    temporal_overlap,
    timescale_separation,
)
from rejuvenatekit.synergy.risk import (
    HAZARD_LEXICON,
    RiskProfile,
    calibrate_harm_weight,
    load_risk_profiles,
    stack_harm,
)
from rejuvenatekit.synergy.scoring import AgentDrive, PairPrediction, SynergyModel
from rejuvenatekit.synergy.stack import StackPrediction, StackScorer, StackSearch
from rejuvenatekit.synergy.toxicity import (
    AgentToxicity,
    OrganRisk,
    ToxEndpoint,
    hazard_from_moe,
    load_toxicity,
    regimen_risk,
)

__all__ = [
    "ANCHOR_PERCENT",
    "HAZARD_LEXICON",
    "ITP_BENCHMARK",
    "OUTCOME_WEIGHTS",
    "SUBSTRATE_GATES",
    "AgentDrive",
    "AgentRecord",
    "AgentToxicity",
    "ExposureSpectrum",
    "LifespanEstimate",
    "LifespanScale",
    "MechanismNetwork",
    "MicrobialInteraction",
    "MicrobialLayer",
    "OrganRisk",
    "PairPrediction",
    "RecoveryResult",
    "Regimen",
    "RiskProfile",
    "SampledNetwork",
    "StackPrediction",
    "StackScorer",
    "StackSearch",
    "SynergyModel",
    "TargetLink",
    "ToxEndpoint",
    "calibrate_gain",
    "calibrate_harm_weight",
    "engagement_factor",
    "exposure_spectrum",
    "hazard_from_moe",
    "known_combination_pairs",
    "lifespan_scores",
    "load_agents",
    "load_risk_profiles",
    "load_toxicity",
    "node_effect_signal",
    "rank_correlation",
    "recovery_auc",
    "regimen_risk",
    "stack_harm",
    "temporal_overlap",
    "timescale_separation",
]
