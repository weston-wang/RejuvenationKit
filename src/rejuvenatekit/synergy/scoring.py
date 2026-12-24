"""Combine the three layers into an interaction prediction for a pair of agents.

The prediction is the departure of the pair from additivity on the benefit score, with a
credible interval from Monte Carlo draws over the knowledge priors:

    departure = benefit(A and B together) - benefit(A) - benefit(B)

A positive departure is synergy, a negative one is the far more common outcome of two
agents sharing a saturating mechanism. The ratio normalises the departure by the size of
the two single-agent effects, so it is comparable across pairs.

Nothing here is fitted to combination outcomes. No dog has been given most of these pairs,
so there is nothing to fit. These are mechanistic hypotheses with their uncertainty stated,
for choosing which combination to test first, not evidence that a combination works.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np
import numpy.typing as npt

from rejuvenatekit.synergy.catalog import AgentRecord
from rejuvenatekit.synergy.microbiome import MicrobialInteraction, MicrobialLayer
from rejuvenatekit.synergy.network import MechanismNetwork, SampledNetwork
from rejuvenatekit.synergy.pk import (
    Regimen,
    engagement_factor,
    exposure_spectrum,
    node_effect_signal,
    temporal_overlap,
    timescale_separation,
)

__all__ = ["AgentDrive", "PairPrediction", "SynergyModel"]


@dataclass(frozen=True)
class AgentDrive:
    """An agent's drive on every mechanism node, per Monte Carlo draw."""

    agent_id: str
    drive: npt.NDArray[np.float64]
    engagement: dict[str, float]
    taus: tuple[float, ...]
    effect_signals: dict[str, npt.NDArray[np.float64]]

    @property
    def regimen_limited_nodes(self) -> tuple[str, ...]:
        """Target nodes this regimen engages at less than 90% of a flat exposure."""
        return tuple(sorted(node for node, value in self.engagement.items() if value < 0.9))


@dataclass(frozen=True)
class PairPrediction:
    """What the model says about one pair."""

    first_id: str
    second_id: str
    first_name: str
    second_name: str
    departure_median: float
    departure_low: float
    departure_high: float
    ratio_median: float
    probability_synergy: float
    benefit_first: float
    benefit_second: float
    benefit_together: float
    shared_nodes: tuple[str, ...]
    gated_nodes: tuple[str, ...]
    hallmarks_covered: int
    timescale_separation: float
    timing_sensitivity: float
    microbial_class: str
    microbial_note: str
    evidence_weight: float
    already_combined: bool
    interaction_type: str
    rationale: str

    @property
    def priority(self) -> float:
        """Ranking score: mechanistic synergy, discounted by single-agent evidence."""
        return self.probability_synergy * max(self.ratio_median, 0.0) * self.evidence_weight


class SynergyModel:
    """Scores pairs of catalog agents for departure from additivity."""

    def __init__(
        self,
        agents: dict[str, AgentRecord],
        network: MechanismNetwork | None = None,
        microbial: MicrobialLayer | None = None,
        draws: int = 1,
        seed: int | None = None,
        samples_per_period: int = 128,
        gain: float = 1.0,
        response: str = "tanh",
        hill_exponent: float | npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Prepare the network, the microbial layer and the Monte Carlo draws."""
        self.agents = agents
        self.network = network or MechanismNetwork.load()
        self.microbial = microbial or MicrobialLayer.load()
        self.draws = draws
        self.seed = seed
        self.rng = np.random.default_rng(seed) if seed is not None else None
        self.samples_per_period = samples_per_period
        self.gain = gain
        # The node response is a structural choice, not a measurement, so it is a knob the
        # sensitivity analysis can turn. See tools/run_synergy_sensitivity.py.
        self.response = response
        # No exponent given and a Hill response asked for means: take the cooperativity of
        # each node from the evidence file rather than imposing one number on the graph.
        self.hill_exponent = (
            self.network.hill_exponents() if hill_exponent is None else hill_exponent
        )
        self.sampled: SampledNetwork = self.network.sample(draws=draws, rng=self.rng)
        self._drives: dict[str, AgentDrive] = {}
        self._benefit: dict[str, npt.NDArray[np.float64]] = {}

    # ----- layer 1 and 3: exposure-weighted drive -------------------------------------
    def drive_for(self, agent_id: str, exposure_multiplier: float = 1.0) -> AgentDrive:
        """Drive vector for one agent, cached at a multiplier of 1."""
        if exposure_multiplier == 1.0 and agent_id in self._drives:
            return self._drives[agent_id]
        agent = self.agents[agent_id]
        # An agent's own randomness is seeded from its id, not drawn from the model's one
        # stream. Otherwise the draws an agent receives depend on how many agents were
        # scored before it, so the same pair scored in a different order gives a different
        # departure from additivity, and a departure of a few tenths of a point is exactly
        # the size this model is asked to resolve.
        rng = self._agent_rng(agent_id)
        half_lives = self._sample_half_lives(agent, rng)
        presence = self._sample_link_presence(agent, rng)
        drive = np.zeros((self.draws, self.network.size))
        engagement: dict[str, float] = {}
        signals: dict[str, npt.NDArray[np.float64]] = {}
        taus: list[float] = []
        for draw in range(self.draws):
            regimen = Regimen(
                doses_per_day=agent.doses_per_day,
                half_life_h=float(half_lives[draw]),
                absorption_half_life_h=agent.absorption_half_life_h,
                bioavailability=float(
                    np.clip(agent.bioavailability * exposure_multiplier, 1e-3, 1.0)
                ),
            )
            spectrum = exposure_spectrum(regimen)
            for number, link in enumerate(agent.targets):
                position = self.network.index.get(link.node)
                if position is None:
                    continue
                tau = float(self.network.response_tau_days[position])
                signal = node_effect_signal(spectrum, tau, samples=self.samples_per_period)
                factor = engagement_factor(signal)
                bonus = 1.0
                if exposure_multiplier > 1.0:
                    # A rescued agent engages its target more fully, but the knowledge base
                    # cannot say how much, so the rise is capped well below the reported
                    # exposure ratio.
                    bonus = min(1.4, 1.0 + 0.25 * np.log(exposure_multiplier))
                drive[draw, position] += link.sign * presence[number][draw] * factor * bonus
                if draw == 0:
                    engagement[link.node] = factor
                    signals[link.node] = signal
                    taus.append(tau)
        for node, value in self.microbial.synbiotic_drive(agent).items():
            position = self.network.index.get(node)
            if position is not None:
                drive[:, position] += value
                if node not in engagement:
                    engagement[node] = 1.0
                    taus.append(float(self.network.response_tau_days[position]))
        record = AgentDrive(agent_id, drive, engagement, tuple(taus), signals)
        if exposure_multiplier == 1.0:
            self._drives[agent_id] = record
        return record

    def _agent_rng(self, agent_id: str) -> np.random.Generator | None:
        """Return one agent's generator, the same whatever order the agents are scored in."""
        if self.seed is None:
            return None
        digest = sha256(agent_id.encode("utf-8")).digest()[:8]
        return np.random.default_rng([self.seed, int.from_bytes(digest, "big")])

    def _sample_link_presence(
        self, agent: AgentRecord, rng: np.random.Generator | None
    ) -> list[npt.NDArray[np.float64]]:
        """Per-draw strength of each annotated action, zero where the draw rejects it.

        An annotation confidence is the chance that the agent really has that action in a
        dog at a practical oral dose, so a draw either keeps the action, at a strength
        between 0.5 and 1, or drops it.
        """
        values: list[npt.NDArray[np.float64]] = []
        for link in agent.targets:
            if rng is None:
                values.append(np.full(self.draws, link.confidence))
                continue
            present = rng.random(self.draws) < link.confidence
            strength = rng.uniform(0.5, 1.0, size=self.draws)
            values.append(present * strength)
        return values

    def _sample_half_lives(
        self, agent: AgentRecord, rng: np.random.Generator | None
    ) -> npt.NDArray[np.float64]:
        if rng is None:
            return np.full(self.draws, agent.half_life_h)
        sigma = np.log(max(agent.half_life_gsd, 1.01))
        drawn: npt.NDArray[np.float64] = agent.half_life_h * np.exp(
            rng.normal(0.0, sigma, size=self.draws)
        )
        return drawn

    def benefit_of(self, agent_id: str) -> npt.NDArray[np.float64]:
        """Benefit of one agent alone, cached per agent."""
        if agent_id not in self._benefit:
            state = self.network.simulate(
                self.sampled,
                self.drive_for(agent_id).drive,
                gain=self.gain,
                response=self.response,
                hill_exponent=self.hill_exponent,
            )
            self._benefit[agent_id] = self.network.benefit(self.sampled, state)
        return self._benefit[agent_id]

    # ----- layer 2: the pair ----------------------------------------------------------
    def predict(self, first_id: str, second_id: str) -> PairPrediction:
        """Predict the departure from additivity for one pair."""
        first = self.agents[first_id]
        second = self.agents[second_id]
        micro = self.microbial.interaction(first, second)
        first_drive = self.drive_for(first_id, micro.exposure_multiplier_first)
        second_drive = self.drive_for(second_id, micro.exposure_multiplier_second)
        gate_strength, gated, timing_sensitivity = self._gate_coengagement(first_id, second_id)
        combined_network = SampledNetwork(
            weights=self.sampled.weights,
            gate_strength=gate_strength,
            polarity=self.sampled.polarity,
            node_ids=self.sampled.node_ids,
        )
        together = self.network.benefit(
            combined_network,
            self.network.simulate(
                combined_network,
                first_drive.drive + second_drive.drive,
                gain=self.gain,
                response=self.response,
                hill_exponent=self.hill_exponent,
            ),
        )
        alone_first = (
            self.benefit_of(first_id)
            if micro.exposure_multiplier_first == 1.0
            else (
                self.network.benefit(
                    self.sampled,
                    self.network.simulate(
                        self.sampled,
                        first_drive.drive,
                        gain=self.gain,
                        response=self.response,
                        hill_exponent=self.hill_exponent,
                    ),
                )
            )
        )
        alone_second = (
            self.benefit_of(second_id)
            if micro.exposure_multiplier_second == 1.0
            else (
                self.network.benefit(
                    self.sampled,
                    self.network.simulate(
                        self.sampled,
                        second_drive.drive,
                        gain=self.gain,
                        response=self.response,
                        hill_exponent=self.hill_exponent,
                    ),
                )
            )
        )
        if micro.exposure_multiplier_first != 1.0 or micro.exposure_multiplier_second != 1.0:
            # Credit for a first-pass rescue belongs to the pair, so each agent alone is
            # scored at its own unmodified exposure.
            alone_first = self.benefit_of(first_id)
            alone_second = self.benefit_of(second_id)
        departure = together - alone_first - alone_second
        scale = np.maximum(np.abs(alone_first) + np.abs(alone_second), 1e-6)
        ratio = departure / scale

        first_nodes = {link.node for link in first.targets}
        second_nodes = {link.node for link in second.targets}
        shared = tuple(sorted(first_nodes & second_nodes))
        hallmarks = {
            self.network.hallmark[self.network.index[node]]
            for node in (first_nodes | second_nodes)
            if node in self.network.index
        }
        evidence = float(np.sqrt(first.evidence_weight * second.evidence_weight))
        separation = timescale_separation(list(first_drive.taus), list(second_drive.taus))
        already = (
            second_id in first.components
            or first_id in second.components
            or bool(set(first.components) & set(second.components))
        )
        median_ratio = float(np.median(ratio))
        interaction_type = _classify(median_ratio, shared, gated, micro)
        return PairPrediction(
            first_id=first_id,
            second_id=second_id,
            first_name=first.name,
            second_name=second.name,
            departure_median=float(np.median(departure)),
            departure_low=float(np.quantile(departure, 0.1)),
            departure_high=float(np.quantile(departure, 0.9)),
            ratio_median=median_ratio,
            probability_synergy=float((departure > 0).mean()),
            benefit_first=float(np.median(alone_first)),
            benefit_second=float(np.median(alone_second)),
            benefit_together=float(np.median(together)),
            shared_nodes=shared,
            gated_nodes=gated,
            hallmarks_covered=len(hallmarks),
            timescale_separation=separation,
            timing_sensitivity=timing_sensitivity,
            microbial_class=micro.interaction_class,
            microbial_note=micro.note,
            evidence_weight=evidence,
            already_combined=already,
            interaction_type=interaction_type,
            rationale=_rationale(first, second, shared, gated, micro, median_ratio),
        )

    def _gate_coengagement(
        self, first_id: str, second_id: str
    ) -> tuple[npt.NDArray[np.float64], tuple[str, ...], float]:
        """Scale each substrate gate by how much the two agents co-engage its parents.

        A gate only pays off while both substrates are present at once. For a node whose
        response time constant is long against the dosing interval the two agents are
        always co-engaged and the scaling is 1, which is the model's answer to whether the
        time of day of each dose matters: for slow nodes it does not.
        """
        first = self.agents[first_id]
        second = self.agents[second_id]
        first_nodes = self.network.reachable({link.node for link in first.targets})
        second_nodes = self.network.reachable({link.node for link in second.targets})
        gate_strength = self.sampled.gate_strength.copy()
        engaged: list[str] = []
        worst_gap = 0.0
        for position, parents in self.network.gate_parents.items():
            parent_names = [self.network.node_ids[parent] for parent in parents]
            if not (
                any(name in first_nodes for name in parent_names)
                and any(name in second_nodes for name in parent_names)
            ):
                continue
            if set(parent_names) & first_nodes == set(parent_names) & second_nodes:
                continue  # both agents drive the same parent: no gate to open
            engaged.append(self.network.node_ids[position])
            tau = float(self.network.response_tau_days[position])
            first_signal = self._signal(first, tau)
            second_signal = self._signal(second, tau)
            aligned = temporal_overlap(first_signal, second_signal)
            offset = temporal_overlap(
                first_signal, second_signal, phase_shift=self.samples_per_period // 2
            )
            worst_gap = max(worst_gap, aligned - offset)
            gate_strength[:, position] = gate_strength[:, position] * aligned
        return gate_strength, tuple(engaged), worst_gap

    def _signal(self, agent: AgentRecord, tau_days: float) -> npt.NDArray[np.float64]:
        regimen = Regimen(
            doses_per_day=agent.doses_per_day,
            half_life_h=agent.half_life_h,
            absorption_half_life_h=agent.absorption_half_life_h,
            bioavailability=agent.bioavailability,
        )
        return node_effect_signal(
            exposure_spectrum(regimen), tau_days, samples=self.samples_per_period
        )

    def rank(
        self, agent_ids: list[str] | None = None, include_blends: bool = False
    ) -> list[PairPrediction]:
        """Score every usable pair, best departure first."""
        if agent_ids is None:
            agent_ids = [
                agent_id
                for agent_id, agent in sorted(self.agents.items())
                if agent.usable and (include_blends or not agent.is_blend)
            ]
        predictions = [self.predict(a, b) for a, b in combinations(agent_ids, 2)]
        predictions.sort(key=lambda prediction: prediction.ratio_median, reverse=True)
        return predictions


def _classify(
    ratio: float,
    shared: tuple[str, ...],
    gated: tuple[str, ...],
    micro: MicrobialInteraction,
) -> str:
    if micro.interaction_class == "first_pass_rescue":
        return "exposure rescue"
    if micro.interaction_class == "antimicrobial_conflict":
        return "microbial conflict"
    if micro.interaction_class in {"synbiotic", "converter_supply"}:
        return "microbial complementarity"
    if micro.interaction_class == "precursor_redundancy":
        return "redundant: same metabolite"
    if ratio > 0.05 and gated:
        return "substrate complementarity"
    if ratio > 0.05:
        return "complementary pathways"
    if ratio < -0.05 and shared:
        return "redundant: shared target"
    if ratio < -0.05:
        return "saturating: shared downstream"
    return "additive"


def _rationale(
    first: AgentRecord,
    second: AgentRecord,
    shared: tuple[str, ...],
    gated: tuple[str, ...],
    micro: MicrobialInteraction,
    ratio: float,
) -> str:
    parts: list[str] = []
    if gated:
        parts.append(f"opens substrate gate at {', '.join(gated)}")
    if shared:
        parts.append(f"shares {', '.join(shared)}, which saturates")
    if micro.note:
        parts.append(micro.note)
    if not parts:
        direction = "above" if ratio > 0 else "below"
        parts.append(f"no shared node; joint effect {direction} the sum through the graph")
    return "; ".join(parts)
