"""Score a whole regimen, and search for the best one the mechanism graph can predict.

Pair scoring answers "does adding B to A help?". It cannot answer the question an owner
actually has, which is "what should the dog be on?". A stack is not the sum of its pairs:
saturation is shared across every agent that touches a node, and a substrate gate can take
a third input that neither of the first two supplied. Both effects only appear when the
whole set is driven at once.

This module drives an arbitrary set of agents through the same three layers as
:mod:`rejuvenatekit.synergy.scoring` and then searches the space of stacks. The search is
over predicted benefit, not over evidence grade, so it will propose combinations nobody has
tested; that is the point of it, and
:meth:`StackSearch.evidence_floor` is there for when it is not.

Scores are summarised by their expected value over the structural draws, not by their
median. With each edge kept at its own confidence, a mechanism that runs through a chain of
uncertain edges is intact in fewer than half the draws whenever the product of those
confidences is below 0.5, so its median is exactly zero and the agent reads as inert when
what the model actually says is "probably works through a path we are not sure of". The
mean is linear over draws and keeps that information; ``probability_positive`` is carried
beside it so an expected value built out of a few good draws cannot pass for a sure thing.

Nothing here is fitted to measured stack outcomes, because none exist. A predicted stack is
a hypothesis about mechanism, and the credible interval it carries is over the structure of
the graph rather than over any clinical effect.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import numpy.typing as npt

from rejuvenatekit.synergy.network import SampledNetwork, _response_function
from rejuvenatekit.synergy.pk import temporal_overlap
from rejuvenatekit.synergy.risk import RiskProfile, stack_harm
from rejuvenatekit.synergy.scoring import SynergyModel

__all__ = ["StackPrediction", "StackScorer", "StackSearch"]


@dataclass(frozen=True)
class StackPrediction:
    """What the model says about one set of agents given together."""

    agent_ids: tuple[str, ...]
    names: tuple[str, ...]
    benefit_mean: float
    benefit_median: float
    benefit_low: float
    benefit_high: float
    additive_median: float
    departure_median: float
    departure_low: float
    departure_high: float
    probability_beats_additive: float
    probability_beats_best_single: float
    best_single_id: str
    best_single_benefit: float
    gated_nodes: tuple[str, ...]
    saturated_nodes: tuple[str, ...]
    hallmarks_covered: int
    evidence_weight: float
    marginal_of_last: float = 0.0
    harm: float = 0.0
    harm_channels: tuple[tuple[str, float], ...] = ()
    net_mean: float = 0.0
    net_median: float = 0.0
    probability_positive: float = 0.0
    rationale: str = ""

    @property
    def size(self) -> int:
        """Number of agents in the stack."""
        return len(self.agent_ids)

    @property
    def efficiency(self) -> float:
        """Predicted benefit per agent, which is what a stack has to justify."""
        return self.benefit_mean / max(self.size, 1)


def _response_shape(
    response: str,
    exponent: float | npt.NDArray[np.float64],
    size: int,
    batch: int,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """Node response for a batched state array, shaped ``(draws, nodes, regimens)``.

    A per-node exponent is a vector over nodes, so it has to be given the batch axis before
    it can multiply a batched state.
    """
    if response == "hill" and isinstance(exponent, np.ndarray):
        return _response_function(response, exponent.reshape(1, size, 1), 0.5)
    return _response_function(response, exponent, 0.5)


class StackScorer:
    """Scores arbitrary sets of agents through an existing :class:`SynergyModel`."""

    def __init__(
        self,
        model: SynergyModel,
        risk: dict[str, RiskProfile] | None = None,
        harm_weight: float = 0.0,
    ) -> None:
        """Wrap a calibrated model, optionally with the harm layer subtracted.

        With ``risk`` and a ``harm_weight``, every regimen is scored net of the hazard its
        agents carry, which is the only form in which a regimen should be recommended.
        Without them the scorer behaves as before and reports benefit alone.
        """
        self.model = model
        self.risk = risk or {}
        self.harm_weight = harm_weight
        self._cache: dict[tuple[str, ...], npt.NDArray[np.float64]] = {}

    # ----- exposure and gates over a set ---------------------------------------------
    def _exposure_multipliers(self, agent_ids: tuple[str, ...]) -> dict[str, float]:
        """Largest first-pass rescue each agent receives from any other in the stack.

        Rescues are not stacked. Two inhibitors of the same route do not raise a partner's
        exposure twice, and the knowledge base cannot say what two different routes do
        together, so the strongest single rescue stands.
        """
        multipliers = dict.fromkeys(agent_ids, 1.0)
        for first_id, second_id in combinations(agent_ids, 2):
            micro = self.model.microbial.interaction(
                self.model.agents[first_id], self.model.agents[second_id]
            )
            multipliers[first_id] = max(multipliers[first_id], micro.exposure_multiplier_first)
            multipliers[second_id] = max(multipliers[second_id], micro.exposure_multiplier_second)
        return multipliers

    def _gate_strength(
        self, agent_ids: tuple[str, ...]
    ) -> tuple[npt.NDArray[np.float64], tuple[str, ...]]:
        """Scale each substrate gate by how well the stack covers its parents at once.

        A gate opens for a stack when its parents are driven by different agents, so the
        test is over the partition of parents across agents rather than over any one pair.
        Alignment is the worst pairwise temporal overlap among the contributing agents: a
        gate is only as co-engaged as its least overlapping pair.
        """
        gate_strength = self.model.sampled.gate_strength.copy()
        engaged: list[str] = []
        reach = {
            agent_id: self.model.network.reachable(
                {link.node for link in self.model.agents[agent_id].targets}
            )
            for agent_id in agent_ids
        }
        for position, parents in self.model.network.gate_parents.items():
            parent_names = [self.model.network.node_ids[parent] for parent in parents]
            covered: dict[str, set[str]] = {}
            for agent_id in agent_ids:
                hit = {name for name in parent_names if name in reach[agent_id]}
                if hit:
                    covered[agent_id] = hit
            if len(covered) < 2:
                continue
            if len({frozenset(hit) for hit in covered.values()}) < 2:
                continue  # every agent drives the same parent: no gate to open
            union: set[str] = set()
            for hit in covered.values():
                union |= hit
            if len(union) < len(parent_names):
                continue  # a parent nobody in the stack supplies keeps the gate shut
            engaged.append(self.model.network.node_ids[position])
            tau = float(self.model.network.response_tau_days[position])
            signals = {
                agent_id: self.model._signal(self.model.agents[agent_id], tau)
                for agent_id in covered
            }
            alignment = 1.0
            for first_id, second_id in combinations(sorted(covered), 2):
                alignment = min(alignment, temporal_overlap(signals[first_id], signals[second_id]))
            gate_strength[:, position] = gate_strength[:, position] * alignment
        return gate_strength, tuple(engaged)

    # ----- benefit of a set ------------------------------------------------------------
    def states(self, agent_ids: tuple[str, ...]) -> npt.NDArray[np.float64]:
        """Per-draw steady state of every node when the whole set is given at once.

        Scoring a particular node, rather than the weighted basket of outcomes, is what
        putting one outcome on its own scale needs; see
        :mod:`rejuvenatekit.synergy.lifespan`.
        """
        key = tuple(sorted(set(agent_ids)))
        multipliers = self._exposure_multipliers(key)
        drive: npt.NDArray[np.float64] = np.zeros((self.model.draws, self.model.network.size))
        for agent_id in key:
            drive = drive + self.model.drive_for(agent_id, multipliers[agent_id]).drive
        gate_strength, _ = self._gate_strength(key)
        network = SampledNetwork(
            weights=self.model.sampled.weights,
            gate_strength=gate_strength,
            polarity=self.model.sampled.polarity,
            node_ids=self.model.sampled.node_ids,
        )
        return self.model.network.simulate(
            network,
            drive,
            gain=self.model.gain,
            response=self.model.response,
            hill_exponent=self.model.hill_exponent,
        )

    def states_many(self, regimens: Sequence[tuple[str, ...]]) -> npt.NDArray[np.float64]:
        """States for several regimens at once, shaped ``(regimens, draws, nodes)``.

        One regimen at a time spends its whole budget rebuilding the same influence matrix
        against one state vector, which numpy does as a broadcast and a sum rather than as
        a matrix product. Every regimen shares the sampled network, so the relaxation for a
        batch is one batched matrix multiply per iteration with the states as its columns.
        That is what makes a sweep of every pair in the catalog affordable instead of a
        choice about which pairs are worth looking at. A test holds that it agrees with
        :meth:`states` exactly.
        """
        if not regimens:
            return np.zeros((0, self.model.draws, self.model.network.size))
        network = self.model.network
        draws = self.model.draws
        size = network.size
        batch = len(regimens)
        drives = np.zeros((draws, size, batch))
        gates = np.zeros((draws, size, batch))
        for position, agent_ids in enumerate(regimens):
            key = tuple(sorted(set(agent_ids)))
            multipliers = self._exposure_multipliers(key)
            for agent_id in key:
                drives[:, :, position] += self.model.drive_for(
                    agent_id, multipliers[agent_id]
                ).drive
            gates[:, :, position] = self._gate_strength(key)[0]

        weights = self.model.sampled.weights
        shape = _response_shape(self.model.response, self.model.hill_exponent, size, batch)
        state: npt.NDArray[np.float64] = np.zeros((draws, size, batch))
        damping = 0.3
        for _ in range(60):
            total = weights @ state
            for node_position, parents in network.gate_parents.items():
                columns = list(parents)
                parent_contribution = (
                    weights[:, node_position, columns][:, :, None] * state[:, columns, :]
                )
                positive = np.clip(parent_contribution, 0.0, None)
                negative = np.clip(parent_contribution, None, 0.0).sum(axis=1)
                balanced = positive.sum(axis=1)
                limiting = positive.min(axis=1) * len(columns)
                alpha = gates[:, node_position, :]
                gated = (1.0 - alpha) * balanced + alpha * limiting
                others = total[:, node_position, :] - parent_contribution.sum(axis=1)
                total[:, node_position, :] = others + gated + negative
            target = shape(self.model.gain * (drives + total))
            state = (1.0 - damping) * state + damping * target
        out: npt.NDArray[np.float64] = np.transpose(state, (2, 0, 1))
        return out

    def benefit(self, agent_ids: tuple[str, ...]) -> npt.NDArray[np.float64]:
        """Per-draw benefit of giving every agent in ``agent_ids`` together.

        A regimen is a set, so a repeated agent is collapsed: one agent listed twice is
        one agent, not a double dose.
        """
        key = tuple(sorted(set(agent_ids)))
        if key in self._cache:
            return self._cache[key]
        state = self.states(key)
        network = SampledNetwork(
            weights=self.model.sampled.weights,
            gate_strength=self.model.sampled.gate_strength,
            polarity=self.model.sampled.polarity,
            node_ids=self.model.sampled.node_ids,
        )
        scored = self.model.network.benefit(network, state)
        self._cache[key] = scored
        return scored

    def harm_of(self, agent_ids: tuple[str, ...]) -> tuple[float, dict[str, float]]:
        """Weighted harm of a regimen and the channels it falls on."""
        if not self.risk or not self.harm_weight:
            return 0.0, {}
        key = tuple(sorted(set(agent_ids)))
        total, channels = stack_harm(key, self.risk, self._exposure_multipliers(key))
        return self.harm_weight * total, {
            channel: self.harm_weight * value for channel, value in channels.items()
        }

    def net(self, agent_ids: tuple[str, ...]) -> npt.NDArray[np.float64]:
        """Per-draw benefit of a regimen with its harm subtracted.

        Harm is a point estimate, not a draw: the safety text supports an ordering of
        hazards and not a distribution over them, so the interval on a net score is still
        only the interval on its benefit.
        """
        harm, _ = self.harm_of(agent_ids)
        return self.benefit(agent_ids) - harm

    def expected_net(self, agent_ids: tuple[str, ...]) -> float:
        """Report the expected net score over the draws, which is what the search ranks on."""
        return float(np.mean(self.net(agent_ids)))

    def predict(self, agent_ids: tuple[str, ...]) -> StackPrediction:
        """Predict benefit, departure from additivity and attribution for one stack."""
        key = tuple(sorted(set(agent_ids)))
        together = self.benefit(key)
        singles = {agent_id: self.model.benefit_of(agent_id) for agent_id in key}
        additive = np.sum(np.stack([singles[agent_id] for agent_id in key]), axis=0)
        departure = together - additive
        best_single_id = max(key, key=lambda agent_id: float(np.mean(singles[agent_id])))
        best_single = singles[best_single_id]
        _, gated = self._gate_strength(key)
        node_counts: dict[str, int] = {}
        hallmarks: set[str] = set()
        for agent_id in key:
            for link in self.model.agents[agent_id].targets:
                node_counts[link.node] = node_counts.get(link.node, 0) + 1
                position = self.model.network.index.get(link.node)
                if position is not None:
                    hallmarks.add(self.model.network.hallmark[position])
        saturated = tuple(sorted(node for node, count in node_counts.items() if count > 1))
        evidence = float(
            np.exp(np.mean([np.log(max(self.model.agents[a].evidence_weight, 1e-3)) for a in key]))
        )
        harm, harm_channels = self.harm_of(key)
        marginal = 0.0
        if len(key) > 1 and len(agent_ids) == len(key):
            last = agent_ids[-1]
            rest = tuple(a for a in agent_ids if a != last)
            marginal = float(np.mean(together - self.benefit(rest)))
        return StackPrediction(
            agent_ids=key,
            names=tuple(self.model.agents[agent_id].name for agent_id in key),
            benefit_mean=float(np.mean(together)),
            benefit_median=float(np.median(together)),
            benefit_low=float(np.quantile(together, 0.1)),
            benefit_high=float(np.quantile(together, 0.9)),
            additive_median=float(np.median(additive)),
            departure_median=float(np.median(departure)),
            departure_low=float(np.quantile(departure, 0.1)),
            departure_high=float(np.quantile(departure, 0.9)),
            probability_beats_additive=float((departure > 0).mean()),
            probability_beats_best_single=float((together > best_single).mean()),
            best_single_id=best_single_id,
            best_single_benefit=float(np.mean(best_single)),
            gated_nodes=gated,
            saturated_nodes=saturated,
            hallmarks_covered=len(hallmarks),
            evidence_weight=evidence,
            marginal_of_last=marginal,
            harm=harm,
            harm_channels=tuple(
                sorted(harm_channels.items(), key=lambda item: item[1], reverse=True)
            ),
            net_mean=float(np.mean(together)) - harm,
            net_median=float(np.median(together)) - harm,
            probability_positive=float((together - harm > 0).mean()),
            rationale=_stack_rationale(gated, saturated, float(np.mean(departure))),
        )


def _stack_rationale(gated: tuple[str, ...], saturated: tuple[str, ...], departure: float) -> str:
    """One line saying why the stack departs from the sum of its parts."""
    parts: list[str] = []
    if gated:
        parts.append("opens " + ", ".join(gated))
    if saturated:
        parts.append("shares " + ", ".join(saturated[:3]))
    if not parts:
        parts.append("no shared or gated node")
    direction = "above" if departure > 0 else "below" if departure < 0 else "at"
    return f"{direction} additive; " + "; ".join(parts)


@dataclass
class StackSearch:
    """Beam search over stacks, scored by expected net benefit rather than by evidence."""

    scorer: StackScorer
    beam_width: int = 24
    candidates: tuple[str, ...] = ()
    blocked: frozenset[str] = field(default_factory=frozenset)

    def usable_agents(
        self, include_blends: bool = False, include_prescription: bool = False
    ) -> tuple[str, ...]:
        """Catalog entries the search may draw on.

        Blends are excluded by default because a blend and its components would be counted
        twice. Prescription-only entries are excluded by default because a stack that
        needs a prescription is not a stack an owner can assemble.
        """
        chosen: list[str] = []
        for agent_id, agent in sorted(self.scorer.model.agents.items()):
            if not agent.usable or agent_id in self.blocked:
                continue
            if agent.is_blend and not include_blends:
                continue
            if not include_prescription and agent.call.startswith("7 "):
                continue
            chosen.append(agent_id)
        return tuple(chosen)

    def evidence_floor(self, grades: str = "ABC") -> frozenset[str]:
        """Agents whose catalog grade is not in ``grades``, for blocking them."""
        return frozenset(
            agent_id
            for agent_id, agent in self.scorer.model.agents.items()
            if agent.grade not in set(grades)
        )

    def search(
        self,
        max_size: int = 5,
        pool: tuple[str, ...] | None = None,
        min_marginal: float = 0.0,
    ) -> list[StackPrediction]:
        """Grow stacks one agent at a time, keeping the best ``beam_width`` at each size.

        The score searched on is the net one: benefit with the harm layer subtracted where
        the scorer has it. A candidate is only extended when the new agent's marginal
        contribution clears ``min_marginal``, so the search stops adding agents that buy
        nothing, and with harm on it stops adding agents whose hazard outweighs what they
        buy. Returns the best stack found at each size, smallest first.
        """
        pool = pool or self.candidates or self.usable_agents()
        beam: list[tuple[str, ...]] = [(agent_id,) for agent_id in pool]
        scored = {stack: self.scorer.expected_net(stack) for stack in beam}
        beam.sort(key=lambda stack: scored[stack], reverse=True)
        beam = beam[: self.beam_width]
        best_by_size: list[StackPrediction] = [self.scorer.predict(beam[0])]
        for _ in range(max_size - 1):
            grown: dict[tuple[str, ...], float] = {}
            for stack in beam:
                base = self.scorer.net(stack)
                for agent_id in pool:
                    if agent_id in stack:
                        continue
                    candidate = tuple(sorted((*stack, agent_id)))
                    if candidate in grown:
                        continue
                    gain = float(np.mean(self.scorer.net(candidate) - base))
                    if gain <= min_marginal:
                        continue
                    grown[candidate] = self.scorer.expected_net(candidate)
            if not grown:
                break
            beam = sorted(grown, key=lambda stack: grown[stack], reverse=True)[: self.beam_width]
            best_by_size.append(self.scorer.predict(beam[0]))
        return best_by_size

    def marginal_table(self, stack: tuple[str, ...]) -> list[tuple[str, float]]:
        """Report what each agent in ``stack`` adds that the rest of the stack does not.

        Leave-one-out, which is the question worth asking of a regimen somebody is already
        paying for: drop each agent in turn and see what the prediction loses.
        """
        full = self.scorer.expected_net(stack)
        rows: list[tuple[str, float]] = []
        for agent_id in stack:
            rest = tuple(other for other in stack if other != agent_id)
            without = self.scorer.expected_net(rest) if rest else 0.0
            rows.append((agent_id, full - without))
        rows.sort(key=lambda row: row[1], reverse=True)
        return rows
