"""Mechanism network: a saturating, signed influence network over aging nodes.

The genomics layer of this model is a graph, not a regression. Each agent delivers a drive
to the nodes it is annotated against; the drive propagates along signed, confidence
weighted edges; every node saturates. Two features of the network generate departures from
additivity without any combination data being fitted:

* **Saturation.** Two agents pushing the same node in the same direction share one
  saturating response, so their joint effect is less than the sum. This is the usual reason
  a combination disappoints.
* **Substrate gates.** A few nodes need more than one input at once. Glutathione synthesis
  needs cysteine and glycine; mitochondrial electron flow needs respiratory chain capacity
  and an electron carrier. At such a node the drive is penalised for imbalance, so raising
  one input alone does little and raising both does much more than the sum of the parts.

Both behaviours are properties of the graph, so the model predicts interaction direction
for pairs that have never been tested together. It predicts direction and rough size, not a
clinical effect: node states are dimensionless deviations from an untreated baseline.

Every quantity is sampled. ``sample`` draws edge and annotation confidences from Beta
distributions and gate strengths from a uniform, so a prediction carries a credible interval
that reflects how little is known about the underlying biology in dogs.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

# Outcomes the benefit score is measured against, and their weights. Pain carries a
# negative weight because more pain is worse; every other node inherits its polarity from
# the paths that connect it to this basket.
OUTCOME_WEIGHTS: dict[str, float] = {
    "LIFESPAN": 1.0,
    "COGNITION": 0.5,
    "JOINT_PAIN": -0.5,
    "MUSCLE_MASS": 0.3,
}

# node -> (parents that must rise together, default gate strength)
SUBSTRATE_GATES: dict[str, tuple[tuple[str, ...], float]] = {
    # Glutathione synthesis is limited by its two amino-acid substrates. NRF2 raises the
    # synthetic enzymes but is not required for basal synthesis, so it is an ordinary
    # additive input rather than a gate parent.
    "GSH_POOL": (("CYSTEINE_POOL", "GLYCINE_POOL"), 0.6),
    "ETC_COMPLEX_I": (("MITOBIOGENESIS", "ETC_ELECTRON_CARRIER"), 0.5),
    "BRAIN_ENERGY": (("KETONE_BHB", "ETC_COMPLEX_I"), 0.4),
    "MUSCLE_MASS": (("MUSCLE_PROTEIN_SYNTHESIS", "CREATINE_PHOSPHATE"), 0.3),
    "RESOLVINS": (("MEMBRANE_PUFA",), 0.0),
}

__all__ = [
    "OUTCOME_WEIGHTS",
    "SUBSTRATE_GATES",
    "MechanismNetwork",
    "SampledNetwork",
    "load_node_response",
]


def _beta_draw(
    mean: npt.NDArray[np.float64], concentration: float, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Beta draws with the given mean and concentration, safe at the 0 and 1 edges."""
    clipped = np.clip(mean, 1e-3, 1.0 - 1e-3)
    alpha = concentration * clipped
    beta = concentration * (1.0 - clipped)
    return rng.beta(alpha, beta)


def load_node_response(path: Path | None = None) -> dict[str, object]:
    """Load the per-node response shapes shipped with the package."""
    payload: dict[str, object] = json.loads(
        (path or KNOWLEDGE_DIR / "node_response.json").read_text(encoding="utf-8")
    )
    return payload


def _response_function(
    response: str,
    exponent: float | npt.NDArray[np.float64],
    half: float,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
    """Return the node response by name: a concave tanh, or a cooperative Hill curve.

    ``exponent`` may be a vector, one cooperativity per node, which is how the evidence is
    actually shaped: AMPK has a measured Hill coefficient of 2.5, most metabolite pools
    have no reason to be anything but hyperbolic, and a single global exponent would impose
    one or the other on everything.
    """
    if response == "tanh":
        return np.tanh
    if response != "hill":
        raise ValueError(f"unknown node response {response!r}")
    power = np.asarray(exponent, dtype=float)

    def hill(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        magnitude = np.abs(x) ** power
        shaped: npt.NDArray[np.float64] = np.sign(x) * magnitude / (half**power + magnitude)
        return shaped

    return hill


@dataclass(frozen=True)
class SampledNetwork:
    """One or more sampled copies of the mechanism network.

    ``weights`` has shape ``(draws, nodes, nodes)`` and ``weights[d, i, j]`` is the signed
    influence of node ``j`` on node ``i`` in draw ``d``.
    """

    weights: npt.NDArray[np.float64]
    gate_strength: npt.NDArray[np.float64]
    polarity: npt.NDArray[np.float64]
    node_ids: tuple[str, ...]

    @property
    def draws(self) -> int:
        """Number of sampled copies held in this object."""
        return int(self.weights.shape[0])


@dataclass(frozen=True)
class MechanismNetwork:
    """The signed mechanism graph with saturating node responses."""

    node_ids: tuple[str, ...]
    index: dict[str, int]
    signs: npt.NDArray[np.float64]
    confidence: npt.NDArray[np.float64]
    response_tau_days: npt.NDArray[np.float64]
    hallmark: tuple[str, ...]
    gate_parents: dict[int, tuple[int, ...]]
    gate_default: dict[int, float]

    def hill_exponents(self, path: Path | None = None) -> npt.NDArray[np.float64]:
        """Cooperativity per node, from the evidence file, defaulting to hyperbolic."""
        payload = load_node_response(path)
        default = float(payload.get("default_hill", 1.0))  # type: ignore[arg-type]
        entries: dict[str, dict[str, object]] = payload.get("nodes", {})  # type: ignore[assignment]
        exponents = np.full(self.size, default, dtype=float)
        for node_id, entry in entries.items():
            if node_id in self.index:
                exponents[self.index[node_id]] = float(entry["hill"])  # type: ignore[arg-type]
        return exponents

    @classmethod
    def load(cls, path: Path | None = None) -> MechanismNetwork:
        """Load the mechanism graph shipped with the package."""
        payload = json.loads(
            (path or KNOWLEDGE_DIR / "mechanism_graph.json").read_text(encoding="utf-8")
        )
        node_ids = tuple(node["id"] for node in payload["nodes"])
        index = {node_id: position for position, node_id in enumerate(node_ids)}
        size = len(node_ids)
        signs = np.zeros((size, size))
        confidence = np.zeros((size, size))
        for edge in payload["edges"]:
            row = index[edge["target"]]
            column = index[edge["source"]]
            signs[row, column] = float(edge["sign"])
            confidence[row, column] = float(edge["confidence"])
        taus = np.array([float(node["response_tau_days"]) for node in payload["nodes"]])
        hallmark = tuple(node["hallmark"] for node in payload["nodes"])
        gate_parents: dict[int, tuple[int, ...]] = {}
        gate_default: dict[int, float] = {}
        for node_id, (parents, strength) in SUBSTRATE_GATES.items():
            if node_id not in index or strength <= 0:
                continue
            present = tuple(index[parent] for parent in parents if parent in index)
            if len(present) < 2:
                continue
            gate_parents[index[node_id]] = present
            gate_default[index[node_id]] = strength
        return cls(
            node_ids=node_ids,
            index=index,
            signs=signs,
            confidence=confidence,
            response_tau_days=taus,
            hallmark=hallmark,
            gate_parents=gate_parents,
            gate_default=gate_default,
        )

    @property
    def size(self) -> int:
        """Number of nodes in the graph."""
        return len(self.node_ids)

    def reachable(self, nodes: Iterable[str], depth: int = 2, floor: float = 0.2) -> set[str]:
        """Nodes influenced by ``nodes`` within ``depth`` hops above a confidence floor.

        Used to tell whether an agent drives a substrate gate's parent at one remove, for
        example an electron carrier reaching respiratory chain capacity.
        """
        frontier = [(node, 1.0, 0) for node in nodes if node in self.index]
        seen: set[str] = {node for node, _weight, _hops in frontier}
        while frontier:
            node, weight, hops = frontier.pop()
            if hops >= depth:
                continue
            column = self.index[node]
            for row in np.nonzero(self.confidence[:, column])[0]:
                next_weight = weight * float(self.confidence[row, column])
                if next_weight < floor:
                    continue
                target = self.node_ids[row]
                if target not in seen:
                    seen.add(target)
                    frontier.append((target, next_weight, hops + 1))
        return seen

    def sample(
        self,
        draws: int = 1,
        rng: np.random.Generator | None = None,
        propagation_depth: int = 5,
    ) -> SampledNetwork:
        """Draw ``draws`` copies of the network from the confidence priors.

        Confidence is read as the probability that the edge exists in a dog at all, so each
        draw keeps an edge with that probability and gives the kept edge a strength drawn
        uniformly from 0.5 to 1. Sampling existence rather than jittering a weight is what
        lets a prediction be uncertain about the structure of the mechanism and not only
        about its size, which matters here because the structure is the weaker claim.

        ``draws == 1`` with ``rng is None`` returns the point estimate: every edge present
        at its stated confidence, every gate at its stated strength.
        """
        if draws < 1:
            raise ValueError("draws must be at least 1")
        mask = self.confidence > 0
        if rng is None:
            sampled = np.repeat(self.confidence[None, :, :], draws, axis=0)
            gate_strength = np.repeat(
                np.array([[self.gate_default.get(i, 0.0) for i in range(self.size)]]),
                draws,
                axis=0,
            )
        else:
            sampled = np.zeros((draws, self.size, self.size))
            count = int(mask.sum())
            present = rng.random((draws, count)) < self.confidence[mask][None, :]
            strength = rng.uniform(0.5, 1.0, size=(draws, count))
            sampled[:, mask] = present * strength
            base = np.array([self.gate_default.get(i, 0.0) for i in range(self.size)])
            jitter = rng.uniform(0.6, 1.4, size=(draws, self.size))
            gate_strength = np.clip(base[None, :] * jitter, 0.0, 1.0)
        weights = sampled * self.signs[None, :, :]
        polarity = self._polarity(weights, propagation_depth)
        return SampledNetwork(
            weights=weights,
            gate_strength=gate_strength,
            polarity=polarity,
            node_ids=self.node_ids,
        )

    def _polarity(self, weights: npt.NDArray[np.float64], depth: int) -> npt.NDArray[np.float64]:
        """Signed sensitivity of the outcome basket to a unit rise at each node.

        Linearised at the untreated baseline, where ``d tanh(x)/dx = 1``, the sensitivity of
        node ``k`` to node ``i`` is the ``(k, i)`` entry of ``I + W + W^2 + ... + W^depth``.
        A node with no path to an outcome gets polarity 0 and cannot contribute to the
        benefit score, which is the intended behaviour: the graph is not asked to guess.
        """
        draws, size, _ = weights.shape
        accumulated = np.repeat(np.eye(size)[None, :, :], draws, axis=0)
        power = np.repeat(np.eye(size)[None, :, :], draws, axis=0)
        for _ in range(depth):
            power = power @ weights
            accumulated = accumulated + power
        basket = np.zeros(size)
        for node_id, weight in OUTCOME_WEIGHTS.items():
            if node_id in self.index:
                basket[self.index[node_id]] = weight
        sensitivity: npt.NDArray[np.float64] = np.einsum("k,dki->di", basket, accumulated)
        return sensitivity

    def simulate(
        self,
        network: SampledNetwork,
        drive: npt.NDArray[np.float64],
        iterations: int = 60,
        damping: float = 0.3,
        gain: float = 1.0,
        response: str = "tanh",
        hill_exponent: float | npt.NDArray[np.float64] = 2.0,
        hill_half: float = 0.5,
    ) -> npt.NDArray[np.float64]:
        """Relax the network to a steady state under an external ``drive``.

        ``drive`` broadcasts against ``(draws, nodes)``. The update is a damped fixed point
        of ``s = tanh(u + W s)`` with substrate gates applied to the parent contributions.
        Saturation keeps the iteration bounded; damping keeps the feedback loops
        (NF-kB and the senescence-associated secretory phenotype) from oscillating.

        ``gain`` scales the drive before saturation and so sets how far up the saturating
        curve a single agent sits. It is the one parameter of this model calibrated against
        measured combination data rather than taken from the knowledge base; see
        :func:`rejuvenatekit.synergy.evaluation.calibrate_gain`.

        ``response`` chooses the node response. ``"tanh"`` is concave everywhere above
        zero, so two inputs to one node are always sub-additive; ``"hill"`` is a signed Hill
        curve with cooperativity, convex below its half-saturation point, where two
        sub-threshold inputs can be worth more than their sum. The second is here so that
        the model's answer about synergy can be shown not to be an artefact of the first.
        """
        drive = np.broadcast_to(drive, (network.draws, self.size)).astype(float)
        shape = _response_function(response, hill_exponent, hill_half)
        state = np.zeros_like(drive)
        has_gate = bool(self.gate_parents)
        for _ in range(iterations):
            contribution = network.weights * state[:, None, :]
            total = contribution.sum(axis=2)
            if has_gate:
                for node_position, parents in self.gate_parents.items():
                    parent_contribution = contribution[:, node_position, list(parents)]
                    positive = np.clip(parent_contribution, 0.0, None)
                    negative = np.clip(parent_contribution, None, 0.0).sum(axis=1)
                    balanced = positive.sum(axis=1)
                    limiting = positive.min(axis=1) * len(parents)
                    alpha = network.gate_strength[:, node_position]
                    gated = (1.0 - alpha) * balanced + alpha * limiting
                    others = total[:, node_position] - parent_contribution.sum(axis=1)
                    total[:, node_position] = others + gated + negative
            target = shape(gain * (drive + total))
            state = (1.0 - damping) * state + damping * target
        return state

    def benefit(
        self, network: SampledNetwork, state: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Benefit score of a steady state.

        Only the outcome nodes are scored, weighted by :data:`OUTCOME_WEIGHTS`. The
        simulation has already carried every upstream effect into them, so scoring
        intermediate nodes as well would count the same mechanism twice. Node polarity is
        for attribution, not for scoring.
        """
        del network  # the weights are already reflected in ``state``
        basket = np.zeros(self.size)
        for node_id, weight in OUTCOME_WEIGHTS.items():
            if node_id in self.index:
                basket[self.index[node_id]] = weight
        scored: npt.NDArray[np.float64] = state @ basket
        return scored
