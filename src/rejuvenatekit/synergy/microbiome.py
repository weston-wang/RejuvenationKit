"""Microbiology layer: substrates, converter taxa, and first-pass metabolism.

Three interaction classes live here, and none of them is visible in the host mechanism
graph alone:

* **Synbiotic.** One agent is a fermentable substrate and the other supplies, or expands,
  a taxon that ferments it.
* **Converter dependency.** Some agents are inactive until gut bacteria transform them.
  Ellagitannins are useless without a urolithin producer, glucosinolates without a
  myrosinase-like activity. A pairing that supplies the missing converter is synergistic;
  a pairing of a precursor with the finished metabolite is redundant.
* **First-pass interference.** Agents that inhibit glucuronidation, sulfation,
  P-glycoprotein or canine CYP3A raise a partner's systemic exposure. This is the
  mechanism behind the only supplement combination in common use with a large, replicated
  interaction, piperine and curcumin, and it is also a route to toxicity.

Canine microbiome data are thin. Every taxon carries a prevalence prior, and the dog
evidence field in the knowledge file says plainly where the edge was carried over from
mouse or human work.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rejuvenatekit.synergy.catalog import AgentRecord

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

# Which pharmacokinetic classes an inhibitor of each route can actually rescue.
ADME_SENSITIVITY: dict[str, frozenset[str]] = {
    "UGT_GLUCURONIDATION": frozenset({"polyphenol"}),
    "SULT": frozenset({"polyphenol"}),
    "ABCB1_PGP": frozenset({"polyphenol", "drug"}),
    "CYP3A_CANINE": frozenset({"drug", "polyphenol"}),
    "GI_LIPID_ABSORPTION": frozenset({"lipophilic_vitamin", "fatty_acid"}),
}

__all__ = ["MicrobialInteraction", "MicrobialLayer"]


@dataclass(frozen=True)
class MicrobialInteraction:
    """What the microbial layer says about one ordered pair."""

    interaction_class: str
    exposure_multiplier_first: float
    exposure_multiplier_second: float
    confidence: float
    note: str

    @property
    def is_null(self) -> bool:
        """Whether the microbial layer found nothing for this pair."""
        return self.interaction_class == "none"


_NULL = MicrobialInteraction("none", 1.0, 1.0, 0.0, "")


@dataclass(frozen=True)
class MicrobialLayer:
    """The microbial knowledge graph and the pair classes it can recognise."""

    taxa: dict[str, dict[str, Any]]
    substrate_to_taxa: dict[str, list[tuple[str, float]]]
    taxon_to_host: dict[str, list[tuple[str, int, float]]]
    agent_substrates: dict[str, list[str]]
    modifiers: dict[str, dict[str, Any]]

    @classmethod
    def load(cls, path: Path | None = None) -> MicrobialLayer:
        """Load the microbial graph shipped with the package."""
        payload = json.loads(
            (path or KNOWLEDGE_DIR / "microbial_graph.json").read_text(encoding="utf-8")
        )
        substrate_to_taxa: dict[str, list[tuple[str, float]]] = {}
        for edge in payload["substrate_edges"]:
            substrate_to_taxa.setdefault(edge["substrate"], []).append(
                (edge["taxon"], float(edge["confidence"]))
            )
        taxon_to_host: dict[str, list[tuple[str, int, float]]] = {}
        for edge in payload["metabolite_edges"]:
            taxon_to_host.setdefault(edge["taxon"], []).append(
                (edge["host_node"], int(edge["sign"]), float(edge["confidence"]))
            )
        return cls(
            taxa={taxon["id"]: taxon for taxon in payload["taxa"]},
            substrate_to_taxa=substrate_to_taxa,
            taxon_to_host=taxon_to_host,
            agent_substrates={k: list(v) for k, v in payload["agent_substrate_map"].items()},
            modifiers=payload["bioavailability_modifiers"],
        )

    def _taxa_supplied(self, agent: AgentRecord) -> set[str]:
        info = agent.microbial or {}
        if info.get("role") in {"probiotic", "microbiome_shaper"}:
            return set(info.get("taxa") or ())
        return set()

    def _taxa_suppressed(self, agent: AgentRecord) -> set[str]:
        info = agent.microbial or {}
        if info.get("role") == "antimicrobial":
            return set(info.get("suppresses") or ())
        return set()

    def _taxa_required(self, agent: AgentRecord) -> set[str]:
        info = agent.microbial or {}
        if info.get("role") in {"microbially_activated", "microbial_metabolite"}:
            return set(info.get("taxa") or ())
        return set()

    def _substrates(self, agent: AgentRecord) -> set[str]:
        return set(self.agent_substrates.get(agent.agent_id, ()))

    def interaction(self, first: AgentRecord, second: AgentRecord) -> MicrobialInteraction:
        """Classify the microbial interaction between two agent records.

        The first matching class wins, in order: first-pass rescue, converter supply,
        synbiotic, antimicrobial conflict, precursor redundancy.
        """
        for giver, taker, forward in ((first, second, True), (second, first, False)):
            modifier = self.modifiers.get(giver.agent_id)
            if modifier is None:
                continue
            node = str(modifier["node"])
            if taker.pk_class in ADME_SENSITIVITY.get(node, frozenset()):
                factor = float(modifier["factor"])
                return MicrobialInteraction(
                    "first_pass_rescue",
                    1.0 if forward else factor,
                    factor if forward else 1.0,
                    float(modifier["confidence"]),
                    f"{giver.name} raises exposure of {taker.name} via {node}",
                )
        for giver, taker, forward in ((first, second, True), (second, first, False)):
            required = self._taxa_required(taker)
            supplied = self._taxa_supplied(giver)
            overlap = required & supplied
            if overlap:
                prevalence = min(
                    float(self.taxa.get(name, {}).get("prevalence_prior", 0.5)) for name in overlap
                )
                factor = 1.0 + 0.5 * (1.0 - prevalence)
                return MicrobialInteraction(
                    "converter_supply",
                    factor if forward else 1.0,
                    1.0 if forward else factor,
                    0.35,
                    f"{giver.name} supplies {', '.join(sorted(overlap))}, which {taker.name} needs",
                )
        for giver, taker, _ in ((first, second, True), (second, first, False)):
            feeders = {
                taxon
                for substrate in self._substrates(giver)
                for taxon, _confidence in self.substrate_to_taxa.get(substrate, ())
            }
            overlap = feeders & self._taxa_supplied(taker)
            if overlap:
                return MicrobialInteraction(
                    "synbiotic",
                    1.0,
                    1.0,
                    0.3,
                    f"{giver.name} feeds {', '.join(sorted(overlap))} supplied by {taker.name}",
                )
        for giver, taker, _ in ((first, second, True), (second, first, False)):
            suppressed = self._taxa_suppressed(giver)
            needed = self._taxa_required(taker) | self._taxa_supplied(taker)
            needed |= {
                taxon
                for substrate in self._substrates(taker)
                for taxon, _confidence in self.substrate_to_taxa.get(substrate, ())
            }
            overlap = suppressed & needed
            if overlap:
                return MicrobialInteraction(
                    "antimicrobial_conflict",
                    1.0,
                    1.0,
                    0.3,
                    f"{giver.name} suppresses {', '.join(sorted(overlap))}, "
                    f"which {taker.name} depends on",
                )
        for giver, taker, _ in ((first, second, True), (second, first, False)):
            info_taker = taker.microbial or {}
            if info_taker.get("role") != "microbial_metabolite":
                continue
            precursor = info_taker.get("precursor")
            if precursor and precursor in self._substrates(giver):
                return MicrobialInteraction(
                    "precursor_redundancy",
                    1.0,
                    1.0,
                    0.3,
                    f"{giver.name} supplies the precursor that {taker.name} already is",
                )
        return _NULL

    def synbiotic_drive(self, agent: AgentRecord) -> dict[str, float]:
        """Host-node drive an agent delivers through the taxa it feeds or supplies."""
        drive: dict[str, float] = {}
        contributions: list[tuple[str, float]] = []
        for substrate in self._substrates(agent):
            for taxon, confidence in self.substrate_to_taxa.get(substrate, ()):
                contributions.append((taxon, confidence))
        for taxon in self._taxa_supplied(agent):
            contributions.append((taxon, 0.5))
        for taxon, confidence in contributions:
            prevalence = float(self.taxa.get(taxon, {}).get("prevalence_prior", 0.5))
            for host_node, sign, host_confidence in self.taxon_to_host.get(taxon, ()):
                value = sign * confidence * host_confidence * prevalence
                drive[host_node] = drive.get(host_node, 0.0) + value
        return drive
