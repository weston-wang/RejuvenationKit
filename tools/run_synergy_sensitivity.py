#!/usr/bin/env python3
"""Re-run the pair sweep under structural alternatives, to test whether the null survives.

The model's answer is that combinations are almost never worth more than their parts. That
answer could be a property of three modelling choices rather than of the biology: a concave
node response, a single lifespan node fed by a weighted sum, and harm that does not depend
on what else is taken. This script turns each choice over and counts again.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.alternatives import (
    HALLMARK_MORTALITY_SHARES,
    CompetingHazards,
    relieved_organ_risks,
)
from rejuvenatekit.synergy.lifespan import (
    LifespanScale,
    lifespan_scores,
    load_anchors,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.stack import StackScorer
from rejuvenatekit.synergy.toxicity import ORGAN_SEVERITY, load_toxicity

CALIBRATED_GAIN = 0.48281250000000003


def summarise(departures: list[float], beats: list[float], label: str) -> dict[str, object]:
    """Count how often a sweep found a pair worth more than its parts."""
    return {
        "structure": label,
        "pairs": len(departures),
        "pairs_more_than_additive": sum(1 for value in beats if value > 0.5),
        "largest_departure": round(max(departures), 3) if departures else 0.0,
        "median_departure": round(float(np.median(departures)), 3) if departures else 0.0,
        "highest_probability_of_beating_additive": round(max(beats), 3) if beats else 0.0,
    }


def main() -> None:
    """Run every structural variant and report the counts side by side."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--hill-exponent", type=float, default=2.0)
    args = parser.parse_args()

    agents = strip_direct_lifespan_edges(
        load_agents(args.catalog / "entries.json", args.catalog / "data")
    )
    findings: list[dict[str, object]] = []

    def pairs_of(model: SynergyModel, count: int) -> list[tuple[str, str]]:
        scale, _ = LifespanScale.fit_to_outcomes(model, load_anchors())
        ranked = sorted(
            model.agents,
            key=lambda agent_id: -float(np.mean(lifespan_scores(model, (agent_id,)))),
        )[:count]
        del scale
        return list(itertools.combinations(ranked, 2))

    # ---- 1 and 2: the node response, on the usual lifespan readout -------------------
    for response in ("tanh", "hill"):
        model = SynergyModel(
            agents,
            draws=args.draws,
            seed=args.seed,
            gain=CALIBRATED_GAIN,
            response=response,
            hill_exponent=args.hill_exponent,
        )
        scale, _ = LifespanScale.fit_to_outcomes(model, load_anchors())
        chosen = pairs_of(model, args.top)
        singles = {
            agent_id: scale.percent_per_unit * lifespan_scores(model, (agent_id,))
            for agent_id in {member for pair in chosen for member in pair}
        }
        departures, beats = [], []
        for first, second in chosen:
            together = scale.percent_per_unit * lifespan_scores(model, (first, second))
            apart = singles[first] + singles[second]
            departures.append(float((together - apart).mean()))
            beats.append(float(np.mean(together > apart)))
        label = (
            "concave tanh response"
            if response == "tanh"
            else (f"Hill response, cooperativity {args.hill_exponent:g}")
        )
        findings.append(summarise(departures, beats, label))
        print(json.dumps(findings[-1]), flush=True)

    # ---- 3: lifespan as competing hazards -------------------------------------------
    model = SynergyModel(agents, draws=args.draws, seed=args.seed, gain=CALIBRATED_GAIN)
    scorer = StackScorer(model)
    hazards = CompetingHazards(model.network, HALLMARK_MORTALITY_SHARES)
    polarity = model.sampled.polarity.mean(axis=0)
    chosen = pairs_of(model, args.top)
    singles_h = {
        agent_id: hazards.percent(scorer.states((agent_id,)), polarity)
        for agent_id in {member for pair in chosen for member in pair}
    }
    departures, beats = [], []
    for first, second in chosen:
        together = hazards.percent(scorer.states((first, second)), polarity)
        apart = singles_h[first] + singles_h[second]
        departures.append(float((together - apart).mean()))
        beats.append(float(np.mean(together > apart)))
    findings.append(summarise(departures, beats, "lifespan as competing hallmark hazards"))
    print(json.dumps(findings[-1]), flush=True)

    # ---- 4: harm cancellation, on net benefit ----------------------------------------
    toxicity = load_toxicity()
    scale, _ = LifespanScale.fit_to_outcomes(model, load_anchors())
    relief_nodes = ("GSH_POOL", "TIGHT_JUNCTION")
    index = {
        node: model.network.index[node] for node in relief_nodes if node in model.network.index
    }

    def harm(ids: tuple[str, ...]) -> float:
        """Severity-weighted organ harm of a regimen, with relief from its own members."""
        state = scorer.states(ids).mean(axis=0)
        relief = {node: float(state[position]) for node, position in index.items()}
        total = 0.0
        for member in ids:
            record = toxicity.get(member)
            if record is None or not record.measurable:
                continue
            others = {node: value if len(ids) > 1 else 0.0 for node, value in relief.items()}
            total += sum(relieved_organ_risks(record, others).values())
        return total

    def plain_harm(agent_id: str) -> float:
        record = toxicity.get(agent_id)
        if record is None or not record.measurable:
            return 0.0
        return sum(
            risk.probability * ORGAN_SEVERITY.get(organ, 0.5)
            for organ, risk in record.organ_risks().items()
        )

    net_departures, net_beats = [], []
    for first, second in chosen:
        together = float(
            np.mean(scale.percent_per_unit * lifespan_scores(model, (first, second)))
        ) - harm((first, second))
        apart = (
            float(np.mean(scale.percent_per_unit * lifespan_scores(model, (first,))))
            - plain_harm(first)
            + float(np.mean(scale.percent_per_unit * lifespan_scores(model, (second,))))
            - plain_harm(second)
        )
        net_departures.append(together - apart)
        net_beats.append(1.0 if together > apart else 0.0)
    findings.append(
        summarise(net_departures, net_beats, "net of harm, with one agent relieving another")
    )
    print(json.dumps(findings[-1]), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "synergy_sensitivity.json").write_text(
        json.dumps({"draws": args.draws, "top": args.top, "findings": findings}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
