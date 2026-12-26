#!/usr/bin/env python3
"""Sweep the catalog for combinations whose joint effect departs from additivity.

Everything here is computed on the lifespan scale of :mod:`rejuvenatekit.synergy.lifespan`,
with the direct lifespan annotations stripped, so a combination's number means the same
thing as a single agent's: predicted change in median lifespan, as a percentage.

Three things are reported for every pair. The joint effect, the sum of the two agents
alone, and the probability that the joint effect beats that sum across structural draws.
The last is the one that matters: a pair can look good simply because one of its members is
good, and the question a combination asks is whether the two are worth more together.

The sweep is also run against the graph as it stood before the feedback loops were added,
because a saturating network without loops can only be additive or redundant, and that is a
property of the model rather than of the biology.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.lifespan import (
    LifespanScale,
    lifespan_scores,
    load_anchors,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.network import MechanismNetwork
from rejuvenatekit.synergy.toxicity import load_toxicity, regimen_risk

CALIBRATED_GAIN = 0.48281250000000003


def build(
    catalog: Path, draws: int, seed: int, graph: Path | None
) -> tuple[SynergyModel, LifespanScale]:
    """Build the model on a catalog with no direct lifespan edges, and fit the scale."""
    agents = strip_direct_lifespan_edges(load_agents(catalog / "entries.json", catalog / "data"))
    network = MechanismNetwork.load(graph) if graph else None
    model = SynergyModel(agents, network=network, draws=draws, seed=seed, gain=CALIBRATED_GAIN)
    scale, _ = LifespanScale.fit_to_outcomes(model, load_anchors())
    return model, scale


def sweep(
    model: SynergyModel, scale: LifespanScale, chosen: list[str]
) -> tuple[dict[str, np.ndarray], list[dict[str, object]]]:
    """Score every pair drawn from ``chosen`` against the sum of its members."""
    singles = {
        agent_id: scale.percent_per_unit * lifespan_scores(model, (agent_id,))
        for agent_id in chosen
    }
    rows: list[dict[str, object]] = []
    for first, second in itertools.combinations(chosen, 2):
        together = scale.percent_per_unit * lifespan_scores(model, (first, second))
        apart = singles[first] + singles[second]
        rows.append(
            {
                "first": first,
                "second": second,
                "first_alone": float(singles[first].mean()),
                "second_alone": float(singles[second].mean()),
                "apart": float(apart.mean()),
                "together": float(together.mean()),
                "departure": float((together - apart).mean()),
                "probability_beats_additive": float(np.mean(together > apart)),
                "probability_positive": float(np.mean(together > 0)),
            }
        )
    return singles, rows


def main() -> None:
    """Run the sweep and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--before-graph", type=Path, default=None)
    args = parser.parse_args()

    model, scale = build(args.catalog, args.draws, args.seed, None)
    names = {agent_id: agent.name for agent_id, agent in model.agents.items()}
    everything = {
        agent_id: float(np.mean(scale.percent_per_unit * lifespan_scores(model, (agent_id,))))
        for agent_id in model.agents
    }
    chosen = [
        agent_id
        for agent_id, _value in sorted(everything.items(), key=lambda item: -item[1])[: args.top]
    ]
    count = len(chosen) * (len(chosen) - 1) // 2
    print(f"sweeping {len(chosen)} agents, {count} pairs", flush=True)
    singles, rows = sweep(model, scale, chosen)

    toxicity = load_toxicity()
    for row in rows:
        pair = (str(row["first"]), str(row["second"]))
        risk = regimen_risk(pair, toxicity)
        worst = max(risk.probabilities.items(), key=lambda item: item[1], default=("", 0.0))
        row["worst_organ"] = worst[0]
        row["worst_organ_probability"] = round(float(worst[1]), 3)
        row["first_name"] = names[pair[0]]
        row["second_name"] = names[pair[1]]

    rows.sort(key=lambda row: -float(row["together"]))
    args.out.mkdir(parents=True, exist_ok=True)
    fields = [
        "first_name",
        "second_name",
        "first_alone",
        "second_alone",
        "apart",
        "together",
        "departure",
        "probability_beats_additive",
        "probability_positive",
        "worst_organ",
        "worst_organ_probability",
        "first",
        "second",
    ]
    with (args.out / "synergy_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})

    # Three- and four-agent regimens, grown greedily from the best pairs. A beam keeps the
    # search honest about the fact that the best triple need not contain the best pair.
    beam = [((str(row["first"]), str(row["second"])), float(row["together"])) for row in rows[:12]]
    deeper: dict[int, list[tuple[tuple[str, ...], float, float]]] = {}
    for size in (3, 4):
        grown: list[tuple[tuple[str, ...], float, float]] = []
        for members, _value in beam:
            for candidate in chosen:
                if candidate in members:
                    continue
                regimen = tuple(sorted({*members, candidate}))
                if any(regimen == existing for existing, _v, _d in grown):
                    continue
                together = scale.percent_per_unit * lifespan_scores(model, regimen)
                apart = sum(singles[member] for member in regimen)
                grown.append(
                    (
                        regimen,
                        float(together.mean()),
                        float((together - apart).mean()),
                    )
                )
        grown.sort(key=lambda item: -item[1])
        deeper[size] = grown[:10]
        beam = [(members, value) for members, value, _departure in grown[:8]]

    report: dict[str, object] = {
        "draws": args.draws,
        "percent_per_model_unit": scale.percent_per_unit,
        "agents_swept": len(chosen),
        "pairs": len(rows),
        "pairs_more_than_additive": sum(
            1 for row in rows if float(row["probability_beats_additive"]) > 0.5
        ),
        "pairs_within_a_tenth_of_additive": sum(
            1 for row in rows if abs(float(row["departure"])) < 0.1
        ),
        "best_pairs": rows[:12],
        "most_synergistic": sorted(rows, key=lambda row: -float(row["departure"]))[:10],
        "most_redundant": sorted(rows, key=lambda row: float(row["departure"]))[:10],
        "best_regimens": {
            str(size): [
                {
                    "members": [names[member] for member in members],
                    "together": round(value, 2),
                    "departure": round(departure, 2),
                }
                for members, value, departure in entries[:6]
            ]
            for size, entries in deeper.items()
        },
    }

    if args.before_graph is not None:
        before_model, before_scale = build(args.catalog, args.draws, args.seed, args.before_graph)
        kept = [agent_id for agent_id in chosen if agent_id in before_model.agents]
        _before_singles, before_rows = sweep(before_model, before_scale, kept)
        report["without_the_feedback_loops"] = {
            "pairs": len(before_rows),
            "pairs_more_than_additive": sum(
                1 for row in before_rows if float(row["probability_beats_additive"]) > 0.5
            ),
            "largest_departure": round(max(float(row["departure"]) for row in before_rows), 3),
        }
        report["with_the_feedback_loops_largest_departure"] = round(
            max(float(row["departure"]) for row in rows), 3
        )

    (args.out / "synergy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}, indent=1)[:900])


if __name__ == "__main__":
    main()
