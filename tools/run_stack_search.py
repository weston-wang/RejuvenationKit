"""Search for the best whole regimen the mechanism graph can predict, and score it.

Pair scoring says whether adding B to A helps. This script answers the owner's question
instead: given the catalog, what should the dog be on, and what does each agent in that
regimen add that the rest of it does not?

Usage:
    python tools/run_stack_search.py --catalog /path/to/supplement-evidence --out /path/to/output
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.risk import calibrate_harm_weight, load_risk_profiles
from rejuvenatekit.synergy.stack import StackScorer, StackSearch

# The gain calibrated against the ITP rapamycin-plus-metformin departure; see
# rejuvenatekit.synergy.evaluation.calibrate_gain and docs/synergy-model.md.
CALIBRATED_GAIN = 0.48281250000000003

# A lean, adequately fed dog is the baseline every supplement has to beat, because it is
# the one intervention with a randomised lifespan result in dogs.
BASELINE = (
    "003-keep-the-dog-lean-about-25-less-food-than-free-fee",
    "006-protein-adequacy",
)

FIELDS = [
    "size",
    "net_median",
    "harm",
    "agent_ids",
    "names",
    "benefit_median",
    "benefit_low",
    "benefit_high",
    "additive_median",
    "departure_median",
    "probability_beats_additive",
    "probability_beats_best_single",
    "hallmarks_covered",
    "evidence_weight",
    "gated_nodes",
    "saturated_nodes",
    "harm_channels",
    "rationale",
]


def _row(prediction) -> dict[str, object]:
    record = asdict(prediction)
    record["size"] = prediction.size
    for key in ("agent_ids", "names", "gated_nodes", "saturated_nodes"):
        record[key] = " | ".join(record[key])
    record["harm_channels"] = " | ".join(
        f"{channel}:{value:.3f}" for channel, value in prediction.harm_channels
    )
    return {field: record[field] for field in FIELDS}


def main() -> None:
    """Run the search and write the regimens, the marginals and the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--max-size", type=int, default=6)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--seed", type=int, default=5)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    agents = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    model = SynergyModel(agents, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN)
    # The harm layer, and the weight that reproduces the catalog's own avoid verdicts.
    risk = load_risk_profiles(arguments.catalog / "data")
    condemned = {
        agent_id
        for agent_id, agent in agents.items()
        if agent.grade == "N" or agent.call.startswith("8 ")
    }
    benefit_alone = {
        agent_id: float(np.median(StackScorer(model).benefit((agent_id,)))) for agent_id in agents
    }
    harm_weight, collateral = calibrate_harm_weight(benefit_alone, risk, condemned)

    scorer = StackScorer(model, risk=risk, harm_weight=harm_weight)
    search = StackSearch(scorer, beam_width=arguments.beam_width)

    usable = search.usable_agents()
    live = [
        agent_id for agent_id in usable if abs(float(np.median(scorer.benefit((agent_id,))))) > 1e-6
    ]
    inert = [agent_id for agent_id in usable if agent_id not in set(live)]

    regimens = search.search(max_size=arguments.max_size, pool=tuple(live))
    with (arguments.out / "stack_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for prediction in regimens:
            writer.writerow(_row(prediction))

    # What each supplement adds to a dog that is already lean and adequately fed, which is
    # the only comparison that tells an owner whether to buy it.
    baseline = tuple(agent_id for agent_id in BASELINE if agent_id in agents)
    base = scorer.net(baseline)
    marginals = []
    for agent_id in live:
        if agent_id in baseline or agents[agent_id].category == "Diet and weight":
            continue
        delta = scorer.net((*baseline, agent_id)) - base
        benefit_delta = scorer.benefit((*baseline, agent_id)) - scorer.benefit(baseline)
        agent_harm, agent_channels = scorer.harm_of((agent_id,))
        marginals.append(
            {
                "agent_id": agent_id,
                "name": agents[agent_id].name,
                "grade": agents[agent_id].grade,
                "call": agents[agent_id].call,
                "marginal_median": float(np.median(delta)),
                "benefit_marginal": float(np.median(benefit_delta)),
                "harm": agent_harm,
                "harm_channels": " | ".join(
                    f"{channel}:{value:.3f}"
                    for channel, value in sorted(
                        agent_channels.items(), key=lambda item: item[1], reverse=True
                    )
                ),
                "marginal_low": float(np.quantile(delta, 0.1)),
                "marginal_high": float(np.quantile(delta, 0.9)),
                "probability_positive": float((delta > 0).mean()),
                "benefit_alone": float(np.median(scorer.benefit((agent_id,)))),
            }
        )
    marginals.sort(key=lambda row: row["marginal_median"], reverse=True)
    with (arguments.out / "stack_marginals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(marginals[0]))
        writer.writeheader()
        writer.writerows(marginals)

    deepest = max(regimens, key=lambda prediction: prediction.net_median)
    report = {
        "calibrated_gain": CALIBRATED_GAIN,
        "harm_weight": harm_weight,
        "harm_weight_collateral": [
            {"agent_id": agent_id, "name": agents[agent_id].name, "grade": agents[agent_id].grade}
            for agent_id in collateral
        ],
        "entries_with_a_hazard_profile": sum(1 for profile in risk.values() if profile.channels),
        "draws": arguments.draws,
        "agents_usable": len(usable),
        "agents_with_predicted_effect": len(live),
        "agents_inert": inert,
        "baseline_benefit": float(np.median(base)),
        "best_regimen": {
            "agent_ids": list(deepest.agent_ids),
            "names": list(deepest.names),
            "benefit_median": deepest.benefit_median,
            "harm": deepest.harm,
            "net_median": deepest.net_median,
            "departure_median": deepest.departure_median,
        },
        "leave_one_out": [
            {"agent_id": agent_id, "name": agents[agent_id].name, "contribution": value}
            for agent_id, value in search.marginal_table(deepest.agent_ids)
        ],
        "supra_additive_regimens": sum(
            1 for prediction in regimens if prediction.departure_median > 0
        ),
    }
    (arguments.out / "stack_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["best_regimen"], indent=2))


if __name__ == "__main__":
    main()
