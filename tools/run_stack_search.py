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
    "net_mean",
    "probability_positive",
    "net_median",
    "harm",
    "agent_ids",
    "names",
    "benefit_mean",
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
    "prescription",
    "rationale",
]


def _row(prediction, prescription: set[str]) -> dict[str, object]:
    record = asdict(prediction)
    record["size"] = prediction.size
    record["prescription"] = " | ".join(
        agent_id for agent_id in prediction.agent_ids if agent_id in prescription
    )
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
    parser.add_argument("--pool-size", type=int, default=40)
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
        agent_id: float(np.mean(StackScorer(model).benefit((agent_id,)))) for agent_id in agents
    }
    harm_weight, collateral, out_of_reach = calibrate_harm_weight(benefit_alone, risk, condemned)

    scorer = StackScorer(model, risk=risk, harm_weight=harm_weight)
    search = StackSearch(scorer, beam_width=arguments.beam_width)

    # Prescription and trial-only agents stay in the pool. Whether an owner can get one is
    # a question about a vet, not about mechanism, so excluding them from scoring hid the
    # agents with the strongest mouse lifespan evidence behind a policy label. They are
    # flagged in every output instead.
    prescription = {agent_id for agent_id, agent in agents.items() if agent.call.startswith("7 ")}
    usable = search.usable_agents(include_prescription=True)
    live = [agent_id for agent_id in usable if abs(scorer.expected_net((agent_id,))) > 1e-6]
    inert = [agent_id for agent_id in usable if agent_id not in set(live)]
    # An entry can score zero for two different reasons, and only one of them is a claim
    # about the agent: it was never annotated, or it was annotated onto nodes that have no
    # path to any outcome node.
    unannotated = [agent_id for agent_id in inert if not agents[agent_id].annotated]
    no_path = [agent_id for agent_id in inert if agents[agent_id].annotated]

    # The beam search costs one network simulation per candidate, so it runs on the agents
    # that could plausibly make a short regimen rather than on all of them: the strongest
    # single-agent expected net scores, plus the baseline. Agents outside this pool are
    # still scored one at a time in the marginal table below, which is where an owner
    # deciding on one more bottle reads the answer anyway.
    ranked = sorted(live, key=lambda agent_id: scorer.expected_net((agent_id,)), reverse=True)
    pool = tuple(dict.fromkeys([*ranked[: arguments.pool_size], *BASELINE]))
    pool = tuple(agent_id for agent_id in pool if agent_id in set(live))
    over_the_counter = tuple(agent_id for agent_id in pool if agent_id not in prescription)
    regimens = search.search(max_size=arguments.max_size, pool=pool)
    otc_regimens = search.search(max_size=arguments.max_size, pool=over_the_counter)
    with (arguments.out / "stack_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for prediction in regimens:
            writer.writerow(_row(prediction, prescription))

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
                "prescription": agent_id in prescription,
                # The harm weight is one fitted parameter, so a net score is only a verdict
                # where it survives the range the calibration leaves open. These columns say
                # where each agent's sign actually turns.
                "hazard_units": agent_harm / harm_weight if harm_weight else 0.0,
                "flip_weight": (
                    float(np.mean(benefit_delta)) / (agent_harm / harm_weight)
                    if agent_harm > 0
                    else float("inf")
                ),
                "net_at_weight_0_02": float(np.mean(benefit_delta))
                - 0.02 * (agent_harm / harm_weight if harm_weight else 0.0),
                "hazard_is_unscaled": (
                    risk[agent_id].hazard_is_unscaled if agent_id in risk else False
                ),
                "marginal_mean": float(np.mean(delta)),
                "marginal_median": float(np.median(delta)),
                "benefit_marginal": float(np.mean(benefit_delta)),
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
                "benefit_alone": float(np.mean(scorer.benefit((agent_id,)))),
            }
        )
    marginals.sort(key=lambda row: row["marginal_mean"], reverse=True)
    with (arguments.out / "stack_marginals.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(marginals[0]))
        writer.writeheader()
        writer.writerows(marginals)

    deepest = max(regimens, key=lambda prediction: prediction.net_mean)
    best_otc = max(otc_regimens, key=lambda prediction: prediction.net_mean)
    report = {
        "calibrated_gain": CALIBRATED_GAIN,
        "harm_weight": harm_weight,
        "harm_weight_collateral": [
            {"agent_id": agent_id, "name": agents[agent_id].name, "grade": agents[agent_id].grade}
            for agent_id in collateral
        ],
        "condemned_entries_the_harm_layer_cannot_reach": [
            {"agent_id": agent_id, "name": agents[agent_id].name}
            for agent_id in out_of_reach
            if agent_id in agents
        ],
        "entries_with_a_hazard_profile": sum(1 for profile in risk.values() if profile.channels),
        "draws": arguments.draws,
        "agents_usable": len(usable),
        "agents_with_predicted_effect": len(live),
        "search_pool": list(pool),
        "agents_never_annotated": unannotated,
        "agents_annotated_without_a_path_to_an_outcome": no_path,
        "prescription_agents_scored": sorted(prescription & set(live)),
        "baseline_benefit": float(np.mean(base)),
        "best_regimen": {
            "agent_ids": list(deepest.agent_ids),
            "names": list(deepest.names),
            "benefit_mean": deepest.benefit_mean,
            "harm": deepest.harm,
            "net_mean": deepest.net_mean,
            "probability_positive": deepest.probability_positive,
            "departure_median": deepest.departure_median,
            "prescription": sorted(set(deepest.agent_ids) & prescription),
        },
        "best_over_the_counter_regimen": {
            "agent_ids": list(best_otc.agent_ids),
            "names": list(best_otc.names),
            "net_mean": best_otc.net_mean,
            "harm": best_otc.harm,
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
