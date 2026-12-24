#!/usr/bin/env python3
"""Score every pair in the catalog, with no pre-filter on single-agent effect.

The earlier sweeps took the top 20 to 30 entries by single-agent score and paired those.
That is the wrong experiment for the question. A cooperative response produces synergy
precisely where two agents are each below a threshold on their own, and ranking by
single-agent effect throws those away before the sweep starts; it also guarantees that
whatever scores highest on its own, rapamycin here, appears in most of the top pairs,
because the pair score is dominated by its members.

This script pairs everything with everything, then ranks by departure from additivity
rather than by joint score, so a pair of two weak agents can win. Three- and four-agent
stacks are grown from the whole catalog by the same rule.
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
    load_anchors,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.stack import StackScorer

CALIBRATED_TANH_GAIN = 0.48281250000000003
CALIBRATED_HILL_GAIN = 0.432
BATCH = 256


def percent_of(
    scorer: StackScorer, scale: LifespanScale, regimens: list[tuple[str, ...]]
) -> np.ndarray:
    """Lifespan percentage for each regimen, batched."""
    index = scorer.model.network.index["LIFESPAN"]
    out = np.zeros((len(regimens), scorer.model.draws))
    for start in range(0, len(regimens), BATCH):
        chunk = regimens[start : start + BATCH]
        states = scorer.states_many(chunk)
        out[start : start + len(chunk)] = scale.percent_per_unit * states[:, :, index]
    return out


def main() -> None:
    """Sweep every pair, then grow stacks, under one response structure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=150)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--response", choices=("tanh", "hill"), default="hill")
    parser.add_argument("--beam", type=int, default=40)
    args = parser.parse_args()

    gain = CALIBRATED_HILL_GAIN if args.response == "hill" else CALIBRATED_TANH_GAIN
    agents = strip_direct_lifespan_edges(
        load_agents(args.catalog / "entries.json", args.catalog / "data")
    )
    model = SynergyModel(
        agents, draws=args.draws, seed=args.seed, gain=gain, response=args.response
    )
    scorer = StackScorer(model)
    scale, _ = LifespanScale.fit_to_outcomes(model, load_anchors())
    names = {agent_id: agent.name for agent_id, agent in agents.items()}
    # Entries the catalog itself says to avoid, or grades as failed or toxic, are swept
    # like everything else but never suggested: a combination is not a reason to give a
    # dog something that killed dogs. Alpha-lipoic acid human capsules is the case that
    # made this necessary, since the model likes it as an AMPK activator.
    avoid = {
        agent_id
        for agent_id, agent in agents.items()
        if agent.grade.upper().startswith("N") or agent.call.strip().startswith("8")
    }

    members = sorted(agents)
    singles = percent_of(scorer, scale, [(agent_id,) for agent_id in members])
    single_mean = {agent_id: float(singles[i].mean()) for i, agent_id in enumerate(members)}
    single_rows = {agent_id: singles[i] for i, agent_id in enumerate(members)}
    print(f"{len(members)} entries scored", flush=True)

    pairs = list(itertools.combinations(members, 2))
    print(f"sweeping {len(pairs)} pairs", flush=True)
    together = percent_of(scorer, scale, [tuple(pair) for pair in pairs])

    rows: list[dict[str, object]] = []
    for position, (first, second) in enumerate(pairs):
        apart = single_rows[first] + single_rows[second]
        joint = together[position]
        rows.append(
            {
                "first_name": names[first],
                "second_name": names[second],
                "first_alone": round(single_mean[first], 3),
                "second_alone": round(single_mean[second], 3),
                "apart": round(float(apart.mean()), 3),
                "together": round(float(joint.mean()), 3),
                "departure": round(float((joint - apart).mean()), 3),
                "probability_beats_additive": round(float(np.mean(joint > apart)), 3),
                "first": first,
                "second": second,
            }
        )
    rows.sort(key=lambda row: -float(row["departure"]))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"full_synergy_{args.response}"
    with (args.out / f"{stem}_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    beats = [row for row in rows if float(row["probability_beats_additive"]) > 0.5]
    top50 = rows[:50]
    without_rapamycin = [
        row
        for row in top50
        if "rapamycin" not in str(row["first_name"]).lower()
        and "rapamycin" not in str(row["second_name"]).lower()
    ]
    # Does a pair rank high because of its members or because of the pair? Weak-weak pairs
    # are the ones only a cooperative response can find.
    weak = [
        row for row in rows if float(row["first_alone"]) < 3.0 and float(row["second_alone"]) < 3.0
    ]
    weak_beats = [row for row in weak if float(row["probability_beats_additive"]) > 0.5]

    # ---- stacks, grown from the best departures rather than the best singles ----------
    beam: list[tuple[str, ...]] = [
        (str(row["first"]), str(row["second"])) for row in rows[: args.beam]
    ]
    stack_report: dict[str, list[dict[str, object]]] = {}
    for size in (3, 4):
        candidates: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()
        for regimen in beam:
            for extra in members:
                if extra in regimen:
                    continue
                grown = tuple(sorted({*regimen, extra}))
                if grown in seen:
                    continue
                seen.add(grown)
                candidates.append(grown)
        print(f"scoring {len(candidates)} regimens of {size}", flush=True)
        scored = percent_of(scorer, scale, candidates)
        results = []
        for position, regimen in enumerate(candidates):
            apart = sum(single_rows[member] for member in regimen)
            joint = scored[position]
            results.append(
                {
                    "members": [names[member] for member in regimen],
                    "ids": list(regimen),
                    "apart": round(float(apart.mean()), 2),
                    "together": round(float(joint.mean()), 2),
                    "departure": round(float((joint - apart).mean()), 2),
                    "probability_beats_additive": round(float(np.mean(joint > apart)), 3),
                }
            )
        results.sort(key=lambda item: -float(item["departure"]))
        stack_report[str(size)] = results[:10]
        # Ranking by departure alone rewards a pair of harmful entries whose harm
        # saturates: less bad than the sum of two bad things is a positive departure and a
        # worthless regimen. The useful list keeps only regimens that gain something, out
        # of members that are not themselves predicted to shorten life.
        useful_all = [
            item
            for item in results
            if float(item["departure"]) > 0
            and float(item["together"]) > 0
            and all(
                single_mean[member] >= 0 and member not in avoid for member in item["ids"]
            )
        ]
        stack_report[f"{size}_useful"] = useful_all[:10]
        # Grow the next size from regimens that are worth growing. Seeding from the raw
        # departure list sends the search after pairs of harmful entries whose harm
        # saturates, and it then finds nothing useful at the next size up.
        seed = useful_all or results
        pool = seed if len(seed) >= args.beam else [*seed, *results]
        beam = [tuple(str(x) for x in item["ids"]) for item in pool[: args.beam]]

    report = {
        "response": args.response,
        "gain": gain,
        "draws": args.draws,
        "entries": len(members),
        "pairs": len(rows),
        "pairs_more_than_additive": len(beats),
        "largest_departure": rows[0]["departure"],
        "median_departure": round(float(np.median([float(r["departure"]) for r in rows])), 3),
        "top_50_without_rapamycin": len(without_rapamycin),
        "weak_pairs_both_under_3_percent": len(weak),
        "weak_pairs_more_than_additive": len(weak_beats),
        "best_by_departure": rows[:15],
        "best_weak_pairs": weak[:10],
        "best_useful_pairs": [
            row
            for row in rows
            if float(row["departure"]) > 0
            and float(row["together"]) > 0
            and float(row["first_alone"]) >= 0
            and float(row["second_alone"]) >= 0
            and str(row["first"]) not in avoid
            and str(row["second"]) not in avoid
        ][:15],
        "best_stacks": stack_report,
        "entries_excluded_from_suggestions": sorted(names[agent_id] for agent_id in avoid),
    }
    (args.out / f"{stem}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps({k: v for k, v in report.items() if not isinstance(v, (list, dict))}, indent=1)
    )


if __name__ == "__main__":
    main()
