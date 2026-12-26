"""Rank every catalog entry by what the mechanism model does to senescent burden.

The question an owner asks is "does anything I can buy clear out senescent cells?", and
the usual answer lists the agents somebody has called senolytic. That list is a literature
artefact. SENESCENT_BURDEN is an ordinary node with five inputs (mTOR, oxidative damage,
autophagy, BCL-2/BCL-xL, p16, with SASP feeding back), so the graph gives every entry a
number here whether or not anyone has used the word, and the number carries a probability:
how often the effect survives the structural draws. Reading the bar without the probability
is the mistake this table exists to prevent.

Usage:
    python tools/run_senescence_effect.py --catalog /path/to/supplement-evidence --out /path
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.lifespan import strip_direct_lifespan_edges
from rejuvenatekit.synergy.stack import StackScorer

CALIBRATED_GAIN = 0.48281250000000003


def main() -> None:
    """Write senescence_effect.csv for the whole catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--seed", type=int, default=5)
    arguments = parser.parse_args()

    catalog = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    agents = strip_direct_lifespan_edges(catalog)
    model = SynergyModel(agents, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN)
    scorer = StackScorer(model)
    nodes = list(model.sampled.node_ids)
    burden, sasp = nodes.index("SENESCENT_BURDEN"), nodes.index("SASP")

    baseline = scorer.states(())
    identifiers = [key for key, agent in agents.items() if agent.usable]
    states = scorer.states_many([(key,) for key in identifiers])

    rows: list[dict[str, str | float]] = []
    for index, key in enumerate(identifiers):
        change = states[index][:, burden] - baseline[:, burden]
        leak = states[index][:, sasp] - baseline[:, sasp]
        rows.append(
            {
                "agent_id": key,
                "name": agents[key].name,
                "senescent_burden": round(float(change.mean()), 5),
                "p_lowers": round(float((change < 0).mean()), 3),
                "sasp": round(float(leak.mean()), 5),
            }
        )
    rows.sort(key=lambda row: float(row["senescent_burden"]))

    arguments.out.mkdir(parents=True, exist_ok=True)
    destination = arguments.out / "senescence_effect.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lowered = len([row for row in rows if float(row["senescent_burden"]) < -1e-6])
    print(f"{lowered} of {len(rows)} entries lower senescent burden; wrote {destination}")


if __name__ == "__main__":
    main()
