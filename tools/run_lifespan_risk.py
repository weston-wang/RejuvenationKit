"""Score every catalog entry on two axes an owner can read: percent of lifespan, and risk.

Benefit comes out of the mechanism graph and is converted to percent of median lifespan by
the single dog anchor in :mod:`rejuvenatekit.synergy.lifespan`. Harm comes out of measured
toxicity thresholds divided by the dose actually given, in
:mod:`rejuvenatekit.synergy.toxicity`. Neither axis has a fitted weight, and they are not
subtracted from one another: a predicted lifespan gain and a probability of liver injury
are different things and are reported as two numbers.

Usage:
    python tools/run_lifespan_risk.py --catalog /path/to/supplement-evidence --out /path/out
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.lifespan import ANCHOR_AGENT_ID, ANCHOR_PERCENT, LifespanScale
from rejuvenatekit.synergy.toxicity import ORGAN_SEVERITY, load_toxicity

CALIBRATED_GAIN = 0.48281250000000003

FIELDS = [
    "agent_id",
    "name",
    "grade",
    "call",
    "prescription",
    "lifespan_percent_mean",
    "lifespan_percent_median",
    "lifespan_percent_low",
    "lifespan_percent_high",
    "probability_positive",
    "extrapolation",
    "risk_low",
    "risk_high",
    "worst_organ",
    "worst_organ_probability",
    "margin_of_exposure",
    "limiting_study",
    "dose_mg_per_kg_day",
    "risk_status",
]


def main() -> None:
    """Score every usable entry on lifespan percent and on measured organ risk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--seed", type=int, default=5)
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    agents = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    model = SynergyModel(agents, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN)
    scale = LifespanScale.calibrate(model)
    toxicity = load_toxicity()

    rows = []
    for agent_id, agent in sorted(agents.items()):
        if not agent.usable:
            continue
        estimate = scale.estimate((agent_id,))
        found = toxicity.get(agent_id)
        band = found.risk_band() if found else None
        worst = found.worst if found else None
        if found is None:
            status = "no toxicity record"
        elif found.preparation_mismatch:
            status = "threshold is for a different preparation"
        elif found.dose is None:
            status = "no dose in mg/kg/day"
        elif not found.endpoints:
            status = "no measured threshold"
        elif band is None:
            status = "only a lethal-dose figure, which cannot score chronic risk"
        else:
            status = "measured"
        rows.append(
            {
                "agent_id": agent_id,
                "name": agent.name,
                "grade": agent.grade,
                "call": agent.call,
                "prescription": agent.call.startswith("7 "),
                "lifespan_percent_mean": estimate.percent_mean,
                "lifespan_percent_median": estimate.percent_median,
                "lifespan_percent_low": estimate.percent_low,
                "lifespan_percent_high": estimate.percent_high,
                "probability_positive": estimate.probability_positive,
                "extrapolation": estimate.extrapolation,
                "risk_low": band[0] if band else "",
                "risk_high": band[1] if band else "",
                "worst_organ": worst.node if worst else "",
                "worst_organ_probability": worst.probability if worst else "",
                "margin_of_exposure": worst.margin_of_exposure if worst else "",
                "limiting_study": (
                    f"{worst.limiting.species} {worst.limiting.endpoint} "
                    f"{worst.limiting.value} mg/kg/day"
                    if worst
                    else ""
                ),
                "dose_mg_per_kg_day": found.dose if found and found.dose else "",
                "risk_status": status,
            }
        )
    rows.sort(key=lambda row: float(row["lifespan_percent_mean"]), reverse=True)
    with (arguments.out / "agent_lifespan_risk.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    measured = [row for row in rows if row["risk_status"] == "measured"]
    report = {
        "anchor": {
            "agent_id": ANCHOR_AGENT_ID,
            "percent": ANCHOR_PERCENT,
            "source": "Purina lifelong Labrador restriction study, median 13.0 against 11.2 years",
            "percent_per_model_unit": scale.percent_per_unit,
        },
        "draws": arguments.draws,
        "agents_scored": len(rows),
        "agents_with_a_measured_risk": len(measured),
        "organ_severity": ORGAN_SEVERITY,
        "top_by_lifespan": [
            {
                "name": row["name"],
                "percent": round(float(row["lifespan_percent_mean"]), 2),
                "p_positive": round(float(row["probability_positive"]), 2),
                "risk_status": row["risk_status"],
            }
            for row in rows[:15]
        ],
        "highest_risk": [
            {
                "name": row["name"],
                "worst_organ": row["worst_organ"],
                "probability": round(float(row["worst_organ_probability"]), 2),
                "margin_of_exposure": round(float(row["margin_of_exposure"]), 2),
                "limiting_study": row["limiting_study"],
            }
            for row in sorted(
                measured, key=lambda row: float(row["worst_organ_probability"]), reverse=True
            )[:12]
        ],
    }
    (arguments.out / "lifespan_risk_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["top_by_lifespan"], indent=1))
    print("measured risk for", len(measured), "of", len(rows))
    print("anchor percent per unit", round(scale.percent_per_unit, 3))


if __name__ == "__main__":
    main()
