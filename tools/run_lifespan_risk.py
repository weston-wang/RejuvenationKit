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
from dataclasses import replace
from pathlib import Path

import numpy as np

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.inference import (
    category_hypotheses,
    derive_dose_per_kg,
    load_hypotheses,
    mixture_scores,
    read_across_toxicity,
)
from rejuvenatekit.synergy.lifespan import (
    ANCHOR_PERCENT,
    LifespanEstimate,
    LifespanScale,
    lifespan_scores,
    load_anchors,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.risk import parse_doses_per_kg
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
    "mechanism_source",
    "risk_low",
    "risk_high",
    "worst_organ",
    "worst_organ_probability",
    "worst_organ_severity",
    "expected_harm",
    "margin_of_exposure",
    "limiting_study",
    "dose_mg_per_kg_day",
    "risk_status",
    "risk_source",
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

    catalog = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    # Every prediction is carried by mechanism. A direct annotation on the LIFESPAN node is
    # a measured outcome written into the graph as if it were a mechanism, and it let the
    # interventions that have one score through it while everything else crossed a chain
    # that attenuates. With those edges removed the scale is fitted against seven measured
    # outcomes, four of them nulls, instead of being tied to one.
    agents = strip_direct_lifespan_edges(catalog)
    model = SynergyModel(agents, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN)
    scale, residuals = LifespanScale.fit_to_outcomes(model)
    anchors = {anchor.agent_id: anchor for anchor in load_anchors()}
    # How wrong the fit is on interventions whose answer is known. The nulls set the floor:
    # nothing smaller than this should be read as an effect.
    resolution = float(
        np.sqrt(np.mean([value**2 for value in residuals.values()])) if residuals else 0.0
    )
    measured_toxicity = load_toxicity()
    # Nothing is left as "unknown" that can be modelled instead. A missing mechanism is
    # replaced by a mixture over candidate mechanisms, and a missing toxicity threshold by
    # one predicted from measured analogues; both are marked as modelled wherever they are
    # used, and both carry wider intervals than a measurement would.
    doses = {
        agent_id: record.dose
        for agent_id, record in measured_toxicity.items()
        if record.dose is not None
    }
    # An entry with no dose in the toxicity record can still have one in the catalog's own
    # dose text. Parsing it there is what lets read-across reach those entries at all; only
    # figures already written per kilogram of body weight are taken, so nothing is invented
    # from a dose per animal or per kilogram of food.
    parsed_doses = 0
    derived_doses = 0
    dose_bases: dict[str, str] = {}
    for path in sorted((arguments.catalog / "data").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        agent_id = str(payload.get("id") or "")
        if agent_id in doses or agent_id not in agents:
            continue
        text = str((payload.get("dog_dose") or {}).get("text") or "")
        figures = parse_doses_per_kg(text)
        milligrams = figures.get("mg") or []
        if milligrams:
            doses[agent_id] = float(max(milligrams))
            parsed_doses += 1
            continue
        # Failing a dose already written per kilogram of body weight, convert one written
        # per animal or as a share of the diet, against a reference dog.
        derived = derive_dose_per_kg(text)
        if derived is not None:
            doses[agent_id] = derived[0]
            dose_bases[agent_id] = derived[1]
            derived_doses += 1
    toxicity = read_across_toxicity(
        measured_toxicity,
        {agent_id: agent.category for agent_id, agent in agents.items()},
        doses,
    )
    curated_hypotheses = load_hypotheses()

    def lifespan_for(agent_id: str) -> tuple[LifespanEstimate, str]:
        """Estimate one agent, modelling its mechanism where none is published."""
        hypotheses = curated_hypotheses.get(agent_id)
        source = "published mechanism"
        if hypotheses is None and not agents[agent_id].annotated:
            hypotheses = category_hypotheses(agents, agent_id)
            source = "mechanism read-across within the category"
        elif hypotheses is not None:
            source = "mixture over candidate mechanisms"
        if hypotheses is None:
            return scale.estimate((agent_id,)), source
        # The scale was fitted with direct lifespan annotations removed, so a hypothesis
        # may not reintroduce one: it would be scored in units the fit never saw.
        hypotheses = replace(
            hypotheses,
            hypotheses=tuple(
                replace(
                    candidate,
                    targets=tuple(link for link in candidate.targets if link.node != "LIFESPAN"),
                )
                for candidate in hypotheses.hypotheses
            ),
        )

        def score(local: dict) -> object:
            built = SynergyModel(
                local, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN
            )
            return lifespan_scores(built, (agent_id,)) * scale.percent_per_unit

        percent = mixture_scores(agents, hypotheses, score, seed=arguments.seed)
        return (
            LifespanEstimate(
                agent_ids=(agent_id,),
                percent_median=float(np.median(percent)),
                percent_mean=float(np.mean(percent)),
                percent_low=float(np.quantile(percent, 0.1)),
                percent_high=float(np.quantile(percent, 0.9)),
                probability_positive=float((percent > 0).mean()),
                extrapolation=bool(float(np.mean(percent)) > 2.0 * ANCHOR_PERCENT),
            ),
            source,
        )

    rows = []
    for agent_id, agent in sorted(agents.items()):
        if not agent.usable:
            continue
        estimate, mechanism_source = lifespan_for(agent_id)
        found = toxicity.get(agent_id)
        band = found.risk_band() if found else None
        worst = found.worst if found else None
        # Only the study that actually sets the number decides whether this row is a
        # prediction. An entry with a measured limiting study and a predicted spare was
        # being labelled predicted, which understated what is known about it.
        predicted = bool(worst and worst.limiting.species == "read_across")
        if found is None:
            status = "no toxicity record"
        elif found.preparation_mismatch:
            status = "threshold is for a different preparation"
        elif found.dose is None:
            status = "no dose in mg/kg/day"
        elif not found.endpoints:
            status = "no measured threshold"
        elif predicted and band is not None:
            status = "predicted from analogues"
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
                "mechanism_source": mechanism_source,
                "risk_low": band[0] if band else "",
                "risk_high": band[1] if band else "",
                "worst_organ": worst.node if worst else "",
                "worst_organ_probability": worst.probability if worst else "",
                "worst_organ_severity": worst.severity if worst else "",
                "expected_harm": worst.expected_harm if worst else "",
                "margin_of_exposure": worst.margin_of_exposure if worst else "",
                "limiting_study": (
                    f"{worst.limiting.species} {worst.limiting.endpoint} "
                    f"{worst.limiting.value} mg/kg/day"
                    if worst
                    else ""
                ),
                "dose_mg_per_kg_day": found.dose if found and found.dose else "",
                "risk_status": status,
                "risk_source": (
                    ("predicted by read-across" if predicted else "measured")
                    + (f"; {dose_bases[agent_id]}" if agent_id in dose_bases else "")
                ),
            }
        )
    rows.sort(key=lambda row: float(row["lifespan_percent_mean"]), reverse=True)
    with (arguments.out / "agent_lifespan_risk.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    measured = [row for row in rows if row["risk_status"] == "measured"]
    report = {
        "calibration": {
            "method": (
                "direct LIFESPAN annotations removed, one scale fitted by weighted least "
                "squares through the origin against measured median-lifespan outcomes"
            ),
            "percent_per_model_unit": scale.percent_per_unit,
            "dog_anchor_percent": ANCHOR_PERCENT,
            "resolution_percentage_points": resolution,
            "anchors": [
                {
                    "name": catalog[agent_id].name,
                    "measured": anchors[agent_id].percent,
                    "predicted": anchors[agent_id].percent + value,
                    "residual": value,
                    "species": anchors[agent_id].species,
                    "basis": anchors[agent_id].basis,
                }
                for agent_id, value in residuals.items()
            ],
        },
        "draws": arguments.draws,
        "agents_scored": len(rows),
        "agents_with_a_measured_risk": len(measured),
        "doses_parsed_from_the_catalog_text": parsed_doses,
        "doses_derived_against_a_reference_dog": derived_doses,
        "agents_with_a_predicted_risk": sum(
            1 for row in rows if row["risk_source"] == "predicted by read-across"
        ),
        "agents_with_a_modelled_mechanism": sum(
            1 for row in rows if row["mechanism_source"] != "published mechanism"
        ),
        "organ_severity": ORGAN_SEVERITY,
        "below_resolution": sum(
            1 for row in rows if abs(float(row["lifespan_percent_mean"])) < resolution
        ),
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
                "severity": round(float(row["worst_organ_severity"]), 2),
                "expected_harm": round(float(row["expected_harm"]), 2),
                "margin_of_exposure": round(float(row["margin_of_exposure"]), 2),
                "limiting_study": row["limiting_study"],
            }
            for row in sorted(measured, key=lambda row: float(row["expected_harm"]), reverse=True)[
                :12
            ]
        ],
    }
    (arguments.out / "lifespan_risk_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["calibration"]["anchors"], indent=1))
    print(json.dumps(report["top_by_lifespan"], indent=1))
    print("resolution", round(resolution, 2), "percentage points")
    print("measured risk for", len(measured), "of", len(rows))


if __name__ == "__main__":
    main()
