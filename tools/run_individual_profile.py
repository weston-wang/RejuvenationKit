r"""Score the catalog for one dog rather than for the average dog.

Takes a profile - weight, breed median lifespan, age, sex, biological age, conditions,
MDR1 genotype, CYP3A co-medication - and rewrites each agent's lifespan percentage and
organ risks for that animal. Writes individual_profile.json and a start-age grid for the
decision sheet.

Example:
    python tools/run_individual_profile.py --catalog /path/to/evidence --out /path/to/out \\
        --weight 11 --breed-median 14 --age 12 --sex female --condition heart_disease

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.individual import (
    Dog,
    IndividualFactors,
    cause_weight,
    exposure_multiplier,
    individual_risks,
    start_age_band,
)
from rejuvenatekit.synergy.inference import derive_dose_per_kg, read_across_toxicity
from rejuvenatekit.synergy.lifespan import (
    LifespanScale,
    lifespan_scores,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.risk import parse_doses_per_kg
from rejuvenatekit.synergy.stack import StackScorer
from rejuvenatekit.synergy.toxicity import ORGAN_SEVERITY, load_toxicity

CALIBRATED_GAIN = 0.48281250000000003


def main() -> None:
    """Write one dog's numbers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--weight", type=float, required=True, help="kilograms")
    parser.add_argument("--breed-median", type=float, required=True, help="years")
    parser.add_argument("--age", type=float, required=True, help="years")
    parser.add_argument("--biological-age", type=float, default=None)
    parser.add_argument("--sex", default="unknown", choices=["female", "male", "unknown"])
    parser.add_argument("--condition", action="append", default=[])
    parser.add_argument("--mdr1", default="wildtype", choices=["wildtype", "carrier", "affected"])
    parser.add_argument("--cyp3a", default="none", choices=["none", "weak", "moderate", "strong"])
    parser.add_argument("--top", type=int, default=12)
    arguments = parser.parse_args()

    factors = IndividualFactors.load()
    dog = Dog(
        weight_kg=arguments.weight,
        breed_median_years=arguments.breed_median,
        age_years=arguments.age,
        sex=arguments.sex,
        biological_age_years=arguments.biological_age,
        conditions=tuple(arguments.condition),
        mdr1=arguments.mdr1,
        cyp3a_inhibitor_co_medication=arguments.cyp3a,
    )

    catalog = load_agents(arguments.catalog / "entries.json", arguments.catalog / "data")
    agents = strip_direct_lifespan_edges(catalog)
    model = SynergyModel(agents, draws=arguments.draws, seed=arguments.seed, gain=CALIBRATED_GAIN)
    scale, _ = LifespanScale.fit_to_outcomes(model)
    measured = load_toxicity()
    # Same dose resolution as the catalog-wide run: a dose already written per kilogram of
    # body weight, else one converted from a dose per animal, and read-across for the
    # agents with no threshold of their own. Without this, agents whose dose lives only in
    # the catalog text (berberine among them) would carry no risk for this dog.
    doses = {
        agent_id: record.dose for agent_id, record in measured.items() if record.dose is not None
    }
    for path in sorted((arguments.catalog / "data").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        agent_id = str(payload.get("id") or "")
        if agent_id in doses or agent_id not in agents:
            continue
        text = str((payload.get("dog_dose") or {}).get("text") or "")
        milligrams = parse_doses_per_kg(text).get("mg") or []
        if milligrams:
            doses[agent_id] = float(max(milligrams))
            continue
        derived = derive_dose_per_kg(text)
        if derived is not None:
            doses[agent_id] = derived[0]
    toxicity = read_across_toxicity(
        measured,
        {agent_id: agent.category for agent_id, agent in agents.items()},
        doses,
    )
    scorer = StackScorer(model)
    node_ids = model.network.node_ids

    rows = []
    for agent_id in model.agents:
        scores = lifespan_scores(model, (agent_id,))
        percent = float(np.mean(scores)) * scale.percent_per_unit
        if percent <= 0:
            continue
        mean_state = np.mean(scorer.states((agent_id,)), axis=0)
        states = dict(zip(node_ids, (float(value) for value in mean_state), strict=True))
        weight = cause_weight(states, dog, factors)
        adjusted = percent * weight
        band = start_age_band(adjusted, dog.effective_age, dog.breed_median_years)
        found = toxicity.get(agent_id)
        risks = individual_risks(found, agent_id, dog, factors) if found else {}
        worst = (
            max(
                risks.values(),
                key=lambda risk: risk.probability * ORGAN_SEVERITY.get(risk.node, 0.5),
            )
            if risks
            else None
        )
        rows.append(
            {
                "agent_id": agent_id,
                "name": model.agents[agent_id].name,
                "catalog_percent": round(percent, 2),
                "cause_weight": round(weight, 3),
                "percent_for_this_dog": round(adjusted, 2),
                "months_gained_low": round(band.months[0], 1),
                "months_gained_high": round(band.months[1], 1),
                "percent_of_remaining_low": round(
                    min(band.rate_percent_of_remaining, band.level_percent_of_remaining), 1
                ),
                "percent_of_remaining_high": round(
                    max(band.rate_percent_of_remaining, band.level_percent_of_remaining), 1
                ),
                "exposure_multiplier": round(exposure_multiplier(agent_id, dog, factors), 2),
                "worst_organ": worst.node if worst else "",
                "worst_organ_probability": round(worst.probability, 2) if worst else "",
                "expected_harm": (
                    round(worst.probability * ORGAN_SEVERITY.get(worst.node, 0.5), 2)
                    if worst
                    else ""
                ),
                "margin_of_exposure": round(worst.margin_of_exposure, 2) if worst else "",
            }
        )
    rows.sort(key=lambda row: -float(row["percent_for_this_dog"]))

    grid = {
        str(size): [
            {
                "age": age,
                "low": round(start_age_band(13.1, age, median).months[0], 1),
                "high": round(start_age_band(13.1, age, median).months[1], 1),
            }
            for age in range(1, int(median) + 2)
        ]
        for size, median in (("small", 15.0), ("medium", 13.0), ("large", 11.0))
    }

    report = {
        "dog": {
            "weight_kg": dog.weight_kg,
            "breed_median_years": dog.breed_median_years,
            "age_years": dog.age_years,
            "effective_age_years": dog.effective_age,
            "size_class": factors.size_of(dog.weight_kg),
            "sex": dog.sex,
            "conditions": list(dog.conditions),
            "mdr1": dog.mdr1,
            "cyp3a_inhibitor_co_medication": dog.cyp3a_inhibitor_co_medication,
        },
        "median_age_at_death_without_any_agent": round(
            start_age_band(1.0, dog.effective_age, dog.breed_median_years).median_without, 2
        ),
        "top": rows[: arguments.top],
        "start_age_grid_for_rapamycin": grid,
    }
    arguments.out.mkdir(parents=True, exist_ok=True)
    (arguments.out / "individual_profile.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["dog"], indent=1))
    print(json.dumps(report["top"][:6], indent=1))


if __name__ == "__main__":
    main()
