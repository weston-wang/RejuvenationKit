#!/usr/bin/env python3
"""Score every catalogue agent for what it does to a dog's chance of dying of cancer.

Writes, for one dog profile:

``agent_cancer_risk.csv``
    Every annotated agent, with its channel effects and the change in lifetime
    cancer-death probability in percentage points and per cent.
``rapamycin_schedules.csv``
    Oral sirolimus across both published dog pharmacokinetic scenarios and four
    schedules, with the mTORC1 and lymphocyte engagement each produces.
``individual_factors.csv``
    The same weekly rapamycin regimen across the individual-dog factors that change
    the answer: age at start, body weight, breed cancer burden, sex, biological age,
    comorbidity and drug-handling exposure multiplier.
``oncorisk_report.json``
    Calibration values, validation checks and a provenance count.

Example:
-------
    python tools/run_oncorisk.py --weight 30 --age 10 --out /mnt/project-files/oncorisk/

"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rejuvenatekit.synergy import oncorisk as o

KNOWLEDGE = Path(__file__).resolve().parents[1] / "src" / "rejuvenatekit" / "synergy" / "knowledge"
SCHEDULES = {"weekly": 168.0, "every 3 days": 72.0, "every other day": 48.0, "daily": 24.0}


def build_effects() -> dict[str, o.AgentOncoEffect]:
    """Curated and mechanism-derived cancer-channel effects for every annotated agent."""
    annotations = json.loads((KNOWLEDGE / "agent_annotations.json").read_text(encoding="utf-8"))[
        "agents"
    ]
    curated = o.load_onco_knowledge()["agents"]
    return o.derive_effects(annotations, curated=curated)


def rapamycin_table(dog: o.DogProfile, coefficient: float, lam: float) -> pd.DataFrame:
    """Oral sirolimus across both PK scenarios and every schedule."""
    rows = []
    for scenario in o.RAPAMYCIN_PK:
        for label, interval in SCHEDULES.items():
            exposure = o.rapamycin_exposure(
                scenario,
                interval_h=interval,
                exposure_multiplier=dog.exposure_multiplier,
            )
            effect = o.AgentOncoEffect(
                agent_id="142-rapamycin",
                promotion=coefficient * exposure.mtorc1_engagement,
                clearance=0.05 * exposure.mtorc1_engagement,
                basis="calibrated",
            )
            result = o.cancer_risk(
                dog, effect, exposure=exposure, lam_per_year=lam, immune_channel=True
            )
            rows.append(
                {
                    "pk_scenario": scenario,
                    "schedule": label,
                    "peak_ng_ml": round(exposure.peak_ng_ml, 2),
                    "trough_ng_ml": round(exposure.trough_ng_ml, 3),
                    "mtorc1_engagement": round(exposure.mtorc1_engagement, 3),
                    "lymphocyte_suppression": round(exposure.lymphocyte_suppression, 3),
                    "promotion_effect": round(effect.promotion, 4),
                    "clearance_effect": round(result.effects["clearance"], 4),
                    "baseline_cancer_death_pct": round(result.baseline_cancer_death_pct, 2),
                    "treated_cancer_death_pct": round(result.treated_cancer_death_pct, 2),
                    "change_pct_points": round(result.absolute_change_pct_points, 2),
                    "change_relative_pct": round(result.relative_change_pct, 1),
                    "median_lifespan_gain_months": round(result.median_lifespan_gain_months, 2),
                    "direction": result.direction,
                }
            )
    return pd.DataFrame(rows)


def individual_table(base: o.DogProfile, coefficient: float, lam: float) -> pd.DataFrame:
    """Weekly rapamycin across the individual-dog factors that move the answer."""
    variants: list[tuple[str, str, o.DogProfile]] = [("reference", "as given", base)]
    for age in (7.0, 9.0, 11.0, 13.0):
        variants.append(
            (
                "age at start",
                f"{age:.0f} years",
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=age,
                    sex=base.sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                ),
            )
        )
    for weight in (5.0, 10.0, 20.0, 35.0, 50.0):
        variants.append(
            (
                "body weight",
                f"{weight:.0f} kg",
                o.DogProfile(
                    weight_kg=weight,
                    age_years=base.age_years,
                    sex=base.sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                ),
            )
        )
    # Excess over what body size already predicts, not the raw Agria breed multipliers,
    # which are mostly the size effect and would be counted twice.
    for label, mrr in (
        ("as its size predicts", 1.0),
        ("Scottish terrier", 1.3),
        ("flat-coated retriever", 1.5),
        ("Bernese Mountain Dog", 1.65),
    ):
        variants.append(
            (
                "breed cancer burden",
                label,
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=base.age_years,
                    sex=base.sex,
                    breed_cancer_mrr=mrr,
                ),
            )
        )
    for sex in ("male", "female"):
        variants.append(
            (
                "sex",
                sex,
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=base.age_years,
                    sex=sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                ),
            )
        )
    for offset, label in ((-2.0, "2 years younger"), (0.0, "on the curve"), (2.0, "2 years older")):
        variants.append(
            (
                "biological age",
                label,
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=base.age_years,
                    sex=base.sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                    biological_age_offset_years=offset,
                ),
            )
        )
    for cond in ("hyperglycaemia", "diabetes", "chronic_infection", "immune_mediated_disease"):
        variants.append(
            (
                "existing condition",
                cond.replace("_", " "),
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=base.age_years,
                    sex=base.sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                    conditions=frozenset({cond}),
                ),
            )
        )
    for mult, label in (
        (0.3, "CYP3A inducer, lower exposure"),
        (1.0, "typical handling"),
        (3.0, "MDR1 variant or CYP3A inhibitor"),
        (6.0, "both, or a dosing error"),
    ):
        variants.append(
            (
                "drug handling",
                label,
                o.DogProfile(
                    weight_kg=base.weight_kg,
                    age_years=base.age_years,
                    sex=base.sex,
                    breed_cancer_mrr=base.breed_cancer_mrr,
                    exposure_multiplier=mult,
                ),
            )
        )

    rows = []
    for factor, label, dog in variants:
        for scenario in o.RAPAMYCIN_PK:
            exposure = o.rapamycin_exposure(scenario, exposure_multiplier=dog.exposure_multiplier)
            effect = o.AgentOncoEffect(
                agent_id="142-rapamycin",
                promotion=coefficient * exposure.mtorc1_engagement,
                clearance=0.05 * exposure.mtorc1_engagement,
                basis="calibrated",
            )
            result = o.cancer_risk(
                dog, effect, exposure=exposure, lam_per_year=lam, immune_channel=True
            )
            rows.append(
                {
                    "factor": factor,
                    "value": label,
                    "pk_scenario": scenario,
                    "lymphocyte_suppression": round(exposure.lymphocyte_suppression, 3),
                    "baseline_cancer_death_pct": round(result.baseline_cancer_death_pct, 2),
                    "treated_cancer_death_pct": round(result.treated_cancer_death_pct, 2),
                    "change_pct_points": round(result.absolute_change_pct_points, 2),
                    "change_relative_pct": round(result.relative_change_pct, 1),
                    "median_lifespan_gain_months": round(result.median_lifespan_gain_months, 2),
                }
            )
    return pd.DataFrame(rows)


def validation(dog: o.DogProfile, lam: float) -> dict[str, object]:
    """Check that the baseline reproduces what it was fitted to, and report what it was not."""
    params, _level = o.baseline_params(dog, lam_per_year=lam)
    ages, hazard = o.hazard_curve(params, horizon_years=dog.horizon)
    window = (ages >= 5.0) & (ages <= 10.0)
    slope = float(np.polyfit(ages[window], np.log(np.clip(hazard[window], 1e-300, None)), 1)[0])
    early = (ages >= 2.0) & (ages <= 7.0)
    exponent = float(
        np.polyfit(np.log(ages[early]), np.log(np.clip(hazard[early], 1e-300, None)), 1)[0]
    )
    probability, median = o.lifetime_cancer_risk(dog, lam_per_year=lam)
    residual = 100 * (probability - dog.nunney_cancer_share)
    return {
        "fitted_cancer_share_pct": round(100 * probability, 2),
        "cancer_share_residual_pct_points": round(residual, 2),
        "residual_note": (
            "Within 0.6 points at every weight from 5 to 70 kg. An earlier version ran 4"
            " points low in giant breeds, which was read as a conflict between data sources"
            " and was in fact an arbitrary ceiling on the fitted initiated-cell supply."
        ),
        "noncancer_gompertz_slope": round(o.noncancer_slope(dog.weight_kg), 4),
        "target_cancer_share_pct": round(100 * dog.nunney_cancer_share, 2),
        "fitted_median_lifespan_years": round(median, 2),
        "target_median_lifespan_years": round(dog.expected_lifespan_years, 2),
        "fitted_hazard_log_slope_per_year": round(slope, 4),
        "target_hazard_log_slope_per_year": o.AGRIA_CANCER_LOG_SLOPE,
        "hazard_doubling_time_years": round(float(np.log(2) / slope), 2),
        "implied_early_age_exponent": round(exponent, 2),
        "nunney_implied_age_exponent": o.NUNNEY_STAGES - 1,
        "early_exponent_note": (
            "Not fitted. A two-stage clonal-expansion process generates an age exponent of"
            " about 2 in its pre-exponential phase, while Nunney's four selected stages imply"
            " 3. The model therefore understates how fast cancer risk accelerates in young"
            " dogs by roughly one stage. It does not affect an intervention started at 7 to"
            " 10 years, where the hazard is already in its exponential phase and the fitted"
            " slope governs."
        ),
        "cancer_hazard_per_year_at_7": round(float(np.interp(7.0, ages, hazard)), 4),
        "agria_cancer_hazard_per_year_at_7": 0.0085,
        "level_note": (
            "The model sits above the Agria tumour-mortality level because it is anchored to"
            " Nunney's lifetime cancer share, which is built on necropsy and owner-survey"
            " series reporting 27 to 30 per cent of deaths as cancer, while the Agria insured"
            " cohort records 18 per cent and is censored at age 10."
        ),
    }


def main() -> None:  # noqa: D103
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", type=float, default=30.0, help="adult body weight in kg")
    parser.add_argument("--age", type=float, default=10.0, help="age at the start, in years")
    parser.add_argument("--sex", choices=("male", "female"), default="male")
    parser.add_argument("--breed-mrr", type=float, default=1.0, help="breed cancer multiplier")
    parser.add_argument("--lam", type=float, default=3.0, help="gross clone division rate")
    parser.add_argument("--draws", type=int, default=400, help="uncertainty draws")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dog = o.DogProfile(
        weight_kg=args.weight,
        age_years=args.age,
        sex=args.sex,
        breed_cancer_mrr=args.breed_mrr,
    )

    coefficient = o.calibrate_mtor_promotion(lam_per_year=args.lam)
    effects = build_effects()

    exposures = {"142-rapamycin": o.rapamycin_exposure("enteric_patent")}
    ranked = o.rank_agents(dog, effects, exposures=exposures, lam_per_year=args.lam)
    # Re-score any agent that has a dose-response curve, for dose and for the dietary
    # baseline. Without this the chart charges the full curve for a dog whose food already
    # supplies most of it, which overstates vitamin E about fourfold.
    rescored = []
    for r in ranked:
        scale, basis = o.dietary_increment_scale(r.agent_id, weight_kg=dog.weight_kg)
        if scale == 1.0:
            rescored.append((r, r, basis, scale))
            continue
        scaled = {c: v * scale for c, v in r.effects.items()}
        adjusted = o.cancer_risk(
            dog,
            o.AgentOncoEffect(agent_id=r.agent_id, basis=r.basis, **scaled),
            lam_per_year=args.lam,
        )
        rescored.append((r, adjusted, basis, scale))

    def lifelong(effects: dict[str, float]) -> tuple[float, float]:
        """Cancer share and median gain if the agent were given from birth, not from 10.

        The mechanism model's percentages assume lifelong use, so this is the column that
        belongs beside them. A late start is a different scenario and must not be mixed in.
        """
        p_t, med_t, _ = o.lifetime_outcomes(
            dog, effects=effects, start_age_years=0.0, lam_per_year=args.lam
        )
        return 100.0 * p_t, 12.0 * (med_t - base_median_lifelong)

    _, base_median_lifelong, _ = o.lifetime_outcomes(
        dog, start_age_years=0.0, lam_per_year=args.lam
    )
    # One solver run per agent, not one per column.
    lifelong_by_agent = {r.agent_id: lifelong(dict(a.effects)) for r, a, _b, _s in rescored}
    agents = pd.DataFrame(
        [
            {
                "agent_id": r.agent_id,
                "basis": r.basis,
                "dose_basis": dose_basis,
                "dose_scale": round(scale, 4),
                "undosed_change_relative_pct": round(r.relative_change_pct, 1),
                "initiation": round(r.effects.get("initiation", 0.0), 4),
                "promotion": round(r.effects.get("promotion", 0.0), 4),
                "clearance": round(r.effects.get("clearance", 0.0), 4),
                "conversion": round(r.effects.get("conversion", 0.0), 4),
                "baseline_cancer_death_pct": round(a.baseline_cancer_death_pct, 2),
                "treated_cancer_death_pct": round(a.treated_cancer_death_pct, 2),
                "change_pct_points": round(a.absolute_change_pct_points, 2),
                "change_relative_pct": round(a.relative_change_pct, 1),
                "cancer_hazard_ratio": round(
                    o.hazard_ratio(dog, a.effects, window_years=5.0, lam_per_year=args.lam),
                    3,
                ),
                "median_lifespan_gain_months": round(a.median_lifespan_gain_months, 2),
                "mean_lifespan_gain_months": round(a.mean_lifespan_gain_months, 2),
                "conditional_gain_years": round(a.conditional_gain_years, 2),
                "lifelong_cancer_death_pct": round(lifelong_by_agent[r.agent_id][0], 2),
                "lifelong_median_gain_months": round(lifelong_by_agent[r.agent_id][1], 2),
                "direction": a.direction,
            }
            for r, a, dose_basis, scale in rescored
        ]
    )
    agents.to_csv(args.out / "agent_cancer_risk.csv", index=False)

    schedules = rapamycin_table(dog, coefficient, args.lam)
    schedules.to_csv(args.out / "rapamycin_schedules.csv", index=False)

    individual = individual_table(dog, coefficient, args.lam)
    individual.to_csv(args.out / "individual_factors.csv", index=False)

    weekly = o.rapamycin_exposure("enteric_patent")
    rapa = o.AgentOncoEffect(
        agent_id="142-rapamycin",
        promotion=coefficient * weekly.mtorc1_engagement,
        clearance=0.05 * weekly.mtorc1_engagement,
    )
    report = {
        "dog": {
            "weight_kg": dog.weight_kg,
            "age_years": dog.age_years,
            "sex": dog.sex,
            "breed_cancer_mrr": dog.breed_cancer_mrr,
            "expected_lifespan_years": round(dog.expected_lifespan_years, 2),
        },
        "calibration": {
            "mtorc1_full_inhibition_promotion_effect": round(coefficient, 4),
            "target_hazard_ratio": o.KNOLL_MALIGNANCY_HR,
            "sirolimus_attribution": o.SIROLIMUS_ATTRIBUTION,
            "gross_division_rate_per_year": args.lam,
            "leverage_sweep_relative_pct": {
                str(k): round(v, 1)
                for k, v in o.sweep_leverage(
                    dog, rapa, exposure=weekly, immune_channel=True
                ).items()
            },
        },
        "uncertainty": {
            "weekly_trial_formulation": {
                k: round(v, 3)
                for k, v in o.harm_probability(
                    dog, scenario="enteric_patent", draws=args.draws
                ).items()
            },
            "weekly_either_pharmacokinetics": {
                k: round(v, 3)
                for k, v in o.harm_probability(dog, scenario="both", draws=args.draws).items()
            },
            "daily_either_pharmacokinetics": {
                k: round(v, 3)
                for k, v in o.harm_probability(
                    dog, scenario="both", interval_h=24.0, draws=args.draws
                ).items()
            },
        },
        "validation": validation(dog, args.lam),
        "coverage": {
            "agents_scored": len(agents),
            "curated_or_calibrated": int((agents["basis"] != "derived").sum()),
            "derived_from_mechanism_graph": int((agents["basis"] == "derived").sum()),
            "protective": int((agents["direction"] == "protective").sum()),
            "harmful": int((agents["direction"] == "harmful").sum()),
            "neutral": int((agents["direction"] == "neutral").sum()),
        },
    }
    (args.out / "oncorisk_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    print("\nMost protective:")
    print(agents.head(10).to_string(index=False))
    print("\nMost harmful:")
    print(agents.tail(8).to_string(index=False))
    print("\nRapamycin by schedule:")
    print(schedules.to_string(index=False))


if __name__ == "__main__":
    main()
