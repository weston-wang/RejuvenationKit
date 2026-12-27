"""Add the cancer channel to the lifespan numbers.

The mechanism graph has no cancer node among its 77, so an agent whose effect runs through
cancer risk scores nothing for it on the lifespan scale. The cancer-risk model scores exactly
that effect, as a change in the share of deaths that are neoplastic. This converts each of
its entries into a change in median lifespan, inside the two-component mortality structure,
and adds it to the mechanism-derived percent.

Usage::

    python tools/run_cancer_channel.py \
        --lifespan /mnt/project-files/synergy-model/agent_lifespan_risk.csv \
        --cancer /mnt/project-files/oncorisk/agent_cancer_risk.csv \
        --out /mnt/project-files/synergy-model/
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from rejuvenatekit.synergy.individual import TwoComponentMortality
from rejuvenatekit.synergy.toxicity import KNOWLEDGE_DIR

REFERENCE_MEDIAN_YEARS = 10.9


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _grid(median_years: float, baseline_share: float, points: int = 60) -> tuple[Any, Any, Any]:
    """Tabulate cancer share and median lifespan against the cancer-hazard multiplier.

    Solving for each entry separately means integrating the survival curve a few dozen times
    per entry. The baseline is the same for every entry in the cancer model's table, so the
    curve is built once and read off by interpolation.
    """
    base = TwoComponentMortality.for_breed(median_years, baseline_share)
    multipliers = np.geomspace(0.05, 3.0, points)
    shares, medians = [], []
    for multiplier in multipliers:
        scaled = TwoComponentMortality(
            cancer_level=base.cancer_level * float(multiplier),
            other_level=base.other_level,
            other_rate=base.other_rate,
            cancer_rate=base.cancer_rate,
        )
        shares.append(scaled.cancer_share())
        medians.append(scaled.age_at_mortality(0.5))
    return np.array(shares), multipliers, np.array(medians)


def _load_delivery() -> dict[str, float]:
    """How much of each agent's cancer effect survives delivery to the tissue.

    A mechanism annotation is scored as if the compound engaged its target fully. For a
    flavonol that is 4% absorbed in beagles, measured against an intravenous reference,
    that assumption is the largest single error in the channel, and it is the reason
    quercetin and fisetin outscored a drug whose coefficient came from 5,876 randomised
    patients. Gut-local mechanisms keep their effect whole, which is the point: the
    correction is about reaching the tissue, not about dose.
    """
    path = KNOWLEDGE_DIR / "delivery_factors.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {key: float(block["factor"]) for key, block in payload["agents"].items()}


def main() -> None:
    """Merge the two models and write the combined table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lifespan", type=Path, required=True)
    parser.add_argument("--cancer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--median-years", type=float, default=REFERENCE_MEDIAN_YEARS)
    args = parser.parse_args()
    delivery_factors = _load_delivery()

    cancer: dict[str, tuple[float, float]] = {}
    raw: dict[str, dict[str, str]] = {}
    curve: dict[float, tuple[Any, Any, Any]] = {}
    for row in csv.DictReader(args.cancer.read_text(encoding="utf-8").splitlines()):
        base = _float(row.get("baseline_cancer_death_pct"))
        treated = _float(row.get("treated_cancer_death_pct"))
        if base is None or treated is None:
            continue
        cancer[row["agent_id"]] = (base / 100.0, treated / 100.0)
        raw[row["agent_id"]] = row

    rows = list(csv.DictReader(args.lifespan.read_text(encoding="utf-8").splitlines()))
    out_rows = []
    for row in rows:
        mechanism = _float(row.get("lifespan_percent_mean")) or 0.0
        pair = cancer.get(row["agent_id"])
        row_cancer = raw.get(row["agent_id"])
        channel = None
        multiplier = None
        delivery = delivery_factors.get(row["agent_id"], 1.0)
        lifelong = _float(row_cancer.get("lifelong_median_gain_months")) if row_cancer else None
        if lifelong is not None:
            lifelong *= delivery
        if lifelong is not None:
            # The cancer model's own from-birth figure, which is the scenario the mechanism
            # model's percentages assume. Its age-10 columns belong in the per-dog section:
            # a late start barely moves the median and the mean is the statistic that
            # survives. See docs, "The channel the graph did not have".
            channel = lifelong / 12.0 / args.median_years * 100.0
        elif pair is not None:
            base, treated = pair
            if base not in curve:
                curve[base] = _grid(args.median_years, base)
            shares, multipliers, medians = curve[base]
            multiplier = float(np.interp(treated, shares, multipliers))
            median = float(np.interp(treated, shares, medians))
            channel = (median / medians[np.argmin(np.abs(multipliers - 1.0))] - 1.0) * 100.0
        out_rows.append(
            {
                "agent_id": row["agent_id"],
                "name": row["name"],
                "mechanism_percent": round(mechanism, 2),
                "cancer_hazard_multiplier": round(multiplier, 3) if multiplier else "",
                "cancer_channel_percent": round(channel, 2) if channel is not None else "",
                "delivery_factor": round(delivery, 3),
                "cancer_channel_basis": (
                    "lifelong median shift, cancer model"
                    if row_cancer and row_cancer.get("lifelong_median_gain_months")
                    else ("share inversion" if channel is not None else "")
                ),
                "dose_basis": (row_cancer or {}).get("dose_basis", ""),
                "mean_gain_months_from_age_10": (row_cancer or {}).get(
                    "mean_lifespan_gain_months", ""
                ),
                "conditional_gain_years": (row_cancer or {}).get("conditional_gain_years", ""),
                "total_percent": round(mechanism + (channel or 0.0), 2),
                "expected_harm": row.get("expected_harm", ""),
            }
        )
    out_rows.sort(key=lambda item: -float(item["total_percent"]))

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "lifespan_with_cancer.csv"
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    moved = [r for r in out_rows if r["cancer_channel_percent"] != ""]
    summary = {
        "median_years": args.median_years,
        "entries_with_a_cancer_channel": len(moved),
        "largest_gains": moved[:10],
        "largest_losses": sorted(moved, key=lambda item: float(item["cancer_channel_percent"]))[
            -5:
        ],
    }
    (args.out / "lifespan_with_cancer.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["largest_gains"], indent=1))
    print(f"{len(moved)} entries gained a cancer channel; wrote {target}")


if __name__ == "__main__":
    main()
