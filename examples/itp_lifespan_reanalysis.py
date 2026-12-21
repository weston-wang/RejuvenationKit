"""Reanalyze public NIA Interventions Testing Program lifespan data.

Downloads two ITP cohorts from the Mouse Phenome Database (checksum-pinned) and
analyzes lifespan by restricted mean survival time (RMST), separately by sex and
stratified by site:

1. Cohort C2011: every arm against the shared control group, with a stratified
   log-rank test and Holm adjustment across arms.
2. Cohort C2011: does adding rapamycin (14 ppm) to metformin (1000 ppm), both
   started at 9 months, add lifespan beyond metformin alone?
3. Cohorts C2011 and C2009: an explicitly cross-cohort estimate of whether the
   rapamycin + metformin gain exceeds the sum of the two single-agent gains,
   using rapamycin alone (14 ppm from 9 months) from C2009.

The horizon is fixed from control mice only, before looking at treated arms.
This is a methods demonstration; the ITP's own publications are the primary
analyses of these cohorts.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from rejuvenatekit.datasets.itp import download_itp_lifespan, read_itp_lifespan
from rejuvenatekit.survival import (
    RestrictedMeanSurvivalReport,
    compare_survival_to_control_stratified,
)

SEX_LABELS = {"f": "female", "m": "male"}


def horizon_from_controls(cohorts: list[pd.DataFrame], sex: str) -> float:
    """90th-percentile control lifespan, smallest across cohorts, rounded down to 50 days."""
    values = [
        float(
            np.percentile(
                frame.loc[(frame.group == "Control") & (frame.sex == sex), "age_days"], 90
            )
        )
        for frame in cohorts
    ]
    return math.floor(min(values) / 50) * 50


def compare(
    frame: pd.DataFrame,
    sex: str,
    control: str,
    horizon: float,
    groups: list[str] | None = None,
) -> RestrictedMeanSurvivalReport:
    """Site-stratified RMST comparison of every group with ``control`` for one sex."""
    subset = frame[frame.sex == sex]
    if groups is not None:
        subset = subset[subset.group.isin(groups)]
    return compare_survival_to_control_stratified(
        subset,
        time_column="age_days",
        event_column="died",
        group_column="group",
        control_label=control,
        strata_column="site",
        horizon=horizon,
    )


def main() -> None:
    """Download, analyze and print the three analyses."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=Path("data/itp"))
    parser.add_argument("--output", type=Path, default=None, help="optional CSV of all contrasts")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="openpyxl")
    c2011 = read_itp_lifespan(
        download_itp_lifespan("C2011", args.cache / "ITP_C2011_Lifespan.xlsx")
    )
    c2009 = read_itp_lifespan(
        download_itp_lifespan("C2009", args.cache / "ITP_C2009_Lifespan.xlsx")
    )

    rows = []
    print("NIA ITP lifespan reanalysis (restricted mean survival time, site-stratified)")
    for sex in ("f", "m"):
        horizon = horizon_from_controls([c2011, c2009], sex)
        label = SEX_LABELS[sex]
        print(
            f"\n{label.upper()}: horizon {horizon:.0f} days (90th percentile of control lifespan)"
        )

        report = compare(c2011, sex, "Control", horizon)
        print("  C2011, each arm vs shared control:")
        for item in report.contrasts:
            low, high = item.confidence_interval
            print(
                f"    {item.label:<20} {item.estimate:+7.1f} days ({low:+6.1f} to {high:+6.1f}); "
                f"Holm p {item.adjusted_p_value:.2g}; "
                f"stratified log-rank p {item.log_rank_p_value:.2g}"
            )
            rows.append({"sex": label, "analysis": "C2011 vs control", **_row(item, horizon)})

        added = compare(c2011, sex, "Met", horizon, groups=["Met", "MetRapa"]).contrasts[0]
        rapa = compare(c2009, sex, "Control", horizon, groups=["Control", "Rapa_mid"]).contrasts[0]
        low, high = added.confidence_interval
        print(
            f"  C2011, rapamycin added to metformin: {added.estimate:+.1f} days "
            f"({low:+.1f} to {high:+.1f}), p {added.p_value:.2g}"
        )
        low, high = rapa.confidence_interval
        print(
            f"  C2009, rapamycin alone vs control:   {rapa.estimate:+.1f} days "
            f"({low:+.1f} to {high:+.1f}), p {rapa.p_value:.2g}"
        )
        interaction = added.estimate - rapa.estimate
        variance = added.standard_error**2 + rapa.standard_error**2
        df = variance**2 / (
            added.standard_error**4 / added.degrees_of_freedom
            + rapa.standard_error**4 / rapa.degrees_of_freedom
        )
        critical = float(student_t.ppf(0.975, df))
        error = math.sqrt(variance)
        p_value = float(2 * student_t.sf(abs(interaction) / error, df))
        print(
            f"  Cross-cohort departure from additivity: {interaction:+.1f} days "
            f"({interaction - critical * error:+.1f} to "
            f"{interaction + critical * error:+.1f}), p {p_value:.2g}"
        )
        rows.append({"sex": label, "analysis": "C2011 MetRapa vs Met", **_row(added, horizon)})
        rows.append({"sex": label, "analysis": "C2009 Rapa_mid vs Control", **_row(rapa, horizon)})
        rows.append(
            {
                "sex": label,
                "analysis": "cross-cohort interaction",
                "contrast": "(MetRapa - Met) - (Rapa - Control)",
                "horizon_days": horizon,
                "estimate_days": interaction,
                "ci_low": interaction - critical * error,
                "ci_high": interaction + critical * error,
                "p_value": p_value,
            }
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)


def _row(item, horizon: float) -> dict[str, object]:  # type: ignore[no-untyped-def]
    return {
        "contrast": item.label,
        "horizon_days": horizon,
        "estimate_days": item.estimate,
        "ci_low": item.confidence_interval[0],
        "ci_high": item.confidence_interval[1],
        "p_value": item.p_value,
        "holm_p_value": item.adjusted_p_value,
        "log_rank_p_value": item.log_rank_p_value,
    }


if __name__ == "__main__":
    main()
