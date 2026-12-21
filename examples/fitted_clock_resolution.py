"""Why a clock's headline error says nothing about the window a study sits in.

Run with ``python examples/fitted_clock_resolution.py``. No download is needed: the
profiles are synthetic, built to reproduce the failure mode of a two-timepoint animal
design, where young and old cohorts are sampled and nothing lies in between.

The clock fitted on such a design separates the cohorts almost perfectly and reports an
excellent held-out error. Inside the old cohort alone -- the only place an intervention
study lives -- it may carry nothing at all. ``clock_resolution`` measures that directly,
and ``detectable_effect`` turns it into the number a study plan needs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rejuvenatekit import clock_resolution, fit_clock

CPGS = [f"cg{index:08d}" for index in range(400)]
YOUNG, OLD = 0.25, 2.0
OLD_SPREAD = 0.25


def cohort_profiles(
    random: np.random.Generator, *, within_cohort_signal: float
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str]]:
    """Twenty animals, half young and half old, with tunable within-cohort ageing.

    ``within_cohort_signal`` is the fraction of the young-to-old methylation change that
    is actually proportional to age inside the old cohort. At zero, age enters only
    through the cohort an animal belongs to.
    """
    direction = random.normal(0.0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for index in range(20):
        old = index >= 10
        age = OLD + OLD_SPREAD * (index - 14.5) / 10.0 if old else YOUNG
        travelled = (1.0 if old else 0.0) + within_cohort_signal * (age - OLD) / OLD_SPREAD
        name = f"animal{index:02d}"
        columns[name] = baseline + travelled * direction + random.normal(0.0, 0.004, len(CPGS))
        ages[name] = age
        groups[name] = name
    return pd.DataFrame(columns, index=CPGS), ages, groups


def main() -> None:
    """Fit a clock under each regime and report what it can resolve among the old."""
    random = np.random.default_rng(20240617)
    for label, signal in (("no within-cohort ageing", 0.0), ("real ageing", 0.9)):
        profiles, ages, groups = cohort_profiles(random, within_cohort_signal=signal)
        fitted = fit_clock(profiles, ages=ages, name=f"clock ({label})", groups=groups)
        resolution = clock_resolution(fitted, window=(1.0, 3.0))
        print(f"\n=== {label}")
        print(
            f"  across the whole range: held-out MAE {fitted.cross_validated_error:.3f} y "
            f"against a mean-only {fitted.naive_error:.3f} y, "
            f"r = {fitted.cross_validated_correlation:+.3f}"
        )
        print(
            f"  inside the old cohort (n = {resolution.samples}): age-acceleration SD "
            f"{resolution.acceleration_sd:.3f} y against a true age spread of "
            f"{resolution.chronological_spread:.3f} y"
        )
        print(f"  resolves the window: {resolution.resolves_the_window}")
        print(
            "  smallest detectable mean shift: "
            + ", ".join(
                f"{count} animals {resolution.detectable_effect(count):.2f} y"
                for count in (5, 10, 30)
            )
        )
    print(
        "\nBoth clocks report a strong correlation with chronological age. Only one of "
        "them\ncan tell two old animals apart, and only that one can carry an "
        "intervention study."
    )


if __name__ == "__main__":
    main()
