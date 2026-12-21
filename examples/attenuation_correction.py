"""A clock fitted on a narrow age range understates a real effect, correctably.

Run with ``python examples/attenuation_correction.py``. No download is needed.

The treated animals here carry a known retained effect of -0.60 years. The clock is
fitted on reference animals, and the only thing that changes across the sweep is how many
reference animals there are and how widely their ages are spread. Nothing about the
treated animals, or the effect, changes at all.

The estimate does. A clock fitted on a cohort clustered at one age has its coefficients
shrunk, so a year of real biological change registers as a fraction of a year of clock
change, and the retained estimate comes back at a quarter of the truth. The shrinkage is
measurable as the clock's own held-out slope on true age, and dividing by it recovers the
effect -- where the slope is high enough to divide by.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rejuvenatekit import clock_resolution, fit_clock
from rejuvenatekit.calibration import correct_for_attenuation
from rejuvenatekit.reprogramming import (
    decompose_contrast_subspace,
    identity_subspace,
    summarize_subspace_contrasts,
)

CPGS = [f"cg{index:08d}" for index in range(300)]
TRUE_EFFECT = -0.60
TREATED_ANIMALS = 8
ARRAY_NOISE = 0.02


def study(
    random: np.random.Generator, *, animals: int, spread: float
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str], list[str]]:
    """Build a reference cohort of a given size and age spread, plus a treated arm."""
    ageing = random.normal(0.0, 0.05, len(CPGS))
    identity = random.normal(0.0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for index in range(animals):
        age = 2.0 + spread * (index / (animals - 1) - 0.5)
        name = f"ref{index:03d}"
        columns[name] = baseline + age * ageing + random.normal(0.0, ARRAY_NOISE, len(CPGS))
        ages[name] = age
        groups[name] = name
    control = baseline + 2.0 * ageing
    columns["control"] = control
    columns["identity_target"] = control + identity
    treated = []
    for index in range(TREATED_ANIMALS):
        name = f"treated{index:03d}"
        columns[name] = (
            control
            + TRUE_EFFECT * ageing
            + 0.4 * identity
            + random.normal(0.0, 0.05) * ageing
            + random.normal(0.0, ARRAY_NOISE, len(CPGS))
        )
        treated.append(name)
    return pd.DataFrame(columns, index=CPGS), ages, groups, treated


def main() -> None:
    """Sweep the reference cohort and report the estimate before and after correction."""
    print(
        f"true retained effect {TRUE_EFFECT:+.2f} y, {TREATED_ANIMALS} treated animals throughout\n"
    )
    print(
        f"{'ref n':>6} {'ref spread':>11} {'slope':>7} {'observed':>10} "
        f"{'corrected':>11} {'error':>8} {'trusted':>8}"
    )
    for animals in (8, 14, 24, 40):
        for spread in (0.25, 0.50, 1.00, 2.00):
            random = np.random.default_rng(20240619)
            frame, ages, groups, treated = study(random, animals=animals, spread=spread)
            fitted = fit_clock(frame, ages=ages, name="in-house clock", groups=groups, cpgs=CPGS)
            subspace = identity_subspace(
                frame,
                directions=[
                    {"name": "identity", "origin": ["control"], "target": ["identity_target"]}
                ],
                cpgs=CPGS,
                name="identity",
            )
            report = summarize_subspace_contrasts(
                [
                    decompose_contrast_subspace(
                        fitted.clock,
                        subspace,
                        control=frame["control"],
                        treated=frame[name],
                        label=name,
                        unit=name,
                    )
                    for name in treated
                ],
                clock=fitted.clock.name,
                subspace=subspace.name,
            )
            low, high = report.retained_years_interval
            donor_error = (high - low) / (2 * 2.365)  # t(0.975, 7)
            resolution = clock_resolution(fitted, window=(0.0, 10.0))
            correction = correct_for_attenuation(
                report.retained_years_mean,
                donor_error,
                resolution,
                clock=fitted.clock.name,
                refuse_below_minimum=False,
            )
            relative = abs(correction.corrected - TRUE_EFFECT) / abs(TRUE_EFFECT)
            print(
                f"{animals:>6} {spread:>11.2f} {correction.slope:>7.3f} "
                f"{correction.observed:>+10.3f} {correction.corrected:>+11.3f} "
                f"{relative:>7.0%} {correction.trustworthy!s:>8}"
            )
    print(
        "\nThe observed estimate is not a property of the treatment alone: the same eight\n"
        "treated animals read -0.1 y against a clustered reference cohort and -0.6 y against\n"
        "a spread one. The clock's held-out slope says which is happening, and dividing by\n"
        "it recovers the effect wherever the slope is large enough to divide by. Below a\n"
        "slope of about 0.5 the correction over-corrects and the honest move is a wider\n"
        "reference cohort, which is why correct_for_attenuation refuses there by default."
    )


if __name__ == "__main__":
    main()
