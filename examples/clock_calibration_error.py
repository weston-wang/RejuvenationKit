"""Why treating more animals stops helping when the clock was fitted in-house.

Run with ``python examples/clock_calibration_error.py``. No download is needed.

A retained-rejuvenation interval is computed across the treated animals and conditions on
the clock. If the clock was fitted on a reference cohort rather than published, that
cohort is a sample too, and its error enters every contrast through the same weights --
so it does not average down as the treated arm grows. This script holds the treated arm's
effect fixed and sweeps its size, showing the donor term fall while the clock term does
not, and the interval converging on a floor that only a better clock moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rejuvenatekit import (
    clock_calibration_spread,
    combine_calibration_and_donor_error,
    fit_clock,
    precision_floor_units,
)
from rejuvenatekit.reprogramming import (
    decompose_contrast_subspace,
    identity_subspace,
    summarize_subspace_contrasts,
)

CPGS = [f"cg{index:08d}" for index in range(300)]
REFERENCE_ANIMALS = 14
TRUE_EFFECT = -0.60  # years of retained rejuvenation built into the treated animals
BIOLOGICAL_SCATTER = 0.05  # per-animal spread along the ageing direction, in years
ARRAY_NOISE = 0.02


def study(random: np.random.Generator, treated_animals: int, reference_spread: float) -> tuple:
    """Build reference animals across an age range, plus a treated arm with a known effect."""
    ageing = random.normal(0.0, 0.05, len(CPGS))
    identity = random.normal(0.0, 0.05, len(CPGS))
    baseline = random.uniform(0.3, 0.7, len(CPGS))
    columns: dict[str, np.ndarray] = {}
    ages: dict[str, float] = {}
    groups: dict[str, str] = {}
    for index in range(REFERENCE_ANIMALS):
        age = 2.0 + reference_spread * (index / (REFERENCE_ANIMALS - 1) - 0.5)
        name = f"ref{index:03d}"
        columns[name] = baseline + age * ageing + random.normal(0.0, ARRAY_NOISE, len(CPGS))
        ages[name] = age
        groups[name] = name
    control_age = 2.0
    control = baseline + control_age * ageing
    columns["control"] = control
    # Each treated animal moves back along the ageing direction and sideways along the
    # identity direction, plus its own biological scatter.
    treated_names = []
    for index in range(treated_animals):
        name = f"treated{index:03d}"
        columns[name] = (
            control
            + TRUE_EFFECT * ageing
            + 0.4 * identity
            + random.normal(0.0, BIOLOGICAL_SCATTER) * ageing
            + random.normal(0.0, ARRAY_NOISE, len(CPGS))
        )
        treated_names.append(name)
    frame = pd.DataFrame(columns, index=CPGS)
    directions = [{"name": "identity", "origin": ["control"], "target": ["identity_target"]}]
    frame["identity_target"] = control + identity
    return frame, ages, groups, treated_names, directions


def main() -> None:
    """Sweep the treated arm against two reference cohorts and watch which term moves."""
    for reference_spread in (0.25, 1.50):
        print(
            f"\n=== reference animals spread over {reference_spread:.2f} y of age "
            f"({REFERENCE_ANIMALS} animals)"
        )
        print(
            f"{'treated':>8} {'donor SE':>9} {'clock SE':>9} {'clock %':>8} "
            f"{'half-width':>11} {'p':>8}"
        )
        for treated_animals in (3, 5, 10, 20, 40):
            random = np.random.default_rng(20240618)
            frame, ages, groups, treated_names, directions = study(
                random, treated_animals, reference_spread
            )
            fitted = fit_clock(frame, ages=ages, name="in-house clock", groups=groups, cpgs=CPGS)
            subspace = identity_subspace(frame, directions=directions, cpgs=CPGS, name="identity")

            def retained(clock, treated_names=treated_names, frame=frame, subspace=subspace):
                contrasts = [
                    decompose_contrast_subspace(
                        clock,
                        subspace,
                        control=frame["control"],
                        treated=frame[name],
                        label=name,
                        unit=name,
                    )
                    for name in treated_names
                ]
                return summarize_subspace_contrasts(
                    contrasts, clock=clock.name, subspace=subspace.name
                ).retained_years_mean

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
                    for name in treated_names
                ],
                clock=fitted.clock.name,
                subspace=subspace.name,
            )
            spread = clock_calibration_spread(
                frame,
                ages=ages,
                groups=groups,
                estimate=retained,
                name="in-house clock",
                penalty=fitted.penalty,
                cpgs=CPGS,
                resamples=80,
            )
            combined = combine_calibration_and_donor_error(report, spread)
            half_width = 0.5 * (combined.interval[1] - combined.interval[0])
            print(
                f"{treated_animals:>8} {combined.donor_standard_error:>9.4f} "
                f"{combined.calibration_standard_error:>9.4f} "
                f"{combined.calibration_share:>7.0%} {half_width:>11.4f} "
                f"{combined.p_value:>8.4f}"
            )
            if treated_animals == 5:
                floor = precision_floor_units(combined)
                print(f"  (at five animals, more treated animals help until {floor})")
    print(
        "\nThe donor standard error falls with the treated arm; the clock's does not, because\n"
        "it belongs to the reference cohort. Clustering the reference animals at one age --\n"
        "the usual shape of an old-versus-young design -- leaves the clock term at 98% of the\n"
        "variance, and forty treated animals buy nothing that five did not. Spreading the same\n"
        "fourteen reference animals across the window halves the clock term and keeps the\n"
        "treated arm worth enlarging: no animals were added, only moved."
    )


if __name__ == "__main__":
    main()
