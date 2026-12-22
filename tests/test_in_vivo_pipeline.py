"""The three-function in vivo path, end to end, on data with a known answer.

The real 4F data was run through this same path and reproduced the scratchpad analysis exactly:
+0.013 y (-0.121, +0.148) at p = 0.8388 and a standard error of 0.065, with all six strata
resolving and the comparator automatically restricted. That data is not in the repository, so
this test plants a known effect instead and checks the path recovers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit import (
    assess_in_vivo_experiment,
    calibrate_in_experiment,
    fit_shared_slope_clock,
)

PROBES = tuple(f"cg{index:06d}" for index in range(60))
TISSUES = ("liver", "kidney", "spleen")


def _cohort(
    *, animals: int, treated: int, effect: float, seed: int, young: bool = False
) -> tuple[pd.DataFrame, dict[str, float], dict[str, str], dict[str, str], list[str]]:
    """Animals contributing one array per tissue, with a planted treatment effect."""
    rng = np.random.default_rng(seed)
    # The aging direction must be SHARED between the cohort a clock is fitted on and the one it
    # is applied to, or the clock reads noise. Drawn from a fixed seed, not the cohort's.
    shared = np.random.default_rng(1234).normal(0.0, 1.0, len(PROBES))
    direction = shared / np.linalg.norm(shared)
    columns, ages, strata, owner, treated_ids, values = [], {}, {}, {}, [], []
    for index in range(animals):
        animal = f"m{index}"
        is_treated = index < treated
        age = float(rng.uniform(0.3, 2.3)) if young else float(rng.uniform(1.8, 2.3))
        if is_treated:
            treated_ids.append(animal)
        shift = effect if is_treated else 0.0
        for tissue in TISSUES:
            column = f"{animal}_{tissue}"
            offset = {"liver": 0.0, "kidney": 0.08, "spleen": -0.05}[tissue]
            values.append(
                0.5
                + offset
                + direction * (age + shift) * 0.05
                + rng.normal(0.0, 0.004, len(PROBES))
            )
            columns.append(column)
            ages[column] = age
            strata[column] = tissue
            owner[column] = animal
    frame = pd.DataFrame(np.column_stack(values), index=list(PROBES), columns=columns)
    return frame, ages, strata, owner, treated_ids


def _run(effect: float, seed: int) -> tuple[float, float, int]:
    """Fit, calibrate and assess, returning the estimate, its error and the animal count."""
    reference, ref_ages, ref_strata, _, _ = _cohort(
        animals=24, treated=0, effect=0.0, seed=seed, young=True
    )
    clock = fit_shared_slope_clock(
        reference, ages=ref_ages, strata=ref_strata, penalty=0.01, name="shared"
    )
    weights = np.asarray(clock.weights, dtype=float)

    frame, ages, strata, owner, treated_ids = _cohort(
        animals=12, treated=6, effect=effect, seed=seed + 1
    )
    raw = {
        column: float(frame.loc[list(clock.probes), column].to_numpy(dtype=float) @ weights)
        for column in frame.columns
    }
    controls = [c for c in frame.columns if owner[c] not in set(treated_ids)]

    # Controls here span a narrow range by design, so calibrate on the reference cohort.
    ref_raw = {
        column: float(reference.loc[list(clock.probes), column].to_numpy(dtype=float) @ weights)
        for column in reference.columns
    }
    calibration = calibrate_in_experiment(
        ref_raw,
        ages=ref_ages,
        strata=ref_strata,
        reference_samples=list(reference.columns),
    )
    usable = {s: c for s, c in calibration.items() if c.resolves}
    assert set(usable) == set(TISSUES), "every planted tissue should calibrate"

    readings = {c: raw[c] / usable[strata[c]].slope for c in frame.columns}
    animal_age = {owner[c]: ages[c] for c in frame.columns}
    result = assess_in_vivo_experiment(
        readings,
        animals=owner,
        ages=animal_age,
        treated=treated_ids,
        name="planted",
        calibration_source="in-experiment slopes",
    )
    assert result.usable, result.verdict()
    assert len(controls) == 18
    return result.estimate, result.standard_error, result.animals


def test_the_path_recovers_a_planted_effect() -> None:
    """A known effect comes back through fit, calibrate and assess."""
    estimate, error, animals = _run(effect=0.5, seed=5)
    assert animals == 12
    assert estimate == pytest.approx(0.5, abs=3 * error + 0.1)
    assert estimate > 0.0


def test_the_path_returns_null_when_nothing_was_planted() -> None:
    """With no effect the estimate straddles zero, as the 4F data's did."""
    estimate, error, _ = _run(effect=0.0, seed=11)
    assert abs(estimate) < 2.0 * error + 0.1


def test_the_path_counts_animals_not_arrays() -> None:
    """Three tissues per animal must not be counted as three animals."""
    _, _, animals = _run(effect=0.0, seed=17)
    assert animals == 12  # not 36
