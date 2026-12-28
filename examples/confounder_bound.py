"""What an unmeasured direction would have to be to erase a retained-rejuvenation claim.

A subspace decomposition splits a clock change into what the measured identity directions
explain and what is left over, and reports the left-over part as retained rejuvenation. A
direction nobody measured lands in that part in full, which is normally conceded as a
caveat and left there. It does not have to be: the retained term is a fixed linear
functional of the contrast, so the smallest hidden direction that erases it has a closed
form, and the closed form can be checked by injecting it and rerunning the decomposition.

This script needs no download. It builds a 353-CpG clock, a three-direction identity
subspace measured from reference arrays with realistic array noise, and a contrast with a
known retained effect, then reports:

1. the smallest unmeasured direction that erases the retained reading, in units of array
   noise and as a share of the movement the subspace does not explain;
2. the check that injecting it does erase the reading and that nine tenths of it does not;
3. which of several named candidate directions is the cheapest way to lose the result; and
4. what a reference arm would have had to be to see a direction that large.

Usage::

    python examples/confounder_bound.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rejuvenatekit.confounding import (
    assert_retained_survives_confounding,
    bound_unmeasured_confounding,
    confounder_detectability,
    rank_candidate_confounders,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    decompose_contrast_subspace,
    identity_subspace,
)

PROBES = tuple(f"cg{index:08d}" for index in range(353))
ASSAY_NOISE = 0.015
RETAINED_YEARS = 1.0


def build_study(
    seed: int = 97,
) -> tuple[LinearClock, object, pd.Series, pd.Series, pd.DataFrame]:
    """Build a clock, an identity subspace, a contrast and some candidate directions."""
    generator = np.random.default_rng(seed)
    weights = generator.normal(0.0, 0.05, len(PROBES))
    clock = LinearClock(
        name="353-CpG linear clock",
        coefficients=tuple(zip(PROBES, (float(value) for value in weights), strict=True)),
    )
    origin = generator.uniform(0.3, 0.7, len(PROBES))
    directions = {
        "pluripotency": generator.normal(0.0, 0.08, len(PROBES)),
        "culture duration": generator.normal(0.0, 0.05, len(PROBES)),
        "vector exposure": generator.normal(0.0, 0.04, len(PROBES)),
    }
    columns: dict[str, np.ndarray] = {}
    specification: list[dict[str, object]] = []
    for name, vector in directions.items():
        origins = [f"{name}-origin{index}" for index in range(3)]
        targets = [f"{name}-target{index}" for index in range(3)]
        for column in origins:
            columns[column] = origin + generator.normal(0.0, ASSAY_NOISE, len(PROBES))
        for column in targets:
            columns[column] = origin + vector + generator.normal(0.0, ASSAY_NOISE, len(PROBES))
        specification.append({"name": name, "origin": origins, "target": targets})
    columns["replicate-a"] = origin + generator.normal(0.0, ASSAY_NOISE, len(PROBES))
    columns["replicate-b"] = origin + generator.normal(0.0, ASSAY_NOISE, len(PROBES))
    profiles = pd.DataFrame(columns, index=list(PROBES))
    subspace = identity_subspace(
        profiles,
        directions=specification,
        cpgs=clock.cpgs,
        replicate_pairs=[("replicate-a", "replicate-b")],
    )

    basis = np.column_stack(list(directions.values()))

    def off_subspace(vector: np.ndarray) -> np.ndarray:
        return vector - basis @ np.linalg.lstsq(basis, vector, rcond=None)[0]

    readable = off_subspace(weights)
    unit = readable / float(np.linalg.norm(readable))
    extra = off_subspace(generator.normal(0.0, 0.03, len(PROBES)))
    extra -= unit * float(unit @ extra)
    extra += unit * (RETAINED_YEARS / float(np.linalg.norm(readable)))
    moved = (
        origin
        + 0.2 * directions["pluripotency"]
        + 0.3 * directions["culture duration"]
        + 0.1 * directions["vector exposure"]
        + extra
    )
    # Directions a reviewer might name, none of them measured in this study. The first
    # two are scaled to the magnitude they would have between two real reference states.
    candidates = pd.DataFrame(
        {
            "proliferation rate": off_subspace(generator.normal(0.0, 0.02, len(PROBES))),
            "immune cell composition": off_subspace(generator.normal(0.0, 0.03, len(PROBES))),
            "selection for transfected cells": off_subspace(
                generator.normal(0.0, 0.01, len(PROBES))
            ),
        },
        index=list(PROBES),
    )
    control = pd.Series(origin, index=list(PROBES))
    treated = pd.Series(moved, index=list(PROBES))
    return clock, subspace, control, treated, candidates


def main() -> None:
    """Report the bound, its verification, the candidate ranking and the arm it needs."""
    clock, subspace, control, treated, candidates = build_study()
    split = decompose_contrast_subspace(
        clock,
        subspace,
        control=control,
        treated=treated,
        label="day 15",
        unit="contrast",
    )
    bound = bound_unmeasured_confounding(
        clock, subspace, control=control, treated=treated, label="day 15"
    )
    print("Decomposition")
    print(f"  total                   {split.total_years:+.3f} y")
    print(f"  identity-attributable   {split.identity_years:+.3f} y")
    print(f"  retained                {split.retained_years:+.3f} y")

    print("\nSmallest unmeasured direction that erases the retained reading")
    print(f"  required displacement   {bound.required_norm_unmeasured:.4f} (beta-value norm)")
    print(f"  per CpG, root mean square {bound.rms_per_cpg:.5f}")
    print(f"  as a multiple of array noise {bound.noise_multiple:.2f}x")
    share = bound.share_of_unexplained
    print(f"  as a share of unexplained movement {share:.1%}" if share else "")
    print(f"  alignment with the clock's own weights {bound.cosine_with_clock:+.3f}")

    print("\nCheck: inject it and rerun the decomposition")
    for factor in (1.0, 0.9):
        corrected = treated - bound.as_series() * bound.required_norm_unmeasured * factor
        rerun = decompose_contrast_subspace(
            clock,
            subspace,
            control=control,
            treated=corrected,
            label="day 15",
            unit="contrast",
        )
        # Normalise a signed zero: the residual is a floating-point artefact whose sign
        # varies by platform, and "-0.0000 y" would read as a direction it does not have.
        reading = 0.0 if abs(rerun.retained_years) < 5e-5 else rerun.retained_years
        print(f"  at {factor:.1f}x the bound, retained {reading:+.4f} y")

    ranking = rank_candidate_confounders(
        clock,
        subspace,
        control=control,
        treated=treated,
        candidates=candidates,
        label="day 15",
    )
    print("\nNamed candidates, cheapest first")
    for candidate in ranking.candidates:
        print(
            f"  {candidate.name:34s} {candidate.multiple_of_supplied:7.2f}x its own magnitude"
            f"  (reaches the retained term at {candidate.retained_share:+.2f})"
        )
    print(f"  any mixture of the three       {ranking.jointly_required_norm:7.4f}")
    print(f"  the three span {ranking.span_coverage:.1%} of the worst case")

    print("\nWhat a reference arm would have to be to see it, searching blind")
    for arm in (2, 3, 5, 10):
        power = confounder_detectability(
            bound,
            control_samples=arm,
            treated_samples=arm,
            alpha=0.05 / len(PROBES),
        ).power
        print(f"  {arm:2d} per arm   power {power:.3f}")

    print("\nThe gate")
    try:
        assert_retained_survives_confounding(bound, minimum_noise_multiple=1.0)
    except ValueError as error:
        print(f"  refused: {error}")
    else:
        print("  passes: the erasing direction is larger than the array's own noise")


if __name__ == "__main__":
    main()
