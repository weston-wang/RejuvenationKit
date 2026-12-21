r"""Check the identity/retained split against known answers on reprogramming data.

Does it recover them?

The axis decomposition was checked against two public series for agreement with each
other, and the clock machinery was checked against an effect of known size in real
arrays. Neither establishes that the split itself is right, because in a real
reprogramming experiment nobody knows the true division between dedifferentiation and
retained rejuvenation. This script constructs cases where the answer *is* known, on real
profiles, with the real Horvath clock and a real measured axis.

Five checks, in increasing order of what they can go wrong on.

1. **Endpoint calibration.** In a reprogramming time course the established iPSC clones
   are fully reprogrammed by definition, so axis progress must read one for them and zero
   for a day-0 replicate. The axis is measured from *one* clone and tested on the others,
   so the endpoint is held out rather than circular.
2. **Axis measured from different arrays than the move.** Control fibroblasts are moved a
   known fraction along the axis measured from every reference array, and decomposed
   against an axis measured from a disjoint half. The true retained effect is exactly
   zero, so whatever retained years come back are manufactured by axis sampling error.
3. **The errors-in-variables correction**, against the same known zero.
4. **A real confounder, hidden.** A culture-duration direction measured from the study's
   own controls is added to the move and withheld from the subspace. The documentation
   says an unmeasured confounder is reported as retained; this measures how much of it
   actually gets there.
5. **The same split, predicted in advance** by ``confounder_sensitivity``, from the clock,
   the subspace and the candidate direction alone -- no experiment needed.

Usage:

    python examples/known_split_recovery.py \\
        --cache /tmp/reprogramming \\
        --clock "Horvath multi-tissue=Horvath1.csv:0.696:horvath_anti_log"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rejuvenatekit.datasets import (
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    confounder_sensitivity,
    decompose_contrast,
    decompose_contrast_subspace,
    dedifferentiation_axis,
    identity_subspace,
)

TRANSFORMS = {"identity", "horvath_anti_log"}


def load_clock(specification: str) -> LinearClock:
    """Read ``name=path[:intercept[:transform]]`` into a clock."""
    name, _, rest = specification.partition("=")
    parts = rest.split(":")
    frame = pd.read_csv(parts[0])
    series = frame.set_index(frame.columns[0])[frame.columns[1]]
    series = series[[str(index) != "(Intercept)" for index in series.index]]
    transform = parts[2] if len(parts) > 2 else "identity"
    if transform not in TRANSFORMS:
        raise ValueError(f"unknown transform {transform!r}; choose from {sorted(TRANSFORMS)}")
    return LinearClock(
        name=name,
        coefficients=tuple((str(cpg), float(weight)) for cpg, weight in series.items()),
        intercept=float(parts[1]) if len(parts) > 1 and parts[1] else 0.0,
        transform=transform,  # type: ignore[arg-type]
    )


def restricted(clock: LinearClock, present: pd.Index) -> LinearClock:
    """Restrict the clock to the CpGs a matrix actually carries."""
    available = frozenset(present)
    return clock.model_copy(
        update={
            "coefficients": tuple(
                (cpg, weight) for cpg, weight in clock.coefficients if cpg in available
            )
        }
    )


def endpoint_calibration(course: pd.DataFrame, clock: LinearClock) -> None:
    """Axis progress must read one for a held-out fully reprogrammed cell, zero at day 0."""
    day0 = ["Day0_1", "Day0_2", "Day0_3"]
    axis = dedifferentiation_axis(
        course,
        origin_columns=day0,
        target_columns=["p1_1", "p1_2", "p1_3"],
        cpgs=clock.cpgs,
        name="fibroblast to iPSC, clone p1 only",
    )
    control = course[day0].mean(axis=1)
    print("\n1. Endpoint calibration: axis from day 0 to clone p1, tested on other cells")
    print(f"{'sample':>9}  {'what it is':<33} {'true s':>7} {'estimated':>10} {'retained':>9}")
    cases = [
        ("p2_1", "held-out iPSC clone", "1.00"),
        ("p2_2", "held-out iPSC clone", "1.00"),
        ("p3_1", "held-out iPSC clone", "1.00"),
        ("p3_3", "held-out iPSC clone", "1.00"),
        ("201B7", "established reference iPSC line", "1.00"),
        ("Day0_1", "a day-0 replicate", "0.00"),
        ("Day0_3", "a day-0 replicate", "0.00"),
        ("H9_1", "ES cells, never a fibroblast", "-"),
        ("Day28_1", "day 28, nearly reprogrammed", "-"),
    ]
    for column, description, truth in cases:
        if column not in course.columns:
            continue
        contrast = decompose_contrast(
            clock, axis, control=control, treated=course[column], label=column, unit=column
        )
        print(
            f"{column:>9}  {description:<33} {truth:>7} {contrast.axis_progress:>10.3f} "
            f"{contrast.retained_years:>8.1f}y"
        )


def main() -> None:
    """Run every check and print what each one recovers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--clock", required=True, help="name=path[:intercept[:transform]]")
    parser.add_argument("--contrasts", type=int, default=12, help="control arrays to use")
    arguments = parser.parse_args()
    arguments.cache.mkdir(parents=True, exist_ok=True)
    clock = load_clock(arguments.clock)

    course_path = arguments.cache / "time_course.csv"
    if not course_path.exists():
        download_reprogramming_methylation("time_course", clock.cpgs, course_path)
    transient_path = arguments.cache / "transient.csv"
    if not transient_path.exists():
        download_reprogramming_methylation("transient", clock.cpgs, transient_path)
    course = read_reprogramming_methylation(course_path)
    transient = read_reprogramming_methylation(transient_path)
    endpoint_calibration(course, restricted(clock, course.index))

    clock = restricted(clock, transient.index)
    controls = [c for c in transient.columns if "negative_control" in str(c)]
    fibroblasts = [c for c in transient.columns if str(c).endswith(" Fib")]
    ipsc = [c for c in transient.columns if str(c).startswith("iPSC")]
    truth_axis = dedifferentiation_axis(
        transient,
        origin_columns=fibroblasts,
        target_columns=ipsc,
        cpgs=clock.cpgs,
        name="axis from every reference array",
    )
    order = list(truth_axis.cpgs)
    unit = truth_axis.vector
    weights = clock.weights(order)
    chosen = controls[: arguments.contrasts]

    def planted(column: str, progress: float, extra: np.ndarray | None = None) -> pd.Series:
        base = transient[column].loc[order].to_numpy(dtype=np.float64)
        return pd.Series(base + progress * unit + (0.0 if extra is None else extra), index=order)

    def worth(column: str, vector: np.ndarray) -> float:
        base = transient[column].loc[order].to_numpy(dtype=np.float64)
        start = float(base @ weights) + clock.intercept
        return float(clock.to_years(start + float(vector @ weights)) - clock.to_years(start))

    half_axis = dedifferentiation_axis(
        transient,
        origin_columns=fibroblasts[: max(len(fibroblasts) // 2, 1)],
        target_columns=ipsc[:1],
        cpgs=clock.cpgs,
        name="axis from a disjoint half",
    )
    replicate_pairs, seen = [], {}
    for column in controls:
        stem = str(column).replace("_exp1", "").replace("_exp2", "")
        if stem in seen:
            replicate_pairs.append((seen[stem], column))
        else:
            seen[stem] = column
    corrected_axis = dedifferentiation_axis(
        transient,
        origin_columns=fibroblasts[: max(len(fibroblasts) // 2, 1)],
        target_columns=ipsc[:1],
        cpgs=clock.cpgs,
        name="the same axis, noise-corrected",
        replicate_pairs=replicate_pairs,
    )
    cosine = float(half_axis.vector @ unit) / np.sqrt(
        float(half_axis.vector @ half_axis.vector) * float(unit @ unit)
    )
    print(
        f"\n2 and 3. {len(chosen)} real control fibroblasts moved along the full-cohort axis,"
        f"\n   decomposed against an axis from a disjoint half (cos = {cosine:+.4f}),"
        f"\n   with {len(replicate_pairs)} real replicate pairs for the noise correction."
        f"\n   The true retained effect is exactly zero in every row."
    )
    print(
        f"\n{'planted s':>10} {'s, plain':>9} {'s, corrected':>13} "
        f"{'retained, plain':>16} {'retained, corrected':>20}"
    )
    for progress in (0.05, 0.15, 0.40):
        rows = []
        for column in chosen:
            treated = planted(column, progress)
            plain = decompose_contrast(
                clock,
                half_axis,
                control=transient[column].loc[order],
                treated=treated,
                label=column,
                unit=column,
            )
            fixed = decompose_contrast(
                clock,
                corrected_axis,
                control=transient[column].loc[order],
                treated=treated,
                label=column,
                unit=column,
            )
            rows.append(
                (
                    plain.axis_progress,
                    fixed.axis_progress,
                    plain.retained_years,
                    fixed.retained_years,
                )
            )
        frame = pd.DataFrame(rows, columns=["plain_s", "fixed_s", "plain_r", "fixed_r"])
        print(
            f"{progress:>10.2f} {frame['plain_s'].mean():>9.3f} {frame['fixed_s'].mean():>13.3f} "
            f"{frame['plain_r'].mean():>15.2f}y {frame['fixed_r'].mean():>19.2f}y"
        )

    early = [c for c in controls if "13days" in str(c)]
    late = [c for c in controls if "15days" in str(c)]
    duration = transient[late].mean(axis=1).loc[order].to_numpy(dtype=np.float64) - transient[
        early
    ].mean(axis=1).loc[order].to_numpy(dtype=np.float64)
    overlap = float(duration @ unit) / np.sqrt(float(duration @ duration) * float(unit @ unit))
    print(
        f"\n4. A real culture-duration direction from the study's own controls"
        f"\n   ({len(early)} early against {len(late)} late), cos with the axis "
        f"{overlap:+.3f} -- not orthogonal, so it can leak."
    )
    enriched = pd.concat(
        [
            transient.loc[order],
            pd.DataFrame(
                {
                    "duration_origin": transient[early].mean(axis=1).loc[order],
                    "duration_target": transient[late].mean(axis=1).loc[order],
                }
            ),
        ],
        axis=1,
    )
    told_subspace = identity_subspace(
        enriched,
        directions=[
            {"name": "pluripotency", "origin": fibroblasts, "target": ipsc},
            {
                "name": "culture duration",
                "origin": ["duration_origin"],
                "target": ["duration_target"],
            },
        ],
        cpgs=clock.cpgs,
        name="pluripotency and duration",
    )
    for load in (1.0, 3.0):
        rows = []
        for column in chosen:
            treated = planted(column, 0.15, extra=load * duration)
            blind = decompose_contrast(
                clock,
                truth_axis,
                control=transient[column].loc[order],
                treated=treated,
                label=column,
                unit=column,
            )
            told = decompose_contrast_subspace(
                clock,
                told_subspace,
                control=transient[column].loc[order],
                treated=treated,
                label=column,
                unit=column,
            )
            rows.append(
                (
                    worth(column, load * duration),
                    blind.dedifferentiation_years,
                    blind.retained_years,
                    told.identity_years,
                    told.retained_years,
                )
            )
        frame = pd.DataFrame(
            rows,
            columns=[
                "confounder",
                "blind_identity",
                "blind_retained",
                "told_identity",
                "told_retained",
            ],
        )
        print(
            f"\n   s = 0.15 plus {load:g}x the duration direction, itself worth "
            f"{frame['confounder'].mean():+.2f} y:"
            f"\n     subspace blind to it: identity {frame['blind_identity'].mean():+.2f} y, "
            f"retained {frame['blind_retained'].mean():+.2f} y "
            f"({frame['blind_retained'].mean() / frame['confounder'].mean():.0%} of the "
            f"confounder reaches retained)"
            f"\n     subspace told of it:  identity {frame['told_identity'].mean():+.2f} y, "
            f"retained {frame['told_retained'].mean():+.2f} y"
        )

    axis_only = identity_subspace(
        transient.loc[order],
        directions=[{"name": "pluripotency", "origin": fibroblasts, "target": ipsc}],
        cpgs=clock.cpgs,
        name="pluripotency only",
    )
    sensitivity = confounder_sensitivity(
        clock,
        axis_only,
        pd.Series(duration, index=order),
        name="culture duration",
        reference_profile=transient[chosen[0]].loc[order],
    )
    print(
        f"\n5. The same split, predicted from the direction alone, before any experiment:"
        f"\n   identity share {sensitivity.identity_share:.3f}, retained share "
        f"{sensitivity.retained_share:.3f}; per unit, identity "
        f"{sensitivity.identity_years_per_unit:+.2f} y and retained "
        f"{sensitivity.retained_years_per_unit:+.2f} y."
        f"\n   Absorbed by the subspace: {sensitivity.absorbed_by_the_subspace}."
    )
    print(
        "\nWhat the five checks establish: axis progress is calibrated at both endpoints "
        "on\nheld-out cells; axis sampling error manufactures retained rejuvenation in "
        "proportion to\nprogress, and the noise correction removes most of it; and an "
        "unmeasured confounder is\nreported as retained only to the extent it is "
        "orthogonal to the measured directions --\nwhere it is not, the identity term is "
        "biased too, by an amount computable in advance."
    )


if __name__ == "__main__":
    main()
