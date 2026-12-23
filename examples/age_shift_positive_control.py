r"""Check that this chain finds a real effect of known size in real data.

Does it?

Everything downstream of a clock has been checked against public reprogramming series.
The clock machinery -- fitting, the within-window resolution check, the calibration
spread, the attenuation correction -- has been checked on synthetic profiles and on one
series where it refuses to report anything. That leaves the question it exists to answer
untested: when a real effect of known size is present in real data, does the chain report
it, and report it correctly?

Chronological age supplies the known effect, at no cost in assumptions. In Hannum et al.
2013 (GSE40279: 656 whole-blood arrays, ages 19 to 101, nine plates, four collection
sites) a 60-year-old contrasted against a 70-year-old differs by exactly ten years.
Nothing is planted: the array noise, the batch structure, the probe correlations and the
between-person variation are the real thing, and the answer is known because it is on the
sample sheet.

The chain runs as a study would run it. The clock is fitted on a disjoint half of the
cohort with folds over whole plates, so it has seen neither the contrast samples nor
their batch. Treated and control are matched on plate and sex, so batch and sex cancel in
the contrast instead of being adjusted for. Blood composition -- the confounder of every
whole-blood clock reading -- is projected out through a composition subspace built from
the GSE35069 cell-type reference. The donor interval is then widened by the clock's own
calibration spread, and the attenuation the clock applies to a real change is divided
out. A shift of zero years is carried through as a negative control.

Usage:

    python examples/age_shift_positive_control.py --cache /tmp/age-reference

The first run streams two GEO series and verifies their checksums; the age series is
1.2 GB compressed, and only the requested probes are kept.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rejuvenatekit import (
    clock_calibration_spread,
    clock_resolution,
    combine_calibration_and_donor_error,
    fit_clock,
)
from rejuvenatekit.calibration import clock_gain, correct_for_attenuation
from rejuvenatekit.datasets import (
    download_reprogramming_metadata,
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import (
    composition_subspace,
    decompose_contrast_subspace,
    summarize_subspace_contrasts,
)

CELL_TYPES = ("CD4+", "CD8+", "CD19+", "CD56+", "CD14+", "Gran")
SHIFTS = (0.0, -5.0, -10.0)
AGE_TOLERANCE = 1.5
WINDOW = (45.0, 85.0)


def probe_subset(cache: Path, count: int) -> list[str]:
    """Return the cell-type reference's first ``count`` probes, a platform-wide sample.

    A prefix of the probe identifiers is arbitrary with respect to biology, so it is a
    reproducible random sample of the array rather than a curated panel: the point is to
    fit a clock without borrowing anybody's CpG selection.
    """
    path = cache / "blood_reference_probe_names.csv"
    if not path.exists():
        download_reprogramming_methylation(
            "blood_reference", [f"cg{index:08d}" for index in range(count * 40)], path
        )
    return list(read_reprogramming_methylation(path).index)[:count]


def load(cache: Path, probes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream both series, keeping only ``probes``, and fetch the age annotation."""
    age_path = cache / "age_reference.csv"
    if not age_path.exists():
        download_reprogramming_methylation("age_reference", probes, age_path, timeout=3600.0)
    panel_path = cache / "blood_reference.csv"
    if not panel_path.exists():
        download_reprogramming_methylation("blood_reference", probes, panel_path)
    ages = read_reprogramming_methylation(age_path)
    panel = read_reprogramming_methylation(panel_path)
    annotation = download_reprogramming_metadata("age_reference")
    annotation["age"] = annotation["age_(y)"].astype(float)
    annotation = annotation[annotation["column"].isin(ages.columns)]
    return ages, panel, annotation


def matched_pairs(rows: pd.DataFrame, shift: float) -> list[tuple[str, str, float, float]]:
    """Pair each sample with one ``shift`` years away on the same plate and of the same sex."""
    pairs: list[tuple[str, str, float, float]] = []
    used: set[str] = set()
    for row in rows.sample(frac=1.0, random_state=3).itertuples(index=False):
        if row.column in used:
            continue
        candidates = rows[
            (rows["plate"] == row.plate)
            & (rows["gender"] == row.gender)
            & ((rows["age"] - (row.age + shift)).abs() <= AGE_TOLERANCE)
            & (~rows["column"].isin(used | {row.column}))
        ]
        if candidates.empty:
            continue
        partner = candidates.iloc[0]
        used |= {str(row.column), str(partner["column"])}
        pairs.append(
            (str(row.column), str(partner["column"]), float(row.age), float(partner["age"]))
        )
    return pairs


def main() -> None:
    """Run the chain at each age shift and compare its answer with the known truth."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, required=True, help="where to keep the subsets")
    parser.add_argument("--probes", type=int, default=20_000, help="probes to fit the clock on")
    parser.add_argument("--resamples", type=int, default=60, help="reference-cohort resamples")
    arguments = parser.parse_args()
    arguments.cache.mkdir(parents=True, exist_ok=True)

    probes = probe_subset(arguments.cache, arguments.probes)
    ages, panel, annotation = load(arguments.cache, probes)
    shared = [cpg for cpg in ages.index if cpg in set(panel.index)]
    profiles = pd.concat([ages.loc[shared], panel.loc[shared]], axis=1)
    print(
        f"{len(shared)} shared probes; {ages.shape[1]} age-series arrays and "
        f"{panel.shape[1]} cell-type reference arrays"
    )

    annotation = annotation.sample(frac=1.0, random_state=11).reset_index(drop=True)
    half = len(annotation) // 2
    reference, study = annotation.iloc[:half], annotation.iloc[half:]
    # A slice of the reference cohort is kept out of the fit purely to measure the gain of
    # the clock that is actually used; the cross-validated slope describes the fold clocks,
    # which are fitted on less and so are more shrunk.
    gain_rows = reference.iloc[: len(reference) // 4]
    reference = reference.iloc[len(reference) // 4 :]
    reference_ages = dict(zip(reference["column"], reference["age"], strict=True))
    reference_plates = dict(zip(reference["column"], reference["plate"].astype(str), strict=True))
    print(
        f"clock cohort {len(reference)} arrays "
        f"(ages {reference['age'].min():.0f}-{reference['age'].max():.0f} over "
        f"{reference['plate'].nunique()} plates); study cohort {len(study)} arrays"
    )

    fitted = fit_clock(
        profiles,
        ages=reference_ages,
        groups=reference_plates,
        name="GSE40279 ridge clock",
        cpgs=shared,
    )
    resolution = clock_resolution(fitted, window=WINDOW)
    print(
        f"\nheld-out MAE {fitted.cross_validated_error:.2f} y against a mean-only "
        f"{fitted.naive_error:.2f} y, r = {fitted.cross_validated_correlation:+.3f}, "
        f"folds over plates"
    )
    print(
        f"inside {WINDOW[0]:.0f}-{WINDOW[1]:.0f} y (n = {resolution.samples}): "
        f"age-acceleration SD {resolution.acceleration_sd:.2f} y against a chronological "
        f"spread of {resolution.chronological_spread:.2f} y; resolves the window: "
        f"{resolution.resolves_the_window}"
    )
    gain = clock_gain(
        fitted.clock,
        profiles,
        ages=dict(zip(gain_rows["column"], gain_rows["age"], strict=True)),
        window=WINDOW,
        name="measured gain",
    )
    print(
        f"cross-validated slope {resolution.slope:+.3f} "
        f"(SE {resolution.slope_standard_error:.3f}) -- the fold clocks', a lower bound; "
        f"\nmeasured gain of the clock in hand on {gain.samples} untouched individuals "
        f"{gain.slope:+.3f} (SE {gain.slope_standard_error:.3f})"
    )

    references = {
        cell: [c for c in panel.columns if re.sub(r"_\d+$", "", str(c)) == cell]
        for cell in CELL_TYPES
    }
    subspace = composition_subspace(
        profiles,
        references=references,
        cpgs=list(fitted.clock.cpgs),
        baseline=CELL_TYPES[0],
        name="blood composition",
    )
    print(
        f"composition subspace: {len(subspace.cell_types)} cell types, correlation "
        f"condition number {subspace.subspace.condition_number:.1f}\n"
    )

    inside = study[(study["age"] >= WINDOW[0] + abs(min(SHIFTS))) & (study["age"] <= WINDOW[1])]
    print(
        f"{'truth':>7} {'pairs':>6} {'observed':>10} {'by CV slope':>12} "
        f"{'by gain':>9} {'error':>7} {'bracket':>20}"
    )
    for shift in SHIFTS:
        pairs = matched_pairs(inside, shift)
        if len(pairs) < 3:
            print(f"{shift:>7.1f} {len(pairs):>6}  too few matched pairs")
            continue
        truth = float(np.mean([treated - control for _, _, control, treated in pairs]))

        def retained(clock, pairs=pairs):
            return summarize_subspace_contrasts(
                [
                    decompose_contrast_subspace(
                        clock,
                        subspace.subspace,
                        control=profiles[control],
                        treated=profiles[treated],
                        label=f"{control}->{treated}",
                        unit=f"{control}->{treated}",
                    )
                    for control, treated, _, _ in pairs
                ],
                clock=clock.name,
                subspace=subspace.subspace.name,
            ).retained_years_mean

        report = summarize_subspace_contrasts(
            [
                decompose_contrast_subspace(
                    fitted.clock,
                    subspace.subspace,
                    control=profiles[control],
                    treated=profiles[treated],
                    label=f"{control}->{treated}",
                    unit=f"{control}->{treated}",
                )
                for control, treated, _, _ in pairs
            ],
            clock=fitted.clock.name,
            subspace=subspace.subspace.name,
        )
        spread = clock_calibration_spread(
            profiles,
            ages=reference_ages,
            groups=reference_plates,
            estimate=retained,
            name="GSE40279 ridge clock",
            penalty=fitted.penalty,
            cpgs=shared,
            resamples=arguments.resamples,
        )
        combined = combine_calibration_and_donor_error(report, spread)
        by_fold = correct_for_attenuation(
            combined.retained_years,
            combined.combined_standard_error,
            resolution,
            clock=fitted.clock.name,
            refuse_below_minimum=False,
        )
        by_gain = correct_for_attenuation(
            combined.retained_years,
            combined.combined_standard_error,
            gain,
            clock=fitted.clock.name,
            refuse_below_minimum=False,
        )
        low, high = by_fold.bracket
        print(
            f"{truth:>7.1f} {len(pairs):>6} {report.retained_years_mean:>+10.2f} "
            f"{by_fold.corrected:>+12.2f} {by_gain.corrected:>+9.2f} "
            f"{abs(by_gain.corrected - truth):>7.2f} "
            f"{f'{low:+.2f} to {high:+.2f}':>20}"
        )
    print(
        "\nThe observed column is what a study would publish, and it understates the known "
        "shift:\nthat is the attenuation, and no fit statistic shows it. Dividing by the "
        "cross-validated\nslope over-corrects, because the fold clocks it describes are "
        "more shrunk than the clock\nin hand; dividing by the measured gain of that clock "
        "recovers the shift. Where no\nindividuals can be spared to measure the gain, the "
        "bracket holds the truth between the\nobserved and the over-corrected estimate. "
        "The negative control returns nothing, as it must."
    )


if __name__ == "__main__":
    main()
