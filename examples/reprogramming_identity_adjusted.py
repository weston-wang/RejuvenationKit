"""Identity-adjusted rejuvenation in partial reprogramming (Gill et al. 2022).

Reproduces the table in ``docs/reprogramming.md``: how much of the methylation-clock drop
during continuous and transient reprogramming is attributable to movement toward
pluripotency, and how much survives as identity-retained age reversal.

Clock coefficients are not shipped with RejuvenateKit. Supply one CSV per clock with a
CpG identifier in the first column and a weight in the second, for example the files in
``biolearn/data`` or the coefficient tables of the clocks' own publications.

    python examples/reprogramming_identity_adjusted.py \
        --cache ~/.cache/rejuvenatekit/gse165 \
        --clock "Horvath multi-tissue=Horvath1.csv:0.696:horvath_anti_log" \
        --clock "PhenoAge=PhenoAge.csv:0:identity"

Both matrices stream from GEO, keeping only the clock CpGs, so the cache holds a few
hundred kilobytes rather than 530 MB per file.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from rejuvenatekit.datasets import (
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    ReprogrammingContrast,
    SubspaceContrast,
    clock_exposure,
    contrasts_from_frame,
    contrasts_from_frame_subspace,
    control_subspace,
    decompose_contrasts_held_out_controls,
    dedifferentiation_axis,
    donors_needed_for_retained_rejuvenation,
    identity_subspace,
    recommend_induction_window,
    summarize_retained_rejuvenation,
    summarize_subspace_contrasts,
)


def parse_clock(specification: str) -> tuple[str, Path, float, str]:
    """Parse ``name=path[:intercept[:transform]]``."""
    name, _, rest = specification.partition("=")
    if not name or not rest:
        raise argparse.ArgumentTypeError(
            f"expected name=path[:intercept[:transform]], got {specification!r}"
        )
    parts = rest.split(":")
    path = Path(parts[0]).expanduser()
    intercept = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
    transform = parts[2] if len(parts) > 2 and parts[2] else "identity"
    return name, path, intercept, transform


def load_clock(name: str, path: Path, intercept: float, transform: str) -> LinearClock:
    """Read CpG weights from a two-column CSV."""
    table = pd.read_csv(path)
    coefficients = {
        str(row.iloc[0]): float(row.iloc[1])
        for _, row in table.iterrows()
        if str(row.iloc[0]).startswith("cg")
    }
    if len(coefficients) < 2:
        raise ValueError(f"{path} holds fewer than two CpG coefficients")
    return LinearClock(
        name=name,
        coefficients=tuple(coefficients.items()),
        intercept=intercept,
        transform=transform,  # type: ignore[arg-type]
    )


def continuous_pairs(profiles: pd.DataFrame) -> list[dict[str, object]]:
    """SSEA4+ (reprogramming) against CD13+ (failing) from the same donor, day and well."""
    pairs: list[dict[str, object]] = []
    for column in profiles.columns:
        match = re.fullmatch(r"(\w+)_d(\d+)_SSEA4", str(column))
        if not match:
            continue
        control = f"{match.group(1)}_d{match.group(2)}_CD13"
        if control in profiles.columns:
            pairs.append(
                {
                    "treated": column,
                    "control": control,
                    "unit": match.group(1),
                    "duration": float(match.group(2)),
                    "label": str(column),
                }
            )
    return pairs


def transient_pairs(profiles: pd.DataFrame) -> list[dict[str, object]]:
    """Transiently reprogrammed cells against the matching untreated negative control."""
    pairs: list[dict[str, object]] = []
    for column in profiles.columns:
        match = re.match(r"(O\d)_transiently_reprogrammed_(\d+)days_exp(\d)", str(column))
        if not match:
            continue
        control = f"{match.group(1)}_negative_control_{match.group(2)}days_exp{match.group(3)}"
        if control in profiles.columns:
            pairs.append(
                {
                    "treated": column,
                    "control": control,
                    "unit": match.group(1),
                    "duration": float(match.group(2)),
                    "label": str(column),
                }
            )
    return pairs


def failed_to_reprogram(profiles: pd.DataFrame) -> list[str]:
    """Cells that received the protocol but did not reprogram."""
    return [
        str(column)
        for column in profiles.columns
        if re.match(r"O\d_failed_to_transiently_reprogram_\d+days_exp\d$", str(column))
    ]


def untreated_controls(profiles: pd.DataFrame) -> list[str]:
    """Untreated negative controls."""
    return [
        str(column)
        for column in profiles.columns
        if re.match(r"O\d_negative_control_\d+days_exp\d$", str(column))
    ]


def control_replicate_pairs(profiles: pd.DataFrame) -> list[tuple[str, str]]:
    """Negative controls measured twice for the same donor and duration."""
    pairs = []
    for column in profiles.columns:
        match = re.fullmatch(r"(O\d)_negative_control_(\d+)days_exp1", str(column))
        if not match:
            continue
        second = f"{match.group(1)}_negative_control_{match.group(2)}days_exp2"
        if second in profiles.columns:
            pairs.append((str(column), second))
    return pairs


def describe(
    title: str,
    contrasts: Sequence[ReprogrammingContrast],
    clock: LinearClock,
    axis_name: str,
) -> None:
    """Print one arm's donor-level summary."""
    report = summarize_retained_rejuvenation(contrasts, clock=clock.name, axis=axis_name)
    low, high = report.retained_years_interval
    progress_low, progress_high = report.axis_progress_interval
    share = report.share_attributable_to_axis
    print(f"  {title}: {len(contrasts)} contrasts, {len(report.units)} donors")
    print(
        f"    total {report.total_years_mean:+.1f} y, axis progress "
        f"{report.axis_progress_mean:.3f} ({progress_low:.3f} to {progress_high:.3f})"
    )
    print(
        f"    axis-attributable {report.dedifferentiation_years_mean:+.1f} y, retained "
        f"{report.retained_years_mean:+.1f} y ({low:+.1f} to {high:+.1f}), "
        f"p = {report.retained_years_p_value:.3f}"
        + (f", share from axis {share:.0%}" if share is not None else "")
    )


def describe_subspace(
    title: str, contrasts: Sequence[SubspaceContrast], clock: LinearClock, name: str
) -> None:
    """Print a subspace summary with its per-direction attributions."""
    report = summarize_subspace_contrasts(contrasts, clock=clock.name, subspace=name)
    low, high = report.retained_years_interval
    print(f"  {title}: {len(contrasts)} contrasts, {len(report.units)} donors")
    print(
        f"    total {report.total_years_mean:+.1f} y, identity-attributable "
        f"{report.dedifferentiation_years_mean:+.1f} y, retained "
        f"{report.retained_years_mean:+.1f} y ({low:+.1f} to {high:+.1f}), "
        f"p = {report.retained_years_p_value:.3f}"
    )
    progress = pd.DataFrame([dict(item.progress) for item in contrasts]).mean()
    years = pd.DataFrame([dict(item.attributable_years) for item in contrasts]).mean()
    for direction in progress.index:
        print(f"    {direction}: progress {progress[direction]:+.3f}, {years[direction]:+.2f} y")


def main() -> None:
    """Run the reanalysis for every clock given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory for filtered data")
    parser.add_argument(
        "--clock",
        action="append",
        required=True,
        type=parse_clock,
        help="name=path[:intercept[:transform]], repeatable",
    )
    parser.add_argument("--max-axis-progress", type=float, default=0.1)
    arguments = parser.parse_args()

    clocks = [load_clock(*specification) for specification in arguments.clock]
    cpgs = sorted({cpg for clock in clocks for cpg in clock.cpgs})
    paths = {}
    for arm in ("continuous", "transient"):
        target = arguments.cache / f"{arm}_clock_cpgs.csv"
        if not target.exists():
            print(f"streaming {arm} matrix from GEO, keeping {len(cpgs)} CpGs ...")
            download_reprogramming_methylation(arm, cpgs, target)
        paths[arm] = target
    continuous = read_reprogramming_methylation(paths["continuous"])
    transient = read_reprogramming_methylation(paths["transient"])

    fibroblasts = [c for c in transient.columns if str(c).endswith(" Fib")]
    ipsc = [c for c in transient.columns if str(c).startswith("iPSC")]
    if not fibroblasts or not ipsc:
        raise SystemExit("the transient series is missing fibroblast or iPSC samples")
    replicates = control_replicate_pairs(transient)

    for clock in clocks:
        shared = [cpg for cpg in clock.cpgs if cpg in transient.index and cpg in continuous.index]
        clock = clock.model_copy(
            update={
                "coefficients": tuple(
                    (cpg, value) for cpg, value in clock.coefficients if cpg in set(shared)
                )
            }
        )
        axis = dedifferentiation_axis(
            transient,
            origin_columns=fibroblasts,
            target_columns=ipsc,
            cpgs=clock.cpgs,
            replicate_pairs=replicates,
        )
        exposure = clock_exposure(
            clock, axis, reference_profile=transient[fibroblasts].mean(axis=1)
        )
        print(f"\n{clock.name}: {len(clock.cpgs)} CpGs on this array")
        print(
            f"  axis squared length {axis.raw_squared_norm:.3f} -> {axis.squared_norm:.3f} "
            f"after removing {axis.noise_variance_removed:.3f} of replicate noise"
        )
        print(
            f"  clock exposure: cos(w, u) = {exposure.cosine:+.3f}, complete reprogramming "
            f"= {exposure.full_transition_years:+.1f} y"
        )
        continuous_contrasts = contrasts_from_frame(
            clock, axis, continuous, continuous_pairs(continuous)
        )
        transient_contrasts = contrasts_from_frame(
            clock, axis, transient, transient_pairs(transient)
        )
        describe("continuous (SSEA4 vs CD13)", continuous_contrasts, clock, axis.name)
        describe("transient (MPTR vs control)", transient_contrasts, clock, axis.name)
        window = recommend_induction_window(
            continuous_contrasts, maximum_axis_progress=arguments.max_axis_progress
        )
        progress = ", ".join(
            f"day {duration:.0f}: {value:.3f}"
            for duration, value in zip(
                window.durations, window.axis_progress_by_duration, strict=True
            )
        )
        print(f"  continuous axis progress by duration -- {progress}")
        print(
            f"  last duration within a {arguments.max_axis_progress:.0%} ceiling: "
            f"{window.recommended_duration}, first exceeding: {window.first_exceeding_duration}"
        )
        candidates = [
            {
                "name": "pluripotency",
                "origin": fibroblasts,
                "target": ipsc,
            },
            {
                "name": "vector exposure",
                "origin": untreated_controls(transient),
                "target": failed_to_reprogram(transient),
            },
            {
                "name": "culture duration",
                "origin": [c for c in untreated_controls(transient) if "_10days_" in c],
                "target": [c for c in untreated_controls(transient) if "_17days_" in c],
            },
        ]
        while len(candidates) > 1:
            try:
                subspace = identity_subspace(
                    transient,
                    directions=candidates,
                    cpgs=clock.cpgs,
                    replicate_pairs=replicates,
                    name=" + ".join(str(item["name"]) for item in candidates),
                )
            except ValueError as error:
                print(f"  dropping a direction: {error}")
                candidates = candidates[:-1]
                continue
            print(
                f"  subspace {subspace.name}: correlation condition number "
                f"{subspace.condition_number:.2f}"
            )
            describe_subspace(
                "continuous, subspace",
                contrasts_from_frame_subspace(
                    clock, subspace, continuous, continuous_pairs(continuous)
                ),
                clock,
                subspace.name,
            )
            describe_subspace(
                "transient, subspace",
                contrasts_from_frame_subspace(
                    clock, subspace, transient, transient_pairs(transient)
                ),
                clock,
                subspace.name,
            )
            break

        controls = untreated_controls(transient)
        donors = {column: str(column)[:2] for column in controls}
        try:
            fit = control_subspace(
                transient,
                control_columns=controls,
                cpgs=clock.cpgs,
                replicate_pairs=replicates,
                group_labels=donors,
                null_draws=200,
            )
        except ValueError as error:
            print(f"  control subspace: {error}")
        else:
            print(
                f"  control subspace: rank {fit.rank} of {len(fit.squared_lengths)} components, "
                f"{fit.degrees_of_freedom} degrees of freedom"
            )
            for index, (length, threshold) in enumerate(
                zip(fit.squared_lengths, fit.null_thresholds, strict=True), start=1
            ):
                verdict = "kept" if index <= fit.rank + 1 else None
                if verdict is None:
                    continue
                print(
                    f"    component {index}: {length:.4f} against null 95% {threshold:.4f} "
                    f"({'kept' if index <= fit.rank else 'dropped'})"
                )
            describe_subspace(
                "transient, control subspace (in sample)",
                contrasts_from_frame_subspace(
                    clock, fit.subspace, transient, transient_pairs(transient)
                ),
                clock,
                fit.subspace.name,
            )
            describe_subspace(
                "transient, control subspace (control held out)",
                decompose_contrasts_held_out_controls(
                    clock,
                    transient,
                    transient_pairs(transient),
                    control_columns=controls,
                    cpgs=clock.cpgs,
                    replicate_pairs=replicates,
                    group_labels=donors,
                    null_draws=200,
                ),
                clock,
                "control subspace (control held out)",
            )

        spread = float(np.std([item.retained_years for item in transient_contrasts], ddof=1))
        donors = donors_needed_for_retained_rejuvenation(
            retained_years=-10.0, donor_standard_deviation=spread
        )
        print(
            f"  transient retained-years spread {spread:.1f} y; donors for 80% power at "
            f"-10 y: {donors}"
        )


if __name__ == "__main__":
    main()
