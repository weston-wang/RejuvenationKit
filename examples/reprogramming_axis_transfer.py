r"""Check a dedifferentiation axis against an independent dataset.

Measuring a fibroblast-to-iPSC axis costs reference arrays, so the practical question
for any programme adopting this decomposition is whether an axis measured elsewhere
will do. This example answers it with two public series that share nothing but the
platform: Gill et al. 2022 (GSE165179, Sendai OSKM, 2022) and Ohnuki et al. 2014
(GSE54848, retroviral OSKM, a day 0 to 28 time course ending in established iPSC
clones). It reports the agreement between the two independently measured axes, the
attenuation a borrowed axis predicts, and the whole Ohnuki time course decomposed
against each axis in turn.

Usage:

    python examples/reprogramming_axis_transfer.py \\
        --cache /tmp/reprogramming \\
        --clock "Horvath multi-tissue=Horvath1.csv:0.696:horvath_anti_log"

Clock coefficients are not shipped with RejuvenateKit; pass a CSV of CpG and weight
from ``biolearn``, ``pyaging`` or the clock's own publication.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from rejuvenatekit.datasets import (
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import (
    LinearClock,
    axis_agreement,
    clock_exposure,
    decompose_contrast,
    dedifferentiation_axis,
    recommend_induction_window,
)


def parse_clock(specification: str) -> tuple[str, Path, float, str]:
    """Parse ``name=path[:intercept[:transform]]``."""
    name, _, rest = specification.partition("=")
    if not name or not rest:
        raise argparse.ArgumentTypeError("expected name=path[:intercept[:transform]]")
    parts = rest.split(":")
    path = Path(parts[0])
    intercept = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
    transform = parts[2] if len(parts) > 2 and parts[2] else "identity"
    return name, path, intercept, transform


def load_clock(name: str, path: Path, intercept: float, transform: str) -> LinearClock:
    """Read a two-column CpG/weight CSV, keeping only probe rows."""
    table = pd.read_csv(path, index_col=0).iloc[:, 0]
    weights = {str(cpg): float(value) for cpg, value in table.items() if str(cpg).startswith("cg")}
    if not weights:
        raise SystemExit(f"{path} holds no cg-prefixed coefficients")
    return LinearClock(
        name=name,
        coefficients=tuple(weights.items()),
        intercept=intercept,
        transform=transform,  # type: ignore[arg-type]
    )


def control_replicate_pairs(profiles: pd.DataFrame) -> list[tuple[str, str]]:
    """Pair the two technical arrays of each Gill negative control."""
    pairs = []
    for column in profiles.columns:
        match = re.fullmatch(r"(O\d)_negative_control_(\d+)days_exp1", str(column))
        if not match:
            continue
        second = f"{match.group(1)}_negative_control_{match.group(2)}days_exp2"
        if second in profiles.columns:
            pairs.append((str(column), second))
    return pairs


def main() -> None:
    """Compare the two axes and decompose the independent time course."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory for filtered data")
    parser.add_argument("--clock", action="append", required=True, type=parse_clock)
    parser.add_argument("--max-axis-progress", type=float, default=0.1)
    arguments = parser.parse_args()

    clocks = [load_clock(*specification) for specification in arguments.clock]
    cpgs = sorted({cpg for clock in clocks for cpg in clock.cpgs})
    paths = {}
    for arm in ("transient", "time_course"):
        target = arguments.cache / f"{arm}_clock_cpgs.csv"
        if not target.exists():
            print(f"streaming {arm} matrix from GEO, keeping {len(cpgs)} CpGs ...")
            download_reprogramming_methylation(arm, cpgs, target)
        paths[arm] = target
    gill = read_reprogramming_methylation(paths["transient"])
    ohnuki = read_reprogramming_methylation(paths["time_course"])

    for clock in clocks:
        shared = [cpg for cpg in clock.cpgs if cpg in gill.index and cpg in ohnuki.index]
        clock = clock.model_copy(
            update={
                "coefficients": tuple(
                    (cpg, weight) for cpg, weight in clock.coefficients if cpg in set(shared)
                )
            }
        )
        print(f"\n{clock.name}: {len(clock.cpgs)} CpGs present in both series")

        gill_axis = dedifferentiation_axis(
            gill,
            origin_columns=[c for c in gill.columns if str(c).endswith(" Fib")],
            target_columns=[c for c in gill.columns if str(c).startswith("iPSC")],
            cpgs=clock.cpgs,
            replicate_pairs=control_replicate_pairs(gill),
            name="Gill 2022 axis",
        )
        native_axis = dedifferentiation_axis(
            ohnuki,
            origin_columns=[c for c in ohnuki.columns if str(c).startswith("Day0")],
            target_columns=[c for c in ohnuki.columns if re.fullmatch(r"p\d_\d", str(c))],
            cpgs=clock.cpgs,
            name="Ohnuki 2014 axis",
        )
        for axis in (native_axis, gill_axis):
            exposure = clock_exposure(clock, axis)
            print(
                f"  {axis.name}: length {axis.squared_norm**0.5:.3f}, cos(w, u) "
                f"{exposure.cosine:+.3f}, complete reprogramming "
                f"{exposure.full_transition_linear_change:+.3f} linear"
            )
        agreement = axis_agreement(native_axis, gill_axis, clock=clock)
        print(
            f"  agreement on {agreement.shared_cpgs} shared CpGs: cosine "
            f"{agreement.cosine:+.3f}, predicted progress attenuation "
            f"{agreement.progress_attenuation:.3f}, clock-exposure ratio "
            f"{agreement.clock_exposure_ratio:.3f}"
        )

        control = ohnuki[[c for c in ohnuki.columns if str(c).startswith("Day0")]].mean(axis=1)
        print(
            f"  {'day':>4} {'total y':>9} {'native s':>9} {'retained':>9} "
            f"{'borrowed s':>11} {'retained':>9}"
        )
        native_contrasts = []
        for day in (3, 7, 11, 15, 20, 28):
            columns = [c for c in ohnuki.columns if re.fullmatch(rf"Day{day}_\d", str(c))]
            if not columns:
                continue
            treated = ohnuki[columns].mean(axis=1)
            decomposed = {
                label: decompose_contrast(
                    clock,
                    axis,
                    control=control,
                    treated=treated,
                    label=f"day{day}",
                    unit="line",
                    duration=float(day),
                )
                for label, axis in (("native", native_axis), ("borrowed", gill_axis))
            }
            native_contrasts.append(decomposed["native"])
            print(
                f"  {day:>4} {decomposed['native'].total_years:>9.1f} "
                f"{decomposed['native'].axis_progress:>9.3f} "
                f"{decomposed['native'].retained_years:>9.1f} "
                f"{decomposed['borrowed'].axis_progress:>11.3f} "
                f"{decomposed['borrowed'].retained_years:>9.1f}"
            )
        window = recommend_induction_window(
            native_contrasts, maximum_axis_progress=arguments.max_axis_progress
        )
        print(
            f"  window at a {arguments.max_axis_progress:.0%} ceiling: recommended duration "
            f"{window.recommended_duration}, first exceeding "
            f"{window.first_exceeding_duration}"
        )


if __name__ == "__main__":
    main()
