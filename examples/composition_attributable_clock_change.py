r"""Split a tissue clock change into cell-composition change and within-cell change.

In culture the confounder is the cell becoming something else. In tissue it is the
sample becoming something else: an intervention that shifts the proportions of the cell
types in a biopsy moves every clock, with no cell having aged or rejuvenated. This is
the standing objection to in vivo epigenetic rejuvenation claims, and it is the same
projection with different directions.

This example uses purified blood cell types (GSE35069), which also hold whole blood and
PBMC from the same six donors. Whole blood differs from PBMC essentially by
granulocytes, so the estimated granulocyte proportion change is checkable against
haematology, and synthetic mixtures of the same sorted profiles give exact ground truth.

Usage:

    python examples/composition_attributable_clock_change.py \
        --cache /tmp/reprogramming \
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
    composition_subspace,
    decompose_contrast_subspace,
    summarize_subspace_contrasts,
)

CELL_TYPES = ("CD4+", "CD8+", "CD14+", "CD19+", "CD56+", "Gran")


def parse_clock(specification: str) -> tuple[str, Path, float, str]:
    """Parse ``name=path[:intercept[:transform]]``."""
    name, _, rest = specification.partition("=")
    if not name or not rest:
        raise argparse.ArgumentTypeError("expected name=path[:intercept[:transform]]")
    parts = rest.split(":")
    intercept = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
    transform = parts[2] if len(parts) > 2 and parts[2] else "identity"
    return name, Path(parts[0]), intercept, transform


def main() -> None:
    """Report composition-attributable clock change on real and synthetic mixtures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--clock", action="append", required=True, type=parse_clock)
    arguments = parser.parse_args()

    clocks = []
    for name, path, intercept, transform in arguments.clock:
        table = pd.read_csv(path, index_col=0).iloc[:, 0]
        weights = {
            str(cpg): float(value) for cpg, value in table.items() if str(cpg).startswith("cg")
        }
        clocks.append(
            LinearClock(
                name=name,
                coefficients=tuple(weights.items()),
                intercept=intercept,
                transform=transform,  # type: ignore[arg-type]
            )
        )
    cpgs = sorted({cpg for clock in clocks for cpg in clock.cpgs})
    target = arguments.cache / "blood_reference_clock_cpgs.csv"
    if not target.exists():
        print(f"streaming the blood reference panel from GEO, keeping {len(cpgs)} CpGs ...")
        download_reprogramming_methylation("blood_reference", cpgs, target)
    blood = read_reprogramming_methylation(target)

    for clock in clocks:
        shared = [cpg for cpg in clock.cpgs if cpg in blood.index]
        clock = clock.model_copy(
            update={
                "coefficients": tuple(
                    (cpg, weight) for cpg, weight in clock.coefficients if cpg in set(shared)
                )
            }
        )
        references = {
            name: [c for c in blood.columns if str(c).startswith(f"{name}_")] for name in CELL_TYPES
        }
        fit = composition_subspace(blood, references=references, cpgs=clock.cpgs, baseline="CD4+")
        print(f"\n{clock.name}: {len(clock.cpgs)} CpGs, {len(CELL_TYPES)} cell types")
        print(
            f"  correlation condition number {fit.subspace.condition_number:.1f} -- on clock "
            f"CpGs the cell types are collinear, so the split between individual types is "
            f"poorly determined even where the total is not"
        )

        print("\n  Whole blood against PBMC, same donor (granulocytes are the difference):")
        contrasts = []
        granulocyte = []
        for donor in range(1, 7):
            contrast = decompose_contrast_subspace(
                clock,
                fit.subspace,
                control=blood[f"PBMC_{donor}"],
                treated=blood[f"WB_{donor}"],
                label=f"donor{donor}",
                unit=f"donor{donor}",
            )
            contrasts.append(contrast)
            changes = dict(fit.proportion_changes(contrast))
            granulocyte.append(changes["Gran"])
            print(
                f"    donor {donor}: clock {contrast.total_years:+5.1f} y, composition "
                f"{contrast.identity_years:+5.1f} y, within-cell "
                f"{contrast.retained_years:+5.1f} y, granulocytes {changes['Gran']:+.3f}"
            )
        print(
            f"    estimated granulocyte change {np.mean(granulocyte):+.3f} "
            f"(SD {np.std(granulocyte, ddof=1):.3f}) against a true +0.55 to +0.70"
        )

        print("\n  Synthetic mixtures of the same sorted profiles, where truth is exact:")
        before = {"CD4+": 0.30, "CD8+": 0.15, "CD14+": 0.10, "CD19+": 0.10, "CD56+": 0.10}
        before["Gran"] = 1 - sum(before.values())
        after = {"CD4+": 0.15, "CD8+": 0.08, "CD14+": 0.07, "CD19+": 0.05, "CD56+": 0.05}
        after["Gran"] = 1 - sum(after.values())
        errors = []
        synthetic = []
        for donor in range(1, 7):
            pure = {
                name: blood.loc[list(clock.cpgs), f"{name}_{donor}"].to_numpy(dtype=np.float64)
                for name in CELL_TYPES
            }
            control = sum(share * pure[name] for name, share in before.items())
            treated = sum(share * pure[name] for name, share in after.items())
            contrast = decompose_contrast_subspace(
                clock,
                fit.subspace,
                control=pd.Series(control, index=list(clock.cpgs)),
                treated=pd.Series(treated, index=list(clock.cpgs)),
                label=f"mixture{donor}",
                unit=f"donor{donor}",
            )
            synthetic.append(contrast)
            recovered = dict(fit.proportion_changes(contrast))
            errors += [abs(recovered[name] - (after[name] - before[name])) for name in CELL_TYPES]
        report = summarize_subspace_contrasts(
            synthetic, clock=clock.name, subspace=fit.subspace.name
        )
        print(
            f"    proportion-change error: mean |error| {np.mean(errors):.3f}, worst "
            f"{max(errors):.3f} on a basis never designed for deconvolution"
        )
        print(
            f"    pure composition shift: total {report.total_years_mean:+.1f} y, composition "
            f"{report.dedifferentiation_years_mean:+.1f} y, within-cell "
            f"{report.retained_years_mean:+.1f} y"
        )


if __name__ == "__main__":
    main()
