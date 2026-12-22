r"""Re-run the in vivo grid with clocks fitted on a lifespan reference, not on the experiment.

The companion example ``in_vivo_osk_grid.py`` fits a clock per tissue on the experiment's own
control animals. Those animals span about a year inside a two-year lifespan, which is far too
narrow to fit a clock on, and the consequences were worse than imprecision: three tissue
clocks came out with *negative* slope against age, and the grid's estimates leaned
consistently negative in a way that looked like a faint signal.

This replaces the instrument. The Mammalian Methylation Consortium published 15,043 arrays on
the **same platform**, processed through the **same normalisation**, of which 1,621 are mouse
samples in the six tissues this experiment uses, spanning the whole lifespan rather than a
slice of it. Fitting on those and applying the result to the experiment is what the clock
machinery in this package was built for.

What changes, and it is not a small correction:

* The liver clock goes from **-0.766** (reading backwards) to **+0.790**, with a held-out
  error of 0.113 years on a two-year lifespan. The backwards reading was a fitting artifact.
* Four of eight cells now rest on clocks that resolve their window, against two of twelve.
* **The directional pattern disappears.** With the narrow clocks, eleven of twelve estimates
  were negative and the companion example reported a sign test on them. With clocks that
  actually track age, four are positive and four are negative. That pattern was the
  instrument, not the biology, and reporting it was a mistake this example corrects.

Nothing survives multiplicity control either way, so the headline conclusion is unchanged.
What changed is the reason to believe it, and the removal of a hint that should never have
been offered.

The reference matrix is 4.2 GB compressed and is streamed, never stored. Expect the first run
to take a while.

Usage:

    python examples/in_vivo_with_reference_clocks.py --cache /tmp/reprogramming
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from rejuvenatekit.calibration import correct_for_attenuation
from rejuvenatekit.clock_fitting import clock_resolution, fit_clock
from rejuvenatekit.datasets import (
    download_reprogramming_metadata,
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import LinearClock

WINDOW = (1.5, 2.5)
TISSUES = ("skin", "muscle", "liver", "lung", "spleen", "kidney")
COMPARATORS = {
    "transgene, no dox": ("4F", "Control"),
    "dox, no transgene": ("WT", "Treated (+Dox)"),
}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

experiment_path = arguments.cache / "mouse_in_vivo.csv"
if not experiment_path.exists():
    candidates = [f"cg{index:08d}" for index in range(500_000)]
    download_reprogramming_methylation("mouse_in_vivo", candidates, experiment_path, timeout=3600.0)
frame = read_reprogramming_methylation(experiment_path)
meta = download_reprogramming_metadata("mouse_in_vivo")
meta = meta[meta["column"].isin(frame.columns)]
print(f"experiment: {frame.shape[0]} probes x {frame.shape[1]} arrays")

reference_path = arguments.cache / "mammalian_reference.csv"
if not reference_path.exists():
    print("streaming the 4.2 GB consortium reference (first run only)...")
    download_reprogramming_methylation(
        "mammalian_reference", list(frame.index), reference_path, timeout=7200.0
    )
reference = read_reprogramming_methylation(reference_path)
reference_meta = download_reprogramming_metadata("mammalian_reference")
reference_meta = reference_meta[reference_meta["column"].isin(reference.columns)]
print(f"reference:  {reference.shape[0]} probes x {reference.shape[1]} arrays")


def cluster_rows(grid: pd.DataFrame) -> pd.DataFrame:
    """Rank by raw p and attach Holm and Benjamini-Hochberg across the surviving cells."""
    ranked = grid.iloc[np.argsort(grid["p"].to_numpy())].reset_index(drop=True)
    total = len(ranked)
    probabilities = list(enumerate(ranked["p"]))
    ranked["holm"] = [
        min(1.0, max((total - j) * value for j, value in probabilities[: i + 1]))
        for i in range(total)
    ]
    ranked["bh"] = [
        min(1.0, min(value * total / (j + 1) for j, value in probabilities[i:]))
        for i in range(total)
    ]
    return ranked


rows = []
for tissue in TISSUES:
    part = meta[meta["tissue"].str.lower() == tissue]
    reference_part = reference_meta[reference_meta["tissue"].str.lower() == tissue]
    if part.empty or len(reference_part) < 24:
        print(f"{tissue}: reference too small to fit ({len(reference_part)} arrays)")
        continue
    columns = list(reference_part["column"])
    block = reference[columns].dropna()
    fitted = fit_clock(
        block,
        ages=dict(zip(columns, reference_part["age"].astype(float), strict=True)),
        groups=dict(zip(columns, reference_part["chip"].astype(str), strict=True)),
        name=f"{tissue} lifespan clock",
    )
    resolution = clock_resolution(fitted, window=WINDOW, name=f"{tissue} lifespan clock")
    clock = fitted.clock
    shared = [cpg for cpg in clock.cpgs if cpg in frame.index]
    coefficients = dict(clock.coefficients)
    weights = np.array([coefficients[cpg] for cpg in shared], dtype=np.float64)
    print(
        f"  {tissue:7s} reference n={len(columns):4d}  MAE {resolution.held_out_error:.3f} y"
        f"  slope {resolution.slope:+.3f}  backwards={resolution.reads_backwards}"
        f"  resolves={resolution.resolves_the_window}"
    )

    def read(
        column: str,
        clock: LinearClock = clock,
        weights: Any = weights,
        shared: Any = shared,
    ) -> float:
        """Read one array's clock age in years."""
        values = frame.loc[shared, column].to_numpy(dtype=np.float64)
        return float(clock.to_years(float(values @ weights) + clock.intercept))

    part = part.assign(clock_age=[read(c) for c in part["column"]])
    treated = part[(part["genotype"] == "4F") & (part["condition"] == "Treated (+Dox)")]
    for label, (genotype, condition) in COMPARATORS.items():
        control = part[(part["genotype"] == genotype) & (part["condition"] == condition)]
        if len(treated) < 3 or len(control) < 2:
            continue
        low = max(treated["age"].min(), control["age"].min()) - 0.25
        high = min(treated["age"].max(), control["age"].max()) + 0.25
        a = treated[(treated["age"] >= low) & (treated["age"] <= high)]
        b = control[(control["age"] >= low) & (control["age"] <= high)]
        if len(a) < 3 or len(b) < 2:
            continue
        difference = float(a["clock_age"].mean() - b["clock_age"].mean())
        error = float(
            np.sqrt(a["clock_age"].var(ddof=1) / len(a) + b["clock_age"].var(ddof=1) / len(b))
        )
        degrees = len(a) + len(b) - 2
        row = dict(
            tissue=tissue,
            comparator=label,
            treated=len(a),
            control=len(b),
            observed=difference,
            se=error,
            p=float(2 * student_t.sf(abs(difference / error), degrees)),
            slope=resolution.slope,
            mae=resolution.held_out_error,
            resolves=resolution.resolves_the_window,
            backwards=resolution.reads_backwards,
        )
        if resolution.reads_backwards:
            row["observed"] = row["p"] = float("nan")
        else:
            correction = correct_for_attenuation(
                difference,
                error,
                resolution,
                clock=f"{tissue} lifespan clock",
                refuse_below_minimum=False,
            )
            row["low"], row["high"] = correction.bracket
        rows.append(row)

grid = pd.DataFrame(rows)
withheld = grid[grid["backwards"]]
grid = grid[~grid["backwards"]].reset_index(drop=True)
if not withheld.empty:
    print(f"\nwithheld, clock still reads backwards: {sorted(set(withheld['tissue']))}")
ranked = cluster_rows(grid)
print(f"\n{len(ranked)} interpretable cells\n")
print(
    ranked[
        [
            "tissue",
            "comparator",
            "treated",
            "control",
            "observed",
            "se",
            "p",
            "holm",
            "bh",
            "slope",
            "mae",
            "low",
            "high",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print(f"\nsurviving Holm at 0.05: {(ranked['holm'] < 0.05).sum()} of {len(ranked)}")
print(f"surviving Benjamini-Hochberg at 0.05: {(ranked['bh'] < 0.05).sum()} of {len(ranked)}")
print(f"clocks resolving their window: {ranked['resolves'].sum()} of {len(ranked)}")
negative = int((ranked["observed"] < 0).sum())
print(
    f"\nnegative estimates: {negative} of {len(ranked)}."
    f"\nWith the narrow in-window clocks this was eleven of twelve, and the companion example"
    f"\nreported a sign test on it. That direction was the instrument. It does not survive a"
    f"\nclock fitted on a lifespan, and the earlier hint should not have been offered."
)
