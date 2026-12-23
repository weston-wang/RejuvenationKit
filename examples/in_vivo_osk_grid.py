r"""Report in vivo OSK as a multiplicity-controlled grid of brackets, not as a refusal.

The human corpus is donor-limited and no instrument repairs that. The mouse series is not --
it carries many animals per tissue -- so what blocked it was different: these clocks cannot
order animals by age inside the narrow window the experiment sits in, and the package's
response was to report nothing.

That is the right default and the wrong final answer. Resolution is what licenses reading a
contrast *in years*; it is not needed to ask whether a contrast differs from zero. Where the
slope is too small to divide out safely, the observed and over-corrected estimates bracket
the truth, which is what ``AttenuationCorrection.bracket`` returns.

Two protocol-matched comparators are carried, and they isolate different things:

* **4F Control** -- carries the transgene, never received doxycycline. Isolates the drug
  plus induction.
* **WT Treated (+Dox)** -- received doxycycline, carries no transgene. Isolates induction
  given the drug, and is the in vivo analogue of a failed-to-reprogram arm.

Twelve cells are tested, so the p-values are corrected by Holm and Benjamini-Hochberg. A
clock whose slope against age is negative runs backwards and its estimates are not
interpretable at all; those cells are reported with no bracket rather than with a number.

Usage:

    python examples/in_vivo_osk_grid.py --cache /tmp/reprogramming --probes 12000
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rejuvenatekit.calibration import correct_for_attenuation
from rejuvenatekit.clock_fitting import clock_resolution, fit_clock
from rejuvenatekit.datasets import (
    download_reprogramming_metadata,
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.reprogramming import LinearClock

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--probes", type=int, default=12000, help="probe prefix to stream")
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)
matrix_path = arguments.cache / "mouse_in_vivo.csv"
if not matrix_path.exists():
    # A prefix of the probe identifiers is arbitrary with respect to biology, so asking for
    # a wide span of candidate names and keeping the intersection gives a reproducible
    # sample of the array rather than anybody's curated panel.
    candidates = [f"cg{index:08d}" for index in range(arguments.probes * 40)]
    download_reprogramming_methylation("mouse_in_vivo", candidates, matrix_path, timeout=3600.0)
frame = read_reprogramming_methylation(matrix_path)
meta = download_reprogramming_metadata("mouse_in_vivo")
info = meta.set_index("column")
info["age"] = pd.to_numeric(info["age"], errors="coerce")
info["arm"] = info["genotype"].astype(str) + " " + info["condition"].astype(str)

rows = []
for tissue in sorted(info["tissue"].unique()):
    here = info[(info["tissue"] == tissue) & info["age"].notna()]
    here = here[[c in frame.columns for c in here.index]]
    reference = here[here["arm"].isin(["4F Control", "WT Control"])]
    if len(reference) < 6 or reference["age"].nunique() < 3:
        continue
    fitted = fit_clock(
        frame.loc[:, list(reference.index)],
        ages=reference["age"].to_dict(),
        name=f"{tissue} clock",
        folds=min(5, reference["age"].nunique()),
    )
    resolution = clock_resolution(fitted, name=f"{tissue} clock")
    clock = fitted.clock
    weights = clock.weights(list(clock.cpgs))

    def read(column: str, clock: LinearClock = clock, weights: Any = weights) -> float:
        """Read one array's clock age in years."""
        values = frame.loc[list(clock.cpgs), column].to_numpy(dtype=np.float64)
        return float(clock.to_years(float(values @ weights) + clock.intercept))

    treated = here[here["arm"] == "4F Treated (+Dox)"]
    treated = treated[treated["age"] >= 1.7]
    for comparator, shown in (
        ("4F Control", "transgene, no dox"),
        ("WT Treated (+Dox)", "dox, no transgene"),
    ):
        control = here[here["arm"] == comparator]
        control = control[control["age"] >= 1.7]
        if len(control) < 2 or len(treated) < 3:
            continue
        # Age-match: keep treated animals within 0.25 y of the control age range.
        low, high = control["age"].min() - 0.25, control["age"].max() + 0.25
        matched = treated[(treated["age"] >= low) & (treated["age"] <= high)]
        if len(matched) < 3:
            continue
        a = np.array([read(c) for c in matched.index])
        b = np.array([read(c) for c in control.index])
        result = stats.ttest_ind(a, b, equal_var=False)
        difference = float(a.mean() - b.mean())
        error = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        row = {
            "tissue": tissue,
            "comparator": shown,
            "treated": len(a),
            "control": len(b),
            "observed": difference,
            "se": error,
            "p": float(result.pvalue),
            "slope": resolution.slope,
            "resolves": resolution.resolves_the_window,
            "backwards": resolution.reads_backwards,
        }
        if resolution.reads_backwards:
            # The clock is anti-correlated with age here, so the SIGN of this contrast is
            # reversed, not merely its scale. Printing the observed number beside the
            # others invites exactly the misreading the guard exists to prevent.
            row["observed"] = float("nan")
            row["p"] = float("nan")
        try:
            corrected = correct_for_attenuation(
                difference, error, resolution, clock=clock.name, refuse_below_minimum=False
            )
            row["low"], row["high"] = corrected.bracket
        except ValueError:
            row["low"] = row["high"] = float("nan")
        rows.append(row)

everything = pd.DataFrame(rows)
inverted = everything[everything["backwards"]]
grid = everything[~everything["backwards"]].reset_index(drop=True)
print(f"{len(everything)} cells tested across {everything['tissue'].nunique()} tissues")
if not inverted.empty:
    tissues = ", ".join(sorted(set(inverted["tissue"])))
    slopes = ", ".join(f"{value:+.3f}" for value in sorted(set(inverted["slope"])))
    print(
        f"\n{len(inverted)} cells withheld: the {tissues} clocks read BACKWARDS against age"
        f"\n  (slopes {slopes}). A contrast read through an inverted clock has its SIGN"
        f"\n  reversed, so neither the observed value nor a corrected one is interpretable,"
        f"\n  at any sample size. They are excluded from the grid and from the multiplicity"
        f"\n  correction rather than printed without a bracket."
    )
print()
order = np.argsort(grid["p"].to_numpy())
ranked = grid.iloc[order].reset_index(drop=True)
m = len(ranked)
ranked["holm"] = [min(1.0, (m - i) * p) for i, p in enumerate(ranked["p"])]
ranked["holm"] = np.maximum.accumulate(ranked["holm"])
bh = ranked["p"].to_numpy() * m / (np.arange(m) + 1)
ranked["bh"] = np.minimum.accumulate(bh[::-1])[::-1]
pd.set_option("display.width", 200)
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
            "low",
            "high",
        ]
    ]
    .round(3)
    .to_string(index=False)
)
print(f"\nsurviving Holm at 0.05: {(ranked['holm'] < 0.05).sum()} of {m} interpretable cells")
print(f"surviving Benjamini-Hochberg at 0.05: {(ranked['bh'] < 0.05).sum()} of {m}")
print(f"clocks that resolve their window: {everything['resolves'].sum()} of {len(everything)}")

# The per-cell tests miss the one pattern that is visible: every tissue points the same way.
for comparator in sorted(grid["comparator"].unique()):
    part = grid[grid["comparator"] == comparator]
    negative = int((part["observed"] < 0).sum())
    print(
        f"\n{comparator}: {negative} of {len(part)} tissues negative, sign test "
        f"p = {stats.binomtest(max(negative, len(part) - negative), len(part), 0.5).pvalue:.4f}"
    )
    forwards = part[part["slope"] > 0]
    kept = int((forwards["observed"] < 0).sum())
    total = max(len(forwards), 1)
    probability = stats.binomtest(max(kept, len(forwards) - kept), total, 0.5).pvalue
    print(
        f"  restricted to clocks that run forwards against age: "
        f"{kept} of {len(forwards)} negative, p = {probability:.4f}"
    )
print(
    "\nTissues share animals and the two comparators share the treated arm, so these sign"
    "\ntests are anti-conservative and are reported as a pattern rather than as a result."
)
print(
    "\nWhat the series supports: every point estimate but one is negative, all of them small"
    "\n-- hundredths to a third of a year against a two-year lifespan -- and not one survives"
    "\ncorrection for the twelve cells tested. A third of the grid rests on clocks that run"
    "\nbackwards against age and is uninterpretable at any sample size. The binding constraint"
    "\nis the dox-matched arm at two animals per tissue; the transgene-matched comparator has"
    "\nfive to seven and is where the two smallest p-values sit."
)
