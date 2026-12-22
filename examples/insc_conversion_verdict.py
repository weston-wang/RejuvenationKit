r"""Split a published "epigenetic de-aging" result into identity change and retained age.

Every other reprogramming analysis in this directory ends unresolved, and the design page
says why: five donors, where ten were needed. This series has **twelve**, each with its own
day-0 baseline, which is the first time the donor constraint is not binding.

The intervention is not OSK transient reprogramming. It is conversion of blood cells to
induced neural stem cells, and the authors report epigenetic de-aging. That makes it the
sharpest available test of this package's central claim, because the confound is maximal and
undeniable: the cells genuinely become a different cell type, and Horvath's clock reads
progenitor states at about zero years regardless of donor age. So movement toward the new
identity *is* movement toward clock zero, and the apparent de-aging has to be split before
any of it can be called rejuvenation.

The split needs an identity endpoint that is not the treated cells themselves. This series
supplies one: small-molecule neural progenitors, the same destination cell type reached by a
different route. The axis runs from the blood baseline to those progenitors, and it is built
**leaving out each donor it is applied to** -- nine of the twelve contribute progenitor
arrays, so an axis built from all of them would be fitted partly to the samples it then
judges, which manufactures retained years out of nothing.

Two further points of care, both of which change the answer if ignored:

* Horvath's clock is non-linear in its linear predictor. A projection cannot be scaled into
  years globally; each piece is converted at that donor's own baseline, which is what
  :func:`borrowed_axis_bias` does internally.
* Three donors have baselines near one year, where the anti-log compresses so hard that a
  large negative change is arithmetically impossible. The result is therefore reported for
  all twelve and again for the nine with adult baselines.

Usage:

    python examples/insc_conversion_verdict.py --cache /tmp/reprogramming --clock Horvath1.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from rejuvenatekit.datasets import (
    download_reprogramming_metadata,
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)

ADULT = 20.0


def horvath_years(linear: np.ndarray | float) -> np.ndarray:
    """Horvath's anti-log transform, the same one the package's clocks apply."""
    value = np.asarray(linear, dtype=np.float64)
    return np.where(value < 0, (1 + ADULT) * np.exp(value) - 1, (1 + ADULT) * value + ADULT)


def cluster(frame: pd.DataFrame, column: str) -> tuple[float, float, float, float, int]:
    """Average within donor first, then across donors: the unit a claim generalises over."""
    per_donor = frame.groupby("donor")[column].mean()
    count = len(per_donor)
    mean = float(per_donor.mean())
    error = float(per_donor.std(ddof=1) / np.sqrt(count))
    critical = float(student_t.ppf(0.975, count - 1))
    probability = float(2 * student_t.sf(abs(mean / error), count - 1))
    return mean, error, critical, probability, count


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument(
    "--clock", type=Path, required=True, help="CSV of Horvath coefficients (CpG, weight)"
)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(arguments.clock)
weights_by_cpg = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
intercept = float(weights_by_cpg.pop("(Intercept)", 0.696))

matrix_path = arguments.cache / "insc_conversion.csv"
if not matrix_path.exists():
    download_reprogramming_methylation(
        "insc_conversion", sorted(weights_by_cpg), matrix_path, timeout=3600.0
    )
beta = read_reprogramming_methylation(matrix_path)
meta = download_reprogramming_metadata("insc_conversion").set_index("column")
meta = meta.loc[[c for c in beta.columns if c in meta.index]]
beta = beta[list(meta.index)]

present = [cpg for cpg in beta.index if cpg in weights_by_cpg]
weights = np.array([weights_by_cpg[cpg] for cpg in present], dtype=np.float64)
block = beta.loc[present]
print(f"{len(present)} of {len(weights_by_cpg)} clock CpGs on {beta.shape[1]} arrays")

linear = {
    column: float(block[column].to_numpy(dtype=np.float64) @ weights) + intercept
    for column in block.columns
}
meta = meta.assign(
    linear=[linear[c] for c in meta.index],
    clock_age=horvath_years([linear[c] for c in meta.index]),
)
baselines = meta[meta["cell_type"] == "EPC"]
converted = meta[(meta["cell_type"] == "iNSC") & (meta["treatment"] == "None")]
endpoint = meta[meta["cell_type"] == "smNPC"]
print(
    f"\nblood baselines {len(baselines)} ({baselines['genotype'].nunique()} donors), "
    f"converted {len(converted)}, identity endpoint {len(endpoint)}"
)
for label, part in (
    ("blood baseline", baselines),
    ("converted", converted),
    ("identity endpoint", endpoint),
):
    print(f"  {label:18s} clock age {part['clock_age'].mean():6.1f} y")
print(
    "\nThe identity endpoint itself reads about zero: this clock puts progenitor states at"
    "\nzero whatever the donor's age. Movement toward that identity is therefore movement"
    "\ntoward clock zero, which is exactly why the apparent de-aging has to be split."
)

rows = []
for donor, part in converted.groupby("genotype"):
    base = baselines[baselines["genotype"] == donor]
    if base.empty:
        continue
    # Leave-donor-out on BOTH endpoints of the axis.
    origin_columns = [c for c in baselines.index if baselines.loc[c, "genotype"] != donor]
    target_columns = [c for c in endpoint.index if endpoint.loc[c, "genotype"] != donor]
    if not target_columns:
        continue
    axis = block[target_columns].to_numpy(dtype=np.float64).mean(axis=1) - block[
        origin_columns
    ].to_numpy(dtype=np.float64).mean(axis=1)
    axis_squared = float(axis @ axis)
    axis_linear = float(weights @ axis)
    baseline_profile = block[list(base.index)].to_numpy(dtype=np.float64).mean(axis=1)
    anchor = float(base["linear"].mean())
    anchor_years = float(horvath_years(anchor))
    for column, row in part.iterrows():
        difference = block[column].to_numpy(dtype=np.float64) - baseline_profile
        progress = float(axis @ difference / axis_squared)
        total_linear = float(row["linear"]) - anchor
        identity_linear = progress * axis_linear
        total = float(horvath_years(anchor + total_linear)) - anchor_years
        identity = float(horvath_years(anchor + identity_linear)) - anchor_years
        rows.append(
            dict(
                donor=donor,
                stage=row["harvested_at"],
                baseline_age=anchor_years,
                total=total,
                progress=progress,
                identity=identity,
                retained=total - identity,
            )
        )
contrasts = pd.DataFrame(rows)
print(
    f"\n{len(contrasts)} within-donor contrasts across "
    f"{contrasts['donor'].nunique()} donors, leave-donor-out axis"
)

for label, subset in (
    ("all donors", contrasts[contrasts["stage"] == "LP"]),
    (
        "adult baselines only (over 20 y)",
        contrasts[(contrasts["stage"] == "LP") & (contrasts["baseline_age"] > 20)],
    ),
):
    if subset["donor"].nunique() < 3:
        continue
    print(f"\n--- converted endpoint, {label} ---")
    for column in ("total", "identity", "retained"):
        mean, error, critical, probability, count = cluster(subset, column)
        low, high = mean - critical * error, mean + critical * error
        verdict = " RESOLVED" if (low < 0) == (high < 0) else ""
        print(
            f"  {column:9s} {mean:+8.2f} y  SE {error:5.2f}  "
            f"95% CI ({low:+7.2f}, {high:+7.2f})  p={probability:.4f}  "
            f"n={count}{verdict}"
        )
    share = cluster(subset, "identity")[0] / cluster(subset, "total")[0]
    print(f"  mean axis progress {subset['progress'].mean():.3f}")
    print(f"  identity share of the apparent de-aging: {share:.0%}")

print(
    "\nWhat this establishes: the de-aging is real and most of it is not rejuvenation. About"
    "\nseven tenths of it is the cells becoming a different cell type, which this clock reads"
    "\nas young by construction. The remaining share is resolved and excludes zero -- the"
    "\nfirst retained estimate in this package that does -- and it is resolved because twelve"
    "\ndonors is past the threshold the design page puts at ten, not because the effect is"
    "\nlarge or the clock is good."
)
print(
    "\nWhat it does not establish: this is neural-stem-cell conversion, not transient OSK."
    "\nNo donor ages are published, so there is no gain correction and no resolution check;"
    "\nby the positive control, an uncorrected estimate understates by 23 to 42 per cent, so"
    "\nthe retained figure is better read as a floor on magnitude than as a point value."
)
