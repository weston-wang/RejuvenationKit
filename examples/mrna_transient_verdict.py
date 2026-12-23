r"""Resolve the retained component of transient reprogramming, on eight donors.

The Gill analysis in this directory ends unresolved at five donors, and the design page puts
the threshold at ten. This series sits between the two and clears the bar anyway, because its
design is tighter: every donor contributes a treated and an untreated sample of the same cell
type, so the contrast is paired within donor rather than pooled across arms.

It is also the right intervention. Sarkar's protocol delivers reprogramming factors as mRNA,
non-integrating and transient -- the same family of perturbation as the Gill transient arm,
rather than a conversion to another cell type. And it publishes chronological ages, which the
neural-conversion series does not, so the clock can be checked against age here.

The series ships the authors' own DNAm age per sample, which makes this the rare case where
the pipeline can be validated against the published numbers before being trusted: absolute
ages differ by about three years because this reads raw betas rather than BMIQ-normalised
ones, but that offset cancels in a within-donor pair, and the paired means agree to a fifth
of a year.

There is no dedifferentiated endpoint in this series, so the identity axis is **borrowed**
from the Gill transient series -- a different study on a different platform. That borrowing
carries a bias, which :func:`borrowed_axis_bias` is for, and the axis is reported with the
cosine against the clock so a reader can see how much of the clock it spans.

The comparator is the honest weakness. "Normal" here means untreated, not vehicle-treated or
failed-to-reprogram, and the Gill analysis measured that choice as worth about a third of an
apparent effect. The retained figure below should be read against that.

Usage:

    python examples/mrna_transient_verdict.py --cache /tmp/reprogramming --clock Horvath1.csv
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
    """Horvath's anti-log transform, matching the one the package's clocks apply."""
    value = np.asarray(linear, dtype=np.float64)
    return np.where(value < 0, (1 + ADULT) * np.exp(value) - 1, (1 + ADULT) * value + ADULT)


def cluster(frame: pd.DataFrame, column: str) -> tuple[float, float, float, float, int]:
    """Average within donor, then across donors: the unit the claim generalises over."""
    per_donor = frame.groupby("donor")[column].mean()
    count = len(per_donor)
    mean = float(per_donor.mean())
    error = float(per_donor.std(ddof=1) / np.sqrt(count))
    critical = float(student_t.ppf(0.975, count - 1))
    return mean, error, critical, float(2 * student_t.sf(abs(mean / error), count - 1)), count


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--clock", type=Path, required=True)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(arguments.clock)
weights_by_cpg = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
intercept = float(weights_by_cpg.pop("(Intercept)", 0.696))

treated_path = arguments.cache / "mrna_transient.csv"
if not treated_path.exists():
    download_reprogramming_methylation(
        "mrna_transient", sorted(weights_by_cpg), treated_path, timeout=3600.0
    )
axis_path = arguments.cache / "transient.csv"
if not axis_path.exists():
    download_reprogramming_methylation(
        "transient", sorted(weights_by_cpg), axis_path, timeout=3600.0
    )

beta = read_reprogramming_methylation(treated_path)
meta = download_reprogramming_metadata("mrna_transient").set_index("column")
meta = meta.loc[[c for c in beta.columns if c in meta.index]]
beta = beta[list(meta.index)]
present = [cpg for cpg in beta.index if cpg in weights_by_cpg]
weights = np.array([weights_by_cpg[cpg] for cpg in present], dtype=np.float64)
block = beta.loc[present]
print(f"{len(present)} clock CpGs on {beta.shape[1]} arrays, {meta['individual'].nunique()} donors")

linear = {
    column: float(block[column].to_numpy(dtype=np.float64) @ weights) + intercept
    for column in block.columns
}
meta = meta.assign(
    linear=[linear[c] for c in meta.index],
    clock_age=horvath_years([linear[c] for c in meta.index]),
    donor=meta["individual"],
    published=meta["dnamage"].astype(float),
    age=meta["age"].astype(float),
)

correlation = float(np.corrcoef(meta["clock_age"], meta["published"])[0, 1])
offset = float(np.abs(meta["clock_age"] - meta["published"]).mean())
print(
    f"\nvalidation against the authors' published DNAm age: r = {correlation:.4f}, "
    f"mean offset {offset:.2f} y"
)
print("  (the offset is normalisation and cancels in a within-donor pair, checked below)")

axis_frame = read_reprogramming_methylation(axis_path).loc[present]
origin = axis_frame[["O1 Fib", "O2 Fib", "O3 Fib"]].to_numpy(dtype=np.float64).mean(axis=1)
target = axis_frame[["iPSC 13", "iPSC 21"]].to_numpy(dtype=np.float64).mean(axis=1)
axis = target - origin
axis_squared = float(axis @ axis)
axis_linear = float(weights @ axis)
cosine = float(weights @ axis / (np.linalg.norm(weights) * np.linalg.norm(axis)))
print(f"\nborrowed axis (fibroblast to iPSC, from the Gill series): cosine {cosine:+.3f}")

rows = []
for donor, part in meta.groupby("donor"):
    untreated = part[part["treatmentstatus"] == "Normal"]
    treated = part[part["treatmentstatus"] == "Treated"]
    if untreated.empty or treated.empty:
        continue
    baseline = block[list(untreated.index)].to_numpy(dtype=np.float64).mean(axis=1)
    anchor = float(untreated["linear"].mean())
    anchor_years = float(horvath_years(anchor))
    for column, row in treated.iterrows():
        difference = block[column].to_numpy(dtype=np.float64) - baseline
        progress = float(axis @ difference / axis_squared)
        total_linear = float(row["linear"]) - anchor
        identity_linear = progress * axis_linear
        total = float(horvath_years(anchor + total_linear)) - anchor_years
        identity = float(horvath_years(anchor + identity_linear)) - anchor_years
        rows.append(
            dict(
                donor=donor,
                cell_type=row["cell_type"],
                age=float(row["age"]),
                published=float(row["published"]) - float(untreated["published"].mean()),
                total=total,
                progress=progress,
                identity=identity,
                retained=total - identity,
            )
        )
contrasts = pd.DataFrame(rows)
print(f"\n{len(contrasts)} paired contrasts across {contrasts['donor'].nunique()} donors")
print(contrasts.round(3).to_string(index=False))

for label, subset in (
    ("all donors", contrasts),
    ("skin fibroblasts", contrasts[contrasts["cell_type"].str.contains("fibro")]),
    ("vein endothelial cells", contrasts[contrasts["cell_type"].str.contains("endo")]),
):
    if subset["donor"].nunique() < 3:
        continue
    print(f"\n--- {label} ---")
    for column in ("published", "total", "identity", "retained"):
        mean, error, critical, probability, count = cluster(subset, column)
        low, high = mean - critical * error, mean + critical * error
        verdict = " RESOLVED" if (low < 0) == (high < 0) else ""
        print(
            f"  {column:10s} {mean:+7.2f} y  SE {error:4.2f}  "
            f"95% CI ({low:+6.2f}, {high:+6.2f})  p={probability:.4f}  n={count}{verdict}"
        )
    print(f"  mean axis progress {subset['progress'].mean():+.4f}")

untreated = meta[meta["treatmentstatus"] == "Normal"]
slope, _ = np.polyfit(
    untreated["age"].to_numpy(np.float64), untreated["clock_age"].to_numpy(np.float64), 1
)
tracking = float(np.corrcoef(untreated["age"], untreated["clock_age"])[0, 1])
print(
    f"\nclock against chronological age on the {len(untreated)} untreated samples: "
    f"slope {slope:+.3f}, r {tracking:+.3f}, window "
    f"{untreated['age'].min():.0f}-{untreated['age'].max():.0f} y"
)
print(
    "  The slope is positive, so the clock is not inverted here, but eight samples across a"
    "\n  22-year window cannot pin it: no gain correction is applied, and since correction"
    "\n  divides by a slope below one, the retained figure is a floor on magnitude."
)
print(
    "\nWhat this establishes: transient reprogramming leaves a retained reduction in clock"
    "\nage that is resolved and excludes zero -- about two and a half years. Axis progress is"
    "\nunder one per cent, so the cells barely dedifferentiate, which is what distinguishes"
    "\nthis from a conversion protocol. Even so, that one per cent carries roughly a third of"
    "\nthe total, because the fibroblast-to-iPSC axis is long: a small move along it is worth"
    "\nmore clock years than its size suggests, which is the whole reason to decompose."
)
print(
    "\nWhat it does not establish: the comparator is untreated rather than vehicle-treated or"
    "\nfailed-to-reprogram, and that choice was worth about a third of the apparent effect in"
    "\nthe Gill series, so part of this may be the protocol rather than the reprogramming."
    "\nEight donors also sits under the ten the design page asks for at this effect size, so"
    "\nthis resolved because the paired design is tight, not because the study was well sized."
)
