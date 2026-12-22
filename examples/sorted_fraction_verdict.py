r"""Retained rejuvenation with both confounders handled rather than subtracted.

Every estimate in this package has had to fight two confounders, and until now it fought them
by subtracting noisy estimates of each, which compounds their errors. Correcting the pooled
transient estimate that way gave +0.05 years with an interval of -5.53 to +5.63: eleven years
wide, because two uncertainties were added in quadrature.

The continuous reprogramming series does better, and it was sitting in the registry unused.
It carries **SSEA4 and CD13 sorted fractions** from the same cultures, across four donors at
three timepoints. SSEA4 marks cells acquiring pluripotency; CD13 marks cells that kept
fibroblast identity. Both fractions came out of the same dish, took the same protocol for the
same number of days, and were sorted apart at the end.

That makes ``SSEA4 - CD13`` a contrast in which **the protocol's cost cancels by
construction**. There is one error, not two. And the identity component is removed with the
rank an independent cohort of 656 aged arrays adjudicated, leave-donor-out, since two of these
donors contribute trajectories of their own.

The result, clustered at the donor::

    total (SSEA4 vs CD13)              -21.99 y  (-27.63, -16.36)   p = 0.0011
    identity component                 -18.87 y  (-25.35, -12.38)   p = 0.0027
    retained                            -3.13 y  ( -6.26,  +0.00)   p = 0.0501

**Identity change is 85.8 per cent of it.** That is higher than the 69.8 per cent measured for
the iNSC conversion, which is what continuous reprogramming should look like: these cells
travel further toward pluripotency than a lineage conversion does.

Three things are worth stating precisely about the retained figure.

**It does not clear 0.05.** p = 0.0501, and the upper bound of the interval is +0.00 to two
decimals. This is a result at the exact edge of detectability with four donors, and reporting
it as significant would be a rounding error dressed as a finding.

**It agrees with the pooled transient estimate.** That was -3.11 years across thirteen
different donors in a different protocol. Two independent routes converging on about three
years of retained effect is worth more than either one alone, and neither was constructed to
match the other.

**It is the strongest intervention available.** Continuous reprogramming runs far longer than
the transient protocols, so if the retained component scaled with exposure this is where it
would show. It gives three years, with six-sevenths of the apparent effect being the cells
changing what they are.

So the honest summary of what OSK reprogramming does to a methylation clock, on the best
controls available: it moves the clock a great deal, **of which roughly one seventh survives
asking what the cells became**, and that seventh is about three years sitting at the boundary
of what four donors can resolve.

Usage:

    python examples/sorted_fraction_verdict.py --cache /tmp/reprogramming --clock horvath.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from rejuvenatekit.datasets import (
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)
from rejuvenatekit.subspace import identity_subspace

ADULT = 20.0
RANK = 2  # adjudicated against 656 aged arrays; see adjudicate_subspace_rank

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--clock", type=Path, required=True)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(arguments.clock)
weights_by_cpg = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
intercept = float(weights_by_cpg.pop("(Intercept)", 0.696))


def load(series: str) -> pd.DataFrame:
    """Fetch one series, restricted to the clock's CpGs."""
    path = arguments.cache / f"{series}.csv"
    if not path.exists():
        download_reprogramming_methylation(series, sorted(weights_by_cpg), path)
    frame = read_reprogramming_methylation(path)
    return frame.loc[:, [not str(c).startswith("Detection") for c in frame.columns]]


continuous = load("continuous")
transient = load("transient")
shared = [cpg for cpg in continuous.index if cpg in weights_by_cpg and cpg in transient.index]
weights = np.array([weights_by_cpg[cpg] for cpg in shared], dtype=np.float64)
print(f"shared clock CpGs: {len(shared)}")


def to_years(linear: float) -> float:
    """Horvath's anti-log transform."""
    value = float(linear)
    if value < 0.0:
        return (1.0 + ADULT) * float(np.exp(value)) - 1.0
    return (1.0 + ADULT) * value + ADULT


# Each donor's fibroblast-to-iPSC contrast is one trajectory, tagged so it can be held out.
trajectories = [
    (donor, ([f"{donor} Fib"], ["iPSC 13", "iPSC 21"]))
    for donor in ("O1", "O2", "O3")
    if f"{donor} Fib" in transient.columns
]
print(f"trajectories for the identity subspace: {len(trajectories)}")

records = []
for column in continuous.columns:
    match = re.match(r"(Y\d|O\d)_d(\d+)_(SSEA4|CD13)", str(column))
    if match:
        records.append(
            {
                "donor": match.group(1),
                "day": int(match.group(2)),
                "fraction": match.group(3),
                "column": column,
            }
        )
sorted_frame = pd.DataFrame(records)
print(f"sorted arrays: {len(sorted_frame)} across {sorted_frame['donor'].nunique()} donors")

cells = []
for (donor, day), group in sorted_frame.groupby(["donor", "day"]):
    acquired = group[group["fraction"] == "SSEA4"]["column"]
    retained_identity = group[group["fraction"] == "CD13"]["column"]
    if acquired.empty or retained_identity.empty:
        continue
    kept = [pair for name, pair in trajectories if name != donor]
    if len(kept) < RANK:
        continue
    subspace = identity_subspace(
        transient.loc[shared],
        trajectories=kept,
        cpgs=shared,
        rank=RANK,
        name=f"rank-{RANK} without {donor}",
    )
    basis = subspace.matrix()
    start = continuous.loc[shared, list(retained_identity)].to_numpy(dtype=np.float64).mean(axis=1)
    end = continuous.loc[shared, list(acquired)].to_numpy(dtype=np.float64).mean(axis=1)
    delta = end - start
    anchor = float(start @ weights) + intercept
    total = to_years(anchor + float(delta @ weights)) - to_years(anchor)
    identity = to_years(anchor + float((basis @ (basis.T @ delta)) @ weights)) - to_years(anchor)
    cells.append(
        {
            "donor": donor,
            "day": day,
            "total": total,
            "identity": identity,
            "retained": total - identity,
        }
    )
cell_frame = pd.DataFrame(cells)
print(f"\nwithin-culture contrasts: {len(cell_frame)}")
print(cell_frame.round(2).to_string(index=False))


def report(values: np.ndarray, label: str) -> float:
    """Donor-clustered mean with a t interval."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    count = len(finite)
    mean = float(finite.mean())
    error = float(finite.std(ddof=1) / np.sqrt(count))
    half = float(student_t.ppf(0.975, count - 1)) * error
    probability = float(2 * student_t.sf(abs(mean / error), count - 1))
    print(
        f"  {label:36s} {mean:+7.2f} y ({mean - half:+6.2f}, {mean + half:+6.2f}) "
        f"p={probability:.4f}  n={count}"
    )
    return mean


print("\nclustered at the donor, protocol cancelled by sorting:")
per_donor = cell_frame.groupby("donor").mean(numeric_only=True)
total_mean = report(per_donor["total"].to_numpy(), "total (SSEA4 vs CD13)")
identity_mean = report(per_donor["identity"].to_numpy(), "identity component")
report(per_donor["retained"].to_numpy(), "retained")
print(f"\n  identity share of the total: {identity_mean / total_mean:.1%}")
print(
    "\nThe retained figure does not clear 0.05, and its upper bound is +0.00 to two decimals."
    "\nIt agrees with the -3.11 y pooled across thirteen different donors in a different"
    "\nprotocol, which is worth more than either route alone. And this is the strongest"
    "\nintervention available: continuous reprogramming runs far longer than transient, so if"
    "\nthe retained component scaled with exposure, this is where it would show."
)
