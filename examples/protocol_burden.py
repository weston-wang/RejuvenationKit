r"""The protocol burden, measured on fifty-four arrays instead of thirteen.

Every conditional statement this package makes about transient reprogramming turns on one
number: how much of the apparent effect is the delivery protocol rather than reprogramming.
It was measured once, on thirteen arrays, as a point estimate of **-3.35 years** with no
interval, and then propagated through the pooled estimate as though it were known.

The series carries far more than thirteen arrays bearing on it. It has **33 negative-control
arrays and 21 failed-to-reprogram arrays**, across three donors and four exposure durations in
two experiments, fully crossed. Cells that took the protocol and failed to reprogram are
exactly the comparator: they bear the protocol's cost with the reprogramming effect removed by
construction.

Two things had to be handled before the arithmetic meant anything.

**The confounded cell.** Day 10 appears only in experiment 2, so its batch cannot be separated
from its duration. Including it puts the burden at -0.60 years; dropping it puts it at -3.16.
A single confounded cell moves the answer by 2.6 years, which is most of the quantity being
measured, so it is dropped and the remaining days are blocked on experiment.

**The clustering unit.** Three donors contribute eighteen donor-by-day-by-experiment cells. The
cells are not independent observations of a donor's response, so the interval is taken across
donors, not cells, and three is what three buys.

The result, blocked and donor-clustered:

* protocol burden **-3.16 y (-10.06, +3.74)**, p = 0.19
* apparent effect against untreated controls **-7.81 y (-14.66, -0.96)**, p = 0.039
* comparator-corrected effect **-4.65 y (-18.39, +9.10)**, p = 0.28

Per donor the burden runs -4.62, -4.91 and +0.04 years: two donors carry a substantial
protocol cost and one carries none.

What this settles and what it does not:

* The **-3.35 figure was right in magnitude.** Measured properly on eighteen cells it is
  -3.16, so the conditional corrections this package applied were not fabricated.
* It was **over-stated as a fact.** Its interval spans -10.06 to +3.74 and includes zero, so
  it is a plausible magnitude rather than a known one, and it should have been reported that
  way.
* **Correcting for it costs more precision than three donors can pay.** Subtracting two noisy
  quantities compounds their errors, which is why the corrected effect spans eighteen years in
  each direction. The correction is affordable, but only with more donors.

So the conditionality of the pooled transient estimate is genuine, and the direction of the
conditional correction is now anchored at roughly -3 years rather than left open between zero
and -10. That is the useful half of an answer, and the other half needs the experiment.

Usage:

    python examples/protocol_burden.py --cache /tmp/reprogramming --clock horvath.csv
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

ADULT = 20.0
CONFOUNDED_DAY = 10

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--cache", type=Path, required=True)
parser.add_argument("--clock", type=Path, required=True)
arguments = parser.parse_args()
arguments.cache.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(arguments.clock)
weights_by_cpg = dict(zip(raw.iloc[:, 0].astype(str), raw.iloc[:, 1].astype(float), strict=True))
intercept = float(weights_by_cpg.pop("(Intercept)", 0.696))

path = arguments.cache / "transient.csv"
if not path.exists():
    download_reprogramming_methylation("transient", sorted(weights_by_cpg), path)
frame = read_reprogramming_methylation(path)
frame = frame.loc[:, [not str(c).startswith("Detection") for c in frame.columns]]
present = [cpg for cpg in frame.index if cpg in weights_by_cpg]
weights = np.array([weights_by_cpg[cpg] for cpg in present], dtype=np.float64)
print(f"clock CpGs present: {len(present)}")


def to_years(linear: float) -> float:
    """Horvath's anti-log transform."""
    value = float(linear)
    if value < 0.0:
        return (1.0 + ADULT) * float(np.exp(value)) - 1.0
    return (1.0 + ADULT) * value + ADULT


def arm_of(label: str) -> str | None:
    """Classify one column into its experimental arm."""
    if "failed_to_transiently" in label:
        return "failed"
    if "transiently_reprogrammed" in label:
        return "treated"
    if "negative_control" in label:
        return "control"
    return None


records = []
for column in frame.columns:
    label = str(column)
    donor = re.match(r"(O\d|Y\d)", label)
    day = re.search(r"(\d+)days", label)
    experiment = re.search(r"exp(\d+)", label)
    arm = arm_of(label)
    if not (donor and day and experiment and arm):
        continue
    records.append(
        {
            "donor": donor.group(1),
            "day": int(day.group(1)),
            "experiment": int(experiment.group(1)),
            "arm": arm,
            "linear": float(frame.loc[present, column].to_numpy(dtype=np.float64) @ weights)
            + intercept,
        }
    )
table = pd.DataFrame(records)
print(f"arrays with a usable arm: {len(table)} ({table['arm'].value_counts().to_dict()})")
table = table[table["day"] != CONFOUNDED_DAY]
print(f"after dropping day {CONFOUNDED_DAY}, which exists in one experiment only: {len(table)}")

cells = []
for (donor, day, experiment), group in table.groupby(["donor", "day", "experiment"]):
    control = group[group["arm"] == "control"]["linear"]
    if control.empty:
        continue
    anchor = float(control.mean())
    failed = group[group["arm"] == "failed"]["linear"]
    treated = group[group["arm"] == "treated"]["linear"]
    cells.append(
        {
            "donor": donor,
            "day": day,
            "experiment": experiment,
            "burden": (
                to_years(float(failed.mean())) - to_years(anchor)
                if not failed.empty
                else float("nan")
            ),
            "apparent": (
                to_years(float(treated.mean())) - to_years(anchor)
                if not treated.empty
                else float("nan")
            ),
        }
    )
cell_frame = pd.DataFrame(cells)
print(f"\ndonor-by-day-by-experiment cells: {len(cell_frame)}")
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
        f"  {label:34s} {mean:+7.2f} y ({mean - half:+6.2f}, {mean + half:+6.2f}) "
        f"p={probability:.4f}  n={count}"
    )
    return mean


print("\nclustered at the donor, which is the unit any claim generalises over:")
per_donor_burden = cell_frame.groupby("donor")["burden"].mean()
per_donor_apparent = cell_frame.groupby("donor")["apparent"].mean()
print("  per-donor burden: " + ", ".join(f"{k} {v:+.2f}" for k, v in per_donor_burden.items()))
report(per_donor_burden.to_numpy(), "protocol burden")
report(per_donor_apparent.to_numpy(), "apparent effect vs untreated")
report((per_donor_apparent - per_donor_burden).to_numpy(), "comparator-corrected effect")
print(
    "\nThe -3.35 y this package propagated came from thirteen arrays as a point estimate."
    "\nOn eighteen blocked cells it is -3.16 y, so the magnitude was right and the certainty"
    "\nwas not: its interval includes zero in both directions. Correcting for it costs more"
    "\nprecision than three donors can pay."
)
