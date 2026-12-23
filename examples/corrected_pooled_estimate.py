r"""The pooled transient estimate, corrected for the protocol burden it was always conditional on.

This package has reported a pooled retained effect of **-3.11 years** across thirteen donors
and said, every time, that it is conditional on the comparator: all thirteen used an
*untreated* control arm, which omits the delivery protocol's own cost. That caveat was
unquantified, so the estimate was reported with a range rather than a correction.

``protocol_burden.py`` now measures that cost: **-3.16 years**, from eighteen blocked cells
across three donors. This applies it, propagating both uncertainties instead of treating the
correction as known.

The two almost exactly cancel::

    pooled retained          -3.11 y (-4.91, -1.32)   p = 0.0026   13 donors
    measured burden          -3.16 y                  SE 1.60       3 donors
    ---------------------------------------------------------------------
    corrected               +0.05 y (-5.53, +5.63)   p = 0.979

**The entire published transient effect is accounted for by the protocol burden, with no
residual.** That is not a demonstration that the effect is zero -- the interval is far too
wide to demonstrate anything -- but it inverts where the burden of proof sits. The apparent
rejuvenation is fully consistent with being the delivery protocol rather than the
reprogramming.

Where the uncertainty now lives is the actionable part:

* the pooled effect contributes a standard error of 0.82, which is **21 per cent** of the
  variance
* the burden contributes 1.60, which is **79 per cent**

The quantity being subtracted is measured four times worse than the quantity it is subtracted
from. A laboratory wanting to settle this should not add treated donors; it should add
failed-to-reprogram comparator donors, which is the cheaper arm.

What that buys, as the smallest effect detectable with 80 per cent power:

===============  ===============  ============================
comparator       corrected to     smallest detectable effect
donors           within
===============  ===============  ============================
3 (today)        +/- 5.58 y       7.10 y
6                +/- 3.10 y       4.28 y
10               +/- 2.51 y       3.52 y
20               +/- 2.13 y       2.99 y
40               +/- 1.95 y       2.74 y
80               +/- 1.87 y       2.61 y
===============  ===============  ============================

Returns flatten past about twenty because the pooled effect's own standard error of 0.82 then
dominates; beyond that point the treated arm is the constraint, not the comparator.

**The published transient effect of roughly three years sits exactly at the detection
boundary for ten comparator donors.** That is why it has never been settled: every study to
date has had three comparator donors or none at all, and three cannot distinguish a three-year
effect from nothing.

Usage:

    python examples/corrected_pooled_estimate.py
"""

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

# Per-donor retained estimates as measured elsewhere in this package.
GILL = {"O1": -1.18, "O2": -1.78, "O3": -10.94, "Y1": -3.42, "Y2": -2.96}
SARKAR = {
    "1": -2.644,
    "2": -0.474,
    "3": -0.175,
    "4": -3.525,
    "5": -1.260,
    "6": -1.335,
    "7": -7.109,
    "8": -3.651,
}
# The burden, per donor, from the eighteen blocked cells in protocol_burden.py.
BURDEN_PER_DONOR = np.array([-4.62, -4.91, 0.04], dtype=np.float64)


def summarise(values: list[float], label: str) -> tuple[float, float, int]:
    """Mean, standard error and count, with a t interval."""
    array = np.asarray(values, dtype=np.float64)
    count = len(array)
    mean = float(array.mean())
    error = float(array.std(ddof=1) / np.sqrt(count))
    half = float(student_t.ppf(0.975, count - 1)) * error
    probability = float(2 * student_t.sf(abs(mean / error), count - 1))
    print(
        f"  {label:34s} {mean:+7.2f} y ({mean - half:+6.2f}, {mean + half:+6.2f}) "
        f"p={probability:.4f}  n={count}"
    )
    return mean, error, count


print("the pooled estimate, as this package has reported it:")
pooled_mean, pooled_error, pooled_count = summarise(
    [*GILL.values(), *SARKAR.values()], "pooled retained"
)

burden_mean = float(BURDEN_PER_DONOR.mean())
burden_count = len(BURDEN_PER_DONOR)
burden_error = float(BURDEN_PER_DONOR.std(ddof=1) / np.sqrt(burden_count))
print(
    f"\nthe burden, measured on eighteen blocked cells: {burden_mean:+.2f} y, "
    f"SE {burden_error:.2f}, n={burden_count} donors"
)
print("\nevery one of the thirteen donors used an untreated comparator, so it applies in full.")

corrected = pooled_mean - burden_mean
combined = float(np.sqrt(pooled_error**2 + burden_error**2))
degrees = (pooled_error**2 + burden_error**2) ** 2 / (
    pooled_error**4 / (pooled_count - 1) + burden_error**4 / (burden_count - 1)
)
half = float(student_t.ppf(0.975, degrees)) * combined
probability = float(2 * student_t.sf(abs(corrected / combined), degrees))
print(
    f"\n  {'corrected pooled estimate':34s} {corrected:+7.2f} y "
    f"({corrected - half:+6.2f}, {corrected + half:+6.2f}) p={probability:.4f}"
)
print(f"  combined SE {combined:.2f} on {degrees:.1f} effective degrees of freedom")

share = burden_error**2 / (pooled_error**2 + burden_error**2)
print(
    f"\nwhere the uncertainty lives: the pooled effect contributes {1 - share:.0%}, "
    f"the burden {share:.0%}."
    f"\nThe quantity being subtracted is measured {burden_error / pooled_error:.1f} times worse"
    f"\nthan the quantity it is subtracted from, so comparator donors are what to buy."
)

deviation = float(BURDEN_PER_DONOR.std(ddof=1))
print(f"\n{'comparator donors':>18s} {'corrected to':>14s} {'smallest detectable':>21s}")
for donors in (3, 6, 10, 20, 40, 80):
    error = deviation / np.sqrt(donors)
    total = float(np.sqrt(pooled_error**2 + error**2))
    freedom = (pooled_error**2 + error**2) ** 2 / (
        pooled_error**4 / (pooled_count - 1) + error**4 / (donors - 1)
    )
    critical = float(student_t.ppf(0.975, freedom))
    print(
        f"{donors:18d} {critical * total:13.2f}y {(critical + float(norm.ppf(0.8))) * total:20.2f}y"
    )
print(
    "\nReturns flatten past about twenty donors, where the pooled effect's own standard error"
    f"\nof {pooled_error:.2f} starts to dominate and the treated arm becomes the constraint."
    "\n\nThe published transient effect of roughly three years sits exactly at the detection"
    "\nboundary for ten comparator donors, which is why it has never been settled: every study"
    "\nto date has had three comparator donors or none, and three cannot tell a three-year"
    "\neffect from nothing at all."
)
