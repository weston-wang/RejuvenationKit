r"""Pool the two transient-reprogramming studies, then bound what the pooling cannot fix.

Neither published transient study settles the question alone. Gill has the comparator that
matters -- a failed-to-reprogram arm -- but only five donors, and ends unresolved. Sarkar has
eight donors paired within cell type, and resolves, but compares against untreated cells.
Together they cross the ten-donor threshold the design page sets.

So this does three things the single-study analyses cannot, in increasing order of how much
they change the answer:

1. **Pool at donor level across both studies.** Donor is the unit a claim generalises over,
   and thirteen of them is past the threshold.
2. **Correct for attenuation** using Horvath's slope measured on 656 independent arrays,
   rather than on the eight or thirteen samples in hand, which cannot pin it. Since the
   correction divides by a slope below one, it moves the estimate away from zero.
3. **Bound the comparator.** Eight of the thirteen donors compare against untreated cells,
   and the Gill series measured on its own arrays what that choice is worth. Carrying that
   measurement across is an assumption, so it is reported as a bound rather than applied.

The third dominates the other two, which is the finding: at this point the comparator is
worth more than the sample size, and no amount of pooling repairs it.

Usage:

    python examples/pooled_transient_estimate.py
"""

import numpy as np
from scipy.stats import t as student_t

# Per-donor retained years, taken from the two shipped analyses in this directory.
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
EXTERNAL_SLOPE = 0.797  # Horvath on 656 independent blood arrays, SE 0.013
COMPARATOR_INFLATION = -3.35  # untreated minus protocol-matched, Gill's own 13 arrays


def interval(values: list[float], label: str) -> tuple[float, float, int]:
    """Report a donor-clustered mean with its t interval, and say whether it resolves."""
    array = np.array(values, dtype=np.float64)
    count = len(array)
    mean = float(array.mean())
    error = float(array.std(ddof=1) / np.sqrt(count))
    critical = float(student_t.ppf(0.975, count - 1))
    probability = float(2 * student_t.sf(abs(mean / error), count - 1))
    low, high = mean - critical * error, mean + critical * error
    verdict = "RESOLVED" if (low < 0) == (high < 0) else ""
    print(
        f"{label:36s} {mean:+6.2f} y  SE {error:4.2f}  "
        f"95% CI ({low:+6.2f}, {high:+6.2f})  p={probability:.4f}  n={count:2d} {verdict}"
    )
    return mean, error, count


print("--- 1. Donor-level pooling across both transient studies ---\n")
gill_mean, gill_error, gill_count = interval(list(GILL.values()), "  Gill (matched comparator)")
sarkar_mean, sarkar_error, sarkar_count = interval(
    list(SARKAR.values()), "  Sarkar (untreated comparator)"
)
pooled_mean, pooled_error, pooled_count = interval(
    list(GILL.values()) + list(SARKAR.values()), "  pooled"
)

# Pooling two studies is only honest if they are not detectably different. This is a weak
# test at these sample sizes, so it licenses pooling rather than proving homogeneity.
difference = gill_mean - sarkar_mean
difference_error = float(np.sqrt(gill_error**2 + sarkar_error**2))
welch_df = difference_error**4 / (
    gill_error**4 / (gill_count - 1) + sarkar_error**4 / (sarkar_count - 1)
)
welch_p = float(2 * student_t.sf(abs(difference / difference_error), welch_df))
print(
    f"\n  between-study difference {difference:+.2f} y (SE {difference_error:.2f}), "
    f"Welch p = {welch_p:.3f}"
)
print(
    "  No detectable heterogeneity, which at five and eight donors is weak evidence of"
    "\n  similarity rather than strong evidence: it permits pooling, it does not justify it."
)

print("\n--- 2. Attenuation correction, from an external slope ---\n")
print(
    f"  The thirteen samples here cannot pin a slope, so Horvath's gain measured on 656"
    f"\n  independent arrays is used instead: {EXTERNAL_SLOPE}. Correction divides by it, so it"
    f"\n  moves the estimate away from zero rather than toward it."
)
corrected = pooled_mean / EXTERNAL_SLOPE
print(f"\n  uncorrected {pooled_mean:+.2f} y | corrected {corrected:+.2f} y")
print(f"  bracket ({pooled_mean:+.2f}, {corrected:+.2f}) y")
print(
    "\n  The external slope is measured on blood and applied to fibroblasts and endothelial"
    "\n  cells, so the corrected end is itself an approximation, which is why both ends are"
    "\n  carried rather than one being reported as the answer."
)

print("\n--- 3. The comparator bound, which dominates both ---\n")
share = sarkar_count / pooled_count
adjusted = pooled_mean - COMPARATOR_INFLATION * share
print(
    f"  {share:.0%} of pooled donors compare against untreated rather than protocol-matched"
    f"\n  cells. Gill measured that choice as worth {COMPARATOR_INFLATION:+.2f} y on its"
    f"\n  own arrays."
)
print(f"\n  pooled as published                 {pooled_mean:+.2f} y")
print(f"  pooled, if that inflation carries   {adjusted:+.2f} y")
print(
    f"\n  Taking the attenuation bracket and the comparator bound together, the honest range"
    f"\n  for the retained effect of transient reprogramming is"
    f" ({adjusted:+.2f}, {corrected:+.2f}) y."
)
print(
    "\n  Its lower end does not exclude zero. So the resolved pooled estimate is real but"
    "\n  conditional: it holds if the untreated comparator is not inflating those eight"
    "\n  donors, and the one measurement available says such comparators do inflate."
)
print(
    "\nWhat this means for the next experiment: thirteen donors was enough to resolve the"
    "\neffect and is not enough to characterise it. The binding constraint has moved from"
    "\nsample size to design -- a transient-reprogramming study with a failed-to-reprogram or"
    "\nvehicle arm AND ten or more donors would settle in one go what neither published study"
    "\ncan settle together. That study does not exist yet, and it is not an expensive one."
)
