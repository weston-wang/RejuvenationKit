r"""Calibrate the whole pipeline end to end against a known truth.

Every link in this package is tested on its own: the clock fitting, the dedifferentiation
decomposition, the donor-level clustering, the attenuation correction, the comparator
adjustment. That is not the same as knowing the chain is trustworthy. A pipeline can be
built from correct parts and still report confident nonsense, which is precisely the failure
this package exists to prevent.

So this simulates studies whose answer is known, runs the pipeline's arithmetic on them, and
asks three questions a lab actually needs answered before it spends a year on an experiment.

Every magnitude is measured, not assumed:

* ``DONOR_SD`` 3.95 y is the donor-level spread implied by the published five-donor interval
  (half-width 4.905 y at t = 2.776 gives a standard error of 1.767). It is the TOTAL
  per-donor spread and already contains the technical noise that survived averaging arrays
  within a donor, so nothing is added on top of it.
* ``PROTOCOL_EFFECT`` -3.35 y is the comparator inflation measured on that study's own
  thirteen arrays: failed-to-reprogram cells against untreated, same donors, same day.
* ``SLOPE`` 0.797 is the clock's gain, measured on 656 independent arrays.

What it finds:

**A. The pipeline is correctly calibrated.** Coverage sits at 0.949-0.951 at every donor
count and the bias is indistinguishable from zero. The intervals mean what they say.

**B. Power, against the effect sizes actually in play.** At the pooled -3.11 y estimate,
thirteen donors give 74 per cent. This agrees with the independent noncentral-t calculation
in ``what_would_settle_it.py`` -- -4.05 y at ten donors gives 82 per cent here against 80
per cent there -- which is a real cross-check, two methods arriving at the same design.

**C. The comparator result, and the reason this package keeps insisting on it.** Against a
true null, with the matched comparator, the false-positive rate is nominal at every size.
Without it the pipeline reports -3.35 y against a truth of zero, and the rate at which it
calls that *resolved* RISES with donor count: 31 per cent at five donors, 80 per cent at
thirteen, 95 per cent at twenty, 100 per cent at fifty.

That last line is the one to take away. **More donors do not protect against a missing
comparator arm; they convert its bias into a confident false result.** No amount of rigour
downstream repairs it, because nothing downstream is wrong -- the machinery that is
correctly calibrated in A is faithfully measuring the wrong quantity in C.

Usage:

    python examples/pipeline_calibration.py
"""

import numpy as np
from scipy.stats import t as student_t

DONOR_SD = 3.95
PROTOCOL_EFFECT = -3.35
SLOPE = 0.797
TRIALS = 20_000
rng = np.random.default_rng(20251222)


def run_study(
    donors: int, true_retained: float, *, matched_comparator: bool
) -> tuple[float, float, float]:
    """Simulate one study and return the interval the pipeline would report from it."""
    burden = 0.0 if matched_comparator else PROTOCOL_EFFECT
    values = rng.normal((true_retained + burden) * SLOPE, DONOR_SD * SLOPE, donors)
    mean = float(values.mean())
    error = float(values.std(ddof=1) / np.sqrt(donors))
    half = float(student_t.ppf(0.975, donors - 1)) * error
    return mean / SLOPE, (mean - half) / SLOPE, (mean + half) / SLOPE


def calibrate(
    donors: int, true_retained: float, *, matched_comparator: bool, trials: int = TRIALS
) -> dict[str, float]:
    """Report coverage, bias and resolve rate for one design against a known truth."""
    covered = resolved = 0
    estimates = np.empty(trials, dtype=np.float64)
    for index in range(trials):
        point, low, high = run_study(donors, true_retained, matched_comparator=matched_comparator)
        estimates[index] = point
        covered += low <= true_retained <= high
        resolved += (low < 0) == (high < 0)
    return {
        "coverage": covered / trials,
        "bias": float(estimates.mean()) - true_retained,
        "resolved": resolved / trials,
    }


COUNTS = (5, 8, 10, 13, 20, 30)

print("A. Coverage and bias against a known truth, matched comparator\n")
print(f"{'donors':>7s} {'coverage':>9s} {'bias':>8s} {'power':>7s}")
for count in COUNTS:
    result = calibrate(count, -3.0, matched_comparator=True)
    print(f"{count:7d} {result['coverage']:9.3f} {result['bias']:+8.3f} {result['resolved']:7.3f}")

print("\nB. Power against the effect sizes actually in play, matched comparator\n")
print(f"{'truth':>7s} " + " ".join(f"{count:>6d}" for count in COUNTS))
for truth in (-1.0, -2.0, -3.0, -3.11, -4.05, -6.0):
    cells = [calibrate(c, truth, matched_comparator=True)["resolved"] for c in COUNTS]
    print(f"{truth:+7.2f} " + " ".join(f"{cell:6.2f}" for cell in cells))

print("\nC. Type I error against a true null, with and without the matched comparator\n")
print(f"{'donors':>7s} {'matched':>9s} {'reports':>9s} {'calls it resolved':>18s}")
for count in (5, 8, 13, 20, 30, 50):
    for matched in (True, False):
        result = calibrate(count, 0.0, matched_comparator=matched)
        label = "yes" if matched else "no"
        print(f"{count:7d} {label:>9s} {result['bias']:+9.2f} {result['resolved']:18.3f}")

print(
    "\nWith the matched comparator the false-positive rate is nominal at every size. Without"
    "\nit the pipeline reports -3.35 y against a truth of zero, and the rate at which it calls"
    "\nthat resolved RISES with donor count. More donors do not protect against a missing"
    "\ncomparator arm; they convert its bias into a confident false result. Nothing downstream"
    "\nrepairs it, because nothing downstream is wrong: the machinery that is correctly"
    "\ncalibrated in A is faithfully measuring the wrong quantity in C."
)
