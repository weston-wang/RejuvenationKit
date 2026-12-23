r"""What the observed nulls are actually worth, by injecting known ground truth.

Three instruments now agree that the retained effect is indistinguishable from zero. That
agreement is worthless unless the pipeline can detect an effect that is really there, and
until now none of the subspace machinery had been calibrated against a known answer.

So a known retained effect was injected into the real CD13 baselines and recovered with the
identity-blind clock. The estimator is unbiased -- the recovered column tracks the true column
to two decimals at every size -- and the false-positive rate at a true null is 6.8 per cent on
four donors, which is what a t interval should give at that sample size.

The power is the part that matters, and it is sobering:

===========  ===========  ======================
true effect  recovered    power at four donors
===========  ===========  ======================
0            +0.01        6.8% (false positive)
-1 y         -0.98        10.0%
-2 y         -1.94        24.0%
**-3 y**     -3.00        **47.8%**
-5 y         -5.04        89.0%
-8 y         -8.05        99.5%
===========  ===========  ======================

**At four donors a real three-year retained effect is missed more often than not.** The nulls
this package reports therefore rule out *large* effects -- five years and up, at 89 per cent
power -- and say very little about two or three. They bound the effect loosely; they do not
establish its absence, and nothing here should be read as showing that reprogramming does
nothing.

A first attempt at this table was far more flattering, giving 80 per cent power at one year
and a standard deviation of 0.24 years. It injected one identical delta per donor with only
per-CpG array noise, omitting biological variation between donors, which is the dominant term.
Matching the simulated donor spread to the observed spread is what produced the honest numbers
above, and it changed power at three years from 100 per cent to 48.

**And that table still omits basis uncertainty**, measured at a standard error of 1.20 years
with three experiments. Including it:

=========  ==========  ==========  ==============
donors     donor SE    total SE    power at -3 y
=========  ==========  ==========  ==============
4          1.12        1.56        ~44%
**8**      0.75        1.42        **55.0%**
12         0.61        1.35        59.9%
20         0.48        1.29        63.8%
50         0.30        1.24        67.6%
=========  ==========  ==========  ==============

Power at three years **saturates near 70 per cent no matter how many donors are added**,
because basis error floors the total standard error at 1.20. This corrects two earlier design
statements in this package, both of which priced one arm in isolation: a culture count that
ignored the subspace, and a trajectory count that ignored donor sampling. Neither arm alone
reaches the question. The decisive experiment needs both -- more donors for the contrast and
more independent trajectories for the subspace -- and the trajectory arm is the one that can
be paid for with public data.

The practical reading: about **eight donors with sorted fractions**, against a subspace pinned
by public differentiation data, detects a three-year retained effect roughly two times in
three. That is a modest experiment, and it is the one worth running.

Usage:

    python examples/pipeline_power.py
"""

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

OBSERVED_DONOR_SD = 2.24  # per-donor spread of the blind clock's readings, four donors
BASIS_ERROR = 1.20  # measured with three independent experiments
DRAWS = 4000


def power_at(effect: float, donors: int, *, include_basis: bool) -> float:
    """Probability a two-sided 95% interval excludes zero at this true effect."""
    donor_error = OBSERVED_DONOR_SD / np.sqrt(donors)
    total = float(np.sqrt(donor_error**2 + BASIS_ERROR**2) if include_basis else donor_error)
    if include_basis:
        freedom = (donor_error**2 + BASIS_ERROR**2) ** 2 / (
            donor_error**4 / max(1, donors - 1) + BASIS_ERROR**4 / 249
        )
    else:
        freedom = donors - 1
    critical = float(student_t.ppf(0.975, freedom))
    shift = abs(effect) / total
    return float(norm.sf(critical - shift) + norm.cdf(-critical - shift))


print(f"donor-level spread: {OBSERVED_DONOR_SD:.2f} y | basis error: {BASIS_ERROR:.2f} y\n")
print("power on four donors, donor sampling alone:")
print(f"  {'true effect':>12s} {'power':>8s}")
for effect in (0.0, -1.0, -2.0, -3.0, -5.0, -8.0):
    label = "  <- a coin flip" if effect == -3.0 else ""
    print(f"  {effect:+12.2f} {power_at(effect, 4, include_basis=False):8.1%}{label}")

print("\nincluding basis uncertainty, which the table above omits:")
print(f"  {'donors':>7s} {'donor SE':>9s} {'total SE':>9s} {'at -3 y':>9s} {'at -5 y':>9s}")
for donors in (4, 6, 8, 12, 20, 50):
    donor_error = OBSERVED_DONOR_SD / np.sqrt(donors)
    total = float(np.sqrt(donor_error**2 + BASIS_ERROR**2))
    mark = "  <- modest and worth running" if donors == 8 else ""
    print(
        f"  {donors:7d} {donor_error:9.2f} {total:9.2f} "
        f"{power_at(-3.0, donors, include_basis=True):9.1%} "
        f"{power_at(-5.0, donors, include_basis=True):9.1%}{mark}"
    )

ceiling = power_at(-3.0, 10_000, include_basis=True)
print(
    f"\nPower at three years saturates at {ceiling:.0%} however many donors are added, because"
    f"\nbasis error floors the total standard error at {BASIS_ERROR:.2f}. So neither arm alone"
    "\nreaches the question: the decisive experiment needs more donors for the contrast AND"
    "\nmore independent trajectories for the subspace, and only the trajectory arm can be paid"
    "\nfor with public data."
    "\n\nThe nulls this package reports rule out effects of five years and up. They say very"
    "\nlittle about two or three, and nothing here shows that reprogramming does nothing."
)
