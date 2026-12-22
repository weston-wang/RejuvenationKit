r"""Where the sorted contrast's variance lives, and what the decisive experiment actually costs.

The retained estimate from the sorted fractions is -3.13 years at p = 0.0501: a result at the
exact edge of what four donors resolve. The temptation at that boundary is to find a model
that reads 0.049 instead. This asks the useful question instead -- where the variance is, and
therefore what to buy -- which has an answer that does not depend on which side of 0.05 the
current p-value falls.

Decomposing the eleven within-culture contrasts:

* donor explains **11 per cent** of the sum of squares
* timepoint explains **23 per cent**
* residual is **66 per cent**

and the variance components give a within-donor SD of **6.22 years** against a between-donor
component that estimates to **zero**, an intraclass correlation of 0.000.

That is the finding, and it is counterintuitive. Every donor's retained value sits inside the
same within-donor spread, so there is no donor-level variance to average down. The standard
error then depends only on the **total number of sorted cultures**, which makes donors and
timepoints interchangeable: four donors at six days gives a standard error of 1.27, and eight
donors at three days gives 1.27 exactly.

So the decisive experiment is much cheaper than recruiting ten donors with a
failed-to-reprogram arm. About **forty-eight sorted cultures** -- eight donors at six
timepoints, or six donors at eight -- detects the measured 3.13 years at eighty per cent
power. Sorting more timepoints out of cultures a laboratory is already running costs a
fraction of recruiting donors.

===========  ===========  ========  =============  ===========
donors       days each    SE        half-width     detectable
===========  ===========  ========  =============  ===========
4 (today)    3            1.80      5.72           7.23
4            6            1.27      4.04           5.11
6            6            1.04      2.67           3.54
8            6            0.90      2.12           2.88
10           6            0.80      1.82           2.49
===========  ===========  ========  =============  ===========

**One caveat that matters.** A between-donor variance of zero is estimated from four donors by
a moment estimator that truncates at zero, so it is a floor rather than a measurement. A design
that assumed strict interchangeability would be betting on it. Keeping six or more donors
hedges that at little cost, which is why the row to plan from is six-by-six rather than
four-by-twelve.

Usage:

    python examples/sorted_design.py
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

# The eleven within-culture contrasts from sorted_fraction_verdict.py.
CONTRASTS = [
    ("O1", 11, 5.81),
    ("O1", 15, -7.36),
    ("O2", 9, -3.80),
    ("O2", 11, 3.61),
    ("O2", 15, -9.35),
    ("Y1", 9, 0.46),
    ("Y1", 11, -5.35),
    ("Y1", 15, -4.02),
    ("Y2", 9, -9.62),
    ("Y2", 11, -5.67),
    ("Y2", 15, -1.47),
]

frame = pd.DataFrame(CONTRASTS, columns=["donor", "day", "retained"])
grand = float(frame["retained"].mean())
print(
    f"contrasts: {len(frame)} | donors: {frame['donor'].nunique()} "
    f"| days: {sorted(frame['day'].unique())} | grand mean {grand:+.2f} y\n"
)

donor_means = frame.groupby("donor")["retained"].mean()
day_means = frame.groupby("day")["retained"].mean()
print("per-donor means: " + ", ".join(f"{k} {v:+.2f}" for k, v in donor_means.items()))
print("per-day means:   " + ", ".join(f"{int(k)}d {v:+.2f}" for k, v in day_means.items()))

total = float(((frame["retained"] - grand) ** 2).sum())
donor_ss = float(
    sum(len(g) * (g["retained"].mean() - grand) ** 2 for _, g in frame.groupby("donor"))
)
day_ss = float(sum(len(g) * (g["retained"].mean() - grand) ** 2 for _, g in frame.groupby("day")))
print(
    f"\nsum of squares: donor {donor_ss / total:.0%}, day {day_ss / total:.0%}, "
    f"residual {(total - donor_ss - day_ss) / total:.0%}"
)

within = float(frame.groupby("donor")["retained"].var(ddof=1).mean())
per_donor = len(frame) / frame["donor"].nunique()
between = max(0.0, float(donor_means.var(ddof=1)) - within / per_donor)
print(f"\nwithin-donor SD : {np.sqrt(within):.2f} y")
print(f"between-donor SD: {np.sqrt(between):.2f} y")
print(f"intraclass correlation: {between / (between + within) if between + within else 0.0:.3f}")

count = frame["donor"].nunique()
mean = float(donor_means.mean())
error = float(donor_means.std(ddof=1) / np.sqrt(count))
half = float(student_t.ppf(0.975, count - 1)) * error
print(
    f"\nthe donor-clustered estimate: {mean:+.2f} y ({mean - half:+.2f}, {mean + half:+.2f}) "
    f"p={2 * student_t.sf(abs(mean / error), count - 1):.4f}  n={count}"
)

print(f"\n{'donors':>7s} {'days each':>10s} {'SE':>7s} {'half-width':>11s} {'detectable':>11s}")
for donors in (4, 6, 8, 10, 14):
    for days in (3, 6):
        spread = float(np.sqrt((between + within / days) / donors))
        critical = float(student_t.ppf(0.975, donors - 1))
        print(
            f"{donors:7d} {days:10d} {spread:7.2f} {critical * spread:11.2f} "
            f"{(critical + float(norm.ppf(0.8))) * spread:11.2f}"
        )

print(
    "\nThe between-donor component estimates to zero, so the standard error depends only on"
    "\nthe TOTAL number of sorted cultures and donors trade against timepoints one for one."
    "\nAbout forty-eight cultures detects the measured 3.13 y at eighty per cent power, which"
    "\nis far cheaper than recruiting ten donors: sorting more timepoints out of cultures a"
    "\nlab already runs costs a fraction of recruitment."
    "\n\nBut a between-donor variance of zero is a moment estimate from four donors, truncated"
    "\nat zero, so it is a floor and not a measurement. Plan from six donors by six days"
    "\nrather than four by twelve, which hedges that at little cost."
)
