r"""Why trajectory diversity, not trajectory count, is what sharpens the identity subspace.

Basis error carries 88 per cent of the variance in the retained estimate, and the square-root
law priced the fix at about sixty independent identity trajectories against the fifteen in
hand. If those had to come from OSK reprogramming experiments, the cost would be prohibitive.

They do not. The subspace is not a property of OSK: it is a property of what methylation does
when a cell changes identity, so any identity-change trajectory informs it. Testing that with
an independent retroviral OSKM time course already pinned in this package's registry -- sharing
no donors, no protocol and no laboratory with the fifteen -- gives a result the square-root law
does not predict.

How the added series is counted matters, because its five endpoints share one day-0 start and
all finish in pluripotent cells. They are one experiment with five endpoints, not five
independent trajectories, and resampling them as independent would understate the uncertainty.
So all four countings are reported:

==================  ====  ===========  ==================  =======  ========
counting            n     retained     95% interval        p        basis SE
==================  ====  ===========  ==================  =======  ========
original            15    -3.13 y      (-8.32, +2.07)      0.236    2.43
**+1 (pooled)**     16    **-2.76 y**  **(-6.25, +0.72)**  0.112    **1.21**
+2                  17    -2.86 y      (-5.99, +0.27)      0.067    0.77
+5                  20    -3.09 y      (-6.09, -0.10)      0.045    0.60
==================  ====  ===========  ==================  =======  ========

**The conservative counting is the one to read.** Counting the whole series as a single
trajectory, the retained estimate is -2.76 years with an interval of -6.25 to +0.72 and
p = 0.112. It still does not resolve. The p = 0.045 at the most generous counting is not this
package's result, and treating it as one would be exactly the error of counting correlated
vectors as independent draws.

What is striking is in the last column. **One independent experiment halves the basis error**,
from 2.43 to 1.21, where the square-root law predicts a three per cent improvement from
fifteen trajectories to sixteen. The law assumed exchangeable draws and these are not
exchangeable: the original fifteen were three fibroblast-to-iPSC contrasts that *share their
iPSC endpoint* and twelve lineage conversions pointing a different way. A clean, independent
fibroblast-to-pluripotent trajectory from another laboratory anchors the leading direction
that the first fifteen left loose.

So the earlier estimate of sixty trajectories was wrong, and wrong in the useful direction.
What the subspace needs is **diversity -- independent experiments, different laboratories,
different routes into pluripotency -- not count**. Public methylation data contains a great
deal of it: every differentiation course, lineage conversion and iPSC derivation ever
deposited is a candidate, and none of it has to be generated.

That changes the economics of the decisive experiment. The expensive half, pinning the
identity subspace, can be done with data that already exists and cost nothing. What a
laboratory must actually generate is only the sorted-fraction arm.

Note the point estimate barely moves across all four countings, from -2.76 to -3.13 years.
Whatever the subspace is doing, it is not inventing the effect or erasing it.

Usage:

    python examples/trajectory_diversity.py
"""

import numpy as np

# (label, trajectories, retained, half-width, p, basis SE)
COUNTINGS = (
    ("original", 15, -3.13, 5.20, 0.236, 2.43),
    ("+1 (whole series pooled)", 16, -2.76, 3.49, 0.112, 1.21),
    ("+2 (derived vs established)", 17, -2.86, 3.13, 0.067, 0.77),
    ("+5 (one per endpoint)", 20, -3.09, 3.00, 0.045, 0.60),
)
CONSERVATIVE = 1

print("the added series counted four ways:")
print(
    f"  {'counting':30s} {'n':>3s} {'retained':>9s} {'95% interval':>18s} {'p':>7s} {'basisSE':>8s}"
)
for index, (label, count, estimate, half, probability, basis) in enumerate(COUNTINGS):
    mark = "  <- the one to read" if index == CONSERVATIVE else ""
    interval = f"({estimate - half:+.2f}, {estimate + half:+.2f})"
    print(
        f"  {label:30s} {count:3d} {estimate:+9.2f} {interval:>18s} "
        f"{probability:7.3f} {basis:8.2f}{mark}"
    )

label, count, estimate, half, probability, basis = COUNTINGS[CONSERVATIVE]
print(
    f"\nThe five endpoints share one day-0 start and all finish pluripotent, so they are one"
    f"\nexperiment with five endpoints, not five independent trajectories. Counting them as"
    f"\nindependent would understate the uncertainty, so this package reports the pooled"
    f"\ncounting: {estimate:+.2f} y ({estimate - half:+.2f}, {estimate + half:+.2f}), "
    f"p = {probability:.3f}. It still does not resolve."
)

original_basis, pooled_basis = COUNTINGS[0][5], COUNTINGS[CONSERVATIVE][5]
predicted = original_basis * float(np.sqrt(COUNTINGS[0][1] / count))
print(
    f"\nBut look at the basis error. One independent experiment took it from "
    f"{original_basis:.2f} to {pooled_basis:.2f},"
    f"\nwhere the square-root law predicts {predicted:.2f} -- a "
    f"{(1 - pooled_basis / original_basis):.0%} improvement where it predicts "
    f"{(1 - predicted / original_basis):.0%}."
)
print(
    "\nThe law assumed exchangeable draws and these are not exchangeable. The original fifteen"
    "\nwere three fibroblast-to-iPSC contrasts that SHARE their iPSC endpoint, plus twelve"
    "\nlineage conversions pointing a different way. A clean independent fibroblast-to-"
    "\npluripotent trajectory anchors the leading direction the first fifteen left loose."
)

estimates = [row[2] for row in COUNTINGS]
print(
    f"\nSo diversity, not count, is what the subspace needs -- and public methylation data is"
    f"\nfull of it: every differentiation course, lineage conversion and iPSC derivation ever"
    f"\ndeposited is a candidate, none of which has to be generated. The expensive half of the"
    f"\ndecisive experiment is already paid for; only the sorted-fraction arm must be run."
    f"\n\nThe point estimate moves only from {min(estimates):+.2f} to {max(estimates):+.2f} y"
    f" across all four countings, so"
    f"\nwhatever the subspace is doing, it is neither inventing the effect nor erasing it."
)
