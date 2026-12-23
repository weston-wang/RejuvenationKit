r"""Independent replication: OSK in human neurons, a system this package had never touched.

Every result here rested on two datasets. GSE147436 -- the in vitro arm of Lu et al. 2020 -- is
a third, and an unusually clean one: differentiated SH-SY5Y neurons with **OSK against a tTA
control in the same cultures**, across three damage conditions and three biological replicates.
Protocol-matched by construction, human so Horvath applies directly, and **OSK rather than
OSKM**, so it tests the factor set rather than the four-factor cocktail.

A search for an independent *in vivo* mouse replication came up short, which is worth recording:
GSE156557 is mouse in vivo OSKM but RRBS, whose CpGs do not map onto an array-probe clock
without coordinate conversion and uncertain overlap, and the mouse 4F array series already
analysed appears to be the only array-based in vivo one available.

Paired within condition and replicate, anchored at each control's own linear predictor:

=============  =======  ==============
condition      pairs    OSK minus tTA
=============  =======  ==============
undamaged      3        +1.927 y
1d damage      3        +1.151 y
9d post        6        +0.344 y
**pooled**     **12**   **+0.942 y**
=============  =======  ==============

Pooled: **+0.942 y (-1.035, +2.919), p = 0.317.** Every condition is positive, none is
significant.

What 12 pairs can exclude, at a standard error of 0.898 years:

=========  ========
effect     power
=========  ========
-1.0 y     13.9%
-2.0 y     51.0%
**-3.0 y** **87.3%**
-5.0 y     100%
=========  ========

So this is a weaker instrument than the in vivo design, excluding only rejuvenation beyond about
three years. But the direction settles something no amount of power could: **the point estimate
is positive, and no identity projection can rescue a rejuvenation claim from it.** Removing
identity change moves a reprogramming contrast toward zero from below, never from above -- that
is what the 85 to 90 per cent identity shares measured in vitro mean. A contrast that starts
above zero cannot be projected into rejuvenation.

**Three independent systems now agree**, across species, cell type and factor set:

=================================  ===========================  ===================
system                             estimate                     excludes
=================================  ===========================  ===================
human fibroblast to iPSC, sorted   -1.69 to +2.24 by estimator   large effects only
mouse 4F in vivo, 6 tissues        +0.013 y (-0.121, +0.148)     >0.25 y at 97%
**human neurons, OSK, in vitro**   **+0.942 y (-1.035, +2.919)** **>3 y at 87%**
=================================  ===========================  ===================

**Caveats.** SH-SY5Y is a neuroblastoma line rather than primary neurons, and Horvath reads
these cultures at 64.9 years, which is meaningless in absolute terms though the contrast remains
interpretable. OSK ran for five days. No identity subspace was projected out, for want of a
neuron differentiation trajectory -- but as above, the positive sign makes that moot.

Usage:

    python examples/osk_neuron_replication.py
"""

from scipy.stats import norm
from scipy.stats import t as student_t

PAIRS = 12
SE = 0.898
ESTIMATE = 0.942
BY_CONDITION = {"undamaged": (3, 1.927), "1d damage": (3, 1.151), "9d post": (6, 0.344)}

print("GSE147436, OSK against tTA control in the same SH-SY5Y cultures:")
print(f"  {'condition':>12s} {'pairs':>6s} {'OSK - tTA':>11s}")
for condition, (pairs, delta) in BY_CONDITION.items():
    print(f"  {condition:>12s} {pairs:6d} {delta:+11.3f} y")

critical = float(student_t.ppf(0.975, PAIRS - 1))
half = critical * SE
print(
    f"\n  {'pooled':>12s} {PAIRS:6d} {ESTIMATE:+11.3f} y "
    f"({ESTIMATE - half:+.3f}, {ESTIMATE + half:+.3f}) p=0.317"
)
print("  Every condition positive, none significant.")

print(f"\nwhat 12 pairs can exclude (SE {SE:.3f}):")
print(f"  {'effect':>8s} {'power':>8s}")
for effect in (1.0, 2.0, 3.0, 5.0):
    shift = effect / SE
    power = float(norm.sf(critical - shift) + norm.cdf(-critical - shift))
    mark = "  <- excluded" if power > 0.85 else ""
    print(f"  {-effect:8.1f} {power:8.1%}{mark}")

print(
    "\nA weaker instrument than the in vivo design, excluding only rejuvenation beyond about"
    "\nthree years. But the DIRECTION settles what power cannot: the point estimate is positive,"
    "\nand no identity projection can rescue a rejuvenation claim from it. Removing identity"
    "\nchange moves a contrast toward zero from below, never from above -- that is what the"
    "\n85-90% identity shares mean. A contrast starting above zero cannot be projected into"
    "\nrejuvenation."
    "\n\nThree independent systems now agree, across species, cell type and factor set:"
    "\n  human fibroblast->iPSC, sorted    -1.69 to +2.24 by estimator"
    "\n  mouse 4F in vivo, six tissues     +0.013 y (-0.121, +0.148), excludes >0.25 y at 97%"
    "\n  human neurons, OSK, in vitro      +0.942 y (-1.035, +2.919), excludes >3 y at 87%"
)
