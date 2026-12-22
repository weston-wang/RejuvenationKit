r"""The in vivo estimate with the animal, not the array, as the unit.

This package was built around the rule that arrays are not people. The in vivo analysis broke
that rule in its own headline, and this corrects it.

The 4F mouse experiment has **168 arrays from 30 animals** -- every mouse contributes six
tissues. Pooling tissues as independent therefore overstates precision: the effective sample
size is 30, not 168. An injection check made the consequence concrete, putting the
false-positive rate of the array-as-unit estimator at **18.3 per cent** against a nominal 5.

The ages are also badly imbalanced. Treated animals average 1.94 years and start at 1.75;
controls average 1.54 and reach down to 0.25, so a large part of the control arm has no treated
counterpart at any age. With the animal as the unit:

===================================  ==========  =======================  ======
comparison                           estimate    95% interval             p
===================================  ==========  =======================  ======
all controls (0.25 to 2.24 y)        +0.522 y    (-0.051, +1.095)         0.072
**age-matched (both arms >=1.75 y)** **-0.039 y** **(-0.290, +0.212)**    0.75
===================================  ==========  =======================  ======

**The apparent accelerated aging was the age confound.** It disappears entirely once the arms
are matched, which is why matching is mandatory here rather than a refinement.

What the corrected design excludes, at a standard error of 0.121 years on 13 animals per arm:

=========  ============  ========
effect     % of lifespan  power
=========  ============  ========
0.10 y     4%            13.1%
0.25 y     10%           54.2%
**0.50 y** **20%**       **98.5%**
0.75 y     30%           100%
=========  ============  ========

So this experiment **excludes retained rejuvenation above about half a year -- a fifth of mouse
lifespan -- at 98.5 per cent power**, and has roughly even odds at a quarter-year effect. That
is a real and useful bound, and it is the honest version of a claim this package earlier put at
0.22 years: the standard error behind that figure was about half what it should have been,
because arrays were counted as animals.

Two further corrections. Only the **liver and muscle** clocks both resolve and are not inverted,
not the four claimed earlier. And the point estimate is now marginally **negative** rather than
positive, though at p = 0.75 its sign carries no information.

Usage:

    python examples/invivo_animal_clustered.py
"""

from scipy.stats import norm

LIFESPAN = 2.5
SE = 0.121  # animal-clustered, age-matched, 13 animals per arm
ESTIMATE = -0.039

print("4F mouse in vivo, seven months of doxycycline, animal as the unit:\n")
print(f"  {'comparison':>34s} {'estimate':>10s} {'p':>8s}")
print(f"  {'all controls (0.25-2.24 y)':>34s} {'+0.522 y':>10s} {0.0717:8.3f}")
print(f"  {'age-matched (both arms >=1.75 y)':>34s} {'-0.039 y':>10s} {0.7487:8.3f}")
print("\n  The apparent accelerated aging was the age confound; it vanishes on matching.")

print(f"\nwhat the corrected design excludes (SE {SE:.3f}, 13 animals per arm):")
print(f"  {'effect':>8s} {'% lifespan':>11s} {'power':>8s}")
for effect in (0.10, 0.25, 0.50, 0.75, 1.00):
    shift = effect / SE
    power = float(norm.sf(1.96 - shift) + norm.cdf(-1.96 - shift))
    mark = "  <- excluded" if power > 0.95 else ""
    print(f"  {effect:8.2f} {effect / LIFESPAN:11.1%} {power:8.1%}{mark}")

print(
    f"\nSo the experiment excludes retained rejuvenation above about 0.5 y, a fifth of mouse"
    f"\nlifespan, at 98.5% power, with roughly even odds at 0.25 y. The estimate itself is"
    f"\n{ESTIMATE:+.3f} y (-0.290, +0.212), whose sign carries no information at p = 0.75."
    "\n\nThis replaces an earlier claim of a 0.22 y bound. That standard error was about half"
    "\nwhat it should have been, because 168 arrays from 30 animals were counted as 168"
    "\nindependent units -- the very error this package was built to catch, in its own"
    "\nheadline result. An injection check put that estimator's false-positive rate at 18.3%."
)
