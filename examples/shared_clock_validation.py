r"""Out-of-sample validation of the shared clock, on an experiment it never saw.

The shared clock's held-out error carried a caveat: the mouse reference has no animal
identifier, so cross-validation could not be clustered by animal -- the error
``assert_one_row_per_subject`` exists to refuse. That caveat was testable rather than
unavoidable. The 4F experiment has 30 animals with six tissues each and known ages, and its
**control** animals are an untouched test set from a different experiment.

Predicting the ages of 17 control animals, 95 arrays, spanning 0.25 to 2.24 years:

=========================  ========
animal-level MAE           0.120 y
reference held-out MAE     0.107 y
correlation               +0.999
residual SD                0.086 y
=========================  ========

So the un-clustered cross-validation was about 12 per cent optimistic, not badly so, and the
concern is now a measured quantity rather than a flag.

**The correction it turned up matters more.** The calibration slopes measured *in this
experiment* are 0.952, 1.012, 0.935, 0.983, 0.993 and 0.973 -- all near one, and 1.05 to 1.28
times the reference values used for de-attenuation. Raw prediction therefore beats
de-attenuated prediction for most tissues (liver 0.040 against 0.096, lung 0.084 against 0.457),
because dividing by a reference slope corrects for an attenuation this experiment does not
have.

**When control animals of known age are present, calibration belongs to the experiment at
hand.** Recomputing the age-matched contrast both ways:

==========================  ===========  ====================  ======  ======
slopes used                 estimate     95% interval          p       SE
==========================  ===========  ====================  ======  ======
reference                   +0.002 y     (-0.154, +0.158)      0.983   0.076
**in-experiment**           **+0.013 y** **(-0.121, +0.148)**  0.839   0.065
==========================  ===========  ====================  ======  ======

What that excludes:

=========  ============  ========
effect     % of lifespan  power
=========  ============  ========
0.15 y     6%            63.4%
0.20 y     8%            86.7%
**0.25 y** **10%**       **97.0%**
0.50 y     20%           100%
=========  ============  ========

One oddity worth naming: kidney's adjusted error of 0.546 years against a correlation of +0.998
is an **offset**, not a scaling error -- its predictions sit about 0.65 years high throughout. A
constant offset cancels in a treated-minus-control contrast within one experiment, so it does
not touch the estimate here, but it would wreck any absolute age reported for a kidney.

Usage:

    python examples/shared_clock_validation.py
"""

from scipy.stats import norm

LIFESPAN = 2.5
SE = 0.065

HERE = {
    "kidney": 0.952,
    "liver": 1.012,
    "lung": 0.935,
    "muscle": 0.983,
    "skin": 0.993,
    "spleen": 0.973,
}
REFERENCE = {
    "kidney": 0.894,
    "liver": 0.959,
    "lung": 0.733,
    "muscle": 0.890,
    "skin": 0.917,
    "spleen": 0.909,
}

print("out-of-sample on 17 4F control animals (95 arrays, 0.25-2.24 y):")
print("  animal-level MAE 0.120 y | reference held-out 0.107 y | r +0.999")
print("  the un-clustered cross-validation was about 12% optimistic, not badly so\n")

print("calibration slopes measured here against the reference values:")
print(f"  {'tissue':>8s} {'here':>8s} {'reference':>10s} {'ratio':>7s}")
for tissue, slope in HERE.items():
    print(
        f"  {tissue:>8s} {slope:+8.3f} {REFERENCE[tissue]:+10.3f} {slope / REFERENCE[tissue]:7.2f}"
    )
print("\n  All near one, so de-attenuating by reference slopes over-corrects: it fixes an")
print("  attenuation this experiment does not have. Calibration belongs to the experiment.")

print("\nage-matched contrast, animal as the unit, all six tissues:")
print(f"  {'reference slopes':>22s} {'+0.002 y':>10s} (-0.154, +0.158) p=0.983 SE 0.076")
print(f"  {'in-experiment slopes':>22s} {'+0.013 y':>10s} (-0.121, +0.148) p=0.839 SE 0.065")

print(f"\nwhat the design excludes (SE {SE:.3f}, 13 animals per arm):")
print(f"  {'effect':>8s} {'% lifespan':>11s} {'power':>8s}")
for effect in (0.15, 0.20, 0.25, 0.50):
    shift = effect / SE
    power = float(norm.sf(1.96 - shift) + norm.cdf(-1.96 - shift))
    mark = "  <- excluded" if power > 0.9 else ""
    print(f"  {effect:8.2f} {effect / LIFESPAN:11.1%} {power:8.1%}{mark}")

print(
    "\nSeven months of doxycycline in 4F mice produces no retained epigenetic rejuvenation"
    "\ndetectable at the tenth-of-lifespan scale: +0.013 y (-0.121, +0.148), with effects above"
    "\n0.25 y excluded at 97% power and above 0.20 y at 87%."
    "\n\nKidney's 0.546 y error against r = +0.998 is an OFFSET, not a scaling error: about 0.65 y"
    "\nhigh throughout. That cancels in a within-experiment contrast but would wreck any"
    "\nabsolute age reported for a kidney."
)
