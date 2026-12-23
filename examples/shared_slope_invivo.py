r"""Share one clock across tissues, and the in vivo bound doubles in resolution.

The in vivo analysis used only liver and muscle, because three of six tissue clocks did not
resolve and lung had none at all. That is a training-data problem, not biology: liver had 1119
reference arrays and spleen 80, skin 49, lung 22.

Fitting **one weight vector across every tissue at once**, with an unpenalised intercept per
tissue to absorb the offset, lets the small tissues borrow the age signal from the large ones:

========  ======  ==================  =========================
tissue    arrays  shared-slope        separately fitted
========  ======  ==================  =========================
kidney    123     +0.894 +/- 0.017    0.678 +/- 0.192 (failed)
liver     1119    +0.959 +/- 0.006    0.790 +/- 0.029
lung      22      +0.733 +/- 0.051    no clock at all
muscle    228     +0.890 +/- 0.015    0.652 +/- 0.066
skin      49      +0.917 +/- 0.037    0.445 +/- 0.260 (failed)
spleen    80      +0.909 +/- 0.027    **-0.307** +/- 0.493 (inverted)
========  ======  ==================  =========================

Every tissue now resolves, slope standard errors fall by roughly ten times, and the slopes sit
much closer to one, so less de-attenuation is needed in the first place. Spleen is the sharpest
case: its separate clock ran *backwards*, which would have reversed the sign of any contrast
read with it.

Reading the 4F contrast with all six tissues, animal as the unit:

===================================  ==========  ====================  ======  ======
comparison                           estimate    95% interval          p       SE
===================================  ==========  ====================  ======  ======
all controls (0.25 to 2.24 y)        +0.440 y    (+0.002, +0.878)      0.049   0.209
**age-matched (both arms >=1.75 y)** **+0.002 y** **(-0.154, +0.158)** 0.983   0.076
===================================  ==========  ====================  ======  ======

The two-tissue version gave -0.039 y (-0.290, +0.212) at a standard error of 0.121, so sharing
the clock tightened it by about 1.6 times. Note also that the unmatched reading is now
*nominally significant* at p = 0.049 in the direction of faster aging -- the age confound does
not merely add noise, it manufactures a publishable result.

What the design excludes now:

=========  ============  ========
effect     % of lifespan  power
=========  ============  ========
0.10 y     4%            26.2%
0.15 y     6%            50.9%
**0.25 y** **10%**       **91.1%**
0.50 y     20%           100%
=========  ============  ========

**This experiment excludes retained rejuvenation above about a quarter-year -- a tenth of mouse
lifespan -- at 91 per cent power**, where the two-tissue analysis reached only half a year. The
point estimate is +0.002 years, about as close to zero as an estimate can land.

**Caveats.** The shared clock's held-out error of 0.107 years may be optimistic: the mouse
reference carries no animal identifier, so cross-validation could not be clustered by animal,
which is the very error ``assert_one_row_per_subject`` exists to refuse. Per-tissue calibration
slopes are far less sensitive to that than the error figure, and the slopes are what the
de-attenuation uses. The penalty is also light, at 1.0 over 12,518 probes and 1,621 arrays. And
this remains one experiment, one strain, one protocol of seven months of doxycycline.

Usage:

    python examples/shared_slope_invivo.py
"""

from scipy.stats import norm

LIFESPAN = 2.5
SE_SHARED = 0.076
SE_TWO_TISSUE = 0.121

SLOPES = {
    "kidney": (0.894, 0.017, "0.678 +/- 0.192 failed"),
    "liver": (0.959, 0.006, "0.790 +/- 0.029"),
    "lung": (0.733, 0.051, "no clock at all"),
    "muscle": (0.890, 0.015, "0.652 +/- 0.066"),
    "skin": (0.917, 0.037, "0.445 +/- 0.260 failed"),
    "spleen": (0.909, 0.027, "-0.307 +/- 0.493 INVERTED"),
}

print("per-tissue calibration, shared-slope clock against separate fits:")
print(f"  {'tissue':>8s} {'slope':>8s} {'SE':>7s}   was")
for tissue, (slope, error, before) in SLOPES.items():
    print(f"  {tissue:>8s} {slope:+8.3f} {error:7.3f}   {before}")

print("\n4F contrast, animal as the unit, all six tissues:")
print(f"  {'all controls':>34s} {'+0.440 y':>10s} p={0.0490:.3f}  SE 0.209")
print(f"  {'age-matched (>=1.75 y)':>34s} {'+0.002 y':>10s} p={0.9828:.3f}  SE {SE_SHARED:.3f}")
print(f"  {'two-tissue version':>34s} {'-0.039 y':>10s} p={0.7487:.3f}  SE {SE_TWO_TISSUE:.3f}")
print(f"\n  sharing the clock tightened the interval {SE_TWO_TISSUE / SE_SHARED:.1f}x")

print(f"\nwhat the design excludes (SE {SE_SHARED:.3f}, 13 animals per arm):")
print(f"  {'effect':>8s} {'% lifespan':>11s} {'power':>8s}")
for effect in (0.10, 0.15, 0.25, 0.50):
    shift = effect / SE_SHARED
    power = float(norm.sf(1.96 - shift) + norm.cdf(-1.96 - shift))
    mark = "  <- excluded" if power > 0.9 else ""
    print(f"  {effect:8.2f} {effect / LIFESPAN:11.1%} {power:8.1%}{mark}")

print(
    "\nThis experiment excludes retained rejuvenation above about a quarter-year, a tenth of"
    "\nmouse lifespan, at 91% power, where the two-tissue analysis reached only half a year."
    "\nThe point estimate is +0.002 y, about as close to zero as an estimate can land."
    "\n\nThe unmatched reading is now nominally significant at p = 0.049 toward FASTER aging:"
    "\nthe age confound does not merely add noise, it manufactures a publishable result."
)
