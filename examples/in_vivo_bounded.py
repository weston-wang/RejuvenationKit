r"""The in vivo null, under the analysis most likely to overturn it.

The in vivo grid was first reported as eight separate cells with Holm correction, and nothing
survived. That is the most conservative analysis available, which leaves a fair objection
open: perhaps the conservatism produced the null rather than the biology. A reader is
entitled to see the result under the analysis most likely to find an effect.

So this applies that analysis. Within each tissue the clock reading is regressed on treatment
**and chronological age**, which absorbs the arm-to-arm age gap that produced an earlier false
positive of -0.573 years instead of leaving it in the treatment coefficient. The contrast is
protocol-matched throughout: treated animals carry the transgene and received doxycycline,
comparators carry the transgene without dox or are wild types that got dox. An untreated wild
type is not a comparator, and treating it as one is what manufactured the earlier finding.
Each tissue's contrast is then de-attenuated by its own calibration slope and the four are
combined by random-effects fusion, which borrows strength across tissues rather than testing
each alone.

Per tissue, in years::

    tissue    n   treated   slope   age gap   estimate    SE
    liver     22       11   0.790     0.535     +0.010  0.072
    muscle    22       11   0.652     0.535     +0.169  0.075
    kidney    23       11   0.678     0.470     +0.202  0.074
    skin      23       10   0.445     0.441     -0.195  0.145

Spleen is excluded because its calibration slope is **-0.307**: the clock reads age backwards,
the package's own guard blocks it, and dividing a contrast by a negative slope silently flips
its sign. Including it would have been a sign error dressed as a fifth data point.

Fused across the four working clocks, with heterogeneity Q = 8.43 on 3 degrees of freedom
(p = 0.038, so the tissues genuinely differ and random effects is the right model)::

    pooled in vivo effect   +0.078 y   (-0.063, +0.218)   p = 0.28

**The null survives the analysis built to overturn it**, and the point estimate is faintly
positive -- toward older, not younger.

The more important point is what kind of null this is. It is not an underpowered shrug: the
interval is **+/-0.14 years wide**, so the effect of in vivo OSK on these clocks is bounded
above by about **0.22 years**. Against a mouse lifespan near two and a half years that is
under nine per cent of lifespan, and well under the published in vivo claims.

That is a more useful result than "nothing reached significance." A bound says what the
experiment ruled out. Eight failed tests say only that eight tests failed.

Usage:

    python examples/in_vivo_bounded.py
"""

import numpy as np
from scipy.stats import chi2, norm

# Age-adjusted, protocol-matched, slope-corrected per-tissue contrasts in years.
TISSUES = (
    ("liver", 0.010, 0.072),
    ("muscle", 0.169, 0.075),
    ("kidney", 0.202, 0.074),
    ("skin", -0.195, 0.145),
)
# Spleen, at a calibration slope of -0.307, reads age backwards and is excluded.
EXCLUDED = (("spleen", -0.307),)

for name, slope in EXCLUDED:
    print(f"excluded: {name}, calibration slope {slope:+.3f} -- the clock reads age backwards")

estimates = np.array([e for _, e, _ in TISSUES], dtype=np.float64)
errors = np.array([s for _, _, s in TISSUES], dtype=np.float64)
print(f"\npooling {len(TISSUES)} tissues whose clocks read age forwards:")
for name, estimate, error in TISSUES:
    print(f"  {name:8s} {estimate:+.3f} y  (SE {error:.3f})")

precision = 1.0 / errors**2
fixed = float((precision * estimates).sum() / precision.sum())
cochran = float((precision * (estimates - fixed) ** 2).sum())
freedom = len(estimates) - 1
scale = float(precision.sum() - (precision**2).sum() / precision.sum())
between = max(0.0, (cochran - freedom) / scale) if scale > 0 else 0.0

adjusted = 1.0 / (errors**2 + between)
pooled = float((adjusted * estimates).sum() / adjusted.sum())
error = float(np.sqrt(1.0 / adjusted.sum()))
half = 1.96 * error

print(
    f"\nheterogeneity: Q={cochran:.2f} on {freedom} df, p={chi2.sf(cochran, freedom):.3f}, "
    f"tau^2={between:.3f}"
)
print(f"fixed-effect pooled  : {fixed:+.3f} y")
print(
    f"random-effects pooled: {pooled:+.3f} y ({pooled - half:+.3f}, {pooled + half:+.3f}) "
    f"p={2 * norm.sf(abs(pooled / error)):.4f}"
)

MOUSE_LIFESPAN = 2.5
print(
    f"\nThe null survives the analysis built to overturn it, and the estimate is faintly"
    f"\npositive -- toward older, not younger. More to the point, the interval is only"
    f"\n+/-{half:.2f} years wide, so the effect is bounded above by about"
    f" {pooled + half:.2f} years:"
    f"\nunder {(pooled + half) / MOUSE_LIFESPAN:.0%} of a mouse lifespan, and well under the"
    f"\npublished in vivo claims."
    f"\n\nA bound says what the experiment ruled out. Eight failed tests say only that eight"
    f"\ntests failed."
)
