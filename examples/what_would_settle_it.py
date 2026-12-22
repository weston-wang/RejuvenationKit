r"""Size the experiments that would settle what the published corpus cannot.

Every other example in this directory measures something and mostly finds it unresolved.
This one inverts the question: given what those analyses measured -- the donor-level spread,
the technical share of it, the comparator inflation -- how large does each study have to be?

That is the part a lab can act on. The estimates here are not predictions about whether OSK
rejuvenates; they are the sample sizes at which the question stops being open, computed from
measured variance rather than assumed effect sizes.

Three separate questions need three separate designs, and they do not have the same answer:

1. **Does transient OSK reduce retained methylation age at all?** Donor-limited.
2. **Is the effect reprogramming, or the protocol?** Needs the failed-to-reprogram arm, and
   the comparator choice is worth about a third of the apparent effect.
3. **Does it scale with induction duration?** The most expensive of the three by far.

Usage:

    python examples/what_would_settle_it.py
"""

import numpy as np
from scipy.stats import nct
from scipy.stats import t as student_t

# Measured inputs, each from a named example in this directory. Nothing here is assumed.
OBSERVED_EFFECT = -4.05  # donor-level pooled retained years, published_corpus_assessment.py
INTERVAL = (-8.96, 0.85)  # its 95 per cent interval
DONORS = 5  # O1, O2, O3, Y1, Y2 -- O1 and O2 appear in both arms at the same age
TECHNICAL_SD = 12.96  # retained_variance_components on 13 replicate pairs
TOTAL_RESIDUAL_SD = 11.18  # transient_reprogramming_verdict.py
REPLICATE_PAIRS = 13
# Measured on the transient arm's own within-donor contrast, NOT on the pooled estimate
# above: these are different quantities and must not be subtracted from one another.
AGAINST_UNTREATED = -10.27  # transient_reprogramming_verdict.py, 13 matched arrays
AGAINST_MATCHED = -6.91  # the same 13 arrays, protocol-matched comparator
COMPARATOR_INFLATION = AGAINST_UNTREATED - AGAINST_MATCHED
DOSE_ARRAYS_PER_DONOR = 152  # samples_per_cell at 1 y/day, 80 per cent power


def donors_needed(
    effect: float, spread: float, *, power: float = 0.8, alpha: float = 0.05
) -> int | None:
    """Return the smallest donor count whose two-sided t test reaches ``power``."""
    for count in range(3, 400):
        degrees = count - 1
        noncentrality = abs(effect) / (spread / np.sqrt(count))
        critical = student_t.ppf(1 - alpha / 2, degrees)
        attained = (
            1
            - nct.cdf(critical, degrees, noncentrality)
            + nct.cdf(-critical, degrees, noncentrality)
        )
        if attained >= power:
            return count
    return None


half_width = (INTERVAL[1] - INTERVAL[0]) / 2
standard_error = half_width / student_t.ppf(0.975, DONORS - 1)
donor_sd = standard_error * np.sqrt(DONORS)

print("=" * 78)
print("WHAT WOULD SETTLE IT")
print("=" * 78)
print(
    f"\nMeasured donor-level spread: SD {donor_sd:.2f} y, from the pooled estimate of"
    f"\n{OBSERVED_EFFECT:+.2f} y with 95% CI ({INTERVAL[0]:+.2f}, {INTERVAL[1]:+.2f})"
    f" on {DONORS} donors."
)

print("\n--- Question 1: does transient OSK reduce retained age at all? ---\n")
print(f"{'if the true effect is':>24} {'80% power':>11} {'90% power':>11}")
for effect in (-2.0, -3.0, OBSERVED_EFFECT, -5.0, -7.0, -10.0):
    eighty = donors_needed(effect, donor_sd)
    ninety = donors_needed(effect, donor_sd, power=0.9)
    marker = "  <- the observed effect" if effect == OBSERVED_EFFECT else ""
    print(f"{effect:>22.2f} y {eighty:>11} {ninety:>11}{marker}")

needed = donors_needed(OBSERVED_EFFECT, donor_sd)
print(
    f"\nThe study in hand had {DONORS} donors. At its own observed effect it needed"
    f" {needed}."
    f"\nThat is the whole result: not a failed intervention, an underpowered design, and"
    f"\nthe shortfall is a factor of {needed / DONORS:.0f}, not of ten."
)

print("\n--- What a better clock buys, and what it does not ---\n")
print(
    f"Technical SD is {TECHNICAL_SD} y against a total residual of {TOTAL_RESIDUAL_SD} y, so"
    f"\nwithin sampling error the entire within-donor spread is clock noise. Technical noise"
    f"\nreaches the donor-level SD through each donor's own contrast, so a better instrument"
    f"\ndoes reduce the donor requirement -- but it cannot reduce it below the between-donor"
    f"\nfloor, which is what dominates at small n."
)
print(f"\n{'clock precision':>16} {'donor SD':>10} {'donors at 80%':>14}")
per_donor_technical = TECHNICAL_SD / np.sqrt(REPLICATE_PAIRS)
for factor in (1, 2, 3, 4):
    removed = per_donor_technical**2 * (1 - 1 / factor**2)
    shrunk = float(np.sqrt(max(donor_sd**2 - removed, 0.01)))
    print(f"{factor}x{'':>14} {shrunk:>10.2f} {donors_needed(OBSERVED_EFFECT, shrunk):>14}")
print(
    "\n  The split between the two terms is inferred, not separately measured, so read the"
    "\n  direction rather than the exact counts: a better clock helps, and it does not"
    "\n  substitute for donors. Measured directly at n = 5, a 2.7x better clock WIDENED the"
    "\n  intervals, because the between-donor term dominated there."
)

print("\n--- Question 2: reprogramming, or the protocol? ---\n")
print(
    f"On the transient arm's own 13 matched arrays, the comparator is worth"
    f" {abs(COMPARATOR_INFLATION):.2f} y:"
    f"\n{AGAINST_UNTREATED:+.2f} y against untreated cells becomes {AGAINST_MATCHED:+.2f} y"
    f" against protocol-matched ones."
    f"\nThat is a third of the apparent effect, and it is a property of the design rather"
    f"\nthan of the biology. Any study without a failed-to-reprogram or vehicle-matched arm"
    f"\ncannot separate the intervention from its delivery, at any n."
    f"\n\n(This inflation is measured on that arm's within-donor contrast. It is NOT an"
    f"\nadjustment to the {OBSERVED_EFFECT:+.2f} y pooled figure above, which is a different"
    f"\nquantity -- a donor-level pooling across both arms -- and the two must not be"
    f"\nsubtracted from one another.)"
)
for effect in (-3.0, -4.05, -5.0):
    print(
        f"  to resolve a {effect:+.2f} y effect against a matched comparator: "
        f"{donors_needed(effect, donor_sd)} donors per arm at 80%"
    )

print("\n--- Question 3: does it scale with induction duration? ---\n")
print(
    f"{DOSE_ARRAYS_PER_DONOR} arrays per donor to resolve 1 y/day at 80% power; roughly four"
    f"\ntimes that for 0.5 y/day. The published time course ran 2-4 samples per duration"
    f"\nacross all donors. This question is an order of magnitude more expensive than the"
    f"\nfirst, and nothing is gained by asking it before question 1 is settled."
)

print("\n--- Replication does not substitute for any of this ---\n")
print(
    "Averaging technical replicates of one sample reduces that sample's noise but not the"
    "\nbetween-donor term, and it consumes arrays that would otherwise buy donors. Counted in"
    "\narrays rather than samples, replication is a net loss: 200 arrays per donor at one"
    "\nreplicate rises to 256 at sixteen. Spend the budget on donors and on the comparator"
    "\narm, in that order."
)
print("\n" + "=" * 78)
