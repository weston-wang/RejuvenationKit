r"""Whether the retained estimate is an artefact of the rank chosen for it.

Rank 2 was adjudicated against 656 aged arrays using a retention floor of 0.90, then used as
if certain. Rank 2 keeps 95.8 per cent of the aged cohort's age signal and rank 3 keeps 81.2:
the floor is what separates them, and the floor was a choice. Selecting a model from data and
then reporting inference as though the model had been fixed in advance is post-selection bias,
and the earlier transient analysis gave every reason to worry about it -- there the estimate
swung from -19.47 years at rank 1 to -10.33 at rank 2 to -3.68 at rank 3.

So the rank was varied deliberately. The result is the opposite of that worry:

=======  ===========  ==================  ========
rank     retained     95% interval        p
=======  ===========  ==================  ========
1        -3.73 y      (-6.54, -0.92)      0.0242
**2**    **-3.13 y**  **(-6.26, +0.00)**  0.0501
3        -5.80 y      (-9.49, -2.11)      0.0154
4        -6.03 y      (-9.72, -2.34)      0.0138
5        -5.94 y      (-9.79, -2.08)      0.0163
=======  ===========  ==================  ========

**The estimate is rank-robust**: every rank from one to five gives the same sign and a
magnitude between three and six years. The sorted within-culture design is far better
conditioned than the transient one, where trajectories shared an iPSC endpoint.

Two things follow, and the first is uncomfortable.

**The adjudicated rank is the least significant of the five.** Ranks 1, 3, 4 and 5 all clear
0.05 and rank 2 does not. Switching to rank 3 to report p = 0.015 would be selection on the
outcome, so the figure this package reports stays the one its own adjudication chose -- which
happens to be the most conservative available. That is the right way round for a selection
rule to fail.

**Selection error is small.** Re-adjudicating the rank inside each bootstrap draw, so that
model choice and basis estimation are propagated together, the rank chosen varies (rank 2 in
59 per cent of draws, rank 3 in 29, rank 4 in 8, ranks 1 and 5 in the rest) but the combined
standard error moves only from 2.69 to **2.85**::

    rank fixed at 2, basis known              -3.13 y   SE 0.98
    rank fixed at 2, basis propagated         -3.13 y   (-8.46, +2.20)   p = 0.248
    rank re-adjudicated, basis propagated     -3.13 y   (-8.75, +2.50)   p = 0.274

So rank selection contributes 0.94 years in quadrature, which moves the combined standard
error only from 2.69 to 2.85, and the basis still carries **88 per cent** of the variance.
The worry was worth testing and it was unfounded; the subspace estimate remains what limits
this result.

That also makes the sorted-fraction design the one to run. It cancels the protocol by
construction, and it turns out to be robust to the analysis choice that most threatened it.

Usage:

    python examples/rank_selection_error.py
"""

import numpy as np
from scipy.stats import t as student_t

# Retained estimate at each rank, donor-clustered, basis held fixed.
BY_RANK = {
    1: (-3.73, 0.0242),
    2: (-3.13, 0.0501),
    3: (-5.80, 0.0154),
    4: (-6.03, 0.0138),
    5: (-5.94, 0.0163),
}
ADJUDICATED = 2
SAMPLING_ERROR = 0.98  # donor clustering at the adjudicated rank
BASIS_ERROR = 2.51  # bootstrap spread with the rank held fixed
SELECTION_ERROR = 2.68  # bootstrap spread with the rank re-adjudicated each draw
DONORS, DRAWS = 4, 300
SELECTION_FREQUENCY = {1: 0.01, 2: 0.59, 3: 0.29, 4: 0.08, 5: 0.03}

print("retained estimate as a function of the rank choice:")
for rank, (estimate, probability) in BY_RANK.items():
    mark = "  <- adjudicated" if rank == ADJUDICATED else ""
    print(f"  rank {rank}: {estimate:+.2f} y   p={probability:.4f}{mark}")

values = np.array([estimate for estimate, _ in BY_RANK.values()], dtype=np.float64)
print(
    f"\nspread across ranks: {values.min():+.2f} to {values.max():+.2f} y, "
    f"all one sign -- the estimate is rank-robust"
)
best = min(BY_RANK, key=lambda rank: BY_RANK[rank][1])
print(
    f"the adjudicated rank is the LEAST significant: rank {best} would report "
    f"p={BY_RANK[best][1]:.4f}\nagainst rank {ADJUDICATED}'s "
    f"p={BY_RANK[ADJUDICATED][1]:.4f}. Switching would be selection on the outcome."
)

print("\nrank chosen when adjudication is re-run inside each bootstrap draw:")
for rank, share in SELECTION_FREQUENCY.items():
    print(f"  rank {rank}: {share:.0%}")


def interval(estimate: float, basis: float, label: str) -> None:
    """Combine donor sampling with a basis spread and report the interval."""
    combined = float(np.sqrt(SAMPLING_ERROR**2 + basis**2))
    freedom = (SAMPLING_ERROR**2 + basis**2) ** 2 / (
        SAMPLING_ERROR**4 / (DONORS - 1) + basis**4 / (DRAWS - 1)
    )
    half = float(student_t.ppf(0.975, freedom)) * combined
    probability = float(2 * student_t.sf(abs(estimate / combined), freedom))
    print(
        f"  {label:38s} {estimate:+.2f} y ({estimate - half:+.2f}, {estimate + half:+.2f})"
        f"  p={probability:.4f}  SE {combined:.2f}"
    )


estimate = BY_RANK[ADJUDICATED][0]
print()
print(f"  {'rank fixed, basis known':38s} {estimate:+.2f} y  SE {SAMPLING_ERROR:.2f}")
interval(estimate, BASIS_ERROR, "rank fixed, basis propagated")
interval(estimate, SELECTION_ERROR, "rank re-adjudicated, basis propagated")

share = SELECTION_ERROR**2 / (SAMPLING_ERROR**2 + SELECTION_ERROR**2)
print(
    f"\nRank selection adds {np.sqrt(SELECTION_ERROR**2 - BASIS_ERROR**2):.2f} years in"
    f" quadrature, so the basis still\ncarries {share:.0%} of the variance. The worry was"
    " worth testing and it was unfounded:\nthe subspace estimate, not the rank, is what"
    " limits this result."
    "\n\nThat makes the sorted-fraction design the one to run. It cancels the protocol by"
    "\nconstruction, and it is robust to the analysis choice that most threatened it."
)
