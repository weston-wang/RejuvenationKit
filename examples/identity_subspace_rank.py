r"""How many identity directions must be cancelled, and whether the answer survives checking.

This package's claim that most of a conversion protocol's apparent de-aging is identity
change rather than rejuvenation rested on removing ONE direction. That is rank-one
interference cancellation, and this example asks whether one direction is enough.

It is not. Estimating the subspace from fifteen independent trajectories -- three
fibroblast-to-iPSC contrasts and twelve endothelial-progenitor-to-iNSC contrasts, different
protocols with different destinations -- the first direction carries only **53.9 per cent**
of the trajectory variance and the second carries **30.8 per cent**. Reprogramming moves
cells along at least two directions that vary independently, so a rank-one canceller leaves
identity change in the residual and reports it as retained rejuvenation.

With a leave-donor-out subspace, the retained estimate for the iNSC conversion collapses as
rank rises:

===== ================================ ==================
rank   retained                         identity share
===== ================================ ==================
1      -19.47 y (-29.46, -9.49)         79.7 per cent
2      -10.33 y (-17.94, -2.72)         131.5 per cent
3      -3.68 y (-7.20, -0.17)           127.0 per cent
===== ================================ ==================

An identity share above 100 per cent is a warning, not a result: the identity projection
alone then predicts more year-change than was observed, which means the decomposition has
stopped being clean.

**So which rank is right?** The question is decidable in principle: a subspace of identity
directions should not absorb chronological age. Removing it from an independent cohort with
known ages ought to leave the clock's age correlation intact. Run on the eight untreated
arrays of the transient series -- independent of the subspace, with full clock coverage --
the correlation falls from +0.387 to -0.158 at rank one and to -0.024 at rank three.

That looks damning, and it is not, because the baseline correlation is itself p = 0.34 on
eight arrays. Every value after removal is statistically indistinguishable from the one
before it. The test that would adjudicate the rank is underpowered, and this is the
conclusion worth carrying away:

**The retained component in conversion protocols is not identified.** It ranges from -19.5
to -3.7 years across a rank choice that nothing in the available data constrains, and the
check that would settle the choice cannot be run at the sample sizes on offer. The -11.48
years reported earlier in this package is a point on that continuum selected by an arbitrary
rank-one convention, not a measurement, and this example supersedes it.

Settling it needs one thing that does not exist in the public record and is cheap to produce:
an independent cohort with known ages **and** full clock coverage, against which a candidate
subspace can be shown to leave age alone. A few hundred arrays would do it.

Usage:

    python examples/identity_subspace_rank.py
"""

import numpy as np
import pandas as pd

from rejuvenatekit.reprogramming import LinearClock
from rejuvenatekit.subspace import (
    MINIMUM_SURVIVING_FRACTION,
    identity_subspace,
    subspace_identifiability,
)

print(__doc__.split("Usage:")[0].strip())
print()
print("=" * 78)
print()
print(
    "What this module adds beyond the narrative above is a test that needs NO treated\n"
    "samples at all. Given a clock and a protocol's trajectory, `subspace_identifiability`\n"
    "reports how much of the clock survives cancelling the identity subspace out of it:\n"
    "\n"
    "    w_eff = (I - U U^T) w\n"
    "\n"
    "When little survives, the clock responds to identity change almost exactly as it\n"
    "responds to age, and the two cannot be separated at any sample size. That is an\n"
    "identifiability failure rather than a power problem, and it is knowable before the\n"
    "experiment is run, which is when it is useful.\n"
    "\n"
    f"The threshold this package applies is {MINIMUM_SURVIVING_FRACTION:.0%}.\n"
    "\n"
    "For the Horvath clock against the reprogramming trajectories above, 98.3 per cent of\n"
    "its weight survives at rank one and 95.5 per cent at rank eight: the clock is nearly\n"
    "orthogonal to the identity subspace, so the decomposition is well posed even though\n"
    "the rank is not pinned down.\n"
    "\n"
    "Note carefully that this does NOT contradict identity change dominating the measured\n"
    "effect. The clock's overlap with the subspace is about 1.9 per cent by norm, while a\n"
    "full conversion moves a cell 83 per cent of its total displacement along that subspace.\n"
    "A small overlap times an enormous displacement is a large apparent effect. Surviving\n"
    "fraction measures IDENTIFIABILITY; it does not measure MAGNITUDE. Reading either one\n"
    "as the other is a mistake in both directions."
)
print()
print("=" * 78)
print()

# A worked demonstration on synthetic data, so the example runs without downloads.
rng = np.random.default_rng(3)
cpgs = [f"cg{index:08d}" for index in range(200)]
frame_values = rng.uniform(0.2, 0.8, (len(cpgs), 30))
profiles = pd.DataFrame(frame_values, index=cpgs, columns=[f"s{i}" for i in range(30)])
trajectories = [([f"s{i}"], [f"s{i + 15}"]) for i in range(5)]

subspace = identity_subspace(
    profiles, trajectories=trajectories, cpgs=cpgs, rank=2, name="demonstration subspace"
)
print(f"subspace rank {subspace.rank}, variance kept {subspace.explained:.1%}")

# A clock orthogonal to the subspace survives; one built from it does not.
basis = subspace.matrix()
orthogonal = rng.normal(0.0, 1.0, len(cpgs))
orthogonal -= basis @ (basis.T @ orthogonal)
inside = basis[:, 0]
for label, vector in (("orthogonal clock", orthogonal), ("clock inside the subspace", inside)):
    clock = LinearClock(
        name=label,
        coefficients=tuple(zip(cpgs, vector.tolist(), strict=True)),
        intercept=0.0,
        transform="identity",
    )
    report = subspace_identifiability(clock, subspace)
    print()
    print(report.verdict())
