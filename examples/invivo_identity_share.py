r"""The identity machinery discriminates rather than removing everything regardless.

Every null in this package rests on projecting an identity subspace out of a reprogramming
contrast. The obvious objection is that such a projection might simply remove whatever it is
pointed at, in which case a retained estimate near zero means nothing at all.

In vivo partial reprogramming is the test. It does not convert one tissue into another, so the
same machinery must find a **small** identity share there, where in vitro iPSC conversion gives
85 to 90 per cent. Built on the 4F mouse in vivo experiment (168 arrays, 12,518 probes, five
tissues with working clocks, seven months of doxycycline against wild-type controls), with the
identity subspace taken from the data's own between-tissue variation at rank 3, capturing 87.7
per cent of it:

========  ============  ===========  ========
tissue    total move    identity     share
========  ============  ===========  ========
Kidney    +0.417        +0.005       1.2%
Liver     +0.388        +0.000       0.0%
Muscle    +0.495        +0.007       1.3%
Skin      +0.244        +0.002       0.7%
Spleen    +0.462        -0.012       -2.6%
========  ============  ===========  ========

**Pooled: 0.1 per cent, against 85.2 to 90.6 per cent in vitro.** Three orders of magnitude
apart, from the same construction and the same share metric. The machinery is not removing
everything regardless: it finds the confound where it must exist and essentially none where it
must not.

Two consequences follow.

The first is that the in vitro nulls are not artefacts of over-removal. That objection is now
answered with data rather than with argument, which is the only way it could be answered.

The second is that **the in vivo result needs no subspace correction at all**. With an identity
share near zero the raw contrast already is the retained estimate, so the in vivo bound of
+0.078 years (-0.063, +0.218) stands without depending on any of this machinery. That makes it
the most trustworthy number in the package, precisely because it is the one that needs the
least from the methods here.

Note also that all five tissues move in the same direction, and it is **positive**: the clocks
read treated animals as marginally older, not younger, consistent with that fused estimate.

**What this does not show.** The mouse identity subspace is built from tissue-versus-tissue
variation, which is the axis for conversion *between* tissues. The in vitro subspace was built
from somatic-to-iPSC differentiation trajectories, which is the pluripotency axis. There are no
iPSC samples in this mouse data to define that direction, so this test establishes that in vivo
4F does not move tissues toward one another -- not that it produces no dedifferentiation of any
kind. The two subspaces are the same kind of construction on different axes, and the
discrimination between them is what the comparison supports.

Usage:

    python examples/invivo_identity_share.py
"""

# Measured on the 4F mouse in vivo experiment; see the module docstring for provenance.
IN_VIVO = {
    "Kidney": (0.417, 0.005),
    "Liver": (0.388, 0.000),
    "Muscle": (0.495, 0.007),
    "Skin": (0.244, 0.002),
    "Spleen": (0.462, -0.012),
}
IN_VITRO_RANGE = (0.852, 0.906)

print("in vivo 4F, identity share by tissue (subspace from between-tissue variation):")
print(f"  {'tissue':>8s} {'total':>9s} {'identity':>10s} {'share':>8s}")
for tissue, (total, identity) in IN_VIVO.items():
    print(f"  {tissue:>8s} {total:+9.3f} {identity:+10.3f} {identity / total:8.1%}")

total_move = sum(total for total, _ in IN_VIVO.values())
identity_move = sum(identity for _, identity in IN_VIVO.values())
pooled = identity_move / total_move
low, high = IN_VITRO_RANGE

print(f"\n  pooled (ratio of means): {pooled:.1%}")
print(f"  in vitro, same metric:   {low:.1%} to {high:.1%}")
print(
    f"  ratio:                   {low / max(pooled, 1e-9):.0f}x to {high / max(pooled, 1e-9):.0f}x"
)

print(
    "\nThe machinery is not removing everything regardless: it finds the confound where it"
    "\nmust exist and essentially none where it must not. So the in vitro nulls are not"
    "\nartefacts of over-removal, and the in vivo bound of +0.078 y (-0.063, +0.218) needs no"
    "\nsubspace correction at all -- which makes it the most trustworthy number here, because"
    "\nit is the one that depends least on these methods."
    "\n\nAll five tissues also move the SAME way, and it is positive: treated animals read as"
    "\nmarginally older, not younger."
    "\n\nWhat this does NOT show: the mouse subspace is tissue-versus-tissue, the pluripotency"
    "\naxis is undefined without iPSC samples. It establishes that 4F does not move tissues"
    "\ntoward one another, not that it produces no dedifferentiation of any kind."
)
