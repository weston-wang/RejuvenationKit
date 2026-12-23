r"""Scoring controls on an axis they defined manufactures 81 per cent of a lifespan.

"Define an aging signature from young versus old, then show the treatment moves toward young" is
among the commonest analyses in the rejuvenation literature. It is **circular** whenever the
controls that built the signature are also scored on it: they partly fit their own noise and are
pushed outward along the axis, while an independent treatment group cannot be, so the treatment
group lands closer to young for no biological reason at all.

GSE156557 shows the size of it. Naturally aged mice, **two weeks after a single transient cycle
of OSKM** -- exactly the retained-rejuvenation question -- with young controls at 13 weeks, old
controls at 54, five animals per group in liver, pancreas and spleen, and an age axis built from
this dataset's own young-versus-old contrast so no cross-platform clock is needed.

Read naively, it looks like a strong positive result:

==========  ==================  ========  ===================
tissue      OSKM - old control  p         share of age gap
==========  ==================  ========  ===================
**liver**   **-33.0 weeks**     **0.016** **-81.2%**
pancreas    -9.2 weeks          0.299     -22.7%
spleen      -21.1 weeks         0.189     -52.0%
==========  ==================  ========  ===================

All three negative, liver significant, and liver alone would read as reprogramming reversing
four fifths of a real age gap and holding it two weeks after the factors were switched off.

Then rebuild the axis leaving each control out, and score it on an axis it took no part in
building:

==========  ==================  =================  ===============
tissue      control in-sample   leave-one-out      OSKM
==========  ==================  =================  ===============
liver       +41.0 weeks         **+14.5 weeks**    +7.7 weeks
pancreas    +41.0 weeks         **+8.8 weeks**     +31.7 weeks
spleen      +41.0 weeks         **+29.9 weeks**    +19.7 weeks
==========  ==================  =================  ===============

The controls sit at precisely +41.0 weeks -- the entire real age gap -- in every tissue, because
the axis was built to put them there. Held out, the same animals fall to between +8.8 and +29.9.

The effects collapse with them:

==========  ==============  ======================  ========
tissue      naive           leave-one-out           p
==========  ==============  ======================  ========
liver       -33.3 weeks     **-6.8** (-30.1, +16.4) 0.512
pancreas    -9.3 weeks      **+22.9** (-0.6, +46.5) 0.055
spleen      -21.3 weeks     **-10.2** (-47.1, +26.6) 0.540
==========  ==============  ======================  ========

**Nothing survives, and the signs stop agreeing with each other** -- pancreas reverses to
positive. The liver result at p = 0.016 was entirely an artefact of the fitting.

So this dataset, the one best suited to the retained-rejuvenation question of any found, gives no
evidence of retained rejuvenation once the circularity is removed. That agrees with the other
three systems, which is the replication this package was looking for -- just not the result the
naive analysis promised.

``assert_axis_excludes_scored_samples`` refuses the circular construction outright.

Usage:

    python examples/circular_age_axis.py
"""

GAP_WEEKS = 41.0

NAIVE = {"liver": (-33.3, 0.0156), "pancreas": (-9.3, 0.2985), "spleen": (-21.3, 0.1894)}
CORRECTED = {
    "liver": (-6.8, -30.1, 16.4, 0.5122),
    "pancreas": (22.9, -0.6, 46.5, 0.0552),
    "spleen": (-10.2, -47.1, 26.6, 0.5396),
}
CONTROL_POSITION = {"liver": (41.0, 14.5), "pancreas": (41.0, 8.8), "spleen": (41.0, 29.9)}

print("GSE156557: aged mice two weeks after one transient cycle of OSKM.")
print(
    f"Age axis from this dataset's own young (13w) vs old (54w) contrast, "
    f"a real gap of {GAP_WEEKS:.0f} weeks.\n"
)

print("read naively, it looks like a strong positive result:")
print(f"  {'tissue':>9s} {'OSKM - control':>15s} {'p':>8s} {'share of gap':>13s}")
for tissue, (effect, p) in NAIVE.items():
    mark = "  <- would read as strong rejuvenation" if p < 0.05 else ""
    print(f"  {tissue:>9s} {effect:+15.1f} {p:8.4f} {effect / GAP_WEEKS:12.1%}{mark}")

print("\nbut the controls helped build the axis they are scored on:")
print(f"  {'tissue':>9s} {'in-sample':>11s} {'leave-one-out':>15s}")
for tissue, (inside, out) in CONTROL_POSITION.items():
    print(f"  {tissue:>9s} {inside:+11.1f} {out:+15.1f}")
print(f"\n  Every control sits at exactly +{GAP_WEEKS:.1f} weeks, the whole age gap, because the")
print("  axis was built to put it there. Held out, the same animals fall far short of it.")

print("\nthe effects collapse with them:")
print(f"  {'tissue':>9s} {'naive':>9s} {'corrected':>11s} {'95% interval':>20s} {'p':>8s}")
for tissue, (effect, low, high, p) in CORRECTED.items():
    naive = NAIVE[tissue][0]
    print(
        f"  {tissue:>9s} {naive:+9.1f} {effect:+11.1f} {f'({low:+.1f}, {high:+.1f})':>20s} {p:8.4f}"
    )

print(
    "\nNothing survives, and the signs stop agreeing -- pancreas reverses to positive. The liver"
    "\nresult at p = 0.016, which would have read as reprogramming reversing four fifths of a"
    "\nreal age gap and holding it two weeks after dox removal, was entirely an artefact."
    "\n\nSo the dataset best suited to the retained-rejuvenation question gives no evidence of it"
    "\nonce the circularity is removed, agreeing with the other three systems. That is the"
    "\nreplication this package was looking for, just not the result the naive analysis promised."
)
