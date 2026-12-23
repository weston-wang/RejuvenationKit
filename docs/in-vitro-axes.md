# How much of the in vitro effect is reprogramming

The mouse experiments are too small for any test on them to be strong. The in vitro transient
reprogramming result is not: it is large, significant and widely cited. It also ships its own
control, and almost nobody uses it.

## The design

Gill and colleagues' transient reprogramming arrays carry three arms per donor and timepoint:
cells that **reprogrammed**, cells that ran the identical protocol and **failed to reprogram**,
and an untreated **negative control**. Three donors, timepoints from 10 to 17 days, two
experiments — 18 donor-matched treated/control pairs and 21 failed/control pairs. Because the
pairs are matched by donor, timepoint and experiment, donor and batch cancel.

The failed arm is the control that matters. Anything caused by culture, passaging or the
protocol itself appears in it. Anything caused by reprogramming does not.

## The axes

Age axes come from **656 human blood samples aged 19 to 101** (Hannum), on the 806 CpGs shared
with the in vitro arrays. Each axis is validated on held-out reference samples before it reads
anything, and each is orthogonal to the ones before it by deflation.

## The result

| | treated − control | p | failed − control | p | treated − failed | p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| axis 1 (the clock) | −10.84 y | 0.005 | **−3.55 y** | 0.046 | −6.49 y | 0.097 |
| axis 2 (orthogonal) | −10.10 y | 0.114 | **+2.17 y** | 0.102 | −11.93 y | 0.072 |

Everything here depends on which reference samples build the axes, so the whole analysis was
repeated over six independent splits. Two of the three rows are stable and one is not:

| across six splits | axis 1 | axis 2 |
| --- | --- | --- |
| treated − control | −7.3 to −13.7 (6/6 negative) | −13.2 to +0.2 (5/6 negative) |
| **failed − control** | **−3.3 to −5.6 (6/6 negative)** | **+1.9 to +5.3 (6/6 positive)** |
| treated − failed | −3.5 to −9.3 (6/6 negative) | −5.2 to −15.2 (6/6 negative) |

The treated-arm magnitude moves around enough that no single number for it should be quoted. The
failed arm does not move at all, and it points **in opposite directions on the two axes**.

## What follows

!!! warning "Part of the clock-axis effect is not reprogramming"

    Cells that ran the protocol and **failed to reprogram** still read about **4 years younger on
    the clock axis**, in all six splits. Against a treated effect of 7 to 14 years, that is
    roughly a third of the headline, and it is carried by cells in which the thing being studied
    did not happen. Any clock-axis effect size reported without the failed arm subtracted is
    inflated by about that much.

!!! success "An orthogonal axis does not make that mistake"

    On an axis orthogonal to the clock, the same failed cells read about **3 years older** — in
    all six splits. The orthogonal readout declines to credit them with rejuvenation, which is
    the correct answer, so the treated-minus-failed contrast separates more cleanly there
    (−11.93 y) than on the clock (−6.49 y).

    That is directly usable: when a reprogramming experiment has a failed or non-responder arm,
    reading it on a validated orthogonal axis discriminates real reprogramming from protocol
    effects better than the clock does.

Treated minus failed is negative on every axis in every split, so reprogramming does something
beyond the protocol. How much is not settled here: those contrasts run from p = 0.007 to 0.645
across splits, 18 pairs is not many, and the reference cohort is blood while the samples are
fibroblasts.

!!! note "Only two axes, and why"

    Six orthogonal axes could be built in mouse from 12,518 unselected probes. Here only two
    survive validation, because the 806 CpGs available were *selected* to predict age, so there
    is little age signal left in the directions orthogonal to the first. Agreement between the
    two is also the weak half of the consistency test: their errors correlate at +0.405, making
    them worth about 1.4 independent readings.
