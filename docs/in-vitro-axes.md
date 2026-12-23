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

## No dose-response in duration

If reprogramming progressively reverses age, longer reprogramming should reverse more of it, and
a trend across the 10, 13, 15 and 17-day timepoints is a more powerful test than any single
contrast. It is also much harder to explain by culture or batch. Axes were bagged over 60
reference splits for this, which improved them (held-out r 0.917 ± 0.023 on axis 1, against 0.875
from a single split).

There is no trend:

| axis | arm | n | 10 d | 13 d | 15 d | 17 d | per day | p |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | treated | 18 | −5.95 | −16.39 | −4.05 | −14.01 | −0.54 | 0.673 |
| 1 | failed | 21 | −2.93 | −5.50 | −5.32 | −3.81 | −0.04 | 0.948 |
| 2 | treated | 18 | −4.16 | +7.01 | −5.70 | −17.24 | −2.64 | 0.280 |
| 2 | failed | 21 | +1.80 | +5.46 | +6.34 | −0.46 | −0.41 | 0.431 |

The arm-by-duration interaction is **p = 0.72** on axis 1 and **p = 0.34** on axis 2. Whatever
the treated arm is doing, it does not accumulate measurably between day 10 and day 17, which
argues against progressive reversal across this window and is consistent with a step change at
reprogramming rather than a dose.

This is also where the question of how much happens beyond the protocol stops. The trend test was
the most powerful thing this design offers, and at 18 pairs it returns nothing. The failed-arm
result does not depend on it: that arm reads about four years younger on the clock at **every**
timepoint, and older on the orthogonal axis at three of four.

!!! note "Only two axes, and why"

    Six orthogonal axes could be built in mouse from 12,518 unselected probes. Here only two
    survive validation, because the 806 CpGs available were *selected* to predict age, so there
    is little age signal left in the directions orthogonal to the first. Agreement between the
    two is also the weak half of the consistency test: their errors correlate at +0.405, making
    them worth about 1.4 independent readings.
