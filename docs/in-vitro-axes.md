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

## The replication, and what it settles

GSE165179 carries a second transient reprogramming experiment using **Sendai** delivery, and it
separates the two populations a different way. Rather than by outcome, cells are sorted from one
culture by surface marker: **SSEA4** marks cells on the pluripotency route, **CD13** marks
fibroblasts that are not. Same donor, same day, same dish — so culture and batch are identical by
construction — across 4 donors and 3 timepoints, 11 matched pairs.

SSEA4 minus CD13 is an independent reading of the same quantity as treated minus failed, and both
findings reproduce:

| axis | SSEA4 − CD13 | SE | p | transient equivalent |
| ---: | ---: | ---: | ---: | ---: |
| 1 (clock) | **−16.66 y** | 5.48 | 0.0024 | −6.49 y (p = 0.097) |
| 2 (orthogonal) | **−38.14 y** | 10.21 | 0.0029 | −11.93 y (p = 0.072) |

The contrast is real and significant, and the orthogonal axis separates more than the clock —
the same ordering seen in the transient arm.

### The test the transient experiment could not run

Its three donors were all old. The Sendai arm has **two young and two old**, and age reversal has
a necessary property: it must be larger where there is more age to remove.

| axis | donor age gap read | effect in old | effect in young | difference | p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +6.1 y | −16.25 y | −17.01 y | +0.76 | 0.950 |
| 2 | +13.9 y | −39.06 y | −37.38 y | −1.69 | 0.940 |

!!! danger "This is not age reversal"

    The axes **work**: they read the gap between young and old donors in the correct direction on
    both. Within the same analysis, two things follow that rejuvenation cannot accommodate.

    **The effect is the same in young and old cells.** Young donors have less age to remove and
    lose exactly as much.

    **The effect is 2.7× the entire age span the axes resolve between these donors** — 16.7
    against a 6.1-year gap, and 38.1 against 13.9. The ratio is 2.7 on both axes independently.
    Nothing can remove almost three times the age that is there.

    Both fit a **transition toward pluripotency**, which does not care how old the donor was:
    iPSCs read epigenetically young whatever their donor's age, so a clock reports the journey
    toward pluripotency as rejuvenation. The effect is real, large and reproducible. It is not a
    reversal of age.

    Caveat on power: two young and two old donors is few, and the young-versus-old comparison is
    between donors, so p = 0.95 is a weak null and a modest difference cannot be excluded. The
    magnitude argument does not depend on that power — it is a ratio within each axis.

## Reset, not subtraction

The young-versus-old test above rests on two donors each. A better-powered version of the same
question needs no donor ages at all, and Nazor's pluripotent-cell panel supplies it: **19
embryonic stem cell** samples, **29 iPSC** lines, and **22 primary somatic** samples.

The logic is a variance argument. If reprogramming *subtracts* years, every iPSC reads its donor's
age minus X, so iPSC readings must stay **older than embryonic cells** and must **inherit the
spread** of their donors' ages. If reprogramming *resets* to pluripotency, every iPSC converges
on the embryonic value whatever donor it came from, and the donor spread is destroyed.

!!! warning "The confound, and the correction"

    23 of the 29 iPSC samples are `HDF51IPS` clones from a **single donor**. Low iPSC variance
    would then be trivial, so the test is redone with one value per donor — 6 iPSC donors against
    21 somatic donors.

| axis | held-out r | 6 iPSC donors | 21 somatic donors | ratio | Levene p | iPSC − ES |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.913 | SD 5.54 | SD 24.48 | **4.42×** | 0.032 | **−0.96 y** |
| 2 | 0.817 | SD 8.20 | SD 27.67 | 3.38× | 0.056 | −15.03 y |

!!! danger "Reprogramming is a reset to a fixed destination"

    Two things hold, per donor, on a validated axis.

    **iPSCs land where embryonic cells are** — not partway. The difference on the better-validated
    axis is **−0.96 years**, against a somatic-to-pluripotent move of roughly sixty.

    **The donor-to-donor spread collapses.** Somatic donors vary with SD 24.5; iPSC donors vary
    with SD 5.5, a **4.4-fold** reduction. A subtraction of years preserves that variance, since
    everyone moves down by the same amount. A reset destroys it, because everyone arrives at the
    same place. It is destroyed.

    So reprogramming does not move cells back *along* the age axis by some quantity. It moves them
    *to* the pluripotent state, which sits at one fixed point regardless of where they started —
    and a clock trained on adults reads arrival there as extreme youth.

    This converges with the Sendai result (no dependence on donor age) and with the earlier
    identity-subspace finding (85–90% of the in vitro effect inside the identity subspace) by
    three independent routes.

    Limits: six iPSC donors is modest and axis 2 is marginal at p = 0.056. Absolute values sit far
    outside the reference clock's training range — stem cells read on an adult blood clock — so
    only the relative structure is interpretable, not the raw year counts. And this is full in
    vitro reprogramming; partial in vivo reprogramming need not behave the same way.

## In vivo does not show the in vitro signature

The reset is an in vitro finding, and the therapeutically relevant case is in vivo. The variance
argument transfers, and it has a property that matters here: it asks what **kind** of change
occurred rather than how much, so it can be read on the mouse 4F arrays even though their mean
effect is null.

If in vivo partial reprogramming did what in vitro reprogramming does, treated animals would be
**tighter** than controls — a ratio well below one. Measured at animal level, with the
batch-confounded age group removed:

| tissue | treated | control | variance ratio | Levene p |
| --- | ---: | ---: | ---: | ---: |
| kidney | 11 | 15 | 3.43× | 0.144 |
| liver | 11 | 14 | 6.28× | 0.021 |
| lung | 10 | 15 | 4.96× | 0.088 |
| muscle | 11 | 14 | 18.49× | 0.0022 |
| skin | 10 | 14 | 18.85× | 0.0078 |
| spleen | 8 | 11 | 40.96× | <0.0001 |

| | subject-to-subject variance | signature |
| --- | ---: | --- |
| in vitro, donor level | **0.23×** (p = 0.032) | all converge on one destination |
| in vivo, animal level | **12.39×** median, 6/6 tissues above 1 | subjects spread apart |

!!! danger "The in vitro result is not evidence for the in vivo one"

    The two are opposite in sign, in every tissue. Whatever partial reprogramming does in a mouse,
    it is **not** the reset that drives the in vitro clock reading. Since the in vitro result is
    routinely what justifies in vivo programs, that inference does not hold: the two interventions
    leave different fingerprints on the same measurement.

!!! failure "The responder reading does not survive — withdrawn"

    A collapse means every subject arrives at one place; a spread means some moved and others did
    not. That invites the conclusion that in vivo analyses should identify **responders** rather
    than test means. The conclusion is testable, and it fails.

    Each animal is measured in six tissues, so a real responder — one whose biology changed — must
    respond *across* its tissues, and its six readings will agree. That test's support is tissues
    per animal, not animals, so the cohort size does not bind it.

    | after removing the batch group | treated | control |
    | --- | ---: | ---: |
    | within-animal ICC across tissues | **+0.051** | **+0.056** |
    | cross-tissue consistency | −0.136 | −0.090 (difference p = 0.26) |

    Treated animals are **no more internally consistent than controls**. With all animals included
    the treated ICC looks like +0.347, but that is carried entirely by animals 303 and 304 — both
    age 2.08, the batch-confounded group — which show 5 of 6 and 6 of 6 tissues below zero while
    every other treated animal sits near zero or positive.

    So the apparent responders are the batch artifact. **The in vivo variance increase does not
    have responder structure**: it lives in tissue-level readings rather than in animal-level
    response. That is what a technical or per-array cause looks like, and no chip identifier is
    available for these arrays to rule one out. Any claim that these data reveal responders,
    including the one this page made before this test was run, is not supported.

    The surviving claim is narrower and still useful: the in vitro collapse is **absent** in vivo,
    every point estimate on the other side of 1, so the in vitro result is not evidence for the in
    vivo one. What the in vivo spread *is* remains unresolved, and distinguishing real
    heterogeneity from measurement noise needs the chip metadata or a replicate design, not more
    analysis of these arrays.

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
