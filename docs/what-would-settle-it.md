# What would settle it

Every other page here measures something and mostly finds it unresolved. This one inverts
the question: given what those analyses measured — the donor-level spread, the technical
share of it, the comparator inflation — **how large does each study have to be?**

That is the part a lab can act on. Nothing below is a prediction about whether OSK
rejuvenates. These are the sample sizes at which the question stops being open, computed
from measured variance rather than assumed effect sizes.
`examples/what_would_settle_it.py` reproduces all of it.

## The one-line version

The best human estimate in the published corpus is **−4.05 y, 95% CI (−8.96, +0.85)** across
five donors. The implied donor-level SD is **3.95 y**.

| If the true effect is | Donors for 80% power | For 90% |
| ---: | ---: | ---: |
| −2.0 y | 33 | 43 |
| −3.0 y | 16 | 21 |
| **−4.05 y** (the observed effect) | **10** | 13 |
| −5.0 y | 8 | 9 |
| −7.0 y | 5 | 6 |
| −10.0 y | 4 | 4 |

**The study in hand had five donors. At its own observed effect it needed ten.**

That is the whole result. Not a failed intervention — an underpowered design, and the
shortfall is a factor of two, not of ten. A p-value of 0.084 on five donors is exactly what
a real effect of this size looks like at this sample size, and it is also what no effect
looks like. The data cannot distinguish them, and no reanalysis of it will.

## Three questions, three designs, three price tags

They do not have the same answer, and they should not be asked in the same experiment.

### 1. Does transient OSK reduce retained methylation age at all?

Donor-limited, per the table above. **Ten donors** settles it if the effect is the size
already observed. This is the cheap question and it is the one still open.

### 2. Is the effect reprogramming, or the protocol?

On the transient arm's own 13 matched arrays, the comparator choice is worth **3.35 years**:
−10.27 y against untreated cells becomes −6.91 y against protocol-matched ones. That is a
third of the apparent effect, and it is a property of the design rather than of the biology.

A study without a failed-to-reprogram or vehicle-matched arm **cannot separate the
intervention from its delivery at any sample size.** Adding donors does not help; adding the
arm does. Budget ~10 donors per arm to resolve a −4 y effect against a matched comparator.

The in vivo analogue already exists and is under-used: wild-type animals given doxycycline,
carrying no transgene. In the published mouse series that arm has **two animals per tissue**
against five to seven for the transgene-matched comparator — and that is the binding
constraint there, not the clock.

### 3. Does it scale with induction duration?

**152 arrays per donor** to resolve 1 y/day at 80% power, roughly four times that for
0.5 y/day. The published time course ran 2–4 samples per duration across all donors.

This is an order of magnitude more expensive than question 1, and nothing is gained by
asking it first. The published dose-response slope is +1.353 y/day (SE 1.189) — wrong sign,
unresolved, and uninformative either way.

## What a better clock buys, and what it does not

Technical SD is **12.96 y** against a total residual of **11.18 y**, so within sampling error
the entire within-donor spread is clock noise and the biological component is indistinguishable
from zero. Technical noise reaches the donor-level SD through each donor's own contrast, so a
better instrument does reduce the donor requirement — but it cannot push it below the
between-donor floor, which is what dominates at small n.

| Clock precision | Donor SD | Donors at 80% |
| --- | ---: | ---: |
| 1× (as measured) | 3.95 y | 10 |
| 2× | 2.43 y | 6 |
| 3× | 2.03 y | 5 |
| 4× | 1.87 y | 4 |

The split between the two variance terms is **inferred, not separately measured**, so read the
direction rather than the exact counts. And note the empirical check that cuts against the
optimistic reading: measured directly at n = 5, a **2.7× better clock widened the intervals**,
because the between-donor term dominated there. A better instrument is worth building. It is
not a substitute for donors.

## Replication is a net loss

Averaging technical replicates of one sample reduces that sample's noise but not the
between-donor term, and it consumes arrays that would otherwise buy donors. Counted in arrays
rather than samples: **200 arrays per donor at one replicate rises to 256 at sixteen.**

Spend the budget on donors and on the comparator arm, in that order.

## What this package is for

It will not tell you that OSK works. It will stop you concluding that it does from data that
cannot support the claim, and it will tell you what to run instead. The five analyses behind
these numbers are in `examples/`, the validation that the measurement chain recovers known
answers is in [the positive control](reprogramming.md), and the design functions
(`samples_per_cell`, `arrays_per_donor`, `detectable_effect`, `contrast_precision`) are the
part worth reusing.

## Is the pipeline itself trustworthy?

Every link in this package is tested on its own. That is not the same as knowing the chain
is sound: a pipeline built from correct parts can still report confident nonsense, which is
the failure this package exists to prevent. So `examples/pipeline_calibration.py` simulates
studies whose answer is known and runs the pipeline's arithmetic on them.

**It is correctly calibrated.** Coverage is 0.949–0.951 at every donor count and the bias is
indistinguishable from zero. The intervals mean what they say.

**Power, against the effect sizes actually in play:**

| True effect | 5 | 8 | 10 | 13 | 20 | 30 donors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| −1.0 y | 0.07 | 0.10 | 0.11 | 0.13 | 0.20 | 0.27 |
| −2.0 y | 0.15 | 0.24 | 0.30 | 0.39 | 0.57 | 0.76 |
| −3.11 y | 0.27 | 0.48 | 0.60 | **0.74** | 0.92 | 0.99 |
| −4.05 y | 0.42 | 0.71 | **0.82** | 0.92 | 0.99 | 1.00 |
| −6.0 y | 0.72 | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 |

At the pooled −3.11 y estimate, thirteen donors give 74%. Note that −4.05 y at ten donors
gives 82% here against the 80% computed by noncentral-t inversion above — two independent
methods arriving at the same design, which is a real cross-check rather than a restatement.

### The comparator result

Against a **true null**, with and without the protocol-matched comparator arm:

| Donors | Matched | Reports | Calls it resolved |
| ---: | --- | ---: | ---: |
| 5 | yes | +0.01 | 0.048 |
| 5 | **no** | **−3.35** | **0.308** |
| 13 | yes | +0.01 | 0.052 |
| 13 | **no** | **−3.35** | **0.802** |
| 20 | yes | +0.00 | 0.051 |
| 20 | **no** | **−3.35** | **0.950** |
| 50 | yes | −0.01 | 0.053 |
| 50 | **no** | **−3.35** | **1.000** |

With the comparator, the false-positive rate is nominal at every size. Without it, the
pipeline reports −3.35 years against a truth of zero, and **the rate at which it calls that
resolved rises with donor count** — 31% at five donors, 80% at thirteen, 100% at fifty.

**More donors do not protect against a missing comparator arm. They convert its bias into a
confident false result.** Nothing downstream repairs it, because nothing downstream is
wrong: the machinery that is correctly calibrated above is faithfully measuring the wrong
quantity here.

This is why the pooled estimate is reported as conditional rather than as a finding, and why
the comparator arm is the first line of the design below rather than a refinement of it.
