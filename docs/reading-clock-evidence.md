# Reading clock evidence: five things a scalar cannot tell you

An epigenetic clock returns one number. Five separate analyses in this repository each found a case
where that number moved for a reason other than the one it would be read as — and in each case a
cheap, specific check distinguishes them. This page is the argument in one place, with what is
solid and what is not.

Every claim below is reproducible from public data; the per-finding pages carry the code paths.

## 1. A clock reduction need not be movement along the aging direction

Two drugs in the same cohort, exenatide and rapamycin, produce nearly identical clock reductions:
**−0.129 and −0.123** on a young-to-aged scale, both chip-controlled. Decomposing each effect into
its component along that tissue's aging direction, with a permutation null, separates them:

| drug | along-aging share | tissues negative | Wilcoxon |
| --- | ---: | ---: | ---: |
| exenatide | +7.8% | 5 of 11 | p = 0.585 |
| **rapamycin** | **−21.1%** | **6 of 7** | **p = 0.0156** |

Exenatide's reduction is a projection of a large off-axis movement; rapamycin's is modest but
consistently along the aging direction. Rapamycin is the intervention with robust cross-species
lifespan evidence and GLP-1 agonism is not an established geroprotector, so the decomposition
separates them in the direction independent evidence already points — on data where the scalar
cannot. → [Rejuvenation or compression](intervention-direction.md)

**Limits:** 5 rapamycin animals across 7 tissues; a modest real alignment in exenatide is not
excluded.

## 2. An aged-only design cannot distinguish rejuvenation from compression

The same exenatide result read the way the field reads these — aged treated against aged control —
is a 13% epigenetic age reduction at p < 0.0001, surviving a within-chip paired control
(−0.198, SE 0.041, p = 0.0002). Adding a **young** treated arm shows the same drug moving young
animals **+0.192 toward the aged end**, further than it moves aged animals toward young. The
young-to-aged separation falls from 0.990 to 0.669: a third of the age difference removed,
interaction p < 0.0001, simple effects in opposite directions.

A young treated arm is the cheapest addition to such a design and almost no study includes one.
→ [Rejuvenation or compression](intervention-direction.md) · `assess_intervention_direction`

## 3. Duration is not a dose

The clock reset during reprogramming is a sigmoid, not a ramp: logistic R² **0.978** against 0.864
for a straight line, **midpoint day 16.3 ± 0.4**, with 10% to 90% of the reset inside **8.6 days**.
Days 0–11 move the axis under a tenth of the total; days 11–20 move two thirds.

Transient protocols at 10 to 17 days therefore span **3.9% to 58.4%** of the reset. Nearby durations
are not nearby doses, so an absent dose-response is what a sigmoid looks like when sampled across
its steep part — not evidence that duration does not matter.
→ [When the clock resets](reset-kinetics.md) · `fit_reset_kinetics`

**Limits:** one fibroblast line, so between-line variation in the midpoint is unmeasured; placing
published protocols on the curve assumes comparable kinetics across systems and is the weakest part.

## 4. A clock can fall by reset or by subtraction, and the difference decides the risk

A reset moves every subject to one destination, destroying subject ordering; a subtraction moves
each down from where it was, preserving it. Both read as epigenetic age falling. The discriminator
is the correlation of post-intervention with pre-intervention readings, which is scale-free and so
survives an offset, a noisier arm, or cells read far outside a clock's range.

Direct conversion of blood progenitors to neural stem cells carries donor ordering through at
**r = +0.976** across 12 donors, same-chip controlled. A completed round trip through pluripotency
does not: no donor signature remains, and the spread collapses.
→ [Reset or subtraction](reset-vs-subtraction.md) · `classify_age_change`

**Limits:** 3 paired donors for the round trip, 4 in the Sendai arm at p = 0.066, 12 only for direct
conversion.

## 5. Identity loss and de-aging are separable in time

Donor ordering survives direct conversion and into low passage — 12 donors, **r = +0.863,
p = 0.0003** — then collapses with continued culture: within the same three donors, a 45-unit spread
at day 0 becomes 3 units at high passage. Cells harvested early keep the donor's position; cells
carried on converge. **Passage number is a design parameter on the same footing as the protocol.**
→ [When the clock resets](reset-kinetics.md)

**Limits:** 3 donors at high passage, so the collapse is a within-donor contraction rather than a
significance test.

---

## What this body of work is, and is not

**It is not a discovery about aging.** No intervention here was shown to extend life or reverse it.
The mouse 4F cohort's mean effect is null and underpowered, and this project explains why rather
than fixing it: a short cyclic protocol reaches a fraction of a percent of the reset curve.

**It is a set of checks with a measured record of catching inflated claims** — including four of
this project's own, each withdrawn after a test it had itself proposed:

| claim | how it died |
| --- | --- |
| in vivo spread reflects identifiable responders | within-animal ICC +0.051 treated against +0.056 control |
| reprogramming resets where conversion subtracts | the one paired test leaned the other way |
| the reset is a property of establishing a line | a measured trajectory put it at day 16, before establishment |
| rapamycin's reduction is the same shadow as exenatide's | the decomposition said consistently along-aging |

That record is the argument for the tooling. Every check ships as a tested function that refuses
input it cannot judge, and each was built because a plausible reading of real data turned out to be
wrong in a way the standard analysis would not have surfaced.

## 6. A significant group mean is not a per-animal readout, and leakage hides the difference

The same exenatide effect that is unambiguous as a group mean (−0.129, p < 0.0001, within-chip
paired p = 0.0002) classifies **no** individual animal. Changing one thing — whether the animals
being scored helped fit the axis that scores them — moves the required arm size by a factor of 70:

| | age AUC | effect AUC | animals/arm for 80% power |
| --- | ---: | ---: | ---: |
| axis fitted on the scored animals | 1.000 | 0.929 | **4** |
| axis fitted on held-out animals | 1.000 | **0.441** | **279** |

Age classification is perfect either way, so the young arm works as a positive control and the
treatment null is readable. Fitting the axis on a study's own controls is the normal practice; it
inflates the age separation 2.7-fold and flips the verdict. A programme powering a study this way
concludes a dozen animals is ample when the per-animal question needs hundreds.
→ [Per-animal detectability](per-animal-detectability.md) · `assess_per_animal_detectability`

**It replicates in three cohorts, and gets worse.** In 656 human blood samples the inflation is
**4.39× (95% interval 3.85–5.15)**, rising to **6.27×** when whole plates rather than just subjects
are held out — so subject-level cross-validation, which feels sufficient, still leaves a 1.42× batch
component. Held-out AUC stays at 0.991: clocks track age fine; what inflates is d′, which is what
every power calculation rests on. An independent mouse cohort — different laboratory, intervention (4F partial
reprogramming), array and design — gives the same 2.7× age-separation inflation, moving its own
sample-size answer from 69 to 254 animals per arm. The per-split interval there is 1.55 to 6.04,
excluding 1, so the inflation is real in both; but with only 4 young animals the two-figure
agreement is partly luck. **"Roughly threefold" is the claim, not 2.7×.**

**Limits:** two cohorts, 6 and 11 tissues; the power columns assume normality and are
order-of-magnitude statements; the second cohort's young arm is small.

## Why none of this is validated against lifespan, and what it would take

The natural validation is external: collect the along-aging share for many interventions whose
lifespan effects are known, and test whether the share predicts them. That study cannot currently be
run, and the reason is specific rather than a matter of effort.

It needs intervention arms, a **young control group** to define the aging direction, and more than
one tissue, all in one cohort on a methylation array. Searching GEO for mouse intervention
methylation datasets returns exactly one that has all three — the one used here, with two
interventions. The others are cross-species panels, primate surveys, or intervention studies with no
young arm. With two interventions there is no correlation to test, which is why §1 above is a
consistency check against independent evidence rather than a validation.

So the honest position is that **clock-based intervention screening is unvalidated against
lifespan, and the data to validate it does not exist in public repositories.** That is not an
argument against using clocks; it is an argument for depositing the arms that would make validation
possible. Three or four published cohorts with a young control arm would be enough.

**What would settle the open questions is experimental, and specific:** a reprogramming time course
with the same donors measured before and after, which needs no new animals; a young treated arm in
any intervention study; chip identifiers reported with the arrays; and the reset curve measured in
whatever system a programme actually intends to use.
