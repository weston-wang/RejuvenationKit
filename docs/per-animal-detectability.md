# A significant group mean is not a per-animal readout

A clock endpoint can carry a highly significant group difference and still say nothing about any
single animal. The two claims are separated by one thing: whether the effect is measured against
**between-subject spread** or against the **standard error of a mean**, which shrinks with the
number of animals while the spread does not.

This matters because programmes act on individuals — which animal responded, which dose to carry
forward — on the strength of a p-value computed on a group.

## The measured case

In a public mouse cohort, exenatide's effect on a validated aging axis is unambiguous as a group
mean: **−0.129 on a young-to-aged scale, p < 0.0001**, surviving a within-chip paired control at
−0.198, SE 0.041, p = 0.0002. Asked instead to classify a single animal as treated or control, the
same readings give nothing.

The comparison below changes one thing only — whether the animals being scored contributed to the
axis that scores them. Same data, same animals, same tissues, same ridge.

| | age d′ | age AUC | effect d′ | effect AUC | **animals/arm for 80% power** |
| --- | ---: | ---: | ---: | ---: | ---: |
| axis fitted on the scored animals | 13.64 | 1.000 | 2.02 | 0.929 | **4** |
| axis fitted on held-out animals | 4.98 | 1.000 | 0.24 | 0.441 | **279** |

The study ran 14 control and 13 treated animals.

!!! danger "The sample-size answer moves by a factor of 70"

    Fitting the aging axis on a study's own control animals and then scoring those animals is the
    normal way this is done. It inflates the age separation **2.7-fold**, and it changes the
    required arm size from 279 animals to 4 — flipping the verdict from "group mean only" to
    "supports a per-subject readout".

    A programme that powers a study this way will conclude that a dozen animals is ample when the
    per-animal question needs hundreds. That is a plausible mechanism for clock-based intervention
    results failing to replicate, and it is cheap to check.

!!! note "The young arm is the positive control that makes the null readable"

    Age classification holds at **AUC 1.000 both ways**: the readout separates young from aged
    animals perfectly even when fully held out. So the treatment null is a statement about the
    treatment, not about a broken pipeline. Without a young arm there is no way to tell those apart,
    and a null means nothing.

    The held-out effect AUC of **0.441** sits below 0.5 — treated animals do not separate from
    controls in the claimed direction at the level of one animal. The group effect is real and
    depends on the within-chip pairing; it does not survive as a per-animal signal.

## Does it replicate? An independent cohort

The inflation above is a claim about a *practice*, so it should reappear in an unrelated study. The
second cohort is independent in every way that matters: a different laboratory, a different
intervention (in vivo partial reprogramming with four factors, not a GLP-1 agonist), a different
array (12,518 probes against 23,498), a different design, and its own young arm.

| 4F cohort | age d′ | age AUC | effect d′ | effect AUC | animals/arm for 80% power |
| --- | ---: | ---: | ---: | ---: | ---: |
| axis fitted on the scored animals | 21.89 | 1.000 | 0.48 | 0.645 | **69** |
| axis fitted on held-out animals | 8.01 | 1.000 | 0.25 | 0.539 | **254** |

**Age separation inflation: 2.7× — the same point estimate as the GLP-1 cohort.**

!!! success "The phenomenon replicates; the precise factor is less certain than it looks"

    What replicates solidly is the direction and order of magnitude: leakage inflates the age
    separation roughly threefold, and the per-animal sample size several-fold, in two unrelated
    cohorts. The per-split inflation ratio here has a median of 2.87 and a 2.5–97.5 percentile range
    of **1.55 to 6.04** — an interval that excludes 1, so the inflation is real in this cohort too.

    But this study has only **4 young animals**, so each held-out split scores 2. The agreement with
    the first cohort at two significant figures is therefore partly luck, and should not be quoted
    as a calibration constant. Treat "roughly threefold" as the finding.

    The held-out effect AUC of 0.539 is essentially chance, consistent with this cohort's published
    null. Note that here even the *leaked* estimate demands 69 animals per arm against the 13 run —
    so in this study leakage alone would not have rescued the design.

## A third cohort, where sample size is not a limit

Both animal cohorts are small. The core claim needs no intervention arm to test — only young
subjects, old subjects, and enough of both. This cohort has **656 human whole-blood samples aged 19
to 101** on a human array with plate recorded, so the inflation can be estimated precisely and then
checked against batch structure.

| 656 human samples (60 young, 313 old, 9 plates) | age d′ | age AUC |
| --- | ---: | ---: |
| axis fitted on the scored subjects | 16.33 | 1.000 |
| held out **by subject** | 3.70 (SD 0.27, 200 splits) | 0.991 |
| held out **by plate** | **2.60** (SD 0.63) | — |

**Inflation 4.39×, 95% interval 3.85 to 5.15** against the subject-held-out estimate, and **6.27×**
against the plate-held-out one.

!!! danger "Holding out subjects is not enough — hold out whole batches"

    Subject-level cross-validation removes most of the leakage but leaves a further **1.42×**: an
    axis fitted on subjects from the same plates it is then scored on still borrows batch structure.
    The d′ falls 16.33 → 3.70 → 2.60 as first subjects and then plates are properly separated.

    This is a second mechanism, independent of the first, and it is the one most likely to survive
    a careful analyst's attention, because splitting by subject *feels* like enough.

!!! note "What is inflated is the effect size, not whether clocks track age"

    Held-out AUC stays at **0.991** — the readout separates young from old subjects almost perfectly
    even when fully held out. Clocks track age; that is not in question. What inflates is **d′**, and
    d′ is what every power calculation and every per-subject detectability claim is built on.

### Across three cohorts

| cohort | young subjects | inflation |
| --- | ---: | ---: |
| GLP-1 mouse | 22 | 2.7× |
| 4F mouse | 4 | 2.7× (interval 1.55–6.04) |
| **human blood** | **60** | **4.39× (3.85–5.15)**, 6.27× batch-held-out |

The honest summary is **several-fold, and larger once batch structure is held out too** — not a
single constant. The direction and the order of magnitude replicate in three independent cohorts
across two species and three arrays.

## The check, as a call

```python
from rejuvenatekit import assess_per_animal_detectability

result = assess_per_animal_detectability(
    young_control=young_readings,  # one HELD-OUT reading per animal
    aged_control=control_readings,
    aged_treated=treated_readings,
)
result.verdict  # "group mean only, not a per-subject readout"
result.age_auc  # the positive control: must be high
result.subjects_per_arm_for_power  # what the per-animal question would actually need
```

`classifies_age` must be true before `classifies_treatment` means anything. `effect_share_of_age_gap`
puts the effect on an interpretable scale: the measured case is 0.131, a thirteenth of the whole
young-to-aged distance.

!!! warning "Readings must be held out, and the function cannot tell if they are not"

    Nothing in a list of numbers reveals that the axis was fitted on the animals that produced them.
    Use `assert_axis_excludes_scored_samples`, or fit on one set of control subjects and score
    another. Every number in the table above is the cost of skipping that step.

## Enforcing it

The batch requirement is the easy one to miss, so it ships as an assertion rather than advice:

```python
from rejuvenatekit import (
    assert_axis_excludes_scored_batches,
    assert_axis_excludes_scored_samples,
)

# the existing check: no sample may be scored on an axis it helped define
assert_axis_excludes_scored_samples(axis_samples, scored_samples)

# the new one: no PLATE, CHIP or RUN may span the two sets either
assert_axis_excludes_scored_batches(
    {"ctrl_01": "plate1", "ctrl_02": "plate1"},  # sample -> batch, axis side
    {"treat_01": "plate3", "treat_02": "plate4"},  # sample -> batch, scored side
)
```

Pass whichever grouping the assay actually shares — sentrix or chip id, plate, sequencing run,
processing day. A batch on both sides raises, naming the batch and how many scored samples it
affects. The two checks are independent: the samples can be fully disjoint while every plate is
shared, which is the case that passes a careful review and still carries the 1.42×.

!!! warning "This factor applies to d′, not to effect sizes"

    The inflation measured here is multiplicative in **d′**, which is what power calculations and
    per-subject detectability rest on. The bias in a treatment **effect size** is a different
    quantity: it is **additive** in how far that study's own controls were displaced, so it cannot
    be divided out. See
    [Why there is no universal correction factor](what-survives.md#why-there-is-no-universal-correction-factor).

## Limits

One cohort, 22 young, 14 aged control and 13 treated animals, 11 tissues, on a 23,000-probe subset.
The held-out figures average 120 animal-level splits. The power column assumes a normal
between-animal distribution and a two-sided test at 0.05; it is an order-of-magnitude statement,
not a protocol number. Whether the 2.7-fold inflation generalises to other axes and cohorts is
untested — but it is testable in any study that already has a young arm.
