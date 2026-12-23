# Rejuvenation or compression: what an aged-only design cannot see

Every result elsewhere in this project concerns reprogramming. The reset-or-subtraction question is
not specific to reprogramming — it applies to anything that lowers a clock — and asking it of a
drug exposes a failure mode in how intervention studies are normally designed.

GSE279437 tests two interventions current in the field, the GLP-1 receptor agonist **exenatide** and
**rapamycin**, in aged mice on the mammalian methylation array: 72 animals across up to 11 tissues
each, with sample names that are sentrix identifiers, so chip can be controlled rather than assumed.

The axis here is a young-against-aged discriminant built from **controls only**, so no treated animal
informs it, validated on held-out animals with splits by **animal** rather than by array. Held-out
AUC separating aged from young control animals: **0.964 ± 0.019** over 40 splits. Readings are scaled
so young control is 0 and aged control is 1.

## The aged arm alone looks like rejuvenation

| arm | animals | aged units | SD |
| --- | ---: | ---: | ---: |
| Young_ctrl | 22 | +0.011 | 0.087 |
| Aged_ctrl | 14 | +1.001 | 0.054 |
| **Aged_exenatide** | 13 | **+0.872** | 0.073 |
| **Aged_rapamycin** | 5 | **+0.878** | 0.066 |

Exenatide moves aged animals −0.129 (Welch p < 0.0001) and rapamycin −0.123 (p = 0.0095) — a
roughly 13% reduction on the young-to-aged scale.

It survives the control the mouse 4F arrays could never support. Sixteen of 32 chips carry both
aged arms; restricted to those, the difference is −0.197, and the **within-chip paired contrast
across 16 chips is −0.198 (SE 0.041, p = 0.0002)**.

Variance is not collapsed (1.79× and 1.48×, Levene p = 0.40 and 0.80), so on the reset-or-subtraction
reading this is not a reset. Reported as the field reports such results — the aged arm, against its
control — this is a clean, chip-controlled, significant rejuvenation effect.

## The young arm says it is not rejuvenation

| arm | animals | aged units |
| --- | ---: | ---: |
| Young_ctrl | 22 | +0.011 |
| **Young_exenatide** | 8 | **+0.203** |

The same drug moves **young** animals **+0.192 toward the aged end** (p < 10⁻⁶) — further than it
moves aged animals toward the young end.

| | young → aged separation |
| --- | ---: |
| controls | 0.990 |
| exenatide | 0.669 |

- **32.4% of the age separation is removed**
- age-by-drug interaction **−0.321, permutation p < 0.0001**
- simple effects point in **opposite directions**: young **+0.192**, aged **−0.129**

!!! danger "The standard design cannot tell rejuvenation from compression"

    Both arms move toward each other, so the drug's effect on this axis is a **compression toward a
    shared state**, not a translation toward youth. An aged-treated-against-aged-control study —
    which is how essentially all of these are run — sees only the aged arm, and would report a 13%
    epigenetic age reduction at p < 0.0001 and call it rejuvenation.

    **Only a young treated arm distinguishes the two**, and almost no intervention study includes
    one. It is the cheapest possible addition to the design: the same drug, the same assay, animals
    that are not aged.

    The prediction is directional and easy to check. If an intervention genuinely reverses aging, it
    should move aged animals toward young and leave young animals roughly where they are. If it
    compresses, it moves both arms toward a common point, and the young arm moves the *wrong way*.

!!! warning "What this does not establish"

    **The young effect could be real biology.** A GLP-1 agonist plausibly shifts metabolic state in
    a healthy young animal, and if this axis partly reads metabolic status rather than age as such,
    both movements are genuine and the compression is a true description of what the drug does. That
    is not a reason to discount it — it is the point. The measurement cannot separate "younger" from
    "shifted toward a drug-specific state", and the aged arm alone cannot reveal which happened.

    **It does not say the drug is useless.** Exenatide and rapamycin may extend life or improve
    function through mechanisms this axis does not track. What it says is narrower and still
    important: *a methylation-clock reduction in an aged-only design is not evidence of
    rejuvenation.*

    **Rapamycin is unresolved.** There is no young rapamycin arm, so its −0.123 (p = 0.0095) carries
    exactly the same ambiguity and this dataset cannot settle it.

    **Limits:** 8 young treated animals; the axis is a discriminant rather than a calibrated clock,
    so units are "fraction of the young-to-aged gap" and not years; and the compression is measured
    on one axis in one cohort.

## The clock reads a shadow: the drugs do not move along the aging direction

A projection onto one axis cannot say whether a drug moves cells *along* the aging direction or
somewhere else entirely, with the clock reading an incidental shadow. That distinction decides
whether a clock reduction means anything — and it is the question the identity-subspace work asked
of reprogramming, put to a drug. Effect vectors are computed per tissue and compared by angle, so
tissue composition cannot drive the result.

In 23,498 dimensions two unrelated vectors sit near 90° by construction, so the angles are
informative only if this measurement can resolve a real alignment. It can: split the control
animals in half and the aging direction agrees with **itself** at a median of **64.6°**.

| comparison | median angle |
| --- | ---: |
| aging direction against itself, split by animal — *the noise ceiling* | **64.6°** |
| aging direction between different tissues | 88.2° |
| **exenatide on aged, against aging** | **90.5°** |
| **rapamycin on aged, against aging** | **102.2°** |
| **rapamycin against exenatide** | **83.7°** |

Read against the ceiling: the aging direction is resolvable at 65°, and every drug comparison sits
at 84° to 102° — no resolvable alignment with aging, and none with each other.

The magnitudes make it worse rather than better. Relative to the whole young-to-aged distance, the
exenatide effect is **0.538** in aged animals and **1.217** in young ones: in a young mouse the drug
moves the methylome *further than the entire distance between young and aged*, in a direction that
has no resolvable relationship to aging.

!!! danger "Two orthogonal mechanisms, one identical clock reduction"

    Exenatide and rapamycin sit **83.7°** apart — they act in unrelated directions — and produce
    nearly the same clock reduction: −0.129 and −0.123. A scalar that two unrelated interventions
    move identically is **degenerate**: it cannot distinguish what was done.

    So the clock reduction here is the projection of a large off-axis movement, not travel back
    along the aging direction. Any sufficiently large change in the methylome has *some* component
    on the axis, and the clock cannot report that the change was off-axis.

    **Rapamycin is not the same case — see the decomposition below.** An earlier version of this
    page concluded from the angles that its reduction was "the same kind of shadow". A direct test
    of the along-aging component does not support that, and the claim is withdrawn.

!!! warning "Stated precisely"

    The claim is **no resolvable alignment**, not proven orthogonality. The 64.6° ceiling is itself
    far from 0°, so the aging direction is noisy and the gap between 64.6° and 90.5° is real but not
    large. A smaller true alignment than this cohort can resolve is not excluded.

    The 88.2° between tissues also means there is no single aging direction to be aligned with —
    each tissue has its own, which agrees with this project's earlier finding that tissue aging
    directions are 64° to 84° apart. The comparisons above are therefore within-tissue throughout.

## How much of each effect lies along aging: the decomposition

"No resolvable alignment" leans on a noise ceiling. A cleaner test decomposes each drug's effect
into a component **along** the aging direction and a component orthogonal to it, and tests the
along-aging component against a null built by permuting treatment labels among that tissue's aged
animals. The permutation carries the same noise as the estimate, so no ceiling is needed.

A genuine reversal puts a large **negative** share along aging, consistently across tissues. A
shadow puts a share near zero, in inconsistent directions, however large the total movement.

| drug | median share along aging | tissues negative | sign test | Wilcoxon (share < 0) | tissues at p<0.05 |
| --- | ---: | ---: | ---: | ---: | --- |
| **exenatide** | **+7.8%** | 5 of 11 | p = 0.726 | **p = 0.585** | 1, chance expects 0.6 |
| **rapamycin** | **−21.1%** | 6 of 7 | p = 0.0625 | **p = 0.0156** | 1 (adipose, −88.7%, p = 0.005) |

!!! success "The decomposition separates two interventions that the clock cannot"

    The clock scalar calls them the same: −0.129 and −0.123. The decomposition does not.

    - **Exenatide is a shadow.** Its along-aging share is +7.8%, the sign splits 5 against 6 across
      tissues, and the single tissue reaching p < 0.05 is what 11 tests produce by chance — and it
      points the *wrong* way (+46.5%). The clock reduction is a projection of a large off-axis
      movement.
    - **Rapamycin is not.** Its share is negative in 6 of 7 tissues with a median of −21%, Wilcoxon
      p = 0.0156, and −88.7% at p = 0.005 in adipose. Modest, but consistently along the aging
      direction.

    Between drugs the difference is marginal on its own (Mann–Whitney p = 0.075); the asymmetry in
    the within-drug consistency is the stronger signal.

    **This is the clearest validation the method gets.** Rapamycin is the intervention with robust
    cross-species lifespan evidence; GLP-1 agonism is not an established geroprotector. Given only
    the methylation data and a clock, the two are indistinguishable. Given the decomposition, they
    separate — and in the direction the independent evidence already points.

!!! warning "The correction this forced"

    The angle analysis above concluded that **both** drugs were shadows. For rapamycin that was too
    strong, and it is withdrawn. Angles near 90° in 23,000 dimensions are a weak instrument; the
    decomposition with a permutation null is the right test, and it says the two drugs differ.

    Limits: 5 rapamycin animals across 7 tissues, so the Wilcoxon rests on 7 values; the "share
    along aging" is relative to each tissue's own aging direction, which is itself estimated from 22
    young and 14 aged animals; and a modest real alignment in exenatide is not excluded.

## The check, as a call

```python
from rejuvenatekit import assess_intervention_direction

result = assess_intervention_direction(
    young_control, young_treated, aged_control, aged_treated, name="exenatide"
)
print(result.verdict())
```

On the readings above it returns:

> exenatide, aged mice: aged arm −0.129, young arm +0.192, separation 0.990 to 0.669 (32.4%
> removed, young-arm share +1.48, interaction p = 0.0000). **COMPRESSION, NOT REJUVENATION:** the
> arms move toward each other, so the aged arm's improvement is a convergence on a shared state
> rather than a move toward youth. Reported without the young arm this reads as rejuvenation.

One reading per **subject**, not per sample — average an animal's tissues first, or arrays get
counted as animals. A young treated arm is required and the call refuses without one, because
nothing else separates the two explanations.

!!! note "Why a significant interaction is not enough on its own"

    A genuine reversal *also* shrinks the young-to-aged separation, so the interaction is
    significant in both cases and cannot discriminate. What distinguishes them is whether the young
    arm moves the **wrong way by enough to matter**: `young_arm_share` is the young arm's movement
    as a share of the aged arm's, and compression is called only above a quarter. The GLP-1
    readings sit at +1.48 — the young arm moves half again as far as the aged arm. A young arm that
    merely jitters lands well below the threshold, which a test on simulated reversal confirmed
    after the first version of this logic wrongly flagged it.
