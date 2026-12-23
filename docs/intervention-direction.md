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
