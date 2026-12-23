# When the clock resets: a measured transition curve

Earlier pages established *that* full reprogramming resets the aging axis while partial protocols
and direct conversion do not. That left the threshold between them inferred from three separate
studies. GSE54848 measures it directly, in one trajectory, on 450K arrays: human dermal fibroblasts
sampled at days 0, 3, 7, 11, 15, 20 and 28 of OSKM reprogramming, then at passages 1 to 3 after
establishment, with embryonic cells as the destination.

| day | 0 | 3 | 7 | 11 | 15 | 20 | 28 | passages 1–3 | embryonic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| axis | −22.8 | −19.4 | −24.2 | −30.2 | **−50.4** | −98.1 | −111.3 | −108.6 | −98.8 |
| SD across replicates | 1.2 | 0.1 | 3.0 | 2.4 | **17.3** | 1.0 | 8.0 | — | — |

## It is a sigmoid, not a ramp

| fit | R² |
| --- | ---: |
| logistic | **0.978** |
| straight line | 0.864 |

- **Midpoint: day 16.3 ± 0.4** — half the reset done
- **Steepness: k = 0.508 ± 0.075 per day**
- **10% to 90% of the reset spans 8.6 days**, from day 12.0 to day 20.7

Days 0 to 11 are nearly flat: 11 days of OSKM move the axis about 7 units, under a tenth of the
total. Then days 11 to 20 move it 68. By day 20 the cells are already at the embryonic value, and
establishment adds nothing — so the reset is **not** a consequence of establishing a line, which
the previous inference had supposed. Replicate variance peaks at the midpoint (SD 17.3 at day 15
against 1.2 at day 0), which is what a population split between flipped and unflipped cells looks
like.

## Where partial protocols sit on it

| protocol | duration | fraction of the reset |
| --- | --- | --- |
| short cyclic induction | ~2–4 days | **0.1% → 0.2%** |
| Sendai, sorted | 9–15 days | 2.4% → 33.7% |
| transient reprogramming | 10–17 days | **3.9% → 58.4%** |

!!! success "One curve explains four separate anomalies"

    Everything this project measured that looked odd is the same phenomenon — these protocols sit
    on the flat foot and the cliff edge of a sigmoid rather than on a ramp.

    - **No dose-response in duration.** Days 10 to 17 span 3.9% to 58.4% of the reset. Nearby
      durations give wildly different fractions, so with four timepoints and ordinary noise no
      clean trend is visible. The effect is not dose-independent; it is sitting on a cliff.
    - **Donor ordering survives at days 9–15.** Those cells are 2.4% to 33.7% through the reset.
      Ordering persists because the reset has barely begun, not because reprogramming preserves it.
    - **The variance spike** at day 15 is the midpoint, where cells are maximally heterogeneous in
      whether they have flipped.
    - **The in vivo null.** A short cyclic protocol reaches a fraction of a percent of the reset.
      That is a mechanistic account of a null effect, not a statistical excuse for one.

!!! warning "What is measured here, and what is extrapolated"

    **Measured, and solid:** the curve. One densely sampled trajectory, replicated at each
    timepoint, R² = 0.978, midpoint day 16.3 ± 0.4. The flatness through day 11 and the plateau from
    day 20 are each supported by several timepoints.

    **Extrapolated, and much weaker:** placing published protocols on it. That assumes comparable
    kinetics across systems, and the most interesting case — short cyclic induction in mouse tissue
    — differs from human fibroblasts in culture in nearly every respect: species, cell type, delivery,
    and the fact that cyclic protocols switch the factors off between pulses. **If progression
    reverts during an off period, cyclic exposure does not accumulate along this curve at all**, and
    its position would be set by the longest single pulse rather than by total exposure. That
    prediction is testable and untested.

    **Also:** one fibroblast line, so between-line variation in the midpoint is unmeasured; the axis
    is a blood clock read on fibroblasts and stem cells, far outside its training range, so only
    relative structure is interpretable, never the absolute values; and protocol durations are taken
    as published, which is approximate.

!!! note "What a lab would do with this"

    The midpoint and steepness are the design parameters a partial-reprogramming protocol needs and
    nobody publishes. They say where a given duration lands, how much a day of extra exposure costs,
    and where the boundary is between an intervention that preserves cell identity and one that
    commits to the reset. Measuring this curve in the actual target system — the cell type and
    delivery a program intends to use — is a single methylation time course, and it converts
    duration from a guess into a calibrated parameter.

## Conversion has a different trajectory: identity is lost to passage, not to conversion

The same question can be put to direct conversion, which is donor-matched at every stage in
GSE295849 — day 0, day 14, day 26, low passage and high passage, all from donors measured at
day 0. An endpoint cannot tell a parallel shift from a path that converges late, so the ordering
and the spread are followed through the whole trajectory.

| stage | matched donors | donor SD | r with day 0 | `classify_age_change` |
| --- | ---: | ---: | ---: | --- |
| day 0 | 12 | 62.31 | — | — |
| day 14 | 6 | 13.06 | +0.929 (p = 0.008) | subtraction |
| day 26 | 4 | 17.95 | +0.857 (p = 0.143) | undetermined |
| low passage | 12 | 33.93 | **+0.863 (p = 0.0003)** | subtraction with narrowing |
| high passage | 3 | **1.68** | −0.953 | too few donors |

Ordering holds through the conversion and into low passage, on all twelve donors at p = 0.0003.
Then it goes. Within the **same three donors** that reach high passage:

| stage | values | range | variance |
| --- | --- | ---: | ---: |
| day 0 | −0.6, +42.5, +44.9 | 45.5 | 655.9 |
| low passage | −87.3, −65.8, −49.4 | 37.9 | 361.1 (1.8× collapse) |
| high passage | −72.3, −75.6, −74.7 | **3.2** | **2.8 (234× collapse)** |

!!! success "De-aging and the loss of donor identity are separable in time, not only in mechanism"

    Donor identity **survives the conversion itself and is lost to continued passaging**. Cells
    harvested early keep the donor's position on the axis; cells carried on in culture converge on
    a common value regardless of where they started.

    For a cell-therapy programme that makes this a design parameter: **passage number sits on the
    same footing as the conversion protocol**, and the two can be chosen independently. A protocol
    that de-ages while preserving donor structure exists in the early window and stops existing
    later, which is not something an endpoint measurement can see.

    It also distinguishes the two interventions mechanistically rather than only by outcome.
    Reprogramming erases donor position at a sharp transition around day 16, during the protocol.
    Conversion erases it gradually, through culture, after the protocol is over. Same destination,
    different route, different point of control.

!!! warning "Three donors at high passage"

    The collapse is read from a within-donor contraction — a 45-unit spread becoming 3 in the same
    three donors — not from a significance test, which three donors cannot support. The low-passage
    result behind it rests on all twelve donors at p = 0.0003 and is the stronger claim. Whether the
    convergence point is reproducible, and at what passage it arrives, is unmeasured.

## Fitting it on your own system

```python
from rejuvenatekit import fit_reset_kinetics

kinetics = fit_reset_kinetics(
    {
        0: [-22.0, -23.0],
        7: [-21.5, -24.2],
        11: [-28.0, -30.2],
        15: [-38.2, -62.6],
        20: [-97.4, -98.8],
        28: [-104.0, -111.3],
    },
    name="my protocol",
)
print(kinetics.verdict())
print(kinetics.fraction_at_day(12))  # where a 12-day protocol lands
```

Readings may be on any scale — only the shape is fitted — so an uncalibrated axis is fine. At
least five distinct days are required.

!!! warning "The one failure this cannot flag for you"

    `is_sigmoid` compares the logistic against a straight line, so it catches a trajectory that
    really is gradual. It does **not** catch sampling that covers only the steep part: over the
    transition alone a sigmoid looks linear, the fit still converges, and the midpoint it returns
    is not identifiable. **Sample before the fall begins and after it finishes**, or the midpoint
    is an artifact of where you happened to start.
