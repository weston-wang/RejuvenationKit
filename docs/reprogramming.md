# Rejuvenation or dedifferentiation?

Partial reprogramming lowers methylation-clock age. The question that decides whether
a protocol is useful is *why* it fell. A cell can be genuinely younger while still a
fibroblast, or it can be on its way to pluripotency, where every clock reads near zero
by construction. The second is the dose-limiting hazard: cells far enough along that
path do not come back, and they form teratomas. Papers report the clock drop and
identity retention as separate results, so there has been no number for how much of a
given age reversal is explained by loss of identity.

`rejuvenatekit.reprogramming` computes that number, for any linear clock.

## The decomposition

A linear clock is a weight vector \(w\) on its CpGs with linear predictor
\(L(b) = w^\top b + c\) and age \(g(L)\) for a monotone \(g\). Let \(u\) be the
**dedifferentiation axis**: the direction from the parental cell type to the fully
reprogrammed state, measured on reference samples. For a treated-minus-control contrast
\(d\), the clock change splits exactly:

\[
w^\top d \;=\; \underbrace{s\,(w^\top u)}_{\text{axis-attributable}} \;+\;
\underbrace{w^\top (d - s u)}_{\text{retained}},
\qquad s = \frac{u^\top d}{u^\top u}.
\]

\(s\) is the fraction of the way to the reprogrammed state the contrast has travelled,
and \(w^\top u\) is the clock change of *complete* reprogramming. Their product is the
age drop a cell \(s\) of the way to pluripotency shows with no rejuvenation at all. The
remainder is orthogonal to the axis: age reversal the axis cannot explain.

This is an oblique projection, the same construction as cancelling a known interference
direction before applying a matched filter. Three consequences follow:

- **It is exact algebra**, not a model fit, for any linear clock.
- **\(s\) is clock-independent**, so the same progress estimate decomposes every clock.
- **\(w^\top u\) is a property of the clock**, so clocks differ in how much apparent age
  reversal they manufacture from a given amount of identity loss. `clock_exposure`
  reports it alongside \(\cos(w, u)\).

### Errors in variables

\(u\) is estimated from finite samples, and noise inflates \(u^\top u\), which attenuates
\(s\) toward zero and understates dedifferentiation. Given replicate profiles of one
biological state, the inflation
\(\sum_j \sigma_j^2 \,(1/n_\text{origin} + 1/n_\text{target})\) is estimable and is
subtracted. On the data below the axis is long and the correction is only 1.6%, but for a
short axis, such as an early timepoint or a milder protocol, it is the difference between
"no dedifferentiation" and "attenuated to look like none".

### Years, and the clock's nonlinearity

Horvath's transform is nonlinear, so the split is computed on the linear predictor and
then evaluated at the control's own operating point: the axis-attributable change is
\(g(L_\text{control} + s\,w^\top u) - g(L_\text{control})\) and the retained change is the
rest of the observed difference. Curvature is therefore charged to the retained term;
compare contrasts whose controls sit at similar predicted ages.

## Reanalysis of Gill et al. 2022

[Gill et al.](https://doi.org/10.7554/eLife.71624) (GEO
[GSE165178](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165178) and
[GSE165179](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165179)) is the ideal
test, because it contains both arms of the comparison on one platform:

- **Continuous reprogramming** (Sendai OSKM, days 9/11/15), sorted into SSEA4+ cells that
  are reprogramming and CD13+ cells from the same well that are not. The CD13+ fraction is
  the control, so donor, batch and culture time cancel.
- **Maturation-phase transient reprogramming (MPTR)**, where OSKM is withdrawn, against
  untreated negative controls from the same donor and day.

The axis is estimated once, from three parental fibroblast samples and two iPSC lines in
the transient series, and applied to both arms. Nothing about the axis is fitted to the
contrasts it decomposes.

| Arm | Clock | Total | Axis progress \(s\) | Axis-attributable | Retained (95% CI) | Share from axis |
|---|---|---:|---:|---:|---:|---:|
| Continuous | Horvath multi-tissue | −22.0 y | 0.164 | −16.8 y | **−5.2 y** (−8.0, −2.4) | 76% |
| Continuous | Horvath skin & blood | −18.4 y | 0.191 | −19.8 y | **+1.4 y** (−1.1, +3.9) | 108% |
| Continuous | PhenoAge | −13.8 y | 0.180 | −15.2 y | **+1.4 y** (−4.7, +7.5) | 110% |
| Transient (MPTR) | Horvath multi-tissue | −9.7 y | 0.010 | −1.1 y | **−8.6 y** (−19.6, +2.5) | 12% |
| Transient (MPTR) | Horvath skin & blood | −8.5 y | 0.006 | −0.9 y | **−7.6 y** (−21.2, +6.1) | 10% |
| Transient (MPTR) | PhenoAge | −7.0 y | −0.001 | +0.1 y | **−7.1 y** (−53.4, +39.2) | −1% |

Continuous arm: 11 contrasts, 4 donors. Transient arm: 13 contrasts, 3 donors, averaged
within donor before inference. A share above 100% means the axis explains more than the
whole observed drop, so the retained component is slightly positive.

Three things follow, and none of them is visible from the clock readings alone.

1. **During continuous reprogramming the clock drop is mostly not rejuvenation.** Across
   three clocks, 76–110% of it is attributable to the pluripotency axis. Two of the three
   clocks leave no retained component at all. A programme that reads a 46-year drop at
   day 15 as a 46-year rejuvenation is reading dedifferentiation.
2. **Transient reprogramming behaves differently in kind, not just in degree.** Only about
   a tenth of its smaller drop is axis-attributable, consistently across clocks. This is
   quantitative support for the paper's central claim, now with the confounder measured
   rather than argued away.
3. **The MPTR result is underpowered.** All three clocks agree on roughly −7 to −9 retained
   years, but with three donors no interval excludes zero
   (\(p\) = 0.079 for the multi-tissue clock). Two scatter figures matter here and are not
   interchangeable. Individual contrasts scatter with SD 15.4 years, which is what a design
   with one contrast per donor would face: about 21 donors for 80% power at a 10-year
   retained effect. Donor *means*, averaging the four or five contrasts each donor
   contributes here, scatter with SD 4.8 years, which is the quantity
   `summarize_retained_rejuvenation` actually does inference on: about 5 donors. Replicate
   control profiles alone differ by 3.4 years of Horvath age, so most of that scatter is
   measurement, not biology — quantified below.

### More than one confounder: identity subspaces

One axis answers only "is this cell becoming pluripotent?". Cultures also move because of
days in culture, passage number, selection pressure, and exposure to the delivery vector
without reprogramming. Each is a direction, and a change orthogonal to the pluripotency
axis can still lie inside one of them, where the single-axis estimator reports it as
retained rejuvenation.

`identity_subspace` takes several named transitions and projects all of them out at once,
by least squares with the same noise correction extended to the whole Gram matrix,
including the covariance between directions that share a reference sample. Two directions
are estimable in this dataset beside pluripotency:

| Direction | Reference samples | Squared length, raw → corrected |
|---|---|---:|
| Pluripotency | parental fibroblasts → iPSC | 17.034 → 16.758 |
| Vector exposure | untreated controls → cells that received the protocol but failed to reprogram | 0.177 → 0.145 |
| Culture duration | day-10 → day-17 untreated controls | 0.122 → **−0.043** |

**Culture duration is not estimable here**, and the correction says so rather than
silently projecting onto noise: its measured length is shorter than the replicate noise
of the samples that define it, so `identity_subspace` refuses it and names it. Without
the correction the estimator would happily attribute years to a direction that is noise.
Pluripotency and vector exposure are nearly orthogonal (cosine 0.017, correlation-matrix
condition number 1.0), so their attributions are well determined.

Adding vector exposure to the projection:

| Arm | Directions | Total | Identity-attributable | Retained (95% CI) |
|---|---|---:|---:|---:|
| Continuous | pluripotency | −22.0 y | −16.8 y | −5.2 (−8.0, −2.4), p = 0.010 |
| Continuous | + vector exposure | −22.0 y | −17.4 y | −4.6 (−7.1, −2.1), p = 0.010 |
| Transient | pluripotency | −9.7 y | −1.1 y | −8.6 (−19.6, +2.5), p = 0.079 |
| Transient | + vector exposure | −9.7 y | −2.9 y | −6.8 (−18.7, +5.2), p = 0.136 |

Transient reprogramming sits 0.57 of the way along the vector-exposure direction, which
is unsurprising since those cells did receive the protocol, and that accounts for 1.8 of
the 8.6 retained years, about a fifth of the claim. Continuous reprogramming barely moves,
because SSEA4+ and CD13+ cells come from the same well and their vector exposure cancels
in the contrast. This is what the generalization is for: the single-axis estimate was
right about pluripotency and still credited a culture effect to rejuvenation.

### Where the window closes

Axis progress identifies the transition directly. For continuous reprogramming it is
0.030 at day 9, 0.039 at day 11 and 0.384 at day 15. With a 10% ceiling,
`recommend_induction_window` returns day 11 as the last safe duration tested and day 15 as
the first exceeding it, which brackets the point of no return between them and says where
the next experiment should sample. MPTR never exceeds the ceiling at any duration tested,
up to 17 days.

### Which clock to use

| Clock | CpGs here | \(\cos(w, u)\) | Complete reprogramming |
|---|---:|---:|---:|
| Horvath multi-tissue | 334 | −0.162 | −56.4 y |
| Horvath skin & blood | 391 | −0.221 | −51.2 y |
| PhenoAge | 513 | −0.073 | −84.4 y |
| Hannum | 63 | −0.080 | −18.4 y |

No clock is clean: every one of them moves a long way under complete reprogramming, so
every one converts identity loss into apparent rejuvenation. The practical consequence is
not to pick a favourite but to report \(s\) next to whatever clock is used. Hannum is
further compromised here by having only 63 of its CpGs on this array, and in the
continuous arm its drop and its axis component disagree in sign.

## Mouse, in vivo

The experiments this is meant to serve are not cell culture. `datasets` pins Browder et
al. 2022's in vivo partial reprogramming series (GSE190665): 168 arrays on the mammalian
methylation chip across seven arms — wild-type controls, 4F animals untreated, and 4F
animals induced for 1, 7 and 10 months — with normalised beta values.

```python
from rejuvenatekit.datasets import (
    download_reprogramming_metadata,
    download_reprogramming_methylation,
    read_reprogramming_methylation,
)

annotation = download_reprogramming_metadata("mouse_in_vivo")
download_reprogramming_methylation("mouse_in_vivo", clock.cpgs, cache / "mouse.csv")
profiles = read_reprogramming_methylation(cache / "mouse.csv")
```

The annotation is fetched rather than pinned, because it is small and it is what changes
when a submitter corrects a label — and a stale copy is worse than none, since a
mislabelled treatment arm is not a failure anyone notices in the arithmetic. It returns
one row per array with genotype, condition, duration of treatment, group, age and sex,
and the matrix column each belongs to, derived from the chip position in the sample
title. All 168 columns match their annotation.

What the in vivo case changes, and what it does not:

- **The projection is unchanged.** Treated-against-control contrasts decompose exactly as
  in culture, with `unit` the animal rather than the donor.
- **There is no fibroblast-to-iPSC reference in a living mouse**, so the named axis is not
  available. The two tools built for exactly this are `control_subspace`, which takes the
  directions the untreated animals themselves move along, and `composition_subspace`,
  which takes cell-type reference profiles where a panel exists for the tissue.
- **Clock coefficients must be supplied, or fitted.** RejuvenateKit ships none, for mouse
  no more than for human: the mammalian clocks' weights belong to their authors. Pass them
  to `LinearClock` the same way, or run the whole thing through
  `rejuvenatekit reprogramming` with a coefficient CSV. Where no published clock covers
  the platform and tissue at all, `fit_clock` fits one from the untreated animals — see
  below, including why the one it fits here cannot carry the study.
- **Induction duration is in months, not days**, and the dose-duration arms here (1, 7 and
  10 months) are what `recommend_induction_window` is for. A window measured in culture
  does not transfer to an animal, and nothing in this package pretends otherwise.

## Fitting a clock, and asking what it can resolve

A borrowed clock is worse than none, because its errors look like biology. For a mouse
tissue on the mammalian array there may be no clock to borrow, so `clock_fitting` fits
one: ridge regression on beta values, with the evaluation doing the real work.

```python
from rejuvenatekit import clock_resolution, fit_clock

fitted = fit_clock(
    profiles,
    ages=dict(zip(reference["column"], reference["age"])),
    groups=dict(zip(reference["column"], reference["animal"])),
    name="kidney ridge clock",
)
print(fitted.cross_validated_error, fitted.naive_error, fitted.beats_the_mean)
```

Three constraints are not optional. Folds are formed over **individuals**, never arrays,
because two arrays from one animal on opposite sides of a split let the clock recognise
the animal rather than its age. The penalty is chosen by an **inner** split of each
training fold, so the reported error includes the cost of choosing it. And only
**reference** samples are passed: a clock that has seen the intervention cannot judge it.
The error that comes back is therefore what the clock would do on an animal it has never
seen, which is the only number worth quoting once its predictions are an experiment's
outcome.

Fitted on the 95 untreated arrays of GSE190665, per tissue, that number looks good:
held-out mean absolute error 0.18 y (kidney) to 0.41 y (lung) against a mean-only 0.58 to
0.71 y, correlation +0.77 to +0.94.

It is almost entirely an artefact of the design.

### The noise floor inside the window that matters

The series holds animals at 0.25 y and animals at 1.75–2.25 y. A clock evaluated across
that whole range is being asked to tell a young mouse from an old one, which the crudest
possible predictor does. An intervention study lives inside the old band alone. So the
question is not the clock's error over its training range but its **resolution inside the
window the experiment occupies** — and that is a signal-to-noise statement, not a fit
statistic.

```python
resolution = clock_resolution(fitted, window=(1.0, 3.0))
print(resolution.acceleration_sd, resolution.chronological_spread)
print(resolution.resolves_the_window)
print(resolution.detectable_effect(units=5))
```

`acceleration_sd` is the spread of held-out age acceleration among the reference animals
in the window. It is the noise floor. `chronological_spread` is how far their true ages
actually spread. When the first exceeds the second the clock cannot order those animals
by age at all, and a per-animal rejuvenation readout from it is not measurement.

Every tissue in this series fails that test:

| Tissue | n | held-out MAE | age-acceleration SD | true age spread | resolves |
| --- | --- | --- | --- | --- | --- |
| Kidney | 13 | 0.154 y | 0.244 y | 0.186 y | no |
| Liver | 11 | 0.233 y | 0.275 y | 0.181 y | no |
| Lung | 13 | 0.411 y | 0.546 y | 0.186 y | no |
| Muscle | 12 | 0.207 y | 0.249 y | 0.181 y | no |
| Skin | 14 | 0.338 y | 0.425 y | 0.180 y | no |
| Spleen | 8 | 0.346 y | 0.395 y | 0.168 y | no |

`detectable_effect` turns the floor into the quantity a study plan needs: the smallest
mean shift a two-sided one-sample test would find from a given number of animals. For
kidney, 0.80 y from 3 animals, 0.41 y from 5, 0.24 y from 10, 0.13 y from 30; for lung,
1.78 / 0.92 / 0.54 / 0.29 y. The arms here supply 2 to 5 matched animals per tissue, and
the effects in question are a few tenths of a year against a ~2.5 y lifespan. The design
is short of the resolution it would need by a factor of two to five, before any question
of whether the biology is there.

### The clock is in every contrast at once

The donor-level interval answers one question: how much would this estimate move if the
treated animals had been different ones? When the clock was fitted rather than published
there is a second question, and it has a different answer — how much would it move if the
*reference* animals had been different ones?

The two errors do not behave alike. Noise on an animal's own profile enters each contrast
independently and averages down as the treated arm grows. Error in the clock does not: the
same weights are applied to every animal, so a clock whose coefficients are tilted tilts
every contrast the same way. The donor interval cannot see it, because it conditions on
the clock. Adding treated animals drives the donor term towards zero while leaving the
clock term exactly where it was.

```python
from rejuvenatekit import (
    clock_calibration_spread,
    combine_calibration_and_donor_error,
    precision_floor_units,
)

spread = clock_calibration_spread(
    profiles,
    ages=reference_ages,
    groups=reference_animals,
    estimate=lambda clock: retained_years_for(clock),  # re-runs the decomposition
    name="kidney ridge clock",
    penalty=fitted.penalty,
)
combined = combine_calibration_and_donor_error(report, spread)
print(combined.interval, combined.calibration_share, combined.limited_by_the_clock)
print(precision_floor_units(combined))
```

Reference animals are resampled whole — several arrays from one animal move together —
and the clock is refitted at the penalty the full fit chose, because what is being
propagated is the reference cohort's sampling error at a fixed estimator. The reference
and treated animals are disjoint, so the two variances add.

On the 7-month arm of GSE190665 the clock is most of the error:

| Tissue | Donor interval | Donor SE | Clock SE | Clock's share | Combined interval |
| --- | --- | ---: | ---: | ---: | --- |
| Kidney | +0.08 (−0.07, +0.23), p 0.21 | 0.054 | 0.124 | 84% | +0.08 (−0.19, +0.35), p 0.55 |
| Muscle | −0.34 (−0.56, −0.12), p 0.013 | 0.080 | 0.109 | 65% | −0.34 (−0.62, −0.06), p 0.018 |
| Skin | −0.23 (−0.55, +0.08), p 0.11 | 0.113 | 0.213 | 78% | −0.23 (−0.72, +0.25), p 0.33 |

Every tissue is limited by the clock rather than by the animals, and `precision_floor_units`
puts the point where more treated animals stop buying precision at 5 (kidney), 13 (muscle)
and 7 (skin) — the published design is already at or past its own floor in two of the
three. The one nominally significant cell survives, at a near-doubled interval.

The design implication is the useful part, and it inverts the usual instinct. In a study
whose clock is fitted in-house, animals added to the **treated** arm are worth
progressively less, and the lever is the **reference** cohort: more reference animals, and
reference animals spread more widely across the age window the study occupies, which is the
same spread `clock_resolution` reads. Budget accordingly, and quote the combined interval.

### The same narrowness shrinks the estimate itself

The resolution check asks whether the clock can tell two old animals apart. There is a
second consequence of a narrow reference cohort, and it is a bias rather than a variance:
the clock's coefficients are shrunk, by the ridge penalty and by the poor conditioning of
the age direction, so **a year of real biological change registers as less than a year of
clock change**. Every estimate read off that clock is pulled towards zero, and nothing in
the usual diagnostics shows it — the correlation with chronological age can be excellent
while the slope is a third.

The shrinkage is measurable. `clock_resolution` reports `slope`, the regression of
held-out predicted age on true age among the reference individuals in the window, which is
the attenuation factor directly. `correct_for_attenuation` divides it out and propagates
the slope's own error through the ratio.

```python
resolution = clock_resolution(fitted, window=(1.0, 3.0))
correction = correct_for_attenuation(
    combined.retained_years,
    combined.combined_standard_error,
    resolution,
    clock=fitted.clock.name,
)
print(correction.slope, correction.corrected, correction.trustworthy)
```

On synthetic cohorts with a known −0.60 y effect, holding the treated arm at eight animals
and varying only the reference cohort (`examples/attenuation_correction.py`):

| Reference n | Reference spread | Slope | Observed | Corrected | Error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.25 y | 0.069 | −0.111 y | −1.598 y | 166% |
| 8 | 1.00 y | 0.709 | −0.495 y | −0.698 y | 16% |
| 14 | 0.50 y | 0.576 | −0.381 y | −0.662 y | 10% |
| 14 | 1.00 y | 0.846 | −0.513 y | −0.606 y | 1% |
| 24 | 2.00 y | 0.973 | −0.616 y | −0.634 y | 6% |
| 40 | 0.25 y | 0.496 | −0.310 y | −0.625 y | 4% |
| 40 | 1.00 y | 0.936 | −0.562 y | −0.600 y | 0% |

The same eight treated animals, carrying the same effect, read −0.11 y against a clustered
reference cohort and −0.62 y against a spread one. That is not a treatment effect varying;
it is the measuring instrument's gain. Above a slope of 0.8 the correction recovers the
truth to within 8%, and above 0.6 to within 21%. Below about 0.5 it over-corrects — by 166%
at a slope of 0.07 — because dividing by a small, noisy slope is unstable, so the function
refuses there unless told otherwise. A clock needing more than a factor of two of correction
should be refitted, not patched.

The slope has one catch, found by checking the correction against known age shifts in
real data (below). `clock_resolution` measures it from *cross-validated* predictions,
which come from the fold clocks — each fitted on a fraction of the reference cohort, and so
more shrunk than the clock a study actually uses. It is a **lower bound** on the real gain,
and dividing by it over-corrects. Where a study can spare reference individuals the clock
never trains on, `clock_gain` measures the gain of the clock in hand, which is the quantity
wanted; where it cannot, the observed estimate and the over-corrected one bracket the truth,
and `AttenuationCorrection.bracket` returns that pair.

Read against GSE190665 the slopes settle the question:

| Tissue | Kidney | Liver | Lung | Muscle | Skin | Spleen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Slope in the window | +0.19 | −0.16 | +0.70 | +0.70 | −0.23 | −0.57 |
| Standard error | 0.31 | 0.33 | 0.88 | 0.43 | 0.58 | 0.72 |

Every standard error exceeds its estimate, and three slopes are **negative** — inside the
old band those clocks run backwards. The correction refuses in all six tissues, which is
the resolution check's verdict reached independently, from the bias side rather than the
variance side.

### What the decomposition says anyway, and why not to believe it

Run it regardless, each treated animal against the untreated 4F animals of the same
tissue within a 0.25 y age window, projecting onto a tissue-identity `composition_subspace`:

| Tissue | 1 month | 7 months | 10 months | WT+Dox control |
| --- | --- | --- | --- | --- |
| Kidney | −0.31 y (p 0.046) | +0.08 y (p 0.21) | +0.10 y (p 0.025) | −0.15 y (p 0.43) |
| Liver | — | −0.21 y (p 0.052) | +0.12 y (p 0.088) | −0.11 y (p 0.11) |
| Lung | −0.35 y (p 0.095) | −0.13 y (p 0.32) | +0.12 y (p 0.22) | +0.09 y (p 0.43) |
| Muscle | — | −0.34 y (p 0.013) | −0.02 y (p 0.39) | +0.00 y (p 0.99) |
| Skin | −0.20 y (p 0.46) | −0.23 y (p 0.11) | −0.47 y (p 0.031) | −0.05 y (p 0.077) |

Three cells clear p < 0.05, and they disagree: kidney reads rejuvenation at one month and
ageing at ten, muscle the reverse. The signs do not order by duration in any tissue, the
wild-type-plus-doxycycline arm wanders over the same range as the treated arms, and every
estimate sits below the detectable effect the resolution check already reported. This is
what a noise floor looks like when it is mistaken for a result: with five tissues times
three durations there are fifteen chances for a 5% test to fire, and roughly one did per
expectation. **RejuvenateKit therefore publishes no in vivo rejuvenation estimate from
this series.** The point of the resolution check is to reach that conclusion before the
decomposition, not after it.

Two further traps this dataset illustrates, both of which produce confident numbers:

- **Contrast against the wrong control.** Comparing each treated animal to the mean of
  *all* untreated arrays — the obvious thing — gives +0.14 y in skin to +0.43 y in kidney,
  with p = 0.000. That pool contains the 0.25 y animals. The contrast is reading
  chronological age, not treatment. Age-matching is not a refinement here; without it the
  analysis measures the sampling frame.
- **A clock fitted across two timepoints.** Correlation +0.94 against chronological age
  means the clock found the gap between 0.25 y and 2 y, in a design where nothing sits in
  between. Report `clock_resolution` next to `cross_validated_error`, always, and read the
  window the study is in.

## In vivo: the confounder is composition

In culture the confounder is the cell becoming something else. In tissue it is the
*sample* becoming something else. An intervention that shifts the proportions of cell
types in a biopsy — immune infiltration, a change in the ratio of parenchyma to stroma —
moves every clock, with no cell having aged or rejuvenated by a day. This is the standing
objection to in vivo epigenetic rejuvenation claims, and it is the same projection with
different directions.

Under a linear mixture model a profile is \(b = \sum_k p_k m_k\) over cell-type mean
profiles with proportions summing to one. Hold one type as the baseline and the
differences \(m_k - m_{\text{baseline}}\) span every movement a composition change can
produce. The subspace coordinates are then no longer abstract: they *are* the estimated
proportion changes, one per non-baseline type, with the baseline's change equal to minus
their sum. `composition_subspace` builds them from reference profiles and
`proportion_changes` reports them in those units, so they can be checked against biology
rather than taken on trust.

Two checks on purified blood cell types (GSE35069), which also hold whole blood and PBMC
from the same six donors:

**Against haematology.** Whole blood differs from PBMC essentially by granulocytes. The
estimated granulocyte proportion change from PBMC to whole blood is **+0.437 (SD 0.109)**
against a true +0.55 to +0.70. Right sign, right order, under-estimated — the clock's 353
CpGs were never chosen to separate cell types, and on them the types are collinear
(correlation condition number 86.3).

**Against exact ground truth.** Synthetic mixtures of the same sorted profiles with known
proportions recover the changes to **mean |error| 0.027, worst 0.088**, and a pure
composition shift leaves −0.0 years within-cell. Adding a simulated within-cell effect of
−5.0 years on top of a 35-point granulocyte shift returns retained **−5.0 years (−6.1,
−3.9)** with +0.5 years attributed to composition: the two are separated, not traded off.

The practical rules this implies:

- Report the composition-attributable share next to any in vivo clock change. A tissue
  clock reversal with no composition analysis is uninterpretable, and the arithmetic is
  cheap once reference profiles exist.
- Read the condition number before the per-type coordinates. On clock CpGs the *total*
  composition attribution is well determined while the split between, say, CD4 and CD8 is
  not. Use a deconvolution-specific CpG panel if the per-type numbers matter.
- This is a diagnostic, not a replacement for deconvolution. It answers "how much of this
  clock change could composition explain?", not "what is the composition?".

The algebra is species-agnostic — the directions are whatever reference profiles exist —
so the same call applies to mouse tissue given sorted or single-cell reference profiles
on the same platform. That is the form the question takes for in vivo OSK: of the clock
change in this kidney or skin, how much is the tissue changing composition?

`examples/composition_attributable_clock_change.py` reproduces both checks from GEO.

## External validation: does the axis transfer?

Everything above is one dataset. The question that decides whether any of it is usable
elsewhere is whether a dedifferentiation axis measured in one lab describes another's
cells, since measuring your own costs reference arrays. Ohnuki et al. 2014 (GSE54848) is
an independent test: a different lab, a different decade, retroviral rather than Sendai
OSKM, and a full day 0 to 28 time course ending in established iPSC clones. The two series
share only the 450k platform and 334 of the clock's CpGs.

| Axis | Length | \(\cos(w, u)\) | Complete reprogramming (linear) |
|---|---:|---:|---:|
| Ohnuki 2014, fibroblast → iPSC | 3.936 | −0.152 | −4.815 |
| Gill 2022, fibroblast → iPSC | 4.094 | −0.162 | −5.388 |

The two axes agree to **cosine +0.878**, and the clock's exposure to them differs by 12%.
Two practical conclusions follow. The clock-exposure diagnostic is close to a property of
the clock rather than of the dataset, so it can be quoted once per clock. The axis itself
is similar but not interchangeable, and `axis_agreement` says exactly what substituting
one for the other costs: for a contrast moving purely along the native axis, a substitute
reports progress scaled by \(\cos(u, v)\,|u| / |v|\), here **0.837**.

That prediction is testable on the time course, decomposed against its own axis and
against the borrowed one:

| Day | Total | Native \(s\) | Native retained | Borrowed \(s\) | Borrowed retained |
|---:|---:|---:|---:|---:|---:|
| 3 | +4.9 y | 0.024 | +7.3 y | 0.002 | +5.2 y |
| 7 | −6.1 y | 0.050 | −1.0 y | 0.038 | −1.8 y |
| 11 | −21.4 y | 0.120 | −9.2 y | 0.092 | −10.9 y |
| 15 | −40.9 y | 0.292 | −11.3 y | 0.240 | −13.7 y |
| 20 | −52.1 y | 0.852 | −0.6 y | 0.701 | −1.2 y |
| 28 | −52.4 y | 0.934 | −0.4 y | 0.791 | −0.7 y |

The observed ratio of borrowed to native progress is 0.82–0.85 at every day past the
first, against the 0.837 predicted from the cosine and the lengths alone. The
attenuation is not a vague caution; it is a number you can compute before running
anything.

What it costs the *answer* is a second calculation, and the two factors partly cancel.
A borrowed axis shrinks the estimated progress by 0.837 but, being more exposed to the
clock, credits 1.119 times as much clock change to each unit of it, so the attributable
term is rescaled by **0.937**, not 0.837. `borrowed_axis_bias` returns that factor and
inverts it. Whatever the attribution loses the retained term gains, so a factor below one
means the retained rejuvenation is overstated — here by about 6%, or 0.2 to 0.4 years at
the operating points in the table above.

| Day | Native attributable (linear) | Borrowed | Ratio |
|---:|---:|---:|---:|
| 3 | −0.116 | −0.013 | 0.110 |
| 7 | −0.241 | −0.203 | 0.841 |
| 11 | −0.577 | −0.498 | 0.862 |
| 15 | −1.406 | −1.293 | 0.920 |
| 20 | −4.103 | −3.778 | 0.921 |
| 28 | −4.499 | −4.264 | 0.948 |

The prediction is exact for a contrast moving purely along the axis, and the table shows
where it stops applying: a borrowed axis also reads the contrast's *off-axis* part as
progress of its own,

$$ s_v = \frac{s\,u^\top v + v^\top d_\perp}{v^\top v}, $$

and at day 3 that leakage is the whole story, which is why the ratio collapses to 0.11.
That is not a failure mode worth fearing — a contrast with almost no axis movement has
almost nothing to attribute — but it is the reason the factor is documented as holding
for axis-dominated contrasts rather than universally.

Three things replicate independently of Gill et al.:

1. **Complete reprogramming leaves nothing retained.** By day 20–28 the clock has fallen
   52 years and 99% of it is axis-attributable. An experiment reading that as 52 years of
   rejuvenation is reading dedifferentiation, in a second dataset, with a different vector.
2. **The retained component appears mid-transition and then disappears.** Days 11 and 15
   carry −9 to −11 retained years at axis progress 0.12 and 0.29, and by day 20 it is
   gone. That is the shape the partial-reprogramming field asserts, measured rather than
   assumed.
3. **Early induction raises the clock.** Day 3 reads +4.9 years, +7.3 of them retained.
   Any window search that assumes monotonic decline will mis-time its first sample.

The window closes earlier here than in Gill's continuous arm: axis progress passes a 10%
ceiling between day 7 and day 11, against between day 11 and day 15 for Sendai. Window
timing is protocol-specific, and — importantly — a borrowed axis under-reports progress,
so it makes the window look safer than it is. Use a borrowed axis for the retained
estimate if you must; measure your own before trusting a duration.

A caveat on the data: GEO holds raw signal intensities for GSE54848, so these betas are
unnormalised (`methylated / (methylated + unmethylated + 100)`). They are comparable
within the series, which is what the decomposition needs, but the absolute ages are not
directly comparable with the normalised Gill matrices.

`examples/reprogramming_axis_transfer.py` reproduces this table from GEO.

### Confounders nobody measured: the controls already know

Every projection so far needs a reference transition. That is the method's sharpest
limit, because the confounder most likely to matter is the one nobody thought to sample.
The controls, though, already contain the answer: any direction untreated cells move along
during the experiment is by construction not something the treatment did, and the clock can
be projected orthogonal to the span of that movement without anyone naming it first. This is
interference cancellation with the interference subspace estimated from signal-free
snapshots instead of from a template.

`control_subspace` centers the control matrix within donor (so donor identity is removed
rather than mistaken for a culture effect), decomposes it, and keeps the components that
clear a noise floor. Order selection is the whole difficulty, since the leading components
of a pure-noise matrix are not small, so the floor is drawn rather than assumed: matrices of
the same shape built from the per-CpG replicate variances, centered the same way, give a null
distribution per component, and components are kept while they exceed its 95th percentile.

On the 21 transient-series controls (18 degrees of freedom after within-donor centering) one
component clears the floor:

| Component | Mean square movement | Null 95th percentile | |
|---:|---:|---:|---|
| 1 | 0.0452 | 0.0363 | kept |
| 2 | 0.0317 | 0.0319 | dropped |
| 3 | 0.0287 | 0.0286 | dropped |
| 4 | 0.0252 | 0.0266 | dropped |

That component has cosine −0.295 with the independently measured pluripotency axis, so the
controls do drift partly along the axis the reference samples define — found without being
told it exists.

**And here the method catches itself.** Projecting that component out of the transient
contrasts gives retained −11.1 years (−18.3, −3.8), p = 0.022: an apparently decisive
strengthening of the original claim. It is an artifact. The component was estimated from the
same control samples that appear in the contrasts, so it was partly fitted to the very
control deviations it then removes. `decompose_contrasts_held_out_controls` refits the
subspace without each contrast's own control:

| Projection | Total | Identity-attributable | Retained (95% CI) | p |
|---|---:|---:|---:|---:|
| Pluripotency axis | −9.7 y | −1.1 y | −8.6 (−19.6, +2.5) | 0.079 |
| Control subspace, in sample | −9.7 y | +1.4 y | −11.1 (−18.3, −3.8) | **0.022** |
| Control subspace, control held out | −9.7 y | +0.0 y | −9.7 (−23.0, +3.5) | 0.087 |

The held-out estimate is the one to report, and it says two things. The retained effect is
not explained by any direction the controls themselves move along — the strongest form of
the claim available, since it needed no reference transition. And fitting nuisance components
on all samples, which is ordinary practice, manufactured a p-value of 0.022 out of a result
that is not significant. The gap between the two rows is the diagnostic; report both.

The retained rank varied between 1 and 3 across the held-out folds, which is a further
caution: with 18 degrees of freedom the order selection itself is unstable, and a programme
with more control arrays would get a firmer answer than this dataset allows.

### Any clock, not just linear ones

The algebra above needs a weight vector. Neural clocks (AltumAge and the like) and clocks
wrapped behind a `predict` call do not have one, and they are the clocks a programme is
most likely to adopt next. `decompose_contrast_counterfactual` answers the same question
without the algebra: it builds the counterfactual profile the control cell would have had
if it had moved along the identity directions by the contrast's own coordinates,

$$ b_k = b_{\text{control}} + \sum_{j \le k} a_j u_j, $$

and reads the clock on each of them. The difference between consecutive counterfactual ages
is that direction's attribution; whatever the clock still reads between the last
counterfactual and the treated profile is retained. Any callable that maps a CpG-by-sample
frame to ages works, through `CallableClock`.

For a linear clock the two routes are the same calculation, and that is the test: across the
13 MPTR contrasts the retained years agree to 7.1 × 10⁻¹⁴ years with clipping disabled. With
clipping on they differ by up to 0.6 years, because 25 counterfactual beta values fall outside
\([0, 1]\). Clipping is the default and the more defensible choice — a methylation fraction
above 1 is not a state any cell can occupy, and a nonlinear clock evaluated there is
extrapolating — but the discrepancy is reported as `clipped_values` rather than hidden.

As a demonstration that the machinery is not quietly assuming linearity, putting the
multi-tissue clock's linear predictor through a logistic squash
(\(60/(1 + e^{-2L})\)) gives total −3.73 y, identity-attributable −0.41 y, retained
−3.32 y (−9.65, +3.02) on the transient arm: compressed in magnitude, same partition.

### How much of the scatter is the array?

Retained rejuvenation is read off \(w_\perp = w - U G^{-1} U^\top w\), the part of the clock
orthogonal to the identity subspace. Its technical variance follows from the per-CpG
replicate variances already estimated for the noise correction:

$$ \operatorname{Var}_{\text{tech}}\left(w_\perp^\top d\right) = \frac{2}{r} \sum_j w_{\perp,j}^2 \sigma_j^2, $$

the factor 2 for the two profiles in a contrast and \(r\) for arrays averaged per profile.
`retained_noise_budget` compares that floor against the observed donor-mean scatter and
splits the difference into a biological term.

| Arrays per profile | Observed donor-mean SD | Technical | Biological | Technical share of variance |
|---:|---:|---:|---:|---:|
| 1 | 4.8 y | 3.3 y | 3.5 y | 47% |
| 2 | 4.8 y | 2.3 y | 4.2 y | 24% |
| 4 | 4.8 y | 1.7 y | 4.5 y | 12% |

Nearly half the variance between donors in the MPTR arm is the array, not the donor. That
changes what the next experiment should buy: at one array per profile no number of donors is
cheap, whereas duplicate arrays cut the technical SD by 30% for a fraction of the cost of a
fourth donor. `replicate_arrays_for_target` returns `None` here, which is a real answer and
not a missing one: with three donors the biological scatter alone already exceeds what the
design can resolve at a 10-year target, so arrays cannot rescue it and donors are the only
remaining lever.

## Does the split itself recover a known answer?

The section above validates the clock chain. It says nothing about the split, because the
series it uses contains no reprogramming. And in a real reprogramming experiment nobody
knows the true division between dedifferentiation and retained rejuvenation, so there is
nothing to check against. `examples/known_split_recovery.py` builds cases where there is:
real profiles, the real Horvath clock, a real measured axis, and an answer known by
construction.

### The endpoints are known by definition

In a time course the established iPSC clones are fully reprogrammed, so axis progress must
read one for them and zero for a day-0 replicate. Measuring that on the samples the axis
was built from would be circular, so the axis is built from one clone (p1) and tested on
the others.

| Sample | What it is | True progress | Estimated | Retained |
| --- | --- | ---: | ---: | ---: |
| p2_1 | held-out iPSC clone | 1.00 | 1.031 | +0.1 y |
| p2_2 | held-out iPSC clone | 1.00 | 1.035 | +0.1 y |
| p3_1 | held-out iPSC clone | 1.00 | 1.038 | +0.1 y |
| p3_3 | held-out iPSC clone | 1.00 | 0.969 | −0.1 y |
| 201B7 | established reference iPSC line | 1.00 | 1.077 | +0.3 y |
| Day0_1 | a day-0 replicate | 0.00 | 0.007 | +0.5 y |
| Day0_3 | a day-0 replicate | 0.00 | −0.004 | −1.8 y |
| H9_1 | ES cells, never a fibroblast | — | 0.994 | +0.5 y |

Progress is calibrated at both ends within 8% on cells the axis never saw, and the retained
term is within a third of a year at the reprogrammed end, which is what it must be: a fully
reprogrammed cell's clock change is entirely axis-attributable. H9 reading 0.994 is a
useful aside — the axis endpoint describes pluripotency, not the route taken to it. The
day-0 retained figures are the floor this makes: −1.8 y between two replicates of the same
starting population is noise, and no in vitro contrast smaller than that means anything.

### Axis error manufactures retained rejuvenation

Real control fibroblasts are moved a known fraction along the axis measured from every
reference array, then decomposed against an axis measured from a disjoint half. The true
retained effect is exactly zero in every row, so anything that appears is manufactured.

| Planted progress | Estimated | Retained | Retained, noise-corrected |
| ---: | ---: | ---: | ---: |
| 0.05 | 0.049 | −0.25 y | −0.04 y |
| 0.15 | 0.147 | −0.75 y | −0.11 y |
| 0.40 | 0.392 | −1.80 y | −0.26 y |

The two axes agree at cos = +0.9927. That 0.7% disagreement is enough to invent 1.8 years
of retained rejuvenation at s = 0.40, and the invention grows in proportion to progress —
exactly where a successful experiment lives. **This is the method's largest single
vulnerability**, and the reason the errors-in-variables correction is not optional: with
nine real replicate pairs it removes seven eighths of the artefact. Read against Gill's
continuous arm, where s = 0.164, the same geometry accounts for under a year of the −5.2 y
retained — but a study at s = 0.5 with no replicates should not report a retained figure
at all.

### An unmeasured confounder is not simply reported as retained

The claim made earlier in this page, and in every version of the CLI caveat before this
check, was that a confounder nobody measured still shows up as retained. That is only true
for a confounder orthogonal to the directions that *were* measured.

A culture-duration direction taken from the study's own controls (13 against 15 days) sits
at cos = −0.200 with the pluripotency axis. Planted on top of s = 0.15 and withheld from
the subspace, it is worth +2.10 y on its own, and **45% of it reaches the retained term**.
The other 55% is absorbed by the axis, which moves the identity term from −16.97 y to
−15.81 y. So an unmeasured confounder biases *both* halves, and the retained term
understates it. Told about the direction, the subspace removes it exactly: retained returns
to 0.00 y.

That split is not a surprise once stated, and it is computable before any experiment runs:

```python
from rejuvenatekit.reprogramming import confounder_sensitivity

sensitivity = confounder_sensitivity(
    clock, subspace, candidate_direction, reference_profile=a_control
)
sensitivity.retained_share  # 0.447
sensitivity.retained_years_per_unit  # +0.94 y
```

Predicted retained share 0.447 against an observed 0.448; predicted +0.94 y against an
observed +0.94 y. Nothing about the treated samples enters, so it answers the reviewer's
question — what could an unmeasured confounder do to this number? — with a figure rather
than a disclaimer. A direction worth ten years that is two thirds absorbed still puts three
years into the headline.

## Does any of this find a real effect?

Everything downstream of a clock was checked against public reprogramming series. The clock
machinery above was checked on synthetic profiles and on a series where it *refuses* to
report anything. That leaves the question it exists to answer untested: when a real effect
of known size is present in real data, does this chain report it, and report it correctly?

Chronological age supplies the known effect at no cost in assumptions. In Hannum et al.
2013 (GSE40279, pinned as the `age_reference` arm: 656 whole-blood arrays, ages 19 to 101,
nine plates, four collection sites) a 60-year-old contrasted against a 70-year-old differs
by exactly ten years. Nothing is planted — array noise, batch structure, probe correlations
and between-person variation are the real thing — and the answer is on the sample sheet.

`examples/age_shift_positive_control.py` runs the chain as a study would. The clock is
fitted on a disjoint part of the cohort with **folds over whole plates**, so it has seen
neither the contrast samples nor their batch; a quarter of the reference cohort is held
back purely to measure the clock's gain. Treated and control are matched on plate and sex,
so batch and sex cancel in the contrast rather than being adjusted for. Blood composition —
the confounder of every whole-blood clock reading — is projected out through a composition
subspace from the GSE35069 cell-type reference. The donor interval is widened by the clock's
calibration spread, and the attenuation is divided out. A shift of zero is the negative
control.

The clock: held-out MAE 7.91 y against a mean-only 11.82 y, r = +0.720, folds over plates;
inside 45–85 y an age-acceleration SD of 8.64 y against a chronological spread of 10.73 y,
so it resolves the window. Cross-validated slope +0.545; measured gain of the clock in hand,
on 70 untouched individuals, +0.608.

| True shift | Pairs | Observed | By CV slope | By measured gain | Error | Bracket |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| +0.1 y | 77 | −0.60 y | −1.09 y | −0.98 y | 1.03 y | −1.09 to −0.60 |
| −5.1 y | 82 | −3.93 y | −7.20 y | −6.47 y | 1.38 y | −7.20 to −3.93 |
| −9.9 y | 57 | −5.77 y | −10.58 y | **−9.50 y** | **0.45 y** | −10.58 to −5.77 |

Three things to take from it.

**The attenuation is real and large on real data.** The observed column — what a study
would publish — understates the known shift by 23% at ten years and 42% at five. No fit
statistic shows this: the same clock correlates with chronological age at +0.72 and passes
the resolution check.

**Correcting by the gain of the clock in hand recovers the shift**, to 0.45 y at ten years.
Correcting by the cross-validated slope over-corrects, which is how the fold-clock caveat
above was found rather than assumed.

**The bracket covers the truth** at both non-zero shifts. Where no individuals can be
spared to measure the gain, reporting the observed and over-corrected estimates as a
bracket is the honest alternative to a point estimate. It says nothing useful near zero,
where both ends are small — which is also where the negative control correctly lands.

What this does *not* establish: that the decomposition separates rejuvenation from
dedifferentiation correctly in a reprogramming experiment. There is no reprogramming here,
so the identity term is doing nothing but projecting out composition. The axis machinery was
validated separately against Gill and Ohnuki. What is established is that the clock chain —
fitting, resolution, calibration, attenuation — carries a real effect of known size through
real array data to within half a year at ten.

## One command, your own data

The decomposition is only useful if a programme can run it on its own experiment without
writing Python, so it is also a command. It takes a methylation matrix, a sample sheet and
one or more clock coefficient files, and writes a Markdown report: clock exposure, the
split with donor-level intervals, axis progress by duration and the induction window, the
assay-noise budget, and the units a target effect needs.

```bash
rejuvenatekit reprogramming \
  --methylation betas.csv \
  --samples samples.csv \
  --clock "Horvath multi-tissue=Horvath1.csv:0.696:horvath_anti_log" \
  --title "pilot, OSK 4 days" \
  --output report.md
```

The sample sheet needs `sample` and `role`; `unit`, `pair`, `duration` and
`replicate_group` are used where present. Roles are semicolon-separated because one sample
usually has several: a negative control is both the control of its contrast and one half of
a technical replicate pair.

| sample | role | unit | pair | duration | replicate_group |
|---|---|---|---|---|---|
| O1_fibroblast | `axis_origin` | | | | |
| iPSC_line_1 | `axis_target` | | | | |
| O1_control_13d_exp1 | `control;replicate` | O1 | 13_1 | | O1_13 |
| O1_control_13d_exp2 | `control;replicate` | O1 | 13_2 | | O1_13 |
| O1_treated_13d_exp1 | `treated` | O1 | 13_1 | 13 | |
| O1_treated_13d_exp2 | `treated` | O1 | 13_2 | 13 | |

### No clock for your platform either

Where no published clock covers the platform and tissue, `--fit-clock` fits one on the
sheet's `reference` rows and reports what it can carry before using it. Reference rows need
an `age`, and an `individual` where several arrays come from one animal, so that folds are
formed over animals.

```bash
rejuvenatekit reprogramming \
  --methylation betas.csv \
  --samples samples.csv \
  --fit-clock --fit-clock-name "kidney ridge clock" \
  --window 1.5 2.5 \
  --output report.md
```

| sample | role | unit | age | individual |
|---|---|---|---|---|
| untreated_04 | `reference` | | 1.75 | mouse04 |
| untreated_05 | `reference` | | 2.10 | mouse05 |

The report then opens with a *Fitted clock* section carrying the held-out error over the
training range, the same inside `--window`, the age-acceleration spread against the
chronological spread, the held-out slope, and the smallest detectable shift at 3, 5, 10 and
30 units. It states in words whether the clock orders the reference individuals in the
window by age, and whether the estimates below it are on the scale of years or attenuated
towards zero by a factor it names — the two things a reader of a reprogramming result needs
and never gets. `--window` defaults to the reference ages' full range; give the band the
study actually sits in.

Treated samples are matched to controls by `unit` and `pair`; contrasts are averaged within
`unit` before inference, so `unit` is the donor, animal or cell line that the confidence
interval is about. A replicate group with an odd sample out is skipped and the report says
how many were, rather than failing. The report records the matrix's SHA-256 and the package
version, so a number in a slide deck can be traced back to the file it came from.

Run on Gill et al.'s transient arm it reproduces the table above exactly: total −9.7 y,
axis progress +0.010, −1.1 y attributable, **−8.6 y retained (−19.6, +2.5), p = 0.079**,
12% of the drop attributable to the axis.

## The verdict on a real OSK result, and what would settle it

Every section above builds or validates an instrument. This one points all of them at the
result the field argues about: Gill et al.'s transient reprogramming of human dermal
fibroblasts, where a large methylation-age drop was reported. The design is fully crossed —
donor × culture duration × experiment — so each reprogrammed sample is contrasted against
**its own donor's control, at the same duration, in the same experiment**. Donor, culture
duration and batch cancel inside the contrast instead of being adjusted for.

Three comparators are carried, two of which this package had never used:

| Arm | n | Total | Axis progress | Attributable | Retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| transiently reprogrammed | 13 | −10.43 y | 0.001 | −0.16 y | **−10.27 y** |
| went through it, failed to reprogram | 21 | −3.12 y | 0.002 | −0.19 y | −2.93 y |
| control against control, across runs | 9 | — | 0.025 | — | −0.06 y |

**What it supports.** Axis progress of 0.001 means the pluripotency axis explains
essentially none of the drop. Transient reprogramming, withdrawn before commitment, moves
the clock without moving the cell toward the pluripotent state — Gill's central claim,
here with duration and batch cancelling inside every contrast rather than modelled. The
errors-in-variables correction changes it by 0.01 y, so this is not an axis-length artefact;
and at a progress of 0.001 the artefact measured earlier on this very series is negligible.
A 13-to-17-day failure of duration matching would be worth +1.55 y, and the contrast is
matched on duration.

**What it does not support.** A published figure.

- Donor is the unit a claim generalises over, and there are three: O1 −4.04, O2 −8.19,
  O3 −13.23. Clustered properly that is **−8.49 y, 95% CI (−19.93, +2.95), p = 0.086**.
  The interval crosses zero.
- Cells that went through the whole protocol and *failed* to reprogram carry −2.93 y, a
  third of the effect. Reprogrammed against failed is −7.34 y at **p = 0.13**. The untreated
  control is the wrong comparator: it charges the protocol's effects to reprogramming.
- Two replicate controls of the same population differ with an SD of 5.54 y. That is the
  floor any per-sample claim sits on.

**What would settle it**, which is the output a lab can act on:

| Question | Donors needed |
| --- | ---: |
| is the retained effect non-zero? (80% power, observed effect and donor spread) | **5** |
| the same at 90% power | 6 |
| does reprogramming beat failing to reprogram? (80% power, donor spread) | 8 per arm |
| the same at the per-sample spread | 14 per arm |

Gill used three donors. Two more would have carried the first question, which is a cheap
and specific recommendation. The second question is the harder one, and it is the one that
decides whether the mechanism is reprogramming or the protocol — nobody has run it.

### Reprogramming, or the protocol? The test nobody runs

Comparing the reprogrammed mean against the failed mean throws the design away, and it
cannot separate the intervention from its delivery: transfection, selection and culture
stress land in the treated arm too. Induction **duration** can separate them, because the
protocol's burden is roughly constant across durations while reprogramming accumulates. If
the effect is reprogramming, retained years grow with duration where reprogramming
succeeded and not where it failed — an arm-by-duration interaction. If it is the protocol,
both arms carry the same flat offset.

`dose_response` asks that question with donor absorbed as a fixed effect, so the slope comes
from within-donor variation across durations rather than from three donor means:

```python
from rejuvenatekit.reprogramming import dose_response

response = dose_response(
    contrasts,
    durations=days_by_unit,
    donors=donor_by_unit,
    arms=arm_by_unit,
    treated_arm="reprogrammed",
)
response.treated_slope, response.interaction_p_value, response.shows_a_dose_response
```

On Gill's data, 34 contrasts and 28 residual degrees of freedom:

| Term | Estimate | SE | p |
| --- | ---: | ---: | ---: |
| reprogrammed arm, per day | +1.353 y | 1.189 | 0.265 |
| failed arm, per day | −0.578 y | 1.055 | — |
| interaction | +1.931 y | 1.590 | 0.235 |
| offset, reprogrammed vs failed | −6.28 y | 4.08 | 0.135 |

**Nothing is resolved, and the slope in the reprogrammed arm points the wrong way.** So the
effect cannot be attributed to reprogramming rather than to the protocol by *any* analysis
of this series — not merely by an under-powered comparison of means. The flat-offset
pattern, a shift with no gradient, is the signature of the delivery rather than the
intervention; it is not evidence *for* that reading either, because nothing here is
resolved.

`samples_per_cell` then answers the design question a null result raises — was the
experiment ever capable of seeing a dose-response?

| Slope to resolve | Samples per donor per duration | Arrays per donor |
| ---: | ---: | ---: |
| 1.0 y/day | 38 | 152 |
| 0.5 y/day | 148 | 592 |

Gill ran two to four samples per duration across all three donors combined, so the answer
is no, by a factor of about forty. That raises the obvious question of what *would* work,
and the answer is not what it first appears.

### Where the spread comes from, and the replication trap

A residual spread decides a budget only once it is broken apart. A technical component —
the clock reading the same material twice and disagreeing — shrinks as 1/√r when r arrays
are averaged. A biological component, real well-to-well and donor-to-donor variation in the
response, does not. The study's own replicate pairs separate them: in a pair sharing donor,
arm and duration, everything biological is held fixed, so the disagreement is clock noise
and nothing else.

```python
components = retained_variance_components(
    contrasts, replicate_pairs=pairs, total_sd=response.residual_sd
)
components.technical_sd, components.biological_sd, components.technical_share
```

On Gill's 13 replicate pairs: **technical 12.96 y, biological 0.00 y.** The technical
estimate slightly exceeds the whole residual spread, so within sampling error *all* of it is
the clock and the biological component is indistinguishable from zero. Single-array
retained-year readings in this experiment carry essentially no reproducible signal about the
individual well.

That looks like the case for replication. It is not, and this is the trap:

| Replicates averaged | Effective SD | **Arrays per donor** |
| ---: | ---: | ---: |
| 1 | 12.96 y | **200** |
| 2 | 9.16 y | 208 |
| 4 | 6.48 y | 208 |
| 8 | 4.58 y | 224 |
| 16 | 3.24 y | 256 |

Averaging r arrays divides the spread by √r and **costs exactly r arrays**. The gain and the
price cancel, so the budget is flat, then rises as the duration regression loses degrees of
freedom. Replication is a net loss even when the spread is 100% technical, which is the best
case it can ever have. `arrays_per_donor` counts arrays rather than samples precisely so
that this is visible; a planner that counts samples recommends replication and is wrong.

Per-array clock precision is the only lever, and it is quadratic:

| Clock precision | Effective SD | Arrays per donor |
| --- | ---: | ---: |
| as fitted | 12.96 y | 200 |
| 2× | 6.48 y | **52** |
| 3× | 4.32 y | 28 |
| 4× | 3.24 y | 16 |

**Halving the clock's per-array noise quarters the experiment.** No amount of replication or
cohort growth is worth anything comparable. For a study that wants to establish mechanism
rather than existence, the budget goes into a clock resolved for the window in hand —
`fit_clock` and `clock_resolution` — and not into more animals, donors or wells. That is a
conclusion from the measurement model, and it is the opposite of how these experiments are
usually scaled.

`examples/transient_reprogramming_verdict.py` produces this table from GEO.

## The same grid, with a real instrument

The grid above fits a clock per tissue on the experiment's own controls. That was the wrong
instrument, and the consequences were worse than imprecision.

The Mammalian Methylation Consortium published 15,043 arrays on the **same platform** through
the **same normalisation**, of which **1,621 are mouse samples** in these six tissues spanning
the whole lifespan. Fitting on those is what this package's clock machinery is for.

| Tissue | Reference n | Held-out MAE | Slope | Resolves window |
| --- | ---: | ---: | ---: | --- |
| liver | 1119 | **0.113 y** | **+0.790** | yes |
| muscle | 228 | 0.164 y | +0.652 | yes |
| kidney | 123 | 0.219 y | +0.678 | no |
| skin | 49 | 0.246 y | +0.445 | no |
| spleen | 80 | 0.365 y | −0.307 | no (still backwards) |
| lung | 22 | — | — | reference too small to fit |

**The liver clock goes from −0.766 to +0.790.** It read backwards before; it now has a
held-out error of 0.113 years against a two-year lifespan, from 1,119 arrays across 145 chips
and ages 0.02–2.78 y (cross-validated r = 0.978). The backwards reading was a fitting
artifact, not a property of liver methylation.

| Tissue | Comparator | Observed | p | Holm | Slope | MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kidney | dox, no transgene | **+0.276 y** | 0.054 | 0.435 | 0.678 | 0.219 |
| Skin | transgene, no dox | −0.219 y | 0.093 | 0.650 | 0.445 | 0.246 |
| Liver | dox, no transgene | **+0.205 y** | 0.111 | 0.664 | 0.790 | 0.113 |
| Liver | transgene, no dox | −0.154 y | 0.190 | 0.950 | 0.790 | 0.113 |
| Muscle | dox, no transgene | +0.076 y | 0.476 | 1.000 | 0.652 | 0.164 |
| Skin | dox, no transgene | +0.102 y | 0.559 | 1.000 | 0.445 | 0.246 |
| Kidney | transgene, no dox | −0.050 y | 0.572 | 1.000 | 0.678 | 0.219 |
| Muscle | transgene, no dox | −0.014 y | 0.883 | 1.000 | 0.652 | 0.164 |

Still **zero of eight** survive Holm or Benjamini–Hochberg. But now **four of eight** rest on
clocks that resolve their window, against two of twelve.

### The correction that matters

**The directional pattern is gone.** With the narrow clocks, eleven of twelve estimates were
negative, and I reported a sign test on them as "a pattern, not a result". With clocks that
track age, **four are positive and four are negative**.

That direction was the instrument. Offering it as a hint was a mistake, and this section
retracts it. The headline conclusion — no detectable in vivo effect — is unchanged; what
changed is that there is now a reason to believe it, and no spurious hint attached.

Note also that the dox-only comparator yields *positive* estimates in four tissues, while the
transgene-matched comparator yields slightly negative ones. Comparator choice again accounts
for more than the effect.

`examples/in_vivo_with_reference_clocks.py` reproduces it. The reference is 4.2 GB compressed
and is streamed rather than stored.

## A resolved result that was entirely an age gap

The in vivo series carries both protocol-matched comparators on the same treated animals, so
it should give an independent measurement of what the comparator choice is worth — the thing
that makes the human estimate conditional. With the lifespan clocks in place I measured it.

**−0.573 y across four tissues, 95% CI (−0.785, −0.361), p = 0.0033, the same sign in every
tissue.** Resolved, consistent, and on good clocks.

All of it was the age gap between the two control arms.

| Tissue | Control age gap | Slope | Gap × slope | Measured |
| --- | ---: | ---: | ---: | ---: |
| skin | −0.716 y | 0.445 | −0.318 | −0.479 |
| muscle | −0.857 y | 0.652 | −0.559 | −0.760 |
| liver | −0.857 y | 0.790 | −0.677 | −0.577 |
| kidney | −0.764 y | 0.678 | −0.518 | −0.477 |

The transgene-only controls span 0.25–2.24 years; the dox-only controls are two animals, both
at 2.08. Multiplying that gap by each clock's slope reproduces the finding. **The clocks were
working correctly — they reported an age difference, which is their job.** Restricting both
arms to the same window leaves two or three animals and measures nothing.

So in vivo comparator inflation cannot be measured from this series. That is the honest
answer, and it is recorded here because I came one step from publishing the artifact instead.

### The guard this produced

`compare_group_balance` generalises the mistake. Given both groups' ages and the clock's
slope, it reports how much of an observed difference the age gap alone predicts:

```python
from rejuvenatekit.calibration import compare_group_balance

balance = compare_group_balance(
    -0.760, treated_ages=..., control_ages=..., slope=0.652, name="muscle"
)
balance.confounded  # True: the age gap explains most of it
balance.residual  # the most that could still be an effect
```

`confounded` is true when the age gap accounts for at least half the observation. Call it
before reading any between-group difference as an effect: a p-value cannot tell you whether
the groups were comparable, and an unmatched comparison produces exactly the signature of a
real finding — right sign, tight interval, convincing p.

This is the failure mode the whole package exists to catch, and it caught me. Note that the
grid above *does* age-match within 0.25 years, which is why its numbers differ from the raw
ones here; the matching was doing essential work.

## The in vivo null, under the analysis built to overturn it

The in vivo grid was first reported as eight separate cells with Holm correction, and nothing
survived. That is the most conservative analysis available, which leaves a fair objection
open: perhaps the conservatism produced the null rather than the biology.

So here it is under the analysis most likely to find an effect. Within each tissue the clock
reading is regressed on treatment **and chronological age**, absorbing the arm-to-arm age gap
that produced [the earlier false positive](#a-resolved-result-that-was-entirely-an-age-gap)
rather than leaving it in the treatment coefficient. The contrast stays protocol-matched
throughout. Each tissue is de-attenuated by its own calibration slope, then the tissues are
combined by random-effects fusion, which borrows strength instead of testing each alone.

| Tissue | n | Treated | Slope | Age gap | Estimate | SE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| liver | 22 | 11 | 0.790 | 0.535 | +0.010 | 0.072 |
| muscle | 22 | 11 | 0.652 | 0.535 | +0.169 | 0.075 |
| kidney | 23 | 11 | 0.678 | 0.470 | +0.202 | 0.074 |
| skin | 23 | 10 | 0.445 | 0.441 | −0.195 | 0.145 |

Spleen is **excluded**: its calibration slope is −0.307, so the clock reads age backwards, the
package's own `reads_backwards` guard blocks it, and dividing a contrast by a negative slope
silently flips its sign. Including it would be a sign error dressed as a fifth data point.

Fused across the four working clocks, with Q = 8.43 on 3 df (p = 0.038 — the tissues genuinely
differ, so random effects is the right model):

| | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| **Pooled in vivo effect** | **+0.078 y** | **(−0.063, +0.218)** | **0.28** |

**The null survives the analysis built to overturn it**, and the estimate is faintly positive —
toward older, not younger.

!!! abstract "What kind of null this is"

    Not an underpowered shrug. The interval is **±0.14 years wide**, so the effect of in vivo
    OSK on these clocks is **bounded above by about 0.22 years** — under 9% of a mouse
    lifespan, and well under the published in vivo claims.

    A bound says what the experiment ruled out. Eight failed tests say only that eight tests
    failed.

`examples/in_vivo_bounded.py` reproduces it.

## Both confounders handled, not subtracted

Every estimate above fought two confounders by subtracting noisy estimates of each, which
compounds their errors. [Correcting the pooled estimate](#the-corrected-pooled-estimate) that
way gave +0.05 y with an interval eleven years wide, because two uncertainties were added in
quadrature.

The continuous reprogramming series does better, and it sat in the registry unused. It carries
**SSEA4 and CD13 sorted fractions from the same cultures**, four donors × three timepoints.
SSEA4 marks cells acquiring pluripotency; CD13 marks cells that kept fibroblast identity. Both
came out of the same dish, took the same protocol for the same number of days, and were sorted
apart at the end.

So `SSEA4 − CD13` is a contrast in which **the protocol's cost cancels by construction** —
one error, not two. The identity component is then removed at the rank
[adjudicated on 656 aged arrays](#which-rank-is-right-settled-on-656-aged-arrays),
leave-donor-out, since two of these donors contribute trajectories of their own.

| | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| Total (SSEA4 vs CD13) | −21.99 y | (−27.63, −16.36) | 0.0011 |
| Identity component | −18.87 y | (−25.35, −12.38) | 0.0027 |
| **Retained** | **−3.13 y** | **(−6.26, +0.00)** | **0.0501** |

**Identity change is 85.8% of it** — higher than the 69.8% for iNSC conversion, which is what
continuous reprogramming should look like, since these cells travel further toward
pluripotency than a lineage conversion does.

Three things about the retained figure, stated precisely:

- **It does not clear 0.05.** p = 0.0501, upper bound +0.00 to two decimals. This sits at the
  exact edge of what four donors resolve, and calling it significant would be a rounding error
  dressed as a finding.
- **It agrees with the pooled transient estimate** of −3.11 y across thirteen *different*
  donors in a *different* protocol. Neither was constructed to match the other, so two
  independent routes converging on about three years is worth more than either alone.
- **It is the strongest intervention available.** Continuous reprogramming runs far longer
  than transient protocols, so if the retained component scaled with exposure, this is where
  it would show.

!!! abstract "What OSK reprogramming does to a methylation clock"

    On the best controls available, it moves the clock a great deal — **of which roughly one
    seventh survives asking what the cells became** — and that seventh is about three years,
    sitting at the boundary of what four donors can resolve.

`examples/sorted_fraction_verdict.py` reproduces it.

### Whether the rank choice made the result

Rank 2 was adjudicated against 656 aged arrays with a retention floor of 0.90 — then used as
if certain. Rank 2 keeps 95.8% of the aged cohort's age signal and rank 3 keeps 81.2%: the
floor separates them, and the floor was a choice. Selecting a model from data and reporting
inference as though it had been fixed in advance is post-selection bias, and the transient
analysis gave every reason to worry (there the estimate swung −19.47 → −10.33 → −3.68 across
ranks 1–3).

| Rank | Retained | 95% interval | p |
| ---: | ---: | --- | ---: |
| 1 | −3.73 y | (−6.54, −0.92) | 0.0242 |
| **2 (adjudicated)** | **−3.13 y** | **(−6.26, +0.00)** | **0.0501** |
| 3 | −5.80 y | (−9.49, −2.11) | 0.0154 |
| 4 | −6.03 y | (−9.72, −2.34) | 0.0138 |
| 5 | −5.94 y | (−9.79, −2.08) | 0.0163 |

**The estimate is rank-robust** — every rank gives the same sign and three to six years. The
sorted within-culture design is far better conditioned than the transient one, whose
trajectories shared an iPSC endpoint.

!!! warning "The adjudicated rank is the least significant of the five"

    Ranks 1, 3, 4 and 5 all clear 0.05; rank 2 does not. Switching to rank 3 to report
    p = 0.015 would be selection on the outcome, so the reported figure stays the one the
    adjudication chose — which happens to be the most conservative available. That is the
    right way round for a selection rule to fail.

Re-adjudicating the rank **inside** each bootstrap draw, so model choice and basis estimation
propagate together, the chosen rank varies (rank 2 in 59% of draws, rank 3 in 29%, rank 4 in
8%) but the interval barely moves:

| | Estimate | 95% interval | p | SE |
| --- | ---: | --- | ---: | ---: |
| Rank fixed, basis known | −3.13 y | — | — | 0.98 |
| Rank fixed, basis propagated | −3.13 y | (−8.46, +2.20) | 0.248 | 2.69 |
| **Rank re-adjudicated, basis propagated** | **−3.13 y** | **(−8.75, +2.50)** | **0.274** | **2.85** |

Rank selection adds 0.94 y in quadrature — the basis still carries **88%** of the variance.
The worry was worth testing and it was unfounded: the subspace estimate, not the rank, is what
limits this result.

`examples/rank_selection_error.py` reproduces it.

### The guards now sit in the path people actually take

The three subspace guards above shipped as library functions, which meant the package's own
recommended entry point — [one call instead of sixteen](#one-call-instead-of-sixteen) — knew
nothing about them. A user following that advice got the donor, comparator and age-balance
guards and **none** of the subspace protections. A guard that is available but not on the
default path is a guard most users will not run.

`assess_reprogramming_experiment` now takes an optional `subspace` and
`subspace_adjudicated_for`, and enforces:

- **Blocked** when a subspace arrives without the trajectory count its rank was adjudicated
  for — a rank taken on trust cannot be checked.
- **Blocked** when that count disagrees with the set the subspace was built from.
- **Blocked** when the subspace shares fewer than two CpGs with the clock, so the projection
  cannot be applied at all.
- **Blocked** when the identity share falls below 50%, with the relevance object carried on
  the result either way.

And the case that matters most for anyone reaching for this first:

!!! warning "Omitting the subspace is declared, never silently allowed"

    Called without one, the assessment still reports an estimate — but declares that it is the
    **raw contrast**, containing whatever identity change the protocol produced. For a
    conversion protocol that has been most of the apparent effect, and calling it rejuvenation
    is the error this package exists to prevent.

The projection re-orthonormalises the basis after restricting it to the clock's CpGs, since
restriction breaks orthonormality and an un-normalised basis would misreport the share.

### Checking the correction, rather than assuming it

The corrected GSE156557 figures used leave-one-out, and simulation later put that construction's
false-positive rate at 67.2% against a known-zero ground truth, where disjoint controls reached
5.8%. Asserting the conclusion survives is not the same as checking it, so: redone over **every**
disjoint split of the five old controls, with the across-split spread folded into the standard
error so the choice of split is not free.

| Tissue | 2 build / 3 scored | 3 build / 2 scored | Earlier (LOO) |
| --- | ---: | ---: | ---: |
| liver | −3.9 w (−33.8, +26.0) p=0.76 | −5.3 w (−37.1, +26.5) p=0.68 | −6.8, p=0.51 |
| **pancreas** | **+8.7 w (−35.3, +52.7) p=0.64** | **+12.9 w (−39.9, +65.7) p=0.56** | **+22.9, p=0.055** |
| spleen | −6.9 w (−45.7, +31.9) p=0.68 | −9.0 w (−61.9, +43.9) p=0.68 | −10.2, p=0.54 |

The conclusion holds — every p between 0.56 and 0.76, signs still disagreeing across tissues.
The intervals widen as predicted, and point estimates shrink toward zero.

!!! note "The check earned its keep"

    Pancreas's borderline **p = 0.055 dissolves to 0.64**. That near-significant reading was
    itself an artefact of the optimistic leave-one-out interval, which is exactly what the
    simulation predicted would happen and exactly what assuming the conclusion would have missed.

### A circular age axis manufactures 81% of a lifespan

"Define an aging signature from young versus old, then show the treatment moves toward young" is
among the commonest analyses in the rejuvenation literature. It is **circular** whenever the
controls that built the signature are also scored on it: they partly fit their own noise and are
pushed outward along the axis, while an independent treatment group cannot be.

GSE156557 shows the size of it — naturally aged mice **two weeks after one transient cycle of
OSKM**, which is exactly the retained-rejuvenation question, with an age axis built from the
dataset's own young (13w) vs old (54w) contrast so no cross-platform clock is needed. The RRBS
CpGs cannot be read by an array clock, which is why this dataset was passed over before.

| Tissue | OSKM − old control | p | Share of age gap |
| --- | ---: | ---: | ---: |
| **liver** | **−33.0 weeks** | **0.016** | **−81.2%** |
| pancreas | −9.2 weeks | 0.299 | −22.7% |
| spleen | −21.1 weeks | 0.189 | −52.0% |

Liver alone would read as reprogramming reversing four fifths of a real age gap and holding it
two weeks after the factors were switched off. Then rebuild the axis leaving each control out:

| Tissue | Control in-sample | Leave-one-out | OSKM |
| --- | ---: | ---: | ---: |
| liver | +41.0 w | **+14.5 w** | +7.7 w |
| pancreas | +41.0 w | **+8.8 w** | +31.7 w |
| spleen | +41.0 w | **+29.9 w** | +19.7 w |

!!! danger "Every control sits at exactly +41.0 weeks — the whole age gap — by construction"

    The axis was built to put it there. Held out, the same animals fall to between +8.8 and
    +29.9.

| Tissue | Naive | Corrected | 95% interval | p |
| --- | ---: | ---: | --- | ---: |
| liver | −33.3 w | **−6.8 w** | (−30.1, +16.4) | 0.512 |
| pancreas | −9.3 w | **+22.9 w** | (−0.6, +46.5) | 0.055 |
| spleen | −21.3 w | **−10.2 w** | (−47.1, +26.6) | 0.540 |

**Nothing survives, and the signs stop agreeing** — pancreas reverses to positive. The liver
result at p = 0.016 was entirely an artefact of the fitting.

So the dataset best suited to this question gives no evidence of retained rejuvenation once the
circularity is removed, agreeing with the other three systems. That is the replication this page
was looking for — just not the result the naive analysis promised.

`assert_axis_excludes_scored_samples` refuses the construction outright;
`examples/circular_age_axis.py` reproduces it.

### An independent replication, in a system this package had never touched

Every result here rested on two datasets. GSE147436 — the in vitro arm of Lu et al. 2020 — is a
third: differentiated SH-SY5Y neurons with **OSK against a tTA control in the same cultures**,
three damage conditions, three biological replicates. Protocol-matched by construction, human so
Horvath applies directly, and **OSK rather than OSKM**.

A search for an independent *in vivo* mouse replication came up short, which is worth recording:
GSE156557 is mouse in vivo OSKM but RRBS, whose CpGs do not map onto an array-probe clock
without coordinate conversion and uncertain overlap; the 4F array series already analysed
appears to be the only array-based in vivo one available.

| Condition | Pairs | OSK − tTA |
| --- | ---: | ---: |
| Undamaged | 3 | +1.927 y |
| 1d damage | 3 | +1.151 y |
| 9d post | 6 | +0.344 y |
| **Pooled** | **12** | **+0.942 y (−1.035, +2.919), p = 0.317** |

Every condition positive, none significant. What 12 pairs can exclude, at SE 0.898:

| Effect | Power |
| ---: | ---: |
| −2.0 y | 51.0% |
| **−3.0 y** | **87.3%** |
| −5.0 y | 100% |

A weaker instrument than the in vivo design. But the **direction** settles what power cannot:

!!! abstract "A contrast starting above zero cannot be projected into rejuvenation"

    No identity projection can rescue a rejuvenation claim from a positive estimate. Removing
    identity change moves a reprogramming contrast toward zero **from below, never from above** —
    that is what the 85–90% identity shares mean.

| System | Estimate | Excludes |
| --- | ---: | --- |
| Human fibroblast→iPSC, sorted | −1.69 to +2.24 by estimator | large effects only |
| Mouse 4F in vivo, 6 tissues | +0.013 y (−0.121, +0.148) | >0.25 y at 97% |
| **Human neurons, OSK, in vitro** | **+0.942 y (−1.035, +2.919)** | **>3 y at 87%** |

!!! warning "Caveats"

    SH-SY5Y is a neuroblastoma line rather than primary neurons, and Horvath reads these cultures
    at 64.9 y — meaningless absolutely, though the contrast remains interpretable. OSK ran five
    days. No identity subspace was projected out, for want of a neuron differentiation
    trajectory, but the positive sign makes that moot.

`examples/osk_neuron_replication.py` reproduces it.

### The shared clock, validated on an experiment it never saw

The shared clock carried a caveat: the mouse reference has no animal identifier, so
cross-validation could not be clustered by animal. That was testable rather than unavoidable —
the 4F **control** animals are an untouched test set from a different experiment, with known
ages and known animal structure.

Predicting 17 control animals (95 arrays, 0.25–2.24 y):

| | |
| --- | ---: |
| Animal-level MAE | **0.120 y** |
| Reference held-out MAE | 0.107 y |
| Correlation | **+0.999** |
| Residual SD | 0.086 y |

The un-clustered cross-validation was about **12% optimistic** — not badly so, and now a
measured quantity rather than a flag.

The correction it turned up matters more. Slopes measured *in this experiment* are all near 1
and **1.05–1.28× the reference values**, so raw prediction beats de-attenuated prediction for
most tissues (liver 0.040 vs 0.096, lung 0.084 vs 0.457): dividing by a reference slope corrects
an attenuation this experiment does not have.

!!! tip "When controls of known age are present, calibration belongs to the experiment at hand"

| Slopes used | Estimate | 95% interval | p | SE |
| --- | ---: | --- | ---: | ---: |
| Reference | +0.002 y | (−0.154, +0.158) | 0.983 | 0.076 |
| **In-experiment** | **+0.013 y** | **(−0.121, +0.148)** | 0.839 | **0.065** |

| Effect | % of lifespan | Power |
| ---: | ---: | ---: |
| 0.15 y | 6% | 63.4% |
| 0.20 y | 8% | 86.7% |
| **0.25 y** | **10%** | **97.0%** |

!!! success "The in vivo result, in its final form"

    **Seven months of doxycycline in 4F mice produces no retained epigenetic rejuvenation
    detectable at the tenth-of-lifespan scale: +0.013 y (−0.121, +0.148), with effects above
    0.25 y excluded at 97% power and above 0.20 y at 87%.**

One oddity worth naming: kidney's adjusted error of 0.546 y against a correlation of +0.998 is
an **offset**, not a scaling error — predictions sit ~0.65 y high throughout. That cancels in a
within-experiment contrast but would wreck any absolute age reported for a kidney.

`examples/shared_clock_validation.py` reproduces it.

### Sharing one clock across tissues doubles the bound's resolution

The in vivo analysis used only liver and muscle: three of six tissue clocks did not resolve and
lung had none. That is training data, not biology — liver had 1119 reference arrays, spleen 80,
skin 49, lung 22.

Fitting **one weight vector across every tissue at once**, with an unpenalised intercept per
tissue, lets the small tissues borrow the age signal from the large:

| Tissue | Arrays | Shared-slope | Separately fitted |
| --- | ---: | ---: | --- |
| kidney | 123 | +0.894 ± 0.017 | 0.678 ± 0.192 (failed) |
| liver | 1119 | +0.959 ± 0.006 | 0.790 ± 0.029 |
| lung | 22 | +0.733 ± 0.051 | *no clock at all* |
| muscle | 228 | +0.890 ± 0.015 | 0.652 ± 0.066 |
| skin | 49 | +0.917 ± 0.037 | 0.445 ± 0.260 (failed) |
| spleen | 80 | +0.909 ± 0.027 | **−0.307** ± 0.493 (inverted) |

Every tissue resolves, slope SEs fall ~10×, and slopes sit closer to 1 so less de-attenuation is
needed at all. Spleen is the sharpest case: its separate clock ran **backwards**, which would
have reversed the sign of any contrast read with it.

| Comparison | Estimate | 95% interval | p | SE |
| --- | ---: | --- | ---: | ---: |
| All controls | +0.440 y | (+0.002, +0.878) | **0.049** | 0.209 |
| **Age-matched (≥1.75 y)** | **+0.002 y** | **(−0.154, +0.158)** | 0.983 | **0.076** |
| Two-tissue version | −0.039 y | (−0.290, +0.212) | 0.749 | 0.121 |

!!! danger "The age confound manufactures a result, it does not merely add noise"

    The unmatched reading is now **nominally significant at p = 0.049** in the direction of
    *faster* aging.

| Effect | % of lifespan | Power |
| ---: | ---: | ---: |
| 0.15 y | 6% | 50.9% |
| **0.25 y** | **10%** | **91.1%** |
| 0.50 y | 20% | 100% |

!!! success "A quarter-year bound, where two tissues reached only a half"

    **This experiment excludes retained rejuvenation above ~0.25 y — a tenth of mouse lifespan —
    at 91% power.** The point estimate is +0.002 y.

!!! warning "Caveats"

    The shared clock's held-out error of 0.107 y may be optimistic: the mouse reference carries
    no animal identifier, so cross-validation could not be clustered by animal — the very error
    `assert_one_row_per_subject` exists to refuse. Calibration slopes are far less sensitive to
    that than the error figure, and the slopes are what the de-attenuation uses. The penalty is
    light (1.0 over 12,518 probes, 1,621 arrays), and this is one experiment, one strain, one
    seven-month protocol.

`fit_shared_slope_clock` builds these; `examples/shared_slope_invivo.py` reproduces the reading.

### The two in vivo mistakes are now guards

Both errors corrected below are ones a lab running an in vivo OSK experiment would make, and
neither was caught by the library — `assess_reprogramming_experiment` clustered donors for the
in vitro layout and had nothing for tissues nested in animals, nor any check on age balance.

`check_arm_balance` measures the age gap between arms and how much of the comparator has no
match at all. On the 4F ages it reports a gap of 0.40 with 60% of controls below the treated
floor of 1.75, and says why that matters: *a clock reads age, so this difference enters the
estimate whatever the treatment did.* Matching is a precondition, not a refinement.

`assert_one_row_per_subject` refuses an analysis that counts measurements where it should count
subjects, and names the damage: 168 measurements from 30 subjects overstate precision by about
2.4×. Arrays are not people, and they are not animals either.

### Arrays are not animals either

This package was built around the rule that arrays are not people. The in vivo analysis broke
that rule in its own headline.

The 4F mouse experiment has **168 arrays from 30 animals** — every mouse contributes six
tissues — so pooling tissues as independent overstates precision; the effective sample size is
30. An injection check put the array-as-unit estimator's false-positive rate at **18.3%**
against a nominal 5.

The ages are also imbalanced: treated animals average 1.94 y and start at 1.75, controls
average 1.54 and reach down to 0.25, so much of the control arm has no treated counterpart at
any age. With the animal as the unit:

| Comparison | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| All controls (0.25–2.24 y) | +0.522 y | (−0.051, +1.095) | 0.072 |
| **Age-matched (both arms ≥1.75 y)** | **−0.039 y** | **(−0.290, +0.212)** | 0.75 |

!!! danger "The apparent accelerated aging was the age confound"

    It vanishes entirely once the arms are matched, which makes matching mandatory here rather
    than a refinement. The crude unmatched reading would have reported 4F animals aging
    *faster* at p = 0.07.

What the corrected design excludes, at SE 0.121 on 13 animals per arm:

| Effect | % of lifespan | Power |
| ---: | ---: | ---: |
| 0.10 y | 4% | 13.1% |
| 0.25 y | 10% | 54.2% |
| **0.50 y** | **20%** | **98.5%** |
| 0.75 y | 30% | 100% |

!!! abstract "A real bound, correctly derived"

    This experiment **excludes retained rejuvenation above about half a year — a fifth of mouse
    lifespan — at 98.5% power**, with roughly even odds at a quarter-year effect.

That is the honest version of a bound this page earlier put at 0.22 y. The standard error
behind that figure was about half what it should have been, because arrays were counted as
animals. Two further corrections: only the **liver and muscle** clocks both resolve and are not
inverted, not the four claimed earlier; and the point estimate is now marginally negative,
though at p = 0.75 its sign carries no information.

`examples/invivo_animal_clustered.py` reproduces it.

### Does the machinery discriminate, or remove everything regardless?

Every null here rests on projecting an identity subspace out of a contrast. The obvious
objection is that such a projection might simply remove whatever it is pointed at, in which
case a retained estimate near zero means nothing.

In vivo partial reprogramming is the test: it does not convert one tissue into another, so the
same machinery must find a **small** share there. On the 4F mouse in vivo experiment — 168
arrays, 12,518 probes, five tissues with working clocks, seven months of doxycycline against
wild-type controls — with the subspace taken from the data's own between-tissue variation at
rank 3 (87.7% of it):

| Tissue | Total move | Identity | Share |
| --- | ---: | ---: | ---: |
| Kidney | +0.417 | +0.005 | 1.2% |
| Liver | +0.388 | +0.000 | 0.0% |
| Muscle | +0.495 | +0.007 | 1.3% |
| Skin | +0.244 | +0.002 | 0.7% |
| Spleen | +0.462 | −0.012 | −2.6% |

!!! success "0.1% in vivo against 85–91% in vitro"

    Three orders of magnitude apart, from the same construction and the same metric. **The
    machinery finds the confound where it must exist and essentially none where it must not.**
    The in vitro nulls are therefore not artefacts of over-removal — answered with data rather
    than with argument, which is the only way it could be answered.

The second consequence matters more: **the in vivo result needs no subspace correction at all**.
With a share near zero the raw contrast already *is* the retained estimate, so
[+0.078 y (−0.063, +0.218)](#the-in-vivo-null-under-the-analysis-built-to-overturn-it) stands
without depending on any of this machinery — which makes it the most trustworthy number here,
precisely because it needs the least from the methods on this page.

All five tissues also move the same way, and it is **positive**: treated animals read as
marginally older.

!!! warning "What this does not show"

    The mouse subspace is tissue-versus-tissue, the axis for conversion *between* tissues. The
    in vitro subspace was built from somatic-to-iPSC trajectories — the pluripotency axis,
    which cannot be defined here for lack of iPSC samples. So this establishes that in vivo 4F
    does not move tissues toward one another, **not** that it produces no dedifferentiation of
    any kind.

`examples/invivo_identity_share.py` reproduces it.

### The width must be fixed before the answer is read

Auditing the widened null against the real data raised a red flag that turned out to be
wrong, and a real problem underneath it.

**The flag that was wrong.** The donor SE collapsed from 1.09 to 0.18 as the null widened,
which looked like a null quietly absorbing the effect. It is not: the **identity share holds at
85–90% across every width** rather than climbing toward 100%, so a wider null is not eating the
contrast.

**The real problem.** Reading the sorted contrast at increasing widths:

| Width | Retained | Donor SD | Identity share |
| ---: | ---: | ---: | ---: |
| 3 (nominal) | +2.38 y | 2.18 | **107.5%** |
| 5 | +0.78 y | 0.77 | 88.6% |
| 8 | **−0.08 y** | **0.36** | 85.2% |
| 12 | +1.17 y | 1.02 | 85.9% |

A width picked by whichever gave the tightest interval lands on 8 and reports **−0.08 ± 0.38** —
a far more publishable number than anything else on this page.

That swing is **not** pure noise. Resampling the four donors at fixed width puts ~40% relative
error on each donor SD (0.29 on 0.77, 0.15 on 0.36, 0.29 on 1.02) — right for four donors, but
not enough to span 0.36 to 2.18. Width genuinely affects the donor spread.

!!! danger "With four donors the question is unanswerable from the inside"

    A bootstrap over the same four donors has **no held-out donors**, so it cannot separate a
    real variance reduction from one that merely suits these four. Selecting width on the
    outcome is therefore the post-selection error already guarded for rank — and here an
    *unfalsifiable* one.

`width_for_energy` fixes the width from the subspace's own spectrum before any contrast is
read: the bootstrap union reaches 0.846 by width 3 and 0.933 by 5, so a 0.95 target gives 6 and
a 0.90 target gives 4.

!!! note "Width 3 removes more than the total movement"

    The nominal null this package reports has an identity share of **107.5%** — above 100.
    The identity projection removes more than the total movement, which happens when the
    identity and retained components move in **opposite** directions. The retained estimate
    there is a difference of two opposing terms, which is worth stating plainly rather than
    leaving inside a rounding.

None of this touches the [design result](#widening-the-null-removes-the-power-ceiling), which
held the donor SD fixed at its observed value and varied only the basis error.

### Widening the null removes the power ceiling

The calibration below leaves one hard constraint: basis error floors the combined standard
error at 1.18 years, capping power at a three-year effect near **70% however many donors are
added**. A hard null steered at an *estimated* interference subspace is precisely what degrades
under estimation error, and the robust-beamforming treatment is to widen the null until it
contains the uncertainty region — trading gain for insensitivity.

Resampling the trajectory set, recomputing the subspace on each draw and spanning every
resulting basis gives the directions the subspace *could* have occupied:

| Null width | Held-out MAE | r | Basis SE | Total SE (8 donors) |
| ---: | ---: | ---: | ---: | ---: |
| 3 (nominal) | 5.74 y | +0.899 | 1.181 | 1.42 |
| **5** | **6.40 y** | +0.881 | **0.347** | **0.86** |
| 8 | 6.47 y | +0.880 | 0.337 | 0.86 |
| 12 | 6.55 y | +0.883 | 0.232 | 0.83 |
| 20 | 6.78 y | +0.873 | 0.000 | 0.79 |

Widening from 3 to 5 costs **0.66 years of clock accuracy** — on a clock already at 5.74 — and
cuts basis error by **70%**. What that buys:

| Donors | Nominal null | Widened null (width 5) |
| ---: | ---: | ---: |
| 4 | 37.4% | 36.6% |
| 6 | 48.7% | 74.8% |
| **8** | **54.1%** | **89.2%** |
| 12 | 59.4% | 97.7% |

!!! abstract "The ceiling was a design parameter, not a law"

    **Eight donors against a widened null reaches ~90% power at a three-year effect**, where
    the nominal null reaches 54%. Below about six donors the widening does not help — the extra
    estimation offsets the gain — so it is a choice that pays once the contrast arm is adequate.

At width 20 the basis error is *exactly* zero, because the null then contains the entire
bootstrap span and no resampled subspace can move the estimate. That is the degenerate limit
rather than a free lunch, and it costs a full year of accuracy.

`widen_subspace_for_uncertainty` builds these, and the result is a drop-in constraint for
`fit_identity_blind_clock`.

### What the nulls are actually worth

Three instruments agreeing on zero is worthless unless the pipeline can detect an effect that
is really there, and none of the subspace machinery had been calibrated against a known
answer. Injecting a known retained effect into the real CD13 baselines and recovering it with
the identity-blind clock:

| True effect | Recovered | Power (4 donors) |
| ---: | ---: | ---: |
| 0 | +0.01 | 6.8% (false positive) |
| −1 y | −0.98 | 10.0% |
| −2 y | −1.94 | 24.0% |
| **−3 y** | −3.00 | **47.8%** |
| −5 y | −5.04 | 89.0% |
| −8 y | −8.05 | 99.5% |

The estimator is **unbiased** — recovered tracks true to two decimals at every size — and the
false-positive rate is right for four donors.

!!! warning "At four donors a three-year effect is missed more often than not"

    The nulls on this page rule out **large** effects — five years and up, at 89% power — and
    say very little about two or three. They bound the effect loosely. **Nothing here shows
    that reprogramming does nothing.**

A first version of this table was far more flattering: 80% power at one year, SD 0.24 y. It
injected one identical delta per donor with only per-CpG array noise, omitting between-donor
biological variation, which is the dominant term. Matching the simulated spread to the
observed spread moved power at three years from 100% to 48%.

That table still omits **basis uncertainty** (SE 1.20 y with three experiments). Including it:

| Donors | Donor SE | Total SE | Power at −3 y | at −5 y |
| ---: | ---: | ---: | ---: | ---: |
| 4 (today) | 1.12 | 1.56 | ~44% | 85% |
| **8** | 0.75 | 1.42 | **55%** | 94% |
| 20 | 0.48 | 1.29 | 64% | 97% |
| 50 | 0.30 | 1.24 | 68% | 98% |

!!! danger "This corrects two earlier design statements on this page"

    Power at three years **saturates near 70% however many donors are added**, because basis
    error floors the total SE at 1.20. The
    [culture-count table](#what-the-decisive-experiment-actually-costs) priced donors while
    ignoring the subspace; the
    [trajectory-count table](#the-basis-was-never-known-and-that-is-most-of-the-error) priced
    trajectories while ignoring donor sampling. **Neither arm alone reaches the question.**

The decisive experiment needs both — more donors for the contrast and more independent
trajectories for the subspace — and only the trajectory arm can be paid for with public data.
About **eight donors with sorted fractions**, against a subspace pinned by public
differentiation data, detects a three-year retained effect roughly two times in three. That is
a modest experiment, and it is the one worth running.

`examples/pipeline_power.py` reproduces it.

### A clock that cannot see identity change at all

Everything above removes identity change *after* reading a clock that was never designed to
ignore it. The array-processing treatment is the reverse: give the filter a **null in the
interference subspace**, then fit. Projecting the design matrix onto the orthogonal complement
of the subspace before ridge regression yields a weight vector satisfying \(U^{\top}w = 0\)
exactly — to machine precision, not approximately.

Fitted on 656 aged arrays over 334 CpGs:

| Clock | Held-out MAE | r | Identity response |
| --- | ---: | ---: | ---: |
| Unconstrained ridge | 5.55 y | +0.850 | **0.353** |
| **Identity-constrained (rank 3)** | — | — | **4.7e-17** |

A freshly fitted ridge clock puts **35–40% of its weight norm inside the identity subspace**
(Horvath, by comparison, sits near 2%). That is why an uncorrected reading of a reprogramming
contrast with such a clock is so badly misleading:

| Reading of the sorted contrast | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| Unconstrained clock, **raw** | −13.30 y | (−17.25, −9.34) | **0.0018** |
| Unconstrained, identity projected out | +0.81 y | (−1.93, +3.56) | 0.415 |
| **Constrained clock, direct reading** | **+2.24 y** | **(−1.15, +5.63)** | 0.126 |
| Constrained clock, projection applied too | +2.24 y | (−1.15, +5.63) | 0.126 |

The last two agreeing to the digit is the **self-consistency check**: projecting a subspace out
of a clock already blind to it must change nothing, and it does nothing. That identity is how
you know the constraint took.

!!! abstract "Three instruments, three estimators, one answer"

    Horvath with post-projection gave −1.69 y (p = 0.235). A fitted clock with post-projection
    gives +0.81 y (p = 0.415). A clock blind to identity by construction gives +2.24 y
    (p = 0.126). **Three different instruments and three different estimators all land on
    null, two of them positive.** That convergence is worth more than any single interval.

    And the raw reading — −13.30 y at p = 0.0018 — is what a naive analysis with a fitted
    clock would have published.

`fit_identity_blind_clock` builds these, and `IdentityBlindClock.verdict()` refuses to hand
back a clock whose constraint silently failed, since that would be an ordinary clock wearing a
guarantee.

### The age floor cannot tell a relevant subspace from an irrelevant one

Rank adjudication checks that a subspace does not absorb chronological age. That is necessary
and **not sufficient** — and the failure mode is worse than a blind spot.

Splitting the 23 trajectories by direction and applying each basis to the same sorted contrast:

| Subspace | Rank | Identity share | Age kept | Retained | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| All identity change pooled | 4 | 90.0% | 0.980 | −1.69 y | 0.235 |
| De-differentiation only (matched) | 3 | 87.9% | 0.977 | −2.12 y | 0.150 |
| **Differentiation only (wrong direction)** | 4 | **16.0%** | **0.999** | **−18.44 y** | **0.0011** |

A basis built from differentiation trajectories, applied to a *de*-differentiation contrast,
reports the whole raw effect as retained rejuvenation — **−18 to −20 years at p = 0.001** — and
scores **the best age retention of any candidate** while doing it.

!!! danger "The age floor is anti-correlated with relevance"

    The wrong-direction subspace passes most easily *precisely because* it barely touches the
    clock. Someone could follow this package's documented procedure exactly, pass every check
    it published, and report a hugely significant twenty-year rejuvenation that is entirely an
    artifact of a basis pointed the wrong way.

What separates them is the **identity share**: the fraction of the clock's *movement* the
subspace accounts for — 90% and 88% for the matched bases, 7–16% for the wrong one. Note this
is the clock-projected share, not a norm overlap; the subspace meets the clock in about 2% of
its norm while accounting for most of its movement, because a weighted sum cares about
alignment with high-weight CpGs, not about norm fraction.

`SubspaceRelevance` computes it (a ratio of means, never a mean of ratios) and
`require_relevant_subspace` refuses a retained estimate below 50%, because that number is not
a retained estimate — it is the untouched contrast under another name, and it will look large
and significant for exactly the wrong reason.

### Rank and trajectory set must be adjudicated together

Acting on the diversity finding, a third independent experiment was added: GSE31848, a 450k
panel of 29 independently derived iPSC lines, 19 ES lines and 22 primary somatic samples, plus
ES→NPC/OPC and iPS→NPC/OPC arms — identity change in both directions. Seven distinct
start/end pairs, pooled within type.

Holding rank at 2, the basis error fell as predicted (1.68 → 1.20) **and the retained estimate
jumped from −2.76 to −4.48 y, p = 0.0037.** That looked like the result the whole analysis had
been working toward. It was an artifact.

Rank 2 was adjudicated for *fifteen* trajectories. Re-adjudicating against the same 656 aged
arrays on the enlarged set:

| Rank | Age kept | Variance | Retained | 95% interval | p |
| ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 0.973 | 0.546 | −5.27 y | (−8.42, −2.12) | 0.0129 |
| 2 | 0.953 | 0.755 | −4.48 y | (−6.95, −2.00) | 0.0104 |
| 3 | 0.959 | 0.834 | −3.89 y | (−6.65, −1.13) | 0.0207 |
| **4 (adjudicated)** | **0.980** | **0.873** | **−1.69 y** | **(−5.31, +1.93)** | **0.2347** |
| 5 | 0.890 | 0.897 | — fails the floor | | |

**The adjudicated rank rises from 2 to 4, and the estimate returns to −1.69 y at p = 0.235.**
The entire apparent result was a stale rank.

!!! danger "Why holding rank fixed is not conservative"

    A more diverse trajectory set spans more identity directions. A rank chosen for the
    smaller set becomes a compromise that fits any one contrast worse, **removes less
    identity, and inflates whatever is reported as retained.** Adding data while holding rank
    fixed biases the result *toward* finding an effect.

Note also that with the diversified set the estimate is **no longer rank-robust** — it spans
−1.69 to −5.27 across ranks, where the fifteen-trajectory set gave −3.13 to −6.03. Sharpening
the basis made the rank choice matter more, not less.

`assert_rank_was_adjudicated_for` now refuses a subspace whose rank was adjudicated on a
different trajectory set, so this cannot be done silently again.

### Diversity, not count, is what sharpens the subspace

If the ~60 trajectories the square-root law priced had to come from OSK experiments, the cost
would be prohibitive. They don't. The subspace is not a property of OSK — it is a property of
what methylation does when a cell changes identity, so **any** identity-change trajectory
informs it.

Testing that with an independent retroviral OSKM time course already pinned in the registry
(GSE54848 — no shared donors, protocol or laboratory) gives something the square-root law does
not predict. How it is counted matters: its five endpoints share one day-0 start and all
finish pluripotent, so they are one experiment with five endpoints, not five independent
trajectories.

| Counting | n | Retained | 95% interval | p | Basis SE |
| --- | ---: | ---: | --- | ---: | ---: |
| original | 15 | −3.13 y | (−8.32, +2.07) | 0.236 | 2.43 |
| **+1 (whole series pooled)** | **16** | **−2.76 y** | **(−6.25, +0.72)** | **0.112** | **1.21** |
| +2 (derived vs established) | 17 | −2.86 y | (−5.99, +0.27) | 0.067 | 0.77 |
| +5 (one per endpoint) | 20 | −3.09 y | (−6.09, −0.10) | 0.045 | 0.60 |

!!! warning "The conservative counting is the one this package reports"

    Pooled as a single trajectory: **−2.76 y (−6.25, +0.72), p = 0.112**. It still does not
    resolve. The p = 0.045 at the most generous counting is **not** this package's result, and
    treating it as one would be exactly the error of counting correlated vectors as
    independent draws.

The striking column is the last. **One independent experiment halves the basis error** (2.43 →
1.21) where the square-root law predicts a 3% improvement. The law assumed exchangeable draws
and these are not: the original fifteen were three fibroblast-to-iPSC contrasts that *share
their iPSC endpoint*, plus twelve lineage conversions pointing a different way. A clean
independent fibroblast-to-pluripotent trajectory anchors the leading direction the first
fifteen left loose.

So the sixty-trajectory estimate was wrong, in the useful direction. What the subspace needs is
**diversity — independent experiments, different laboratories, different routes into
pluripotency — not count.** Public methylation data is full of it: every differentiation
course, lineage conversion and iPSC derivation ever deposited is a candidate, and none has to
be generated.

!!! abstract "What this does to the cost of the decisive experiment"

    The expensive half — pinning the identity subspace — can be done with data that already
    exists and costs nothing. What a laboratory must actually generate is **only the
    sorted-fraction arm**.

The point estimate moves only from −2.76 to −3.13 y across all four countings, so whatever the
subspace is doing, it is neither inventing the effect nor erasing it.

`examples/trajectory_diversity.py` reproduces it.

### The basis was never known, and that is most of the error

Everything above treated the identity basis as exact. It is not: it is an SVD of fifteen
finite trajectory samples. In array processing this is the sample-covariance problem — an
interference subspace estimated from finite snapshots cancels imperfectly, and the residual
leaks into the output. Here the leak lands directly in the retained component.

Bootstrapping the **trajectories** (not the samples — the basis is what carries this
uncertainty) over 400 draws, recomputing the rank-2 subspace each time:

| | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| Basis treated as known, *as previously reported* | −3.13 y | (−6.26, +0.00) | 0.0501 |
| **With basis error propagated** | **−3.13 y** | **(−8.46, +2.20)** | **0.2479** |

**87% of the variance is basis uncertainty; only 13% is donor sampling.** The quantity treated
as exact carries nearly all the error.

!!! danger "This supersedes two earlier claims on this page"

    The retained estimate was never "at the exact edge of detectability at p = 0.0501". It is
    **p = 0.25** once not knowing the subspace is accounted for. And the culture-count table
    below priced the wrong resource: no number of sorted cultures touches 87% of the variance.

What does move it is more **independent identity trajectories**, since basis error falls as
their square root. Anchored at the measured 2.51 y spread at fifteen:

| Trajectories | Basis SE | Combined SE | Half-width |
| ---: | ---: | ---: | ---: |
| **15 (today)** | 2.51 | 2.69 | ±5.28 |
| 30 | 1.77 | 2.03 | ±3.97 |
| **60** | **1.25** | **1.59** | **±3.12** — clears zero |
| 90 | 1.02 | 1.42 | ±2.78 |

Roughly **60 independent identity trajectories**, four times what exists, would bring the
interval clear of zero at the measured point estimate — and even that assumes the estimate
holds as the basis sharpens, which it need not.

The donor-sampling floor alone is ±1.93 y, which *would* clear zero at −3.13. That is the
whole point: **the subspace, not the sample, is what keeps this result from resolving.**

`propagate_subspace_uncertainty` does this for any estimator built on a subspace, and
`SubspaceUncertainty.verdict()` names where the error lives.

### What the decisive experiment actually costs

At p = 0.0501 the temptation is to find a model that reads 0.049. The useful question is
where the variance sits, which answers what to buy and does not depend on which side of the
threshold the current estimate falls.

Decomposing the eleven within-culture contrasts: **donor explains 11%** of the sum of squares,
**timepoint 23%**, **residual 66%**. The variance components give a within-donor SD of
**6.22 years** against a between-donor component that estimates to **zero** (ICC = 0.000).

That is counterintuitive and it matters. Every donor's retained value sits inside the same
within-donor spread, so there is no donor-level variance to average down. The standard error
then depends only on the **total number of sorted cultures**, and donors trade against
timepoints one for one — four donors × six days gives SE 1.27, eight donors × three days gives
1.27 exactly.

| Donors | Days each | SE | Half-width | Smallest detectable |
| ---: | ---: | ---: | ---: | ---: |
| **4 (today)** | 3 | 1.80 | ±5.72 | 7.23 y |
| 4 | 6 | 1.27 | ±4.04 | 5.11 y |
| **6** | **6** | **1.04** | **±2.67** | **3.54 y** |
| 8 | 6 | 0.90 | ±2.12 | 2.88 y |
| 10 | 6 | 0.80 | ±1.82 | 2.49 y |

So the decisive experiment is **far cheaper than recruiting ten donors with a
failed-to-reprogram arm**. About **forty-eight sorted cultures** detects the measured 3.13
years at 80% power, and sorting more timepoints out of cultures a lab already runs costs a
fraction of recruitment.

!!! caution "The caveat this rests on"

    A between-donor variance of zero is a moment estimate from four donors, truncated at zero.
    It is a floor, not a measurement, and a design assuming strict interchangeability would be
    betting on it. Plan from **six donors × six days** rather than four × twelve — the hedge
    costs little.

`examples/sorted_design.py` reproduces it.

## The corrected pooled estimate

This package reported a pooled retained effect of **−3.11 years** across thirteen donors and
said every time that it was conditional on the comparator: all thirteen used an *untreated*
control arm, which omits the delivery protocol's cost. That caveat was unquantified, so the
estimate carried a range rather than a correction.

[The burden is now measured](#the-protocol-burden-measured-properly) at **−3.16 years**.
Applying it, propagating both uncertainties rather than treating the correction as known:

| | Estimate | 95% interval | p | n |
| --- | ---: | --- | ---: | ---: |
| Pooled retained | −3.11 y | (−4.91, −1.32) | 0.0026 | 13 donors |
| Measured burden | −3.16 y | (SE 1.60) | 0.19 | 3 donors |
| **Corrected** | **+0.05 y** | **(−5.53, +5.63)** | **0.979** | — |

**The entire published transient effect is accounted for by the protocol burden, with no
residual.** That does not demonstrate the effect is zero — the interval is far too wide to
demonstrate anything — but it inverts where the burden of proof sits. The apparent
rejuvenation is fully consistent with being the delivery protocol rather than the
reprogramming.

### Where the uncertainty lives, and what to buy

- the pooled effect contributes SE 0.82 — **21%** of the variance
- the burden contributes SE 1.60 — **79%**

The quantity being subtracted is measured **twice as badly** as the quantity it is subtracted
from. A lab settling this should not add treated donors; it should add failed-to-reprogram
comparator donors, which is the cheaper arm.

| Comparator donors | Corrected to within | Smallest detectable effect |
| ---: | ---: | ---: |
| **3 (today)** | ±5.58 y | 7.10 y |
| 6 | ±3.10 y | 4.28 y |
| **10** | **±2.51 y** | **3.52 y** |
| 20 | ±2.13 y | 2.99 y |
| 40 | ±1.95 y | 2.74 y |
| 80 | ±1.87 y | 2.61 y |

Returns flatten past about twenty, where the pooled effect's own SE of 0.82 starts to
dominate and the treated arm becomes the constraint instead.

!!! important "Why this has never been settled"

    The published transient effect of roughly three years sits **exactly at the detection
    boundary for ten comparator donors**. Every study to date has had three comparator donors
    or none at all, and three cannot distinguish a three-year effect from nothing.

    This is the single most actionable number in the package: ten failed-to-reprogram donors
    decides a question the field has left open for five years.

`examples/corrected_pooled_estimate.py` reproduces it.

## The protocol burden, measured properly

Every conditional statement here about transient reprogramming turns on one number: how much
of the apparent effect is the delivery protocol rather than reprogramming. It was measured
once, on **13 arrays**, as a point estimate of **−3.35 years** with no interval, and then
propagated through the pooled estimate as though known.

The series carries far more than that bearing on it: **33 negative-control and 21
failed-to-reprogram arrays**, across three donors and four exposure durations in two
experiments, fully crossed. Cells that took the protocol and failed to reprogram *are* the
comparator — they bear its cost with the reprogramming effect removed by construction.

Two things had to be handled first.

**A confounded cell.** Day 10 appears only in experiment 2, so batch cannot be separated from
duration there. Including it puts the burden at **−0.60 y**; dropping it puts it at
**−3.16 y**. One confounded cell moves the answer by 2.6 years — most of the quantity being
measured — so it is dropped and the remaining days are blocked on experiment.

**The clustering unit.** Three donors give eighteen donor × day × experiment cells, which are
not independent observations of a donor's response. The interval is taken across donors, and
three is what three buys.

| Quantity | Estimate | 95% interval | p |
| --- | ---: | --- | ---: |
| Protocol burden | **−3.16 y** | (−10.06, +3.74) | 0.19 |
| Apparent effect vs untreated | −7.81 y | (−14.66, −0.96) | 0.039 |
| Comparator-corrected effect | −4.65 y | (−18.39, +9.10) | 0.28 |

Per donor the burden runs **−4.62, −4.91 and +0.04** years: two donors carry a substantial
protocol cost, one carries none.

### What this settles

- **The −3.35 figure was right in magnitude.** Measured on eighteen blocked cells it is
  −3.16, so the conditional corrections this package applied were not fabricated.
- **It was over-stated as a fact.** Its interval spans −10.06 to +3.74 and includes zero, so
  it is a plausible magnitude rather than a known one.
- **Correcting for it costs more precision than three donors can pay.** Subtracting two noisy
  quantities compounds their errors, which is why the corrected effect spans eighteen years
  either way.

So the conditionality of the pooled estimate is genuine, and the direction of the correction
is now anchored at roughly −3 years rather than left open anywhere between zero and −10.
That is the useful half of an answer; the other half needs the experiment.

`examples/protocol_burden.py` reproduces it.

## Identity change is not one direction

Everything above removes a single dedifferentiation axis and calls the remainder retained.
That is rank-one interference cancellation, and the interference is not rank one.

Estimating the subspace from **fifteen independent trajectories** — three
fibroblast-to-iPSC contrasts and twelve endothelial-progenitor-to-iNSC contrasts, different
protocols with different destinations — the directions carry:

| Direction | Variance carried | Cumulative |
| ---: | ---: | ---: |
| 1 | **53.9%** | 53.9% |
| 2 | **30.8%** | 84.7% |
| 3 | 3.9% | 88.6% |
| 4 | 3.1% | 91.7% |

A single axis captures barely half of where reprogramming moves cells. Whatever identity
change is orthogonal to it stays in the residual and is reported as retained rejuvenation.

### The retained estimate collapses with rank

With a leave-donor-out subspace, on the iNSC conversion:

| Rank | Retained | Identity share | Variance kept |
| ---: | --- | ---: | ---: |
| 1 | −19.47 y (−29.46, −9.49) | 79.7% | 55.0% |
| 2 | −10.33 y (−17.94, −2.72) | 131.5% | 85.3% |
| 3 | **−3.68 y (−7.20, −0.17)** | 127.0% | 89.2% |

An identity share above 100% is a warning rather than a result: the identity projection alone
then predicts more year-change than was observed, so the decomposition has stopped being
clean.

### Which rank is right: settled on 656 aged arrays

A subspace of *identity* directions must leave chronological age alone, so removing it from
an independent cohort of untreated people with known ages should barely change how well the
clock tracks age. The largest rank that still preserves the age signal is the largest rank
that is honestly identity.

The cohort for this is `age_reference` (GSE40279): **656 untreated arrays, ages 19–101**,
which took no part in estimating any trajectory. Against it the clock reads **r = +0.9189**.

| Rank | Age correlation kept | Trajectory variance kept |
| ---: | ---: | ---: |
| 1 | 96.6% | 53.9% |
| **2** | **95.8%** | **84.7%** |
| 3 | 81.2% | 88.6% |
| 4 | 77.3% | 91.7% |
| 8 | 76.4% | 97.1% |

**Rank 2.** Ranks 1 and 2 leave the age signal essentially untouched; rank 3 is where the
subspace starts absorbing the very thing being measured, costing 14.6 points of age
correlation for 3.9 points of extra trajectory variance. `adjudicate_subspace_rank`
implements this and returns rank 2 on these data.

### The adjudicated estimate

At the chosen rank, with a leave-donor-out subspace:

**Retained −10.33 y (−17.94, −2.72), p = 0.0123; identity share 69.8%.**

This **restores** the earlier figure rather than refuting it: the original rank-1 analysis
reported −11.48 y (−19.86, −3.09) with an identity share of 70%, and the adjudicated rank-2
analysis gives −10.33 y with 69.8%. The two agree closely, and the earlier withdrawal of that
estimate was premature.

!!! note "A correction to the identity shares above 100%"

    The 131.5% and 127.0% shares that prompted the withdrawal were an artifact of averaging
    *per-donor ratios* rather than taking the ratio of means. A donor whose total change is
    near zero makes its own ratio explode and poisons the average. On the ratio of means the
    shares are **43.1%, 69.8% and 89.2%** for ranks 1, 2 and 3 — no pathology, and nothing
    above 100%.

### What this does give you, before any experiment

`subspace_identifiability` needs **no treated samples**. Given a clock and a protocol's
trajectory it reports how much of the clock survives cancelling the identity subspace out of
it — \(w_{\text{eff}} = (I - UU^\top)w\) — and flags when too little is left:

```python
from rejuvenatekit import identity_subspace, subspace_identifiability

subspace = identity_subspace(profiles, trajectories=..., cpgs=..., rank=2)
report = subspace_identifiability(clock, subspace)
report.identifiable  # False when the clock cannot separate the two effects
print(report.verdict())
```

For Horvath against these trajectories, **98.3% of the weight survives at rank 1 and 95.5% at
rank 8** — the clock is nearly orthogonal to the identity subspace, so the decomposition is
well posed even though the rank is not pinned down.

This does **not** contradict identity change dominating the measured effect. The clock's
overlap with the subspace is ~1.9% by norm, while a full conversion moves a cell **83% of its
total displacement** along that subspace. A small overlap times an enormous displacement is a
large apparent effect. Surviving fraction measures *identifiability*; it does not measure
*magnitude*, and reading either as the other is a mistake in both directions.

## One call instead of sixteen

A reprogramming verdict in this package took sixteen composed calls in the right order, out
of 222 exported names. That is a research artifact, not a tool, and it matters for a
specific reason: **every error made while building these analyses was an error of
composition, not of mathematics.**

Scaling a projection into years globally when the clock is non-linear. Building a
dedifferentiation axis from samples it then judges. Comparing two groups that differed in
age rather than treatment. Trusting a clock whose slope against age was negative. Each
produced a confident, well-formed, entirely wrong number, and none was caught by a p-value,
because none of them makes a p-value look unusual. A laboratory assembling the same chain
will make the same mistakes.

So `assess_reprogramming_experiment` composes the chain once, in the order that is correct,
and **returns no estimate when a precondition fails** rather than one with a caveat a reader
may not reach:

```python
from rejuvenatekit import assess_reprogramming_experiment

result = assess_reprogramming_experiment(
    profiles,
    treated_columns=...,
    control_columns=...,
    donors=...,
    ages=...,
    clock=clock,
    resolution=resolution,
    name="transient mRNA reprogramming",
    comparator_is_protocol_matched=False,
)
print(result.verdict())
```

On the published transient series this reproduces the sixteen-call analysis exactly —
−3.57 years (−6.36, −0.78), p = 0.0192 — and attaches the conditions to the result itself.

The guards, in the order applied:

0. The profiles must **be beta values**, and the clock's readings must be plausible ages.
1. The clock must not **read backwards** against age.
2. The arms must be **matched on age** — a real test for unpaired designs; declared as
   structural for paired ones rather than run and presented as if it had bite.
3. The axis must **exclude the donor** it judges, at both endpoints.
4. Years must be converted **anchored at each donor's** own linear predictor.
5. The contrast must be **clustered at the donor**.
6. The interval must carry the **attenuation bracket**.
7. An **untreated comparator** must be declared, with the false-positive rate it implies.

### Guard 0 exists because this module failed its own first test

Handed a matrix that was not beta values, the first version returned **−7.95 years across
eight donors, 95% interval (−13.41, −2.48), p = 0.0109**: resolved, well formed, and drawn
from readings whose implied ages were around eight hundred years. Every other guard passed,
because every other guard assumed the input was methylation.

A lab feeding in unnormalised intensities, M-values, or a transposed matrix would have
received that same confident number. Writing the guard also surfaced a bug in
`compare_group_balance` shipped one commit earlier: it compared explained against observed
as a *signed ratio*, so an age gap predicting +26 years against an observed −1.2 scored
−21.7 and read as unconfounded — exempting the worst case there is. It now compares
magnitudes.

## Arrays are not people: a census of what the field actually has

Three times while building this package I asserted that some dataset did not exist, and twice
I was wrong, because I had reasoned from the series already collected rather than searching.
So here is the search, written down so the claim can be checked instead of trusted.

One question of every candidate series: **how many distinct people**, as opposed to how many
arrays?

| Series | Arrays | Named people | Lines | Key used |
| --- | ---: | ---: | ---: | --- |
| GSE49053 | 244 | 0 | 0 | (none recorded) |
| GSE44430 | 207 | 0 | 2 | cell line |
| GSE56851 | 192 | 0 | 4 | cell line |
| GSE60924 | 181 | 0 | 1 | cell line |
| GSE252045 | 130 | **16** | 0 | donor_id |
| GSE159297 | 112 | 0 | 2 | cell line |
| GSE165179 (Gill) | 96 | 2 | 0 | donor age (years) |
| GSE42448 | 70 | 0 | 0 | (none recorded) |
| GSE295849 | 60 | **12** | 0 | genotype |
| GSE139085 | 60 | 7 | 0 | donor id |
| GSE40909 | 25 | 0 | 13 | cell line |
| GSE142439 (Sarkar) | 16 | **8** | 0 | individual |

**Fifteen of twenty series record no human identifier at all.** The largest by array count has
244 arrays and no recorded donor; the next has 207 arrays and two cell lines.

Arrays accumulate through passages, clones, timepoints and replicates, and a claim about human
ageing generalises over none of those. Reading array counts as study sizes is the easiest way
to overstate what this field has shown, and it is why every estimate in this package is
clustered by donor before it is reported.

**The gap, now documented rather than asserted:** no public series pairs a non-reprogramming
control arm with ten or more donors.

### Four wrong numbers before the right one

Each of these produced a confident figure before being caught, and they are recorded because
the same mistakes are easy to make when reading this literature:

1. Matching `line` as a substring made `loring pipeline sample id` look like a donor field,
   reporting a per-array identifier as **25 donors** — the headline figure at the time.
2. **A cell line is not a person.** That series' 13 `cell line` values are a mix of cell types
   and established lines, two of them embryonic stem lines. Lines now have their own column
   and are never reported as donors.
3. A bare `except Exception` reported a bug in the script — a tuple unpacked to the wrong
   width — as twenty unreachable series. Only network errors are tolerated now.
4. `\bdonor\b` does not match `donor_id`, because an underscore is a word character, so a
   16-donor cohort read as **zero**. Keys are now split into alphabetic tokens.

A series flagged by its line count rather than a human identifier still needs reading by hand
before its number means anything. `examples/donor_census.py` reproduces the table.

## The pooled transient estimate, and the bound that outweighs it

Neither published transient study settles the question alone. Gill has the comparator that
matters — a failed-to-reprogram arm — but five donors, and ends unresolved. Sarkar has eight
donors paired within cell type and resolves, but compares against untreated cells. Pooled at
donor level they cross the ten-donor threshold:

| | Estimate | 95% CI | p | n |
| --- | ---: | --- | ---: | ---: |
| Gill (matched comparator) | −4.06 y | (−8.96, +0.85) | 0.083 | 5 |
| Sarkar (untreated comparator) | −2.52 y | (−4.42, −0.62) | 0.016 | 8 |
| **Pooled** | **−3.11 y** | **(−4.91, −1.32)** | **0.0026** | **13** |

The between-study difference is −1.54 y (SE 1.94, Welch p = 0.46). No detectable
heterogeneity — which at five and eight donors is weak evidence of similarity rather than
strong evidence. It permits pooling; it does not justify it.

**Attenuation.** Thirteen samples cannot pin a slope, so Horvath's gain measured on 656
independent arrays is used instead (0.797). Correction divides by a slope below one, so it
moves the estimate *away* from zero: **bracket (−3.11, −3.90) y**. That slope is measured on
blood and applied to fibroblasts and endothelial cells, so both ends are carried rather than
one being called the answer.

**And then the comparator, which dominates both.** Sixty-two per cent of the pooled donors
compare against untreated rather than protocol-matched cells, and Gill measured that choice
as worth −3.35 y on its own arrays. If that carries across, the pooled estimate falls to
**−1.05 y**.

So the honest range is **(−1.05, −3.90) y**, and its lower end does not exclude zero.

The resolved pooled estimate is real but **conditional**: it holds if the untreated comparator
is not inflating those eight donors, and the one measurement available says such comparators
do inflate.

### The constraint has moved

Thirteen donors was enough to resolve the effect and is not enough to characterise it. The
binding constraint is no longer sample size — it is design. A transient-reprogramming study
with a failed-to-reprogram or vehicle arm **and** ten or more donors would settle in one
experiment what neither published study settles together.

That study does not exist, and per [the design page](what-would-settle-it.md) it is not an
expensive one. It is the single most valuable experiment this analysis identifies.

`examples/pooled_transient_estimate.py` reproduces the table.

## Transient reprogramming: the retained component, resolved

The Gill analysis above ends unresolved at five donors. GSE142439 clears the bar at eight,
because its design is tighter: every donor gives a treated and an untreated sample of the
*same cell type*, so the contrast is paired within donor rather than pooled across arms.

It is also the right intervention. Sarkar's protocol delivers the factors as mRNA —
non-integrating and transient, the same family of perturbation as Gill's transient arm rather
than a conversion to another cell type. And it publishes chronological ages, which the
neural-conversion series does not.

The series ships the authors' own DNAm age per sample, so the pipeline can be checked against
published numbers before being trusted. Absolute ages differ by about three years, because
this reads raw betas rather than BMIQ-normalised ones — but that offset cancels within a pair,
and **the paired means agree to a fifth of a year** (−3.40 y published against −3.57 y here).

| Component | Estimate | 95% CI | p |
| --- | ---: | --- | ---: |
| Authors' own clock | −3.40 y | (−6.16, −0.63) | 0.023 |
| Total | −3.57 y | (−6.36, −0.78) | 0.019 |
| Identity | −1.05 y | (−2.13, +0.03) | 0.055 |
| **Retained** | **−2.52 y** | **(−4.42, −0.62)** | **0.016** |

**Axis progress is +0.009.** The cells barely dedifferentiate — matching the 0.001 measured on
Gill's transient arm — which is exactly what separates this from a conversion protocol.

And yet that one per cent carries **roughly a third of the total**. The fibroblast-to-iPSC
axis is long, so a small move along it is worth more clock years than its size suggests. That
is the whole reason to decompose rather than read the clock directly, and it is the clearest
demonstration of it in this package.

There is no dedifferentiated endpoint in this series, so the axis is **borrowed** from the
Gill series — a different study on a different platform. `borrowed_axis_bias` exists for that,
and the cosine against the clock is reported so the borrowing is visible rather than implicit.

### What it does not establish

**The comparator is the honest weakness.** "Normal" means untreated, not vehicle-treated or
failed-to-reprogram, and [the comparator section](#reprogramming-or-the-protocol-the-test-nobody-runs)
measured that choice as worth about a third of an apparent effect. Part of this −2.52 y may be
the protocol rather than the reprogramming, and no reanalysis of this series can tell.

Neither cell type resolves alone (n = 4 each: fibroblasts −1.70 y, p = 0.13; endothelial
−3.34 y, p = 0.09), so the pooled result depends on both.

The clock's slope against age here is +0.698 on eight samples over a 22-year window — positive,
so not inverted, but far too weak to pin. No gain correction is applied, and since correction
divides by a slope below one, **−2.52 y is a floor on magnitude**.

Eight donors is also under the ten [the design page](what-would-settle-it.md) asks for at this
effect size. This resolved because the paired design is tight, not because the study was well
sized — which is itself the design lesson: pairing within donor buys more than adding donors to
an unpaired comparison.

`examples/mrna_transient_verdict.py` reproduces it.

## A resolved split, at last: twelve donors instead of five

Everything above ends unresolved, and [the design page](what-would-settle-it.md) says why:
five donors where ten were needed. GSE295849 has **twelve**, each with its own day-0
baseline. It is the first series here where the donor constraint is not binding, and the
answer changes accordingly.

The intervention is not transient OSK. It is conversion of blood cells to induced neural
stem cells, and the authors report epigenetic de-aging. That makes it the sharpest available
test of this package's central claim, because the confound is maximal and undeniable: the
cells really do become another cell type, and Horvath's clock reads progenitor states at
about zero years whatever the donor's age. Movement toward the new identity *is* movement
toward clock zero.

The series supplies the one thing the split needs — an identity endpoint that is not the
treated cells. Small-molecule neural progenitors reach the same destination by a different
route, so the axis runs blood → progenitor, **built leaving out each donor it is applied
to**. Nine of the twelve contribute progenitor arrays, so an all-donor axis would be fitted
partly to the samples it then judges, which manufactures retained years from nothing.

| Converted endpoint | Total | Identity | **Retained** |
| --- | ---: | ---: | ---: |
| All 12 donors | −37.70 y (−54.39, −21.01) | −26.22 y (−36.38, −16.07) | **−11.48 y (−19.86, −3.09)**, p = 0.012 |
| 9 adult baselines | −50.06 y (−62.49, −37.63) | −34.40 y (−39.88, −28.91) | **−15.66 y (−25.40, −5.92)**, p = 0.006 |

**All three components are resolved**, and the identity share is stable at 69–70 per cent
across both readings.

**The de-aging is real and most of it is not rejuvenation.** About seven tenths is the cells
becoming a different cell type, which this clock scores as young by construction. The
remaining three tenths is resolved and excludes zero — the first retained estimate in this
package that does.

It is resolved because twelve donors is past the threshold of ten, not because the effect is
large or the clock is good. That is the design page's prediction coming true on the first
dataset that satisfied it.

### What it does not establish

This is neural-stem-cell conversion, not transient OSK, so it does not answer the question
the Gill analysis asks. No donor ages are published, so there is no gain correction and no
resolution check; by the [positive control](#does-any-of-this-find-a-real-effect) an
uncorrected estimate understates by 23–42 per cent, which makes −11.5 y a floor on magnitude
rather than a point value. And Horvath's clock is applied here far outside the cell types it
was fitted on — the within-donor pairing and the identity projection are what make that
tolerable, not an assumption that the clock behaves normally off-distribution.

Three donors have baselines near one year, where the anti-log compresses hard enough that a
large negative change is arithmetically impossible; that is why the table reports the nine
adult baselines separately, and the effect is larger there.

`examples/insc_conversion_verdict.py` reproduces it. Note that the series ships its matrix
as three files, which is why the registry now pins multi-part series.

## In vivo OSK: a grid of brackets instead of a refusal

Earlier this page reports that no in vivo estimate is published from GSE190665, because six
tissue clocks fail the resolution check. That is the right default and the wrong final
answer. Resolution is what licenses reading a contrast *in years*; it is not needed to ask
whether a contrast differs from zero, and where the slope is too small to divide out the
observed and over-corrected estimates bracket the truth.

The mouse series is also the one place where the donor constraint that blocks the human
corpus is not binding — it carries many animals per tissue. And it has a comparator worth
more than the one used before: **WT Treated (+Dox)** are wild-type animals given
doxycycline, so they receive the drug and express no transgene. That is the in vivo analogue
of a failed-to-reprogram arm. Both protocol-matched comparators are now carried:

| Comparator | Isolates |
| --- | --- |
| 4F Control — transgene, never dosed | the drug plus induction |
| WT Treated (+Dox) — dosed, no transgene | induction, given the drug |

**Four of the twelve cells are withheld before anything is tested.** The Liver and Spleen
clocks have *negative* slope against age (−0.766 and −0.499) — they read backwards. A
contrast read through an inverted clock has its **sign reversed**, not merely its scale
shrunk, so a negative reading there means the tissue got *older*. Neither the observed value
nor a corrected one is interpretable at any sample size, so those cells are excluded from the
grid and from the multiplicity correction rather than printed without a bracket.

`ClockResolution.reads_backwards` reports this, and `resolves_the_window` is false whenever
it is true. That second part was a genuine bug until now: an inverted clock whose
age-acceleration spread happened to be small passed the spread test and was certified as
resolving its window. It cannot — no sample size rescues a sign error.

The eight interpretable cells, ranked by raw p, with Holm and Benjamini–Hochberg over those
eight:

| Tissue | Comparator | Treated | Control | Observed | p | Holm | BH | Slope | Bracket |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Skin | transgene, no dox | 10 | 7 | −0.356 y | 0.021 | 0.165 | 0.165 | 0.278 | −1.28 to −0.36 |
| Muscle | transgene, no dox | 11 | 5 | −0.237 y | 0.045 | 0.318 | 0.182 | 0.737 | −0.32 to −0.24 |
| Lung | dox, no transgene | 6 | 2 | −0.123 y | 0.208 | 1.000 | 0.380 | 0.678 | −0.18 to −0.12 |
| Lung | transgene, no dox | 10 | 6 | −0.141 y | 0.235 | 1.000 | 0.380 | 0.678 | −0.21 to −0.14 |
| Muscle | dox, no transgene | 6 | 2 | −0.236 y | 0.237 | 1.000 | 0.380 | 0.737 | −0.32 to −0.24 |
| Kidney | transgene, no dox | 11 | 6 | −0.071 y | 0.427 | 1.000 | 0.490 | 0.206 | −0.35 to −0.07 |
| Skin | dox, no transgene | 5 | 2 | −0.185 y | 0.428 | 1.000 | 0.490 | 0.278 | −0.67 to −0.19 |
| Kidney | dox, no transgene | 6 | 2 | −0.081 y | 0.644 | 1.000 | 0.644 | 0.206 | −0.39 to −0.08 |

**Nothing survives either correction.** Zero of eight at 0.05. Only two of the twelve clocks
resolve their window at all.

!!! warning "The direction below was the instrument, not the biology"

    These clocks are fitted on the experiment's own control animals, which span about a year
    inside a two-year lifespan — far too narrow. [Refitting them on a lifespan
    reference](#the-same-grid-with-a-real-instrument) removes the directional pattern
    entirely: four estimates positive, four negative. The sign test reported in the next
    paragraph does not survive a clock that tracks age, and should not be read as a hint.

**What the per-cell tests miss.** Every interpretable point estimate is negative. Against the
transgene-matched comparator all six tissues were negative before the inverted ones were
removed (sign test p = 0.031; p = 0.125 across the four forward-running clocks, which is the
figure to quote). Tissues share animals and the two comparators share the treated arm, so
these are anti-conservative and belong in the "pattern, not result" column — but a reader
deserves to see them rather than eight independent nulls.

**The binding constraint is identifiable:** the dox-matched arm has two animals per tissue.
The transgene-matched comparator has five to seven, and that is where both of the smallest
p-values sit. Unlike the human corpus, this constraint is fixable — it wants more WT+Dox
animals, not a better clock.

The honest summary: effects of hundredths to a third of a year against a two-year lifespan,
consistently negative in direction, none established, and a third of the readout discarded
because the clocks behind it run backwards. `examples/in_vivo_osk_grid.py` reproduces the table.

## The clock that predicts age best is not the clock that measures interventions best

The section above concludes that per-array clock precision is the lever. That invites the
obvious test: build a better clock and see what it buys. A ridge clock was fitted on the
age reference over the 18,711 probes it shares with the Gill arrays, and both clocks were
then measured on **the same replicate pairs of the same fibroblast material**.

| Clock | Probes | Age MAE | Slope | Technical SD | **SD / slope** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Horvath multi-tissue | 353 | **4.77 y** | 0.797 | 12.81 y | 16.08 y |
| wide ridge clock | 18,711 | 6.99 y | 0.613 | **3.68 y** | **6.00 y** |

Horvath predicts chronological age considerably better and measures a contrast **2.7 times
worse**. That is not a paradox, it is the matched-filter arithmetic: per-array noise goes as
‖w‖σ while signal goes as wᵀd, so spreading the same age sensitivity across more probes
improves the ratio. Fitting for a tight age prediction concentrates weight on few probes and
does the opposite.

The two objectives are different and the field selects on the wrong one. `contrast_precision`
measures the right one:

```python
precision = contrast_precision(
    contrasts,
    replicate_pairs=pairs,
    slope=resolution.slope,
    probes=len(clock.coefficients),
    clock=clock.name,
)
precision.precision  # years, comparable across clocks
precision.arrays_relative_to(other)  # 2.7x precision means 7x fewer arrays
```

A slope read off a *subset* of a clock's probes describes a different clock, so it makes the
comparison meaningless — the age reference's 20,000-probe prefix carries only eight of
Horvath's CpGs, and reading its slope there gives 0.011 instead of 0.797.

### Two bottlenecks, and only one of them is the clock

Here is the result that matters, and it corrects the section above. Reading Gill's transient
arm with the better instrument gives *wider* intervals, not narrower:

| Clock | Comparator | Estimate | 95% CI | p |
| --- | --- | ---: | --- | ---: |
| Horvath | untreated control | −10.65 y | (−25.01, +3.71) | 0.086 |
| Horvath | failed to reprogram | −6.44 y | (−22.13, +9.25) | 0.220 |
| wide ridge | untreated control | −10.71 y | (−30.73, +9.31) | 0.148 |
| wide ridge | failed to reprogram | −9.46 y | (−33.69, +14.77) | 0.235 |

A 3.5× reduction in per-array noise buys nothing, because a donor-level interval computed
from three donor means is dominated by **between-donor** variation, which no instrument
touches. The within-donor residual that blocks the dose-response is 100% technical; the
between-donor standard error that the published existence claims rest on is not.

So the lever depends on the question:

| Question | Binding constraint | What to buy |
| --- | --- | --- |
| does a dose-response exist? (mechanism) | per-array clock noise | a better clock — 2.7× precision is 7× fewer arrays |
| does the effect exist at all? (existence) | between-donor variation | **more donors; the clock is irrelevant** |

My earlier statement that the budget belongs in a clock rather than a cohort was half right,
and this is the half it missed. Three donors is the binding constraint on every existence
claim in this corpus, and no analysis, correction or instrument can repair it — which is the
structural reason nothing here resolves.

## What the published corpus can establish, taken together

The preceding sections analyse one arm each. The question a funder or a reviewer asks is
different: across the public human data, analysed as the sections above say it must be,
what retained rejuvenation can be established at all? Three changes from the published
analyses: comparators that received the same protocol, axes rebuilt with the donor under
test excluded, and donor-level clustering with t intervals.

The continuous arm turns out to carry the cleanest design in the corpus. Its SSEA4+ and
CD13+ fractions come from the same donor, the same day and the same culture, differing only
in whether the cell entered the reprogramming trajectory — so the protocol is identical on
both sides of the contrast, which is exactly what an untreated control cannot offer.

| Arm | Comparator | Donors | Estimate | 95% CI | p |
| --- | --- | ---: | ---: | --- | ---: |
| continuous | CD13+, same culture | 4 | −1.96 y | (−4.36, +0.45) | 0.081 |
| transient | failed to reprogram, same run | 3 | −5.13 y | (−17.63, +7.37) | 0.220 |

**The comparator is worth most of the published effect.** Decomposing the same 13 treated
arrays twice: −10.27 y against untreated controls, −6.91 y against protocol-matched cells.
The paired difference is −3.35 y (95% CI −6.82 to +0.11, p = 0.057 across arrays; −3.36 y,
p = 0.125 clustered on donor). Because this is paired *within* the treated samples it is
the best-powered quantity in the corpus, and it still does not quite resolve — but the point
estimate says a third of the reported effect is the protocol, not reprogramming.

**The two arms are not independent studies.** Donors O1 and O2 appear in both, at the same
donor age — a check I should have run before pooling them, and did not. A random-effects
meta-analysis over the arms violates independence on top of having two studies, so the
correct unit is the donor: each unique donor contributes one estimate, averaged over
whichever arms it appears in, and the corpus becomes one sample of donors.

| Donor | Age | Retained |
| --- | ---: | ---: |
| O1 | 53 | −1.18 y |
| O2 | 53 | −1.78 y |
| O3 | 38 | −10.94 y |
| Y1 | 29 | −3.42 y |
| Y2 | 35 | −2.96 y |

**Donor-level pooled estimate: −4.05 y, 95% CI (−8.96, +0.85), p = 0.084, n = 5 donors.**
That is the single best estimate the public human corpus supports. O3 is a clear outlier
carrying most of it; the other four lie between −1.18 and −3.42 y.

For contrast, pooling the *arms* as if they were independent gives a point estimate of
−2.30 y, with DerSimonian–Laird at (−4.23, −0.37) and Hartung–Knapp at (−14.80, +10.20).
Both are inadmissible here, and they disagree about whether the effect is resolved, which is
what a two-study pooling buys. The example prints them for that reason.

### The two statements the corpus supports

1. The best available estimate is **−4.05 y (−8.96, +0.85)** over five donors. The interval
   includes zero and **excludes anything larger than about nine years**, so published
   figures of twenty to thirty years lie outside it. The large numbers come from comparing
   against untreated cells and from not clustering on donor.
2. **No published human arm, alone or pooled, resolves such an effect at donor level.**
   Five donors at four distinct ages, all from one laboratory, is the whole of the public
   human evidence.

Those two together are the actionable result. They say the direction of the field's claim
survives correct analysis while its magnitude does not, and they say the deciding experiment
has not been run. The section above sizes it: ~200 arrays per donor at this clock's
precision, or 52 at twice the precision.

## Usage

```python
from rejuvenatekit.reprogramming import (
    LinearClock,
    clock_exposure,
    contrasts_from_frame,
    dedifferentiation_axis,
    recommend_induction_window,
    summarize_retained_rejuvenation,
)

clock = LinearClock(
    name="Horvath multi-tissue",
    coefficients=tuple(coefficients.items()),  # CpG -> weight, e.g. from biolearn
    intercept=0.696,
    transform="horvath_anti_log",
)
axis = dedifferentiation_axis(
    profiles,  # CpG-by-sample methylation frame
    origin_columns=parental_fibroblasts,
    target_columns=ipsc_lines,
    cpgs=clock.cpgs,
    replicate_pairs=control_replicates,  # for the attenuation correction
)
print(clock_exposure(clock, axis, reference_profile=profiles[parental_fibroblasts].mean(axis=1)))

contrasts = contrasts_from_frame(
    clock,
    axis,
    profiles,
    [{"treated": "O1_d15_SSEA4", "control": "O1_d15_CD13", "unit": "O1", "duration": 15}],
)
report = summarize_retained_rejuvenation(contrasts, clock=clock.name, axis=axis.name)
window = recommend_induction_window(contrasts, maximum_axis_progress=0.1)
```

To project out several confounders at once:

```python
from rejuvenatekit.reprogramming import (
    contrasts_from_frame_subspace,
    identity_subspace,
    summarize_subspace_contrasts,
)

subspace = identity_subspace(
    profiles,
    directions=[
        {"name": "pluripotency", "origin": parental_fibroblasts, "target": ipsc_lines},
        {"name": "vector exposure", "origin": untreated, "target": failed_to_reprogram},
    ],
    cpgs=clock.cpgs,
    replicate_pairs=control_replicates,
)
contrasts = contrasts_from_frame_subspace(clock, subspace, profiles, pairs)
report = summarize_subspace_contrasts(contrasts, clock=clock.name, subspace=subspace.name)
```

For a clock that is not linear, and for the noise budget:

```python
from rejuvenatekit.reprogramming import (
    CallableClock,
    decompose_contrast_counterfactual,
    retained_noise_budget,
)

neural = CallableClock(name="AltumAge", cpgs=tuple(model_cpgs), predict=model.predict)
contrasts = [
    decompose_contrast_counterfactual(
        neural,
        subspace,
        control=profiles[pair["control"]],
        treated=profiles[pair["treated"]],
        label=pair["treated"],
        unit=pair["unit"],
    )
    for pair in pairs
]
budget = retained_noise_budget(clock, subspace, contrasts, replicates_per_profile=2)
```

`examples/reprogramming_identity_adjusted.py` runs the whole reanalysis above, streaming
the two GEO matrices and keeping only the clock CpGs. RejuvenateKit does not ship clock
coefficients; pass them from `biolearn`, `pyaging` or the clock's own publication.

## What this does not do

- **The algebraic route assumes a linear clock.** Clocks with no weight vector go through
  `decompose_contrast_counterfactual` instead, which needs no linearity but does need the
  counterfactual profiles to be states the clock was trained to read.
- **Named directions need reference samples.** `identity_subspace` handles several at once,
  but each needs its own, and one shorter than assay noise is refused rather than estimated.
  `control_subspace` lifts that requirement at the price of conservatism: a real effect lying
  along a direction the controls also move in is removed with the confounder, so its retained
  estimate is a lower bound. It also needs enough control arrays for the order selection to
  be stable, which this dataset does not quite have.
- **It cannot certify safety.** Low axis progress means the clock drop is not explained by
  movement toward pluripotency in methylation. It is not evidence about residual
  transgene expression, karyotype or tumourigenicity.
- **It needs a reference transition.** Without parental and fully reprogrammed samples on
  the same platform, there is no axis to project onto.
