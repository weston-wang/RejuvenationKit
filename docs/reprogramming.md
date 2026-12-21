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
   (\(p\) = 0.079 for the multi-tissue clock). Per-contrast retained estimates scatter with
   SD 15.4 years, so detecting a 10-year retained effect at 80% power needs about 21
   donors. Replicate control profiles alone differ by 3.4 years of Horvath age, so most of
   that scatter is measurement, not biology.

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

`examples/reprogramming_identity_adjusted.py` runs the whole reanalysis above, streaming
the two GEO matrices and keeping only the clock CpGs. RejuvenateKit does not ship clock
coefficients; pass them from `biolearn`, `pyaging` or the clock's own publication.

## What this does not do

- **It assumes a linear clock.** Neural clocks such as AltumAge have no weight vector, and
  the decomposition does not apply.
- **It only projects out directions you can measure.** `identity_subspace` handles several
  at once, but each needs its own reference samples, and one shorter than assay noise is
  refused rather than estimated. A confounder with no reference transition is still
  reported as retained.
- **It cannot certify safety.** Low axis progress means the clock drop is not explained by
  movement toward pluripotency in methylation. It is not evidence about residual
  transgene expression, karyotype or tumourigenicity.
- **It needs a reference transition.** Without parental and fully reprogrammed samples on
  the same platform, there is no axis to project onto.
