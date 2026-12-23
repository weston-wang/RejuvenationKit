# What limits detection, and what does not

Seven adaptive estimators were tried on the mouse 4F multi-tissue data. None beat a ridge clock
with plain averaging across tissues. The failures were not random, and the pattern matters more
than any one of them: **four of the seven failed for the same reason, too few animals to estimate
anything adaptively**, and signal-processing theory says in advance when that will happen.

This page records what was tried and what it cost, so the next person does not spend the time
again.

## The seven

### 1. MVDR across tissues

Six tissues from one animal are a six-element sensor array, and averaging them is delay-and-sum
beamforming — optimal only when the noise is white and equal across sensors. The
minimum-variance distortionless-response weights `w = C⁻¹1 / (1ᵀC⁻¹1)` are optimal for any noise
covariance, with an array gain over averaging of `(1ᵀC1)(1ᵀC⁻¹1)/J²`.

Measured in sample, the gain looked like **4.56×** in variance. Measured out of sample it was not
there at all:

| rule | in-sample SD | held-out SD | real gain |
| --- | ---: | ---: | ---: |
| equal average | 0.0234 | 0.0223 | 1.00× |
| inverse-variance | 0.0185 | 0.0215 | 1.08× |
| MVDR, shrink 0.5 | 0.0154 | 0.0223 | 1.00× |
| MVDR, shrink 0.2 | 0.0131 | 0.0239 | 0.88× |
| **MVDR, full** | **0.0109** | **0.0260** | **0.74×** |

In-sample variance falls monotonically as shrinkage drops; held-out variance *rises*. Full MVDR
finished **26% worse than the average it replaced**.

!!! warning "The textbook threshold was too permissive here"

    Reed–Mallett–Brennan puts the SINR loss of a sample-matrix-inversion beamformer at about
    `(K + 2 − J)/(K + 1)`, the 3 dB point near `K ≈ 2J`. At 11 animals and 6 tissues it predicts
    only **2.34 dB**, which passes — and MVDR still lost. `adaptive_processing_affordable` reports
    the predicted loss but gates on the measured rule, two snapshots per channel.

### 2. Diagonal whitening

`w = s/σ²` per CpG is the optimal detector when noise is independent across CpGs. Methylation
noise is not: quiet CpGs are quiet together. Dividing by individual variances loads up on a few
correlated directions whose noise then adds coherently. Held-out RMSE went **0.408 → 0.440 y**,
no better than weighting by the sign of the slope alone.

### 3. Factor-model noise nulling

The correlated-noise fix is a factor model `Σ = BB' + D`, and Woodbury turns its inverse into
diagonal whitening minus a projection onto the leading noise factors — subspace interference
cancellation, with noise directions in place of identity. On held-out arrays from the same
reference cohort it looked excellent: RMSE **0.415 → 0.126 y**, a 10.8× variance reduction,
monotone in the number of factors nulled.

It did not transfer. Trained on the reference cohort and read on the 4F experiment:

| filter | calibration slope | contrast SE |
| --- | ---: | ---: |
| **ridge (λ=1)** | 0.975 | **0.0302** |
| ridge (λ=50) | 0.701 | 0.0491 |
| factor-nulled k=40 | 0.891 | 0.0380 |
| factor-nulled k=80 | 0.925 | 0.0334 |

The noise directions of the reference cohort are not the noise directions of the experiment.
Nulling the wrong interference costs array gain — training-data mismatch, the classic adaptive
beamforming failure.

### 4. Reference-channel cancellation

If reprogramming were tissue-restricted, an animal's untreated tissues would measure its own
epigenetic offset and cancel it, as an adaptive noise canceller does with a reference channel.
Predicting each tissue from the animal's other five, leave-one-animal-out, gave **negative R²
on four of six tissues** and a pooled variance gain of **0.55×**. Eleven animals cannot support
five predictors.

### 5. An energy detector on dispersion

A deterministic shift is detected by its mean; a response that helps some animals and harms
others carries no mean at all and shows only in the variance. Detection theory calls the second
an energy detector, and nothing in this literature applies one. The mouse data looked promising:
**variance ratio 11.6× at p = 0.048**, with the mean difference at p = 0.41.

It did not survive. Dropping the two most extreme treated animals gave 4.09× at **p = 0.32**, and
the three animals of one age group read −0.167, −0.150 and −0.063 — the two most extreme treated
animals and the most extreme control, together — while the next age group sat at −0.002. That is
a batch offset, not treatment heterogeneity. `dispersion_test` ships with the jackknife that
caught it, and `assert_batch_not_confounded` refuses the layout that allowed it.

### 6. Per-sample reliability from the residual

Projecting 12,518 CpGs onto one age axis discards everything orthogonal to it, and the size of
that residual ought to say whether the projection was trustworthy for that array. Its sample
support is the CpGs inside one array, so none of the cohort-size problems apply. It carries
almost no information: **r = 0.066** against the absolute error, and weighting by it bought
**1.02×**.

### 7. Probe selection to separate age from identity

In vitro, 85–90% of the reprogramming effect lies in the identity subspace, so the signal and the
confound are nearly collinear and only the orthogonal remainder is interpretable as age. Since
collinearity depends on which CpGs are measured, probes could be chosen to maximise the angle
rather than to minimise age error. For mouse tissue identity there was nothing to gain: a ridge
clock fitted on within-tissue slopes already sits at an **identity share of 0.001**, and selecting
for separation only cost accuracy (held-out MAE 0.115 → 0.142 y).

## How many channels are actually there

Every estimator above was judged against the **nominal** channel count: six tissues, 12,518
probes. Correlated channels do not each count as one, and the eigenvalues of the noise
covariance say how many there are. The participation ratio, `(ΣΛ)²/ΣΛ²`, is the number of
equally-sized channels carrying the same total variance.

| measurement | nominal | independent | redundancy |
| --- | ---: | ---: | ---: |
| Six mouse tissues, 11 animals | 6 | **2.76** | 2× |
| Reference liver probes | 12,518 | **10.2** | **1,230×** |

A 12,518-probe array measures about ten independent things. That is the single number behind
most of the failures: diagonal whitening weights each probe on its own variance, which
overstates the evidence roughly **1,230-fold**, and reference-channel cancellation tried to fit
five predictors into two effective channels.

!!! success "Conditioning, not snapshot count, is what predicted the MVDR failure"

    Reed–Mallett–Brennan counts snapshots against nominal channels, and at 11 animals and 6
    tissues it passed. The eigenvalues say why that was wrong. MVDR's weights are `C⁻¹1`, which
    puts weight `1/λ` on each eigendirection, so **77.1%** of the inverse's weight lands on the
    *smallest* eigenvalue — the direction 11 animals estimate worst. Condition number 109.6.

    That mechanism reproduces the measured ordering, which the snapshot rule could not:

    | weighting | worst-direction share | held-out SD |
    | --- | ---: | ---: |
    | full MVDR | 77% | 0.0260 |
    | shrink 0.2 | 48% | 0.0239 |
    | shrink 0.5 | 26% | 0.0223 |
    | plain average | — | 0.0223 |

    `effective_channel_count` reports this share and refuses inversion above one half, which is
    exactly the case where MVDR lost. Where shrinkage fixes it, the returned value is verified
    rather than asserted — on these six tissues, 10%.

!!! warning "The ratio does not set a factor count"

    It is tempting to null as many factors as there are independent channels. The data refuses:
    on the same reference arrays, nulling **80** factors beat nulling **8** (held-out contrast
    error 0.0334 against 0.0705). The participation ratio measures where the noise *variance*
    sits, not how many directions carry structure, so a factor count taken from it would have
    picked the worse end. The package reports the ratio and does not recommend a count.

## Rejuvenation or an unnatural state, tested in vivo

Epigenetic age is reported as a **scalar** — one matched-filter output from 12,518 channels. A
scalar cannot distinguish a move backward along the aging axis from a move to a state no natural
age occupies, and those are the two competing readings of reprogramming. Detection theory
separates them: project the treatment effect onto the subspace the natural cohort spans and
measure what is left over. The reference cohort gives 1,621 arrays to define that manifold, so
unlike everything above, the sample support is there.

The naive version of that test gives a strong, significant, and **wrong** answer:

| tissue | manifold rank | reference arrays | distance off manifold | p |
| --- | ---: | ---: | ---: | ---: |
| liver | 138 | 1,119 | +12% | 0.003 |
| muscle | 81 | 228 | +28% | <0.001 |
| kidney | 34 | 123 | +31% | <0.001 |
| skin | 18 | 49 | +45% | <0.001 |
| spleen | 16 | 80 | +73% | <0.001 |

Five tissues, all in the same direction, all significant. It is an artifact. Off-manifold
distance is a **norm**, the manifold is low-dimensional, and isotropic noise therefore lands
mostly off it — so a noisier arm sits further out whatever its biology. The treated arm here is
the one carrying 8–11× the control arm's variance.

!!! danger "Distance is not enough; coherence is the control"

    A real unnatural state is **one direction** every treated subject moves along, so their
    off-manifold residuals correlate with each other. Noise points randomly and does not.
    Coherence is scale-free, so it is not fooled by a noisier arm.

    | tissue | treated coherence | control coherence |
    | --- | ---: | ---: |
    | liver | −0.032 | −0.021 |
    | muscle | −0.040 | −0.010 |
    | kidney | −0.029 | +0.001 |
    | skin | −0.036 | +0.014 |
    | spleen | −0.034 | **+0.094** |

    Treated coherence is **negative in all five tissues and below control in every one**. The
    spleen controls share a direction more than the treated animals do. There is no shared
    state; there is more noise.

`manifold_departure` reports distance and coherence together and calls a departure only when
both hold. On these five tissues it reports none. The wider point is not about this experiment:
"deviation from the healthy manifold" metrics are used across aging research, and a version
built on distance alone is measuring noise.

## The one positive thread, and where it went

The variance budget's refusal pointed at something no one has looked for: the mouse 4F **treated
arm carries 8.4–10.8× the control arm's variance**, which would mean responders and
non-responders rather than a uniform null. That is a more interesting hypothesis than the mean
result, so it was tested in every other dataset available.

| dataset | arms | treated/control variance | reading |
| --- | --- | ---: | --- |
| Mouse 4F in vivo | 9 v 11 | 8.40–10.79× | jackknife-fragile, batch-confounded |
| GSE156557 liver | 5 v 3 | 2.03× | 64th percentile of null |
| GSE156557 pancreas | 5 v 3 | 2.25× | 67th percentile of null |
| GSE156557 spleen | 5 v 3 | 1.62× | 58th percentile of null |
| **GSE147436 neurons** | **12 v 12** | **0.78×** | **narrower, p = 0.65** |

Four of five ratios exceed 1, which looks like a pattern until the null is drawn. With 5 treated
against 3 scored controls the ratio follows F(4,2), whose **median is already 1.21** and whose
75th percentile is 3.23 — so medians of 1.6–2.3 land in the middle of the null, not the tail.
And the only well-powered comparison, 12 against 12 where the null median is exactly 1.0, comes
out at **0.78**, pointing the other way.

The hypothesis is not supported. `dispersion_test` remains in the package because the question is
the right one to ask and nothing else asks it, but it ships with the jackknife, and the answer
here is no.

## What the pattern says

Four failures are sample support, two are model mismatch, one is unnecessary. The limit is not
estimator quality, and a better filter is not what these experiments are short of.

The variance splits roughly **25% between-animal and 75% within-animal**. Averaging more tissues
drives the second term down and never touches the first, so there is a floor no filter reaches.
Only a paired design, in which an animal is its own control, removes it.

!!! danger "Variance components must be checked against the contrast they predict"

    Fitted in sample, the components predicted a contrast error of 0.0118 y where the data showed
    0.0297, and were optimistic by about sevenfold before leave-one-animal-out calibration was
    used at all. `measure_variance_budget` takes the observed contrast error and refuses to be
    used for planning when its own prediction does not reproduce it.

    On the mouse 4F data it refuses, and names why: **the treated arm carries 10.8× the control
    arm's variance**, so a split measured on controls cannot describe that contrast. Dropping the
    batch-confounded age group does not rescue it — the ratio is still 8.4× and the agreement
    0.43. Whether that inflation is a real heterogeneous response or small-sample noise is
    unresolved at this size; the permutation test on it did not survive the jackknife. What the
    tool can say is that planning a cross-sectional design from control variance alone would
    under-price it by more than twofold.

    That same comparison moves the headline split. The 25% between-animal share is itself carried
    by the confounded group: with it removed the share falls to **6%**, so averaging tissues gets
    closer to the floor than the full-cohort number suggests, and the floor is lower than it
    appears. Both figures come from 10–11 animals and neither should be quoted as settled.

## Using it

```python
from rejuvenatekit import (
    adaptive_processing_affordable,
    assert_batch_not_confounded,
    measure_variance_budget,
)

assert_batch_not_confounded(batches, treated)  # before the experiment runs
print(adaptive_processing_affordable(11, 6).verdict())  # average, do not adapt

budget = measure_variance_budget(residuals, observed_contrast_se=0.0297, name="4F")
if budget.trustworthy:
    print(budget.detectable_effect(treated=13, control=13))
    print(budget.detectable_effect(treated=13, control=13, paired=True))
```

Residuals must be out of sample: scored against a calibration that never saw that animal.
