# Hazard ratios, and what one is worth

[Lifespan and survival](survival.md) argues for restricted mean survival time, and that
argument has not changed: a hazard ratio assumes the treatment's effect is proportional over
the whole lifespan, which late-acting and converging interventions violate, and it is
reported on a scale nobody can act on. "Treated animals lived 41 days longer within the
first 1,000" is a sentence a programme can use. "Hazard ratio 0.78" is not.

But a protocol that prespecified a hazard ratio has to be analysed as it was prespecified.
Switching estimands after seeing the curves is a worse sin than using the weaker one, so
the package fits the model — and ships the check that decides whether the number means
anything, because a Cox model without that check is the single most common way a survival
result gets overstated.

## What the fit gives you

```python
from rejuvenatekit.hazard import assert_proportional_hazards, fit_cox_model

fit = fit_cox_model(
    times,  # days to death or censoring
    events,  # True for a death
    covariates,  # one row per animal; column names become coefficient names
    cluster=cages,  # one label per animal, where animals share a cage
)
assert_proportional_hazards(fit)
print(fit.coefficients[0].hazard_ratio, fit.coefficients[0].hazard_ratio_interval)
```

Ties are handled by Efron's approximation by default, Breslow on request. Efron is the one
to keep: with deaths recorded to the day, Breslow attenuates the coefficient towards zero,
and the tests measure that rather than assert it.

Stratified baselines, time-varying covariates and left-truncation are not supported.
Accepting those arguments and quietly ignoring them would be worse than refusing them.

## Two independent checks that the fit is right

Neither of these is a restatement of the implementation.

- **The score test is the log-rank test.** At `beta = 0` the Cox score statistic for a
  two-group comparison equals the log-rank statistic, which this package computes
  separately in `survival.log_rank_components` from hypergeometric counts that share no
  code with the partial likelihood. They agree to nine significant figures.
- **Newton finds what a grid search finds.** The maximiser is checked against a brute-force
  scan of the same partial likelihood, and a 4,000-animal study recovers the hazard ratio
  it was simulated with to well inside its standard error.

In CI, where `lifelines` is installed, the coefficient, its standard error and the log
partial likelihood are also checked against `lifelines.CoxPHFitter` on a censored dataset.

## What a hazard ratio is worth in a cage-housed study

Table 16 of `paper/reproduce.py`, 1,000 simulated studies a row, twelve cages of five
animals, nominal 95% intervals:

| scenario | model-based coverage | cluster-robust coverage | PH test rejects |
| --- | ---: | ---: | ---: |
| independent animals | 95.2% | 93.2% | 5.4% |
| cage frailty, SD 0.5 | 85.8% | 92.8% | 6.5% |
| cage frailty, SD 0.7 | 79.8% | 92.4% | 8.2% |

Fitting animals as independent when cage-mates share a frailty gives an interval that
covers 80% of the time while claiming 95%. Pass `cluster` and the Lin–Wei sandwich over
cluster score sums restores it to 92.4%, with `clusters - 1` degrees of freedom in place of
a normal approximation. Note the first row: the robust estimator costs about two points of
coverage when there is nothing to correct, because eleven degrees of freedom is not many.
That is the trade, and it is the right side to be on in a cage-housed study.

## The assumption test is weaker than you want it to be

The same simulation, with a treatment that halves the hazard for an early period and then
does nothing — a textbook proportional-hazards violation:

| design | PH test rejects |
| --- | ---: |
| 60 animals | 18.0% |
| 200 animals | 52.3% |

At the size a preclinical study runs, the test catches that violation less than one time in
five. **Passing this test is weak evidence of proportionality, not good evidence**, and a
hazard ratio from a 60-animal study rests mostly on the assumption rather than on the
check. That is the strongest argument for restricted mean survival time this package has:
RMST needs no such assumption, so it needs no such test, so it does not depend on a test
that preclinical sample sizes cannot run.

The statistic is a score-type test on Schoenfeld residuals: the squared weighted sum of
residuals against transformed time, over its null variance accumulated from the per-event
information (Grambsch and Therneau 1994). It is not identical to R's `cox.zph`, which uses
the scaled residuals and the full covariance, and its size and power above are measured
rather than cited. The global p-value across covariates is a Bonferroni bound on the
smallest, not a chi-square on their sum, because the per-covariate statistics are not
independent.

## When it fails

`assert_proportional_hazards` raises, and names the covariate, its p-value and the
direction of the drift. The honest options at that point are:

1. A restricted mean survival comparison
   ([`compare_survival_to_control`](survival.md)), which assumes nothing about
   proportionality and is on a scale people can act on.
2. A hazard ratio reported separately over prespecified periods, if the protocol allows it.

Reporting one hazard ratio with a caveat attached is not among them. An averaged
non-proportional effect belongs to no period of the study, and the interval around it means
nothing in particular.
