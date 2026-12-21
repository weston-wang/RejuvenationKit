# Lifespan and survival endpoints

Lifespan studies end in survival curves. `rejuvenatekit.survival` compares arms by **restricted
mean survival time (RMST)**: the area under the Kaplan–Meier curve up to a prespecified horizon τ,
equal to the mean lifespan counted only up to τ.

## Command line

```bash
rejuvenatekit lifespan lifespan.csv --time age_days --event died --group group \
    --control Control --strata site --cluster cage --by sex --output report.md
```

`--event` accepts 1/0, true/false or dead/censored. Without `--horizon`, the horizon is the
90th percentile of control lifespans, rounded down to 10.

## Why RMST rather than a hazard ratio

A Cox hazard ratio summarizes the whole curve with one number only if the treatment effect is
proportional over the entire lifespan. Many aging interventions violate this: some act late, and
some curves converge at old ages. RMST makes no proportionality assumption, and it is in units of
time, for example "treated mice lived on average 41 days longer within the first 900 days". It
also lets combinations be judged on the scale that matters:

\[
\text{interaction} = \text{RMST}_{A+B} - \text{RMST}_{A} - \text{RMST}_{B} + \text{RMST}_{\text{control}},
\]

which is the lifespan gain from the combination beyond the sum of the single-agent gains.

## Usage

```python
from rejuvenatekit import combination_survival_interaction, compare_survival_to_control

# Each arm is (times, events): event True for a death, False for a censored animal.
report = compare_survival_to_control(
    {"gene_a": gene_a, "gene_b": gene_b},
    control,
    horizon=900.0,
)
for contrast in report.contrasts:
    print(
        contrast.label,
        contrast.estimate,
        contrast.confidence_interval,
        contrast.adjusted_p_value,
        contrast.log_rank_p_value,
    )

interaction = combination_survival_interaction(
    control=control,
    first=gene_a,
    second=gene_b,
    combination=gene_ab,
    horizon=900.0,
    names=("gene_a", "gene_b"),
)
```

`compare_survival_to_control` reports, for each arm:

- the RMST difference with a t interval;
- a Holm-adjusted p-value across arms; and
- the log-rank p-value, computed by `scipy.stats.logrank`.

## Cages and litters

Mice housed together share an environment, so their lifespans are correlated, and a cage of
four is worth less than four independent mice. `compare_survival_to_control_stratified(...,
cluster_column="cage")` handles this in four ways:

1. It estimates each arm's RMST uncertainty by resampling whole cages.
2. It multiplies that estimate by √(G/(G−1)) for G cages.
3. It uses cages, not mice, for the t degrees of freedom.
4. It weights sites by sample size.

In simulation with two sites, four mice per cage and a cage-level frailty (SD 0.3 on the log
lifespan scale), the coverage of 95% intervals was:

| Cages per arm per site | Animal-level analysis | Cage-clustered analysis |
|---:|---:|---:|
| 4 | 86% | 96% |
| 8 | 88% | 95% |

With no cage effect, the clustered analysis covered 96%. Record cage identifiers in every
lifespan study.

## Choosing the horizon

Choose τ in the protocol, before unblinding. It must lie within follow-up in every arm: if the
last animal in an arm was censored before τ, the survival curve is undefined there and the
function raises an error. A τ near the control group's 75th–90th percentile lifespan usually
keeps most of the information while every arm is still observed.

## Small-sample accuracy

The textbook RMST variance divides by n. RMST variances are therefore multiplied by n/(n−1), and
contrasts use Welch–Satterthwaite t intervals. Coverage of 95% intervals for the difference
between two arms was measured over about 3,000 simulated studies per size, with Weibull lifetimes
and uniform censoring (`paper/reproduce.py`, table 8):

| Animals per arm | Textbook normal interval | Corrected t interval |
|---:|---:|---:|
| 10 | 91.4% | 95.2% |
| 15 | 93.4% | 95.3% |
| 20 | 92.7% | 94.2% |

The 2 x 2 interaction interval covered 95% at 15 and 25 animals per arm.

## Planning a lifespan study

`simulate_lifespan_power` resamples real control lifespans instead of assuming a parametric
curve. A treatment that extends lifespan by a fraction p multiplies every lifespan by 1 + p.
Power is the fraction of simulated studies in which the RMST comparison detects a gain. Using ITP
UM-HET3 controls from cohort C2011 (`examples/lifespan_power_planning.py`), with a horizon of
1,050 days and α = 0.05:

| Extension | Female RMST gain | Female power, 40 / 80 / 120 per arm | Male RMST gain | Male power, 40 / 80 / 120 per arm |
|---:|---:|---:|---:|---:|
| 5% | 33 days | 0.17 / 0.32 / 0.43 | 30 days | 0.09 / 0.12 / 0.18 |
| 10% | 63 days | 0.51 / 0.81 / 0.94 | 58 days | 0.21 / 0.37 / 0.51 |
| 20% | 110 days | 0.95 / 1.00 / 1.00 | 106 days | 0.56 / 0.85 / 0.95 |

Detecting a 10% lifespan extension with 80% power takes about 80 female mice per arm. Male
lifespans in this cohort are more variable, partly because sites differ, so males need far more.
Sex-specific planning matters. Pooled-sex designs inherit the harder case.

## Checks

- RMST point estimates match lifelines to 10⁻⁶.
- Log-rank p-values are computed by scipy.
- Standard errors match the simulated sampling variability.

See `tests/test_survival.py`.

## Limitations

- **Cages and litters.** Animal-level analyses assume independent animals. Pass `cluster_column`
  when animals share cages or litters (see below).
- **Horizon.** RMST answers a question up to τ only. It says nothing about survival beyond the
  horizon.
- **Planning by resampling.** `simulate_lifespan_power` resamples one pool of control lifespans
  and ignores site structure, so it is conservative when sites differ.
