# Lifespan and survival endpoints

Lifespan studies end in survival curves. `rejuvenatekit.survival` compares arms by **restricted
mean survival time (RMST)**: the area under the Kaplan–Meier curve up to a prespecified horizon τ,
equal to the mean lifespan counted only up to τ.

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

## Choosing the horizon

Choose τ in the protocol, before unblinding. It must lie within follow-up in every arm: if the
last animal in an arm was censored before τ, the survival curve is undefined there and the
function raises an error. A τ near the control group's 75th–90th percentile lifespan usually
keeps most of the information while every arm is still observed.

## Small-sample accuracy

The textbook RMST variance divides by n. With 10 animals, its 95% normal intervals covered 88% of
simulated truths. RMST variances are therefore multiplied by n/(n−1), and contrasts use
Welch–Satterthwaite t intervals. In simulation with Weibull lifetimes and uniform censoring, the
results were:

| Animals per arm | Textbook z interval | Corrected t interval |
|---:|---:|---:|
| 10 | 91% | 94–96% |
| 15 | 92% | 94% |
| 20 | 94% | 96% |

The 2 x 2 interaction interval covered 95% at 15 and 25 animals per arm.

## Checks

- RMST point estimates match lifelines to 10⁻⁶.
- Log-rank p-values are computed by scipy.
- Standard errors match the simulated sampling variability.

See `tests/test_survival.py`.

## Limitations

- **Independence.** Animals are assumed independent. Cage or litter effects need clustered
  methods, which are not yet implemented.
- **Horizon.** RMST answers a question up to τ only. It says nothing about survival beyond the
  horizon.
- **Planning.** Power planning for RMST and log-rank endpoints is not yet included; simulate the
  planned design with `combination_survival_interaction` until it is.
