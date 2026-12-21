# Cage-randomized designs

When treatment is given in food or water, it is assigned to whole cages. Cage-mates share diet,
microbiota, handling and rack position, so their outcomes are correlated. Planning as if every
mouse were independent overstates power.

## The mechanism

With \(m\) mice per cage, \(G\) cages per arm and intraclass correlation \(\rho\), the variance of
an arm mean is

\[
\operatorname{Var}(\bar y) = \frac{\sigma^2\,[1 + (m-1)\rho]}{G\,m}.
\]

The factor \(1 + (m-1)\rho\) is the design effect. As \(m\) grows the variance approaches
\(\sigma^2\rho/G\): beyond a few mice per cage, only more cages add precision. The analysis also
has \(2G-2\) degrees of freedom, not \(2Gm-2\), which matters when there are few cages.

## Cages needed for 80% power, 1 SD effect, two-sided α = 0.05

| ρ | Mice per cage | Cages per arm | Mice per arm |
|---:|---:|---:|---:|
| 0.0 | 1 | 17 | 17 |
| 0.1 | 2 | 10 | 20 |
| 0.1 | 4 | 7 | 28 |
| 0.3 | 2 | 12 | 24 |
| 0.3 | 4 | 9 | 36 |
| 0.3 | 8 | 8 | 64 |

At ρ = 0.3, eight mice per cage need almost four times the animals of independent housing, and
only one fewer cage than four per cage. Estimate ρ from pilot or historical control data
housed the same way, and plan for the upper end of its plausible range.

## Usage

```python
from rejuvenatekit.cage_design import recommend_cages_per_arm

design = recommend_cages_per_arm(
    animals_per_cage=4,
    standardized_effect=1.0,  # difference / animal-level SD
    intraclass_correlation=0.3,
)
print(design.cages_per_arm, design.animals_per_arm, round(design.power, 3))  # 9 36 0.824
```

Power is exact for a two-sample t test on cage means with equal cage sizes under normality. It
matched 20,000-study simulations within 0.5 percentage points. Analyse the study the same way:
pass cages as `randomization_clusters` to the
[randomized treatment-effect evaluator](randomized-treatment-effects.md), or as `cluster_column`
to the [survival](survival.md) functions.
