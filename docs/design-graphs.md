# Planning staged and multi-cohort studies as graphs

Combination programs rarely run every arm at once. Single agents are tested in one cohort and
the combination in a later one; sites run different subsets; a lifespan program spans years.
Each cohort, site or batch has its own nuisance level. Treatments in different cohorts can then
be compared only through the arms those cohorts share. `rejuvenatekit.design_graph` computes
exactly how precise any comparison will be, before animals are enrolled.

## The model

Treatments are nodes of a graph. Every pair of treatments run in the same cohort is joined by an
edge of weight \(n_g n_h / N\), where \(n_g\) and \(n_h\) are the group sizes and \(N\) is the
cohort total. After eliminating the cohort effects, the information about treatment effects is
the weighted graph Laplacian

\[
L = \sum_{\text{cohorts } b} \left[\operatorname{diag}(n_b) - \frac{n_b n_b^\top}{N_b}\right].
\]

The least-squares estimate of any contrast \(c\), whose weights sum to zero, has variance
\(\sigma^2 c^\top L^{+} c\).

- **Pairwise differences.** For a difference between two treatments this is \(\sigma^2\) times
  the effective resistance between their nodes, read off the graph as if it were an electrical
  network.
- **Estimability.** A contrast is estimable only if the treatments it involves are connected.
  Two cohorts with no shared arm cannot be compared at all.

This is a classical result from the theory of comparative experiments. What the module adds is a
direct, tested way to use it for program planning.

## Verification

- **Against least squares.** On random three-cohort designs, the Laplacian variance equals the
  variance from ordinary least squares with cohort fixed effects to 10⁻⁹. It reduces to
  \(1/n_1 + 1/n_2\) for two groups and to \(4\sigma^2/n\) for a balanced 2 x 2 design.
- **On real data.** For the ITP rapamycin + metformin additivity estimate, the cohort × site design
  graph and the pooled residual SD predicted interaction standard errors of 23.8 days (female) and
  36.2 (male). The [reanalysis](itp-lifespan-reanalysis.md) observed about 22.8 and 34.0.

## What it shows: pair the combination with a single agent, not the control

Suppose cohort 1 tested control, A and B with 20 animals each, and cohort 2 will test the
combination AB plus one more arm. Variance of the interaction estimate, in units of
\(\sigma^2/20\):

| Cohort 2 | Variance | Animals |
|---|---:|---:|
| AB + control | 8 | 100 |
| AB + A | 4 | 100 |
| AB + A + B | 3 | 120 |
| All four arms in one cohort (reference) | 4 | 80 |
| AB alone | not estimable | 80 |

Re-running the control alongside the new combination is the common instinct, and it doubles
the variance. The interaction is (AB − A) − (B − control). With A beside AB in cohort 2, the
first difference is estimated inside cohort 2 and the second inside cohort 1; nothing has to
cross the cohort boundary. With the control beside AB, both differences must be chained through
the two control groups, and that path has twice the resistance.

The same calculation priced the ITP design. A rapamycin-alone arm inside cohort C2011 would have
given the same interaction precision with 720 mice instead of the 992 used by borrowing
rapamycin from cohort C2009, about 27% fewer. It would also have removed cohort differences from
the comparison.

## Usage

```python
from rejuvenatekit.design_graph import CohortAllocation, DesignGraph, interaction_contrast

graph = DesignGraph(
    [
        CohortAllocation(name="cohort1", animals={"control": 20, "A": 20, "B": 20}),
        CohortAllocation(name="cohort2", animals={"AB": 20, "A": 20}),
    ]
)
variance = graph.contrast_variance(
    interaction_contrast("AB", "A", "B", "control"), residual_variance=1.0
)
print(variance * 20)  # 4.0
```

For a real study, set `residual_variance` from pilot data or from earlier cohorts. For lifespan,
use the variance of lifetimes capped at the restricted-mean-survival horizon.

## Limitations

- **Additive cohort shifts.** Cohort effects are assumed to shift every arm equally. If a
  treatment's effect itself differs between cohorts, cross-cohort contrasts are biased in a way no
  allocation can fix. Concurrent arms are the only protection.
- **Common variance.** The residual variance is assumed common across arms. Unequal variances
  change the optimal allocation; supply a conservative value.
- **Pre-specification.** The calculation gives the precision of a prespecified contrast. It does
  not choose the contrast.
