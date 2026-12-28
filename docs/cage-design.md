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

## Combinations: the expensive estimand

A two-by-two interaction adds the variance of four cell means rather than two, so its standard
error is

\[
\operatorname{SE} = 2\sigma\sqrt{\frac{1 + (m-1)\rho}{G\,m}},
\]

twice that of a single-arm contrast at the same cost, on \(4G-4\) cage-level degrees of freedom.
`recommend_two_by_two_design` plans it once `animals_per_cage` and `intraclass_correlation` are
set; the unit it searches over is then the cage, and `cages_per_cell` is the number to order
animals by.

```python
from rejuvenatekit.combinations import TwoByTwoDesignConfig, recommend_two_by_two_design

plan = recommend_two_by_two_design(
    TwoByTwoDesignConfig(
        interventions=("rapamycin", "senolytic"),
        target_interaction=1.0,
        residual_standard_deviation=1.0,
        animals_per_cage=4,
        intraclass_correlation=0.3,
    )
)
print(plan.cages_per_cell, plan.analyzable_subjects_per_cell)  # 16 64
```

Against 32 independently housed animals per cell for the same interaction, that is 64 animals in
16 cages per cell, or 256 animals in the whole study. The interaction is where cage housing hurts
most, and it is the reason to pair a combination with one of its single agents rather than
re-running a control ([design graphs](design-graphs.md)). Compare the single-arm table above:
detecting a one-SD interaction costs about four times what detecting a one-SD main effect does,
because the contrast adds four cell means and each of them is noisier.

## Analysing it: the default is not safe here

The factorial analyses treated animals as independent until this was measured. With a true null
and a real cage effect, the interaction test rejects far more often than it should, and HC3 --
the package's default -- does not help, because the problem is correlation between animals rather
than unequal variance across them.

| cages/cell | animals/cage | ρ | design effect | classical | HC3 | CR2 | CR2 power at 1 SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 0.2 | 1.6 | 12.8% | 11.5% | **5.0%** | 0.38 |
| 8 | 4 | 0.2 | 1.6 | 13.4% | 12.8% | **5.6%** | 0.58 |
| 12 | 4 | 0.2 | 1.6 | 12.8% | 12.3% | **5.0%** | 0.76 |
| 8 | 8 | 0.3 | 3.1 | 25.7% | 25.4% | **5.0%** | 0.61 |
| 20 | 4 | 0.1 | 1.3 | 8.0% | 8.0% | **4.2%** | 0.98 |

2,000 simulated studies per row, nominal 5%, from table 14 of `paper/reproduce.py`. Note that the
over-rejection does not shrink as cages are added: 12 cages per cell are as badly calibrated as 5,
because more animals estimate the same correlated quantity more precisely.

CR2 is the bias-reduced cluster-robust estimator: each cluster's residuals are premultiplied by
\((I - H_{gg})^{-1/2}\) before they enter the sandwich, which is the matrix generalisation of HC2
and reduces to it exactly when every cluster holds one observation (Bell and McCaffrey 2002;
Pustejovsky and Tipton 2018). Plain CR0 is not offered: with the handful of cages a preclinical
study has, it is biased downward in the same direction as the problem it is meant to fix. The
degrees of freedom matter as much as the correction, and are the Bell-McCaffrey Satterthwaite
approximation computed per coefficient (Imbens and Kolesár 2016), typically well below the cage
count, so an interaction gets fewer than a main effect in the same fit.

```python
from rejuvenatekit.combinations import (
    CovarianceEstimator,
    FactorialCombinationAnalysis,
    FactorialCombinationConfig,
)

analysis = FactorialCombinationAnalysis(
    FactorialCombinationConfig(
        interventions=("rapamycin", "senolytic"),
        assignment_mechanism="randomized",
        covariance_estimator=CovarianceEstimator.CLUSTER_ROBUST,
        cluster_attribute="cage",  # read from each Subject's attributes
    )
)
report = analysis.analyze(study, endpoints=endpoints)
print(report.diagnostics.clusters, report.diagnostics.minimum_interaction_degrees_of_freedom)
```

The estimator and the attribute are required together, so a cluster column cannot be declared and
silently ignored. Two guards fire where the design cannot support the inference: a cluster that
coincides with a design cell has unit within-cluster leverage and carries no information about
that cell, and a fit whose effective degrees of freedom fall below two is refused rather than
reported with a meaningless interval.

## What the design and the analysis say to each other

These two halves were built from different mathematics -- an exact noncentral-t power calculation
on cage means, and a sandwich estimator with Satterthwaite degrees of freedom on animal-level
rows. Simulating studies at the planner's assumptions and analysing them with CR2 recovers the
planner's power: 0.383 against 0.384, 0.579 against 0.581, 0.764 against 0.760, 0.592 against
0.609, 0.972 against 0.976 for the five rows above. A design tool that predicts what the analysis
tool achieves is a cross-check; one that does not is a liability.
