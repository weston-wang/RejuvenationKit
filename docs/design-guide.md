# Designing multi-arm and combination studies

This guide is for teams running preclinical aging or gene-therapy studies with several arms:
single agents, combinations, doses or vector lots, usually measured repeatedly in small numbers of
mice or dogs. Each section states a design decision, the number behind it, and the RejuvenateKit
function that implements the analysis. Every number below was computed with the package or
checked against statsmodels.

## 1. Decide the primary question before the first animal

"Each treatment against control", "is the combination better than either agent alone" and "is the
combination more than additive" need different contrasts and very different sample sizes. Write
the primary contrast, the endpoint, its scale and the analysis model into the protocol. Treat
every other comparison as secondary, with its multiplicity handled explicitly.

## 2. Size combination studies for the interaction

Animals needed for 80% power at a two-sided α of 0.05, with effects in residual standard
deviations:

| Effect size (SD) | Treated vs control, per arm | 2 x 2 interaction, per cell |
|---:|---:|---:|
| 0.5 | 64 | 127 |
| 1.0 | 17 | 32 |
| 1.5 | 9 | 15 |
| 2.0 | 6 | 9 |

The interaction contrast has standard error \(2\sigma/\sqrt{n}\), against \(\sigma\sqrt{2/n}\) for
a two-arm comparison. It needs about twice the animals per cell and four times the total. A study
sized for the single-agent effects will usually be unable to say anything about synergy.

```python
from rejuvenatekit import TwoByTwoDesignConfig, recommend_two_by_two_design

plan = recommend_two_by_two_design(
    TwoByTwoDesignConfig(
        interventions=("gene_a", "gene_b"),
        target_interaction=1.0,
        residual_standard_deviation=1.0,
        expected_dropout_fraction=0.15,
    )
)
```

The planner uses exact noncentral-t power. A normal approximation under-recommends animals at
small cell sizes; see [combination analysis](phase-4-combinations.md).

## 3. Shared controls: allocate more, and never correlate fold changes across arms

When k treatment arms are each compared with one control group, the most precise allocation gives
the control group about √k times as many animals as each treatment arm. For a fixed 60 animals
with four treatment arms, the best split is 10 per treatment arm and 20 controls.

```python
from rejuvenatekit import compare_arms_to_control, recommend_shared_control_allocation

recommend_shared_control_allocation(total_animals=60, treatment_arms=4)
# 10 per arm, 20 controls: 10% lower variance per comparison than 12 in every group

result = compare_arms_to_control(
    {"gene_a": gene_a_values, "gene_b": gene_b_values, "combination": combo_values},
    control_values,
)
```

`compare_arms_to_control` uses Dunnett's procedure (computed by `scipy.stats.dunnett`) and gives
simultaneous intervals. Separate t-tests of four arms of eight animals against twelve controls gave
at least one false positive in 16.5% of simulated null studies at α = 0.05; Dunnett's procedure
gave 5.2%.

Dunnett's procedure assumes independent observations, and a cage-housed study does not supply
them. With a true null, four arms, one shared control and cage effects, the animal-level
comparison calls at least one arm significant 10.5% to 17.7% of the time at a nominal 5%. Pass
`clusters` and `control_clusters`, one label per observation, and the comparison is made on cage
means: 4.3% in the same simulation (table 15 of `paper/reproduce.py`, 600 studies a row). With
equal cage sizes that is exact rather than approximate, since cage means are independent within an
arm, and it is slightly conservative at these cage counts, which is the right direction to err in.
The cost is the usual one: the effective sample size becomes the cage count, so plan in cages
([cage-randomized designs](cage-design.md)).

A shared control also links the arms' results. Fold changes computed against the same control
animals share that control's noise and correlate at about r = 0.5 when neither treatment does
anything. In public mouse liver data, this artifact inflated the apparent similarity of five
lifespan interventions from a true mean r of 0.07 to an apparent 0.24
([reanalysis](gse131754-concordance-reanalysis.md)). If cross-arm similarity is a study goal,
either give each arm its own controls or estimate similarity with
`genomics.concordance.intervention_concordance`, which removes the shared-control term.

## 4. With 3–8 animals per arm, trust t intervals, not percentile bootstraps

Percentile bootstrap intervals for a group difference cover 81% at three animals per arm and 91%
at eight, against a nominal 95%. RejuvenateKit's treatment-effect and signature contrasts use a
variance-corrected bootstrap with Welch t intervals, which covered 95–97%.

## 5. Randomize within blocks and analyze the way you randomized

If animals are randomized within litters, cohorts, sites or shipment batches, pass those blocks
to the analysis:

```python
from rejuvenatekit import RandomizedTreatmentEffectEvaluator

report = RandomizedTreatmentEffectEvaluator(config).evaluate(
    study,
    baseline=baseline_visit,
    follow_ups=(month_3, month_6),
    treated_subject_ids=treated,
    control_subject_ids=controls,
    randomization_strata=block_of_each_animal,
)
```

Permuting labels within blocks matches the actual randomization. In simulation with a 1.5 SD block
effect and eight animals per arm, it held a 5% false-positive rate and had 25% power, against 4%
power for an unrestricted permutation test. Holm-adjusted p-values across follow-up visits are
reported alongside the per-visit p-values.

## 6. Keep handling variables from aligning with treatment

Site, vector lot, operator, assay plate and sequencing run must not line up with arms or visits.
Once they do, no analysis can separate biology from handling.
[`examples/gene_therapy_confounding.py`](https://github.com/weston-wang/RejuvenationKit/blob/main/examples/gene_therapy_confounding.py)
shows a canine gene-therapy study that looks complete but is uninterpretable for this reason.
`qc.BaselineLongitudinalQC` flags these overlaps before the analysis starts.

## 7. Using aging clocks as endpoints

- **Fit age acceleration on controls or baselines only.** Fitting the clock-on-age line through
  treated samples understated a true −2-year effect by 38% in single-arm pre-post designs and by
  50% when arms differed in age ([clock integration](clock-integration.md)).
- **Do not call a clock a validated surrogate from its correlation with age or mortality.** What
  matters is whether an intervention's effect on the clock predicts its effect on healthspan or
  survival. Showing that takes many independent intervention–outcome pairs: about 40 for a
  likely demonstration even when the surrogate is excellent
  ([surrogate validation](surrogate-validation.md)). Until then, report clock changes as
  mechanistic secondary endpoints.

## 8. Lifespan endpoints

Prespecify a restricted-mean-survival horizon and compare arms by restricted mean survival time,
not only by a hazard ratio. Interventions that act late, or whose curves converge, violate the
proportional-hazards assumption behind a single hazard ratio. Restricted mean survival time is in
days, and its 2 x 2 interaction answers directly whether a combination added more lifespan than
its parts. Record cage and litter identifiers and pass them as `cluster_column`; treating cage-mates as independent cut interval coverage to 86–88% in simulation. Stratify by site or batch with `compare_survival_to_control_stratified`: in the ITP's C2011 cohort, male control lifespan differed by about 125 days between sites ([ITP reanalysis](itp-lifespan-reanalysis.md)). With 10–15 animals per arm, use the corrected t intervals in `survival`: textbook
normal intervals covered 91–93% at nominal 95% ([lifespan and survival](survival.md)).

## 9. Staged programs: repeat a single agent, not the control

When single agents and the combination run in different cohorts, every cross-cohort comparison
passes through the arms the cohorts share. The precision of any contrast can be computed exactly
from the allocation ([staged and multi-cohort designs](design-graphs.md)). Suppose cohort 1 ran
control, A and B. Running the combination in cohort 2 beside A gives the same interaction
precision as one concurrent 2 x 2. Running it beside a fresh control gives twice the variance.

For lifespan, size each sex separately. With ITP control lifespans, a 10% extension needs about
80 female mice per arm for 80% power, and far more males
([lifespan and survival](survival.md)).

## Checklist

- [ ] Primary contrast, endpoint, scale and model written in the protocol.
- [ ] Sample size computed for the primary contrast; for combinations, the interaction.
- [ ] Shared control group enlarged by about √k.
- [ ] Randomization blocks recorded and passed to the analysis.
- [ ] Site, lot, plate and run balanced across arms and visits.
- [ ] Clock reference line fitted on controls or baselines only.
- [ ] Lifespan horizon prespecified, within follow-up in every arm; each sex sized separately.
- [ ] For staged programs, the combination's cohort includes a single-agent arm.
- [ ] Multiplicity across visits and secondary endpoints handled.
