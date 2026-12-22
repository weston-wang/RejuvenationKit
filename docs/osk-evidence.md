# Retained rejuvenation after OSK/OSKM: the state of the evidence

This page is the synthesis. [Rejuvenation or dedifferentiation](reprogramming.md) carries the
derivations and the audit trail, in the order the work happened; this one states what four
independent datasets collectively show, what is excluded, and what would settle the rest.

**The question.** Reprogramming factors lower methylation-clock readings. Does any of that
survive once the cells stop being pushed toward pluripotency — that is, is there *retained*
rejuvenation, or only identity change wearing a clock's units?

## What four datasets show

| System | Design | Estimate | Excludes |
| --- | --- | ---: | --- |
| Human fibroblast → iPSC, sorted fractions | SSEA4 vs CD13 from the same cultures | −1.69 to +2.24 y, by estimator | large effects only |
| **Mouse 4F in vivo** | 7 months dox, 13v13 age-matched animals, 6 tissues | **+0.013 y (−0.121, +0.148)** | **> 0.25 y at 97% power** |
| Human neurons, OSK | OSK vs tTA in the same cultures, 12 pairs | +0.942 y (−1.035, +2.919) | > 3 y at 87% |
| Mouse OSKM in vivo, transient | 2 weeks after one cycle, 3 tissues | −6.8 to +22.9 weeks, n.s. | signs disagree |

Four systems, two species, two factor sets, in vivo and in vitro, three different estimators.
**None shows retained rejuvenation.** Point estimates straddle zero and most are positive.

The strongest single statement available: **seven months of doxycycline in 4F mice produces no
retained epigenetic rejuvenation detectable at the tenth-of-lifespan scale.**

!!! note "What this is not"

    This is not evidence that reprogramming does nothing. Clock readings do drop; functional
    benefits reported elsewhere are not addressed here at all. The claim is narrow: the
    *methylation-clock* component that survives identity correction is small or absent, at the
    resolutions these experiments reach.

## Four ways to manufacture a positive result

Each was found by producing it, then destroying it. Each is now refused by the library.

| Error | What it produces | Guard |
| --- | --- | --- |
| Scoring controls on an axis they defined | **81% of a real age gap**, at p = 0.016; **100% false positives** against a known-zero ground truth | `assert_axis_excludes_scored_samples` |
| Counting arrays as animals | 18.3% false positives; SE halved | `assert_one_row_per_subject` |
| Age-imbalanced comparator arms | +0.44 y "accelerated aging" at p = 0.049 | `check_arm_balance` |
| Reading a clock without identity correction | −13.30 y at p = 0.0018 | `fit_identity_blind_clock`, `require_relevant_subspace` |

Each is reproducible from simulation with **no treatment effect whatsoever**, via
`python paper/reproduce.py` (table 12):

| Stage | Bias | False-positive rate |
| --- | ---: | ---: |
| Naive circular axis | −0.392 | **100%** |
| Leave-one-out only | 0.053 | **67.2%** |
| **Disjoint control group** | −0.000 | **5.8%** |

!!! danger "Leave-one-out fixes the bias but not the error rate"

    Each leave-one-out axis shares all but one of the same animals, so the scores are mutually
    correlated and their variance is understated. Only a control group **disjoint** from the axis
    reaches nominal. The corrected GSE156557 figures on this page used leave-one-out, so their
    intervals are optimistic — which does not change the conclusion, since they were
    non-significant already and a wider interval only strengthens that. **Checked rather than
    assumed:** redone over every disjoint split of the five old controls, liver gives −3.9 to
    −5.3 weeks (p = 0.68–0.76), pancreas +8.7 to +12.9 (p = 0.56–0.64) and spleen −6.9 to −9.0
    (p = 0.68). The conclusion holds, and pancreas's borderline p = 0.055 dissolves — it was
    itself an artefact of the optimistic interval.

The first is the one most worth knowing: *"define an aging signature from young versus old, then
show the treatment moves toward young"* is a standard published analysis, and when the defining
controls are also scored on the signature, it produces four fifths of a lifespan's apparent
rejuvenation from noise alone.

## What the methods contribute

- **Identity subspaces.** 85–90% of the in vitro contrast lies in the differentiation subspace;
  **0.1% of the in vivo contrast** lies in the tissue-identity subspace. The machinery
  discriminates rather than removing everything regardless — which is why the nulls mean
  something.
- **Identity-blind clocks.** Constraining the fit so \(U^{\top}w = 0\) exactly, rather than
  projecting afterwards. A freshly fitted ridge clock puts 35–40% of its weight norm inside the
  identity subspace; Horvath sits near 2%.
- **Widened nulls.** Basis error floored the combined SE at 1.18 y and capped power near 70%.
  Widening the null to cover the subspace's own uncertainty cut basis error 70% for 0.66 y of
  clock accuracy.
- **Shared-slope clocks.** One weight vector across tissues with per-tissue intercepts rescued
  four of six mouse clocks, including one that ran *backwards*, and tightened the in vivo bound
  from 0.5 y to 0.25 y.

## Running the correct analysis

`assess_in_vivo_experiment` is the guarded entry point for the in vivo layout, so none of the
four errors has to be rediscovered:

```python
from rejuvenatekit import assess_in_vivo_experiment

result = assess_in_vivo_experiment(
    readings,  # array -> clock reading, on the age scale
    animals=animals,  # array -> the animal it came from
    ages=ages,  # animal -> age
    treated=treated,  # which animals were treated
    name="4F, 7 months dox",
    calibration_source="in-experiment slopes",
)
print(result.verdict())
```

The calibration that feeds it comes from `calibrate_in_experiment`, which measures each
stratum's slope on untreated samples of known age from the same experiment rather than borrowing
a reference value — the 4F slopes were 1.05–1.28× their reference counterparts, so reference
de-attenuation over-corrected, and switching took the standard error from 0.076 to 0.065. It
refuses a stratum whose reference samples span too little age (a slope fitted across a narrow
range is mostly noise) and names the ones that run **backwards**, since one mouse clock did and
a contrast read with it comes back sign-reversed.

`assess_in_vivo_experiment` averages within animal before anything else, checks the arms for age balance and cuts the
comparator to the overlapping range when they differ, refuses rather than guesses when matching
leaves too few controls, records where the calibration came from instead of assuming it, and
reports via `excluded_above()` the smallest effect the design would actually have caught — so a
null is never read as absence.

!!! success "The library path was checked against the analysis it was built from"

    The real 4F data run through these three functions — `fit_shared_slope_clock`,
    `calibrate_in_experiment`, `assess_in_vivo_experiment` — reproduces the scratchpad analysis
    exactly: **+0.013 y (−0.121, +0.148), p = 0.8388, SE 0.065**, with all six strata resolving
    (slopes 0.935–1.012, r 0.997–1.000), the comparator automatically restricted to a 0.01 age
    gap, and 0.211 y detectable at 90% power. `tests/test_in_vivo_pipeline.py` keeps that path
    under CI against a planted effect, since the data itself is not in the repository.

For the in vitro layout, `assess_reprogramming_experiment` plays the same role and additionally
requires an adjudicated, relevant identity subspace.

## What would settle it

For the in vitro question, about **eight donors** with sorted fractions against a subspace pinned
by public differentiation data reaches ~90% power at a three-year retained effect. Both arms are
needed — more donors for the contrast, more independent trajectories for the subspace — because
[either alone saturates](reprogramming.md#widening-the-null-removes-the-power-ceiling).

For the in vivo question, the 4F design already excludes effects above a tenth of lifespan.
Pushing below that needs more animals, not better methods: at 13 per arm the SE is 0.065 y and
the design is animal-limited, not clock-limited.

See [What would settle it](what-would-settle-it.md) for the full treatment.

## Reproducing any of it

| Claim | Script |
| --- | --- |
| In vivo bound, final form | `examples/shared_clock_validation.py` |
| Shared-slope clock | `examples/shared_slope_invivo.py` |
| Circular axis | `examples/circular_age_axis.py` |
| Human neuron replication | `examples/osk_neuron_replication.py` |
| Identity discrimination | `examples/invivo_identity_share.py` |
| Animal-level correction | `examples/invivo_animal_clustered.py` |
| Pipeline power | `examples/pipeline_power.py` |

!!! warning "Standing caveats"

    Public data only, no experiment run here. The mouse reference carries no animal identifier,
    so its clock's cross-validation could not be clustered by animal (measured at ~12% optimistic
    against held-out animals). SH-SY5Y is a neuroblastoma line. Every in vivo figure comes from
    one strain and one protocol. Several headline numbers on this page replaced earlier ones from
    the same work — the audit trail is in
    [Rejuvenation or dedifferentiation](reprogramming.md), and treating the current figures as
    provisional until checked by someone outside this work is the right posture.
