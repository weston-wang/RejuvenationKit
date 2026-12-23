# Working with research teams

RejuvenateKit is most useful applied to a real study. If your group runs preclinical aging,
longevity or gene-therapy studies, these are the analyses we can run with you. You receive the
code and outputs, so the results can be checked and rerun.

## Before animals are enrolled

- **Sample size for the question you care about.** For a combination, that is the interaction,
  not the single-agent effects. For lifespan, it uses your own colony's control lifespans
  (`simulate_lifespan_power`).
- **Allocation for shared controls.** Several arms against one control group should give the
  control group about √k times the animals per arm (`recommend_shared_control_allocation`).
- **Staged and multi-site programs.** The design graph gives the precision of every planned
  comparison and identifies the arm to repeat across cohorts (`design_graph`).
- **Confounding checks.** Site, vector lot, plate and run are checked against treatment and visit
  before the schedule is fixed.

## After a study is complete

- **Lifespan reanalysis** by restricted mean survival time, stratified by site, with the
  combination additivity contrast ([ITP example](itp-lifespan-reanalysis.md)).
- **Multi-arm comparisons** with the correct multiplicity and shared-control handling.
- **Biomarker and clock endpoints** with leakage-safe age acceleration, and an honest assessment
  of what the data can and cannot say about surrogacy.
- **Molecular concordance between interventions**, with the shared-control artifact removed
  ([GSE131754 example](gse131754-concordance-reanalysis.md)).

## If a clock is one of your endpoints

A clock returns one number, and five separate analyses here found cases where it moved for a
reason other than the one it would be read as
([the argument in one place](reading-clock-evidence.md)). These checks are cheap, and each needs
something from the design rather than from the analysis:

- **Is the change along the aging direction, or off it?** Two drugs in one published cohort give
  nearly identical clock reductions (−0.129 and −0.123); decomposing each effect against its
  tissue's aging direction separates them, and in the direction the independent lifespan evidence
  points. Needs: a young control group, and arrays from more than one tissue.
- **Rejuvenation, or compression toward a drug-specific state?** An aged-treated-against-aged-control
  design cannot tell these apart. Needs: **a young treated arm** — the cheapest addition to such a
  study, and almost nobody includes one (`assess_intervention_direction`).
- **Reset or subtraction?** Whether subjects keep their ordering decides whether a reduction is
  age removed or a move to a shared destination. Needs: a paired before-and-after reading per
  subject (`classify_age_change`).
- **Where does your protocol sit on the reset curve?** The reset is a sigmoid, so duration is not a
  dose across the transition. Needs: a methylation time course on the system you actually intend to
  use (`fit_reset_kinetics`).
- **Chip and batch.** Reporting sentrix identifiers with the arrays is what let the strongest result
  here survive a within-chip paired control. Most deposited datasets omit them, and the analyses
  that need them cannot be done afterwards.

If you are planning a study with a clock endpoint, the young treated arm and the chip identifiers
are the two things that cost almost nothing now and cannot be recovered later.

## What we need

- **Data.** A de-identified, public or simulated dataset with the same structure as your study:
  subjects, arms, sites or cohorts, visit times and endpoints. Unpublished data never needs to
  appear in a public issue.
- **Plan.** The decision the analysis should inform, and any prespecified analysis plan.

## How results are handled

- Analyses are prespecified with you before outcomes are examined.
- Every number in a report is produced by a script you can run.
- Negative and inconvenient results are reported as they are. Two methods we built and tested
  are documented as not working ([methods note](https://github.com/weston-wang/RejuvenationKit/blob/main/paper/methods-note.md),
  section 4).

To start, open a
[study-evaluation request](https://github.com/weston-wang/RejuvenationKit/issues/new?template=study-evaluation.yml)
describing the design, or contact the maintainer through GitHub.
