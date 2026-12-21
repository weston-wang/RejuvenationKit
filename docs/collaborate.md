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
