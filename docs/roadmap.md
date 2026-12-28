# Roadmap

## Current state

The core analyses for small multi-arm studies exist, are cross-checked against statsmodels and
scipy, and are calibrated by simulation:

- randomized longitudinal treatment effects;
- factorial and combination analysis, with design planning;
- shared-control concordance;
- surrogate evaluation;
- clock integration and age acceleration;
- evidence fusion;
- latent-state estimation;
- lifespan comparisons by restricted mean survival time, with site stratification and power
  planning;
- design graphs for staged and multi-cohort programs;
- many-to-one (Dunnett) comparisons with shared-control allocation planning; and
- data-quality checks.

The genome-resource modules (annotations, enrichment, networks, variants, sequence embeddings) are
experimental. No external group has yet applied the package to its own study. That is the most
important gap.

## Needed before routine use on real studies

These are ordered by how often they block a real preclinical aging analysis.

1. **Clustered designs beyond lifespan.** Lifespan comparisons, the randomized longitudinal
   treatment-effect evaluator and now the combination-interaction analyses handle whole cages
   or litters: `CovarianceEstimator.CLUSTER_ROBUST` is CR2 with Bell-McCaffrey degrees of
   freedom, measured at 4.2-5.6% false positives where the previous default ran at 8-26%
   ([write-up](cage-design.md)). Factorial sample-size planning now searches over cages too.
   Many-to-one comparisons take `clusters` and compare cage means, measured at 4.3% familywise
   error where the animal-level comparison ran at 10.5-17.7%
   ([design guide](design-guide.md)). The shared-control allocation search counts units rather
   than animals, so it already applies to cages; what it does not yet do is tell you the animal
   count behind a cage allocation or carry the design effect, and unequal cluster sizes are
   handled but only approximately.
2. **Hazard models.** `hazard.fit_cox_model` covers designs that prespecified a hazard ratio,
   with Efron ties, a Lin-Wei sandwich over cages and a Schoenfeld-residual test of the
   assumption the estimand rests on ([write-up](hazard-models.md)). Measuring that test turned
   up the limit worth knowing: at 60 animals it catches a fading effect 18% of the time, so
   passing it is weak evidence and restricted mean survival remains the better estimand where a
   protocol has not already fixed the choice. Stratified baselines, time-varying covariates and
   left-truncation are refused rather than approximated, and are the next thing to add if a real
   design needs them.
3. **Confounders without a reference transition.** The reprogramming decomposition projects
   out any direction with its own reference samples and refuses one shorter than assay noise,
   but a confounder nobody measured is still reported as retained rejuvenation. That is now
   *bounded* rather than conceded: `confounding.bound_unmeasured_confounding` returns the
   smallest hidden direction that would erase the reading, in multiples of the arrays' own
   noise, along with the direction attaining it
   ([write-up](unmeasured-confounding.md)). What remains is the positive half of the problem
   -- naming the direction rather than sizing it. Priors or published culture signatures
   would extend `rank_candidate_confounders`, which currently takes whatever library the
   caller supplies and reports how little of the worst case it covers.
4. **External validation.** Apply the package to at least one completed intervention study with
   the group that ran it, and publish the comparison with their original analysis, whatever it
   shows.

## Tested and not adopted

Two signal-processing ideas were built, tested on real or realistic data, and not added to the
package. Both are documented with reproducible scripts in `paper/explorations/`:

- **Graph Wiener filtering of gene-level effects on a pathway graph.** It did not improve
  agreement between independent estimates.
- **Matched-filter tests across repeated visits.** Under correlated visit noise it barely beat a
  final-visit test.

## Project

- **Release.** Publish to PyPI under `rejuvenatekit` and archive releases on Zenodo for a DOI.
  Both need account-level setup that only a repository owner can do, written out step by step in
  [releasing](releasing.md) and [publishing](publishing.md). The documentation site has a
  workflow and needs one repository setting (*Settings → Pages → Source: GitHub Actions*).
- **Methods note.** Revise the [draft](https://github.com/weston-wang/RejuvenationKit/blob/main/paper/methods-note.md)
  with outside statistical review, then submit it.
- **Experimental modules.** Either validate the genome-resource modules to the standard of the
  core, or move them to a separate package so the core stays small.

If you run preclinical aging studies and one of these gaps blocks you, open an issue describing
the design. Priorities follow real studies.
