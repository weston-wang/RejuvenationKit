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
- many-to-one (Dunnett) comparisons with shared-control allocation planning; and
- data-quality checks.

The genome-resource modules (annotations, enrichment, networks, variants, sequence embeddings) are
experimental. No external group has yet applied the package to its own study. That is the most
important gap.

## Needed before routine use on real studies

These are ordered by how often they block a real preclinical aging analysis.

1. **Clustered designs.** Mice share cages and litters; dogs share clinics. Treating them as
   independent overstates precision. This needs random-effect or cluster-robust variants of the
   treatment-effect and combination analyses, and cluster-aware design planning.
2. **Survival and time-to-event endpoints.** Lifespan and healthspan studies end in survival
   curves. This needs log-rank and Cox analyses for multi-arm and factorial designs, restricted
   mean survival time, and power planning for them.
3. **External validation.** Apply the package to at least one completed intervention study with
   the group that ran it, and publish the comparison with their original analysis, whatever it
   shows.

## Project

- **Release.** Publish to PyPI under `rejuvenatekit`, archive releases on Zenodo for a DOI, and
  publish the documentation site.
- **Methods note.** Revise the [draft](https://github.com/weston-wang/RejuvenationKit/blob/main/paper/methods-note.md)
  with outside statistical review, then submit it.
- **Experimental modules.** Either validate the genome-resource modules to the standard of the
  core, or move them to a separate package so the core stays small.

If you run preclinical aging studies and one of these gaps blocks you, open an issue describing
the design. Priorities follow real studies.
