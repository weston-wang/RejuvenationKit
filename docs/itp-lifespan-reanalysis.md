# Reanalysis: lifespan in the NIA Interventions Testing Program

The NIA Interventions Testing Program (ITP) tests candidate lifespan-extending compounds in
genetically heterogeneous UM-HET3 mice at three sites. Each yearly cohort compares several
treatment arms with one shared control group per site and sex. That is the multi-arm,
shared-control design RejuvenateKit is built for. Individual lifespans are public through the
[Mouse Phenome Database ITP portal](https://phenome.jax.org/projects/ITP1).

This page reanalyzes two cohorts with `rejuvenatekit.survival`. It is a methods demonstration. The
ITP's own publications are the primary analyses of these cohorts, and nothing here supersedes
them.

## Data and analysis plan

- **Cohort C2011.** Control, metformin (1000 ppm from 9 months), metformin + rapamycin (1000 and
  14 ppm from 9 months), 17α-estradiol, Protandim and ursodeoxycholic acid: 2,082 mice.
- **Cohort C2009.** Rapamycin alone at 14 ppm from 9 months, with its own controls. Other arms
  are not used here.
- **Files.** Both are downloaded and verified against pinned SHA-256 checksums by
  `rejuvenatekit.datasets.itp`. Mice removed from study are right-censored.
- **Endpoint.** Restricted mean survival time (RMST) by sex, with every comparison stratified by
  site and combined by inverse-variance weights.
- **Horizon.** Fixed from control mice only, before any treated arm was examined: the 90th
  percentile of control lifespan, taking the smaller of the two cohorts and rounding down to
  50 days. This gave 1,050 days for both sexes.
- **Tests and multiplicity.** Each arm is tested with a site-stratified log-rank test. Holm's
  procedure adjusts across the five arms that share the control group.

```bash
python examples/itp_lifespan_reanalysis.py
```

## Results

### Every C2011 arm against the shared control

RMST gain in days, up to 1,050 days, with 95% confidence intervals:

| Arm | Female | Female Holm p | Male | Male Holm p |
|---|---:|---:|---:|---:|
| Metformin + rapamycin | +98.0 (+68.7 to +127.3) | 1.1 × 10⁻⁹ | +101.4 (+57.2 to +145.6) | 3.6 × 10⁻⁵ |
| 17α-estradiol | +12.3 (−17.1 to +41.7) | 1 | +109.9 (+68.2 to +151.7) | 1.9 × 10⁻⁶ |
| Protandim | +6.7 (−24.6 to +38.1) | 1 | +50.8 (+9.4 to +92.2) | 0.049 |
| Metformin | −1.2 (−31.9 to +29.5) | 1 | +41.6 (−0.7 to +83.8) | 0.11 |
| Ursodeoxycholic acid | −17.7 (−52.7 to +17.4) | 1 | +35.6 (−8.6 to +79.9) | 0.11 |

These agree with the pattern the ITP has reported:

- the combination extends lifespan in both sexes;
- 17α-estradiol extends it in males only; and
- metformin alone shows no clear effect.

### Is the combination more than the sum of its parts?

Within C2011, adding rapamycin to metformin gained +100.1 days in females (+64.8 to +135.3) and
+62.2 days in males (+12.1 to +112.2). Rapamycin alone, at the same dose and starting age, gained
+112.5 days in females (+84.5 to +140.5) and +47.9 days in males (+3.7 to +92.1) in C2009.

The departure from additivity is (combination − metformin) − (rapamycin − control). Because the
C2011 control cancels in the first difference, this equals:

| Sex | Departure from additive RMST gains | 95% CI | p |
|---|---:|---:|---:|
| Female | −12.5 days | −57.4 to +32.4 | 0.59 |
| Male | +14.2 days | −52.4 to +80.9 | 0.68 |

The combination's benefit is about what rapamycin alone delivers plus metformin's small or null
effect. The data show no evidence of synergy or antagonism. They also bound it: in females, any
synergy is unlikely to exceed about one month of restricted mean lifespan.

## What the analysis shows about method

- **Site stratification.** Male control mice in C2011 had an RMST of 694 days at UT, 730 at TJL
  and 818 at UM. That spread of about 125 days is larger than most of the treatment effects.
  Female controls ranged only from 854 to 877 days. Stratifying keeps site differences out of the
  treatment contrasts.
- **RMST and log-rank can disagree.** For metformin in males, the RMST gain has nominal p ≈ 0.054,
  but the stratified log-rank p is 0.35. A gain concentrated at particular ages moves the area
  under the curve more than it moves the log-rank statistic. Reporting both, prespecified, avoids
  picking the one that looks better.
- **Many arms share one control.** Five arms against one control is the design where unadjusted
  p-values mislead. Protandim in males is a borderline case: unadjusted it looks clear (p = 0.016),
  and after Holm adjustment it is at p = 0.049.

## Limitations

- **Cross-cohort comparison.** The additivity estimate compares cohorts started two years apart.
  Its interval reflects sampling error only. It cannot account for cohort differences in diet
  batches, husbandry or drug formulation, so treat it as exploratory.
- **Restricted horizon.** RMST describes lifespan up to 1,050 days only, about the 90th
  percentile of control lifespan. Effects on maximal lifespan need a different analysis.
- **Independence.** Cage effects are not modeled; mice are treated as independent within site.
- **Analysis choices.** These choices are ours and differ from the ITP's published analyses, so
  results will not match them number for number.

When using these data, cite the ITP and the Mouse Phenome Database, along with the ITP
publication for each cohort.
