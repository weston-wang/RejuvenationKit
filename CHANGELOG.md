# Changelog

All notable changes will be documented here. This project follows Semantic Versioning and the
Keep a Changelog format.

## [Unreleased]

### Added

- **Cox proportional hazards, for the studies that prespecified one.** `rejuvenatekit.hazard`
  fits the partial likelihood by Newton-Raphson with Efron or Breslow ties, and the module's
  position is unchanged: restricted mean survival is the better estimand, but a protocol that
  prespecified a hazard ratio has to be analysed as prespecified, and switching estimands after
  seeing the curves is worse than using the weaker one.
  Two cross-checks, neither a restatement of the implementation: at `beta = 0` the score
  statistic equals the log-rank statistic that `survival.log_rank_components` computes from
  hypergeometric counts sharing no code with the partial likelihood, to nine significant
  figures; and the Newton maximiser matches a brute-force scan of the same likelihood. In CI the
  coefficient, its standard error and the log partial likelihood are checked against
  `lifelines.CoxPHFitter` on censored data.
  Measuring it produced two results worth the module's existence. A 95% interval fitted as
  though cage-housed animals were independent covers **79.8%** of the time under a cage frailty
  of SD 0.7; `cluster` gives the Lin-Wei sandwich over cluster score sums, with
  `clusters - 1` degrees of freedom, and restores 92.4% (table 16, 1,000 studies a row). And the
  Schoenfeld-residual test of proportional hazards, which `assert_proportional_hazards` enforces,
  catches a fading effect only **18%** of the time at 60 animals and 52% at 200 -- so passing it
  is weak evidence of proportionality rather than good evidence, which is the strongest argument
  for restricted mean survival the package has.
  Stratified baselines, time-varying covariates and left-truncation are refused rather than
  silently ignored.
- **Many-to-one comparisons can be made on cage means, which closes the last clustering gap.**
  Dunnett's procedure has been in the package since the first release and is the right answer to
  several arms sharing one control, but it assumes independent observations. With a true null,
  four arms, a shared control and cage effects, the animal-level comparison calls at least one arm
  significant 10.5% to 17.7% of the time at a nominal 5%; on cage means it is 4.3% (table 15,
  600 studies a row). `compare_arms_to_control` now takes `clusters` and `control_clusters`, one
  label per observation, and reports the cage count per arm, whether the cages were equally sized,
  and which unit the comparison was made on. With equal cage sizes the reduction is exact rather
  than approximate, because cage means are independent within an arm; unequal sizes are allowed,
  flagged through `balanced_clusters`, and documented as approximate, since the unweighted cage
  mean is then no longer the minimum-variance estimate of the arm mean.
- **The documentation site has a deployment.** `.github/workflows/docs.yml` builds it strictly on
  every pull request and publishes from `main` to GitHub Pages; it waits on one repository
  setting, which `docs/publishing.md` now names. Fixed while checking that path: the trusted
  publisher table in `docs/publishing.md` gave the repository as `RejuvenateKit`, which is the
  package name rather than the repository name. A publisher registered from that table would
  never have matched, and the failure would have surfaced only at the first real release.
- **Cages reach the combination analyses, which were the last place animals were counted one
  at a time.** The lifespan comparisons and the longitudinal evaluator already resampled whole
  cages; the factorial analyses did not, and the cost was never measured. It is now, and it is
  large: with a true null and a cage random effect, the nominal 5% interaction test rejects
  12.8% of the time at 5 cages per cell and 25.7% with eight animals per cage, and HC3 -- the
  package's own default -- changes nothing, because the problem is correlation between animals
  rather than unequal variance across them. Adding cages does not help either; 12 cages per cell
  are as badly calibrated as 5, since more animals estimate the same correlated quantity more
  precisely.
  `CovarianceEstimator.CLUSTER_ROBUST` with a `cluster_attribute` fixes it at 4.2-5.6%
  (table 14 of `paper/reproduce.py`, 2,000 studies a row). It is CR2 rather than CR0: each
  cluster's residuals are premultiplied by `(I - H_gg) ** -0.5`, the matrix generalisation of
  HC2, which the tests check reduces to HC2 exactly when every cluster holds one observation.
  Degrees of freedom are the Bell-McCaffrey Satterthwaite approximation per coefficient, so an
  interaction gets fewer than a main effect in the same fit, and they are carried on every
  coefficient and interaction as `effective_degrees_of_freedom`. Two guards refuse what the
  design cannot support: a cluster that coincides with a design cell, and a fit left with fewer
  than two effective degrees of freedom.
  Planning follows: `TwoByTwoDesignConfig` takes `animals_per_cage` and
  `intraclass_correlation` and then searches over cages, reporting `cages_per_cell` and the
  design effect, via the new `cage_design.cage_randomized_factorial_power` and
  `recommend_cages_per_cell`. An interaction adds four cell means rather than two, so it costs
  about four times a main effect: a one-SD interaction at four animals a cage and rho = 0.3
  needs 16 cages per cell, 256 animals in all.
  The two halves are built from different mathematics and agree. Simulating studies at the
  planner's assumptions and analysing them with CR2 recovers the planner's power to within
  Monte Carlo error on all five rows, which is a cross-check between the design and analysis
  sides of the package rather than a restatement of either.
- **The unmeasured-confounder caveat is now a number.** Every subspace decomposition on this
  branch ends by conceding that a direction nobody measured is reported as retained
  rejuvenation, and `confounder_sensitivity` could only answer it for a candidate somebody had
  already named and supplied. Nobody supplies one. But the retained term is a fixed linear
  functional of the contrast, `r @ d` with `r = w - U G^-1 U^T w`, so the smallest hidden
  direction that erases a reading has a closed form -- `|r @ d| / ||P_perp r||`, attained along
  `r` projected off the measured directions -- and no search, prior or extra array is needed to
  get it. `confounding.bound_unmeasured_confounding` returns it with the direction attaining it
  and the requirement restated as a share of the movement the subspace leaves unexplained, as a
  multiple of the arrays' own replicate noise, and in years.
  Because the direction comes back, the bound is checkable rather than asserted: table 13 of
  `paper/reproduce.py` injects it at the bounded size 200 times per row and the retained term
  goes to zero, while nine tenths of it leaves exactly a tenth of the effect standing.
  Two findings came out of building it. First, the cheapest confounder is not a forgotten
  biological process but the clock's own weight vector with the measured directions removed, so
  checking named candidates one at a time understates the risk -- in the worked example three
  plausible named directions cover 8.8% of the worst case, which `rank_candidate_confounders`
  reports as `span_coverage`. Second, a direction large enough to erase a quarter-year retained
  claim displaces each CpG by about nine tenths of the array noise, which is invisible per CpG
  and trivial to a reference arm that isolates it: `confounder_detectability` puts a blind
  search at power 0.49 with two animals per arm and 1.00 with three. The published mouse
  reprogramming series runs that arm at two per tissue. The main contrast cannot substitute for
  it at any sample size, which is the comparator result of `docs/what-would-settle-it.md`
  arrived at from the other end.
  `assert_retained_survives_confounding` is the gate, refusing a retained reading that an
  unmeasured direction smaller than the arrays' own noise would erase. Written up in
  `docs/unmeasured-confounding.md`, with `examples/confounder_bound.py` running it end to end
  with no download.
- **The whole gauntlet from the command line.** `rejuvenatekit reprogramming --fit-clock`
  fits a clock on the sample sheet's new `reference` rows (which carry an `age`, and an
  `individual` where several arrays come from one animal) and opens the report with what that
  clock can carry: held-out error over the training range and inside `--window`, the
  age-acceleration spread against the chronological spread, the held-out slope, and the
  smallest detectable shift at 3, 5, 10 and 30 units. It states in words whether the clock
  orders the reference individuals in the window by age, and whether the estimates below are
  on the scale of years or attenuated towards zero by a named factor. A programme no longer
  has to assemble five functions correctly to get the checks that decide whether its result
  means anything.
- **`ClockGain` carries the same inversion flag as `ClockResolution`.** Both are accepted by
  `correct_for_attenuation`, which reads the `slope` field they share, so the refusal already
  covered a negative gain -- verified, with the refusal firing whether or not
  `refuse_below_minimum` is set. But a caller who inspected a gain object directly had no
  flag to read, so `ClockGain.reads_backwards` now exists for parity. Checked at the same
  time, and found already correct: the errors-in-variables correction in
  `dedifferentiation_axis` raises when the subtraction drives the axis norm to zero or below,
  rather than letting `axis_progress` divide by it.
- **The subspace guards moved into the path people actually take.** The three guards above
  shipped as library functions, so the package's own recommended entry point --
  `assess_reprogramming_experiment`, the "one call instead of sixteen" -- knew nothing about
  them. A user following that advice got the donor, comparator and age-balance guards and NONE
  of the subspace protections. A guard that is available but off the default path is one most
  users will never run.
  The entry point now takes an optional `subspace` and `subspace_adjudicated_for`, and blocks
  when: a subspace arrives without the trajectory count its rank was adjudicated for, since a
  rank taken on trust cannot be checked; that count disagrees with the set the subspace was
  built from; the subspace shares fewer than two CpGs with the clock, so the projection cannot
  be applied at all; or the identity share falls below 50%. The relevance object is carried on
  the result either way, as a new `relevance` field.
  Most important for anyone reaching for this first: calling it WITHOUT a subspace still
  reports an estimate, but declares it to be the raw contrast containing whatever identity
  change the protocol produced. For a conversion protocol that has been most of the apparent
  effect, and calling it rejuvenation is the error this package exists to prevent. Omission is
  declared, never silently allowed.
  The projection re-orthonormalises the basis after restricting it to the clock's CpGs, since
  restriction breaks orthonormality and an un-normalised basis would misreport the share.
- **Tested whether leakage PREDICTS the collapses it is offered as the cause of. It does not, and
  the correct mechanism is additive rather than multiplicative, which corrects an earlier framing in
  this project.** A cause has to do more than co-occur, so in the OSKM cohort both quantities were
  measured on the same samples: the age-axis inflation, young against old controls, in-sample
  against held out; and the effect collapse, circular axis against disjoint.
  The multiplicative prediction fails. Liver: inflation 2.82-fold predicts a 2.82-fold collapse, the
  observed collapse is 9.18-fold. Pancreas: 4.68-fold predicted, observed minus 1.04-fold, the sign
  reversing. Spleen: 1.37-fold predicted, 2.97-fold observed. Mean absolute error 4.31-fold.
  The additive model fits. A circular axis pushes the CONTROLS outward, since they partly fit their
  own noise, landing at exactly 100 percent of the age gap by construction; the treated group took no
  part in building the axis and cannot be pushed the same way; the effect is their difference, so the
  control displacement enters that difference directly. Liver: controls displaced 64.6 percent,
  effect shifted minus 71.4, error 6.8 points. Pancreas: 78.6 and minus 43.8, error 34.8. Spleen:
  27.0 and minus 34.8, error 7.8. Mean absolute error 16.5 percentage points.
  The practical consequence, and the correction: a published effect CANNOT be corrected by dividing
  by an inflation factor. The effect-size bias is additive in how far that study's own controls were
  displaced, which is study-specific, can exceed any inflation factor and can reverse a sign, so the
  data must be reanalysed with disjoint controls. The multiplicative factor of 2.7 to 6.3-fold
  measured across three cohorts applies to d-prime, and therefore to power calculations and
  per-subject detectability, not to effect sizes. An earlier framing in this project described the
  effect-size bias multiplicatively, and that was wrong.
- **Put the five reanalysed datasets side by side: what survives correction.** Each analysis in this
  repository was run twice, once the way such a study is normally read and once with the check that
  case demands, but the pairs were scattered across five pages. docs/what-survives.md tabulates them.
  Liver OSKM in naturally aged mice reads minus 33.0 weeks at p 0.016, which is 81.2 percent of a
  real age gap, and becomes minus 3.9 weeks at p 0.76 once the controls are disjoint from the axis
  they are scored on. Human fibroblast to iPSC sorted fractions read minus 13.30 years at p 0.0018
  and become plus 2.24 years at p 0.126 under a clock blind to cell identity. Exenatide in aged mice
  reads minus 0.129 at p below 0.0001 with a within-chip paired p of 0.0002, and becomes a per-animal
  AUC of 0.441, classifying no individual animal, once a young arm, per-animal scoring and a
  batch-held-out axis are applied.
  Every apparently positive reading collapsed, and no two collapsed for the same reason: a circular
  axis, a cell-identity confound, and an aged-only design measured per group rather than per animal.
  Four distinct failure modes need four distinct checks, which is the argument for a toolkit rather
  than a guideline.
  The two studies that were clean from the start were null from the start. Human neurons across
  twelve donor-matched pairs give plus 0.942 years at p 0.317, and 4F partial reprogramming in vivo
  across six tissues gives plus 0.013 years at p 0.8388. Nothing was corrected away, because a
  donor-matched or strata-resolved design has nowhere to hide an artefact.
  Stated plainly on the page: this is not a survey of the literature but five datasets the project
  could obtain, four of them small; the corrected readings are not evidence that reprogramming or
  GLP-1 agonism does nothing, only that these particular data do not support the readings they would
  normally be given; and a corrected null is not a disproof, since every row carries a detection
  limit, 0.211 years in the 4F case.
  The page closes by sorting the checks by what they need from a DESIGN rather than an analysis.
  Three of the four cannot be applied after the fact, and the cheapest and most often missed is
  simply reporting sentrix, plate or run identifiers: without them the batch-held-out analysis cannot
  be run at all, by the original authors or by anyone reanalysing the data later.
- **Made the batch requirement enforceable: assert_axis_excludes_scored_batches.** The 1.42-fold
  batch component measured in the previous entry was documentation only, and it is the component
  most likely to pass a careful review, because splitting by subject feels sufficient. It now ships
  as an assertion alongside the existing sample-level one.
  It takes sample-identifier-to-batch mappings for the axis-fitting and scored sides and refuses any
  batch appearing on both, naming the batch and how many scored samples it affects. The two checks
  are independent: samples can be wholly disjoint while every plate is shared, which is exactly the
  case that gets past review and still carries the inflation. Works with whichever grouping the
  assay shares, whether sentrix or chip id, plate, sequencing run or processing day. Six tests,
  including one asserting that disjoint samples on a shared plate are still refused.
- **Measured the leakage inflation where sample size is not a limit, and found a second, larger
  mechanism: holding out subjects is not enough, whole batches must be held out.** Both animal
  cohorts are small and the second has only four young animals, so the core claim was tested on 656
  human whole-blood samples aged 19 to 101 on a human array with plate recorded, which needs no
  intervention arm.
  Fitting the axis on the scored subjects gives an age d-prime of 16.33; holding out by subject over
  200 splits gives 3.70 with an SD of 0.27; holding out by PLATE gives 2.60. The inflation is
  therefore 4.39-fold with a 95 percent interval of 3.85 to 5.15 against the subject-held-out
  estimate, and 6.27-fold against the plate-held-out one. Larger than the mouse cohorts' 2.7-fold,
  and far more precisely estimated.
  The new mechanism: subject-level cross-validation removes most of the leakage but leaves a further
  1.42-fold, because an axis fitted on subjects drawn from the same plates it is then scored on still
  borrows batch structure. This is independent of the first mechanism and is the one most likely to
  survive a careful analyst's attention, because splitting by subject feels like enough.
  What inflates is the effect size, not whether clocks track age: held-out AUC stays at 0.991, so the
  readout separates young from old almost perfectly even fully held out. But d-prime is what every
  power calculation and every per-subject detectability claim is built on.
  Across three independent cohorts, two species and three arrays the inflation is 2.7-fold, 2.7-fold
  and 4.39-fold, so the honest summary is several-fold and larger once batch structure is held out,
  rather than any single constant.
- **The leakage inflation replicates on an independent cohort, at roughly threefold.** The first
  measurement came from one GLP-1 cohort, which the previous entry flagged as its main limit. The
  second cohort is independent in every way that matters: a different laboratory, a different
  intervention (in vivo partial reprogramming with four factors), a different array of 12,518 probes
  against 23,498, a different design, and its own young arm.
  There, fitting the axis on the scored animals gives an age d-prime of 21.89 against 8.01 held out
  over 120 splits, an effect AUC of 0.645 against 0.539, and a per-arm sample size of 69 against
  254. The age-separation inflation is 2.7-fold, the same point estimate as the first cohort.
  Honestly stated: what replicates solidly is the direction and order of magnitude, since the
  per-split inflation ratio has a median of 2.87 with a 2.5 to 97.5 percentile range of 1.55 to
  6.04. That interval excludes one, so the inflation is real in this cohort too, but the study has
  only FOUR young animals, each split scoring two, so agreement with the first cohort at two
  significant figures is partly luck. The claim is 'roughly threefold', not '2.7-fold', and the
  factor should not be quoted as a calibration constant.
  The held-out effect AUC of 0.539 is essentially chance, consistent with this cohort's published
  null, and here even the leaked estimate demands 69 animals per arm against the 13 actually run, so
  leakage alone would not have rescued this design.
- **A significant group mean is not a per-animal readout, and fitting the axis on the scored
  animals moves the required sample size by a factor of 70.** The exenatide effect is unambiguous as
  a group mean, minus 0.129 at p below 0.0001 with a within-chip paired control at p 0.0002, and it
  classifies no individual animal. Changing one thing only, whether the animals being scored
  contributed to the axis that scores them, on the same data, animals, tissues and ridge:
  in-sample gives age d-prime 13.64, effect AUC 0.929 and FOUR animals per arm for eighty percent
  power; held out over 120 animal-level splits it gives age d-prime 4.98, effect AUC 0.441 and
  TWO HUNDRED AND SEVENTY-NINE. The study ran fourteen and thirteen.
  Age classification is perfect either way at AUC 1.000, so the young arm works as a positive
  control and the treatment null is a statement about the treatment rather than a broken pipeline.
  The held-out effect AUC below 0.5 means treated animals do not separate from controls in the
  claimed direction at the level of one animal: the group effect is real and rests on the within-chip
  pairing, and does not survive as a per-animal signal.
  Fitting the aging axis on a study's own control animals and scoring those same animals is the
  normal way this is done. It inflates the age separation 2.7-fold and flips the verdict from group
  mean only to supports a per-subject readout, so a programme powering a study that way concludes a
  dozen animals is ample when the per-animal question needs hundreds. That is a plausible mechanism
  for clock-based intervention results failing to replicate, and it is cheap to check.
  Ships as assess_per_animal_detectability, whose docstring states that readings MUST be held out
  and that the function cannot detect otherwise from the readings alone, pointing at
  assert_axis_excludes_scored_samples. This was found because the verification script written for
  the tool made exactly this mistake and disagreed with the held-out analysis.
  Limits: one cohort, 22 young, 14 aged control and 13 treated animals, 11 tissues, a
  23,000-probe subset; the power column assumes normality and is an order-of-magnitude statement;
  whether the inflation generalises to other axes is untested but testable wherever a young arm
  exists.
- **Documented why clock-based intervention screening cannot currently be validated against
  lifespan, having searched for the data rather than assumed it.** The natural external validation
  is to collect the along-aging share for many interventions with known lifespan effects and test
  whether the share predicts them. That needs intervention arms, a YOUNG control group to define the
  aging direction, and more than one tissue, all in one cohort on a methylation array. A GEO search
  returns exactly one dataset with all three, the one already used here, carrying two interventions;
  the others are cross-species panels, primate surveys, or intervention studies with no young arm.
  Two interventions support no correlation, so the rapamycin-against-exenatide result is a
  consistency check against independent evidence rather than a validation, and is now described that
  way. The honest position is that clock-based intervention screening is unvalidated against
  lifespan and the data to validate it is not in public repositories, which is an argument for
  depositing the arms that would make it possible rather than against using clocks. Three or four
  published cohorts with a young control arm would be enough.
- **The decomposition separates two interventions the clock cannot, and corrects the previous
  entry: rapamycin is NOT a shadow.** 'No resolvable alignment' leaned on a noise ceiling. A cleaner
  test decomposes each drug's effect into a component along the aging direction and one orthogonal
  to it, with a null built by permuting treatment labels among that tissue's aged animals, so the
  permutation carries the same noise as the estimate and no ceiling is needed.
  Exenatide is a shadow: its along-aging share is +7.8 percent, the sign splits 5 against 6 across
  eleven tissues, sign test p 0.726 and Wilcoxon p 0.585, and the single tissue reaching p below
  0.05 is what eleven tests give by chance and points the WRONG way at +46.5 percent.
  Rapamycin is not: its share is negative in 6 of 7 tissues with a median of -21 percent, sign test
  p 0.0625, Wilcoxon p 0.0156, and -88.7 percent at p 0.005 in adipose. Modest, but consistently
  along the aging direction. Between drugs the difference is marginal alone (Mann-Whitney p 0.075);
  the asymmetry in within-drug consistency is the stronger signal.
  The clock scalar calls the two identical at -0.129 and -0.123. The decomposition does not, and
  that is the clearest validation this method gets: rapamycin is the intervention with robust
  cross-species lifespan evidence while GLP-1 agonism is not an established geroprotector, so given
  only a clock the two are indistinguishable, and given the decomposition they separate in the
  direction the independent evidence already points.
  THE CORRECTION: the previous entry concluded from angles that BOTH drugs were shadows. For
  rapamycin that was too strong and is withdrawn. Angles near 90 degrees in 23,000 dimensions are a
  weak instrument; the decomposition with a permutation null is the right test.
  Limits: 5 rapamycin animals across 7 tissues, so the Wilcoxon rests on 7 values; the share is
  relative to each tissue's own aging direction, itself estimated from 22 young and 14 aged animals;
  and a modest real alignment in exenatide is not excluded.
- **The clock reads a shadow: neither drug moves along the aging direction, and two orthogonal
  mechanisms produce the same clock reduction.** A projection onto one axis cannot say whether a
  drug moves cells ALONG the aging direction or somewhere else, with the clock reading an
  incidental shadow. Effect vectors were computed per tissue and compared by angle, so tissue
  composition cannot drive the result.
  In 23,498 dimensions unrelated vectors sit near 90 degrees by construction, so the angles mean
  something only if a real alignment is resolvable here. It is: split the control animals in half
  and the aging direction agrees with ITSELF at a median of 64.6 degrees. Against that ceiling,
  exenatide on aged animals sits at 90.5 degrees from aging, rapamycin at 102.2, and rapamycin
  against exenatide at 83.7. The aging direction between different tissues is 88.2, so there is no
  single aging direction either, which agrees with this project's earlier 64 to 84 degree finding
  and is why all comparisons are within-tissue.
  The magnitudes make it worse. Relative to the whole young-to-aged distance the exenatide effect is
  0.538 in aged animals and 1.217 in young ones, so in a young mouse the drug moves the methylome
  further than the entire distance between young and aged, in a direction with no resolvable
  relationship to aging.
  Exenatide and rapamycin act in unrelated directions, 83.7 degrees apart, and produce nearly the
  same clock reduction, -0.129 and -0.123. A scalar that two unrelated interventions move
  identically is degenerate: it cannot distinguish what was done. The clock reduction is the
  projection of a large off-axis movement, not travel back along the aging direction, because any
  sufficiently large methylome change has some component on the axis and the clock cannot report
  that the change was off-axis.
  This resolves rapamycin without a young arm. Its missing young group left the compression reading
  ambiguous; its direction settles it, being orthogonal to aging and to the other drug, so its clock
  reduction is the same kind of shadow.
  Stated precisely: the claim is NO RESOLVABLE ALIGNMENT, not proven orthogonality. The 64.6 degree
  ceiling is itself far from zero, so the aging direction is noisy and the gap to 90.5 is real but
  not large; a true alignment smaller than this cohort can resolve is not excluded.
- **A clock reduction in an aged-only design is not evidence of rejuvenation: the GLP-1 agonist
  exenatide COMPRESSES the age axis from both ends, and `assess_intervention_direction` ships the
  check.** Every other result here concerns reprogramming, but the reset-or-subtraction question
  applies to anything that lowers a clock. GSE279437 tests exenatide and rapamycin in aged mice on
  the mammalian array: 72 animals, up to 11 tissues each, and sample names that are sentrix
  identifiers so chip can be controlled rather than assumed. The axis is a young-against-aged
  discriminant built from CONTROLS only, validated with splits by animal, held-out AUC 0.964 plus or
  minus 0.019, scaled so young control is 0 and aged control is 1.
  The aged arm alone looks like rejuvenation: exenatide moves aged animals -0.129 at Welch p below
  0.0001 and rapamycin -0.123 at p 0.0095, about a thirteen percent reduction, with variance not
  collapsed so it is not a reset. It survives the control the 4F arrays could never support, since
  16 of 32 chips carry both aged arms and the within-chip paired contrast across those 16 chips is
  -0.198 at SE 0.041 and p 0.0002.
  The young arm says otherwise. The same drug moves YOUNG animals +0.192 toward the aged end at p
  below 1e-6, further than it moves aged animals toward young. The young-to-aged separation falls
  from 0.990 to 0.669, so 32.4 percent of the age separation is removed, with an age-by-drug
  interaction of -0.321 at permutation p below 0.0001 and simple effects pointing in opposite
  directions. The drug's effect on this axis is a COMPRESSION toward a shared state, not a
  translation toward youth, and an aged-treated-against-aged-control design, which is how
  essentially all of these are run, would report the thirteen percent reduction and call it
  rejuvenation. Only a young treated arm distinguishes them, and almost no study includes one,
  though it is the cheapest possible addition to the design.
  assess_intervention_direction ships the check and refuses a design without a young treated arm.
  Building it exposed a flaw in the first version of the logic, caught by a test on simulated
  reversal: a genuine reversal ALSO shrinks the separation, so a significant interaction cannot
  discriminate, and noise puts the young arm slightly the wrong way often enough to matter. The
  discriminator is young_arm_share, the young arm's movement as a share of the aged arm's, with
  compression called only above a quarter; the GLP-1 readings sit at 1.48.
  What this does NOT establish: the young effect may be real biology, since a GLP-1 agonist
  plausibly shifts metabolic state in a healthy young animal, and if the axis partly reads metabolic
  status both movements are genuine. That is the point rather than a discount, because the
  measurement cannot separate younger from shifted-toward-a-drug-specific-state and the aged arm
  alone cannot reveal which happened. It does not say the drugs are useless, since they may act
  through mechanisms this axis does not track. Rapamycin is unresolved, as there is no young
  rapamycin arm and its -0.123 carries the same ambiguity. Limits: 8 young treated animals, an axis
  that is a discriminant rather than a calibrated clock so units are fractions of the young-to-aged
  gap and not years, and one axis in one cohort.
- **Direct conversion loses donor identity to PASSAGE, not to the conversion, so de-aging and
  identity loss are separable in time as well as mechanism.** The endpoint said donor ordering
  survives conversion, but an endpoint cannot tell a parallel shift from a path that converges
  late. GSE295849 is donor-matched at every stage, so the ordering and the spread were followed
  through the whole trajectory. Donor SD and the correlation with day 0: day 0, 12 donors, SD
  62.31; day 14, 6 donors, SD 13.06, r +0.929 at p 0.008; day 26, 4 donors, SD 17.95, r +0.857 at
  p 0.143; low passage, 12 donors, SD 33.93, r +0.863 at p 0.0003; high passage, 3 donors, SD 1.68.
  Ordering holds through the conversion and into low passage on all twelve donors, then goes.
  Within the same three donors that reach high passage, day 0 reads -0.6, +42.5 and +44.9, a range
  of 45.5 and a variance of 655.9; low passage reads -87.3, -65.8 and -49.4, a range of 37.9 and a
  variance of 361.1, a 1.8-fold collapse; high passage reads -72.3, -75.6 and -74.7, a range of 3.2
  and a variance of 2.81, a 234-fold collapse.
  So donor identity survives the conversion itself and is lost to continued passaging. Cells
  harvested early keep the donor's position; cells carried on in culture converge on a common value
  whatever their starting point. For a cell-therapy programme that makes passage number a design
  parameter on the same footing as the conversion protocol, and the two can be chosen
  independently: a protocol that de-ages while preserving donor structure exists in the early
  window and stops existing later, which no endpoint measurement can see.
  It also separates the two interventions by route rather than only by outcome. Reprogramming
  erases donor position at a sharp transition around day 16, during the protocol. Conversion erases
  it gradually, through culture, after the protocol is over. Same destination, different route,
  different point of control.
  Limits: three donors at high passage, so the collapse is read from a within-donor contraction
  rather than a significance test, which three donors cannot support. The low-passage result behind
  it rests on all twelve donors at p 0.0003 and is the stronger claim. Whether the convergence point
  is reproducible, and at what passage it arrives, is unmeasured.
- **`fit_reset_kinetics` ships the curve as a callable fit, so a lab can measure its own system's
  midpoint.** The curve is only useful if it can be fitted on the cell type and delivery a program
  actually intends to use, since between-line variation in the midpoint is unmeasured and kinetics
  are not expected to carry across species, cell type or delivery. It takes a day-to-replicates
  mapping and returns the midpoint, the steepness, the width of the middle eighty percent, and the
  fraction of the reset reached at any day, with readings on any scale because only the shape is
  fitted. Its verdict states plainly that duration is not a dose across the transition window, so a
  missing dose-response there is expected rather than evidence of none.
  Six tests cover reproducing the measured midpoint and the published protocol windows, refusing to
  dress a genuinely gradual ramp as a sigmoid, invariance to scale and offset, and four refusals.
  One test documents the failure the tool CANNOT flag: sampling only the steep part, where a
  sigmoid looks linear, the fit still converges and the midpoint is not identifiable. That is
  stated in the docstring and the docs rather than hidden, since no flag can rescue it.
- **The reset is a sigmoid with a measured midpoint at day 16.3, and one curve explains four
  separate anomalies in this project.** The previous entry inferred a completion threshold from
  three separate studies and supposed it came with establishing a line. GSE54848 measures it
  directly in one trajectory on 450K: human dermal fibroblasts sampled at days 0, 3, 7, 11, 15, 20
  and 28 of OSKM reprogramming, then at passages 1 to 3, with embryonic cells as the destination.
  Axis by day: -22.8, -19.4, -24.2, -30.2, -50.4, -98.1, -111.3, then -108.6 across passages,
  against an embryonic -98.8. A logistic fits at R-squared 0.978 against 0.864 for a straight line,
  with a midpoint at day 16.3 plus or minus 0.4, a steepness of 0.508 per day, and 10 to 90 percent
  of the reset spanning only 8.6 days, from day 12.0 to day 20.7. Replicate variance peaks at the
  midpoint, SD 17.3 at day 15 against 1.2 at day 0, which is what a population split between
  flipped and unflipped cells looks like. Days 0 to 11 move the axis about 7 units, under a tenth
  of the total; days 11 to 20 move it 68; by day 20 the cells are already at the embryonic value
  and establishment adds nothing. So the reset is NOT a consequence of establishing a line, and the
  previous entry's mechanism is superseded.
  Placing protocols on the curve: a short cyclic induction of about 2 to 4 days reaches 0.1 to 0.2
  percent of the reset, Sendai sorting at 9 to 15 days reaches 2.4 to 33.7 percent, and transient
  reprogramming at 10 to 17 days spans 3.9 to 58.4 percent.
  That resolves four things this project measured that looked odd, as one phenomenon: these
  protocols sit on the flat foot and the cliff edge of a sigmoid rather than on a ramp. The absent
  dose-response follows because days 10 to 17 span 3.9 to 58.4 percent, so nearby durations give
  wildly different fractions and four noisy timepoints cannot show a trend; the effect is not
  dose-independent but sitting on a cliff. The donor ordering that survived at days 9 to 15 follows
  because those cells are only 2.4 to 33.7 percent through the reset. The variance spike at day 15
  is the midpoint. And the in vivo null follows because a short cyclic protocol reaches a fraction
  of a percent, which is a mechanistic account of a null rather than a statistical excuse for one.
  Measured and solid: the curve itself, from a densely sampled replicated trajectory. Extrapolated
  and much weaker: placing published protocols on it, which assumes comparable kinetics across
  species, cell type and delivery. The most interesting case is the weakest, since cyclic protocols
  switch the factors off between pulses, and if progression reverts during an off period then
  cyclic exposure does not accumulate along this curve at all and its position would be set by the
  longest single pulse rather than total exposure. That prediction is testable and untested. Also
  one fibroblast line, so between-line variation in the midpoint is unmeasured, and the axis is a
  blood clock read far outside its range, so only relative structure is interpretable.
- **The reset is a property of COMPLETION, not of switching the factors on, which reconciles the
  paired and unpaired evidence and bears directly on partial-reprogramming therapy.** The paired
  test on mid-reprogramming cells and the unpaired reset evidence looked contradictory. GSE34688
  resolves them: it is the one case where the same donors are measured before and after a COMPLETED
  round trip through pluripotency, taking MSCs from five donors, reprogramming three to iPSCs and
  re-differentiating those back to MSCs, with three embryonic lines as the destination.
  MSC start: mean -26.61, SD 5.92. iP-MSC after the round trip: -123.98, SD 1.40. Embryonic
  destination: -109.31, SD 7.58. Every donor lands about 14 from the embryonic mean and about 98
  from its own starting point, seven times closer to the destination than to itself. On the three
  paired donors the variance falls from 4.90 to 0.99, a 4.9-fold collapse, and no donor signature
  remains on the aging axis (ICC +0.19, permutation p = 0.340). The ordering test still refuses to
  run on three donors, correctly.
  Four regimes then line up: direct conversion that is never pluripotent carries ordering at
  r = +0.976 over 12 donors; Sendai SSEA4 cells at days 9 to 15, mid-reprogramming, carry it at
  +0.935 with no collapse; a completed round trip has no donor signature and a 0.203 spread ratio;
  unpaired iPSC against somatic gives 0.23. The aging axis is intact at days 9 to 15 and erased
  after the pluripotent transition, and the erasure survives re-differentiation. The reset is
  therefore not a graded quantity that a partial protocol collects a fraction of.
  Why that matters for a therapy: every in vivo partial-reprogramming protocol operates in the
  regime where donor ordering is still intact. For safety that is encouraging, since the clock
  reduction is not a partial slide toward pluripotency on the aging axis and the therapeutic window
  is the regime that has not erased cell identity. For inference it is a warning, since results from
  FULL reprogramming cannot predict partial-protocol outcomes: they are different regimes rather
  than different doses of one. It also explains this project's earlier no-dose-response finding, as
  a reset appearing at completion rather than accumulating predicts no graded effect of duration
  within the partial window.
  On validation: the published claim is that donor-derived differences are RETAINED. On the aging
  axis they are not (p = 0.340), which refines rather than contradicts it. Whatever donor memory
  survives reprogramming genome-wide, and some demonstrably does, age is not part of it.
  Limits: three paired donors here, four in the Sendai arm at p = 0.066, twelve only for direct
  conversion; the iP-MSC reading is a round trip rather than the pluripotent state itself; and the
  completion threshold is an inference from three regimes, not a measured transition, which would
  need a time course sampled across the pluripotent transition in the same donors.
- **The decisive paired test has now been RUN on reprogramming, and it does not support the
  two-mechanism contrast.** The iPSC panel's somatic and iPSC samples come from different donors,
  so the reset was established there without a paired ordering test, by the variance collapse and
  the distance to embryonic cells. One paired reprogramming dataset does exist: the Sendai
  experiment sorts SSEA4-positive cells, on the pluripotency route, against CD13-positive
  fibroblasts that are not, from the same dish, same donor and same day, so culture and batch are
  identical by construction. CD13 is the before reading and SSEA4 the after one.
  Across 11 dish-matched pairs and 4 donors: axis 1 gives a pair-level r of +0.474 (p = 0.141) and
  a donor-level +0.935 (p = 0.066); axis 2 gives +0.270 (p = 0.422) and +0.673 (p = 0.327).
  classify_age_change returns UNDETERMINED on both, because four donors cannot resolve a
  correlation. But the point estimate on the clock axis is +0.935: donors largely KEEP their order
  through reprogramming, which leans toward subtraction rather than reset.
  So the contrast is not established. The reprogramming side rests on unpaired evidence and the only
  paired test available leans against it while being too small to settle it. The direct-conversion
  result stands on its own; the claim that reprogramming DIFFERS from it does not yet. What would
  settle it needs no new experiment, only a reprogramming time course with the same donors measured
  before and after.
- **`classify_age_change` ships the reset-against-subtraction discriminator as a tested call.**
  The distinction was recorded in the documentation but not in the API, so no one could run it. It
  now takes a subject-keyed reading before and after, paired, and reports the variance ratio, the
  ordering correlation and which mechanism they point to. The ordering correlation is the
  discriminator to trust because it is scale-free: an offset, an arm with more noise, or cells read
  far outside a clock's training range cannot fool it, and all three applied to the data this came
  from.
  It is stricter than the prose it came from. On the real direct-conversion readings it returns
  'subtraction with narrowing' rather than clean subtraction, because the spread ratio of 0.37 does
  fall below half even though Levene cannot resolve it at twelve donors (p = 0.153), so a partial
  reset cannot be excluded. The documentation has been corrected to match.
  Building it also exposed an asymmetry worth stating: the iPSC panel has 21 somatic and 6 iPSC
  donors and they are NOT the same donors, so no paired ordering test can be run there and the
  reset rests on the variance collapse and the distance to embryonic cells instead. Only the
  direct-conversion dataset is donor-paired, so the contrast between the two mechanisms is a
  comparison across study designs rather than one measurement applied twice.
- **Epigenetic age can fall WITHOUT resetting cell identity: direct conversion subtracts where
  iPSC reprogramming resets.** A clock going down does not say how it went down. A reset moves
  every cell to one fixed destination, so donor spread collapses and donor age ordering is
  destroyed. A subtraction moves every cell down from wherever it was, so donor ordering survives.
  Both read as epigenetic age falling, and two statistics separate them without needing donor
  ages: donor-to-donor variance after against before, and the correlation of post-intervention
  readings with pre-intervention ones. The second is scale-free, so an offset, a noisier arm or
  reading cells outside a clock's range cannot fool it.
  iPSC reprogramming resets, as already recorded: iPSCs land 0.96 years from the embryonic mean
  with donor spread collapsed 4.4-fold.
  Direct conversion does not. GSE295849 converts human blood endothelial progenitors DIRECTLY into
  induced neural stem cells across 12 donors, never passing through pluripotency, and reports
  epigenetic de-aging itself; unusually it also ships chip identifiers. Donor spread falls only to
  0.37x and not significantly (Levene p = 0.153), the embryonic-derived smNPC target sits at SD
  4.92 showing what a real reset destination looks like against the iNSC SD of 38, and donor age
  is carried straight through at r = +0.976 (p < 0.0001) on both axes.
  The chip control, which no earlier dataset allowed, survives every tightening: six of nine chips
  carry both arms, and restricting to them gives a shift of -41.98 years (SE 5.52) with donor age
  carried at r = +0.967, while the strictest form, same donor and same chip across 10 donor/chip
  pairs, gives -37.45 (SE 6.42).
  So the age reduction and the identity reset are SEPARABLE, and direct conversion separates them.
  The standing objection to reprogramming is that rejuvenation looks inseparable from
  dedifferentiation, which is where teratoma risk lives. It is not inseparable: these are two
  mechanisms, they leave different fingerprints on the same measurement, and the fingerprint costs
  nothing extra to read.
  What the year counts are NOT: progenitor and stem cells read far outside an adult blood clock's
  range, so -37 years is not a literal count and absolute values mean nothing here. Worse, iNSC is
  a different cell type from EPC, so the shift's MAGNITUDE mixes de-aging with the cell-type change
  and cannot be apportioned between them from these data. What is interpretable is the preservation
  of donor ordering, because a correlation is scale-free and unaffected by either problem; that is
  the discriminator and that is the claim. The de-aging itself is the original study's finding;
  what is added is which mechanism produced it. Twelve donors, ten under the same-chip control, in
  vitro human cells, and nothing here speaks to in vivo partial reprogramming.
- **In vivo partial reprogramming does NOT show the in vitro reset signature, so the in vitro
  result is not evidence for the in vivo one.** The reset is an in vitro finding and the
  therapeutically relevant case is in vivo. The variance argument transfers, and it asks what KIND
  of change occurred rather than how much, so it reads on the mouse 4F arrays even though their
  mean effect is null. If in vivo partial reprogramming did what in vitro reprogramming does,
  treated animals would be TIGHTER than controls, a ratio well below one.
  They are not, in any tissue. At animal level with the batch-confounded age group removed:
  kidney 3.43x, liver 6.28x (p = 0.021), lung 4.96x, muscle 18.49x (p = 0.0022), skin 18.85x
  (p = 0.0078), spleen 40.96x (p < 0.0001). Median 12.39x against the in vitro 0.23x. Opposite
  signs, every tissue.
  Since the in vitro result is routinely what justifies in vivo programs, that inference does not
  hold: the two interventions leave different fingerprints on the same measurement.
  A spread invites the conclusion that in vivo analyses should identify RESPONDERS rather than
  test means. That conclusion is testable and it FAILS, so it is withdrawn. Each animal is
  measured in six tissues, and a real responder must respond across its tissues, so its six
  readings will agree; that test's support is tissues per animal, not animals. After removing the
  batch group, within-animal ICC across tissues is +0.051 in treated animals against +0.056 in
  controls, and cross-tissue consistency is -0.136 against -0.090, difference p = 0.26. Treated
  animals are no more internally consistent than controls. With all animals the treated ICC looks
  like +0.347, but that is carried entirely by animals 303 and 304, both age 2.08, the
  batch-confounded group, showing 5 of 6 and 6 of 6 tissues below zero while every other treated
  animal sits near zero or positive. The apparent responders ARE the batch artifact, so the
  variance increase lives in tissue-level readings rather than animal-level response, which is what
  a technical cause looks like and no chip identifier exists to rule one out.
  Solid: the ABSENCE of the collapse, since every point estimate sits on the other side of 1, which
  does not depend on the increase being significant. Not solid: the size of the increase. These
  tissues share animals so six tests are not six confirmations, the pooled six-tissue test falls to
  p = 0.23 after the batch control because averaging shrinks both arms to 7 against 10 animals, and
  no chip identifier is available for these arrays so a technical contribution cannot be excluded.
- **Reprogramming is a reset to a fixed destination, not a subtraction of years.** The young
  against old test rests on two donors each, so a better-powered version was run that needs no
  donor ages at all. Nazor's pluripotent panel supplies 19 embryonic stem cell samples, 29 iPSC
  lines and 22 primary somatic samples, and the logic is a variance argument: if reprogramming
  SUBTRACTS years then every iPSC reads its donor's age minus X, so iPSCs must stay older than
  embryonic cells and must inherit their donors' spread; if it RESETS, every iPSC converges on
  the embryonic value whatever donor it came from and the spread is destroyed.
  23 of the 29 iPSC samples are HDF51IPS clones of a single donor, which would make low iPSC
  variance trivial, so the test was redone with one value per donor: 6 iPSC donors against 21
  somatic donors. It survives. On the better-validated axis (held-out r 0.913) iPSC donors sit
  0.96 years from the embryonic mean, against a somatic-to-pluripotent move of roughly sixty,
  and their spread is SD 5.54 against the somatic donors' 24.48, a 4.4-fold collapse at Levene
  p = 0.032. The second axis agrees at 3.38-fold, p = 0.056.
  A subtraction of years preserves donor-to-donor variance because everyone moves down by the
  same amount. A reset destroys it because everyone arrives at the same place. It is destroyed.
  Reprogramming does not move cells back ALONG the age axis by some quantity; it moves them TO
  the pluripotent state, which sits at one fixed point regardless of where they started, and a
  clock trained on adults reads arrival there as extreme youth.
  This converges with the Sendai result, which found no dependence on donor age, and with the
  earlier identity-subspace finding of 85 to 90 per cent of the in vitro effect inside the
  identity subspace, by three independent routes. Limits: six iPSC donors is modest, axis 2 is
  marginal, absolute values sit far outside the reference clock's training range so only relative
  structure is interpretable, and this is full in vitro reprogramming rather than partial in vivo.
- **Replicated in a second delivery system, and it is not age reversal.** GSE165179 carries a
  Sendai-delivery transient reprogramming experiment that separates the two populations by
  surface marker rather than outcome: SSEA4 marks cells on the pluripotency route, CD13 marks
  fibroblasts that are not, sorted from ONE culture so donor, day, dish, culture and batch are
  identical by construction. Eleven matched pairs across four donors and three timepoints.
  Both earlier findings reproduce. SSEA4 minus CD13 reads -16.66 years on the clock axis
  (SE 5.48, p = 0.0024) and -38.14 on the orthogonal axis (SE 10.21, p = 0.0029), the same
  ordering as the transient arm's -6.49 and -11.93, by a different delivery system and a
  different separation method.
  The Sendai arm also runs the test the transient experiment cannot: its three donors were all
  old, while this has two young and two old, and age reversal must be larger where there is more
  age to remove. The axes work, reading the young-to-old donor gap in the correct direction on
  both (+6.1 and +13.9 years). Within that same analysis two things follow that rejuvenation
  cannot accommodate. The effect is the SAME in young and old cells: -16.25 against -17.01
  (p = 0.950) and -39.06 against -37.38 (p = 0.940). And the effect is 2.7 times the entire age
  span those axes resolve between these donors, 16.7 against a 6.1-year gap and 38.1 against
  13.9, the ratio coming out at 2.7 on both axes independently. Nothing removes almost three
  times the age that is there.
  Both fit a transition toward pluripotency, which does not care how old the donor was: iPSCs read
  epigenetically young whatever their donor's age, so a clock reports the journey toward
  pluripotency as rejuvenation. The effect is real, large and reproducible, and it is not a
  reversal of age. On power: two young and two old donors is few and the comparison is between
  donors, so p = 0.95 is a weak null; the magnitude argument is a ratio within each axis and does
  not depend on it.
- **No dose-response in reprogramming duration.** If reprogramming progressively reverses age,
  longer reprogramming should reverse more, and a trend across the 10, 13, 15 and 17-day
  timepoints is more powerful than any single contrast as well as much harder to explain by
  culture or batch. Axes were bagged over 60 reference splits for this, which improved them to a
  held-out r of 0.917 plus or minus 0.023 on axis 1 against 0.875 from one split.
  There is no trend. The treated arm reads -5.95, -16.39, -4.05 and -14.01 across the four
  timepoints on the clock axis, a slope of -0.54 per day at p = 0.673, and the arm-by-duration
  interaction is p = 0.72 on axis 1 and p = 0.34 on axis 2. Whatever the treated arm is doing does
  not accumulate measurably between day 10 and day 17, which argues against progressive reversal
  over this window and fits a step change at reprogramming rather than a dose.
  This is where the question of how much happens beyond the protocol stops: the trend test is the
  most powerful thing the design offers and at 18 pairs it returns nothing. The failed-arm result
  does not depend on it, reading about four years younger on the clock at EVERY timepoint.
- **About a third of the flagship in vitro clock effect is carried by cells that FAILED to
  reprogram, and an orthogonal axis does not make that mistake.** The mouse experiments are too
  small for any test on them to be strong. The in vitro transient reprogramming result is not,
  and it ships its own control that almost nobody uses: three arms per donor and timepoint,
  reprogrammed, FAILED to reprogram after the identical protocol, and untreated control. Three
  donors, 10 to 17 days, two experiments, giving 18 donor-matched treated pairs and 21 failed
  pairs, with donor and batch cancelling by construction.
  Age axes were built from 656 human blood samples aged 19 to 101 on the 806 CpGs shared with the
  in vitro arrays, each validated on held-out reference samples and each orthogonal to the last.
  On the clock axis the treated arm reads -10.84 years (p = 0.005) and the FAILED arm still reads
  -3.55 (p = 0.046). On an orthogonal validated axis the treated arm reads -10.10 and the failed
  arm reads +2.17, the other way.
  Because this depends on which reference samples build the axes, the analysis was repeated over
  six independent splits. The treated magnitude moves around, -7.3 to -13.7 on the clock and
  -13.2 to +0.2 on the orthogonal axis, so no single number for it is quoted. The failed arm does
  not move: -3.3 to -5.6 on the clock in six of six splits, and +1.9 to +5.3 on the orthogonal
  axis in six of six. Opposite directions, both stable.
  So part of the headline clock effect is not reprogramming: cells in which the thing being
  studied did not happen still read about four years younger on the clock, roughly a third of a
  seven-to-fourteen-year effect, and any clock-axis effect reported without the failed arm
  subtracted is inflated by about that much. An axis orthogonal to the clock declines to credit
  those cells with rejuvenation, which is the correct answer, so treated-minus-failed separates
  more cleanly there, -11.93 against -6.49. Where an experiment has a failed or non-responder
  arm, a validated orthogonal axis discriminates reprogramming from protocol effects better than
  the clock.
  Treated minus failed is negative on every axis in every split, so reprogramming does something
  beyond the protocol; how much is not settled, since those contrasts run from p = 0.007 to 0.645
  across splits, 18 pairs is few, and the reference cohort is blood while the samples are
  fibroblasts. Only two axes survive here, against six in mouse, because these 806 CpGs were
  SELECTED to predict age and little is left orthogonal to the first.
- **Epigenetic age is not one direction, and that buys a test any reprogramming experiment can
  run.** Every clock in this field reports a scalar, which presumes one direction carries the age
  information. In reference liver, 839 training and 280 held-out arrays, a ridge clock reads
  held-out age at r = 0.982. Project that clock's own direction entirely out and refit, and the
  remainder still reads held-out age at r = 0.968. Repeating the deflation builds six mutually
  orthogonal clocks, each validated on held-out reference arrays first, reading held-out age at
  r from 0.982 down to 0.840 with calibration slopes 0.93 to 0.66. A clock reading is one of many
  possible age measurements, not the age.
  Tissues also age along different directions: per-probe aging directions sit 64 to 84 degrees
  apart, against a split-half noise ceiling within tissue of 15.0 degrees for liver on 1,119
  arrays. All ten pairs exceed their own ceiling, median excess 29.9 degrees, and restricting
  every tissue to a common 0.25 to 2.25 year window keeps 10 of 10 positive at median 24.2. This
  does NOT mean clocks fail to transfer, and the transfer test is what shows it: liver's clock
  reads muscle at r = 0.83 and spleen at 0.92. The near-orthogonality lives in the 12,000-odd
  probe-specific components while the age-predictive part is shared.
  The test: a genuine reversal must move EVERY axis the same way, and something that moves one
  axis and not the others is moving along that axis. On the 4F liver arrays, 13 treated against
  15 control animals, all six axes point the same way with a spread 0.63 of their own typical
  error, combining to -0.0918 years (-0.2298, +0.0462) at p = 0.202.
  `assess_axis_consistency` reports this with the asymmetry stated, because it governs the
  reading. Disagreement is strong evidence, since independent readings of one quantity should not
  point different ways. Agreement is weak: the axes share subjects, their per-subject errors
  correlate at +0.582 WITHIN arm, and by the effective-size correction these six are worth about
  1.5 independent readings rather than six. Averaging them cut nothing, SE 0.0704 against 0.0478
  for the best single axis. The correlation is measured within arm because on raw readings the
  treatment effect is identical across axes and inflates it.
- **The rejuvenation-or-unnatural-state question tested in vivo, and a guard for the trap it
  sets.** Epigenetic age is reported as a scalar, one matched-filter output from 12,518
  channels, and a scalar cannot tell a move backward along the aging axis from a move to a state
  no natural age occupies. Detection theory separates them by projecting onto the subspace the
  natural cohort spans, and here the sample support is finally there: 1,621 reference arrays
  define the manifold.
  The naive test gives a strong, significant, WRONG answer. All five tissues read further off
  the manifold in the treated arm -- liver +12 per cent, muscle +28, kidney +31, skin +45,
  spleen +73, every one at p of 0.003 or below. It is an artifact: off-manifold distance is a
  norm, the manifold is low-dimensional, so isotropic noise lands mostly off it and a noisier
  arm sits further out whatever its biology. This treated arm is the one carrying 8 to 11 times
  the control variance.
  Coherence is the control and is scale-free. A real unnatural state is ONE direction every
  treated subject moves along, so their residuals correlate; noise points randomly. Treated
  coherence came out NEGATIVE in all five tissues and below control in every one, with the
  spleen controls (+0.094) sharing a direction more than the treated animals do.
  `manifold_departure` reports distance and coherence together and calls a departure only when
  both hold. On these five tissues it reports none. The point is not local: deviation-from-
  manifold metrics are used across aging research, and one built on distance alone measures
  noise.
- **A 12,518-probe array measures about ten independent things, and that is what broke the
  adaptive estimators.** Every estimator above was judged against the NOMINAL channel count --
  six tissues, 12,518 probes -- and correlated channels do not each count as one. The
  participation ratio of the noise eigenvalues gives the real count: the six mouse tissues carry
  2.76 independent channels, and 12,518 reference liver probes carry 10.2, a redundancy of about
  1230-fold. Diagonal whitening weights each probe on its own variance, which overstates the
  evidence by that factor, and reference-channel cancellation tried to fit five predictors into
  two effective channels.
  Conditioning, not snapshot count, is what predicted the MVDR failure. Reed-Mallett-Brennan
  counts snapshots against nominal channels and PASSED at 11 animals and 6 tissues. The
  eigenvalues say why that was wrong: MVDR's weights are C-inverse times one, which puts weight
  1/lambda on each eigendirection, so 77.1 per cent of the inverse's weight lands on the
  SMALLEST eigenvalue, the direction those 11 animals estimate worst, at a condition number of
  109.6. That mechanism reproduces the measured ordering the snapshot rule could not: held-out
  SD 0.0260 at a 77 per cent worst-direction share, 0.0239 at 48, 0.0223 at 26, against 0.0223
  for the plain average. `effective_channel_count` reports the share, refuses inversion above
  one half, and where shrinkage fixes it returns a value it has verified rather than asserted.
  It deliberately does NOT recommend a factor count. Nulling as many factors as there are
  independent channels is the tempting inference and the data refuses it: on the same arrays
  nulling 80 factors beat nulling 8, held-out contrast error 0.0334 against 0.0705. The ratio
  measures where the noise variance sits, not how many directions carry structure.
  Tested also on the genome axis, which failed for a reason worth recording: RRBS noise is not
  white along the chromosome. At 0 to 100 bp the within-group scatter correlates at 0.589,
  MORE than the aging effect at 0.461, because sequencing depth and conversion are shared by
  CpGs on the same read, and both die by 100 to 300 bp. There is no spatial band where the
  signal is coherent and the noise is not.
- **The dispersion hypothesis tested across every dataset, and dropped.** The mouse 4F treated
  arm carries 8.4 to 10.8 times the control arm's variance, which would mean responders and
  non-responders rather than a uniform null -- a better question than the mean result, and one
  nothing in this literature asks. It does not replicate.
  GSE156557 gives median ratios of 2.03 (liver), 2.25 (pancreas) and 1.62 (spleen) over all
  disjoint control splits, which looks like a pattern until the null is drawn: with 5 treated
  against 3 scored controls the ratio follows F(4,2), whose median is ALREADY 1.21 and whose 75th
  percentile is 3.23, so those sit at the 58th to 67th percentile of no effect at all. The only
  well-powered comparison, 12 against 12 in GSE147436 where the null median is exactly 1.0, comes
  out at 0.78 and points the other way.
  `dispersion_test` stays, because the question is worth asking and the jackknife is what keeps
  the answer honest, but the answer on this evidence is no.
- **Seven adaptive estimators tried, none better than ridge plus averaging, and a design module
  that says so in advance.** The guards stop wrong answers but do not change what an experiment
  can detect, so the standard adaptive signal-processing toolkit was tried against the mouse 4F
  data: MVDR across the six tissues as a sensor array; diagonal per-CpG whitening; factor-model
  noise nulling via Woodbury; reference-channel cancellation using an animal's other tissues; an
  energy detector on dispersion rather than location; per-sample reliability from the discarded
  residual; and probe selection maximising the angle between age and identity.
  None beat a ridge clock with plain averaging, and the failures share a cause. MVDR looked 4.56x
  better in sample and came out 26 per cent WORSE than averaging on held-out animals. Diagonal
  whitening took held-out RMSE from 0.408 to 0.440 y because methylation noise is correlated, not
  independent. Factor nulling improved held-out reference arrays 10.8x in variance and made the
  real contrast worse (SE 0.0302 for ridge against 0.0334), because the reference cohort's noise
  directions are not the experiment's. Reference-channel cancellation gave negative leave-one-out
  R-squared on four of six tissues and a pooled gain of 0.55x. The dispersion result, 11.6x at
  p = 0.048, fell to 4.09x at p = 0.32 when two animals were dropped, and those two shared an age
  group with the most extreme control. The residual carried r = 0.066 of the error. Probe
  selection was unnecessary at an identity share already of 0.001.
  Four of the seven are sample support. Reed-Mallett-Brennan predicted only 2.34 dB of loss at 11
  animals and 6 tissues, which passes its own 3 dB rule, and MVDR still lost, so
  `adaptive_processing_affordable` reports the predicted loss and gates on the measured rule of
  two snapshots per channel.
  `measure_variance_budget` splits the noise (about 25 per cent between-animal, 75 within) and
  REFUSES to be used for planning unless it reproduces the contrast error actually observed:
  fitted in sample the components predicted 0.0118 y against an observed 0.0297.
  `measure_variance_budget` also takes the two arm sizes, so its prediction is for the contrast
  actually run rather than an assumed even split, and optional treated-arm residuals, so it can
  name WHY it refuses: on the 4F data the treated arm carries 10.8x the control arm's variance,
  and still 8.4x once the batch-confounded age group is dropped. That group also carries the
  headline split -- the between-animal share falls from 25 per cent to 6 once it is removed, so
  neither figure is settled at 10 to 11 animals.
  `assert_batch_not_confounded` refuses a layout where a batch is almost all one arm, which is
  what produced the dispersion result. `dispersion_test` ships the energy detector with the
  jackknife that killed it. `docs/detection-limits.md` records all seven.
- **The library path checked against the analysis it was built from.** The in vivo functions were
  written from this session's scratchpad analyses, and whether they reproduce them had never been
  checked -- an entry point that does not reproduce the result it was built from is worse than no
  entry point at all.
  The real 4F data run through `fit_shared_slope_clock`, `calibrate_in_experiment` and
  `assess_in_vivo_experiment` reproduces it exactly: +0.013 y (-0.121, +0.148) at p = 0.8388 and
  SE 0.065, with all six strata resolving (slopes 0.935 to 1.012, standard errors 0.009 to 0.019,
  r 0.997 to 1.000), the comparator automatically restricted to a 0.01 age gap, and 0.211 y
  detectable at 90 per cent power and 0.250 at 97. So the figure a reader gets from three library
  calls is the figure on the evidence page.
  `tests/test_in_vivo_pipeline.py` keeps that path under CI, planting a known effect and checking
  the three-function path recovers it, since the 4F data is not in the repository. Writing it
  caught a fixture bug worth recording: the aging direction must be SHARED between the cohort a
  clock is fitted on and the cohort it is applied to, or the clock reads noise and returns a null
  that looks like a real one.
- **In-experiment calibration, closing the last manual step in the corrected path.**
  `assess_in_vivo_experiment` took already-computed readings, so fitting the clock and calibrating
  it stayed manual -- and calibration is exactly where one of the four errors lives.
  `calibrate_in_experiment` and `StratumCalibration` measure each stratum's slope on untreated
  samples of known age from the experiment at hand, instead of borrowing a reference value.
  The 4F slopes measured in-experiment were 0.952, 1.012, 0.935, 0.983, 0.993 and 0.973, all near
  one, against reference values of 0.894, 0.959, 0.733, 0.890, 0.917 and 0.909, so reference
  de-attenuation over-corrected by 5 to 28 per cent -- enough that raw prediction beat
  de-attenuated prediction for most tissues, and switching to in-experiment calibration took the
  contrast's standard error from 0.076 to 0.065.
  It refuses a stratum whose reference samples span too little age, since a slope fitted across a
  narrow range is mostly noise, which is what left four of six mouse clocks unusable when each was
  fitted separately on its own small cohort. Strata that cannot be calibrated come back WITH their
  diagnosis rather than omitted, so a caller sees which ran backwards -- one mouse clock did, and a
  contrast read with it returns sign-reversed -- and which merely failed to resolve.
- **A guarded entry point for the in vivo layout, so the four errors need not be rediscovered.**
  `assess_reprogramming_experiment` covered the in vitro layout, and nothing covered the in vivo
  one, so anyone applying this work had to assemble the correct analysis from pieces and find the
  same four errors the hard way. `assess_in_vivo_experiment` and `InVivoAssessment` close that.
  It takes array-level readings with an animal map, an age per animal and the treated animals,
  then: averages within animal before anything else, since six tissues per mouse pooled as
  independent put the false-positive rate at 39.3% in simulation against a known-zero ground truth
  and 4.5% once animals were the unit; checks the arms for age balance and cuts the comparator to
  the overlapping range when they differ, which took the real 4F reading from +0.440 y at p=0.049
  to +0.002; refuses rather than guesses when matching leaves too few controls; records where the
  calibration came from rather than assuming it, since slopes measured in the 4F experiment were
  1.05 to 1.28 times the reference values; and reports through `excluded_above()` the smallest
  effect the design would actually have caught, so a null is never read as absence.
  All four were committed in this package's own in vivo analysis before being caught, and each
  pushes toward a publishable result, which is the case for making the corrected path the default
  one rather than a documented option.
- **The GSE156557 correction checked with disjoint splits, rather than assumed.** The corrected
  figures used leave-one-out, and simulation then put that construction's false-positive rate at
  67.2% against a known-zero ground truth where disjoint controls reached 5.8%. The previous entry
  claimed the conclusion survives anyway; claiming is not checking.
  Redone over EVERY disjoint split of the five old controls, with the across-split spread folded
  into the standard error so the choice of split is not free: liver gives -3.9 weeks (-33.8, +26.0)
  p=0.76 and -5.3 (-37.1, +26.5) p=0.68, pancreas +8.7 (-35.3, +52.7) p=0.64 and +12.9 (-39.9,
  +65.7) p=0.56, spleen -6.9 (-45.7, +31.9) p=0.68 and -9.0 (-61.9, +43.9) p=0.68.
  The conclusion holds, with every p between 0.56 and 0.76 and the signs still disagreeing across
  tissues. The intervals widen as predicted and the point estimates shrink toward zero. The check
  earned its keep on pancreas, whose borderline p=0.055 dissolves to 0.64: that near-significant
  reading was itself an artefact of the optimistic leave-one-out interval, which is what the
  simulation predicted and what assuming the conclusion would have missed.
- **The artifact claims are now reproducible from a known-zero ground truth, and leave-one-out
  turns out not to be a sufficient fix.** The README promised that every number is regenerated by
  `paper/reproduce.py`, which had become false for the rows citing this session's work. Table 12
  now simulates all three error modes with NO treatment effect whatsoever, so the mechanisms are
  checkable by a reviewer rather than asserted.
  Over 400 replicates: an age axis scored on its own controls carried a bias of -0.392 and called
  an effect significant in EVERY SINGLE RUN. Arrays counted as animals gave a 39.3% false-positive
  rate, falling to 4.5% when counted as animals. Age-imbalanced comparator arms manufactured +0.747
  years of apparent effect from nothing, falling to -0.016 once matched.
  The new finding: LEAVE-ONE-OUT REMOVES THE BIAS BUT NOT THE ERROR RATE. Rebuilding the axis
  leaving each control out took the bias from -0.392 to 0.053, but still produced a false positive
  67.2 per cent of the time, because each leave-one-out axis shares all but one of the same animals,
  so the scores are mutually correlated and their variance is understated. Only a control group
  DISJOINT from the axis reached nominal, at a bias of -0.000 and a rate of 5.8 per cent.
  This applies to this package's own corrected GSE156557 figures, which used leave-one-out: their
  intervals are optimistic. The conclusion is unaffected, since they were non-significant already
  and a wider interval only strengthens that, but it is recorded rather than left implicit.
  `assert_axis_excludes_scored_samples` now says so in its own documentation.
- **A synthesis page, so the evidence is usable by someone who was not here.** The reprogramming
  documentation had grown to 2,835 lines with this session's findings stacked newest-first, so a
  reader met each correction before the thing it corrected, and nowhere stated what the four
  datasets collectively show. `docs/osk-evidence.md` is that statement: the four systems and their
  estimates side by side, the four ways to manufacture a positive result and the guard that
  refuses each, what the methods contribute, what would settle the rest, and which script
  reproduces which claim.
  The headline it carries: four systems across two species, two factor sets, in vivo and in vitro,
  and three estimators show no retained rejuvenation, with point estimates straddling zero and
  most of them positive. The strongest single statement available is that seven months of
  doxycycline in 4F mice produces no retained epigenetic rejuvenation detectable at the
  tenth-of-lifespan scale.
  It also states plainly what the evidence is NOT: not that reprogramming does nothing. Clock
  readings do drop, and functional benefits reported elsewhere are not addressed at all. The claim
  is narrow -- the methylation-clock component surviving identity correction is small or absent at
  the resolutions these experiments reach.
  The README gains a row for the circular-axis error and points its reprogramming row at the
  synthesis.
- **A circular age axis manufactures 81 per cent of a lifespan, and the guard that refuses it.**
  "Define an aging signature from young versus old, then show the treatment moves toward young" is
  among the commonest analyses in the rejuvenation literature, and it is CIRCULAR whenever the
  controls that built the signature are also scored on it: they partly fit their own noise and are
  pushed outward along the axis, while an independent treatment group cannot be, so the treatment
  group lands closer to young for no biological reason.
  GSE156557 shows the size of it. Naturally aged mice two weeks after a single transient cycle of
  OSKM -- exactly the retained-rejuvenation question -- with young controls at 13 weeks and old at
  54, five animals per group across liver, pancreas and spleen, and an age axis built from the
  dataset's own young-versus-old contrast so no cross-platform clock is needed. Its RRBS CpGs
  cannot be read by an array clock, which is why the dataset had been passed over.
  Read naively it looks strongly positive: liver -33.0 weeks at p=0.016, which is -81.2% of the
  real age gap, pancreas -9.2 weeks at p=0.299 and spleen -21.1 at p=0.189, all three negative.
  Liver alone would read as reprogramming reversing four fifths of a real age gap and holding it
  two weeks after the factors were switched off.
  Rebuilding the axis leaving each control out destroys it. The old controls sit at precisely
  +41.0 weeks, the WHOLE age gap, in every tissue, because the axis was built to put them there;
  held out, the same animals fall to +14.5 weeks in liver, +8.8 in pancreas and +29.9 in spleen.
  The effects collapse with them: liver -33.3 becomes -6.8 (-30.1, +16.4) p=0.512, pancreas -9.3
  becomes +22.9 (-0.6, +46.5) p=0.055 REVERSING SIGN, and spleen -21.3 becomes -10.2 (-47.1,
  +26.6) p=0.540. Nothing survives and the signs stop agreeing with each other.
  So the dataset best suited to this question gives no evidence of retained rejuvenation once the
  circularity is removed, agreeing with the other three systems -- the replication this package was
  looking for, just not the result the naive analysis promised.
  New in the library: `assert_axis_excludes_scored_samples`, which refuses to score a sample on an
  axis it helped define and names the overlapping samples.
- **An independent replication in a third system: OSK in human neurons.** Every result here
  rested on two datasets. GSE147436, the in vitro arm of Lu et al. 2020, is a third and an
  unusually clean one: differentiated SH-SY5Y neurons with OSK against a tTA control in the SAME
  cultures, across three damage conditions and three biological replicates. Protocol-matched by
  construction, human so Horvath applies directly, and OSK rather than OSKM, so it tests the
  factor set rather than the four-factor cocktail.
  A search for an independent IN VIVO mouse replication came up short, which is worth recording:
  GSE156557 is mouse in vivo OSKM but RRBS, whose CpGs do not map onto an array-probe clock
  without coordinate conversion and uncertain overlap, and the mouse 4F array series already
  analysed appears to be the only array-based in vivo one available.
  Paired within condition and replicate, anchored at each control's own linear predictor: +1.927 y
  undamaged, +1.151 y at one day of damage and +0.344 y at nine days post, pooling over 12 pairs
  to +0.942 y (-1.035, +2.919) p=0.317. Every condition positive, none significant. At SE 0.898
  the design excludes 13.9% at one year, 51.0% at two, 87.3% at three and 100% at five -- a
  weaker instrument than the in vivo design.
  But the DIRECTION settles what power cannot: the point estimate is positive, and no identity
  projection can rescue a rejuvenation claim from it. Removing identity change moves a
  reprogramming contrast toward zero FROM BELOW, NEVER FROM ABOVE, which is what the 85 to 90 per
  cent identity shares mean. A contrast that starts above zero cannot be projected into
  rejuvenation.
  Three independent systems now agree, across species, cell type and factor set: human
  fibroblast-to-iPSC sorted fractions at -1.69 to +2.24 depending on estimator, mouse 4F in vivo
  over six tissues at +0.013 y (-0.121, +0.148) excluding above 0.25 y at 97% power, and human
  neurons under OSK at +0.942 y (-1.035, +2.919) excluding above 3 y at 87%.
  Caveats: SH-SY5Y is a neuroblastoma line rather than primary neurons, and Horvath reads these
  cultures at 64.9 y, meaningless in absolute terms though the contrast remains interpretable. OSK
  ran for five days. No identity subspace was projected out, for want of a neuron differentiation
  trajectory, but the positive sign makes that moot.
- **The shared clock validated out-of-sample, and calibration moved to the experiment at hand.**
  The shared clock carried a caveat: the mouse reference has no animal identifier, so
  cross-validation could not be clustered by animal. That was testable rather than unavoidable --
  the 4F CONTROL animals are an untouched test set from a different experiment, with known ages
  and known animal structure. Predicting 17 control animals across 95 arrays spanning 0.25 to
  2.24 y gives an animal-level MAE of 0.120 y against the reference held-out 0.107, a correlation
  of +0.999 and a residual SD of 0.086. So the un-clustered cross-validation was about 12 per cent
  optimistic, not badly so, and the concern is now a measured quantity rather than a flag.
  The correction it turned up matters more. The calibration slopes measured IN THIS EXPERIMENT
  are 0.952, 1.012, 0.935, 0.983, 0.993 and 0.973 -- all near one, and 1.05 to 1.28 times the
  reference values used for de-attenuation. Raw prediction therefore beats de-attenuated
  prediction for most tissues (liver 0.040 against 0.096, lung 0.084 against 0.457), because
  dividing by a reference slope corrects for an attenuation this experiment does not have. WHEN
  CONTROL ANIMALS OF KNOWN AGE ARE PRESENT, CALIBRATION BELONGS TO THE EXPERIMENT AT HAND.
  Recomputing the age-matched contrast: reference slopes give +0.002 y (-0.154, +0.158) p=0.983 at
  SE 0.076, and in-experiment slopes give +0.013 y (-0.121, +0.148) p=0.839 at SE 0.065. That
  excludes 0.15 y at 63.4% power, 0.20 at 86.7%, 0.25 at 97.0% and 0.50 at 100%.
  So in its final form: SEVEN MONTHS OF DOXYCYCLINE IN 4F MICE PRODUCES NO RETAINED EPIGENETIC
  REJUVENATION DETECTABLE AT THE TENTH-OF-LIFESPAN SCALE, at +0.013 y (-0.121, +0.148), with
  effects above 0.25 y excluded at 97 per cent power and above 0.20 y at 87.
  One oddity worth naming: kidney's adjusted error of 0.546 y against a correlation of +0.998 is
  an OFFSET rather than a scaling error, with predictions about 0.65 y high throughout. That
  cancels in a within-experiment contrast but would wreck any absolute age reported for a kidney.
- **Sharing one clock across tissues doubles the in vivo bound's resolution.** The in vivo
  analysis used only liver and muscle, because three of six tissue clocks did not resolve and
  lung had none at all. That is a training-data problem rather than biology: liver had 1119
  reference arrays, spleen 80, skin 49, lung 22. Fitting ONE weight vector across every tissue at
  once, with an unpenalised intercept per tissue to absorb the offset, lets the small tissues
  borrow the age signal from the large ones.
  Every tissue then resolves: kidney +0.894 +/- 0.017 against 0.678 +/- 0.192 failing, liver
  +0.959 +/- 0.006 against 0.790 +/- 0.029, lung +0.733 +/- 0.051 against no clock at all, muscle
  +0.890 +/- 0.015 against 0.652 +/- 0.066, skin +0.917 +/- 0.037 against 0.445 +/- 0.260 failing,
  and spleen +0.909 +/- 0.027 against -0.307 +/- 0.493 INVERTED -- its separate clock ran
  backwards, which would have reversed the sign of any contrast read with it. Slope standard
  errors fall roughly tenfold and the slopes sit closer to one, so less de-attenuation is needed.
  Reading the 4F contrast with all six tissues, animal as the unit: all controls give +0.440 y
  (+0.002, +0.878) at p=0.049, and age-matched controls give +0.002 y (-0.154, +0.158) p=0.983 at
  SE 0.076, against the two-tissue version's -0.039 y (-0.290, +0.212) at SE 0.121 -- a 1.6x
  tightening. The unmatched reading being nominally significant toward FASTER aging shows the age
  confound does not merely add noise, it manufactures a publishable result.
  What the design now excludes: 26.2% power at 0.10 y, 50.9% at 0.15, 91.1% at 0.25 and 100% at
  0.50. SO THIS EXPERIMENT EXCLUDES RETAINED REJUVENATION ABOVE ABOUT A QUARTER-YEAR, A TENTH OF
  MOUSE LIFESPAN, AT 91% POWER, where the two-tissue analysis reached only half a year. The point
  estimate is +0.002 y, about as close to zero as an estimate can land.
  Caveats: the shared clock's held-out error of 0.107 y may be optimistic, since the mouse
  reference carries no animal identifier and cross-validation could not be clustered by animal --
  the very error `assert_one_row_per_subject` exists to refuse. Calibration slopes are far less
  sensitive to that than the error figure, and the slopes are what the de-attenuation uses. The
  penalty is light at 1.0 over 12,518 probes and 1,621 arrays, and this remains one experiment,
  one strain, one seven-month protocol.
  New in the library: `fit_shared_slope_clock` and `SharedSlopeClock`, which expose the shared
  probe weights, each stratum's intercept, held-out error and correlation, and a verdict.
- **The two in vivo mistakes are now library guards.** Both errors corrected below are ones a
  lab running an in vivo OSK experiment would make, and neither was caught by the library:
  `assess_reprogramming_experiment` clustered donors for the in vitro layout but had nothing for
  tissues nested in animals, and no check on age balance between arms.
  `check_arm_balance` measures the age gap between arms and how much of the comparator has no
  match at all. On the 4F ages it reports a gap of 0.40 with 60 per cent of controls below the
  treated floor of 1.75, and says why that matters: a clock reads age, so the difference enters
  the estimate whatever the treatment did. `ArmBalance` carries the means, the treated floor, the
  unmatched fraction and a verdict.
  `assert_one_row_per_subject` refuses an analysis that counts measurements where it should count
  subjects, naming the damage rather than merely refusing: 168 measurements from 30 subjects
  overstate precision by about 2.4x. Arrays are not people, and they are not animals either.
- **Arrays are not animals either, so the in vivo bound was about twice as tight as it should
  have been.** This package was built around the rule that arrays are not people, and the in vivo
  analysis broke that rule in its own headline. The 4F mouse experiment has 168 arrays from 30
  ANIMALS -- every mouse contributes six tissues -- so pooling tissues as independent overstates
  precision, and the effective sample size is 30, not 168. An injection check put the
  array-as-unit estimator's false-positive rate at 18.3% against a nominal 5.
  The ages are also imbalanced: treated animals average 1.94 y and start at 1.75, while controls
  average 1.54 and reach down to 0.25, so much of the control arm has no treated counterpart at
  any age. With the animal as the unit, all controls give +0.522 y (-0.051, +1.095) p=0.072 while
  age-matched controls (both arms at or above 1.75 y, 13 against 13) give -0.039 y (-0.290,
  +0.212) p=0.75. THE APPARENT ACCELERATED AGING WAS THE AGE CONFOUND: it vanishes entirely on
  matching, so matching is mandatory here rather than a refinement, and the crude unmatched
  reading would have reported 4F animals aging FASTER at p=0.07.
  What the corrected design excludes at SE 0.121 on 13 animals per arm: 13.1% power at 0.10 y,
  54.2% at 0.25 y, 98.5% at 0.50 y and 100% at 0.75 y. So the experiment excludes retained
  rejuvenation above about half a year, a fifth of mouse lifespan, at 98.5% power, with roughly
  even odds at a quarter-year effect. That is a real and useful bound, and it is the honest
  version of the 0.22 y bound claimed earlier, whose standard error was about half what it should
  have been.
  Two further corrections: only the LIVER and MUSCLE clocks both resolve and are not inverted,
  not the four claimed earlier; and the point estimate is now marginally negative rather than
  positive, though at p=0.75 its sign carries no information.
- **The identity machinery discriminates: 0.1% in vivo against 85-91% in vitro.** Every null
  here rests on projecting an identity subspace out of a contrast, and the obvious objection is
  that such a projection might simply remove whatever it is pointed at, making a retained
  estimate near zero meaningless. In vivo partial reprogramming is the test, since it does not
  convert one tissue into another, so the same machinery must find a SMALL share there.
  On the 4F mouse in vivo experiment -- 168 arrays, 12,518 probes, five tissues with working
  clocks, seven months of doxycycline against wild-type controls -- with the subspace taken from
  the data's own between-tissue variation at rank 3 capturing 87.7% of it, the identity shares
  are 1.2% for kidney, 0.0% for liver, 1.3% for muscle, 0.7% for skin and -2.6% for spleen,
  pooling to 0.1%. In vitro the same metric gives 85.2% to 90.6%: three orders of magnitude
  apart, from the same construction. The machinery finds the confound where it must exist and
  essentially none where it must not, so the in vitro nulls are not artefacts of over-removal --
  answered with data rather than argument, which is the only way it could be answered.
  The second consequence matters more: THE IN VIVO RESULT NEEDS NO SUBSPACE CORRECTION AT ALL.
  With a share near zero the raw contrast already IS the retained estimate, so the in vivo bound
  of +0.078 y (-0.063, +0.218) stands without depending on any of this machinery, which makes it
  the most trustworthy number in the package precisely because it needs the least from these
  methods. All five tissues also move the same way, and it is POSITIVE: treated animals read as
  marginally older.
  What this does NOT show: the mouse subspace is tissue-versus-tissue, the axis for conversion
  BETWEEN tissues, while the in vitro subspace was built from somatic-to-iPSC trajectories, the
  pluripotency axis, which cannot be defined here for lack of iPSC samples. So it establishes
  that in vivo 4F does not move tissues toward one another, not that it produces no
  dedifferentiation of any kind.
- **The null's width must be fixed before the answer is read.** Auditing the widened null
  against the real data raised a red flag that turned out to be wrong, and a real problem under
  it. The flag: the donor SE collapsed from 1.09 to 0.18 as the null widened, which looked like
  a null quietly absorbing the effect. It is not -- the identity share HOLDS at 85 to 90 per
  cent across every width rather than climbing toward 100, so a wider null is not eating the
  contrast.
  The real problem: reading the sorted contrast at widths 3, 5, 8 and 12 gives retained
  estimates of +2.38, +0.78, -0.08 and +1.17 y with donor SDs of 2.18, 0.77, 0.36 and 1.02. A
  width picked by whichever gave the tightest interval lands on 8 and reports -0.08 +/- 0.38, a
  far more publishable number than anything else in this package.
  That swing is NOT pure noise. Resampling the four donors at fixed width puts about 40 per cent
  relative error on each donor SD (0.29 on 0.77, 0.15 on 0.36, 0.29 on 1.02), right for four
  donors but not enough to span 0.36 to 2.18, so width genuinely affects the donor spread. The
  trouble is that a bootstrap over the same four donors has NO held-out donors, so it cannot
  separate a real variance reduction from one that merely suits these four. With four donors the
  question is unanswerable from the inside, which makes selecting width on the outcome the
  post-selection error already guarded for rank, and here an unfalsifiable one.
  Also recorded: the nominal rank-3 null this package reports has an identity share of 107.5 per
  cent, above 100. The identity projection removes more than the total movement, which happens
  when the identity and retained components move in OPPOSITE directions, so the retained estimate
  there is a difference of two opposing terms -- worth stating plainly rather than leaving inside
  a rounding.
  New in the library: `width_for_energy`, which fixes the width from the subspace's own spectrum
  before any contrast is read. The bootstrap union reaches 0.846 by width 3 and 0.933 by 5, so a
  0.95 target gives 6 and a 0.90 target gives 4. None of this touches the previous commit's
  design result, which held the donor SD fixed at its observed value and varied only basis error.
- **Widening the null removes the power ceiling, so the decisive experiment is eight donors.**
  The calibration below left one hard constraint: basis error floors the combined standard error
  at 1.18 y, capping power at a three-year effect near 70% however many donors are added. A hard
  null steered at an ESTIMATED interference subspace is precisely what degrades under estimation
  error, and the robust-beamforming treatment is to widen the null until it contains the
  uncertainty region, trading gain for insensitivity.
  Resampling the trajectory set, recomputing the subspace per draw and spanning every resulting
  basis gives the directions the subspace could have occupied. Nominal rank 3 gives a held-out
  MAE of 5.74 y at r = +0.899 with a basis SE of 1.181; width 5 gives 6.40 y, +0.881 and 0.347;
  width 12 gives 6.55 and 0.232; width 20 gives 6.78 and exactly 0.000. So widening from 3 to 5
  costs 0.66 y of clock accuracy, on a clock already at 5.74, and cuts basis error by 70%.
  What that buys in power at three years: four donors 37.4% nominal against 36.6% widened, six
  48.7% against 74.8%, EIGHT 54.1% AGAINST 89.2%, twelve 59.4% against 97.7%. The 70% ceiling
  was a design parameter, not a law. Below about six donors the widening does not help, since the
  extra estimation offsets the gain, so it is a choice that pays once the contrast arm is
  adequate. At width 20 the basis error is exactly zero because the null then contains the whole
  bootstrap span and no resampled subspace can move the estimate -- the degenerate limit rather
  than a free lunch, costing a full year of accuracy.
  New in the library: `widen_subspace_for_uncertainty`, whose result is a drop-in constraint for
  `fit_identity_blind_clock`. It refuses a width narrower than the nominal rank, since that is a
  narrowing rather than a widening.
- **What the nulls are actually worth, and it is less than it looked.** Three instruments
  agreeing on zero is worthless unless the pipeline can detect an effect that is really there,
  and none of the subspace machinery had been calibrated against a known answer. Injecting a
  known retained effect into the real CD13 baselines and recovering it with the identity-blind
  clock: the estimator is UNBIASED, recovering +0.01, -0.98, -1.94, -3.00, -5.04 and -8.05
  against true values of 0, -1, -2, -3, -5 and -8, with a false-positive rate of 6.8% at the
  null on four donors.
  The power is sobering: 10.0% at one year, 24.0% at two, 47.8% at three, 89.0% at five and
  99.5% at eight. AT FOUR DONORS A REAL THREE-YEAR RETAINED EFFECT IS MISSED MORE OFTEN THAN
  NOT, so the nulls reported here rule out LARGE effects of five years and up while saying very
  little about two or three. They bound the effect loosely; nothing here shows that
  reprogramming does nothing.
  A first version of this calibration was far more flattering, giving 80% power at one year and
  an SD of 0.24 y. It injected one identical delta per donor with only per-CpG array noise,
  omitting between-donor biological variation, which is the dominant term. Matching the
  simulated donor spread to the observed spread moved power at three years from 100% to 48%.
  Including basis uncertainty at its measured SE of 1.20 y: four donors give a total SE of 1.56
  and about 44% power at three years, eight give 1.42 and 55%, twenty give 1.29 and 64%, fifty
  give 1.24 and 68%. POWER AT THREE YEARS SATURATES NEAR 70% HOWEVER MANY DONORS ARE ADDED,
  because basis error floors the total SE at 1.20.
  This corrects two earlier design statements here, each of which priced one arm in isolation:
  the culture-count table priced donors while ignoring the subspace, and the trajectory-count
  table priced trajectories while ignoring donor sampling. Neither arm alone reaches the
  question. The decisive experiment needs both, and only the trajectory arm can be paid for
  with public data: about eight donors with sorted fractions, against a subspace pinned by
  public differentiation data, detects a three-year effect roughly two times in three.
- **A clock constrained to have no response to identity change at all.** Everything else here
  removes identity change AFTER reading a clock never designed to ignore it. The
  array-processing treatment is the reverse: give the filter a null in the interference
  subspace, then fit. Projecting the design matrix onto the orthogonal complement of the
  subspace before ridge regression yields a weight vector satisfying U-transpose w = 0 exactly,
  to machine precision rather than approximately, so a retained estimate becomes a direct
  reading rather than a difference of two projections, and the blindness is a property of the
  instrument that an independent aged cohort validates.
  Fitted on 656 aged arrays over 334 CpGs: unconstrained ridge reaches a held-out MAE of 5.55 y
  at r = +0.850 with an identity response of 0.353, while the rank-3 constrained fit takes that
  response to 4.7e-17. A freshly fitted ridge clock puts 35 to 40 per cent of its weight norm
  inside the identity subspace, where Horvath sits near 2 per cent, and at one penalty the
  constraint cost 0.29 y of held-out error while slightly improving correlation.
  Reading the sorted contrast: the unconstrained clock raw gives -13.30 y (-17.25, -9.34) at
  p = 0.0018; the same clock with identity projected out gives +0.81 y (-1.93, +3.56) p = 0.415;
  the constrained clock read directly gives +2.24 y (-1.15, +5.63) p = 0.126; and the
  constrained clock with the projection applied as well gives +2.24 y to the digit. That last
  identity is the self-consistency check -- projecting a subspace out of a clock already blind
  to it must change nothing, and it changes nothing.
  So three instruments and three estimators now agree: Horvath with post-projection at -1.69 y
  p = 0.235, a fitted clock with post-projection at +0.81 y p = 0.415, and an identity-blind
  clock at +2.24 y p = 0.126, two of them positive. That convergence is worth more than any
  single interval. The raw -13.30 y at p = 0.0018 is what a naive analysis with a fitted clock
  would have published.
  New in the library: `fit_identity_blind_clock` and `IdentityBlindClock`, which expose
  `identity_response`, `blind`, `constraint_cost` and a verdict, and which refuse to return a
  clock whose constraint silently failed, since that would be an ordinary clock wearing a
  guarantee.
- **The age floor cannot tell a relevant subspace from an irrelevant one, and the failure
  favours the irrelevant.** Rank adjudication checks that a subspace does not absorb
  chronological age. That is necessary and NOT sufficient. Splitting the 23 trajectories by
  direction and applying each basis to the same sorted contrast: all identity change pooled at
  rank 4 gives an identity share of 90.0%, age kept 0.980, retained -1.69 y p = 0.235;
  de-differentiation only at rank 3 gives 87.9%, 0.977, -2.12 y p = 0.150; and differentiation
  only -- the WRONG direction for this contrast -- gives 16.0%, age kept 0.999, retained
  -18.44 y at p = 0.0011.
  So a basis built from differentiation trajectories, applied to a de-differentiation contrast,
  reports the whole raw effect as retained rejuvenation at p = 0.001 while scoring the BEST age
  retention of any candidate. The age floor is anti-correlated with relevance over the range
  that matters, because the wrong-direction subspace passes most easily precisely in virtue of
  barely touching the clock. Someone could follow this package's documented procedure exactly,
  pass every check it published, and report a twenty-year rejuvenation that is entirely an
  artefact of a basis pointed the wrong way.
  What separates them is the identity share: the fraction of the clock's MOVEMENT the subspace
  accounts for, 90% and 88% for the matched bases against 7-16% for the wrong one. This is the
  clock-projected share and not a norm overlap -- the subspace meets the clock in about 2% of
  its norm while accounting for most of its movement, since a weighted sum cares about
  alignment with high-weight CpGs rather than norm fraction, so a norm-coverage metric ranks
  the candidates correctly but flags all of them.
  New in the library: `SubspaceRelevance` computes the identity share as a ratio of means,
  never a mean of ratios, and `require_relevant_subspace` refuses a retained estimate below
  50%, because that number is not a retained estimate but the untouched contrast under another
  name, which will look large and significant for exactly the wrong reason.
- **Rank and trajectory set must be adjudicated TOGETHER, and a stale rank manufactured a
  result.** Acting on the diversity finding, a third independent experiment was added:
  GSE31848, a 450k panel of 29 independently derived iPSC lines, 19 ES lines and 22 primary
  somatic samples plus ES-to-NPC/OPC and iPS-to-NPC/OPC arms, giving seven distinct start/end
  pairs covering identity change in both directions.
  Holding rank at 2, the basis error fell as predicted from 1.68 to 1.20 AND the retained
  estimate jumped from -2.76 to -4.48 y at p = 0.0037. That looked like the result this whole
  analysis had been working toward. It was an artefact. Rank 2 had been adjudicated for FIFTEEN
  trajectories; re-adjudicating against the same 656 aged arrays on the enlarged set gives age
  retention of 0.973, 0.953, 0.959 and 0.980 for ranks 1 to 4, failing the floor at rank 5, so
  the adjudicated rank rises to 4 -- where the estimate is -1.69 y (-5.31, +1.93) p = 0.2347.
  The entire apparent result was the stale rank.
  WHY HOLDING RANK FIXED IS NOT CONSERVATIVE: a more diverse trajectory set spans more identity
  directions, so a rank chosen for the smaller set becomes a compromise that fits any one
  contrast worse, removes less identity, and inflates whatever is reported as retained. Adding
  data while holding rank fixed biases the result TOWARD finding an effect.
  Note also that with the diversified set the estimate is no longer rank-robust, spanning -1.69
  to -5.27 across ranks where the fifteen-trajectory set gave -3.13 to -6.03: sharpening the
  basis made the rank choice matter more, not less.
  New guard: `assert_rank_was_adjudicated_for` refuses a subspace whose rank was adjudicated on
  a different trajectory set, so this cannot happen silently again.
- **Trajectory DIVERSITY, not count, is what sharpens the subspace, and it makes the decisive
  experiment far cheaper.** Basis error carries 88% of the variance and the square-root law
  priced the fix at about sixty independent trajectories against fifteen in hand. If those had
  to come from OSK experiments the cost would be prohibitive. They do not: the subspace is a
  property of what methylation does when a cell changes identity, so ANY identity-change
  trajectory informs it. Tested with an independent retroviral OSKM time course already pinned
  in the registry (GSE54848, sharing no donors, protocol or laboratory).
  How the series is counted matters, since its five endpoints share one day-0 start and all
  finish pluripotent -- one experiment with five endpoints, not five independent trajectories.
  All four countings: original 15 gives -3.13 y (-8.32, +2.07) p = 0.236 at basis SE 2.43;
  pooled as one, 16 gives -2.76 y (-6.25, +0.72) p = 0.112 at 1.21; as two, 17 gives -2.86 y
  (-5.99, +0.27) p = 0.067 at 0.77; as five, 20 gives -3.09 y (-6.09, -0.10) p = 0.045 at 0.60.
  THE CONSERVATIVE COUNTING IS WHAT THIS PACKAGE REPORTS: -2.76 y (-6.25, +0.72) p = 0.112,
  which still does not resolve. The p = 0.045 at the most generous counting is NOT this
  package's result; treating it as one would be exactly the error of counting correlated
  vectors as independent draws.
  The striking part is the basis error: one independent experiment halves it, 2.43 to 1.21,
  where the square-root law predicts a 3% improvement. The law assumed exchangeable draws and
  these are not -- the original fifteen were three fibroblast-to-iPSC contrasts that SHARE
  their iPSC endpoint plus twelve lineage conversions pointing a different way, so a clean
  independent fibroblast-to-pluripotent trajectory anchors the leading direction they left
  loose. The sixty-trajectory estimate was therefore wrong, in the useful direction.
  This changes the economics: the expensive half, pinning the identity subspace, can be done
  with public data that already exists and costs nothing, since every differentiation course,
  lineage conversion and iPSC derivation ever deposited is a candidate. What a laboratory must
  generate is only the sorted-fraction arm. The point estimate moves only from -2.76 to -3.13 y
  across all four countings, so the subspace is neither inventing the effect nor erasing it.
- **Rank selection error measured, and the worry was unfounded.** Rank 2 was adjudicated
  against 656 aged arrays with a retention floor of 0.90 and then used as if certain: rank 2
  keeps 95.8% of the age signal and rank 3 keeps 81.2%, so the floor separates them and the
  floor was a choice. Selecting a model from data and reporting inference as though it were
  fixed in advance is post-selection bias, and the transient analysis gave every reason to
  worry, swinging -19.47 to -10.33 to -3.68 across ranks 1 to 3.
  Varying the rank deliberately on the sorted contrast: rank 1 gives -3.73 (-6.54, -0.92)
  p = 0.0242; rank 2 -3.13 (-6.26, +0.00) p = 0.0501; rank 3 -5.80 (-9.49, -2.11) p = 0.0154;
  rank 4 -6.03 p = 0.0138; rank 5 -5.94 p = 0.0163. The estimate is RANK-ROBUST, every rank
  giving the same sign and three to six years, because the sorted within-culture design is far
  better conditioned than the transient one whose trajectories shared an iPSC endpoint.
  The adjudicated rank is the LEAST significant of the five: ranks 1, 3, 4 and 5 all clear 0.05
  and rank 2 does not. Switching to rank 3 to report p = 0.015 would be selection on the
  outcome, so the reported figure stays the one the adjudication chose, which happens to be the
  most conservative available -- the right way round for a selection rule to fail.
  Re-adjudicating the rank inside each bootstrap draw, so model choice and basis estimation
  propagate together, the chosen rank varies (rank 2 in 59% of draws, rank 3 in 29%, rank 4 in
  8%) but the estimate becomes -3.13 y (-8.75, +2.50) p = 0.274 at SE 2.85, against 2.69 with
  the rank fixed. Rank selection adds 0.94 y in quadrature and the basis still carries 88% of
  the variance: the subspace estimate, not the rank, is what limits this result.
- **The identity basis was never known, and it carries most of the error.** Every estimate in
  this package treated the subspace basis as exact. It is not: it is an SVD of fifteen finite
  trajectory samples. In array processing this is the sample-covariance problem, where an
  interference subspace estimated from finite snapshots cancels imperfectly and the residual
  leaks into the output; here the leak lands directly in the retained component.
  Bootstrapping the TRAJECTORIES (not the samples -- the basis is what carries this
  uncertainty) over 400 draws, recomputing the rank-2 subspace each time: the retained estimate
  is -3.13 y (-8.46, +2.20) p = 0.2479, against -3.13 y (-6.26, +0.00) p = 0.0501 with the
  basis treated as known. 87% of the variance is basis uncertainty and only 13% is donor
  sampling.
  THIS SUPERSEDES TWO EARLIER CLAIMS. The retained estimate was never at the exact edge of
  detectability at p = 0.0501; it is p = 0.25 once not knowing the subspace is accounted for.
  And the culture-count design table priced the wrong resource: no number of sorted cultures
  touches 87% of the variance.
  What moves it is more independent identity trajectories, since basis error falls as their
  square root. Anchored at the measured 2.51 y spread at fifteen trajectories: 30 give a
  combined SE of 2.03 and a half-width of 3.97; 60 give 1.59 and 3.12, which clears zero; 90
  give 1.42 and 2.78. Roughly 60 independent trajectories, four times what exists, would bring
  the interval clear of zero at the measured point estimate, and even that assumes the estimate
  holds as the basis sharpens, which it need not. The donor-sampling floor alone is +/-1.93 y,
  which WOULD clear zero at -3.13: the subspace, not the sample, is what keeps this from
  resolving.
  New in the library: `propagate_subspace_uncertainty` bootstraps a trajectory set for any
  estimator built on a subspace, and `SubspaceUncertainty` reports the combined error, the
  basis share, Welch-Satterthwaite degrees of freedom, and how many trajectories would clear
  zero -- returning None when sampling error alone exceeds the estimate, since a sharper basis
  cannot rescue that.
- **Where the sorted contrast's variance lives, and what the decisive experiment costs.** At
  p = 0.0501 the temptation is to find a model reading 0.049; this asks where the variance is
  instead, which answers what to buy and does not depend on which side of the threshold the
  estimate falls. Decomposing the eleven within-culture contrasts: donor explains 11% of the
  sum of squares, timepoint 23%, residual 66%, with a within-donor SD of 6.22 y against a
  between-donor component that estimates to ZERO (ICC = 0.000).
  That is counterintuitive and it matters. Every donor's retained value sits inside the same
  within-donor spread, so there is no donor-level variance to average down, the standard error
  depends only on the TOTAL number of sorted cultures, and donors trade against timepoints one
  for one: four donors at six days gives SE 1.27 and eight donors at three days gives 1.27
  exactly. So the decisive experiment is far cheaper than recruiting ten donors with a
  failed-to-reprogram arm -- about forty-eight sorted cultures detects the measured 3.13 y at
  80% power, and sorting more timepoints out of cultures a lab already runs costs a fraction of
  recruitment.
  The caveat it rests on: a between-donor variance of zero is a moment estimate from four
  donors truncated at zero, so it is a floor and not a measurement. A design assuming strict
  interchangeability would be betting on it, so the row to plan from is six donors by six days
  rather than four by twelve.
  Also recorded: `time_course` (GSE54848) was checked for additional comparator donors and has
  none -- it is replicates of one line's day 0 to 28 trajectory plus the H9 and 201B7
  established lines. Four donors is the ceiling for the protocol-cancelling design in public
  data.
- **The in vivo null re-run under the analysis built to overturn it, and it holds as a
  BOUND.** The in vivo grid was first reported as eight separate cells with Holm correction and
  nothing survived -- the most conservative analysis available, which leaves a fair objection
  open: perhaps the conservatism produced the null rather than the biology. Re-run under the
  analysis most likely to find an effect: within each tissue the clock reading is regressed on
  treatment AND chronological age, absorbing the arm-to-arm age gap that produced the earlier
  -0.573 y false positive rather than leaving it in the treatment coefficient; the contrast
  stays protocol-matched; each tissue is de-attenuated by its own calibration slope; and the
  tissues are combined by random-effects fusion, which borrows strength instead of testing each
  alone. Per tissue: liver +0.010 (SE 0.072), muscle +0.169 (0.075), kidney +0.202 (0.074),
  skin -0.195 (0.145). Spleen is excluded because its calibration slope is -0.307, so the clock
  reads age backwards, the package's own reads_backwards guard blocks it, and dividing by a
  negative slope silently flips a contrast's sign -- including it would be a sign error dressed
  as a fifth data point.
  Fused across the four working clocks, with Q = 8.43 on 3 df (p = 0.038, so the tissues
  genuinely differ and random effects is the right model): +0.078 y (-0.063, +0.218) p = 0.28.
  The null survives the analysis built to overturn it, and the estimate is faintly positive --
  toward older, not younger.
  What matters more is the KIND of null. It is not an underpowered shrug: the interval is only
  +/-0.14 y wide, so the effect of in vivo OSK on these clocks is bounded above by about 0.22
  years, under 9% of a mouse lifespan and well under the published in vivo claims. A bound says
  what the experiment ruled out; eight failed tests say only that eight tests failed.
- **Both confounders handled by construction rather than subtracted, giving the cleanest
  estimate in the package.** Every estimate here fought two confounders by subtracting noisy
  estimates of each, compounding their errors: correcting the pooled transient estimate that
  way gave an interval eleven years wide. The continuous reprogramming series does better and
  was sitting in the registry unused. It carries SSEA4 and CD13 sorted fractions from the SAME
  cultures across four donors and three timepoints -- SSEA4 marks cells acquiring pluripotency,
  CD13 marks cells that kept fibroblast identity, and both came out of one dish having taken
  the same protocol for the same days. So SSEA4 minus CD13 cancels the protocol's cost BY
  CONSTRUCTION: one error, not two. Identity is then removed at the rank the 656 aged arrays
  adjudicated, leave-donor-out, since two of these donors contribute trajectories themselves.
  Donor-clustered: total -21.99 y (-27.63, -16.36) p = 0.0011; identity -18.87 y
  (-25.35, -12.38) p = 0.0027; RETAINED -3.13 y (-6.26, +0.00) p = 0.0501. Identity change is
  85.8% of it, higher than the 69.8% for iNSC conversion, which is what continuous
  reprogramming should look like since these cells travel further toward pluripotency.
  Three things stated precisely. It does NOT clear 0.05 -- p = 0.0501 with an upper bound of
  +0.00 to two decimals -- so calling it significant would be a rounding error dressed as a
  finding. It AGREES with the -3.11 y pooled across thirteen different donors in a different
  protocol, and neither was constructed to match the other. And it is the STRONGEST
  intervention available, running far longer than the transient protocols, so if the retained
  component scaled with exposure this is where it would show.
  On the best controls available, OSK reprogramming moves a methylation clock a great deal, of
  which roughly one seventh survives asking what the cells became, and that seventh is about
  three years at the boundary of what four donors resolve.
- **The pooled transient estimate corrected, and it comes out at zero.** This package
  reported a pooled retained effect of -3.11 y across thirteen donors, always conditional on
  the comparator: all thirteen used an UNTREATED control arm omitting the delivery protocol's
  cost. With that cost now measured at -3.16 y, applying it and propagating both uncertainties
  rather than treating the correction as known gives a corrected estimate of +0.05 y
  (-5.53, +5.63), p = 0.979.
  THE ENTIRE PUBLISHED TRANSIENT EFFECT IS ACCOUNTED FOR BY THE PROTOCOL BURDEN, WITH NO
  RESIDUAL. That does not demonstrate the effect is zero, since the interval is far too wide
  to demonstrate anything, but it inverts where the burden of proof sits: the apparent
  rejuvenation is fully consistent with being the delivery protocol rather than the
  reprogramming.
  Where the uncertainty lives is the actionable part. The pooled effect contributes SE 0.82,
  21% of the variance; the burden contributes SE 1.60, 79%. The quantity being subtracted is
  measured twice as badly as the quantity it is subtracted from, so a lab should add
  failed-to-reprogram comparator donors rather than treated ones. Ten comparator donors pin
  the corrected effect to +/-2.51 y and detect an effect of 3.52 y or larger; twenty give
  +/-2.13 y and 2.99 y; returns flatten past twenty as the treated arm becomes the constraint.
  The published transient effect of roughly three years sits EXACTLY at the detection boundary
  for ten comparator donors, which is why it has never been settled: every study to date has
  had three comparator donors or none, and three cannot tell a three-year effect from nothing.
  Ten failed-to-reprogram donors decides it.
- **The protocol burden measured on 54 arrays instead of 13.** Every conditional statement
  here about transient reprogramming turns on how much of the apparent effect is the delivery
  protocol. It was measured once, on 13 arrays, as a point estimate of -3.35 y with no
  interval, then propagated through the pooled estimate as though known. The series actually
  carries 33 negative-control and 21 failed-to-reprogram arrays across three donors and four
  exposure durations in two experiments, fully crossed; cells that took the protocol and failed
  to reprogram ARE the comparator.
  Two things needed handling. Day 10 exists only in experiment 2, so batch cannot be separated
  from duration there: including it puts the burden at -0.60 y and dropping it puts it at
  -3.16 y, a 2.6-year swing from one confounded cell, so it is dropped and the rest blocked on
  experiment. And three donors give eighteen cells that are not independent, so the interval is
  taken across donors.
  Blocked and donor-clustered: burden -3.16 y (-10.06, +3.74) p = 0.19; apparent effect vs
  untreated -7.81 y (-14.66, -0.96) p = 0.039; comparator-corrected -4.65 y (-18.39, +9.10)
  p = 0.28. Per donor the burden runs -4.62, -4.91, +0.04: two donors carry a real protocol
  cost and one carries none.
  So the -3.35 figure was RIGHT IN MAGNITUDE -- on eighteen blocked cells it is -3.16, and the
  conditional corrections applied here were not fabricated -- but it was OVER-STATED AS A FACT,
  since its interval includes zero in both directions. Correcting for it costs more precision
  than three donors can pay, which is why the corrected effect spans eighteen years either way.
  The conditionality of the pooled estimate is genuine, and the direction of the correction is
  now anchored near -3 y rather than open between zero and -10.
- **The subspace rank adjudicated on 656 aged arrays, reinstating the estimate withdrawn
  above.** The entry below withdrew the conversion-protocol retained estimate on the grounds
  that the rank could not be adjudicated with available data, saying the cohort needed for it
  was absent from the public record. That was wrong. GSE40279 is already pinned in this
  package's registry as `age_reference`: 656 untreated human arrays, ages 19-101. The cached
  copy here happened to be a 20,000-probe subset carrying 8 Horvath CpGs, so the clock could
  not be read on it; fetching the clock's own CpGs gives 353 of them across all 656 arrays.
  A subspace of IDENTITY directions must leave chronological age alone, so the largest rank
  that preserves the age signal is the largest rank that is honestly identity. Against that
  cohort the clock reads r = +0.9189, and after cancelling the subspace: rank 1 keeps 96.6% of
  the age correlation for 53.9% of trajectory variance, rank 2 keeps 95.8% for 84.7%, rank 3
  keeps only 81.2% for 88.6%. Rank 3 costs 14.6 points of age signal to buy 3.9 points of
  variance, so it is absorbing the thing being measured.
  RANK 2. `adjudicate_subspace_rank` implements the procedure and returns 2 on these data; its
  age retention is signed and floored at zero, since a rank that leaves the clock reading age
  BACKWARDS has not preserved the signal but done something worse than lose it.
  At the adjudicated rank, leave-donor-out: retained -10.33 y (-17.94, -2.72) p = 0.0123,
  identity share 69.8%. That RESTORES the earlier -11.48 y (-19.86, -3.09) with its 70% share
  rather than refuting it, and the withdrawal below was premature.
  The 131.5% and 127.0% identity shares that prompted that withdrawal were my own averaging
  error: a mean of per-donor RATIOS rather than the ratio of means, which a donor whose total
  change is near zero poisons. On the ratio of means the shares are 43.1%, 69.8% and 89.2% for
  ranks 1 to 3. No pathology, and nothing above 100%.
- **Identity change treated as an interference subspace, and a headline estimate withdrawn.**
  Everything in this package removed ONE dedifferentiation axis and called the remainder
  retained. That is rank-one interference cancellation, and the interference is not rank one.
  Estimated from fifteen independent trajectories -- three fibroblast-to-iPSC contrasts and
  twelve endothelial-progenitor-to-iNSC contrasts, different protocols with different
  destinations -- direction 1 carries 53.9% of the trajectory variance and direction 2 carries
  30.8%. A single axis captures barely half of where reprogramming moves cells; the rest stays
  in the residual and is reported as retained rejuvenation.
  With a leave-donor-out subspace the iNSC retained estimate collapses with rank: -19.47 y
  (-29.46, -9.49) at rank 1, -10.33 y (-17.94, -2.72) at rank 2, -3.68 y (-7.20, -0.17) at
  rank 3. An identity share above 100% at ranks 2 and 3 (131.5%, 127.0%) is a warning rather
  than a result: the identity projection alone then predicts more year-change than observed.
  Which rank is right is decidable in principle -- an identity subspace should not absorb
  chronological age -- but the check is underpowered. On the eight untreated arrays of the
  transient series the age correlation falls from +0.387 to -0.158 at rank 1, yet the baseline
  is itself p = 0.34 at n = 8, so every post-removal value is statistically indistinguishable
  from it.
  THE WITHDRAWAL: the retained component in conversion protocols is NOT IDENTIFIED. It ranges
  from -19.5 to -3.7 years across a rank choice nothing in the available data constrains, and
  the adjudicating test cannot be run at the sample sizes on offer. The -11.48 y reported
  earlier in this changelog is a point on that continuum chosen by an arbitrary rank-one
  convention, not a measurement, and the docs now mark it superseded. Settling it needs an
  independent cohort with known ages AND full clock coverage -- absent from the public record,
  and a few hundred arrays would do.
  What the module does give, needing NO treated samples: `subspace_identifiability` reports how
  much of a clock survives cancelling the identity subspace out of it, w_eff = (I - UU^T)w, and
  flags when too little is left to separate the two effects at any sample size. For Horvath
  against these trajectories 98.3% survives at rank 1 and 95.5% at rank 8, so the decomposition
  is well posed even though the rank is not pinned down. This does NOT contradict identity
  change dominating the measured effect: the clock's overlap is ~1.9% by norm while a full
  conversion moves a cell 83% of its displacement along the subspace, and small overlap times
  enormous displacement is a large apparent effect. Surviving fraction measures
  IDENTIFIABILITY, not MAGNITUDE; reading either as the other is a mistake in both directions.
- **`assess_reprogramming_experiment`: one guarded call instead of sixteen composed ones.**
  A reprogramming verdict took sixteen calls in the right order out of 222 exported names,
  which is a research artifact rather than a tool. The reason it matters: EVERY error made
  while building these analyses was an error of composition, not of mathematics -- global
  scaling of a non-linear clock, an axis built from the samples it judges, groups differing
  in age rather than treatment, a clock running backwards. Each produced a confident,
  well-formed, wrong number, and none was caught by a p-value because none makes a p-value
  look unusual. A lab assembling the same chain will make the same mistakes.
  The new entry point composes the chain once, in the correct order, and returns NO estimate
  when a precondition fails rather than one with a caveat a reader may not reach. On the
  published transient series it reproduces the sixteen-call analysis exactly: -3.57 y
  (-6.36, -0.78) p = 0.0192, with the conditions attached to the result object.
  Guard 0 exists because the module failed its own first test. Handed a matrix that was not
  beta values it returned -7.95 y across eight donors, (-13.41, -2.48), p = 0.0109: resolved,
  well formed, from readings whose implied ages were around eight hundred years. Every other
  guard passed because every other guard assumed the input was methylation. Profiles are now
  checked to be beta values and clock readings to be plausible ages before anything else.
  Writing it also surfaced a bug in `compare_group_balance` from one commit earlier: it
  compared explained against observed as a SIGNED RATIO, so an age gap predicting +26 y
  against an observed -1.2 scored -21.7 and read as unconfounded, exempting the worst case
  there is. It now compares magnitudes, and the in vivo cases it was built for still hold.
  A paired design's age-balance check is declared structural rather than run and presented as
  if it had bite, since comparing a person's age against their own proves nothing.
- **End-to-end calibration of the whole pipeline, and a quantitative comparator argument.**
  Every link in this package was tested on its own, which is not the same as knowing the
  chain is sound: a pipeline of correct parts can still report confident nonsense.
  `examples/pipeline_calibration.py` simulates studies whose answer is known and runs the
  pipeline's arithmetic on them, with every magnitude measured rather than assumed.
  It is correctly calibrated: coverage 0.949-0.951 at every donor count, bias
  indistinguishable from zero. Power at the pooled -3.11 y estimate is 74% at thirteen
  donors; -4.05 y at ten donors gives 82% here against the 80% from the independent
  noncentral-t inversion, which is a genuine cross-check of two methods on one design.
  The comparator result is the one to read. Against a TRUE NULL, with the matched comparator
  the false-positive rate is nominal at every size. Without it the pipeline reports -3.35 y
  against a truth of zero, and the rate at which it calls that RESOLVED rises with donor
  count: 31% at five donors, 80% at thirteen, 95% at twenty, 100% at fifty. More donors do
  not protect against a missing comparator arm; they convert its bias into a confident false
  result. Nothing downstream repairs it because nothing downstream is wrong -- the machinery
  correctly calibrated in part A is faithfully measuring the wrong quantity in part C. This
  is why the pooled estimate is reported as conditional, and why the comparator arm leads the
  recommended design rather than refining it.
- **`compare_group_balance`, from a resolved result that was entirely an age gap.** The in
  vivo series carries both protocol-matched comparators on the same treated animals, so it
  should independently measure the comparator effect that makes the human estimate
  conditional. Measured with the lifespan clocks it gave -0.573 y across four tissues, 95% CI
  (-0.785, -0.361), p = 0.0033, same sign in every tissue.
  All of it was the age gap between the two control arms. The transgene-only controls span
  0.25-2.24 y; the dox-only controls are two animals both at 2.08. Gap times slope reproduces
  the finding in every tissue (-0.318 vs -0.479 skin, -0.559 vs -0.760 muscle, -0.677 vs
  -0.577 liver, -0.518 vs -0.477 kidney). The clocks were working correctly: they reported an
  age difference, which is their job. Restricting both arms to one window leaves two or three
  animals. So in vivo comparator inflation cannot be measured from this series.
  `compare_group_balance` generalises the mistake: given both groups' ages and the clock's
  slope it reports how much of an observed difference the age gap alone predicts, with
  `confounded` true when that is at least half. Call it before reading any between-group
  difference as an effect -- a p-value cannot say whether the groups were comparable, and an
  unmatched comparison produces exactly the signature of a real finding: right sign, tight
  interval, convincing p. This is the failure the package exists to catch, and it caught me
  one step short of publishing it.
- **The in vivo grid re-run on a real instrument, retracting a pattern I reported.** The
  shipped in vivo analysis fits a clock per tissue on the experiment's own control animals,
  which span about a year inside a two-year lifespan. That is far too narrow, and the damage
  was worse than imprecision.
  The Mammalian Methylation Consortium published 15,043 arrays on the SAME platform through
  the SAME normalisation, of which 1,621 are mouse samples in these six tissues across the
  whole lifespan, now registered as `mammalian_reference`. Fitting on those:
  liver goes from -0.766, reading BACKWARDS, to +0.790 with a held-out error of 0.113 y
  against a two-year lifespan, from 1,119 arrays over 145 chips and ages 0.02-2.78
  (cross-validated r = 0.978). The backwards reading was a fitting artifact, not a property of
  liver methylation. Muscle, kidney and skin also come out forward-running; spleen still reads
  backwards at 80 arrays and lung cannot be fitted at 22.
  Four of eight cells now rest on clocks that resolve their window, against two of twelve.
  Zero still survive Holm or Benjamini-Hochberg.
  THE RETRACTION: with the narrow clocks, eleven of twelve estimates were negative and I
  reported a sign test on them as "a pattern, not a result". With clocks that track age, four
  are positive and four are negative. That direction was the instrument, the hint should never
  have been offered, and the docs now carry a warning on the old table pointing at the new one.
  The headline conclusion is unchanged -- no detectable in vivo effect -- but there is now a
  reason to believe it and no spurious hint attached. The dox-only comparator also yields
  positive estimates in four tissues where the transgene-matched one yields negative, so
  comparator choice again accounts for more than the effect.
- **A donor census of the public literature: arrays are not people.** Having been wrong twice
  about what data exists, the claim that the needed design has not been run is now a search
  written down rather than an assertion. One question of every candidate series: how many
  distinct PEOPLE, against how many arrays.
  Fifteen of twenty series record no human identifier at all. The largest by array count has
  244 arrays and no recorded donor; the next has 207 arrays and two cell lines. The largest
  by named people relevant to reprogramming has twelve. Arrays accumulate through passages,
  clones, timepoints and replicates and a claim about human ageing generalises over none of
  them, which is why every estimate here is donor-clustered.
  The documented gap: no public series pairs a non-reprogramming control arm with ten or more
  donors.
  Four wrong numbers preceded the right one, each recorded in the example because the same
  mistakes are easy to make reading this literature. Matching `line` as a substring made
  `loring pipeline sample id` a donor field and reported a per-array identifier as 25 donors.
  Fixing that exposed a subtler one -- a cell line is not a person -- since those 13 `cell
  line` values are mixed cell types and established lines, two of them embryonic stem lines;
  lines now have their own column. A bare `except Exception` reported a tuple unpacked to the
  wrong width as twenty unreachable series. And `\bdonor\b` does not match `donor_id`, because
  an underscore is a word character, so a 16-donor cohort read as zero.
- **The two transient studies pooled, gain-bracketed, and comparator-bounded.** Neither
  published study settles the question alone: Gill carries the failed-to-reprogram comparator
  but five donors and does not resolve, Sarkar has eight paired donors and resolves but
  compares against untreated cells. Pooled at donor level, thirteen donors cross the
  threshold: -3.11 y, 95% CI (-4.91, -1.32), p = 0.0026. Between-study difference -1.54 y
  (SE 1.94, Welch p = 0.46), so no detectable heterogeneity -- weak evidence of similarity at
  these sample sizes, which permits pooling rather than justifying it.
  Attenuation is corrected with Horvath's gain measured on 656 INDEPENDENT arrays (0.797),
  since thirteen samples cannot pin a slope; dividing by a slope below one moves the estimate
  away from zero, giving a bracket of (-3.11, -3.90) y. That slope is measured on blood and
  applied to fibroblasts and endothelial cells, so both ends are carried.
  Then the finding that outweighs both: 62 per cent of the pooled donors use an untreated
  comparator, and Gill measured that choice as worth -3.35 y on its own arrays. If it carries
  across, the pooled estimate falls to -1.05 y. The honest range is therefore (-1.05, -3.90) y
  and its lower end does not exclude zero, so the resolved pooled estimate is real but
  conditional on the comparator not inflating those eight donors -- and the one measurement
  available says such comparators do inflate.
  The practical conclusion, which is the point of the whole exercise: thirteen donors was
  enough to resolve the effect and is not enough to characterise it. The binding constraint
  has moved from sample size to design. A transient study with a failed-to-reprogram or
  vehicle arm AND ten or more donors would settle in one experiment what neither published
  study settles together, it does not exist, and it is not expensive.
- **The retained component of TRANSIENT reprogramming, resolved on eight donors.** The
  previous entry resolved a split for neural-stem-cell conversion, which is not transient OSK
  and does not answer the question the Gill analysis asks. Searching systematically for
  transient-reprogramming methylation series with donor counts, rather than relying on the
  registry I had built, found GSE142439: Sarkar's non-integrative mRNA protocol, 16 EPIC
  arrays, eight donors each contributing a treated and an untreated sample OF THE SAME CELL
  TYPE, with chronological ages published.
  It clears the bar at eight where Gill fails at five because the design is paired within
  donor rather than pooled across arms. Authors' own clock -3.40 y (-6.16, -0.63) p = 0.023;
  total here -3.57 y (-6.36, -0.78) p = 0.019; identity -1.05 y (-2.13, +0.03) p = 0.055;
  RETAINED -2.52 y (-4.42, -0.62) p = 0.016.
  The series publishes its own DNAm age per sample, so the pipeline was validated against
  those numbers before being trusted: absolute ages differ by about 3 y because this reads raw
  betas rather than BMIQ-normalised ones, but the offset cancels within a pair and the paired
  means agree to a fifth of a year.
  The mechanistic point is the one the package was built for. Axis progress is +0.009 -- the
  cells barely dedifferentiate, matching the 0.001 on Gill's transient arm, which is what
  separates this from a conversion protocol. Yet that one per cent carries about a third of
  the total clock change, because the fibroblast-to-iPSC axis is long and a small move along
  it is worth more years than its size suggests. That is the clearest demonstration in this
  package of why the clock must be decomposed rather than read.
  Limits stated in the example and the docs: the comparator is untreated, not vehicle-treated
  or failed-to-reprogram, and that choice was worth about a third of the apparent effect in
  the Gill series, so part of this may be delivery rather than reprogramming; neither cell
  type resolves alone at n = 4; the clock's slope against age is +0.698 on eight samples over
  a 22-year window, too weak to pin, so with no gain correction the figure is a floor on
  magnitude; and eight donors is under the ten the design page asks for, so this resolved
  because the pairing is tight, not because the study was well sized -- itself the design
  lesson, that pairing within donor buys more than donors added to an unpaired comparison.
- **A resolved identity/retained split, on twelve donors.** Searching GEO rather than
  asserting the data did not exist turned up GSE295849: 60 EPIC arrays, twelve donors, each
  with its own day-0 baseline. It is the first series here where the donor constraint is not
  binding, and it vindicates the design page on the first dataset that satisfied it.
  The intervention is blood-to-induced-neural-stem-cell conversion, not transient OSK, which
  makes it the sharpest test of this package's central claim rather than a weaker one: the
  cells genuinely become another cell type, and Horvath reads progenitor states at about zero
  years whatever the donor's age, so movement toward the new identity IS movement toward
  clock zero. The series also supplies the identity endpoint the split needs -- small-molecule
  neural progenitors, the same destination by a different route.
  With a LEAVE-DONOR-OUT axis (nine of twelve contribute endpoint arrays, so an all-donor
  axis is fitted partly to the samples it judges): total -37.70 y (-54.39, -21.01), identity
  -26.22 y (-36.38, -16.07), retained -11.48 y (-19.86, -3.09), p = 0.012. All three
  resolved. Restricted to the nine adult baselines: retained -15.66 y (-25.40, -5.92),
  p = 0.006. The identity share is 69-70 per cent either way.
  So the published de-aging is real and most of it is not rejuvenation: seven tenths is the
  cell-type change, and the remaining three tenths is the first retained estimate in this
  package whose interval excludes zero. It is resolved because twelve donors is past the
  threshold of ten, not because the effect is large or the clock is good.
  Caveats stated in the example and the docs: no donor ages, so no gain correction and no
  resolution check, making the figure a floor on magnitude; Horvath applied well outside its
  training cell types; and three donors with ~1 y baselines sit where the anti-log compresses
  so hard that a large negative change is arithmetically impossible, which is why the adult
  subset is reported separately.
- **The registry pins multi-part series.** GEO ships some matrices as several files carrying
  disjoint column blocks for the same probes, which the single-URL schema could not express.
  `ReprogrammingSeries` now takes `parts` -- a url and SHA-256 for each -- under the new
  `beta_parts` layout, and a dataclass guard requires exactly one of a single pinned file or
  a pinned list of parts, so a source can never go unverified. Every part is hashed on its
  own, so a reprocessed block cannot pass on the strength of its siblings.
  One format wrinkle is handled explicitly because it silently corrupts labels: a part
  written by R's `write.table` can carry a trailing empty header field, making the header one
  longer than the data. Trusting the header length shifts every sample label in that part by
  one, which is how this was caught -- the first build mismatched a column and was only
  spotted because one array failed to join.
- **A consolidated design page: what would settle it.** The design requirements were
  computed piecemeal across six examples and never gathered, which made the most actionable
  part of the project the hardest to find. `docs/what-would-settle-it.md` and
  `examples/what_would_settle_it.py` now invert every other analysis here: given the measured
  donor spread, technical share and comparator inflation, how large does each study have to
  be?
  The headline is one line. The best published estimate is -4.05 y (95% CI -8.96 to +0.85)
  across five donors, implying a donor-level SD of 3.95 y. At that observed effect, 80 per
  cent power needs TEN donors. The study had five. That is the whole result: not a failed
  intervention but an underpowered design, short by a factor of two rather than of ten, and
  a p of 0.084 on five donors is what both a real effect of that size and no effect look
  like.
  Three questions are separated because they have three different price tags: existence is
  donor-limited and cheap (10 donors); intervention-versus-protocol cannot be answered at ANY
  n without a failed-to-reprogram arm, since the comparator alone is worth 3.35 y of the
  10.27 y apparent effect; and dose-response needs 152 arrays per donor, an order of
  magnitude more, and is pointless before the first is settled.
  Also recorded: what a better clock buys (10 donors to 6 at 2x precision, from an inferred
  variance split, against the measured finding that a 2.7x better clock WIDENED the intervals
  at n = 5) and why replication is a net loss in arrays.
- **A clock that reads backwards can no longer be certified as resolving its window.**
  `ClockResolution.reads_backwards` reports a negative slope against age, and
  `resolves_the_window` is now false whenever it holds. Until now an inverted clock whose
  age-acceleration spread happened to be small passed the spread test and was reported as
  resolving -- a real bug, found by checking the in vivo grid below rather than by reasoning
  about it. A contrast read through such a clock has its SIGN reversed, not merely its scale
  shrunk, so a negative reading means the tissue aged; no sample size and no correction
  rescues it. `correct_for_attenuation` already refused these, including with
  `refuse_below_minimum=False`, but that refusal only fires if a correction is asked for, so
  the condition is now visible on the resolution itself.
  Four of the twelve cells in the in vivo grid below fall to this, and the grid now excludes
  them from the multiplicity correction rather than printing them without a bracket, which
  invited the misreading the guard exists to prevent. The surviving eight are corrected among
  themselves.
- **In vivo OSK reported as a corrected grid of brackets, not as a refusal.** The package
  previously published no in vivo estimate from GSE190665 because six tissue clocks fail the
  resolution check. That is the right default and the wrong final answer: resolution licenses
  reading a contrast in years, and is not needed to ask whether one differs from zero, which
  is what `AttenuationCorrection.bracket` exists for. The mouse series is also the one place
  where the human corpus's donor limit does not bind, since it carries many animals.
  It also has a comparator that had been under-used: WT Treated (+Dox) animals get the drug
  and carry no transgene, which is the in vivo analogue of a failed-to-reprogram arm. Both
  protocol-matched comparators are now carried, giving twelve cells across six tissues with
  Holm and Benjamini-Hochberg over the grid.
  Nothing survives either correction (0 of 12; best raw p = 0.021 for skin, Holm 0.247), and
  only two of twelve clocks resolve their window. Four cells rest on clocks whose slope
  against age is NEGATIVE -- the Liver and Spleen clocks run backwards -- so nothing read
  through them is interpretable at any sample size, and the bracket withholds a number rather
  than inventing one. That is a third of the grid gone before power is discussed, and it is a
  statement about the clocks, not about reprogramming.
  What the per-cell tests miss: every point estimate but one is negative, and against the
  transgene-matched comparator all six tissues are (sign test p = 0.031, or 0.125 restricted
  to the four forward-running clocks). Tissues share animals, so these are anti-conservative
  and are reported as a pattern rather than a result.
  The binding constraint is identifiable and, unlike the human corpus's, fixable: the
  dox-matched arm has two animals per tissue against five to seven for the transgene-matched
  one, where both smallest p-values sit. This design wants more WT+Dox animals, not a better
  clock.
- **The two Gill arms are not independent studies, and the pooled estimate is corrected.**
  Donors O1 and O2 appear in both arms at the same donor age -- a check that should have
  preceded the pooling below and did not. A random-effects meta-analysis over the arms
  violates independence on top of resting on two studies, so the unit is the donor: each
  unique donor contributes one estimate, averaged over whichever arms it appears in.
  Five unique donors across the whole public human corpus, not the seven an arm-wise count
  suggests: O1 (53) -1.18, O2 (53) -1.78, O3 (38) -10.94, Y1 (29) -3.42, Y2 (35) -2.96.
  **Donor-level pooled estimate -4.05 y, 95% CI (-8.96, +0.85), p = 0.084.** That is the best
  estimate the corpus supports. O3 carries most of it; the other four lie between -1.18 and
  -3.42 y. The interval includes zero and excludes anything beyond about nine years, so
  published figures of twenty to thirty years lie outside it.
  The arm-wise pooling is kept in the example for contrast, labelled inadmissible, because
  its two intervals disagree about whether the effect is resolved.
- **`contrast_precision`: the clock that predicts age best is not the one that measures
  interventions best.** The previous entry names per-array clock precision as the lever, so
  we built a better clock and measured what it buys. A ridge clock fitted on the age
  reference over the 18,711 probes it shares with the Gill arrays, against Horvath's 353, on
  the same replicate pairs of the same fibroblast material: Horvath gives an age MAE of
  4.77 y against 6.99 and a technical SD of 12.81 y against 3.68, so once each is divided by
  its own slope against true age the wide clock measures a contrast 2.7 times better while
  predicting age considerably worse. That is the matched-filter arithmetic -- per-array noise
  goes as ||w|| sigma and signal as w.d, so spreading a given age sensitivity over more
  probes improves the ratio, and fitting for a tight age prediction does the opposite. The
  two objectives are different and the field selects on the wrong one.
  A slope read off a subset of a clock's probes describes a different clock: the reference's
  20,000-probe prefix holds only eight Horvath CpGs and gives a slope of 0.011 rather than
  0.797, so each clock's slope is measured over its own probes.
- **Two bottlenecks, and only one is the clock.** Reading Gill's transient arm with the
  better instrument gives *wider* intervals, not narrower: (-30.73, +9.31) against
  (-25.01, +3.71). A 3.5-fold cut in per-array noise buys nothing there, because a
  donor-level interval built from three donor means is dominated by between-donor variation,
  which no instrument touches. The within-donor residual blocking the dose-response is
  entirely technical; the between-donor error under the published existence claims is not.
  So for mechanism the lever is a better clock (2.7x precision, ~7x fewer arrays) and for
  existence it is donors, with the clock irrelevant. This qualifies the previous entry's
  recommendation, which covered only the first case, and it is the structural reason nothing
  in this corpus resolves: three donors cannot be repaired by any instrument or correction.
- **What the published human corpus can establish, taken together.** Each other entry
  analyses one arm; `examples/published_corpus_assessment.py` asks what the public data as a
  whole supports when analysed as the rest of this package says it must be -- against
  protocol-matched comparators, on axes rebuilt with the donor under test excluded, and
  clustered on donor with t intervals. The continuous arm turns out to hold the corpus's
  cleanest design: its SSEA4+ and CD13+ fractions come from the same donor, day and culture
  and differ only in whether the cell entered the trajectory, so the protocol is identical
  on both sides.
  Continuous arm: -1.96 y, 95% CI (-4.36, +0.45), p = 0.081, 4 donors. Transient arm against
  the failed-to-reprogram comparator: -5.13 y, 95% CI (-17.63, +7.37), p = 0.220, 3 donors.
  Decomposing the same 13 treated arrays against both comparators puts -10.27 y against
  untreated controls and -6.91 y against protocol-matched cells, a paired difference of
  -3.35 y (95% CI -6.82 to +0.11): a third of the published effect is the protocol rather
  than reprogramming.
  Pooled, the point estimate is -2.30 y, and the choice of method decides the answer:
  DerSimonian-Laird with normal quantiles gives (-4.23, -0.37) and resolves, while
  Hartung-Knapp on 1 df gives (-14.80, +10.20) and does not. With two studies the latter is
  defensible, so a conventional meta-analysis of this corpus reports an effect that is not
  established. The example prints both.
  Two statements survive: every estimate against a protocol-matched comparator is negative
  and modest -- single-digit years, not the tens usually quoted -- and no published human
  arm, alone or pooled, resolves one at donor level. The direction of the field's claim
  survives correct analysis; its magnitude does not.
- **`retained_variance_components`, and the replication trap it exposes.** The dose-response
  test above is blocked by an 11.18 y residual spread, and a spread only decides a budget
  once it is broken apart: a technical part shrinks as 1/sqrt(r) under replication, a
  biological part does not. Replicate pairs measure the technical part directly, since a
  pair sharing donor, arm and duration holds everything biological fixed. On Gill's 13 pairs
  it comes out at 12.96 y against a total of 11.18 -- within sampling error the whole spread
  is clock noise, and single-array retained-year readings carry essentially no reproducible
  information about the well.
  That looks like a case for replication and is not. Averaging r arrays divides the spread by
  sqrt(r) and costs exactly r arrays, so counted in arrays the budget is flat (200, 208, 208,
  224, 256 per donor at r = 1, 2, 4, 8, 16) and then rises as the duration regression loses
  degrees of freedom. Replication is a net loss even at a technical share of 100%, the best
  case it can have. `VarianceComponents.arrays_per_donor` counts arrays rather than samples
  for exactly this reason: a planner that counts samples recommends replication and is wrong.
  Per-array clock precision is the only lever and it is quadratic -- 2x more precise takes
  the budget from 200 arrays per donor to 52, 4x takes it to 16. So the money for a mechanism
  study belongs in a clock resolved for the window in hand (`fit_clock`, `clock_resolution`),
  not in more donors, animals or wells. This corrects the previous entry's suggestion that
  technical replication could average the spread down.
- **`dose_response`: separating an intervention from its delivery.** A treated-against-
  control mean difference cannot tell reprogramming from the protocol that delivers it --
  transfection, selection and culture stress are in the treated arm too. Induction duration
  can, because the protocol's burden is roughly constant across durations while
  reprogramming accumulates: the effect belongs to reprogramming if retained years grow with
  duration where it succeeded and not where it failed. `dose_response` fits that with donor
  as a fixed effect, so the slope comes from within-donor variation rather than from a few
  donor means, and reports the arm-by-duration interaction. A flat offset in both arms with
  no gradient is the signature of the delivery.
  Run on Gill's data (34 contrasts, 28 residual df) nothing is resolved and the reprogrammed
  arm's slope points the wrong way: +1.353 y/day (SE 1.189), failed arm -0.578 (SE 1.055),
  interaction +1.931 (p = 0.235), offset -6.28 y (p = 0.135). The effect cannot be
  attributed to reprogramming rather than the protocol by any analysis of that series, not
  just by an under-powered one.
  `DoseResponse.samples_per_cell` then answers whether the experiment could ever have seen
  one: at the fitted residual spread of 11.18 y per array it would take 38 samples per donor
  per duration (152 arrays per donor) to resolve 1 y/day, and 148 to resolve 0.5. Gill ran
  two to four per duration across all three donors. That reframes the bottleneck -- more
  donors do not buy a dose-response, and the residual spread that blocks it is clock noise
  rather than biology, so the lever is a better-resolved clock or technical replication, not
  a bigger cohort.
- **A verdict on a real OSK result, and the experiment that would settle it.** Every other
  entry here builds or validates an instrument; `examples/transient_reprogramming_verdict.py`
  points all of them at Gill et al.'s transient reprogramming of human fibroblasts. The
  design is crossed over donor, duration and experiment, so each reprogrammed sample is
  contrasted against its own donor's control at the same duration in the same run -- donor,
  culture duration and batch cancel inside the contrast rather than being modelled.
  Axis progress comes out at 0.001: the pluripotency axis explains almost none of the
  -10.43 y drop, so transient reprogramming moves the clock without moving the cell toward
  pluripotency, which is the qualitative claim. The noise correction changes the retained
  figure by 0.01 y, so it is not an axis-length artefact.
  What the data does not support is a reportable figure, for two reasons this package had
  never checked. Clustered on donor -- the unit a claim generalises over, and there are
  three -- the retained effect is -8.49 y with a 95% interval of (-19.93, +2.95), p = 0.086.
  And cells that went through the whole protocol and FAILED to reprogram carry -2.93 y, a
  third of the effect; reprogrammed against failed is -7.34 y at p = 0.13. The untreated
  control charges the protocol's own effects to reprogramming, so it is the wrong
  comparator. Two replicate controls of one population differ with an SD of 5.54 y.
  The actionable part is the design table: 5 donors would carry the question of whether the
  retained effect is non-zero at 80% power (6 at 90%), and 8 to 14 per arm would separate
  reprogramming from failing to reprogram. Gill used three. Two more donors would have
  settled the first question; the second decides whether the mechanism is reprogramming or
  the protocol, and has not been run.
- **Known-truth recovery of the split itself, and two findings it forced.** The validation
  below checks the clock chain but not the decomposition, since its series contains no
  reprogramming -- and in a real reprogramming experiment the true division between
  dedifferentiation and retained rejuvenation is unobservable.
  `examples/known_split_recovery.py` builds cases where it is known: real profiles, the real
  clock, a real measured axis. Axis progress is calibrated at both endpoints on cells the
  axis never saw (held-out iPSC clones read 0.969 to 1.077 against a definitional 1; day-0
  replicates read 0.007 and -0.004). Two things then came out of it that the documentation
  had wrong.
- **Axis sampling error manufactures retained rejuvenation, in proportion to progress.**
  Moving real controls a known distance along the full-cohort axis and decomposing against an
  axis from a disjoint half -- the two agree at cos +0.9927 -- invents -0.25, -0.75 and
  -1.80 retained years at s = 0.05, 0.15 and 0.40, where the truth is exactly zero. The
  errors-in-variables correction, fed nine real replicate pairs, cuts those to -0.04, -0.11
  and -0.26. That correction is now documented as mandatory rather than optional, and the
  artefact is largest exactly where a successful experiment lies.
- **An unmeasured confounder is not simply reported as retained**, which this project
  claimed in the methods note and in the CLI's own caveat. It reaches the retained term only
  to the extent it is orthogonal to the directions that were measured. A real
  culture-duration direction from a study's own controls, at cos -0.200 with the
  pluripotency axis, put 45% of its effect into retained and had the other 55% absorbed by
  the axis -- so it biases both halves, and the retained term understates it. The claim is
  corrected everywhere it appeared. `confounder_sensitivity` now computes that split for any
  candidate direction from the clock, the subspace and the direction alone, before an
  experiment runs: it predicted a retained share of 0.447 and +0.94 y per unit against an
  observed 0.448 and +0.94 y. It turns "what if you missed a confounder?" into a figure.
- **Known-truth validation on real arrays.** Every check above is a refusal, which leaves
  untested the question they exist to answer: does this chain find a real effect of known size?
  `datasets` pins Hannum et al. 2013 (GSE40279: 656 whole-blood arrays, ages 19-101, nine
  plates) through a new `series_matrix` layout that locates a GEO series matrix's
  variable-length header rather than counting it. Chronological age then supplies the effect at
  no cost in assumptions, and `examples/age_shift_positive_control.py` runs the whole chain --
  clock fitted on a disjoint part of the cohort with folds over plates, pairs matched on plate
  and sex, composition projected out, calibration spread added, attenuation divided out. A known
  ten-year shift comes back as -9.50 y against -5.77 y uncorrected (error 0.45 y); five years as
  -6.47 y against -3.93 y; and zero as -0.60 y. The uncorrected estimate -- what a study would
  publish -- understates a real shift by 23 to 42% while the clock correlates with age at +0.72
  and passes the resolution check.
- **`clock_gain`, and the fold-clock caveat it uncovered.** `ClockResolution.slope` is measured
  from cross-validated predictions, which come from clocks fitted on a fraction of the reference
  cohort and are therefore more shrunk than the clock a study uses: it is a *lower* bound on the
  real gain, so dividing by it over-corrects (0.545 against a measured 0.608 on one split, 0.523
  against 0.679 on a larger one). `clock_gain` measures the gain of the clock in hand on
  individuals it never trained on, which is the quantity wanted, and
  `AttenuationCorrection.bracket` gives the observed and over-corrected estimates as a bracket
  for studies that cannot spare the individuals. The bracket covered the truth at both non-zero
  shifts above.
- **Attenuation: a fitted clock's gain, and how to divide it out.** A clock fitted on a narrow
  band of reference age has its coefficients shrunk, so a year of real biological change registers
  as less than a year of clock change and every estimate read off it is pulled towards zero. The
  bias is invisible in the usual diagnostics -- correlation with chronological age can be +0.99
  while the slope is 0.07. `ClockResolution` now reports that `slope` and its standard error, and
  `correct_for_attenuation` divides it out, propagating the slope's error through the ratio. Held
  to a known effect across synthetic cohorts, the correction recovers the truth to within 8% above
  a slope of 0.8 and within 21% above 0.6, and over-corrects by 166% at 0.07, so it refuses below
  0.5 by default. The same eight treated animals carrying the same effect read −0.11 y against a
  clustered reference cohort and −0.62 y against a spread one
  (`examples/attenuation_correction.py`). In GSE190665 every tissue's within-window slope has a
  standard error larger than itself and three of six are negative, so the correction refuses
  throughout -- the resolution check's verdict reached from the bias side.
- **The clock's own contribution to a study's error.** `rejuvenatekit.calibration` propagates
  the sampling error of the cohort a clock was *fitted* on into the retained-years estimate.
  A donor-level interval conditions on the clock, so it cannot see this; and the two errors do
  not behave alike. Array noise on an animal's profile enters each contrast independently and
  averages down as the treated arm grows, while error in the clock applies the same tilt to every
  contrast and does not. `clock_calibration_spread` resamples reference individuals whole and
  refits at a fixed penalty, `combine_calibration_and_donor_error` adds the two variances by
  Satterthwaite, and `precision_floor_units` returns the count beyond which treating more animals
  buys less than a tenth of the remaining half-width. On GSE190665's 7-month arm the clock holds
  65-84% of the variance and the design already sits at its own floor in two of three tissues --
  which inverts where a marginal animal belongs: in the reference cohort, spread across the age
  window, not in the treated arm (`examples/clock_calibration_error.py`).
- **Clock fitting, with a resolution check.** `rejuvenatekit.clock_fitting` fits a ridge clock
  when no published one covers the platform, species and tissue -- the mammalian array being the
  case in point. Folds are formed over individuals rather than arrays, the penalty is chosen
  inside each training fold, and only reference samples are seen, so the reported error is what
  the clock would do on an unseen animal including the cost of choosing the penalty.
  `clock_resolution` then measures the noise floor inside the band of age an intervention study
  actually sits in: a clock fitted across a wide age range is usually reported by its error over
  that whole range, which is dominated by the young-to-old gap and says nothing about whether the
  clock can order the old animals among themselves. It returns the held-out age-acceleration
  spread in the window and the smallest mean shift `detectable_effect` would find from a given
  number of animals. Applied to GSE190665, every tissue's clock fails it -- the age-acceleration
  spread exceeds the chronological spread of the old animals -- which is why this package reports
  no in vivo rejuvenation estimate from that series (`docs/reprogramming.md`).
- **Whole-array decompositions no longer rebuild a membership set per CpG.** The shared-CpG step
  of `decompose_contrast`, `decompose_contrast_subspace`, `decompose_contrast_counterfactual` and
  `axis_agreement` was quadratic in the number of CpGs: harmless on the few hundred CpGs of a
  published human clock, minutes per contrast at the 12,518 probes of a mammalian-array subset.
  A regression test holds a whole-array decomposition to a wall-clock budget.
- **Mouse in vivo partial reprogramming.** `datasets` pins Browder et al. 2022 (GSE190665):
  168 mammalian-array profiles across wild-type controls, untreated 4F animals and 4F animals
  induced for 1, 7 and 10 months. `download_reprogramming_metadata` fetches the per-sample
  annotation from GEO as a tidy frame -- genotype, condition, duration, group, age, sex and the
  matrix column each array belongs to -- rather than pinning a copy that could go stale against
  a corrected label. All 168 columns match their annotation. The beta adapter now also accepts
  quoted probe identifiers.
- **Rehearsed publishing.** The publish workflow takes a manual dispatch targeting TestPyPI, and
  the build job installs the wheel it just built and runs the command line from it before
  anything is uploaded. `docs/releasing.md` records the trusted-publisher settings, the dry run
  and the release checklist.

- **Rejuvenation separated from dedifferentiation in partial reprogramming.**
  `rejuvenatekit.reprogramming` splits any linear clock's change into the part attributable
  to movement along a measured fibroblast-to-pluripotent axis and the part orthogonal to it,
  with an errors-in-variables correction for noise in the axis, donor-level inference, a
  clock-exposure diagnostic, induction-window planning and a power calculation. Reanalysing
  Gill et al. 2022 (GSE165178/GSE165179): 76-110% of the clock drop during continuous
  reprogramming is axis-attributable, against 10-12% for maturation-phase transient
  reprogramming, and the transient result needs about 21 donors for 80% power.
- **Identity subspaces.** `identity_subspace` projects out several confounding directions
  at once (pluripotency, vector exposure, culture duration) by least squares, with the noise
  correction extended to the whole Gram matrix including the covariance between directions
  that share a reference sample, and with a scale-free collinearity diagnostic. On Gill et al.
  the culture-duration direction is shorter than replicate noise and is refused by name;
  adding vector exposure moves 1.8 of transient reprogramming's 8.6 retained years into the
  identity-attributable part.
- **The cost of a borrowed axis, in closed form.** `borrowed_axis_bias` turns an axis
  agreement into the factor by which it rescales the attributable term,
  `progress_attenuation * clock_exposure_ratio`, and inverts it. The two factors partly
  cancel: 0.837 and 1.119 give 0.937 for the two independently measured axes, so the years
  attributed are much more robust than the progress. Exact for a contrast moving purely
  along the axis, and checked against the independent time course, where it matched observed
  ratios of 0.92 to 0.95 on axis-dominated contrasts and failed as documented (0.11) on a
  contrast that was almost entirely off-axis.
- **Cell composition as an identity subspace, for tissue experiments.** `composition_subspace`
  builds directions from purified cell-type reference profiles, and the coordinates it returns
  are the estimated proportion changes themselves, reported by `proportion_changes` with the
  baseline's change implied by the simplex constraint. On purified blood cell types (GSE35069,
  also added as a pinned series) the estimated granulocyte change from PBMC to whole blood is
  +0.437 (SD 0.109) against a true +0.55 to +0.70; on synthetic mixtures with exact ground truth
  the proportion changes come back to mean |error| 0.027, and a simulated -5.0-year within-cell
  effect on top of a 35-point granulocyte shift returns -5.0 (-6.1, -3.9) retained with +0.5
  attributed to composition.
- **`rejuvenatekit reprogramming` command.** The decomposition runs on a programme's own data
  from the command line: a methylation matrix, a sample sheet and one or more clock
  coefficient files in, a Markdown report out, carrying clock exposure, the split with
  donor-level intervals, axis progress by duration and the induction window, the assay-noise
  budget, the units a target effect needs, the matrix's SHA-256 and the package version. Sample
  roles are semicolon-separated, because a negative control is usually also half of a technical
  replicate pair. On Gill et al.'s transient arm it reproduces the published decomposition
  exactly.
- **External validation on an independent series.** `datasets.download_reprogramming_methylation`
  now also streams GSE54848 (Ohnuki et al. 2014, retroviral OSKM, day 0 to 28), converting GEO's
  raw signal intensities to beta values in flight, and `axis_agreement` quantifies how far an
  axis measured in one dataset stands in for another's. The two independently measured
  fibroblast-to-iPSC axes agree to cosine +0.878 and the clock's exposure to them differs by 12%,
  so the exposure diagnostic is close to a property of the clock. Substituting one axis for the
  other attenuates progress by a predictable factor, 0.837 here against 0.82-0.85 observed. The
  independent series replicates the main finding: by day 20-28, 99% of a 52-year clock drop is
  axis-attributable, while days 11-15 carry -9 to -11 retained years.
- **Nuisance directions estimated from the controls.** `control_subspace` estimates the
  identity subspace from the control samples themselves, so a confounder with no reference
  transition can still be projected out. Components are kept against a parametric null drawn
  from the per-CpG replicate variances rather than a rule of thumb, and each component is an
  exact weighted sum of control samples, so the existing noise correction applies unchanged.
  `decompose_contrasts_held_out_controls` refits the subspace without each contrast's own
  control. On Gill et al. the in-sample fit returns retained −11.1 years (p = 0.022) and the
  held-out fit −9.7 (p = 0.087): fitting nuisance components on all samples, which is ordinary
  practice, manufactures significance, and the gap between the two is the diagnostic.
- **Clock-agnostic decomposition.** `decompose_contrast_counterfactual` answers the same
  question for any predictor, including neural clocks with no weight vector, by evaluating
  it on counterfactual profiles moved along the identity directions by the contrast's own
  coordinates. For a linear clock it reproduces the algebraic split to 7.1e-14 years across
  the 13 MPTR contrasts; counterfactual beta values outside [0, 1] are clipped by default
  and counted in `clipped_values`.
- **Technical-versus-biological noise budget.** `retained_noise_budget` splits the observed
  donor-mean scatter in retained years into the assay floor implied by the per-CpG replicate
  variances and the residual biological term, and reports how many donors, or arrays per
  profile, a target effect needs. On the Gill et al. transient arm 47% of the between-donor
  variance is the array at one array per profile, falling to 24% with duplicates.
- **GEO partial-reprogramming adapters.** `datasets.download_reprogramming_methylation`
  streams the two 530 MB processed matrices, verifies their pinned SHA-256 from the streamed
  bytes and keeps only the requested CpGs.

- **Cage and litter clustering for randomized longitudinal effects.**
  `RandomizedTreatmentEffectEvaluator.evaluate(..., randomization_clusters=...)` permutes whole
  clusters within strata, resamples whole clusters for feature intervals (SE × √(G/(G−1)),
  Welch degrees of freedom from cluster counts) and keeps cage-mates in one cross-validation fold.
  In simulated null studies with within-cage correlation 0.3, animal-level permutation tests
  rejected 16–22% of the time; the cage-level test rejected 5–6%.
- **Cage-randomized sample size.** `rejuvenatekit.cage_design.recommend_cages_per_arm` returns the
  fewest cages per arm reaching a target power, using exact noncentral-t power on cage means
  with `2G − 2` degrees of freedom. At within-cage correlation 0.3, a 1 SD effect at 80% power
  needs 9 cages of 4 (36 mice) or 12 cages of 2 (24 mice), against 17 independent mice.

## [0.5.0a1] - 2026-12-21

### Added

- **Command line.** `rejuvenatekit lifespan data.csv ...` writes a Markdown report: RMST
  comparisons of every arm against control, by sex if requested, stratified by site and
  clustered by cage, with methods, software version and the input file's SHA-256.
- **Cage and litter clustering.** `cluster_column` in `compare_survival_to_control_stratified`
  resamples whole cages. Interval coverage under cage effects was 95–96%, against 86–88% for the
  animal-level analysis.
- **Many-to-one comparisons.** `many_to_one`: Dunnett comparisons of several arms against one
  shared control (via `scipy.stats.dunnett`), and exact control-group allocation near the √k
  rule.
- **Lifespan analysis.** `survival`: restricted mean survival time with a small-sample variance
  correction and Welch t intervals; arms against control, plain or site-stratified, with Holm
  adjustment and log-rank tests (stratified log-rank matches statsmodels); the 2 x 2
  combination interaction on the RMST scale; and power planning by resampling real control
  lifespans.
- **Public ITP data.** `datasets.itp`: checksum-pinned downloads of the NIA Interventions Testing
  Program lifespan cohorts for 2004–2021 from the Mouse Phenome Database, and a reanalysis of
  cohorts C2011 and C2009.
- **Design graphs.** `design_graph`: the information Laplacian of multi-cohort and multi-site
  designs, giving the exact variance of any contrast (effective resistance) and its estimability.
- **Documentation.** A design guide for multi-arm and combination studies, the
  collaboration page, and a roadmap focused on open gaps.
- **Verification.** Cross-checks of core estimators against statsmodels, scipy and lifelines,
  and tests that execute every README example.
- **Methods note.** Tables 8–11 added, and two signal-processing ideas recorded as tested and
  rejected (`paper/explorations/`).
- `rejuvenatekit.genomics.concordance`: cross-intervention concordance of effect vectors with
  shared-control noise removed, a disjoint-control cross-check, within-stratum permutation tests
  and Holm adjustment. GSE131754 helpers (`filtered_log2_cpm`, `intervention_sample_table`,
  `INTERVENTION_CONTROLS`) and a public reanalysis example.
- `rejuvenatekit.surrogates`: meta-analytic surrogate-endpoint validation. It includes
  trial-level R² with parametric-bootstrap intervals, individual-level R², the surrogate
  threshold effect, leave-one-unit-out prediction checks, and a trial-count precision planner.
- `rejuvenatekit.clocks`: adapters for biolearn and pyaging clock outputs into typed
  observations, and leakage-safe age acceleration fitted on reference samples only.
- `paper/`: a methods-note draft and `reproduce.py`, which regenerates every table.
- `randomization_strata` in `RandomizedTreatmentEffectEvaluator.evaluate()` permutes labels within
  strata or blocks and records them in provenance.
- Holm-adjusted permutation p-values across follow-up visits
  (`holm_adjusted_permutation_p_value`).

### Changed

- `recommend_two_by_two_design` uses exact noncentral-t power instead of a normal approximation,
  which under-recommended animals at small cell sizes.
- The README and documentation were rewritten around measured results, and experimental modules
  are labeled as such.
- Renamed the project from RejuvenationKit to **RejuvenateKit**. The distribution and import
  package are now `rejuvenatekit` (`import rejuvenatekit`). Serialized artifact schema identifiers
  changed from `rejuvenationkit.*` to `rejuvenatekit.*`, so hashes of previously saved models,
  reports, and manifests no longer validate; regenerate them.
- Documented that Phase 4 single-intervention coefficients are simple effects under 0/1 coding.
- Tests that need the optional `pysam` dependency now skip when it is not installed.

### Fixed

- `MultivariateChangeDetector` and `SequentialTreatmentResponseDetector` now calibrate their
  thresholds and tail probabilities on leave-one-out reference scores. In-sample scores are biased
  low, and they inflated the realized false-alarm rate on new subjects from a nominal 5% to 9–40%
  at the documented minimum reference sizes. Fitted models record
  `reference_score_method="leave_one_out"`, so serialized models from earlier versions fail hash
  validation and must be refit. The change detector now requires at least `feature count + 2`
  complete reference subjects.
- Random-effects `PrecisionWeightedFusion` now defaults to modified Hartung–Knapp–Sidik–Jonkman
  intervals (t with `k - 1` df). DerSimonian–Laird Wald intervals covered 76–88% at a nominal 95%
  with two to four heterogeneous modalities. `RandomEffectsInterval.WALD` keeps the old behavior,
  and results record `interval_method` and `interval_degrees_of_freedom`.
- Signature contrasts correct the small-sample bootstrap variance by `sqrt(n / (n - 1))` and use
  Welch t intervals instead of percentile intervals. Standard errors in the GSE131754 benchmark
  rise by a factor of about 1.22.
- `RandomizedTreatmentEffectEvaluator` feature intervals use the same variance-corrected bootstrap
  SE with Welch t intervals. Percentile intervals covered 90% at nominal 95% with 8 subjects per
  arm. Each effect now reports `standard_error`.
  Provenance records the new permutation, bootstrap, and multiplicity methods. Treatment-effect
  reports serialized by earlier versions therefore fail validation and must be regenerated.
- The treatment-effect omnibus statistic uses an arm-centered pooled within-group covariance,
  recomputed for every permutation, so a real effect no longer inflates its own covariance.
- `GeneralizedLeastSquaresFusion` now widens its interval when evidence disagrees beyond the
  supplied covariance (`EvidenceDispersionPolicy.MULTIPLICATIVE`, default). The half-width is
  `max(z, t_{k-1} sqrt(Q/(k-1))) x SE`, and the reported SE is scaled by `sqrt(max(1, Q/(k-1)))`.
  `EvidenceDispersionPolicy.FIXED` keeps the previous behavior.

## [0.4.0a1] - 2026-08-21

### Added

- Completed the Phase 2 evidence layer with typed estimands and calibration references,
  covariance-aware generalized least-squares and hierarchical fusion, expected-evidence policies,
  influence diagnostics, and genome-scale expression, methylation, protein, variant, and signature
  contracts.
- Added provider-neutral, release-pinned external biology artifacts for annotations, gene sets,
  overrepresentation and directional ranked-set analysis, interaction networks, variants,
  ortholog translation, sequencing manifests, provider exports, and bounded-memory NDJSON or
  optional Parquet archives. Descriptive database outputs remain explicitly outside efficacy
  fusion.
- Added Phase 3 prespecified continuous-time linear-Gaussian state estimation with exact
  irregular-time discretization, partial-channel Kalman updates, RTS smoothing, forecasts,
  held-out forecast calibration, innovation change-point detection, and hash-bound model and study
  provenance.
- Added Phase 4 subject-endpoint contracts, explicit raw-study and latent-state bridges, factorial
  main-effect and departure-from-additivity analysis, classical and HC3 uncertainty, endpoint
  weighting, multiplicity control, cell/rank diagnostics, and two-by-two design helpers.
- Added a fail-closed four-phase workflow with explicit boundary inputs, a serialized Phase 1 QC
  gate, phase dispositions, cross-validated input/configuration/result identities, manifest-last
  publishing, no-clobber behavior, and checksum-verified loading.
- Added deterministic Phase 3, Phase 4, external-biology, and complete four-phase examples plus
  architecture and stakeholder use-case documentation.

### Changed

- Advanced the Phase 1 audit-report schema to version 3: profiler-origin longitudinal exclusions
  now participate in the serialized exclusion ledger, and reports strictly bind QC disposition,
  analysis plans and results, exclusion counts, and artifact inventory. Version 2 reports must be
  regenerated under the stronger contract.
- Hardened Phase 1 serialization against non-finite outputs, ambiguous wildcard/exact visit
  requirements, duplicate or drifting longitudinal axes, nonchronological selected visits,
  inconsistent readiness-table arithmetic, and detached detection or randomized-inference
  provenance.
- Made covariance symmetry, reported-variance agreement, positive-semidefinite checks, and
  hierarchical cross-modality detection invariant to marginal numerical scale; completed fusion
  result mappings are now immutable.
- Bound every paginated provider-export receipt to its exact ordered raw-page bytes (archive format
  v2), made interaction-network row accounting exhaustive, rejected secret-bearing resource URIs,
  and rejected symlink redirection in chunked-store integrity paths.
- Enforced shared feature type/namespace compatibility for upstream feature effects and made
  Hugging Face embedding provenance immutable and input-aligned; overlapping chunk pooling is now
  explicitly reported as a nonlinear context heuristic rather than unbiased per-base averaging.
- Phase 1 longitudinal extraction now resolves exact modality/feature/unit channels, records source
  rows and effective timestamps, rejects non-finite contamination, and prevents one observation
  from satisfying more than one expected visit.
- Phase 1 change, sequential, and randomized-treatment reports now retain structured exclusion,
  calibration, inference, and reconstruction provenance; serialized fitted detectors are
  integrity-checked before reuse.
- Phase 1 randomized treatment-effect inference now requires an explicit randomized-assignment
  declaration and rejects observational exposure groups before unrestricted label permutation.
- Study artifact hashing is now order-invariant for subjects, interventions, and observations while
  continuing to bind logical study content and metadata. Persisted study-derived identities from
  earlier alpha versions must be regenerated.
- Factorial analyses now require an explicit randomized or observational assignment declaration;
  interaction coefficients are documented as departures from additivity on the declared scale,
  not automatic synergy or efficacy claims.
- Phase 3 workflow and endpoint bridges now retain the canonical state-report artifact identity;
  state and combination reports reject contradictory serialized partitions, factorial cells,
  assignments, coefficients, and inferential summaries. Combination reports additionally bind the
  complete study used for intervention assignments and covariates.
- Phase 3 innovation reports now state explicitly that their empirical false-alarm rate is
  per-innovation and does not control familywise error across a subject trajectory or cohort;
  serialized held-out partitions and threshold decisions are cross-validated on load.
- Timed Phase 2-to-3 evidence is now row-order invariant, retains complete estimand, species,
  tissue, assay, and calibration provenance as observation attributes, rejects mixed semantics
  within one state channel, and prevents reuse of one evidence record at multiple times. Phase 4
  rejects unknown endpoint exclusions and requires cell and diagnostic exclusion partitions to
  agree exactly, while binding the endpoint source artifact into the combination-report identity.
- Workflow publication and loading now reject symbolic-link roots, managed artifacts, and managed
  ancestor paths so a bundle cannot read or write outside its selected directory.

## [0.3.0a3] - 2026-08-15

### Added

- Provider-neutral, immutable feature domains, external-resource snapshots, exact feature queries,
  secret-free query provenance, and separate raw-response versus normalized-artifact checksums.
- Offline functional-annotation and versioned gene/protein-set imports plus validated,
  explicit-background overrepresentation analysis with audited local multiplicity correction.
- Offline interaction-network imports with canonical endpoints, evidence channels, confidence and
  truncation semantics, seed coverage, and a hard non-fusible evidence boundary.
- Allele- and assembly-exact variant annotation imports and dosage joins with strict integral
  coordinates, reference-span validation, and an explicit no-equivalence-normalization policy.
- Integrity-bound public sequencing manifests preserving study, sample, experiment, and run
  hierarchy, with verified-only independent-subject counts.
- Typed protein-abundance matrices, explicit HGNC/STRING identifier semantics, a complete Phase 2
  structure/use-case guide, and an offline GO/STRING-shaped example.

### Changed

- Hardened ortholog translation with exact source/target domains, source-query and resource
  provenance, optional declared confidence semantics, target-collision and translated-weight
  audits, tissue preservation, and a non-fusible boundary.
- Bound feature-effect batches to their contrast and parent analysis, and included the full
  signature fingerprint in downstream provenance.
- Replaced genomic matrix hashing with the tagged, length-delimited v2 schema. Dense and canonical
  CSR representations of the same logical matrix now hash identically; v2 digest values are not
  compatible with earlier alpha hashes, so persisted calibration/provenance artifacts must be
  rebuilt when migrating.

## [0.3.0a2] - 2026-08-13

### Added

- Evidence-level estimands and provenance, covariance-aware generalized least-squares fusion,
  numerical conditioning diagnostics, and evidence/modality influence analysis.
- Hierarchical fusion that combines correlated clocks or signatures within modalities before
  balancing evidence across modalities.
- Dense and sparse genome-scale data contracts with expression, methylation, AnnData-like,
  VCF/BCF, and genomic-interval adapters.
- Prespecified genomic signature scoring, subject-clustered contrast uncertainty, correlation-aware
  feature-effect aggregation, and leakage-aware genomic target calibration.
- An optional, immutable-revision Hugging Face sequence-embedding interface with explicit model
  license, layer, pooling, strand, chunking, and no-silent-truncation policies.
- A synthetic canine workflow comparing naive, covariance-aware, and hierarchical genomic fusion.
- A public GSE131754 genome-scale benchmark with joint subject-bootstrap covariance, explicit
  covariance shrinkage, pathway-specific estimands, and age/sex/dose separation.
- Versioned cross-species signature translation with explicit one-to-many policies and retained
  feature-weight diagnostics.

## [0.3.0a1] - 2026-08-12

### Added

- Phase 2 fixed- and random-effects multimodal fusion with explicit external calibration,
  missing-modality policies, heterogeneity diagnostics, confidence intervals, and
  leave-one-modality-out influence analysis.
- A documented synthetic canine example covering coherent, conflicting, and missing-assay
  scenarios.

## [0.2.0a2] - 2026-08-02

### Added

- Citation metadata and a documented scientific-software release process.
- Trusted Publishing automation for token-free PyPI releases from GitHub.
- PyPI, changelog, and release-discovery metadata.

## [0.2.0a1] - 2026-07-30

### Added

- A one-command Phase 1 study audit with canonical input and artifact hashes, standardized
  CSV/JSON/Markdown outputs, overview and DSP visualizations, optional held-out detection and
  randomized inference, and public canine validation.
- An explicit RejuvenationKit client identity for reliable public Harvard Dataverse downloads.
- Out-of-fold control calibration, randomized multivariate treatment-effect tests, bootstrap
  channel intervals, and a synthetic canine rapamycin example completing the Phase 1 roadmap.
- Configurable Phase 1 QC for values, units, required-feature missingness, temporal ordering,
  technical-replicate disagreement, and batch mean shifts.
- Absolute expected-visit schedules with inclusive tolerance windows, subject/cohort selectors,
  visit-level completeness, and out-of-window measurement findings.
- Subject-relative schedules resolved from timezone-aware enrollment or dosing anchors.
- Cohort and intervention versus batch association screening using Cramér's V.
- A tested GSE131754 adapter and end-to-end public rapamycin RNA-seq QC example.
- A tested Dog Aging Project adapter and real canine longitudinal chemistry QC example.
- Typed visit-coverage, complete-case retention, and paired-analysis readiness profiles.
- Visit-level distribution summaries, Tukey-IQR outliers, and attrition-bias diagnostics.
- Shrinkage-covariance multivariate change detection with whitening and empirical false-alarm
  calibration.
- A public canine multimodal example combining longitudinal clinical chemistry and metabolomics.
- Optional DSP diagnostic figures for covariance, detection thresholds, whitened innovations, and
  subject-level component energy.
- Reference-conditioned sequential multimodal detection with irregular-time normalization,
  subject-level false-alarm calibration, onset, persistence, and modality evidence.
- A three-wave public canine demonstration and sequential trajectory, classification, and
  modality-evidence figures.
- A synthetic TRIAD-like rapamycin example demonstrating individual onset, persistence,
  transient response, and dominant evidence modality without implying unreleased trial results.
- Structured report metrics, severity counts, summaries, documentation, and synthetic tests.
- Generalized experimental-confounding diagnostics for site, clinic, visit/timepoint, plate,
  assay run, operator, vector lot, manufacturing batch, sequencing lane, and custom factors.

## [0.1.0] - 2026-07-25

### Added

- Initial pre-alpha architecture, schemas, phase interfaces, documentation, examples, and CI.
