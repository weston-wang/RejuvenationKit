# Outreach drafts

Ready-to-send text. Every number here comes from the repository's reproducible scripts
(`paper/reproduce.py`, `examples/itp_lifespan_reanalysis.py`). Send these from your own accounts
and edit them freely; do not send them as written without reading them.

**Superseded lead.** Since these were written, the strongest result in the project changed. Open any
cold email to a reprogramming or geroprotector group with the per-animal detectability finding
(`docs/per-animal-detectability.md`): a 70-fold swing in required sample size from one analysis
choice that is standard practice, replicated in three cohorts across two species. It is immediately
useful to a lab whatever they conclude about reprogramming, which is what gets a reply. Numbers in
the drafts below that concern effect sizes should be checked against
`docs/what-survives.md` before sending.

**Updated after the OSK work.** Draft 6 below is the strongest material and did not exist when
these were written: it leads with a methodological finding that is useful to a reprogramming lab
regardless of what they think of the null, which is the only kind of cold email that gets read.
Send 6 first to reprogramming groups.

Order to send them in: 1 (ITP) first, because it is about their own public data and is the
easiest claim for a stranger to check. Then 3–4 (clock libraries), then 2 (Rejuvenate Bio) with
a link to any ITP reply, and 5 last.

Repo link used below: https://github.com/weston-wang/RejuvenationKit. If you rename the
repository, update the links.

---

## 1. Email: NIA Interventions Testing Program investigators

To: the ITP site principal investigators (University of Michigan, The Jackson Laboratory,
UT Health San Antonio). Their addresses are on the ITP pages at nia.nih.gov.

**Subject:** Reanalysis of C2011 metformin + rapamycin: a design note on borrowed controls

Dear Dr. ___,

I reanalysed the public C2011 lifespan data (Mouse Phenome Database) with site-stratified
restricted mean survival time to 1050 days. The headline result agrees with yours:
metformin + rapamycin gives +98 days in females and +101 in males.

Two things may be useful for future cohorts:

1. **The data show no synergy, and bound it.** The departure from additivity,
   (combination − metformin) − (rapamycin − control) with rapamycin taken from C2009, is
   −12.5 days (95% CI −57.4 to +32.4) in females and +14.2 (−52.4 to +80.9) in males. In females,
   synergy above about a month of restricted mean lifespan is unlikely. Males are too imprecise
   to say.
2. **Borrowing the single agent from an earlier cohort is expensive.** Treat cohorts as a
   graph, with arms as nodes and shared cohorts as edges. The variance of the interaction
   contrast is then an effective resistance. It predicted the observed standard errors within
   5% (23.8/36.2 predicted vs about 22.8/34.0 observed). The same calculation says a concurrent
   rapamycin-alone arm in C2011 would have given equal precision with 720 mice instead of 992.

The full analysis, including the code that downloads and checksums your files, is here:
https://github.com/weston-wang/RejuvenationKit/blob/main/docs/itp-lifespan-reanalysis.md

I'd value being told where this is wrong, particularly on site handling or the choice of
horizon.

Best regards,
Weston Wang

---

## 2. Email: Rejuvenate Bio

To: the scientific contact on rejuvenatebio.com (or a scientist there you already know).

**Subject:** Small-cohort lifespan statistics: an offer of a free design review

Hello ___,

I build open-source statistics tools for aging-intervention studies (RejuvenateKit, Apache-2.0
licence). Two results from it bear on small mouse lifespan studies like the late-life
gene-therapy work:

- **Textbook RMST intervals under-cover at small n.** At 10 mice per arm, the standard
  restricted-mean-survival interval covers 91.4% instead of 95%. With a small-sample variance
  correction and t-based intervals, coverage is 95.2%.
- **Cage effects inflate significance.** When cage-mates share outcomes, animal-level intervals
  cover only 86–88%. Resampling whole cages restores 95–96%.

For combination programmes it also handles staged designs. If the combination is tested in a
later cohort, place one of its single agents beside it rather than a fresh control. A fresh
control doubles the variance of the interaction.

The offer: send me a planned design (arms, n per arm, cohorts, cages). I'll return the predicted
precision and power for each contrast you care about, and a cheaper allocation if one exists.
No data needs to leave your hands.

Methods and validation: https://github.com/weston-wang/RejuvenationKit/blob/main/paper/methods-note.md

Best,
Weston Wang

---

## 3. GitHub issue for bio-learn/biolearn

**Title:** Downstream adapter: trial-level surrogate validation and leakage-safe age
acceleration for biolearn clock outputs

Hi, thanks for biolearn. I maintain RejuvenateKit, which consumes biolearn predictions rather
than reimplementing clocks. `clock_table_from_biolearn` accepts both `ModelGallery` predictions
and the frame from `biolearn.mortality.run_predictions`. Our test suite runs a real biolearn
Horvath clock through it when biolearn is installed.

What it adds downstream:

- age acceleration fitted on reference samples only, so treated samples can't leak into the
  age regression;
- trial-level surrogate validation: given several interventions with both a clock effect and an
  outcome effect, it reports leave-one-out prediction of the outcome effect, with
  uncertainty from both levels.

Docs: https://github.com/weston-wang/RejuvenationKit/blob/main/docs/clock-integration.md

Two questions:

1. Is the output shape of `run_predictions` stable enough to depend on, or should we pin a
   version?
2. Would a short "downstream analysis" pointer in your docs be welcome? If so, I can open a PR.

---

## 4. GitHub issue for rsinghlab/pyaging

**Title:** Downstream adapter for pyaging predictions: surrogate validation and treatment-effect
analysis

Hi, thanks for pyaging. RejuvenateKit (Apache-2.0) reads pyaging's AnnData output through
`clock_table_from_pyaging`. It then runs leakage-safe age acceleration, randomized
treatment-effect estimates and trial-level surrogate validation on the clock values.

Docs: https://github.com/weston-wang/RejuvenationKit/blob/main/docs/clock-integration.md

Question: is the `adata.obs` column naming for clock outputs considered stable across releases?
If not, which field should a downstream package key on?

---

## 5. Community post (r/longevity or a longevity forum)

**Title:** Open-source: lifespan-study statistics that hold coverage at 10 mice per arm, plus a
reanalysis of ITP metformin + rapamycin

I've released RejuvenateKit, an Apache-2.0-licensed Python package for designing and analysing
intervention studies in aging. It was cross-checked against statsmodels, scipy and lifelines.
What it shows on real and simulated data:

- **ITP C2011 reanalysis.** Metformin + rapamycin adds about +100 days of restricted mean
  lifespan in both sexes. There is no evidence of synergy over rapamycin alone. The additivity
  interval is about ±45 days in females and ±67 in males, so large synergy is ruled out in
  females only.
- **Design graphs.** Treating cohorts as a graph predicts the precision of any comparison before
  you run the study. A staged combination study should include a single agent beside the
  combination, not a fresh control.
- **Small studies.** Textbook RMST intervals cover 91% instead of 95% at 10 per arm, and
  ignoring cages drops coverage to 86–88%. Both are fixed in the package.
- **Two published negative results.** Graph smoothing on pathway networks and matched filtering
  across visits did not help.

No-code use: `rejuvenatekit lifespan data.csv --strata site --cluster cage`

https://github.com/weston-wang/RejuvenationKit

Criticism is welcome, especially from people who run mouse lifespan studies.

---

## 6. Email: reprogramming groups (Rejuvenate Bio, Altos, academic OSK labs)

To: whoever runs methylation analysis there, not the CEO. A first author on their most recent
methylation paper is the right target.

**Subject:** A circularity that manufactures 81% of a mouse lifespan in reprogramming analyses

Dear Dr. ___,

I think there is a failure mode worth knowing about in a very common reprogramming analysis, and
it is cheap for you to check against your own pipeline.

The pattern is: define an aging signature from young versus old animals, then show the treated
group sits closer to young. It is circular whenever the controls that built the signature are
also scored on it. Those controls partly fit their own noise and get pushed outward along the
axis; an independent treated group cannot, so it lands closer to young for no biological reason.

Two numbers for how large that is. In simulation with **no treatment effect whatsoever**, over
400 replicates, this called a significant rejuvenation effect in **every single run**. On real
mouse OSKM liver (GSE156557, two weeks after one transient cycle) it produced −33 weeks at
p = 0.016, which is **81% of the real young-to-old gap**; rebuilding the axis from controls
disjoint from the scored ones left −3.9 weeks at p = 0.76.

The part I would flag hardest: **leave-one-out does not fix it.** It removes the bias but leaves a
67% false-positive rate, because each held-out axis still shares all but one of the same animals,
so the scores are correlated and the variance is understated. Only a control group genuinely
disjoint from the axis reached nominal (5.8%).

One command reproduces all of it, with a known-zero ground truth:

    git clone https://github.com/weston-wang/RejuvenationKit && cd RejuvenationKit
    pip install -e . && python paper/reproduce.py        # table 12

(Add `--quick` for a two-minute smoke test, but it runs only a handful of replicates, so the
rates come out coarse — 0.50 rather than 0.67, and so on. The figures above are from the full
run, which takes a few minutes.)

Three other error modes in the same table, each of which I committed myself before catching it:
counting arrays as animals (39.3% false positives, where six tissues per mouse are pooled as
independent), age-imbalanced comparator arms (+0.747 y of apparent effect from nothing), and
reading a clock without identity correction (−13.3 y at p = 0.0018 on a contrast whose
identity-blind reading is +2.2).

I should be straight that the same work finds no retained rejuvenation across four datasets, with
the mouse 4F in vivo design excluding effects above a tenth of lifespan at 97% power. You may well
disagree with that, and the bound is narrow enough to argue with. But the guards stand on their
own: they are reproducible from simulation, independent of whether my nulls are right, and they
would have caught four mistakes in my own analysis before I published them.

If a null in your own data turns out to be real, the more useful question is what would settle it.
For the in vitro case that is about eight donors with sorted fractions against a subspace pinned
by public differentiation data — roughly 90% power at a three-year retained effect, which is a
modest experiment.

Happy to be told where this is wrong.

___

**Why this one goes first:** it offers them something usable (a check against their pipeline)
before it tells them something unwelcome (the null), and the usable part is reproducible by a
stranger in two commands. The null is stated plainly rather than buried, because burying it would
be the thing that destroys the credibility of everything above it.
