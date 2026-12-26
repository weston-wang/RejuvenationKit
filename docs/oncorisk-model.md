# Cancer-risk model

What an intervention does to a dog's chance of dying of cancer, computed rather than
asserted. Lives in `rejuvenatekit.synergy.oncorisk`; knowledge in
`src/rejuvenatekit/synergy/knowledge/oncogenic_channels.json`; runner `tools/run_oncorisk.py`.

## Why it is separate from the harm model

The organ-harm layer scores a margin of exposure: a threshold dose divided by the dose given.
Cancer has no threshold. It is the outcome of a stochastic process with a long latency, so a
drug changes it by changing a rate. The harm model also reads safety text, and no safety text
calls an antioxidant a tumour promoter, so the agents whose cancer effect is best documented
are exactly the ones it cannot see.

## Structure

A two-stage clonal-expansion process (Moolgavkar-Venzon-Knudson). Normal stem cells acquire a
first driver lesion at rate `nu`; an initiated cell divides at `lam`, is lost at `delta`, and
becomes malignant at `mu2`. An agent acts on four channels:

| Channel | Rate | What acts here |
|---|---|---|
| `initiation` | `nu` | genotoxicity, oxidative DNA damage, repair capacity, phase II induction |
| `promotion` | `lam` | mTORC1, IGF-1, insulin, NF-kB inflammation, adiposity, sex steroids |
| `clearance` | `delta` | apoptosis, autophagic culling, senescent removal, immune surveillance |
| `conversion` | `mu2` | telomerase activation, topoisomerase poisoning |

Three consequences make the split worth carrying.

**Initiation and promotion are not interchangeable in an old dog.** A seven-year-old carries
initiated clones already: clinically detectable occult malignancy runs 2.7% at that age
(Burton 2025, 902 screened healthy dogs), and pituitary neoplasia alone is found in 14% of
middle-aged dogs at necropsy (Polledo 2018). An agent that lowers initiation has little left
to prevent; an agent that changes promotion or clearance acts on what is already there. This
is why sulforaphane and quercetin rank differently at 3 years and at 10.

**Promotion has leverage.** `lam` and `delta` nearly cancel; net expansion is their small
difference. A few per cent on either moves net expansion by a large fraction. `lam` has no
canine value, so it is a swept parameter, and because the rapamycin coefficient is *calibrated*
at each `lam`, most of that sensitivity cancels in the final answer.

**One drug can act on two channels with opposite signs.** Rapamycin lowers promotion through
mTORC1 and lowers clearance through immunosuppression. Which wins is a property of the
*schedule*, not the drug, because the two effects have different exposure requirements.

The hazard is obtained by solving the backward Riccati equation for the probability that one
initiated cell leaves no malignant descendant, for every end time in a single vectorised
sweep. That handles piecewise-constant rates, which is what starting a drug in middle age is.

## Baseline calibration

Per dog, not global. For weight `W`, two unknowns (`nu`, the competing non-cancer hazard
level) are solved so that two published relations hold:

* median all-cause survival `= 13.3 - 0.08 W` years, and
* cancer share of deaths `= 7.84e-7 * W * T^4`,

both from Nunney (2024, R Soc Open Sci 11:231356), whose multistage fit across 146 breeds and
three independent mortality datasets selected four rate-limiting stages and linear scaling
with body weight. The net clone expansion rate is then solved so the fitted cancer hazard
rises with a log-slope of 0.4006 per year between ages 5 and 10 — the Agria estimate
(Egenvall 2005, 353,125 insured dogs), a doubling time of 1.73 years.

This reproduces the observed non-monotonic peak in lifetime cancer *death share* at about
33 kg: giant breeds do not have a lower cancer hazard, their competing mortality truncates
the years in which cancer kills.

### What validates and what does not

| Check | Fitted? | Result |
|---|---|---|
| Lifetime cancer share by weight | yes | within 0.6 points across 5–70 kg |
| Median lifespan by weight | yes | exact |
| Cancer hazard log-slope, ages 5–10 | yes | 0.4006/yr, doubling 1.73 y |
| Early age exponent (ages 2–7) | **no** | model gives 2.0, Nunney's four stages imply 3 |
| Cancer hazard level at age 7 | **no** | model 0.016/yr vs Agria 0.0085/yr |

The non-cancer Gompertz slope is taken from the project's individual-dog model, which solves
the non-cancer component's level and rate against the breed median, the neoplastic share and
the shape of a control survival curve. Its rate steepens with size, from a doubling of 2.9
years at 5 kg to 1.8 years at 60 kg, which is a real improvement over the flat 0.25 this
module assumed before. Only the *rate* is taken, not the level: the level stays fitted here so
that the competing hazard and this module's own cancer hazard remain mutually consistent.

A correction worth recording, because it was nearly shipped as a finding. With that rate in
place the fit first came out four points low on the cancer share in giant breeds, and the
diagnosis offered was a genuine conflict between the imported rate and Nunney's giant-breed
share. It was neither: the fitted initiated-cell supply was hitting an arbitrary ceiling of
1,000 per year. An initiated cell's chance of ever throwing a malignancy is small — malignant
conversion runs near 1e-6 per cell-year — so the supply that reproduces an observed cancer
share is large in absolute terms, and a 60 kg dog has on the order of 1e13 cells to draw from.
With the ceiling raised, every weight from 5 to 70 kg hits both constraints to within 0.6
points. The lesson is that a clamp put in to keep a solver well behaved reads exactly like a
substantive result once it binds.

The fitted supply then runs 62 per year at 5 kg to 1,190 at 60 kg — a factor of 19 across a
factor of 12 in weight. It is never told about body weight directly, so that near-linear
scaling is an independent check on the cell-number relation Nunney's fit assumes.

The early exponent is off by about one stage: a two-stage process with clonal expansion
produces `t^2` in its pre-exponential phase. It does not affect an intervention started at
7–10 years, where the hazard is already exponential. The level sits above Agria because the
model is anchored to Nunney's lifetime share, built on necropsy and owner-survey series
reporting 27–30% of deaths as cancer, while the Agria insured cohort records 18% and is
censored at age 10.

## The rapamycin arm

One free coefficient: the promotion effect at full mTORC1 inhibition. It is fixed by
requiring that, under the regimen the only randomised human cancer-incidence estimate was
measured on — continuous daily sirolimus at immunosuppressive troughs — the model reproduces
that estimate net of the immune clearance the same regimen costs. Knoll et al. (2014, BMJ
349:g6679), 21 trials, 5,876 kidney recipients: malignancy HR 0.60 (0.39–0.93), non-melanoma
skin cancer 0.44 (0.30–0.63). Half the benefit is attributed to withdrawal of the calcineurin
inhibitor rather than to sirolimus, because the conversion subgroup (HR 0.34) beats the
de novo trials (HR 0.60); the attribution is a swept parameter and attributing all of it to
sirolimus would make the model *more* optimistic.

Everything said about weekly dosing then follows from the exposure profile alone.

### Exposure

Target engagement is computed from a mono-exponential decay across the dosing interval, with
steady-state accumulation. Two things are deliberately separated:

* **mTORC1 engagement** — steep and low-EC50. Paoloni et al. (2010) found phospho-S6 in dog
  PBMC fully modulated at the lowest dose tested, with no relationship to Cmax, trough or
  AUC. mTORC1 engagement saturates below any dose anyone would give.
* **Lymphocyte suppression** — averaged over a 120-hour clonal-expansion window and over
  every phase of the dosing cycle, because what suppresses an immune response is sustained
  inhibition across its expansion, not a peak. The IC50 is 0.91 ng/mL (1.0 nM), measured in
  **rat** whole blood (Ferron and Jusko 1999). Species mismatch, flagged; whole blood is the
  right matrix, which matters more here, since sirolimus is ~95% sequestered in erythrocytes
  and a free-plasma IC50 against a whole-blood dog concentration would be wrong by two orders
  of magnitude.

The immune arm of clearance is biphasic. Sustained suppression removes clearance — the
mechanism behind the label's lymphoma warning. Intermittent inhibition with a long drug-free
interval *improves* immunity: low-dose everolimus in elderly humans cut PD-1-positive CD4 and
CD8 T cells by 30% and 37% and raised influenza titres ~20% (Mannick 2014), and the follow-up
cut infections 38% over the next year (Mannick 2018) — with an inverted-U, the two lower
regimens meeting the endpoint and the highest not. So the gain term is gated on
`(1 - suppression)^2`. These coefficients are anchored to the magnitude of those immune
readouts, not to any measurement of tumour clearance, and no experiment has measured either
against a tumour challenge at low intermittent exposure. They are the model's weakest numbers.

### The pharmacokinetic fork

Two published dog sources disagree by ~5× on exposure per mg/kg and 2× on half-life, both
oral dog whole blood, so species, route and matrix do not explain it:

| Source | Dose | Cmax | t½ |
|---|---|---|---|
| Veterinary enteric-coated formulation (patent CA3165259A1, not peer reviewed; the TRIAD formulation) | 0.15 mg/kg | 2.23 ng/mL | 16.4 h |
| Larson 2016, immediate release, 5 hounds | 0.1 mg/kg | 8.39 ng/mL | 38.7 h |

They are carried as separate scenarios, never averaged. Under the first, a weekly dose
engages mTORC1 at 29% and barely touches lymphocytes (suppression 0.15). Under the second it
engages mTORC1 at 94% and suppresses lymphocyte proliferation for most of the week (0.79).

The two land in nearly the same place on cancer — about −20% relative at `lam = 3` — for
opposite reasons: little engagement and no immune cost, versus full engagement and a real
immune cost. That convergence is the most reassuring single result in the model, and it is
not something it was built to produce.

## Uncertainty

`harm_probability` draws over the five things genuinely not pinned down: which
pharmacokinetics is right, the gross division rate, the sirolimus attribution, the
immune-mediated share of clearance, and how much clearance full suppression removes. For a
30 kg dog started at 10 years, 400 draws:

| Regimen | P(harmful) | P(protective) | median | 90% interval |
|---|---|---|---|---|
| Weekly, trial formulation | 0.00 | 1.00 | −34% | −62% to −8% |
| Weekly, either PK | 0.06 | 0.93 | −30% | −64% to +3% |
| Daily, either PK | 0.18 | 0.81 | −28% | −64% to +44% |

The sign flips only when the pessimistic end of several parameters is taken at once:
attributing none of the human benefit to sirolimus, a high immune share of clearance, the
higher-exposure pharmacokinetics, and frequent dosing.

## Known limitations

* No canine cancer-incidence data exist under any agent in the catalogue. TRIAD will produce
  the first (580 dogs, 0.15 mg/kg weekly, 12 months dosing + 24 months follow-up). Nothing
  here is validated against a dog outcome.
* No tumour type, no metastasis, no treatment. One lethal-cancer hazard.
* The ITP mouse cohorts shifted the tumour *spectrum* at continuous 14 ppm — lung carcinoma
  rose from 15% to 34% of assigned causes of death (Miller 2011, P=0.04) while lymphoma and
  haemangiosarcoma fell. A single-compartment model cannot express a spectrum shift, and the
  cause is unexplained.
* In the same cohorts the *proportion* of mice dying of cancer barely moved (≈93% to ≈89%);
  the lifespan benefit was a timing shift. The model reproduces timing shifts, so a large
  reduction in lifetime share should be read with that in mind.
* The autophagy clearance term is one number for a mechanism that is tumour-suppressive
  before transformation and pro-survival after.
* Neuter status is not an input, which matters most for the DHEA entry.
* 102 of 136 agents are derived from the mechanism graph rather than curated, so their
  effects reflect how an entry was annotated as much as what the agent does.

## Individual factors

Age at start, body weight, breed excess over the size prediction, sex, biological-age offset,
comorbidity and a drug-handling exposure multiplier (ABCB1/MDR1, CYP3A) all enter. For weekly
rapamycin in a 30 kg dog the largest levers are age at start (−40% at 7 years falling to −5%
at 13) and biological age (−33% if two years young for its age, −9% if two years old). Breed
excess should be passed as 1.0 for almost every breed: size already carries it, and Nunney
found only 4 of 85 breeds above the prediction band.
