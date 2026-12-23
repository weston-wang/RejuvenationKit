# What survives correction: five public datasets

Each analysis in this repository was run twice — once the way such a study is normally read, and
once with the specific check that case demands. This page puts the pairs side by side. Every number
is from a committed analysis with its code path; the per-finding pages carry the detail.

| dataset | read the normal way | after the appropriate check | the check |
| --- | --- | --- | --- |
| OSKM, naturally aged mice, liver ([detail](reprogramming.md)) | **−33.0 weeks, p = 0.016** — 81.2% of a real age gap | **−3.9 weeks (−33.8, +26.0), p = 0.76** | controls disjoint from the axis they are scored on |
| Human fibroblast → iPSC, sorted fractions | **−13.30 y, p = 0.0018** | **+2.24 y (−1.15, +5.63), p = 0.126** | a clock blind to cell identity by construction |
| Exenatide, aged mice, 11 tissues ([detail](intervention-direction.md)) | **−0.129, p < 0.0001**, within-chip paired p = 0.0002 | **per-animal AUC 0.441** — no individual animal classified | a young treated arm, per-animal scoring, batch-held-out axis |
| Human neurons, OSK, 12 donor-matched pairs | no inflated reading to correct — paired from the start | **+0.942 y (−1.035, +2.919), p = 0.317** | detectable only above 3 y at 87% power |
| 4F partial reprogramming in vivo, 6 tissues ([detail](osk-evidence.md)) | no inflated reading to correct — strata resolved | **+0.013 y (−0.121, +0.148), p = 0.8388** | detectable 0.211 y at 90% |

## What the table says

**Every apparently positive reading collapsed, and no two collapsed for the same reason.** The liver
result died of a circular axis. The iPSC result died of a cell-identity confound. The exenatide
result survives as a group mean and dies as a per-animal readout. Had any single one of these been
the field's only problem, one fix would do. Four distinct failure modes need four distinct checks,
and that is the argument for a toolkit rather than a guideline.

**The two studies that were clean from the start were null from the start.** Nothing was corrected
away in the neuron and 4F cases, because a donor-matched or strata-resolved design has nowhere to
hide an artefact. Both came back null with honest confidence intervals and an explicit detection
limit. That is what the corrected analyses look like when they are done right at the design stage
instead of afterwards.

!!! warning "What this table is not"

    It is not a survey of the literature. These are five datasets this project could obtain and
    reanalyse, chosen because they bear on reprogramming and geroprotection, not sampled from
    published claims. Four of the five are small. The corrected readings are not evidence that
    reprogramming or GLP-1 agonism does nothing — they are evidence that **these particular data do
    not support the readings they would normally be given**, which is a narrower and more defensible
    claim.

    A corrected null is also not a disproof. Every row carries a detection limit, and in the 4F case
    that limit is 0.211 y — a real effect smaller than that would be invisible here.

## Why there is no universal correction factor

It is tempting to treat the measured leakage inflation as a divisor — take a published effect,
divide by three, call it corrected. **That does not work, and testing it is how the mechanism became
clear.**

In the OSKM cohort both quantities can be measured on the same samples: the age-axis inflation
(young against old controls, in-sample against held out) and the effect collapse (circular axis
against disjoint). If leakage scaled the effect, the first would predict the second. It does not:

| tissue | inflation (multiplicative prediction) | observed collapse |
| --- | ---: | ---: |
| Liver | 2.82× | **9.18×** |
| Pancreas | 4.68× | **−1.04×**, the sign reverses |
| Spleen | 1.37× | **2.97×** |

The additive model fits instead. A circular axis pushes the **controls** outward, because they partly
fit their own noise — they land at exactly 100% of the age gap by construction. The treated group
took no part in building the axis and cannot be pushed the same way. The effect is their difference,
so the control group's displacement enters that difference *directly*:

| tissue | control displacement | effect shift | additive error |
| --- | ---: | ---: | ---: |
| Liver | 64.6% | −71.4% | 6.8 points |
| Pancreas | 78.6% | −43.8% | 34.8 points |
| Spleen | 27.0% | −34.8% | 7.8 points |

Mean absolute error 16.5 percentage points for the additive model against 4.31× for the
multiplicative one, which also gets the sign wrong in pancreas.

!!! danger "Two different biases, often conflated"

    - **Effect sizes** carry an **additive** bias equal to how far that study's own controls were
      displaced. It is study-specific, it can exceed any inflation factor, and it can reverse a
      sign. **A published effect cannot be corrected by dividing by anything** — the data must be
      reanalysed with disjoint controls.
    - **Power calculations and per-subject detectability** carry a **multiplicative** inflation of
      d′, measured at 2.7× to 6.3× across three cohorts. There a factor is meaningful.

    An earlier framing in this project described the effect-size bias multiplicatively. That was
    wrong, and this test is what showed it.

## The checks, by what they need from a design

Three of the four corrections cannot be applied after the fact. They are design decisions:

| check | needed at design time | cost |
| --- | --- | --- |
| controls disjoint from the axis | enough control subjects to split | a handful of extra controls |
| young treated arm | a fourth arm | one arm |
| batch-held-out axis | sentrix / plate / run ids **reported** | nothing, if recorded |
| identity-blind clock | — | applies after the fact |

The third row is the cheapest and the most often missed. Most deposited datasets omit chip
identifiers, and without them the batch-held-out analysis cannot be run at all — not by the original
authors, and not by anyone reanalysing the data later.
