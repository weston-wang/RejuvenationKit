# Predicting which supplement combinations depart from additivity

Catalogs of anti-aging supplements grade single agents. Owners do not give single agents.
A senior dog is typically on a joint supplement, a fish oil, a cognition blend and a
probiotic at once, and no trial has tested that stack. The question this module answers is
narrow and mechanistic: **for a pair of agents, does the pair act above, below, or at the
sum of its parts, and why?**

The answer is a hypothesis, not evidence. Nothing in the model is fitted to combination
outcomes in dogs, because almost no such outcomes exist. The output is a ranking for
choosing what to test first, and it feeds
[`recommend_two_by_two_design`](phase-4-combinations.md) when a pair is worth a factorial
study.

## Three layers, because one is not enough

A combination can depart from additivity for reasons that live at different levels, and a
model that only looks at one level cannot see the others.

| Layer | Module | What it can see that the others cannot |
|---|---|---|
| Signal | `synergy.pk` | Whether two agents are present at a target at the same time, and whether a once-daily agent with a 30-minute half-life covers a target that responds in hours |
| Mechanism | `synergy.network` | Whether two agents share a saturating node, or feed two inputs that a node needs at once |
| Microbial | `synergy.microbiome` | Whether one agent is inactive without a converter taxon, feeds the other's taxon, kills it, or rescues the other's first-pass metabolism |

### Layer 1: a dose schedule is a signal

An oral regimen is a periodic impulse train. One-compartment kinetics with first-order
absorption is a linear time-invariant system, so steady-state exposure is the train
convolved with that system. Rather than simulate the convolution and discard a transient,
the transfer function is evaluated on the dosing harmonics, which is the exact steady
state:

```
H(jw) = F ka / ((ka + jw)(ke + jw))        c_n = H(j w_n) / T,  w_n = 2 pi n / T
```

Each mechanism node is then a one-pole low-pass filter with its own time constant `tau`:
the lag between a sustained change in exposure and the node reaching its new level. The
effect signal at a node is the exposure spectrum multiplied by `1 / (1 + j w tau)`.

Two conclusions follow, and both are load-bearing:

* **For slow nodes, dose timing cannot matter.** Membrane phospholipid turnover
  (`tau` about 30 days) and body composition (`tau` about 90 days) attenuate a 24-hour
  ripple to under 1%. Splitting a fish-oil dose, or giving it with or away from another
  supplement, cannot change anything downstream of it. The model therefore refuses to
  predict timing effects there, and only reports a timing sensitivity for pairs whose
  shared node is fast.
* **Short half-lives under-cover fast targets.** Engagement is computed as the
  time-average of a saturating node response driven by the fluctuating signal, divided by
  the response to a flat signal of the same mean. Because the response is concave, a spiky
  exposure engages a fast target less than its average suggests. Once-daily theanine
  engages a receptor-level target at 0.63 of a flat exposure; melatonin at 0.78. The scan
  reports every agent whose regimen falls below 0.9 on one of its own targets.

### Layer 2: a saturating, signed mechanism network

76 nodes, 111 signed edges, each with a confidence that the edge holds in dog tissue. Each
agent drives the nodes it is annotated against; the drive propagates; every node saturates
through `tanh`. Benefit is scored only at four outcome nodes (lifespan, cognition, joint
pain, muscle mass) because the simulation has already carried everything upstream into
them. Scoring intermediate nodes as well would count one mechanism twice.

Two structural features produce departures from additivity with no combination data:

* **Saturation.** Two agents pushing the same node the same way share one saturating
  response. This is the ordinary reason a stack disappoints, and it is why the model's most
  negative predictions are pairs like fish oil with algal oil.
* **Substrate gates.** Five nodes need more than one input at once. Glutathione synthesis
  needs cysteine and glycine; mitochondrial electron flow needs chain capacity and a
  carrier; brain energy needs ketones and chain capacity. At a gated node the drive is
  penalised for imbalance, so raising one input alone does little and raising both does
  much more than the sum. Liebig's law, in a graph.

Two curation rules keep the graph honest. A target is dropped when another target of the
same agent has a direct edge to it with a matching net sign, so that annotating a cause and
its effect does not count one mechanism twice (49 of 297 annotations were dropped this
way). And node polarity, the signed sensitivity of the outcome basket to each node, is
computed from the graph rather than hand-labelled: a node with no path to an outcome gets
polarity zero and cannot contribute, so the graph is never asked to guess.

### Layer 3: the gut

Three interaction classes are invisible in the host graph. A **synbiotic** pair supplies a
substrate and a taxon that ferments it. A **converter dependency** is an agent that is
inactive until gut bacteria transform it: ellagitannins are inert without a urolithin
producer, so a pairing that supplies the producer is synergistic while a pairing of
ellagitannin with finished urolithin A is redundant. **First-pass interference** covers
agents that inhibit glucuronidation, sulfation, P-glycoprotein or canine CYP3A and so raise
a partner's systemic exposure; this is the mechanism behind piperine with curcumin, the one
supplement interaction in common use with a large replicated effect, and it is also a route
to toxicity.

## Uncertainty

Confidence is read as the probability that an edge or an annotated action exists in a dog
at all. Each Monte Carlo draw keeps an edge with that probability and gives the kept edge a
strength between 0.5 and 1, rather than jittering a weight that is always there. Half-lives
are drawn log-normally around their prior with the geometric standard deviation recorded in
the knowledge file, and gate strengths are jittered. The interval a prediction carries is
therefore over the structure of the mechanism as well as its size, which is the honest
thing to be uncertain about here: for most of these agents the canine half-life has never
been measured.

What the interval does **not** cover: whether the graph has the right nodes, whether the
curated annotations are right at all, and whether the benefit score resembles anything a
dog owner would notice.

## The one calibrated parameter

A saturation gain sets how far up the saturating curve a single agent sits, and with it the
overall size of predicted departures. It is the only parameter fitted to measured
combination data, and there is only one benchmark worth fitting: in the NIA Interventions
Testing Program cohort C2011, rapamycin with metformin added 98 to 101 days inside the
1,050-day horizon and departed from additivity by -12 days in females and +14 in males,
neither significant ([ITP reanalysis](itp-lifespan-reanalysis.md)). Bisection on the gain
reproduces that ratio (-0.121 measured, -0.122 achieved) at a gain of 0.483.

One data point sets one parameter, and it sets the scale rather than the order: the
Spearman correlation between the calibrated and uncalibrated rankings over all 7,021 pairs
is 0.67, so the gain moves magnitudes and reorders the middle of the list, not the extremes.

## What came out

119 of the 161 catalog entries are scorable; the rest are blends scored only as
combinations, or are excluded as toxic, avoid-rated or graded N. Of the 7,021 pairs:

* **6,782 (96.6%) are additive.** The model's most common answer is that nothing
  interesting happens, which is the answer most of these pairs deserve.
* **18 pairs open a substrate gate.** The top one, with no combination data in the model,
  is N-acetylcysteine with glycine (point-estimate ratio +0.71, the largest predicted
  departure in the catalog), which is GlyNAC, a combination tested in people and
  listed separately in the catalog as entry 073. The model recovers it from the two single
  agents and the graph alone. Next are cysteine or glycine donors paired with each other
  (collagen peptides, SAMe, MSM, betaine), creatine paired with a muscle-protein-synthesis
  input (vitamin D, arginine, protein adequacy, HMB), and MCT paired with 5-ALA.
* **123 pairs are exposure rescues**, where one agent raises the other's systemic exposure
  through first-pass metabolism or dietary fat. These need the most care: the same
  mechanism that rescues curcumin raises the exposure of anything else that is a substrate
  of the same route, including prescription drugs.
* **58 pairs are frankly redundant.** The most negative are two ways of saying the same
  thing: keeping the dog lean with avoiding overweight, fish oil with algal oil, two
  prebiotic fibres.
* **16 pairs are microbial conflicts**, mostly berberine or an antimicrobial botanical
  given with a probiotic or with a substrate whose converter it suppresses.

### How confident any of this is

The 394 pairs at the extremes of the point-estimate ranking, plus a random sample, were
re-scored with 400 structural draws. The result is the most useful thing the model
produced:

* **No pair reaches a 70% probability of being synergistic.** The highest is
  N-acetylcysteine with glycine at 0.69, then cysteine donors with glycine donors in the
  0.55 to 0.63 range. Once you sample whether each edge exists at all, rather than
  jittering weights that are always present, synergy claims stop being confident.
* **The confident calls are the redundancies.** 206 of the 394 sit below a 10% probability
  of synergy. Predicting that a combination will disappoint is far better supported here
  than predicting that one will deliver, which is worth knowing before buying a second
  antioxidant.
* Point estimates and draw medians differ in size, because dropping low-confidence edges
  shrinks every effect. They agree on sign for the gated and the redundant pairs. The
  detailed set is selected by point estimate, so its ordering by draw median is not a clean
  top of the list.

## Validation, and what it fails to show

**Combination recovery.** The catalog contains 18 pairs whose two components are themselves
scorable entries, drawn from blends and tested combinations. If co-formulation tracked
mechanistic complementarity, those pairs would rank above the rest. They do not: AUC 0.334
against a degree-preserving null of 0.411 with a 95% interval of 0.326 to 0.492. The
permutation null rewires the co-formulation graph while preserving how many combinations
each agent appears in, so a popular ingredient cannot inflate the result.

The honest reading is that co-formulated pairs are, by this model, slightly *more*
redundant than chance, sitting at the bottom edge of the null interval. That is what you
would expect if blends are assembled by stacking agents with the same story: four
antioxidants in one capsule. It is weak evidence either way, because the test has 18
positives, and because co-formulation is a marketing decision as much as a biological one.
It is not evidence that the model is right.

**Ablation.** Removing the substrate gates moves recovery AUC to 0.276 and removing the
microbial layer to 0.331, so the ranking at the top depends almost entirely on the gates.
Anyone who disbelieves the five gated nodes should disbelieve the top of the list.

**Direction checks.** The model reproduces the sign of every combination in the catalog
whose direction is known from outside it: GlyNAC supra-additive, two omega-3 sources
redundant, two weight-management entries redundant, rapamycin with metformin close to
additive, which is the ITP result it was calibrated against and so is not independent.

## Limitations worth stating plainly

* The benefit score is dimensionless. It does not convert to days of life or to a pain
  score, and a ratio of +0.7 does not mean a 70% larger effect in a dog.
* Pairs only. Owners give five things at once, and a saturating network does not reduce to
  pairwise terms. The machinery supports triples; the combinatorics and the curation do not
  yet.
* The annotations are curated by hand from the catalog's evidence files. 136 of 161 entries
  are curated and 25 fall back to keyword matching on mechanism text, which is weak and
  flagged as such in the output.
* Dog-specific pharmacokinetics are mostly unmeasured, and the dog microbiome is not the
  mouse or human microbiome. Taxon-level edges are carried over, and the knowledge file
  records where.
* Four agents were grounded against ChEMBL mechanism records. The rest are nutrients,
  botanicals and blends with no structured mechanism-of-action record anywhere, which is
  itself the reason this had to be built by curation.

## Running it

```bash
python tools/build_mechanism_graph.py          # regenerate the graph
python tools/build_agent_annotations.py        # regenerate the annotations, with pruning
python tools/run_synergy_scan.py \
    --catalog /path/to/supplement-evidence \
    --out /path/to/output --draws 400
```

The scan writes `pair_predictions.csv` (every pair, point estimates),
`pair_predictions_uncertainty.csv` (the extremes and a random sample, with intervals) and
`synergy_report.json` (calibration, validation, interaction-type counts, and every agent
whose regimen under-covers one of its own targets).

## From pairs to whole regimens

A pair ranking does not answer the question an owner has, which is what the dog should be
on. A regimen is not the sum of its pairs: saturation is shared across every agent that
touches a node, so the third agent on a node is worth less than the second, and a substrate
gate can take an input from a third agent that neither of the first two supplied. Both
effects only appear when the whole set is driven at once.

`rejuvenatekit.synergy.stack` lifts the same three
layers to a set of any size. Three choices in it are worth stating, because each could
reasonably have gone the other way:

* **Rescues do not stack.** An agent takes the largest first-pass rescue any one partner
  offers it, not the product of them. Two inhibitors of the same route do not raise a
  partner's exposure twice, and the knowledge base cannot say what two different routes do
  together.
* **A gate opens only when the stack covers every parent.** A parent nobody supplies keeps
  the gate shut, and the alignment applied to an open gate is the worst pairwise temporal
  overlap among the contributing agents: a gate is only as co-engaged as its least
  overlapping pair.
* **A repeated agent is collapsed.** A regimen is a set, so listing an agent twice is one
  agent and not a double dose; dose response is a separate question the graph does not
  answer.

Searched six deep over the catalog with `tools/run_stack_search.py`, the result is blunt:

* **No regimen at any depth is predicted above the sum of its parts.** The best six-agent
  regimen departs from additivity by -58 on a scale where keeping the dog lean is 100.
  Saturation dominates everything the gates recover.
* **80 of 116 usable entries have no predicted effect at all**, because their curated
  annotations have no path to lifespan, cognition, joint pain or muscle mass. That is a
  statement about the graph rather than about the molecule, and it is also what happens
  when nobody has established a mechanism.
* **The marginal of each supplement on top of a lean, adequately fed dog** is the number
  worth quoting to an owner, and it reorders the catalog: green-lipped mussel +20, CBD +15,
  Boswellia +10, against fish oil +2.9, SAMe +1.1 and MCT +0.9. The model promotes the pain
  agents, which drive a heavily weighted outcome through partly separate routes, and demotes
  the marine oils, which are three ways of loading one node.
* **Breadth of annotation is not evidence.** Multi-ingredient senior blends score well
  because they are annotated against many nodes at once, and the unconstrained search picks
  two of them. Any regimen the search proposes has to be read against the catalog grades,
  which is what `StackSearch.evidence_floor` is for.

## Harm, and why it cannot be left to an exclusion list

The benefit side of this model drops entries the catalog grades N or calls avoid, and then
says nothing more about harm. That is not enough to recommend a regimen, for a reason that
is structural rather than cautious:

**Benefit saturates and harm does not.** Two agents pushing one node share a saturating
response, which is why every regimen above comes out sub-additive. Two agents loading one
organ share nothing: a liver clearing two substrates, each raising its own enzymes, is
doing both jobs. The same stacking that buys less and less benefit keeps adding hazard at
full rate, so a model scored on benefit alone will always over-recommend depth.

`rejuvenatekit.synergy.risk` reads the safety and interaction text of each evidence file
into hazard channels (fatal, hepatic, renal, marrow, bleeding, cardiac, metabolic, neuro,
endocrine, immune, pancreatic, contamination, gastrointestinal), with a severity per
channel and sentence-level negation handling, since safety writing is mostly denials:
"no toxic dose was found" must not read as a hazard. Harm then adds across the regimen per
channel, plus two couplings that only exist in a combination: a first-pass rescue scaling
the hazard of an agent whose margin is not already wide, and two agents named against the
same drug class.

### A hazard is a property of a dose

Counting every documented hazard at full weight is what a safety section looks like, not
what an agent does at the dose it is given. So each hazard sentence is classified by what
it is conditional on, and the shares differ by kind: unconditional 1.0, co-medication 0.3,
comorbidity 0.25, laboratory model or another species 0.2. A dose-conditional hazard is
scaled instead by the agent's own safety margin, parsed from the dose and toxicity fields:
the lowest harmful dose over the highest recommended dose, in matching units, which is
computable for 107 of the 160 entries. The factor is 1 at a margin of three, falls towards
a quarter as the margin widens, and rises towards three as it closes on one.

Fish oil forced this and alpha-lipoic acid bounds it. Every hazard in fish oil's text is
conditional, on a very high diet, on aspirin, on pre-existing pancreatitis, or on an
induced-infarction model whose next sentence reports the opposite in Boxers, and its lowest
harmful dose is nine times the highest recommended one. Alpha-lipoic acid's hazards are
dose-conditional too, and its margin is about one. An entry the catalog says never to give
has no recommended dose, so no margin is taken and its hazards count in full.

### Calibrating the harm weight against the catalog's own verdicts

The weight on harm is set to the smallest value at which every entry the catalog grades N
or calls avoid scores non-positive once harm is subtracted. Those 24 entries are the only
harm labels available and the layer was not built from them. The weight that satisfies it
is 0.02, and at that weight the layer also condemns 15 entries the catalog does not,
including MCT, L-carnitine, N-acetylcysteine and metformin; before doses were counted it
condemned 21, fish oil among them. Those false positives are reported rather than tuned
away, and they have a cause worth stating: most supplements in this catalog have so little
predicted benefit that any documented hazard flips them negative.
Ranking entries by hazard alone separates the condemned set with an AUC of 0.64, which is
above chance and not by much.

### What harm changes

* **The ordering of the supplements survives, but the margins do not.** Green-lipped mussel
  keeps +17.5 net against +20.1 gross, on a wide margin and no harmful dose found. CBD
  keeps +8.0 against +15.3, deservedly: neurological signs at 5 mg/kg against a 2 to
  2.5 mg/kg twice-daily dose is the narrowest margin among the pain agents. MCT and
  L-carnitine stay negative, a documented organ hazard against almost no predicted benefit.
* **Depth is punished twice.** The six-agent regimen keeps a net 181 against 100 for
  keeping the dog lean, from a gross 200, with harm of 19 against the 6 the single
  intervention carries.
* **Silence still reads as safety.** An agent nobody has studied has no documented hazards
  and no margin, so it scores zero harm; two marketing-only blends place fourth and fifth
  on the net marginals for that reason alone.
* **The layer cannot tell a hazard of an intervention from a hazard of doing it wrong.**
  Keeping a dog lean picks up fatal, marrow and renal channels because its safety text
  discusses what over-restriction does. It still nets highest by a wide margin, but the
  reading is naive and anyone using these numbers should know it.

## Zero is not the same as nothing

The first regimen scan reported that 80 of 116 usable entries had no predicted effect at
all. That number was an artefact of how the scan summarised its draws, and it is retracted.

Each structural draw keeps an edge with probability equal to its confidence. An agent whose
only route to an outcome node runs through a chain of uncertain edges is therefore
disconnected in most draws, and the median over draws of such a path is exactly zero
whenever the product of the confidences along it falls below 0.5. Lion's mane is the clean
example: median benefit 0.0000, mean benefit +0.0134, probability of a positive effect
0.19. The agent is annotated, its targets reach COGNITION, and the model's actual claim is
"probably acts, through a path we are not confident in". Reported at the median, that claim
became "does nothing".

The scan now ranks on the expected value over draws, which is linear and keeps the
information the median throws away, and carries `probability_positive` beside it so that an
expected value assembled out of a minority of draws cannot read as a sure thing. Medians are
still reported; they are no longer what anything is ranked by.

A second confusion was folded into the same number. An entry can score zero because it was
never annotated, or because it was annotated onto nodes with no path to an outcome. Only six
nodes in the graph are in the second class (ABCB1_PGP, CYP3A_CANINE, GI_LIPID_ABSORPTION,
IL6, SULT, UGT_GLUCURONIDATION), and the report now separates `agents_never_annotated` from
`agents_annotated_without_a_path_to_an_outcome` rather than calling both of them inert.

## Annotation depth is a property of the curator, not of the agent

A model that reads mechanism out of a curated file will rank an agent by how carefully
somebody wrote its annotation. The mushroom entry made that visible: it carried two gut
nodes at confidence 0.3 and nothing else, so beta-glucan, triterpene and ergothioneine
mechanisms were absent from the model, not absent from the mushroom. A product check found
that the entry's own name was wrong as well. ThorneVet Mushroom Medley is 100 mg each of
five hot-water fruiting-body extracts per 1.5 cc scoop (chaga, *Cordyceps sinensis*,
maitake, reishi, turkey tail), over 20% beta-glucan, dosed one scoop per 25 lb; it contains
no lion's mane and no *Phellinus*.

`knowledge/annotation_evidence.json` holds a per-agent literature pass that corrects this,
merged on top of the curated annotations by `load_researched_targets`. Each target carries
the sentence that justifies it, the highest evidence level behind it (dog, mammal in vivo,
human, cell only) and the PubMed ids read. Where the two sources disagree on the sign of an
action, the better-supported link stands and the record keeps a note saying they disagreed.
Confidences are set against the label dose, which is why the mushroom targets sit at
0.15–0.25: the mouse studies behind them used 10 to 100 times the dose per kilogram that a
scoop delivers.

Two edges were added to the graph from that pass (MITOPHAGY → MUSCLE_MASS, EIF5A_HYPUSINATION
→ COGNITION). Nine other proposed edges were already present, which is the useful negative
result: the graph was not the bottleneck, the annotations were.

## A prescription is a fact about a vet

Prescription and trial-only entries used to be dropped from the search pool on the grounds
that an owner cannot assemble a regimen that needs a prescription. That is true and it is
not a statement about mechanism, and it had the effect of hiding the two agents with
replicated mammalian lifespan results behind a policy label. Rapamycin's expected net score
is above every over-the-counter supplement in the catalog, at probability 0.82 of being
positive. The scan now scores prescription agents in the pool, flags them in every output,
and reports the best over-the-counter regimen separately so that both questions are answered
instead of one of them being assumed away.

## Harm, rebuilt as a margin of exposure

The hazard layer described above reads each entry's safety prose, counts hazard phrases
into channels and multiplies the total by a weight fitted to the catalog's own avoid
verdicts. It ranks agents by how long and how carefully their safety section was written.
The mushroom blend made that undeniable: 63% of its hazard came from one sentence, *"reishi
powder has rare human liver failure reports"* — human, rare, powder rather than the
hot-water extract the product sells, and no dose attached — and its verdict flipped sign
when the fitted weight moved inside the range its own calibration leaves open.

`rejuvenatekit.synergy.toxicity` replaces it with the quantity toxicology uses. For each
agent and organ with a measured threshold,

    MOE = (threshold / uncertainty factor) / dose actually given

both in mg per kg of body weight per day, and the probability of harm at that organ is a
logistic function of log MOE, one half at a margin of ten. The uncertainty factors are
conventional and unfitted: 3× for rodent data, 2× for human, 10× for in vitro, and 3× for
reading a threshold off a dose that already produced an effect. The fitted harm weight is
gone, because a margin of exposure is already dimensionless.

Four consequences, all of them corrections:

- **Silence is reportable.** An agent with no measured threshold scores nothing, not zero.
  99 of 133 scored entries are in that state.
- **A lethal dose is not a chronic threshold.** LD50 figures are kept and never turned into
  a probability. SAMe, whose only datum is a rat LD50 of 4,650 mg/kg, had come out at a 96%
  chance of harm under a naive extrapolation.
- **A threshold for another preparation is not a threshold.** Fish oil's figure is for DHA
  ethyl ester, the mushroom blend's for reishi powder and cordyceps mycelium, lion's mane's
  for a different extract. Those entries are marked `preparation_mismatch` and not scored.
- **Organs have one reserve.** Across a regimen, risk at an organ is the complement of every
  agent sparing it, `1 - prod(1 - h)`, rather than a hand-set rule about whether harm adds.

What it finds: CBD carries a 0.96 chance of harm at a margin of **0.7**, because the dog
LOAEL is 4 mg/kg/day and the label dose is 2–10; rapamycin 0.52 at a margin of 9.3, which
is why its dosing is weekly; nicotinamide riboside 0.13 at a margin of 50, having been the
second most hazardous entry in the catalog under the text layer.

## Lifespan in percent

`rejuvenatekit.synergy.lifespan` ties the LIFESPAN node's arbitrary unit to the only
randomised lifespan result in dogs, the Purina lifelong Labrador restriction study: median
13.0 years against 11.2, a gain of 16.1%. One scalar, one anchor.

Percent is the unit because breeds are: a gain in years is a statement about a breed as
much as about an intervention, and a proportional gain multiplied by a breed's own median
gives the years back. The scale is linear while the network saturates, so an agent scoring
far above the anchor is flagged as an extrapolation, and the ordering between agents is far
better determined than the absolute percentages.

Computed on the catalog: keeping the dog lean +16.1% (P 0.99), avoiding overweight +13.9%,
limiting phosphorus in kidney disease +10.1%, rapamycin +9.4% (10th–90th percentile 0 to
+20.3, P 0.88), spermidine +5.0%, metformin +4.8%, and nothing else above +2.6%. Fish oil
scores +0.01% and green-lipped mussel +0.01%, which is the right answer rather than a
disappointing one: those agents act on joint pain, which is a different outcome node.

Stacking, computed on the same scale: lean plus rapamycin is 16.1 and 10.2 apart but 22.9
together, a loss of 3.4 points with a 0.04 chance of beating additive; rapamycin plus
spermidine loses 1.2, both acting through autophagy. The one external comparison is the ITP
rapamycin-plus-metformin result, −12 days on a 99.5-day gain, about −12%, against the
model's −7.5%; that pair is also what the saturation gain is fitted to, so it is a
consistency check and not a validation.

## Modelling the gaps instead of reporting them

Two kinds of "unknown" were still being printed: an agent whose mechanism nobody has
published, and an agent whose toxicity nobody has measured. Both are statements about the
literature, and both are things a model can estimate, which is what toxicology and
pharmacology already do when the measurement does not exist.
`rejuvenatekit.synergy.inference` does them.

**Mechanism, by marginalising over hypotheses.** A short list of candidate mechanisms is
written out as full annotations with priors, each scored in its own world, and the draws are
mixed under those priors. The spread between hypotheses then enters the interval alongside
the graph's own structural uncertainty. For an unannotated entry the candidates are built
automatically from the annotated entries of the same catalog category, at half their
confidence, plus a null hypothesis at 0.25: that an entry nobody has worked out probably
does one of the things its neighbours do, or nothing.

LOY-002 is the curated case, in `knowledge/mechanism_hypotheses.json`. Its ingredient is
undisclosed, so five candidates carry it: an insulin-lowering metabolic drug (prior 0.30,
scoring +4.7%), an IGF-1 axis suppressor (0.25, +3.5%), a glucose-handling agent of the
incretin or SGLT2 class (0.15, +2.4%), the hypothesis that the unpublished effectiveness
data reflect a real lifespan effect, carried as a direct lifespan edge at confidence 0.35
(0.20, +4.9%), and no transferable mechanism (0.10, 0%). The mixture is **+3.4%, 10th–90th
percentile 0 to +12.8, P 0.56**.

That last hypothesis is how outcome evidence enters a mechanism model at all. A direct
lifespan edge is the only channel, and its confidence is where the quality of the evidence
is stated: 0.85 for the published Labrador restriction trial, 0.4 for rapamycin's replicated
mouse lifespan extension, 0.35 for a trial whose data are not public.

**What the LOY-002 trace exposes.** Fixing its mechanism at certainty gives +1.2% for
complete insulin-axis suppression and +1.3% for complete IGF-1 suppression; adding mTORC1
reaches +6.0%. Leanness scores +16% chiefly through its own directly measured lifespan edge
at confidence 0.85. So the graph's indirect route from the insulin and IGF-1 axis to
lifespan is worth single digits at any confidence, and no agent without a measured lifespan
result can score like caloric restriction however good its mechanism. That is a property of
the edge confidences along that chain, and it is the most load-bearing unvalidated part of
the model.

**Toxicity, by read-across.** An agent with a dose but no threshold gets one predicted from
the measured entries of its own category: the geometric mean of their adjusted thresholds,
with the geometric standard deviation setting the confidence, and a factor of 3 charged for
the read-across itself, registered in `SPECIES_FACTORS` so it applies wherever a margin is
formed. Fewer than three measured neighbours means no prediction: a prediction from one
analogue is an analogy. Doses missing from the toxicity record are parsed from the catalog's
own dose text, and only where that text already states a dose per kilogram of body weight.

Coverage after both steps: 34 entries with a measured risk and 24 with a predicted one, out
of 133; 42 doses recovered from the catalog text; 13 entries scored through a modelled
mechanism. The 75 that still have no risk number lack either a dose per kilogram or a
category with enough measured neighbours, and they are reported as that rather than as safe.

## Lifespan from mechanism, not from a trial edge

The first percent scale was anchored on one intervention and left a hole in the middle of
the model. Caloric restriction carried a direct annotation on the LIFESPAN node, taken from
the Purina Labrador trial, and it scored +16%. An agent with no such annotation had to reach
LIFESPAN along a chain of mechanism edges whose confidences multiply and whose saturation
attenuates, so it arrived in single digits whatever it did. Driving the insulin axis to
complete suppression was worth +1.2%. That is not a finding about insulin. It is an artefact
of writing measured outcomes into the graph as if they were mechanisms, and it means the
model's ranking was mostly a ranking of which agents happen to have a finished lifespan
trial. The whole point of the model is the agents that do not.

So every direct lifespan annotation is now stripped before scoring
(`strip_direct_lifespan_edges`). Nothing reaches LIFESPAN except through mechanism. The
scale is then fitted, by weighted least squares through the origin, against every
intervention with a measured median-lifespan outcome (`LifespanScale.fit_to_outcomes`,
anchors in `knowledge/lifespan_anchors.json`). Through the origin because a zero-mechanism
agent must predict a zero effect; weighted because a dog trial should count for more than a
mouse one, and a lumped class for less than a single compound.

Seven anchors, four of them nulls, give a slope of 107.3 percent per model unit, R² 0.916:

| Anchor | Measured | Predicted | Residual |
| --- | --- | --- | --- |
| Caloric restriction (dog) | +16.1% | +15.6% | −0.52 |
| Rapamycin (mouse, pooled) | +14.0% | +14.1% | +0.09 |
| Metformin / acarbose / SGLT2 class | +10.0% | +8.0% | −2.01 |
| Nicotinamide riboside | 0% | +0.5% | +0.50 |
| Fisetin | 0% | +2.5% | +2.52 |
| Alpha-ketoglutarate | 0% | +3.0% | +2.99 |
| Resveratrol | 0% | +2.7% | +2.71 |

The nulls are the useful half. Three of them are predicted as small positives, which is the
model's error rather than a claim, and the root-mean-square residual of 1.97 percentage
points is therefore the resolution of this instrument. Nothing within about two points of
zero should be read as an effect at all: 85 of the 133 scored entries fall inside that band.
The headline consequence of the change is that rapamycin now lands at +14.1% against
leanness's +15.6%, where before it was capped at +9.4% — not because rapamycin's evidence
improved, but because the two are now scored the same way.

### Doses that were never written per kilogram

A margin of exposure needs a dose in mg per kg of body weight per day, and the catalog
writes doses three ways: per kilogram, per animal, and as a share of the diet. Only the
first divides straight into a threshold. `derive_dose_per_kg` converts the other two against
a 20 kg reference dog eating 20 g of food per kg of body weight a day, and records the
conversion in the basis, because the reference dog is an assumption: a 5 kg terrier on the
same tablet takes four times the figure. Doses in international units are refused rather
than guessed at, since IU measures activity and not mass. That took doses from 42 to 60
entries and measured or predicted risk from 34 to 68 of 133.

### Read-across predicts a margin, not a threshold

Predicting a missing threshold from the measured thresholds of the same category produced
nonsense for bulk nutrients: collagen peptides, dosed in grams per kilogram, inherited a
potent neighbour's threshold and came out at a margin of 0.012, which is arithmetic and not
toxicology. A threshold is a property of a substance's potency and does not transfer. A
margin does: it says how far below its own threshold a product of this kind is usually
dosed, and it is dimensionless. `predict_margin` takes the geometric mean of the
neighbours' margins, with the geometric standard deviation as the spread, requires at least
three measured neighbours, and charges the read-across factor on top.

## Where synergy can come from, and whether it is there

The combination question deserves to be asked of the model directly: of every pair that can
be built from the entries worth taking seriously, which are worth more together than apart?
`tools/run_lifespan_synergy.py` scores all 435 pairs of the top 30 entries on the lifespan
percentage scale, three times each — the two agents alone and the two together, 300
structural draws apiece — and reports the departure from the sum with the share of draws in
which the pair beats it.

The answer is that almost nothing is. Two pairs in 435 beat their own sum in more than half
the draws, and the best of them, rapamycin with berberine, does so by 0.2 of a percentage
point. 198 of the 435 are additive to within a tenth of a point. The largest departure in
the whole sweep is +0.30 points against a resolution of 2.2.

### Why, structurally

This is not a shortage of data, it is the shape of the response. Each node settles at
`s = tanh(gain·(u + W s))`, and tanh is concave for positive argument, so two inputs
arriving at the same node always sum to less than the sum of their separate effects. A
linear feedback loop does not change that: a loop of gain `g` multiplies the whole response
by about `1/(1−g)`, and multiplying both agents and their sum by the same factor leaves
their ratio alone. Supra-additivity needs convexity somewhere, and this model has exactly
three places it can come from:

1. **A substrate gate**, where a node's response is limited by the smaller of two inputs.
   This is the only convex element in the graph, and it works: two agents each supplying one
   parent of the glutathione gate beat their sum at that node in every draw where both act,
   and N-acetylcysteine plus glycine come out +81% over the sum at the glutathione pool
   (P 0.88).
2. **Relief of a negative influence**, where one agent removes a brake that was holding the
   other's node down, raising its effective slope.
3. **Exposure**, where one agent raises another's absorption or slows its clearance. That is
   the pharmacokinetic and microbiome layer, not the graph.

Six feedback loops were added to the graph to test the second route: mTORC1 braking insulin
signalling through S6K1, the SASP driving paracrine senescence, NF-kB inducing CD38 which
drains NAD, the SIRT1–NAMPT salvage loop, and mitochondrial ROS activating NF-kB. Measured
loop gains run from 0.15 to 0.60. The sweep was then run against the graph as it stood
before: **1 pair in 435 beat additive before the loops, and 2 after**, with the largest
departure moving from +0.32 to +0.30 points. The loops are real biology and they belong in
the graph, but they did not create synergy, and the reason is the one above.

### What that leaves

The useful output of the sweep is therefore not a synergy league table but its opposite: the
pairs to avoid stacking, and the honest observation that the glutathione gate — the one
place this model finds genuine supra-additivity — raises lifespan by about four tenths of a
point, because it acts on redox and not on the nutrient-sensing axis that the lifespan node
is mostly reached through.

### Sampling has to be order-independent

The departures involved are a few tenths of a point, so the model may not move them by
accident. Agent-level randomness (half-lives, which annotations a draw keeps) was being
taken from the model's single random stream as agents were first scored, which made an
agent's draws depend on how many agents had been scored before it: the same pair, swept in a
different order, gave a different departure. Each agent now seeds its own generator from its
id, so a pair scores the same whatever was scored before it, and a test holds that.

This was not a small correction. Before the fix the sweep showed departures of up to +0.96
points and a plausible-looking list of synergistic pairs; after it the largest departure in
the catalog is +0.30. Most of the synergy the model appeared to find was the order the
agents happened to be scored in.

## Does the null survive a different model?

"Combinations are not worth more than their parts" is a claim about dogs only if it is not a
claim about tanh. The concave response, the single lifespan node and harm that ignores what
else is in the bowl all push towards sub-additivity, so each was replaced by its opposite
and the sweep re-run. `tools/run_synergy_sensitivity.py` does this over the 190 pairs of the
top 20 entries.

| Structure | Pairs beating additive | Largest departure | Median departure |
| --- | --- | --- | --- |
| Concave tanh, as calibrated | 1 of 190 | +0.34 | −0.19 |
| Hill response, cooperativity 2, same gain | 21 of 190 | +15.0 | +2.27 |
| Hill response, recalibrated to the ITP result | 13 of 190 | +1.49 | +0.40 |
| Lifespan as competing hallmark hazards | 105 of 190 | +0.30 | 0.00 |
| Net of harm, one agent relieving another | 6 of 190 | +0.34 | −0.19 |

The second row is the honest hit: with a cooperative node response, two sub-threshold agents
can be worth far more than their sum, and the model produces exactly that. The null as first
stated did rest on the response shape.

It does not survive as a *mechanism* claim, but it does survive as a *decision*. The third
row is why. A model is only comparable to another once both are calibrated against the same
measurement, and there is one measured combination outcome available: the ITP found
rapamycin plus metformin 12 days short of additive on a 99.5-day gain. The Hill model
reproduces that at a gain of 0.683, and at that gain the catalog's best pair beats its own
sum by 1.5 percentage points, with a median departure of 0.4 — inside the 2.2-point
resolution the same model has against known lifespan outcomes. So the two structures
disagree about the sign of the typical interaction and agree that no pair in this catalog is
worth choosing *for its combination effect*.

The competing-hazards readout behaves exactly as the algebra says it should: cutting two
independent causes of death compounds, so a majority of pairs turn supra-additive, and the
amounts are tiny because the hallmarks these agents touch overlap heavily. Harm cancellation
reaches six pairs, all of them an antioxidant relieving an oxidative organ hazard, and
relief is capped so that a hazard can be softened but never argued away.

What would settle it is data this model does not have: a measured dose-response curve for
one of these agents at a canine outcome. Cooperativity is a statement about the shape of
that curve, and nothing in the catalog measures one.

## Cooperativity per node, from biochemistry

A single global response shape was the wrong knob. Cooperativity is a property of each
node's own chemistry: AMPK's response to adenylate is cooperative and measured, a
metabolite pool's is not. `knowledge/node_response.json` therefore carries a Hill exponent
per node, and `MechanismNetwork.hill_exponents` reads it. Nine nodes have evidence; the
other 68 default to 1, which is hyperbolic, concave, and cannot manufacture synergy.

| Node | Hill | Basis |
| --- | --- | --- |
| AMPK | 2.5 | Measured: a 6-fold rise in activating nucleotide moves the kinase from 10% to 90% of maximal, from multistep and zero-order ultrasensitivity (PMID 10051444) |
| MTORC1 | 2.0 | Kinetic model fitted to stimulated cells shows an ultrasensitive response through regulator neutralisation and seesaw control (PMID 28069808) |
| NRF2 | 2.0 | Amplification across sequestration, trafficking and promoter binding; low-dose ARE reporter data fit a switch (PMID 35792437, 28515676) |
| SENESCENT_BURDEN, CDKN2A_P16 | 2.0 | Entry into senescence runs through the bistable Rb–E2F switch (PMID 28954237) |
| AUTOPHAGY | 2.0 | Induction modelled as a bistable switch (PMID 23223525) |
| NFKB | 1.8 | Thresholded output from Myddosome clustering alongside a proportional one (PMID 37602973) |
| INSULIN_SIGNALING, SASP | 1.5 | Inherited from an ultrasensitive step immediately upstream, damped |

ChEMBL was checked first and does not carry Hill slopes: its activity records are IC50, Ki,
Kd and EC50, which fix a half point and say nothing about the exponent. Potency data can
place a node's half point against predicted exposure; it cannot supply cooperativity.

### What the evidence-based shapes do to the answer

Re-calibrating against the ITP rapamycin-plus-metformin departure gives a gain of 0.432,
with one important caveat: under a cooperative response the departure is **not monotone in
the gain**, so one measured combination no longer identifies the parameter. Gains near 0.20,
0.43, 0.70 and 1.2 all reproduce roughly the measured −12%. The sweep below uses 0.432.

Over the 276 pairs of the top 24 entries: **3 beat their own sum in more than half the
draws**, against 1 under the concave model. They are rapamycin with berberine (+1.12 points,
P 0.69), rapamycin with the metformin class (+1.07, P 0.53) and berberine with the metformin
class (+0.53, P 0.64). The median pair is *more* redundant than before, at −1.02. Every
surviving combination converges on AMPK and mTORC1 — the two nodes carrying measured
cooperativity — which is the mechanism working as designed: two agents each below the
threshold of a switch are worth more together than apart.

### Which model to believe

The two structures can be compared on something neither was fitted to: how well each
reproduces the seven measured lifespan outcomes. The concave model's residuals have a root
mean square of 2.20 percentage points. The per-node cooperative model's are worse, at 2.68,
with its metformin-class anchor off by 4.2 points and fisetin by 4.1. So the cooperative
model is the less supported of the two on the only outcome data available, and its own best
combination gain, 1.1 points, sits inside its own enlarged error bar.

That is the honest state of it: three combinations survive a model built to favour
combinations, all of them on the same axis, and none of them by more than the model's own
error.

## Every pair, with nothing filtered out first

The sweeps above paired the top 20 to 30 entries by single-agent score. That is the wrong
experiment for the question, in two ways. A pair's joint score is dominated by its members,
so whatever scores best alone appears in most of the top pairs by construction — which is
why every earlier result had rapamycin in it. And a cooperative response produces synergy
precisely where two agents are each *below* a threshold on their own, so ranking by
single-agent effect discards the cases the model was built to find.

`tools/run_full_synergy_sweep.py` pairs everything with everything: all 12,880 pairs of all
161 entries, ranked by departure from additivity rather than by joint score. It is
affordable because `StackScorer.states_many` relaxes a whole batch of regimens in one
batched matrix multiply — 23 ms a pair against roughly a second — and a test holds that
batching changes no number.

| | Saturating response | Cooperative response |
| --- | --- | --- |
| Pairs scored | 12,880 | 12,880 |
| Beat their own sum in over half the draws | 8 | 7 |
| Largest departure | +0.65 | +2.46 |
| Median departure | 0.00 | −0.02 |
| Top 50 by departure *without* rapamycin | 46 | 42 |
| Pairs of two weak agents (both under +3%) | 9,180 | 7,140 |
| …of those, beating additive | 2 | 1 |

So the rapamycin pattern was an artefact of the pre-filter, and it is gone: most of the top
of the full sweep does not involve rapamycin. The null is not: out of 12,880 pairs, seven or
eight clear the bar, and they are the same family either way — berberine, the metformin
class, quercetin and rapamycin, which all act on AMPK and mTORC1, plus N-acetylcysteine with
glycine, which is the glutathione gate turning up unprompted.

The pairs of two individually weak agents, the case the cooperative model exists to find,
produce one hit in seven thousand.

### A positive departure is not a benefit

Ranking by departure alone puts vitamin D3 with high-dose vitamin D at the top: two entries
that shorten predicted lifespan, whose harm saturates when given together, so the pair is
less bad than the sum of its parts. The report therefore carries a second list that requires
the combination to gain something, to be built of entries that are not themselves predicted
to shorten life, and to exclude anything the catalog grades as failed or toxic or calls
avoid. That exclusion is not hypothetical: the model likes alpha-lipoic acid as an AMPK
activator, and the catalog has it as "8 Avoid", with deaths in dogs near 100 mg/kg.

## A threshold measured by injection is not a threshold for a swallowed dose

Curcumin came out of the harm model at a 94% chance of red-cell damage, which was wrong,
and the reason generalises. Its only dog figure is haemolysis after a **short intravenous
infusion of liposomal curcumin at 20 mg/kg**, and the model divided that by the swallowed
dose of 6.6 mg/kg as if the two were the same quantity. They are not: an injected dose
reaches the blood whole, a swallowed one reaches it multiplied by the oral fraction, and
for curcumin that fraction is under 1% ([Bangphumi et al. 2016](https://doi.org/10.1007/s13318-015-0308-z),
PMID 26563392, from PubMed). The same error was running under berberine, whose famous
5 mg/kg QTc figure is also intravenous, against an oral fraction of 0.26% in rats
([Mori et al. 2023](https://doi.org/10.1248/bpb.b23-00444), PMID 37914368, from PubMed).

Each endpoint now carries its route. A parenteral threshold is restated as the swallowed
dose that would reach the same blood level, `value / F`, and crossing the route costs one
more uncertainty factor of three, because the oral fraction is itself a measured number
with a spread and is usually measured in another species. Without a measured oral fraction
the bridge cannot be built and the endpoint scores nothing, which is what happens to
5-ALA; read-across may then fill the gap from the agent's category.

What that moves: curcumin from 0.94 at a margin of 1.0 to **0.18 at a margin of 34**, and
berberine from 0.99 at a margin of 0.03 to **0.73 at a margin of 4.3**. The claim that
berberine's label dose sits ten times over a dose that caused lesions in dogs was a route
error and is withdrawn; the dose is still inside the usual tenfold allowance, which is the
weaker statement the data supports.

## Organs are not interchangeable

The reported risk was the probability of harm at the worst organ, which treats a reversible
gut effect and an arrhythmia as the same event. `ORGAN_SEVERITY` already held a weight for
each of eighteen organs and only the regimen-level sum used it. The headline number is now
**expected harm, probability times severity**, the limiting organ is the one with the
highest expected harm rather than the highest probability, and both numbers are written to
`agent_lifespan_risk.csv` so the split is visible.

It changes the order. Rapamycin's limiting organ is the gut lining, reversible and paced by
the weekly schedule (severity 0.3), so its 0.52 probability is 0.15 of expected harm.
Berberine's is cardiac repolarisation (0.9), so its 0.73 is 0.66, and it is the riskiest
single agent in the catalog that anybody would actually give. CBD's general toxicity at
0.96 becomes 0.48.

## One dog, not an average dog

A catalog percentage is written for a dog that starts a full adult course and dies of what
the average dog dies of. `rejuvenatekit.synergy.individual` turns six facts about a real
animal into its own numbers, and `tools/run_individual_profile.py` writes them out.

**Age at start** goes through a mortality curve. Survival is Gompertz, and the shape
constant is fitted to the shape of a control survival curve — the ratio of the age at 90%
mortality to the median — rather than assumed; carried to dogs it puts the mortality
doubling time of a 14-year breed at 2.9 years, which is close to the figure usually quoted
and so is a check rather than an input. An intervention can act two ways that are easy to
confuse. It can **slow the rate**, so the hazard climbs more gently from the day it starts,
or **cut the level**, multiplying the hazard from that day. Rate slowing pays less the
later it starts; a level cut pays almost the same at any age.

The late-start mouse trials are the only data that separate them and they barely do.
Rapamycin from 9 months gained 10% in males and 18% in females
([PMID 20974732](https://doi.org/10.1093/gerona/glq178)); from 600 days it gained 9% and
14% at 90% mortality ([PMID 19587680](https://doi.org/10.1038/nature08221)). Fitted to the
early result, pure rate slowing predicts 7.0% and 12.5% late, a pure level cut 7.3% and
13.2%. The sum of squares moves from 6.3 to 3.5 across the whole mixture, which is not a
discrimination. So the model reports a **band** between the two structures. For a 12-year-old
dog of a 14-year breed, rapamycin is worth **5 to 16 months**, or 6 to 20% of the remaining
life; at the reference start age the two structures agree to within 5%.

**Breed** enters as the mix of causes of death. Each mechanism node is mapped to the causes
it bears on, which gives the share of mortality an agent addresses; that share is computed
for this dog's size class and for the reference class, and the ratio scales the percentage.
Directions for the size classes come from Fleming, Creevy and Promislow
([PMID 21352376](https://doi.org/10.1111/j.1939-1676.2011.0695.x)): neoplastic deaths rise
with breed-standard mass, endocrine deaths fall with it. An mTOR and IGF-1 agent is worth
about 5% more to a 45 kg dog than to the reference and about 5% less to a 5 kg dog;
phosphorus restriction moves the other way, 0.85 against 1.15.

**Biological age** simply displaces calendar age on the same curve, which is the whole
point of measuring it: two ten-year-olds can be years apart.

**Existing conditions** are charged on the harm side as spent organ reserve. A condition
divides the adjusted threshold at the organs it has already spent and nowhere else, which
is the same arithmetic as an uncertainty factor and is reported as one.

**Drug handling and sex** are exposure multipliers on the dose, applied only to agents the
knowledge file marks as P-glycoprotein substrates or CYP3A-cleared. The MDR1 deletion
multiplies exposure by 3 in an affected dog, a strong CYP3A inhibitor by 4, and female sex
by 1.15, the last from blood levels in mice
([PMID 24341993](https://doi.org/10.1111/acel.12194)) and flagged as weak. For a 35 kg
MDR1-affected dog, rapamycin's margin falls from 9.3 to 3.1 and its limiting organ changes
from the gut lining to immune suppression; berberine's expected harm rises to 0.82. The
multiplier is a statement about dose equivalence, not about benefit: such a dog needs
proportionally less drug to sit where the catalog dose sits.

### A weekly dose is not a seventh of a daily one

The margin of exposure divides a daily threshold by a daily dose, and a weekly dose
entered it as a seventh of itself. That is right for a damage process that integrates
exposure and wrong for one with a threshold, where what counts is the share of the week
spent over the line. Rapamycin's measured terminal half-life in dogs is 38.7 hours after a
0.1 mg/kg oral dose ([PMID 26709938](https://doi.org/10.2460/ajvr.77.1.65)), so a weekly
dose decays by a factor of twenty across the interval and the peak is about three times
the weekly average. `time_above_threshold_margin` computes the share of the interval above
the threshold, whose reciprocal is a margin, and the model takes whichever of the two
metrics is stricter, so the choice of metric can never make an agent look safer.

For rapamycin it does not bind. At the label dose the peak sits below the lesion threshold
and the share above it is zero; at three times the exposure the time-above-threshold margin
is 195 against the average-exposure margin of 3.1, and at six times it is 4.3 against 1.6.
The average still governs, which is worth stating because the opposite was expected: an
intermittent schedule spends most of its interval *below* the threshold, and dividing the
dose by seven already charges it as though it did not.

### Cancer and everything else climb at different rates

The first version of the per-dog mortality curve was one Gompertz times a fixed share of
deaths that are neoplastic. That forces the cancer and non-cancer hazards to share an age
shape, and they do not: the canine cancer hazard doubles about every 1.73 years, from the
Agria cohort's log-slope of 0.4006 over 353,125 dogs, while the all-cause climb for a
10.9-year median doubles near 2.9. Substituting the share-scaled curve into the cancer
model of PR 9 produced medians most of a year too long and cancer shares four to five
points high, which is how the error was found.

`TwoComponentMortality` keeps the measured cancer rate and solves the other component's
level and rate under three conditions: half the dogs reach the breed median, the lifetime
neoplastic share matches the size class, and the whole curve keeps the shape a control
survival curve has. Three conditions, three unknowns, and all three hold to rounding. The
non-cancer component comes out doubling every 2.5 to 3.2 years across the size range,
slower than cancer, as it should.

The same review caught the toy-breed cancer share, which this file had at 26% of deaths.
Per-breed neoplastic fractions at that size run 3.6% for the Miniature Pinscher, 7.5% for
the Chihuahua and 9.2% for the Maltese, and Nunney's body-mass relation gives 10.9% at
5 kg. The toy and small classes are now 11% and 20%; the medium and larger classes, which
the same check found sound, are unchanged but for smoothing.

### The cancer share turns over at the giant end

The size ladder rose monotonically to 53% of deaths at the giant end. It should not. Both
the body-mass fit and the Agria cohort turn over above about 33 kg, and the per-breed
figures are Great Dane 13%, Newfoundland 14%, St Bernard 19% and Irish Wolfhound 22%
against the Bernese Mountain Dog at 41%, which is itself flagged as above the fit's band.
The old ladder generalised the Bernese to breeds that do not behave like it. Giant is now
30%, large 45%, and an mTOR agent's cause weight accordingly peaks at the large class:
0.51 at 4 kg, 1.00 at 20 kg, 1.12 at 30 kg and 0.83 at 50 kg.

The two source families still disagree in the middle — 29 to 33% from the insurance cohort
against 40 to 48% in referral-hospital data — and the direction of that gap is what you
would expect, since insurance cover lapses in old age, when cancer deaths concentrate,
while a referral hospital sees them. The file sits at the referral end for medium and large
and between the two for giant, and says so rather than pretending it is settled.

One thing worth recording from the exchange that produced this. The cancer model that took
the non-cancer rate from here reported that a competing hazard doubling every 1.8 years
could not be reconciled with a 25% cancer share at a 60 kg median of 8.5 years. In this
decomposition it reconciles easily, because the non-cancer level and rate are solved
together: the doubling time barely moves with the share, 1.78 years at a share of 0.20
against 1.82 at 0.53. A rate taken from one share can therefore be carried to another, and
the tension that model found is inside its own carcinogenesis process rather than between
the two models.

## A blend is not an agent, and a powder is not an extract

The mushroom blend was the entry that first showed the text-mining harm layer was measuring
prose rather than risk, and it was still unscored after the margin-of-exposure model
replaced that layer, for a reason the model stated honestly: its thresholds were measured on
reishi powder and cordyceps mycelium while the product sells hot-water fruiting-body
extracts, and dividing one by the other is arithmetic, not evidence. Two changes close that
gap rather than reporting it.

The first is that an endpoint can belong to a **component**. A ThorneVet-type scoop is
100 mg each of five extracts, given at one scoop per 25 lb, so the dog gets 44.1 mg/kg/day
of extract in all and 8.82 mg/kg/day of each mushroom. The thresholds belong to different
mushrooms and different organs, so each endpoint now carries its own component dose and is
compared against that, not against the weight of the scoop. Scoring the blend as one 44.1
mg/kg/day agent against a reishi threshold overstates the reishi dose fivefold; scoring it
against the whole scoop understates every component.

The second is a **preparation bridge**, built the same way as the route bridge. A hot-water
extract is the soluble part of several grams of dried mushroom concentrated into one gram,
so a NOAEL measured on the powder understates what the same weight of extract does, by the
extraction yield. The measured chaga extraction in the oxalate literature is 25 g of powder
to 1 g of extract, i.e. 4%; mushroom hot-water yields generally run 4 to 20%. The model
restates a powder threshold as `value / concentration_factor`, takes 10x as the central
figure, and charges one more uncertainty factor of 3 because the yield was not measured for
that species. The band over 4x to 25x is reported with the result.

## A load the body already carries

Chaga is the component nobody warns about and the only one in the blend with a reported
human organ failure at a plausible dose: oxalate nephropathy, two cases, one ending in
dialysis-dependent end-stage disease after years of chaga powder. Hot-water chaga extracts
carry 65 to 122 mg of oxalate per gram, measured in the extract itself, so the chaga in a
scoop is 0.57 to 1.08 mg/kg/day of oxalate.

Comparing that with a threshold the way every other endpoint is compared would be a third
kind of error, and a worse one than the route and preparation errors, because it would read
the diet's risk onto the supplement. A dog's kidney already clears roughly 1 to 7.5 mg of
oxalate per kg per day, almost all of it endogenous or from its food; a human clears about
0.43, so a dog runs about six times the oxalate turnover per kg and the same added milligram
is proportionally smaller. The human cases needed an intake about twice habitual, sustained
for years, and the dose-response is in the total load, not in the increment.

So for an endpoint that names a `baseline_load`, the model computes the probability at the
total load, the probability at the baseline alone, and charges the agent the difference.
The chaga in a scoop raises a dog's oxalate load by about 3%, and the attributable
probability of renal injury is 0.4 percentage points, against the 92% the model reads off
the total load, which belongs to the dog's diet and metabolism and does not move if the
supplement is stopped. The same treatment is what phosphorus, calcium, iron and vitamin A
endpoints would need.

## What the blend scores

Taking every component at the label dose, the limiting organ is the kidney at a margin of
1.26 and an expected harm of 0.74, from cordyceps: a 28-day weanling-rat study saw tubular
degeneration at 3 g/kg/day of powder, which bridges to 300 mg/kg/day of extract, and the
dog's 8.82 sits 34-fold below that before the interspecies, lesion-dose and preparation
factors, which is thin by the conventions this model uses everywhere else. That study
conflicts with a 90-day rat NOAEL of 4 g/kg/day on a different cordyceps preparation. With
the weanling study excluded the limiting finding becomes reishi's own dog ceiling - 15
mg/kg/day was the highest dose ever given to a dog, for 28 days, and the label dose is 59%
of it - at an expected harm of 0.45. The headline is therefore a band, 0.45 to 0.74, which
is above CBD (0.48 at the bottom of the band, equal at the top), above berberine (0.66) at
the top, and far above rapamycin (0.15). Reishi's platelet endpoint sits beside those at
0.38: the dog's 8.82 mg/kg/day is 2.4-fold under the human dose that changed nothing and
4.9-fold under the dose that inhibited aggregation by 31.5%, which is not a wide margin once
the human-to-dog factor of 2 is taken.

Maitake is the one component the model cannot score: the literature for it is efficacy work
in diabetic mice, not a NOAEL. It would have to be worse than the other four to move the
headline.

## Modelling the extraction, not just the word "extract"

A flat tenfold for every powder threshold is not a model of extraction, and Wes said so. An
extract concentrates a constituent by the share of that constituent which comes out in the
water, divided by the share of the mushroom's weight that comes out at all:

    concentration = recovery of the constituent / mass yield of the extraction

Those two numbers differ by species and by molecule. Chaga's woody sclerotium gives up about
4% of its weight to hot water, measured: 25 g of powder made 1 g of extract. A Cordyceps
fruiting body gives up about a quarter of its weight, because most of it is soluble -
mannitol, protein, nucleosides, polysaccharides. So the same freely soluble molecule is
concentrated 22-fold in chaga and 3.6-fold in cordyceps, and a triterpene or sterol that
mostly stays behind is barely concentrated at all. The endpoint now carries the constituent,
its recovery and the mass yield, and the concentration factor is computed from them.

Which constituent matters is a mechanistic question, not a bookkeeping one. The cordyceps
kidney finding is a 28-day study in three-week-old rats given whole C. militaris powder, and
the authors attribute it to oxidative damage without naming a compound. The genus's known
toxic metabolites are the adenosine analogues cordycepin and pentostatin, and pentostatin at
2 mg/kg produced liver and kidney toxicity in mice. Those are freely water-soluble, so the
finding does carry into a hot-water extract, concentrated about fourfold. If the toxicant
were instead in the lipid and sterol fraction, the extract would carry about a sixth as
much, and the expected harm falls from 0.74 to 0.60.

## One species of a genus is not another

The product's cordyceps is *C. sinensis*. Every toxicity figure in the literature is
*C. militaris*, and cordycepin, the metabolite that carries most of militaris' pharmacology
and its toxicity, is what sinensis is poor in. That is a third kind of mismatch beside route
and preparation, and it is charged the same way: `TAXON_UNCERTAINTY` of 3, with a low
confidence so the structural draws drop the endpoint most of the time. The species-matched
anchor that does exist - fermented C. sinensis at 1.8 g/kg/day for a week in beagles with no
toxicity - is now in the model too, at a margin of 19.

Reishi's dog ceiling was also being compared weight to weight when it should have been
compared constituent to constituent. The 40-beagle study fed a drum-dried extract of at
least 70% beta-glucan, so its 15 mg/kg/day ceiling is 10.5 mg/kg/day of beta-glucan, while
the product, standardised to over 20%, delivers about 2.2. That is worth a factor of about
three: the margin goes from 1.7 to 4.8 and the expected harm from 0.45 to 0.35.

## What the blend scores, second pass

With the extraction modelled per constituent and the species mismatch charged, the headline
is a band and the draws are the honest way to read it: **expected harm 0.51 on average over
the structural draws, median 0.43, tenth to ninetieth percentile 0.37 to 0.74**. The branches
behind that band:

| Reading | Limiting finding | Expected harm |
| --- | --- | --- |
| Every endpoint kept, worst chain | cordyceps, kidney, margin 1.2 | 0.74 |
| Toxicant in the insoluble fraction | cordyceps, liver | 0.60 |
| Weanling-rat study set aside | cordyceps, general tolerance | 0.43 |
| All C. militaris data set aside | reishi, platelets, margin 0.8 | 0.38 |

So the blend sits beside CBD at 0.48 rather than above berberine at 0.66, and nothing in the
second pass moves it into the range of rapamycin at 0.15.

## How much margin this model asks for

"Only 34 times below a harmful dose" sounds generous and is not, and the arithmetic says why.
The margin that enters the probability is the raw ratio divided by the uncertainty factors,
and the curve puts a 50% chance of harm at a margin of ten. So the raw ratio a finding needs
is ten times its own uncertainty factor, and for a 10% chance it is forty-three times:

| Finding | Uncertainty factor | Raw ratio for a 50% chance | for 10% | for 5% |
| --- | --- | --- | --- | --- |
| Cordyceps kidney (rat, lesion, bridged, wrong species) | 81 | 810x | 3,500x | 7,500x |
| Reishi platelets (human, LOAEL) | 6 | 60x | 260x | 550x |
| Reishi ceiling (dog, NOAEL, right constituent) | 1 | 10x | 43x | 92x |

This is the ordinary practice of reference-dose setting, where a lowest-effect dose in
rodents is divided by 100 to 1,000 before it is called safe for daily life. A thousandfold
sounds absurd until it is decomposed: tenfold because a rat is not a dog, tenfold because one
dog is not another, three to tenfold because a dose that already produced a lesion is not a
no-effect dose, three because an extract is not the powder it was measured on. The quantity
that deserves trust is not the raw ratio but the ratio after those divisions, and a dog
NOAEL measured on the right constituent needs only 43x, which is why the turkey tail figure
at 11x is the one worth improving and the cordyceps figure at 94x is not reassuring at all.

## The channel the graph did not have

Asked whether the mushroom blend has any benefit at all, the model said +0.6% on the
lifespan scale, and that sat oddly beside the cancer-risk model's finding that the same
blend cuts neoplastic deaths from 32.7% to 28.5% in a 30 kg dog. The explanation is
structural and worth stating plainly: **of the mechanism graph's 77 nodes, not one is
cancer.** The only node in that neighbourhood is senescent burden. So an agent whose effect
runs through cancer risk scores its lifespan effect through whatever else it happens to
touch, which for a mushroom blend is almost nothing.

`lifespan_percent_from_cancer_change` closes that. It inverts the share into a hazard, which
is not the same thing, because competing risks make a dog spared a tumour die of something
else: a 12.8% relative fall in the share of neoplastic deaths needs a 21% fall in the cancer
hazard behind it. Then it reads the change in median lifespan off the two-component
mortality model.

The size of the conversion is the surprise, and it goes against intuition in both
directions. Cancer is a third of canine deaths, so halving it sounds like it should be worth
years. It is worth about 5% of life, because the canine cancer hazard doubles every 1.73
years: holding it down shifts the curve by the logarithm of the multiplier over that rate,
about eight months, and the non-cancer hazard, doubling every 2.8 years, closes most of the
gap. A 13% relative cut is worth 1.2 to 1.6%, and less in a small dog, whose deaths are less
often neoplastic.

`tools/run_cancer_channel.py` applies this to every entry both models cover, 121 of them,
and writes `lifespan_with_cancer.csv`. What it moves:

| Entry | Mechanism | Cancer channel | Total |
| --- | --- | --- | --- |
| Rapamycin | 13.1 | +2.4 | 15.5 |
| Metformin / acarbose class | 7.8 | +1.8 | 9.6 |
| Spermidine | 3.6 | +2.4 | 6.1 |
| LOY-002 | 4.0 | +1.3 | 5.4 |
| Mushroom blend | 0.6 | +1.6 | 2.2 |
| Vitamin E | 4.1 | -2.6 | 1.5 |
| GlyNAC | 0.9 | -2.7 | -1.8 |
| N-acetylcysteine | 0.4 | -3.2 | -2.8 |

Nothing changes order at the top, which is itself informative: the cancer channel is worth
one to three points and the spread between the leading agents is larger than that. It
rescues the two antioxidant entries from looking harmless - they lose more to the promotion
channel than they gain anywhere else - and it moves the mushroom blend from 0.6 to 2.2,
which is the edge of the model's 2.2-point resolution rather than comfortably inside it.

Two cautions travel with these numbers. The cancer model's own baseline share, 32.7% at
30 kg, is at the insurance-cohort end of the literature while the individual-dog model uses
38%, so the channel is, if anything, understated here. And an entry whose graph annotation
already runs through senescent burden may be credited twice; of the entries that move by
more than a point, only spermidine and fisetin are in that position.

## What a dog actually eats

`FOOD_G_PER_KG_BODY_WEIGHT` was a flat 20 g per kg of body weight a day, the 2%-of-weight
rule of thumb, and the cancer thread was right to question it. It is wrong twice. A dog eats
to meet an energy need, not a fraction of its weight, and that need scales with the
three-quarter power of weight, so a fixed percentage overfeeds the big dogs and underfeeds
the small ones. Intake is now derived from the energy:

    grams a day = 110 kcal x kg^0.75 / kcal per gram of food

At 3.8 kcal/g as fed that is 13.7 g/kg/day for the 20 kg reference dog, 19.4 for a 5 kg one
and 11.5 for a 40 kg one. Every dose read off a share of the diet was therefore overstated
by about 1.5, and every margin of exposure understated by the same. On a cooked fresh diet
at 5 kcal/g the figure is 10.4, and the band across food types at 20 kg is roughly 11 to 15,
so the as-fed kibble figure is kept as the conservative one for a harm model.

What it moves in practice is almost nothing, which is worth recording as plainly as the
error: only three of 161 entries state their dose as a share of the diet, and only one of
them, spray-dried plasma, carries a risk number. Its dose falls from 800 to 548 mg/kg/day
and its margin rises from 13.8 to 20.2, with its expected harm unchanged at 0.15 because
that figure is a read-across from neighbours rather than a threshold of its own. No entry
crosses a threshold and nothing on the decision sheet changes. The correction matters for
the next per-diet dose, not for this run.

## Senescence is a node, not a label

Asked which supplements clear senescent cells, the usual answer is the list of agents
somebody has published the word "senolytic" about. That list is a property of the
literature. `SENESCENT_BURDEN` is an ordinary node in the graph with five inputs — mTOR,
oxidative damage, autophagy, BCL-2/BCL-xL and p16, with SASP feeding back into it — so
every entry in the catalog has a modelled effect on it whether or not the word has been
used, and `tools/run_senescence_effect.py` reads that effect straight off the steady state
rather than from an annotation.

Of 133 usable entries, 111 lower senescent burden and 5 raise it. The largest effect in
the catalog is rapamycin, at roughly 1.6 times fisetin's and surviving in 87% of
structural draws against fisetin's 56%; the metformin class is a quarter of rapamycin's
but at 78%. That ordering is the opposite of the usual framing, where rapamycin is the
one that merely quiets senescent cells and fisetin is the one that kills them. The reason
is the graph's confidences, not its topology: both of rapamycin's routes into the node run
through edges the graph is sure of, while fisetin and quercetin reach it through a single
low-confidence edge.

The result that matters for a recommendation is the one the chart cannot show. Fisetin is
one of the seven measured outcomes the lifespan scale is fitted to, and it is a measured
*null*: the ITP found no extension at any dose or start age. The model clearing senescent
cells with fisetin and the trial finding no extra life are both true at once, which is as
clean a demonstration as this project has that a hallmark is a mechanism and not an
outcome. Senolysis earns its place in the sheet as a column, not as a goal.

## A flavonol is not another flavonol, and a pulse is not a daily dose

Fisetin had no harm number at all, because the catalog has no dog dose for it and the
model scores nothing without one. Asked for the harm of a specific pulse — roughly
19 mg/kg on two consecutive days a month — two things had to be built.

The first is `ANALOGUE_UNCERTAINTY`, a factor of three for reading a threshold measured on
one compound onto a close structural analogue. Fisetin has no chronic study; quercetin has
a two-year NTP rodent feeding study with a clean kidney NOAEL at 40 mg/kg/day, rising
nephropathy and tubule hyperplasia at 400, and renal tubule adenomas in males at 1,900.
The two molecules differ by one hydroxyl, which is as near as a read-across gets and is
still a different molecule with a different absorbed fraction, so the substitution is
charged rather than waved through. With the rodent factor that is 9, and the adjusted
threshold is 4.4 mg/kg/day against a monthly average of 1.3: a margin of 3.3, where the
raw ratio is 30 and this model wants 90.

The second is the choice of which dose to compare. A cumulative lesion integrates
exposure, so it is scored against the monthly average; a threshold effect on the day of
dosing is not, and fisetin's other endpoint is one of those. Rats given 100 mg/kg/day
orally for seven days became resistant to arterial thrombosis, and fisetin inhibits
collagen-, thrombin- and ADP-induced aggregation in vitro with the longest duration of the
Rhus flavonols. That is a bleeding channel at five times the pulse dose, and it lands on
the days the pulse is given.

Over structural draws, with each endpoint kept at its own confidence, the pulse scores an
expected harm of 0.33 (median 0.22, tenth to ninetieth 0 to 0.63), which places fisetin
beside berberine rather than among the harmless entries. Dropping the pulse to a single
day a month halves it, and to 4 mg/kg on two days takes it to 0.13.

The interaction everyone asks about is the one that is not there. Fisetin is a weak
CYP3A4 inhibitor but a potent CYP2C9, CYP2C19 and CYP1A2 inhibitor, and in the assay where
quercetin and biochanin A inhibited P-glycoprotein, fisetin did not. Rapamycin is cleared
by CYP3A and effluxed by P-glycoprotein, so neither of its routes is blocked: the model
charges no exposure multiplier, and even charging it as a weak inhibitor would move
rapamycin's expected harm only from 0.156 to 0.192.

## The bleeding channel, and a flag that was on the wrong object

Scoring fisetin's antiplatelet endpoint raised the obvious next question: what else in the
regimen is already in that channel? Two candidates, and they came out opposite ways.

Fish oil is in it, and the evidence is canine. Hypercholesterolaemic dogs on 200 mg/kg/day
of EPA for three months had platelet aggregation fall about 30%, restated here as
333 mg/kg/day of EPA plus DHA at the MaxEPA ratio because this catalog doses the pair. The
same dogs had normal bleeding times, platelet counts, prothrombin and partial
thromboplastin times, as did dogs at 12 to 24 and at about 90 mg/kg/day in two vein-graft
studies. So aggregation gets a LOAEL and hemostasis gets nothing at all: a dose at which
nothing happened is a bound on the threshold, not the threshold, and scoring it would have
made a negative finding into the catalog's largest harm.

Getting that far needed a model fix. `preparation_mismatch` was a flag on the agent, which
was right while every figure an agent carried was measured on the wrong material — fish
oil's organ thresholds are all for a purified DHA ethyl ester. It stopped being right the
moment one figure matched, because the agent-level flag threw away the only canine
platelet measurement in the file. The flag now sits on the endpoint, an agent-level flag
is pushed down onto its endpoints when the file is read, and the published "safe upper
limit" of 370 mg × kg^0.75 was demoted to a note: a recommendation already contains its
own safety allowance, and demanding a further tenfold margin against it charges the same
caution twice.

Green-lipped mussel is not in the channel. The stabilised lipid extract was tested on
human and rat platelets and does not affect aggregation, which is a measured negative
rather than a gap, and the whole freeze-dried powder carries less lipid per gram than the
extract.

The result for a dog on daily fish oil: expected harm 0.34, all of it that one biomarker,
and a platelet channel that is already open before any senolytic is added. Combining the
two on a pulse day by the model's usual rule gives a probability of 0.997 at that organ
against 0.90 on an ordinary day — which says less about the pulse than about the fact that
the channel was never closed.

## Looking for the over-the-counter rapamycin

Asked which buyable compound is closest to rapamycin, the tempting move is to name the
agents people call CR mimetics. The graph answers it directly instead: MTORC1 and
AUTOPHAGY are nodes, so every entry has a number at each, and the two lists are not the
same list.

At MTORC1, after rapamycin (-0.274, surviving 90% of draws) and the prescription metformin
class (-0.115 at 78%), the only over-the-counter entry with a real effect is berberine
(-0.054 at 50%). At AUTOPHAGY, which is what the mTOR suppression is for, the order
changes: rapamycin 0.301, then **spermidine 0.165 with a MTORC1 effect of exactly zero**,
then the metformin class, berberine and resveratrol. So spermidine is rapamycin-like at
the outcome and not at the target, which is the right way to describe it and also the
reason it is not redundant with rapamycin for the usual reason.

Glucosamine took more work, because the catalog had it annotated only to cartilage and
graded N, and that grade is about joint pain, which it failed in dogs. The ageing claim is
a different outcome and deserved its own scoring. Its mechanism is not the hexosamine
pathway, which the anchoring paper explicitly rules out: glucosamine inhibits glycolysis,
the energy deficit raises phosphorylated AMPK, mitochondrial biogenesis follows, and the
lifespan extension in nematodes needs AAK-2 and SKN-1 and is abolished by antioxidants.
Mice started at 100 weeks lived significantly longer, median and maximum, in both sexes.
It reaches MTORC1 only through AMPK, one edge further out than berberine.

The dose bridge there is worth keeping. Those mice ate 10 g/kg of diet, about
1,500 mg/kg/day, twelve times what a 15.65 kg dog gets from the 2,000 mg trial dose and
2.5 times it after allometric scaling — which would read as out of reach. But the paper
measures the exposure that diet achieved: plasma glucosamine around 2 micromolar, which it
calls pharmacologically achievable and which an ordinary oral dose reaches in dogs and
people. Scaling the milligrams says unreachable; scaling the exposure says reached. The
model takes the exposure.

The arithmetic that follows is unkind to both picks. Glucosamine scores +2.6% against a
resolution of 2.2, so it is barely distinguishable from zero, and it carries a measured
dog platelet finding at label dose. Spermidine scores +3.6% from mechanism and +6.2%
through the cancer channel, but at a dose nobody sells: canned dog food holds a median
14.1 mg of spermidine per kg, so a 15.65 kg dog on fresh food already takes about 10 mg a
day and a 1 mg capsule adds a tenth of that. The dose that might do something, the 40 to
80 mg/kg/day of a patent application, sits at or above the rat no-effect level EFSA set
for heart muscle damage.

And both pairs are redundant with rapamycin rather than additive: spermidine plus
rapamycin comes to 15.8 against a sum of 16.7, glucosamine plus rapamycin 15.1 against
15.7. Only berberine departs upward, by +0.31, which is inside the noise.
