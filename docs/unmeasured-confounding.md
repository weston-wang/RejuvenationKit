# What a confounder nobody measured would have to be

Every subspace decomposition on this site ends in the same concession. The split sends
movement the measured identity directions explain to one side and everything else to the
other, and the other side is reported as retained rejuvenation. A direction nobody
measured lands there in full. [The roadmap](roadmap.md) lists it as the third thing
standing between this package and routine use, and until now the package could only answer
it for a direction you could name and supply: `confounder_sensitivity` splits a candidate
the way a contrast would be split, which is useful once somebody has produced a candidate.
Nobody produces one. The caveat stays a caveat, in a sentence at the end of a results
section, and the number above it is read as if the caveat were not there.

It does not have to stay a caveat, because the quantity in question is a linear functional
and linear functionals have worst cases.

## The bound

Write the clock's weights as `w`, the measured identity directions as the columns of `U`,
and the Gram matrix the decomposition uses as `G`. The identity-attributable change is
`w @ U G^-1 U^T d` for a contrast `d`, so the retained change is `r @ d` for

```
r = w - U G^-1 U^T w
```

A confounder contributing `a * c` to the contrast, for a unit direction `c`, therefore
moves the retained reading by exactly `a * (r @ c)`. Erasing a reading of `r @ d` costs

```
a* = |r @ d| / ||r||
```

and the cheapest direction is `r` itself. Restricted to directions orthogonal to the
measured ones — which is what the caveat is about, since a direction correlated with a
measured one is partly absorbed by the identity term and has to be larger still — the cost
is `|r @ d| / ||P_perp r||`, attained along `r` projected off `U`. Both are closed form.
Neither needs a prior, a candidate list or another array.

`bound_unmeasured_confounding` returns that figure, the direction attaining it, and the
same requirement in three units somebody can judge:

| field | reads as |
| --- | --- |
| `share_of_unexplained` | the required contribution as a fraction of the observed movement the subspace does not explain. This is the robustness value: at 0.2, a fifth of the unexplained movement has to be one coherent hidden direction; above 1 the confounder has to be larger than everything left over. |
| `noise_multiple` | the required per-CpG root-mean-square displacement over the array's own replicate noise SD. Below 1, no quality check on those arrays could have excluded it. |
| `cosine_with_clock` | how closely the cheapest direction aligns with the clock's own weights. It is near 1 whenever the clock has many more CpGs than the subspace has directions. |

The alignment is the part worth dwelling on. The cheapest confounder is not a biological
process somebody forgot; it is the clock's own weight vector with the measured directions
removed. That is why naming plausible confounders and checking them one at a time
understates the risk: a named direction has to spend most of its length on CpGs the clock
weights lightly, and the worst case spends none.

## It is a floor, and that is checkable

A bound that cannot be verified is an assertion. This one can, because the direction
attaining it is returned: subtract it from the contrast at the bounded size, rerun the
decomposition, and read the retained term. Table 13 of
[`paper/reproduce.py`](https://github.com/weston-wang/RejuvenationKit/blob/main/paper/reproduce.py)
does that 200 times per row on a 353-CpG clock with three measured directions and array
noise of 0.015 per CpG.

| retained claim | required displacement | share of unexplained movement | multiple of array noise | retained after injecting the bound | retained at 0.9x the bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2.00 y | 2.08 | 96% | 7.4x | −0.0000 y | 0.1999 y |
| 1.00 y | 1.04 | 88% | 3.7x | −0.0000 y | 0.1000 y |
| 0.50 y | 0.52 | 68% | 1.8x | 0.0000 y | 0.0499 y |
| 0.25 y | 0.26 | 42% | 0.9x | 0.0000 y | 0.0250 y |

The fourth column is the bound working, and the fifth is it being a floor rather than an
estimate: nine tenths of the required direction leaves exactly a tenth of the effect
standing, every time.

Read the third column with the simulation's construction in mind. The retained effect here
is most of what the subspace leaves unexplained, so the share is high by design; in a real
study with more unexplained movement it will be lower, which is the direction that
weakens a claim. The second and fourth columns do not depend on that, because they are
properties of the clock, the subspace and the effect size alone.

## The practical reading: it is an arm, not animals

The last column of the table says a quarter-year retained claim is erased by a hidden
direction displacing each CpG by about nine tenths of the array's own noise. That sounds
undetectable, and per CpG it is. Along a *known* direction it is not: matching 353 CpGs
recovers the displacement at a signal-to-noise ratio that grows with the square root of
their number, so a reference arm that isolates the direction sees it easily.

`confounder_detectability` computes that power, and the worked example reports it as the
arm size needed while searching blind — the significance level divided by the number of
CpGs:

```
 2 per arm   power 0.493
 3 per arm   power 1.000
 5 per arm   power 1.000
```

Two per arm is a coin toss and three settles it. That number is worth holding against the
design note in [what would settle it](what-would-settle-it.md): in the published mouse
reprogramming series, the wild-type-plus-doxycycline arm — the arm that isolates exactly
these directions — carries **two animals per tissue**, against five to seven for the
transgene-matched comparator. The bound says that arm is one animal short of decisive and
is the cheapest thing in the study to fix.

What no sample size fixes is the main contrast. A direction that moves *with* the
treatment is not identified by treated-versus-control at any n, because it is part of that
contrast by construction; more animals estimate the same confounded quantity more
precisely. This is the same result as the comparator-arm simulation in
[what would settle it](what-would-settle-it.md), reached from the other end: there, adding
donors without a matched comparator raised the rate of confident false positives from 31%
to 100%.

## Naming candidates is still worth doing

`rank_candidate_confounders` takes a frame of named directions — one column each, on the
profiles' scale, typically the difference between two reference states — and reports how
many times its own supplied magnitude each would have to occur at. That is the number a
biologist can argue with: "selection for transfected cells, at 250 times the displacement
it produces between passage 2 and passage 20" is a claim somebody can reject on sight,
where "an unmeasured confounder of norm 1.06" is not.

It also reports `span_coverage`, how much of the worst case the whole library covers. In
the worked example three plausible directions between them reach 8.8% of it. A library
that covers a small share of the worst case is not reassurance; it is a statement that the
dangerous direction is not among the ones anyone has thought of.

## Using it

```python
from rejuvenatekit.confounding import (
    assert_retained_survives_confounding,
    bound_unmeasured_confounding,
)

bound = bound_unmeasured_confounding(
    clock, subspace, control=control_profile, treated=treated_profile, label="day 15"
)
assert_retained_survives_confounding(bound, minimum_noise_multiple=1.0)
```

The gate raises when the erasing direction is smaller than the arrays' own noise, so a
reading that rests on the absence of something the experiment could not have seen does not
leave the analysis silently. Set `target_retained_years` to a detection limit, or to the
smallest effect that would change a decision, to ask the weaker question of what it takes
to push the reading below the line that matters rather than to zero.

`python examples/confounder_bound.py` runs all of it end to end and needs no download.

## What this does not do

- **It is not an estimate of a confounder.** It is the size one would have to have. A
  large bound says a claim is hard to overturn, not that it is true; every other check on
  this site still applies.
- **It assumes the decomposition's own model.** A clock that is not linear in the profiles,
  or directions estimated so poorly that `condition_number` is already a problem, break the
  bound in the same way they break the split it bounds.
- **`noise_multiple` is only as good as the replicate pairs.** With no replicates the
  subspace carries no noise estimate, the field is `None`, and the gate on it cannot fire.
  Supply `noise_sd_per_cpg` from the platform's own published figure rather than leaving it
  empty.
- **Per-CpG noise is treated as equal across CpGs** in the detectability calculation, which
  is the assumption the errors-in-variables correction already makes. Where per-CpG
  variances are available and very unequal, the power figure is optimistic.
