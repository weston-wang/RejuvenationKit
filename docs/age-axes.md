# Epigenetic age is not one direction

Every clock in this field reports a scalar. That presumes one direction in methylation space
carries the age information. It does not, and the consequence is a test that any reprogramming
experiment can run on data it already has.

## The measurement

In reference liver — 839 training and 280 held-out arrays, 12,518 probes — a ridge clock reads
held-out age at **r = 0.982**, MAE 0.085 y. Project that clock's own direction entirely out of
the data and refit, and the remainder still reads held-out age at **r = 0.968**, MAE 0.116 y.

Removing the single best age-predictive direction costs almost nothing. Repeating the deflation
builds a stack of mutually orthogonal clocks, each validated on held-out reference arrays before
it is used for anything:

| axis | held-out r | calibration slope | MAE (y) |
| ---: | ---: | ---: | ---: |
| 1 | 0.982 | 0.93 | 0.085 |
| 2 | 0.966 | 0.87 | 0.121 |
| 3 | 0.937 | 0.83 | 0.162 |
| 4 | 0.905 | 0.76 | 0.199 |
| 5 | 0.870 | 0.71 | 0.236 |
| 6 | 0.840 | 0.66 | 0.263 |

Six orthogonal directions, each a working clock. **A clock reading is one of many possible age
measurements, not "the" age.**

## Tissues age along different directions

Per-probe aging directions from the reference cohort sit **64–84°** apart between tissues. The
control that makes this meaningful is the split-half angle *within* a tissue, which is pure
estimation noise: 15.0° for liver on 1,119 arrays, rising to 53.5° for skin on 49. Every one of
the ten tissue pairs exceeds its own ceiling, median excess **+29.9°**, and restricting all
tissues to a common 0.25–2.25 y window keeps 10/10 positive at median **+24.2°**.

!!! note "This does not mean clocks fail to transfer"

    A clock trained on one tissue reads age in another perfectly well — liver's reads muscle at
    r = 0.83, spleen at 0.92, against 0.96–0.98 within tissue. The near-orthogonality lives in
    the 12,000-odd probe-specific components, while the age-predictive part is shared. The naive
    reading of the angle — that a liver clock cannot measure muscle — is wrong, and the transfer
    test is what shows it.

## The test this buys

A genuine reversal of aging must move **every** axis the same way. Something that moves one axis
and not the others is moving along that axis, not reversing age. That is checkable without a
single extra animal.

Applied to the mouse 4F liver arrays, 13 treated against 15 control animals:

| axis | effect (y) | SE | p |
| ---: | ---: | ---: | ---: |
| 1 | −0.0614 | 0.0478 | 0.201 |
| 2 | −0.0220 | 0.0671 | 0.752 |
| 3 | −0.0524 | 0.0839 | 0.551 |
| 4 | −0.1484 | 0.0909 | 0.114 |
| 5 | −0.1340 | 0.0958 | 0.164 |
| 6 | −0.1325 | 0.1193 | 0.270 |

All six point the same way, and the spread between them is 0.63 of their own typical error, so
they agree within what their noise allows. The combined reading is **−0.0918 y (−0.2298,
+0.0462), p = 0.202**.

!!! danger "The test is asymmetric, and that governs how to read it"

    **Disagreement is strong evidence.** Independent readings of one quantity should not point
    different ways or scatter beyond their own noise, so axes that disagree refute the claim that
    a clock number stands for aging.

    **Agreement is weak evidence.** The axes are orthogonal in probe space but share subjects.
    Their per-subject errors correlate at **+0.582 within arm**, so by the usual effective-size
    correction `n/(1 + (n−1)ρ)` these six axes are worth about **1.5** independent readings, not
    six. Averaging them cut nothing: SE 0.0704 against 0.0478 for the best single axis, because
    the later axes are noisier and their errors are shared.

    So "all six agree" is not six confirmations. `assess_axis_consistency` reports the
    correlation and the discounted count rather than letting agreement be over-read.

```python
from rejuvenatekit import assess_axis_consistency

result = assess_axis_consistency(readings, treated, name="4F liver")
print(result.verdict())
if result.axes_disagree:
    ...  # a single clock number cannot stand for aging here
```

`readings` is subjects by axes, one row per subject and never per array, each column holding
that subject's age residual on an axis already validated as a clock on held-out reference data.
