# Reset or subtraction: two ways to lower an epigenetic clock

A clock reading going down does not say *how* it went down, and there are two mechanisms with
very different consequences.

A **reset** moves every cell to one fixed destination. Where a donor started stops mattering, so
donor-to-donor spread collapses and the donor's age ordering is destroyed.

A **subtraction** moves every cell down by some amount from wherever it was. Donor ordering
survives: an old donor's cells stay older than a young donor's.

Both show up as "epigenetic age fell." Only the second leaves the cell's own history intact, and
the distinction is measurable at no extra cost from data these experiments already produce.

## The discriminator

Two statistics separate them, and neither needs donor ages:

- **Donor-to-donor variance** after the intervention, against before. A reset collapses it.
- **Correlation of post-intervention readings with pre-intervention readings**, across donors. A
  reset destroys it; a subtraction preserves it.

The second is scale-free, so it is not fooled by an offset, by a noisier arm, or by reading cells
far outside a clock's training range.

## iPSC reprogramming resets

Nazor's panel: 19 embryonic stem cell samples, 29 iPSC lines, 22 primary somatic samples, with
one value per donor (23 of the 29 iPSC samples are clones of a single donor).

| axis | held-out r | 6 iPSC donors | 21 somatic donors | ratio | Levene p | iPSC − ES |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.913 | SD 5.54 | SD 24.48 | **4.42×** | 0.032 | **−0.96 y** |
| 2 | 0.817 | SD 8.20 | SD 27.67 | 3.38× | 0.056 | −15.03 y |

iPSCs land where embryonic cells are, not partway, and the donor spread collapses. This agrees
with the Sendai result, where the effect was identical in young and old donors and 2.7× the age
span the axes resolve between them, and with the identity-subspace finding that 85–90% of the in
vitro effect lies inside the identity subspace. Three routes, one answer: a reset.

## Direct conversion subtracts, with some narrowing

GSE295849 converts human blood endothelial progenitors **directly** into induced neural stem
cells, never passing through pluripotency, across **12 donors** — and reports epigenetic de-aging
itself. Unusually, it also ships chip identifiers, so batch can be checked rather than assumed.

| axis | group | n | donors | mean | donor SD |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | EPC (start) | 12 | 12 | −24.36 | 62.76 |
| 1 | iNSC (converted) | 39 | 12 | −60.87 | 38.14 |
| 1 | smNPC (embryonic-derived target) | 9 | 9 | −119.15 | **4.92** |

The donor spread falls only to 0.37× and not significantly (Levene p = 0.153), and the
embryonic-derived smNPC at SD 4.92 shows what an actual reset destination looks like — iNSCs at
SD 38 are nowhere near it.

**Donor age is carried straight through the conversion: r = +0.976 (p < 0.0001) on both axes.**

### The chip control

Six of nine chips carry both arms, 44 of the 60 samples. The finding survives every tightening:

| restriction | paired donors | shift | donor age carried |
| --- | ---: | ---: | ---: |
| all donors | 12 | −36.50 y (SE 7.75) | r = +0.976 |
| chips carrying both arms | 10 | −41.98 y (SE 5.52) | r = +0.967 |
| **same donor, same chip** | 10 | **−37.45 y (SE 6.42)** | — |

!!! note "The shipped classifier is stricter than the heading"

    `classify_age_change` calls this **"subtraction with narrowing"**, not clean subtraction. The
    ordering survived, so the subjects did not converge on one destination — but the spread ratio
    of 0.37 does fall below half, even though Levene cannot resolve it at twelve donors
    (p = 0.153). A *partial* reset cannot be excluded, and the tool says so rather than rounding
    to the cleaner claim.

!!! danger "The decisive test has now been run on reprogramming, and it does not support the contrast"

    The iPSC panel's somatic and iPSC samples come from different donors, so the reset was
    established there **without** a paired ordering test — by the variance collapse and the distance
    to embryonic cells. One paired reprogramming dataset does exist. The Sendai experiment sorts
    SSEA4-positive cells, on the pluripotency route, against CD13-positive fibroblasts that are not,
    from the **same dish, same donor, same day**, so culture and batch are identical by
    construction. CD13 is the before reading and SSEA4 the after one, for the same donor.

    | axis | dish-matched pairs | pair-level r | donor-level r | mechanism |
    | ---: | ---: | ---: | ---: | --- |
    | 1 (clock) | 11 | +0.474 (p = 0.141) | **+0.935 (p = 0.066)** | undetermined |
    | 2 | 11 | +0.270 (p = 0.422) | +0.673 (p = 0.327) | undetermined |

    Four donors cannot resolve a correlation, so `classify_age_change` returns **undetermined** on
    both axes rather than naming a mechanism. But the point estimate on the clock axis is +0.935:
    donors largely **keep their order** through reprogramming, which leans toward subtraction, not
    reset.

    **So the two-mechanism contrast on this page is not established.** The reprogramming side rests
    on unpaired evidence, and the only paired test available leans against it while being too small
    to settle it. The direct-conversion result (r = +0.976, 12 donors, same-chip controlled) stands
    on its own; the claim that reprogramming *differs* from it does not yet.

    What would settle it is unchanged and still cheap: the paired ordering test on a reprogramming
    time course with enough donors. It needs no new experiment, only a dataset with the same donors
    measured before and after.

!!! info "What survives, and what the discriminator is for"

    The direct-conversion result stands on its own and is the solid part: across 12 donors, under
    the strictest control the data allows, **donor age ordering comes through a change of cell
    identity at r ≈ 0.97**. Whatever that clock axis measures was lowered without erasing where each
    donor started. That is worth knowing on its own terms, because it is the first reading here that
    a chip control could not break.

    What is **not** established is the contrast — that reprogramming behaves differently. The
    paired test above leans the other way and cannot resolve, and the unpaired evidence for a reset
    (variance collapse, distance to embryonic cells, no donor-age dependence) is consistent with a
    reset but does not demonstrate one against the paired alternative.

    The durable contribution is therefore the **discriminator**, not a verdict on either
    intervention. A clock reading going down is compatible with two mechanisms whose therapeutic
    implications differ completely, and almost nobody reports which one produced it. It costs
    nothing to check: a paired before-and-after reading per subject, which these experiments already
    generate. `classify_age_change` runs it, and on the data available it returns *undetermined*
    twice and *subtraction with narrowing* once — which is the honest state of the evidence, and an
    argument for collecting the paired designs that would resolve it.

!!! warning "What the year counts are not"

    Progenitor and stem cells read far outside an adult blood clock's training range, so **−37 y
    is not a literal year count** and absolute values here mean nothing. Worse, iNSC is a
    different cell type from EPC, so the shift's *magnitude* mixes de-aging with the cell-type
    change and cannot be apportioned between them from these data.

    What **is** interpretable is the preservation of donor ordering, because a correlation is
    scale-free and unaffected by either problem. That is the reset-versus-subtraction
    discriminator, and it is what this page claims. The de-aging itself is the original study's
    finding; what is added here is which mechanism produced it.

    Twelve donors, ten under the same-chip control. This is in vitro human cells; nothing here
    speaks to in vivo partial reprogramming, where the mouse data remain null and the in vitro
    reset signature is absent.
