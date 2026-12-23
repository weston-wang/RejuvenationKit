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

!!! warning "The two mechanisms rest on different evidence, not one test run twice"

    The iPSC panel has 21 somatic donors and 6 iPSC donors, and **they are not the same donors**.
    No paired ordering correlation can be computed there, so the reset was established by the
    variance collapse and by the distance to embryonic cells instead. Only the direct-conversion
    dataset is donor-paired. The contrast between the two mechanisms is therefore a comparison
    across study designs, not the same measurement applied twice, and it would be worth far more
    if someone ran the paired test on a reprogramming time course.

!!! success "Epigenetic age can fall without resetting cell identity"

    iPSC reprogramming destroys donor age ordering; direct conversion preserves it at r ≈ 0.97,
    under the strictest control the data allows. The age reduction and the identity reset are
    **separable**, and direct conversion separates them.

    That matters therapeutically. The standing objection to reprogramming is that rejuvenation
    looks inseparable from dedifferentiation, which is where the teratoma risk lives. It is not
    inseparable — these are two mechanisms, they leave different fingerprints on the same
    measurement, and the fingerprint costs nothing extra to read.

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
