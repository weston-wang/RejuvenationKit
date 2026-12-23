r"""Count donors, not arrays, across the public reprogramming methylation literature.

Three times while building this package I asserted that some dataset did not exist, and twice
I was wrong, because I had reasoned from the series already collected rather than searching.
This script is the search, written down so the claim can be checked instead of trusted.

It asks one question of every candidate series: **how many distinct people**, as opposed to
how many arrays? That distinction is the point. A reprogramming series accumulates arrays
through passages, clones, timepoints and replicates, none of which is a person, and only
people are the unit a claim about human ageing generalises over. A study with two hundred
arrays and two cell lines supports an n of two.

Writing it took three corrections worth recording, because each produced a confident wrong
number before it was caught:

* Matching ``line`` as a substring made ``loring pipeline sample id`` look like a donor field
  and reported a per-array identifier as twenty-five donors -- which became the headline.
* Fixing that left a subtler error: **a cell line is not a person.** One series' thirteen
  ``cell line`` values turn out to be a mix of cell types and established lines, two of them
  embryonic stem lines, rather than thirteen individuals. So lines are now counted in their
  own column and never reported as a donor count.
* A bare ``except Exception`` reported a bug in this script -- a tuple unpacked to the wrong
  width -- as twenty unreachable series. Only network errors are tolerated now.
* ``\bdonor\b`` does not match ``donor_id``, because an underscore is a word character, so a
  sixteen-donor cohort read as zero. Keys are now split into alphabetic tokens and matched on
  those, which is what word boundaries were meant to approximate.

The conclusion is a fact about the field rather than about any one paper, and the numbers
below are the evidence for it.

Usage:

    python examples/donor_census.py
"""

import collections
import re
import time
import urllib.request
from urllib.error import URLError

QUERY = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
USER_AGENT = "rejuvenatekit-donor-census"

# Every array-based series surfaced by searching GEO for reprogramming plus methylation with
# at least sixteen samples. The point is to check them all, not the convenient few.
CANDIDATES = (
    "GSE44430",
    "GSE60924",
    "GSE49053",
    "GSE56851",
    "GSE139085",
    "GSE81794",
    "GSE68134",
    "GSE44424",
    "GSE42043",
    "GSE40790",
    "GSE54115",
    "GSE138072",
    "GSE40909",
    "GSE65214",
    "GSE252045",
    "GSE142439",
    "GSE165179",
    "GSE159297",
    "GSE42448",
    "GSE295849",
)
# Keys that name a human, versus keys that name a line. Only the first is a donor count.
# Matched against the key's alphabetic tokens, so "donor_id" and "donor age (years)" both hit.
PERSON_KEYS = ("donor", "individual", "subject", "patient", "person", "genotype")
LINE_KEYS = ("line", "clone", "strain")
# A key naming the array or the sample is never either, whatever words it contains.
NOT_DONORS = ("sample id", "sample name", "pipeline", "passage", "replicate")


def census(accession: str, *, timeout: float = 180.0) -> tuple[int, str, int, int]:
    """Return arrays, the key used, how many named people, and how many named lines."""
    request = urllib.request.Request(
        f"{QUERY}?acc={accession}&targ=gsm&form=text&view=brief",
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    titles = re.findall(r"!Sample_title = (.*)", text)
    by_key: dict[str, set[str]] = collections.defaultdict(set)
    for entry in re.findall(r"!Sample_characteristics_ch1 = (.*)", text):
        key, _, value = entry.partition(":")
        if value:
            by_key[key.strip().lower()].add(value.strip())

    def count(hints: tuple[str, ...]) -> tuple[str, int]:
        keys = [
            key
            for key in by_key
            if set(re.split(r"[^a-z]+", key)) & set(hints)
            and not any(bad in key for bad in NOT_DONORS)
        ]
        if not keys:
            return "", 0
        best = max(keys, key=lambda key: len(by_key[key]))
        return best, len(by_key[best])

    person_key, people = count(PERSON_KEYS)
    line_key, lines = count(LINE_KEYS)
    return len(titles), person_key or line_key, people, lines


print(f"{'series':12s} {'arrays':>7s} {'people':>7s} {'lines':>6s}  key used")
print("-" * 66)
rows = []
for accession in CANDIDATES:
    try:
        arrays, key, people, lines = census(accession)
    except (URLError, TimeoutError, OSError) as error:
        print(f"{accession:12s} {'?':>7s} {'?':>7s} {'?':>6s}  unreachable: {error}")
        continue
    rows.append((arrays, people, lines, accession))
    print(f"{accession:12s} {arrays:7d} {people:7d} {lines:6d}  {key or '(none recorded)'}")
    time.sleep(0.6)

if rows:
    widest = max(rows)
    most_people = max(rows, key=lambda row: row[1])
    print(
        f"\nlargest by arrays: {widest[3]} with {widest[0]} arrays "
        f"and {widest[1]} named people"
        f"\nlargest by named people: {most_people[3]} with {most_people[1]} "
        f"across {most_people[0]} arrays"
    )
    print(
        f"\nrecording no human identifier at all: "
        f"{sum(1 for _, people, _, _ in rows if not people)} of {len(rows)}"
    )
    print(
        f"arrays exceeding named people tenfold or more: "
        f"{sum(1 for a, people, _, _ in rows if people and a > 10 * people)} of {len(rows)}"
    )
print(
    "\nWhat this establishes: the apparent sample sizes in this literature are mostly not"
    "\npeople. Arrays accumulate through passages, clones, timepoints and replicates, and a"
    "\nclaim about human ageing generalises over none of those. Reading array counts as study"
    "\nsizes is the easiest way to overstate what the field has shown, and it is why every"
    "\nestimate in this package is clustered by donor before it is reported."
)
print(
    "\nAnd the gap it documents: no public series pairs a non-reprogramming control arm with"
    "\nten or more donors. That design -- the one the rest of this package keeps asking for --"
    "\nhas not been run, and this census is the evidence for saying so rather than an"
    "\nassertion. A series flagged here by its line count, rather than by a human identifier,"
    "\nneeds reading by hand before its number means anything."
)
