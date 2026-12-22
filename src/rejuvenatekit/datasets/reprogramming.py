"""Stream the Gill et al. 2022 partial-reprogramming methylation matrices from GEO.

The two processed matrices are about 530 MB compressed and hold roughly 850,000 probes,
while a clock decomposition needs only the clock's own CpGs. These adapters stream each
file, verify its SHA-256 as the bytes go past, and keep only the requested rows, so a
reanalysis needs a few hundred kilobytes of disk and no manual download.

Series:

* ``GSE165178`` -- continuous Sendai OSKM reprogramming, days 9/11/15, sorted into
  SSEA4+ (reprogramming) and CD13+ (failing to reprogram) fractions of the same well.
* ``GSE165179`` -- maturation-phase transient reprogramming against untreated negative
  controls, plus parental fibroblasts and iPSC lines.
* ``GSE54848`` -- an independent retroviral OSKM reprogramming time course (days 0, 3, 7,
  11, 15, 20, 28, then established iPSC clones and ES lines), used to check whether a
  dedifferentiation axis measured in one dataset transfers to another. GEO holds raw
  signal intensities for this series rather than beta values, so the adapter converts
  them as ``methylated / (methylated + unmethylated + 100)`` while streaming.

Sources: Gill et al., "Multi-omic rejuvenation of human cells by maturation phase
transient reprogramming", eLife 2022, https://doi.org/10.7554/eLife.71624; Ohnuki et al.,
"Dynamic regulation of human endogenous retroviruses mediates factor-induced
reprogramming and differentiation potential", PNAS 2014,
https://doi.org/10.1073/pnas.1413299111
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from urllib.request import Request, urlopen

import pandas as pd

__all__ = [
    "REPROGRAMMING_SERIES",
    "ReprogrammingSeries",
    "download_reprogramming_metadata",
    "download_reprogramming_methylation",
    "read_reprogramming_methylation",
]

_USER_AGENT = (
    "Mozilla/5.0 (compatible; RejuvenateKit dataset adapter; "
    "+https://github.com/weston-wang/RejuvenationKit)"
)


@dataclass(frozen=True)
class ReprogrammingSeries:
    """One GEO series: where its processed matrix lives and what it should hash to.

    ``layout`` is ``"beta"`` for a comma-separated matrix of beta values,
    ``"signal_intensities"`` for GEO's tab-separated unmethylated/methylated/detection
    triplets, which are converted to beta values while streaming, or ``"series_matrix"``
    for a GEO series matrix file, whose variable-length quoted header ends at an
    ``ID_REF`` line and whose columns are GSM accessions. A signal-intensity series also
    pins ``header_rows``, the lines before the first probe, and ``sample_titles``, the
    GSM-to-title mapping, so no second request to GEO is needed and the column names of a
    filtered file are reproducible.
    """

    accession: str
    description: str
    url: str = ""
    sha256: str = ""
    layout: str = "beta"
    parts: tuple[tuple[str, str], ...] = ()
    header_rows: int = 1
    accession_row: bool = True
    sample_titles: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Require exactly one of a single pinned file or a pinned list of parts."""
        single = bool(self.url and self.sha256)
        if single == bool(self.parts):
            raise ValueError(f"{self.accession}: set either url and sha256, or parts, but not both")
        if self.parts and self.layout != "beta_parts":
            raise ValueError(f"{self.accession}: a multi-part series needs layout 'beta_parts'")


REPROGRAMMING_SERIES: dict[str, ReprogrammingSeries] = {
    "continuous": ReprogrammingSeries(
        accession="GSE165178",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165178/suppl/"
            "GSE165178_Matrix_processed_sendai.txt.gz"
        ),
        sha256="2677de395d4ed5da863a0719261fbb365f1fe4d8aaef5b42801761cb1d443430",
        description="Continuous Sendai OSKM reprogramming, SSEA4+ and CD13+ fractions",
    ),
    "transient": ReprogrammingSeries(
        accession="GSE165179",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165179/suppl/"
            "GSE165179_Matrix_processed_transient.txt.gz"
        ),
        sha256="282986b9fcdbf6a897d6fbd32e925b438f4498e90c2e23c6619621d5a3a603e6",
        description="Maturation-phase transient reprogramming, controls, fibroblasts, iPSC",
    ),
    "time_course": ReprogrammingSeries(
        accession="GSE54848",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE54nnn/GSE54848/suppl/"
            "GSE54848_signal_intensities.txt.gz"
        ),
        sha256="922ec498cb73e50d1c0ec1501075d7a8c165988cac0f8605c291e29c9e087dbb",
        description="Independent retroviral OSKM time course, day 0 to 28, iPSC and ES lines",
        layout="signal_intensities",
        header_rows=5,
        sample_titles=(
            ("GSM1345997", "Day0_1"),
            ("GSM1345998", "Day0_2"),
            ("GSM1345999", "Day0_3"),
            ("GSM1346000", "Day3_1"),
            ("GSM1346001", "Day3_2"),
            ("GSM1346002", "Day7_1"),
            ("GSM1346003", "Day7_2"),
            ("GSM1346004", "Day7_3"),
            ("GSM1346005", "Day11_1"),
            ("GSM1346006", "Day11_2"),
            ("GSM1346007", "Day11_3"),
            ("GSM1346008", "Day15_1"),
            ("GSM1346009", "Day15_2"),
            ("GSM1346010", "Day20_1"),
            ("GSM1346011", "Day20_2"),
            ("GSM1346012", "Day28_1"),
            ("GSM1346013", "Day28_2"),
            ("GSM1346014", "Day28_3"),
            ("GSM1346015", "p1_1"),
            ("GSM1346016", "p1_2"),
            ("GSM1346017", "p1_3"),
            ("GSM1346018", "p2_1"),
            ("GSM1346019", "p2_2"),
            ("GSM1346020", "p2_3"),
            ("GSM1346021", "p3_1"),
            ("GSM1346022", "p3_2"),
            ("GSM1346023", "p3_3"),
            ("GSM1346024", "H9_1"),
            ("GSM1346025", "H9_2"),
            ("GSM1346026", "201B7"),
        ),
    ),
    "age_reference": ReprogrammingSeries(
        accession="GSE40279",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE40nnn/GSE40279/matrix/"
            "GSE40279_series_matrix.txt.gz"
        ),
        sha256="1f6ef8b5ce08f9a5f1c09b047b36d1f3342757b6e8e19dce0398581bb76807eb",
        description=(
            "Hannum et al. 2013 whole blood, 656 arrays, ages 19-101, nine plates: an "
            "age-spread reference cohort for fitting a clock and for known-truth checks"
        ),
        layout="series_matrix",
    ),
    "mammalian_reference": ReprogrammingSeries(
        accession="GSE223748",
        description=(
            "Mammalian Methylation Consortium, 15,043 arrays, of which 1,621 are mouse "
            "samples in skin, muscle, liver, lung, spleen and kidney spanning the whole "
            "lifespan, on the SAME platform and normalisation as the in vivo series: the "
            "reference cohort for fitting a mouse clock that tracks age, rather than fitting "
            "one on an experiment's own narrow age window"
        ),
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223748/suppl/"
            "GSE223748_datBetaNormalized.csv.gz"
        ),
        sha256="3580d9d592714bf7fd7d2404d2ca94138496be78528ee70d4ea5b23e5cad29ac",
    ),
    "mrna_transient": ReprogrammingSeries(
        accession="GSE142439",
        description=(
            "Sarkar et al. 2020 transient non-integrative mRNA reprogramming, 16 EPIC "
            "arrays, eight donors paired treated against untreated, four skin fibroblast "
            "and four vein endothelial, chronological ages 47-69, with the authors' own "
            "DNAm age per sample: the only published transient-reprogramming series with "
            "enough donors and published ages to resolve a retained estimate"
        ),
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142439/matrix/"
            "GSE142439_series_matrix.txt.gz"
        ),
        sha256="980876ca79b1db0fe06eaacc9acf3c13956cffd402279e943b44d4c729e42877",
        layout="series_matrix",
    ),
    "insc_conversion": ReprogrammingSeries(
        accession="GSE295849",
        description=(
            "Berg et al. blood-to-induced-neural-stem-cell conversion, 60 EPIC arrays, 12 "
            "donors, each with a day-0 blood baseline and converted timepoints, plus "
            "small-molecule neural progenitors as an independently derived identity "
            "endpoint: the published 'epigenetic de-aging' claim, with enough donors to "
            "resolve the retained component"
        ),
        layout="beta_parts",
        parts=(
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE295nnn/GSE295849/suppl/"
                "GSE295849_Berg_et_al_beta_values_1.txt.gz",
                "c13d9efcb094e57d8f69f819440620de671bd398b45e8c24c29194aa7f228d32",
            ),
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE295nnn/GSE295849/suppl/"
                "GSE295849_Berg_et_al_beta_values_2.txt.gz",
                "4ca091cef1128ddcea24e6c2b349c038ae1de8dc4eb302f7f218304e17479fcd",
            ),
            (
                "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE295nnn/GSE295849/suppl/"
                "GSE295849_Berg_et_al_beta_values_3.txt.gz",
                "fa92b4124a5bd7c69a878ae4557d2def91b1698203fc975fe63003de27640f2d",
            ),
        ),
    ),
    "mouse_in_vivo": ReprogrammingSeries(
        accession="GSE190665",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/GSE190665/suppl/"
            "GSE190665_datBetaNormalized.csv.gz"
        ),
        sha256="52541c7a34e776ddcd97214d86f1a7d11c4f952221401bc3078d6cc695705dde",
        description=(
            "In vivo partial reprogramming in 4F mice: 168 arrays across tissues, "
            "wild-type and 4F animals, treated and untreated, induction up to 7 months"
        ),
    ),
    "blood_reference": ReprogrammingSeries(
        accession="GSE35069",
        url=(
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE35nnn/GSE35069/suppl/"
            "GSE35069_Matrix_signal_intensities.txt.gz"
        ),
        sha256="3d650bcc644c71180cd34ef04f3ad90a365ce9448d1caa9201d0aeac2ab41424",
        description=(
            "Purified blood cell types from six donors, plus whole blood and PBMC from the "
            "same donors: reference profiles for cell-composition directions"
        ),
        layout="signal_intensities",
        header_rows=1,
        accession_row=False,
        sample_titles=(
            ("GSM861635", "WB_1"),
            ("GSM861636", "WB_2"),
            ("GSM861637", "WB_3"),
            ("GSM861638", "WB_4"),
            ("GSM861639", "WB_5"),
            ("GSM861640", "WB_6"),
            ("GSM861641", "PBMC_1"),
            ("GSM861642", "PBMC_2"),
            ("GSM861643", "PBMC_3"),
            ("GSM861644", "PBMC_4"),
            ("GSM861645", "PBMC_5"),
            ("GSM861646", "PBMC_6"),
            ("GSM861647", "Gran_1"),
            ("GSM861648", "Gran_2"),
            ("GSM861649", "Gran_3"),
            ("GSM861650", "Gran_4"),
            ("GSM861651", "Gran_5"),
            ("GSM861652", "Gran_6"),
            ("GSM861653", "CD4+_1"),
            ("GSM861654", "CD4+_2"),
            ("GSM861655", "CD4+_3"),
            ("GSM861656", "CD4+_4"),
            ("GSM861657", "CD4+_5"),
            ("GSM861658", "CD4+_6"),
            ("GSM861659", "CD8+_1"),
            ("GSM861660", "CD8+_2"),
            ("GSM861661", "CD8+_3"),
            ("GSM861662", "CD8+_4"),
            ("GSM861663", "CD8+_5"),
            ("GSM861664", "CD8+_6"),
            ("GSM861665", "CD14+_1"),
            ("GSM861666", "CD14+_2"),
            ("GSM861667", "CD14+_3"),
            ("GSM861668", "CD14+_4"),
            ("GSM861669", "CD14+_5"),
            ("GSM861670", "CD14+_6"),
            ("GSM861671", "CD19+_1"),
            ("GSM861672", "CD19+_2"),
            ("GSM861673", "CD19+_3"),
            ("GSM861674", "CD19+_4"),
            ("GSM861675", "CD19+_5"),
            ("GSM861676", "CD19+_6"),
            ("GSM861677", "CD56+_1"),
            ("GSM861678", "CD56+_2"),
            ("GSM861679", "CD56+_3"),
            ("GSM861680", "CD56+_4"),
            ("GSM861681", "CD56+_5"),
            ("GSM861682", "CD56+_6"),
            ("GSM861683", "Neu_1"),
            ("GSM861684", "Neu_2"),
            ("GSM861685", "Neu_3"),
            ("GSM861686", "Neu_4"),
            ("GSM861687", "Neu_5"),
            ("GSM861688", "Neu_6"),
            ("GSM861689", "Eos_1"),
            ("GSM861690", "Eos_2"),
            ("GSM861691", "Eos_3"),
            ("GSM861692", "Eos_4"),
            ("GSM861693", "Eos_5"),
            ("GSM861694", "Eos_6"),
        ),
    ),
}


def _signal_intensity_rows(
    handle: Iterable[bytes],
    wanted: frozenset[str],
    series: ReprogrammingSeries,
) -> Iterable[str]:
    """Convert GEO signal-intensity triplets to beta values, one CSV line at a time.

    Beta is ``methylated / (methylated + unmethylated + 100)``, the offset being
    Illumina's own convention for stabilising the ratio at low intensity. Raw intensities
    are not normalised, so betas from such a series are comparable within it but should
    not be pooled with a normalised matrix from another.

    Some series name their samples in an accession row above the column labels; others
    only number them, and their order follows the series' sample list. ``accession_row``
    says which, and ``sample_titles`` supplies the names either way.
    """
    titles = dict(series.sample_titles)
    columns: list[str] = []
    for position, raw in enumerate(handle, start=1):
        line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
        if series.accession_row and position == series.header_rows - 1:
            accessions = [item.strip() for item in line.split("\t") if item.strip()]
            columns = [titles.get(item, item) for item in accessions]
            yield "ID_REF," + ",".join(columns) + "\n"
            continue
        if position == series.header_rows:
            if not series.accession_row:
                triplets = (len(line.split("\t")) - 1) // 3
                if triplets != len(series.sample_titles):
                    raise ValueError(
                        f"{series.accession} has {triplets} sample columns but "
                        f"{len(series.sample_titles)} pinned titles"
                    )
                columns = [title for _, title in series.sample_titles]
                yield "ID_REF," + ",".join(columns) + "\n"
            continue
        if position < series.header_rows:
            continue
        fields = line.split("\t")
        probe = fields[0]
        if probe not in wanted:
            continue
        values = []
        for index in range(len(columns)):
            try:
                unmethylated = float(fields[1 + index * 3])
                methylated = float(fields[2 + index * 3])
            except (IndexError, ValueError):
                values.append("")
                continue
            total = methylated + unmethylated + 100
            values.append(f"{methylated / total:.6f}" if total > 0 else "")
        yield probe + "," + ",".join(values) + "\n"


def _filtered_rows(handle: Iterable[bytes], wanted: frozenset[str]) -> Iterable[str]:
    header = True
    for raw in handle:
        line = raw.decode("utf-8", errors="strict")
        if header:
            header = False
            yield line
            continue
        probe = line.split(",", 1)[0].strip().strip('"')
        if probe in wanted:
            yield line


def _series_matrix_rows(handle: Iterable[bytes], wanted: frozenset[str]) -> Iterable[str]:
    """Filter a GEO series matrix, whose header length is not known in advance.

    The header runs to a line beginning ``"ID_REF"``, however many ``!Series_`` and
    ``!Sample_`` lines precede it, so it is found rather than counted. Values are
    tab-separated and quoted; a probe whose beta value is missing for any sample is
    dropped, because a clock fitted on partially missing rows is not reproducible.
    """
    started = False
    for raw in handle:
        line = raw.decode("utf-8", errors="strict").rstrip("\r\n")
        if not started:
            if line.startswith('"ID_REF"') or line.startswith("ID_REF"):
                started = True
                fields = [item.strip().strip('"') for item in line.split("\t")]
                yield "ID_REF," + ",".join(fields[1:]) + "\n"
            continue
        if line.startswith("!"):
            continue
        fields = [item.strip().strip('"') for item in line.split("\t")]
        if fields[0] not in wanted:
            continue
        values = fields[1:]
        if any(value in ("", "null", "NA", "NaN") for value in values):
            continue
        yield fields[0] + "," + ",".join(values) + "\n"


class _HashingReader(io.RawIOBase):
    """Wrap a stream so the SHA-256 of everything read is available afterwards."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        self._digest.update(chunk)
        return chunk

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        chunk = self.read(len(buffer))
        buffer[: len(chunk)] = chunk
        return len(chunk)

    @property
    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def _multipart_columns(
    series: ReprogrammingSeries,
    wanted: frozenset[str],
    *,
    verify_checksum: bool,
    timeout: float,
) -> tuple[list[str], dict[str, list[str]]]:
    """Stream every part of a split series and join the kept probes across them.

    GEO sometimes ships one matrix as several files, each carrying a disjoint block of
    columns for the same probes. Each part is streamed and hashed on its own, and only the
    requested probes are retained, so the full set -- hundreds of megabytes -- is never
    stored. A probe missing from any part is dropped rather than padded, since a short row
    would silently misalign every column after the gap.

    One wrinkle the format forces: a part written by R's ``write.table`` may carry a
    trailing empty header field, so the header can be one longer than the data. Taking the
    non-empty header names and reading exactly that many values keeps the two aligned; the
    alternative, trusting the header length, shifts every sample label in that part by one.
    """
    names: list[str] = []
    values: dict[str, list[str]] = {}
    for url, expected in series.parts:
        request = Request(url, headers={"User-Agent": _USER_AGENT})
        with urlopen(request, timeout=timeout) as response:
            reader = _HashingReader(response)
            with gzip.GzipFile(fileobj=reader) as unzipped:
                stream = io.TextIOWrapper(unzipped, encoding="utf-8", errors="replace")
                header = [
                    field.strip('"').strip() for field in stream.readline().rstrip("\n").split("\t")
                ]
                columns = [field for field in header if field]
                for line in stream:
                    fields = line.rstrip("\n").split("\t")
                    probe = fields[0].strip('"')
                    if probe in wanted:
                        values.setdefault(probe, []).extend(fields[1 : len(columns) + 1])
            digest = reader.hexdigest
        if verify_checksum and digest != expected:
            raise ValueError(
                f"{series.accession} part checksum mismatch: expected {expected}, got {digest}"
            )
        names.extend(columns)
    width = len(names)
    return names, {probe: row for probe, row in values.items() if len(row) == width}


def download_reprogramming_methylation(
    arm: str,
    cpgs: Sequence[str],
    destination: Path,
    *,
    verify_checksum: bool = True,
    timeout: float = 600.0,
) -> Path:
    """Stream one series' processed matrix and write only ``cpgs`` to ``destination``.

    The full file is never stored. Its SHA-256 is computed from the streamed bytes and
    compared with the pinned value, which fails the download if GEO reprocesses the
    series. Pass ``verify_checksum=False`` to accept a changed upstream file knowingly.
    """
    if arm not in REPROGRAMMING_SERIES:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(REPROGRAMMING_SERIES)}")
    if not cpgs:
        raise ValueError("at least one CpG identifier is required")
    series = REPROGRAMMING_SERIES[arm]
    wanted = frozenset(cpgs)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    if series.parts:
        names, rows_by_probe = _multipart_columns(
            series, wanted, verify_checksum=verify_checksum, timeout=timeout
        )
        if not rows_by_probe:
            raise ValueError(f"none of the requested CpGs are present in {series.accession}")
        with partial.open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["ID_REF", *names])
            for probe in sorted(rows_by_probe):
                writer.writerow([probe, *rows_by_probe[probe]])
        shutil.move(str(partial), str(destination))
        return destination
    request = Request(series.url, headers={"User-Agent": _USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        reader = _HashingReader(response)
        with gzip.GzipFile(fileobj=reader) as unzipped, partial.open("w") as output:
            rows = 0
            readers = {
                "signal_intensities": lambda: _signal_intensity_rows(unzipped, wanted, series),
                "series_matrix": lambda: _series_matrix_rows(unzipped, wanted),
            }
            lines = readers.get(series.layout, lambda: _filtered_rows(unzipped, wanted))()
            for line in lines:
                output.write(line)
                rows += 1
        digest = reader.hexdigest
    if verify_checksum and digest != series.sha256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"{series.accession} checksum mismatch: expected {series.sha256}, got {digest}"
        )
    if rows < 2:
        partial.unlink(missing_ok=True)
        raise ValueError(f"none of the requested CpGs are present in {series.accession}")
    shutil.move(str(partial), str(destination))
    return destination


_GEO_QUERY = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"


def download_reprogramming_metadata(arm: str, *, timeout: float = 120.0) -> pd.DataFrame:
    """Fetch one series' per-sample annotation from GEO as a tidy frame.

    Returns one row per sample with its accession, its title, the matrix column it
    corresponds to, and one column per ``Sample_characteristics`` key the series uses --
    for the mouse series, genotype, condition, duration of treatment, age and sex, plus the
    tissue and organism, which GEO records as the sample's source name rather than as a
    characteristic.

    Annotation is fetched rather than pinned because it is small, it is what changes when
    a submitter corrects a label, and a stale copy of it is worse than no copy: a mislabelled
    treatment arm is not a failure anyone notices in the arithmetic.

    The matrix column is derived from the sample title where that title ends in a chip
    position, which is how this series names its columns (``X<chip>_R01C01``).
    """
    if arm not in REPROGRAMMING_SERIES:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(REPROGRAMMING_SERIES)}")
    series = REPROGRAMMING_SERIES[arm]
    query = f"{_GEO_QUERY}?acc={series.accession}&targ=gsm&form=text&view=brief"
    request = Request(query, headers={"User-Agent": _USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    rows: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("^SAMPLE"):
            if current:
                rows.append(current)
            current = {"accession": line.split("=", 1)[1].strip()}
        elif line.startswith("!Sample_title"):
            current["title"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_supplementary_file"):
            # Some series name their matrix columns by chip position but carry that
            # position only in the raw file names, not in the sample title.
            current.setdefault("supplementary_file", line.split("=", 1)[1].strip())
        elif line.startswith("!Sample_source_name"):
            # GEO puts the tissue here rather than in the characteristics for many series.
            current["tissue"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_organism"):
            current["organism"] = line.split("=", 1)[1].strip()
        elif line.startswith("!Sample_characteristics"):
            value = line.split("=", 1)[1].strip()
            key, _, content = value.partition(":")
            if content:
                current[key.strip().lower().replace(" ", "_")] = content.strip()
    if current:
        rows.append(current)
    if not rows:
        raise ValueError(f"GEO returned no samples for {series.accession}")
    frame = pd.DataFrame(rows)
    if series.parts and "supplementary_file" in frame.columns:
        # A split series is written straight from the array software, so its columns are
        # bare chip positions, taken here from the raw file names rather than the titles.
        positions = frame["supplementary_file"].str.extract(r"(\d{10,}_R\d\dC\d\d)")[0]
        frame["column"] = positions
    elif "title" in frame.columns:
        positions = frame["title"].str.extract(r"(\d{10,}_R\d\dC\d\d)$")[0]
        frame["column"] = ("X" + positions).where(positions.notna())
    # A series whose titles carry no chip position names its matrix columns by accession,
    # so fall back to that rather than leaving the join key empty.
    if "accession" in frame.columns:
        column = frame.get("column")
        frame["column"] = (
            frame["accession"] if column is None else column.fillna(frame["accession"])
        )
    return frame


def read_reprogramming_methylation(path: Path) -> pd.DataFrame:
    """Read a filtered matrix as a CpG-by-sample frame, dropping detection p-values."""
    frame = pd.read_csv(path, index_col=0)
    keep = [column for column in frame.columns if not str(column).startswith("Detection")]
    if not keep:
        raise ValueError(f"{path} holds no methylation columns")
    return frame.loc[:, keep].astype(float)
