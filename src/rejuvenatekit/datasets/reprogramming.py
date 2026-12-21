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

Source: Gill et al., "Multi-omic rejuvenation of human cells by maturation phase
transient reprogramming", eLife 2022, https://doi.org/10.7554/eLife.71624
"""

from __future__ import annotations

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
    "download_reprogramming_methylation",
    "read_reprogramming_methylation",
]

_USER_AGENT = (
    "Mozilla/5.0 (compatible; RejuvenateKit dataset adapter; "
    "+https://github.com/weston-wang/RejuvenationKit)"
)


@dataclass(frozen=True)
class ReprogrammingSeries:
    """One GEO series: where its processed matrix lives and what it should hash to."""

    accession: str
    url: str
    sha256: str
    description: str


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
}


def _filtered_rows(handle: Iterable[bytes], wanted: frozenset[str]) -> Iterable[str]:
    header = True
    for raw in handle:
        line = raw.decode("utf-8", errors="strict")
        if header:
            header = False
            yield line
            continue
        probe = line.split(",", 1)[0]
        if probe in wanted:
            yield line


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
    request = Request(series.url, headers={"User-Agent": _USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        reader = _HashingReader(response)
        with gzip.GzipFile(fileobj=reader) as unzipped, partial.open("w") as output:
            rows = 0
            for line in _filtered_rows(unzipped, wanted):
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


def read_reprogramming_methylation(path: Path) -> pd.DataFrame:
    """Read a filtered matrix as a CpG-by-sample frame, dropping detection p-values."""
    frame = pd.read_csv(path, index_col=0)
    keep = [column for column in frame.columns if not str(column).startswith("Detection")]
    if not keep:
        raise ValueError(f"{path} holds no methylation columns")
    return frame.loc[:, keep].astype(float)
