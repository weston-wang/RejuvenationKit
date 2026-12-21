"""Adapter for public NIA Interventions Testing Program (ITP) lifespan data.

The ITP tests candidate lifespan-extending compounds in genetically heterogeneous
UM-HET3 mice at three sites (The Jackson Laboratory, University of Michigan and
UT Health San Antonio). Each annual cohort compares several treatment arms with
one control group per site and sex. Individual lifespans are published through
the Mouse Phenome Database (MPD) ITP portal. Cite the ITP and MPD when using
these data.
"""

from __future__ import annotations

import shutil
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

MPD_DOWNLOAD_URL = "https://phenome.jax.org/getcurationfile?id={file_id}&mode=download"
_USER_AGENT = "Mozilla/5.0 (compatible; RejuvenateKit dataset adapter; +https://github.com/weston-wang/RejuvenationKit)"

ITP_LIFESPAN_FILES: dict[str, tuple[int, str]] = {
    "C2004": (834, "4e8d309f146a59c2c6bc03d68b8bf08e01ee789130047aff24b153aaa1bab948"),
    "C2005": (829, "0b17afe4bf172d1fb08dbe382f8f6abdddd2b6172ae5d1cf4b5678415cc1c019"),
    "C2006": (823, "1cac070f8d8c1ad92602bb929ab2f91f75a247fafc76c42067c660306836cd07"),
    "C2007": (804, "7f58576df8966197c49f61aedd8c812305e5a632dfe5416d1ac93275153f6f4d"),
    "C2009": (798, "3e542f236b915bc1b312c8698309193abf39497b5c57c5c81eb5d06708ec5d20"),
    "C2010": (793, "8e273204a62c12c3f70b8b990e52ca4352f5d737977ff4bd9ec19b84c41c75de"),
    "C2011": (787, "509a0c1a30f92ba6f590ec7d669df9b88c44f47692164a7f24e8c83efa4e47e1"),
    "C2012": (768, "87a805da0eb9da9d9bea6ecc3e83a689d422e145abeecbfda5d37f99326a3ef4"),
    "C2013": (762, "e998a849596e53c895c00ca2fb3c85968250767529f1ab23ac56360551da0d57"),
    "C2014": (782, "baaf03bfee266d3fbffc21ae7cb38510ebed8e73042b3d88719d7b424ed42d05"),
    "C2015": (748, "bc0e6f119e950cf35ac67e60cad1df4207cabf7028328840bbe5a54b13e4080a"),
    "C2016": (754, "8c23eb208a1c4dd46b6ce9cee788796a25a2844cbee62e72a7693198cda330df"),
    "C2017": (737, "1f1ab41e6497c92bc926ee9ba63f617a239549745ecd2ceede7932fdbf36dc1f"),
    "C2018": (558, "7f57e5430efea9067f1782a4b8cbdcb752243e3f314f09d8596a7df044314a2d"),
    "C2019": (573, "c3047b7c545460e7e3c98213770c42e7d0ade1ed16f492cc9c7405a7b4d1b798"),
    "C2020": (707, "7b97cd4cd238e8feb18a996ba80f7112fb7e574c3db4204216efcae469e15603"),
    "C2021": (772, "c7b446f23129ff8e14410fb1e5bd626d40171ce4debccbe613a04ebf1b758169"),
}
"""Cohort label to (MPD file id, SHA-256 of the file as retrieved on 2026-12-21)."""


def download_itp_lifespan(cohort: str, destination: Path, *, overwrite: bool = False) -> Path:
    """Download one ITP cohort's lifespan spreadsheet and verify its pinned SHA-256.

    A checksum mismatch raises instead of silently analyzing different data. MPD
    may revise a file; if so, inspect the change before updating the pin.
    """
    if cohort not in ITP_LIFESPAN_FILES:
        raise ValueError(f"unknown ITP cohort {cohort!r}; known: {sorted(ITP_LIFESPAN_FILES)}")
    file_id, expected = ITP_LIFESPAN_FILES[cohort]
    if destination.exists() and not overwrite:
        _verify(destination, expected)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = Request(MPD_DOWNLOAD_URL.format(file_id=file_id), headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        _verify(temporary, expected)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def read_itp_lifespan(path: Path) -> pd.DataFrame:
    """Read an ITP lifespan spreadsheet into a tidy, validated frame.

    Columns: ``cohort``, ``site``, ``sex`` (``"f"``/``"m"``), ``mouse_id``,
    ``group``, ``dose``, ``age_initiation_months``, ``died`` (True for a death,
    False for a mouse removed from study, which is right-censored) and
    ``age_days``.
    """
    raw = pd.read_excel(path)
    raw.columns = [str(column).strip() for column in raw.columns]
    renames = {
        "Rx(ppm)": "dose",
        "age_initiation(mo)": "age_initiation",
        "age(days)": "age",
    }
    raw = raw.rename(columns=renames)
    required = ["cohort", "site", "sex", "id", "group", "dose", "age_initiation", "dead", "age"]
    missing = sorted(set(required).difference(raw.columns))
    if missing:
        raise ValueError(f"ITP file is missing columns: {missing}")
    frame = pd.DataFrame(
        {
            "cohort": raw["cohort"].astype(str),
            "site": raw["site"].astype(str),
            "sex": raw["sex"].astype(str).str.lower(),
            "mouse_id": raw["id"].astype(str),
            "group": raw["group"].astype(str),
            "dose": raw["dose"].astype(str),
            "age_initiation_months": raw["age_initiation"].astype(str),
            "died": raw["dead"].astype(int).astype(bool),
            "age_days": pd.to_numeric(raw["age"], errors="raise").astype(float),
        }
    )
    if frame["mouse_id"].duplicated().any():
        raise ValueError("ITP mouse identifiers must be unique")
    if not frame["sex"].isin(["f", "m"]).all():
        raise ValueError("ITP sex codes must be 'f' or 'm'")
    if (frame["age_days"] <= 0).any():
        raise ValueError("ITP ages must be positive")
    return frame


def _verify(path: Path, expected: str) -> None:
    observed = sha256(path.read_bytes()).hexdigest()
    if observed != expected:
        raise ValueError(f"{path.name} SHA-256 {observed} does not match pinned {expected}")
