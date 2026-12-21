from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rejuvenatekit.cli import main


def lifespan_csv(path: Path, seed: int = 0) -> Path:
    random = np.random.default_rng(seed)
    rows = []
    for group, scale in (("Control", 850.0), ("GeneA", 1000.0)):
        for sex in ("f", "m"):
            for site in ("A", "B"):
                for cage in range(3):
                    for lifetime in random.weibull(2, 4) * scale:
                        rows.append(
                            {
                                "group": group,
                                "sex": sex,
                                "site": site,
                                "cage": f"{group}{sex}{site}{cage}",
                                "age_days": lifetime,
                                "died": "dead",
                            }
                        )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_lifespan_report_end_to_end(tmp_path: Path) -> None:
    csv = lifespan_csv(tmp_path / "study.csv")
    output = tmp_path / "report.md"
    code = main(
        [
            "lifespan",
            str(csv),
            "--strata",
            "site",
            "--cluster",
            "cage",
            "--by",
            "sex",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    text = output.read_text(encoding="utf-8")
    assert "Input SHA-256" in text
    assert "### sex = f" in text and "### sex = m" in text
    assert "| GeneA - Control |" in text
    assert "cage bootstrap" in text


def test_lifespan_report_fixed_horizon_and_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv = lifespan_csv(tmp_path / "study.csv")
    assert main(["lifespan", str(csv), "--horizon", "700"]) == 0
    printed = capsys.readouterr().out
    assert "fixed by the user at 700" in printed
    assert "### All animals (horizon 700)" in printed


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--control", "Placebo"], "control group 'Placebo' not found"),
        (["--strata", "clinic"], "missing columns"),
    ],
)
def test_lifespan_report_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    csv = lifespan_csv(tmp_path / "study.csv")
    assert main(["lifespan", str(csv), *arguments]) == 2
    assert message in capsys.readouterr().err


def test_event_values_must_be_recognized(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "bad.csv"
    pd.DataFrame(
        {"group": ["Control", "A"], "age_days": [1.0, 2.0], "died": ["maybe", "dead"]}
    ).to_csv(path, index=False)
    assert main(["lifespan", str(path)]) == 2
    assert "unrecognized event values" in capsys.readouterr().err
