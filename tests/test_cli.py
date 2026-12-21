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


def reprogramming_inputs(path: Path, seed: int = 11) -> tuple[Path, Path, Path]:
    """A small methylation matrix, sample sheet and clock, with a known answer."""
    random = np.random.default_rng(seed)
    cpgs = [f"cg{index:08d}" for index in range(80)]
    origin = random.uniform(0.3, 0.7, len(cpgs))
    axis = random.normal(0, 0.05, len(cpgs))
    weights = random.normal(0, 0.4, len(cpgs))
    columns: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []
    for index in range(3):
        columns[f"fib{index}"] = origin + random.normal(0, 0.01, len(cpgs))
        rows.append({"sample": f"fib{index}", "role": "axis_origin"})
    for index in range(2):
        columns[f"ipsc{index}"] = origin + axis + random.normal(0, 0.01, len(cpgs))
        rows.append({"sample": f"ipsc{index}", "role": "axis_target"})
    for donor in range(4):
        base = origin + random.normal(0, 0.02, len(cpgs))
        for day in (7, 14):
            for replicate in (1, 2):
                control = f"c{donor}_{day}_{replicate}"
                treated = f"t{donor}_{day}_{replicate}"
                columns[control] = base + random.normal(0, 0.01, len(cpgs))
                columns[treated] = (
                    base + 0.12 * axis - 0.02 * weights + random.normal(0, 0.01, len(cpgs))
                )
                rows.append(
                    {
                        "sample": control,
                        "role": "control;replicate",
                        "unit": f"donor{donor}",
                        "pair": f"{day}_{replicate}",
                        "replicate_group": f"{donor}_{day}",
                    }
                )
                rows.append(
                    {
                        "sample": treated,
                        "role": "treated",
                        "unit": f"donor{donor}",
                        "pair": f"{day}_{replicate}",
                        "duration": day,
                    }
                )
    matrix = path / "methylation.csv"
    pd.DataFrame(columns, index=cpgs).to_csv(matrix)
    sheet = path / "samples.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    clock = path / "clock.csv"
    pd.Series(weights, index=cpgs, name="coefficient").to_csv(clock)
    return matrix, sheet, clock


def test_reprogramming_report_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    matrix, sheet, clock = reprogramming_inputs(tmp_path)
    output = tmp_path / "report.md"
    code = main(
        [
            "reprogramming",
            "--methylation",
            str(matrix),
            "--samples",
            str(sheet),
            "--clock",
            f"Test clock={clock}",
            "--title",
            "unit test",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    report = output.read_text(encoding="utf-8")
    assert "# Rejuvenation versus dedifferentiation: unit test" in report
    assert "Matrix SHA-256" in report
    assert "Contrasts: 16" in report
    assert "Replicate pairs: 8" in report
    assert "## Test clock" in report
    assert "**Retained**" in report
    assert "Axis progress by duration" in report
    assert "Noise budget at 1 array(s) per profile" in report
    assert "Interpretation limits" in report
    # The simulated movement is 0.12 along the axis; the report should recover it.
    progress = next(line for line in report.splitlines() if line.startswith("| Axis progress"))
    assert "+0.1" in progress


def test_reprogramming_report_to_stdout_and_two_clocks(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    matrix, sheet, clock = reprogramming_inputs(tmp_path, seed=13)
    absent = tmp_path / "absent.csv"
    pd.Series([0.1, 0.2], index=["cg99999998", "cg99999999"], name="coefficient").to_csv(absent)
    code = main(
        [
            "reprogramming",
            "--methylation",
            str(matrix),
            "--samples",
            str(sheet),
            "--clock",
            f"Test clock={clock}:0.696:horvath_anti_log",
            "--clock",
            f"Absent clock={absent}",
            "--target-retained-years",
            "-5",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "## Test clock" in printed
    assert "Fewer than two of its CpGs are in the matrix." in printed


def test_reprogramming_report_input_errors(tmp_path: Path) -> None:
    matrix, sheet, clock = reprogramming_inputs(tmp_path, seed=17)

    def run(samples: Path, clock_argument: str | None = None) -> int:
        return main(
            [
                "reprogramming",
                "--methylation",
                str(matrix),
                "--samples",
                str(samples),
                "--clock",
                clock_argument or f"Test clock={clock}",
            ]
        )

    frame = pd.read_csv(sheet)
    bad_role = tmp_path / "bad_role.csv"
    frame.assign(role=frame["role"].replace({"treated": "mystery"})).to_csv(bad_role, index=False)
    assert run(bad_role) == 2

    no_columns = tmp_path / "no_columns.csv"
    pd.DataFrame({"name": ["x"], "kind": ["control"]}).to_csv(no_columns, index=False)
    assert run(no_columns) == 2

    unknown_sample = tmp_path / "unknown.csv"
    pd.concat([frame, pd.DataFrame([{"sample": "ghost", "role": "control"}])]).to_csv(
        unknown_sample, index=False
    )
    assert run(unknown_sample) == 2

    no_axis = tmp_path / "no_axis.csv"
    frame[~frame["role"].isin(["axis_origin", "axis_target"])].to_csv(no_axis, index=False)
    assert run(no_axis) == 2

    orphan = tmp_path / "orphan.csv"
    orphaned = frame.copy()
    orphaned.loc[orphaned["role"] == "treated", "pair"] = "nowhere"
    orphaned.to_csv(orphan, index=False)
    assert run(orphan) == 2

    repeated = tmp_path / "repeated.csv"
    pd.concat([frame, frame.head(1)]).to_csv(repeated, index=False)
    assert run(repeated) == 2

    only_axis = tmp_path / "only_axis.csv"
    frame[frame["role"].isin(["axis_origin", "axis_target"])].to_csv(only_axis, index=False)
    assert run(only_axis) == 2

    singleton = tmp_path / "singleton.csv"
    single = frame.copy()
    single["replicate_group"] = range(len(single))
    single.to_csv(singleton, index=False)
    assert run(singleton) == 2

    assert run(sheet, "no-equals-sign") == 2
    assert run(sheet, f"Missing={tmp_path / 'nope.csv'}") == 2
    assert run(sheet, f"Test clock={clock}:0.0:cube-root") == 2
    empty = tmp_path / "empty_clock.csv"
    pd.Series([1.0], index=["intercept"], name="coefficient").to_csv(empty)
    assert run(sheet, f"Empty={empty}") == 2


def reference_inputs(path: Path, *, spread: float, seed: int = 23) -> tuple[Path, Path]:
    """The reprogramming fixture plus a reference cohort of a chosen age spread."""
    matrix, sheet, _ = reprogramming_inputs(path, seed=seed)
    frame = pd.read_csv(matrix, index_col=0)
    random = np.random.default_rng(seed + 1)
    ageing = random.normal(0, 0.03, frame.shape[0])
    base = frame.iloc[:, 0].to_numpy()
    rows = []
    for index in range(12):
        age = 50.0 + spread * (index / 11 - 0.5)
        name = f"ref{index:02d}"
        frame[name] = np.clip(
            base + (age - 50.0) * ageing + random.normal(0, 0.004, frame.shape[0]), 0.001, 0.999
        )
        rows.append({"sample": name, "role": "reference", "age": age, "individual": name})
    reference_matrix = path / "methylation_reference.csv"
    frame.to_csv(reference_matrix)
    reference_sheet = path / "samples_reference.csv"
    pd.concat([pd.read_csv(sheet), pd.DataFrame(rows)], ignore_index=True).to_csv(
        reference_sheet, index=False
    )
    return reference_matrix, reference_sheet


def test_reprogramming_report_can_fit_its_own_clock(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    matrix, sheet = reference_inputs(tmp_path, spread=20.0)
    code = main(
        [
            "reprogramming",
            "--methylation",
            str(matrix),
            "--samples",
            str(sheet),
            "--fit-clock",
            "--fit-clock-name",
            "in-house clock",
            "--window",
            "40",
            "60",
        ]
    )
    assert code == 0
    report = capsys.readouterr().out
    assert "## Fitted clock: in-house clock" in report
    assert "folds over individuals" in report
    assert "Held-out slope on true age" in report
    assert "Smallest detectable mean shift" in report
    # A clock fitted on a cohort spread across the window should resolve it, and the
    # report must say so in words rather than leaving the reader to compare two numbers.
    assert "it orders the reference individuals in this window by age" in report
    # And the decomposition still runs, under the fitted clock's name.
    assert "| **Retained** |" in report


def test_reprogramming_report_refuses_to_trust_a_narrow_cohort(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    matrix, sheet = reference_inputs(tmp_path, spread=0.4, seed=29)
    code = main(
        [
            "reprogramming",
            "--methylation",
            str(matrix),
            "--samples",
            str(sheet),
            "--fit-clock",
        ]
    )
    assert code == 0
    report = capsys.readouterr().out
    # Either the clock fails to resolve the window, or it attenuates too far to correct.
    assert (
        "cannot order the reference individuals in this window by age" in report
        or "attenuated towards zero" in report
        or "runs backwards or not at all" in report
    )


def test_reprogramming_report_fit_clock_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    matrix, sheet, _clock = reprogramming_inputs(tmp_path, seed=31)
    # Neither a clock file nor a fitted clock.
    assert main(["reprogramming", "--methylation", str(matrix), "--samples", str(sheet)]) == 2
    assert "at least one --clock" in capsys.readouterr().err
    # --fit-clock with no reference rows.
    assert (
        main(
            [
                "reprogramming",
                "--methylation",
                str(matrix),
                "--samples",
                str(sheet),
                "--fit-clock",
            ]
        )
        == 2
    )
    assert "role 'reference'" in capsys.readouterr().err
    # Reference rows without ages.
    reference_matrix, reference_sheet = reference_inputs(tmp_path, spread=20.0, seed=37)
    frame = pd.read_csv(reference_sheet)
    frame.loc[frame["role"] == "reference", "age"] = None
    ageless = tmp_path / "ageless.csv"
    frame.to_csv(ageless, index=False)
    assert (
        main(
            [
                "reprogramming",
                "--methylation",
                str(reference_matrix),
                "--samples",
                str(ageless),
                "--fit-clock",
            ]
        )
        == 2
    )
    assert "needs an 'age' value" in capsys.readouterr().err
