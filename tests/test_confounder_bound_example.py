from __future__ import annotations

import re
import runpy
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest


def test_confounder_bound_example_reports_and_verifies_the_bound(
    capsys: pytest.CaptureFixture[str],
) -> None:
    example = Path(__file__).parents[1] / "examples" / "confounder_bound.py"
    namespace = runpy.run_path(str(example), run_name="confounder_bound_example_test")
    main = cast(Callable[[], None], namespace["main"])

    main()

    output = capsys.readouterr().out

    def reading(pattern: str) -> float:
        found = re.search(pattern, output)
        assert found is not None, output
        return float(found.group(1))

    assert reading(r"retained\s+([-+0-9.]+) y") == pytest.approx(1.0, abs=5e-4)
    assert reading(r"required displacement\s+([0-9.]+)") == pytest.approx(1.058, abs=2e-3)
    assert reading(r"multiple of array noise ([0-9.]+)x") == pytest.approx(3.69, abs=0.01)
    # The bound is a floor: at the bound the reading is gone, just below it survives.
    assert reading(r"at 1\.0x the bound, retained ([-+0-9.]+) y") == pytest.approx(0.0, abs=5e-4)
    assert reading(r"at 0\.9x the bound, retained ([-+0-9.]+) y") == pytest.approx(0.1, abs=5e-4)
    assert "immune cell composition" in output
    assert reading(r"the three span ([0-9.]+)% of the worst case") == pytest.approx(8.8, abs=0.1)
    assert "passes: the erasing direction is larger than the array's own noise" in output
