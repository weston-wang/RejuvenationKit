from __future__ import annotations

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
    assert "retained                +1.000 y" in output
    assert "required displacement   1.0578" in output
    assert "as a multiple of array noise 3.69x" in output
    # The bound is a floor: at the bound the reading is gone, just below it survives.
    assert "at 1.0x the bound, retained +0.0000 y" in output
    assert "at 0.9x the bound, retained +0.1000 y" in output
    assert "immune cell composition" in output
    assert "the three span 8.8% of the worst case" in output
    assert "passes: the erasing direction is larger than the array's own noise" in output
