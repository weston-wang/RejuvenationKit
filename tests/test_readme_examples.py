"""Execute every Python code block in README.md and check its documented outputs."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)


@pytest.mark.parametrize("block", BLOCKS, ids=[f"block{index}" for index in range(len(BLOCKS))])
def test_readme_block_runs_and_matches_its_documented_output(block: str) -> None:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(block, str(README), "exec"), {})
    printed = output.getvalue()
    # A comment on a print(...) line documents that line's output: every number in it
    # must appear in what the block actually printed.
    for line in block.splitlines():
        if "print(" in line and "#" in line:
            comment = line.split("#", 1)[1]
            for number in re.findall(r"-?\d+(?:\.\d+)?", comment):
                assert number in printed, f"README claims {number}, but printed {printed!r}"


def test_readme_has_examples() -> None:
    assert len(BLOCKS) >= 2
