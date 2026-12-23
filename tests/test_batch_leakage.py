"""Holding out subjects is not enough: a shared plate leaks too."""

from __future__ import annotations

import pytest

from rejuvenatekit import assert_axis_excludes_scored_batches


def test_disjoint_batches_pass() -> None:
    assert_axis_excludes_scored_batches(
        {"s1": "plate1", "s2": "plate1", "s3": "plate2"},
        {"s4": "plate3", "s5": "plate4"},
    )


def test_a_shared_plate_is_refused_even_with_disjoint_samples() -> None:
    # no sample appears twice, so the sample-level check would pass
    with pytest.raises(ValueError, match="Holding out subjects is not enough"):
        assert_axis_excludes_scored_batches(
            {"s1": "plate1", "s2": "plate2"},
            {"s3": "plate2", "s4": "plate3"},
        )


def test_the_message_names_the_offending_batch_and_sample_count() -> None:
    with pytest.raises(ValueError) as excinfo:
        assert_axis_excludes_scored_batches(
            {"a1": "chipA"}, {"b1": "chipA", "b2": "chipA", "b3": "chipB"}
        )
    message = str(excinfo.value)
    assert "chipA" in message
    assert "2 scored sample(s)" in message


def test_every_batch_shared_is_refused() -> None:
    with pytest.raises(ValueError, match="2 batch"):
        assert_axis_excludes_scored_batches({"a": "r1", "b": "r2"}, {"c": "r1", "d": "r2"})


def test_empty_scored_set_passes() -> None:
    assert_axis_excludes_scored_batches({"a": "p1"}, {})


def test_name_appears_in_the_error() -> None:
    with pytest.raises(ValueError, match="liver axis"):
        assert_axis_excludes_scored_batches({"a": "p1"}, {"b": "p1"}, name="liver axis")
