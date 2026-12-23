"""Tests for whole-regimen scoring on top of the pair model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.stack import StackScorer, StackSearch

FIXTURE = Path(__file__).parent / "data" / "synergy_catalog"


@pytest.fixture(scope="module")
def scorer() -> StackScorer:
    agents = load_agents(FIXTURE / "entries.json", FIXTURE / "data")
    return StackScorer(SynergyModel(agents, draws=4, seed=1, gain=0.5))


def test_single_agent_stack_matches_the_pair_model(scorer: StackScorer) -> None:
    """A stack of one is the agent alone, so the two code paths must agree."""
    agent_id = next(iter(sorted(scorer.model.agents)))
    assert np.allclose(scorer.benefit((agent_id,)), scorer.model.benefit_of(agent_id))


def test_benefit_is_order_independent(scorer: StackScorer) -> None:
    """A regimen is a set: the order the agents are listed in cannot matter."""
    ids = tuple(sorted(scorer.model.agents))[:3]
    assert np.allclose(scorer.benefit(ids), scorer.benefit(tuple(reversed(ids))))


def test_departure_is_benefit_minus_the_singles(scorer: StackScorer) -> None:
    """The reported departure is exactly the stack minus the sum of its parts."""
    ids = tuple(sorted(scorer.model.agents))[:3]
    prediction = scorer.predict(ids)
    singles = np.median(
        np.sum(np.stack([scorer.model.benefit_of(agent_id) for agent_id in ids]), axis=0)
    )
    assert prediction.additive_median == pytest.approx(float(singles), abs=1e-9)
    # The departure is summarised per draw and then taken at the median, which is not the
    # difference of the two medians; the identity to check is the one per draw.
    per_draw = scorer.benefit(ids) - np.sum(
        np.stack([scorer.model.benefit_of(agent_id) for agent_id in ids]), axis=0
    )
    assert prediction.departure_median == pytest.approx(float(np.median(per_draw)), abs=1e-9)


def test_duplicated_agent_cannot_pay_twice(scorer: StackScorer) -> None:
    """Listing one agent twice is still one agent, which is the saturation case."""
    agent_id = next(iter(sorted(scorer.model.agents)))
    assert np.allclose(scorer.benefit((agent_id, agent_id)), scorer.benefit((agent_id,)))


def test_search_returns_one_stack_per_size(scorer: StackScorer) -> None:
    """The beam search reports its best stack at each depth it reached."""
    search = StackSearch(scorer, beam_width=4)
    pool = tuple(sorted(scorer.model.agents))[:6]
    results = search.search(max_size=3, pool=pool)
    assert [prediction.size for prediction in results] == list(range(1, len(results) + 1))
    assert all(result.benefit_low <= result.benefit_median for result in results)


def test_leave_one_out_covers_every_agent(scorer: StackScorer) -> None:
    """The marginal table drops each agent in turn, best contributor first."""
    search = StackSearch(scorer)
    ids = tuple(sorted(scorer.model.agents))[:3]
    rows = search.marginal_table(ids)
    assert {agent_id for agent_id, _ in rows} == set(ids)
    assert rows == sorted(rows, key=lambda row: row[1], reverse=True)


def test_harm_adds_across_agents_on_one_channel() -> None:
    """Benefit saturates in the network; harm on one organ must not."""
    from rejuvenatekit.synergy.risk import RiskProfile, stack_harm

    profiles = {
        "a": RiskProfile("a", "A", {"hepatic": 0.6}),
        "b": RiskProfile("b", "B", {"hepatic": 0.6}),
    }
    alone, _ = stack_harm(("a",), profiles)
    both, channels = stack_harm(("a", "b"), profiles)
    assert both == pytest.approx(2 * alone)
    assert channels["hepatic"] == pytest.approx(1.2)


def test_a_denied_hazard_is_not_counted() -> None:
    """Safety text is mostly negative, so a denial must not read as a hazard."""
    from rejuvenatekit.synergy.risk import _asserted

    assert _asserted("the liver enzyme alp rose in 11 of 20 dogs", "liver")
    assert not _asserted("no toxic dose was found and the liver was unaffected", "liver")
    assert _asserted("no lethal dose is known, but liver injury is reported", "liver")


def test_exposure_rescue_only_loads_an_agent_with_a_ceiling() -> None:
    """A rescue pushes an agent towards its own ceiling; with no ceiling there is none."""
    from rejuvenatekit.synergy.risk import RiskProfile, stack_harm

    with_ceiling = {"a": RiskProfile("a", "A", {"hepatic": 0.6}, dose_margin_stated=True)}
    without = {"a": RiskProfile("a", "A", {"hepatic": 0.6})}
    rescued, _ = stack_harm(("a",), with_ceiling, {"a": 1.8})
    flat, _ = stack_harm(("a",), with_ceiling, {"a": 1.0})
    assert rescued > flat
    assert stack_harm(("a",), without, {"a": 1.8})[0] == pytest.approx(
        stack_harm(("a",), without, {"a": 1.0})[0]
    )


def test_net_score_subtracts_harm(scorer: StackScorer) -> None:
    """With no harm layer the net score is the benefit, and with one it is lower."""
    from rejuvenatekit.synergy.risk import RiskProfile

    agent_id = next(iter(sorted(scorer.model.agents)))
    assert np.allclose(scorer.net((agent_id,)), scorer.benefit((agent_id,)))
    risky = StackScorer(
        scorer.model,
        risk={agent_id: RiskProfile(agent_id, "A", {"hepatic": 0.6})},
        harm_weight=0.1,
    )
    assert float(np.median(risky.net((agent_id,)))) < float(np.median(risky.benefit((agent_id,))))
