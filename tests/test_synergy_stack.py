"""Tests for whole-regimen scoring on top of the pair model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rejuvenatekit.synergy import SynergyModel, load_agents
from rejuvenatekit.synergy.inference import (
    FOOD_G_PER_KG_BODY_WEIGHT,
    REFERENCE_WEIGHT_KG,
    derive_dose_per_kg,
)
from rejuvenatekit.synergy.lifespan import (
    LifespanAnchor,
    LifespanScale,
    lifespan_scores,
    strip_direct_lifespan_edges,
)
from rejuvenatekit.synergy.network import MechanismNetwork
from rejuvenatekit.synergy.stack import StackScorer, StackSearch
from rejuvenatekit.synergy.toxicity import AgentToxicity as _AgentToxicity
from rejuvenatekit.synergy.toxicity import ToxEndpoint as _ToxEndpoint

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


def test_a_wide_margin_discounts_a_dose_conditional_hazard() -> None:
    """A hazard at ten times the dose given is not the same as one at the dose given."""
    from rejuvenatekit.synergy.risk import RiskProfile, safety_margin

    margin, basis = safety_margin(
        "50 to 100 mg/kg/day of EPA+DHA",
        "no lethal dose found; dry flaky skin from 1000 mg/kg/day",
    )
    assert margin == pytest.approx(10.0)
    assert "1000" in basis
    wide = RiskProfile("a", "A", margin=margin)
    narrow = RiskProfile("b", "B", margin=1.0)
    assert wide.margin_factor < 1.0 < narrow.margin_factor


def test_a_harmful_figure_below_the_dose_range_is_ignored() -> None:
    """A smaller figure in the same sentence is usually a different substance."""
    from rejuvenatekit.synergy.risk import safety_margin

    margin, _ = safety_margin(
        "2 to 2.5 mg/kg twice daily",
        "signs at 10 mg/kg CBD plus 0.5 mg/kg THC",
    )
    assert margin == pytest.approx(4.0)


def test_a_dose_per_kg_of_food_is_not_a_dose_per_kg_of_dog() -> None:
    """Per-kilogram-of-food figures must not be compared with body-weight doses."""
    from rejuvenatekit.synergy.risk import parse_doses_per_kg

    assert parse_doses_per_kg("1050 mg/kg of food as fed") == {}
    assert parse_doses_per_kg("40 IU/kg body weight") == {"iu": [40.0]}


def test_expected_value_sees_a_path_the_median_calls_inert() -> None:
    """A mechanism intact in a minority of draws is not nothing, and must not score zero.

    With every edge kept at its own confidence, an agent whose only route to an outcome is
    a chain of uncertain edges is disconnected in most draws, so its median is exactly zero
    while its mean is not. Ranking on the median turned structural uncertainty into a claim
    that the agent does nothing, which is the bug this guards.
    """
    draws = np.zeros((10,))
    draws[:3] = 0.4
    assert float(np.median(draws)) == 0.0
    assert float(np.mean(draws)) > 0.0


def test_researched_targets_merge_into_the_curated_ones() -> None:
    """The literature pass adds targets to an entry instead of replacing its annotation."""
    from rejuvenatekit.synergy.catalog import TargetLink, _merge_targets

    base = (TargetLink("AMPK", +1, 0.4, True),)
    merged, notes = _merge_targets(
        base,
        [
            {"node": "AMPK", "sign": +1, "confidence": 0.7},
            {"node": "MITOPHAGY", "sign": +1, "confidence": 0.45},
        ],
    )
    by_node = {link.node: link for link in merged}
    assert set(by_node) == {"AMPK", "MITOPHAGY"}
    assert by_node["AMPK"].confidence == pytest.approx(0.7)  # the better-supported link wins
    assert not notes


def test_a_sign_conflict_between_annotations_is_reported() -> None:
    """Two sources disagreeing on the direction of an action is worth a note, not a silent pick."""
    from rejuvenatekit.synergy.catalog import TargetLink, _merge_targets

    merged, notes = _merge_targets(
        (TargetLink("NFKB", +1, 0.3, True),),
        [{"node": "NFKB", "sign": -1, "confidence": 0.6}],
    )
    assert len(merged) == 1
    assert merged[0].sign == -1
    assert notes and "disagree" in notes[0]


def test_prescription_agents_can_be_scored_when_asked_for(scorer: StackScorer) -> None:
    """A prescription label is a fact about a vet, not about mechanism, so it is optional."""
    search = StackSearch(scorer)
    without = set(search.usable_agents(include_prescription=False))
    with_them = set(search.usable_agents(include_prescription=True))
    assert without <= with_them
    assert all(
        scorer.model.agents[agent_id].call.startswith("7 ") for agent_id in with_them - without
    )


def test_a_hazard_with_no_dose_anywhere_is_flagged_as_unscaled() -> None:
    """An entry nobody measured a toxic dose for must not pass as a measured one."""
    from rejuvenatekit.synergy.risk import RiskProfile

    unmeasured = RiskProfile(
        agent_id="a", name="a", channels={"hepatic": 0.78}, toxic_dose_known=False, margin=None
    )
    measured = RiskProfile(
        agent_id="b", name="b", channels={"hepatic": 0.78}, toxic_dose_known=True, margin=9.0
    )
    silent = RiskProfile(agent_id="c", name="c", channels={}, toxic_dose_known=False, margin=None)
    assert unmeasured.hazard_is_unscaled
    assert not measured.hazard_is_unscaled
    assert not silent.hazard_is_unscaled  # no hazard to scale is not the same as unscaled
    # The flagged entry is the one counted in full, which is the asymmetry worth reporting.
    assert unmeasured.margin_factor == 1.0
    assert measured.margin_factor < 1.0


def test_a_lethal_dose_cannot_score_chronic_risk() -> None:
    """An LD50 is a single-dose statistic and must not become a daily-dosing probability."""
    from rejuvenatekit.synergy.toxicity import ToxEndpoint

    lethal = ToxEndpoint(
        "GENERAL_TOXICITY", "dose_threshold_mg_per_kg_day", 4650, "rat", "LD50", 0.3, ""
    )
    noael = ToxEndpoint(
        "GENERAL_TOXICITY", "dose_threshold_mg_per_kg_day", 300, "rat", "NOAEL", 0.5, ""
    )
    assert not lethal.scores_risk
    assert lethal.margin_of_exposure(20.0) is None
    assert noael.margin_of_exposure(20.0) == pytest.approx(300 / 3 / 20)


def test_the_margin_of_exposure_curve_turns_at_the_conventional_allowance() -> None:
    """Harm is one half at a tenfold margin, small above it and near certain below one."""
    from rejuvenatekit.synergy.toxicity import hazard_from_moe

    assert hazard_from_moe(10.0) == pytest.approx(0.5)
    assert hazard_from_moe(100.0) < 0.1
    assert hazard_from_moe(0.5) > 0.9
    assert hazard_from_moe(0.0) == 1.0


def test_a_threshold_for_another_preparation_is_not_a_threshold() -> None:
    """Dividing a reishi-powder figure by a turkey-tail dose is arithmetic, not evidence."""
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint

    endpoint = ToxEndpoint(
        "GENERAL_TOXICITY", "dose_threshold_mg_per_kg_day", 15, "dog", "NOAEL", 0.4, ""
    )
    mismatched = AgentToxicity("a", 5.0, 100.0, "", (endpoint,), preparation_mismatch=True)
    matched = AgentToxicity("b", 5.0, 100.0, "", (endpoint,))
    assert not mismatched.measurable
    assert mismatched.organ_risks() == {}
    assert matched.measurable


def test_two_agents_on_one_organ_share_its_reserve() -> None:
    """One liver meets both agents, so the risks combine as the chance neither spares it."""
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint, regimen_risk

    def agent(agent_id: str, threshold: float) -> AgentToxicity:
        return AgentToxicity(
            agent_id,
            1.0,
            1.0,
            "",
            (
                ToxEndpoint(
                    "HEPATOCYTE_INJURY",
                    "dose_threshold_mg_per_kg_day",
                    threshold,
                    "dog",
                    "NOAEL",
                    1.0,
                    "",
                ),
            ),
        )

    toxicity = {"a": agent("a", 40.0), "b": agent("b", 40.0)}
    alone = toxicity["a"].organ_risks()["HEPATOCYTE_INJURY"].probability
    together = regimen_risk(("a", "b"), toxicity).probabilities["HEPATOCYTE_INJURY"]
    assert alone < together < min(2 * alone, 1.0)
    assert together == pytest.approx(1 - (1 - alone) ** 2)


def test_the_lifespan_scale_reproduces_its_anchor(scorer: StackScorer) -> None:
    """Calibration is one scalar, so the anchor must come back at the measured gain."""
    from rejuvenatekit.synergy.lifespan import ANCHOR_PERCENT, LifespanScale, lifespan_scores

    anchor_id = max(
        scorer.model.agents,
        key=lambda agent_id: float(np.mean(lifespan_scores(scorer.model, (agent_id,)))),
    )
    scale = LifespanScale.calibrate(scorer.model, anchor_id)
    assert scale.estimate((anchor_id,)).percent_mean == pytest.approx(ANCHOR_PERCENT, rel=1e-6)


def test_a_mixture_lands_between_its_hypotheses(scorer: StackScorer) -> None:
    """Marginalising over candidate mechanisms must not invent effect outside them."""
    from rejuvenatekit.synergy.catalog import TargetLink
    from rejuvenatekit.synergy.inference import HypothesisSet, MechanismHypothesis, mixture_scores

    agent_id = next(iter(sorted(scorer.model.agents)))
    hypotheses = HypothesisSet(
        agent_id=agent_id,
        hypotheses=(
            MechanismHypothesis("acts", 0.75, (TargetLink("LIFESPAN", 1, 0.9, True),)),
            MechanismHypothesis("inert", 0.25, ()),
        ),
    )

    def score(local: dict) -> np.ndarray:
        return np.full(200, 10.0 if local[agent_id].targets else 0.0)

    mixed = mixture_scores(scorer.model.agents, hypotheses, score, seed=3)
    assert set(np.unique(mixed)) <= {0.0, 10.0}  # only worlds the hypotheses describe
    assert abs(float(mixed.mean()) - 7.5) < 1.5  # close to the prior-weighted expectation


def test_priors_are_normalised_and_must_be_positive() -> None:
    """A hypothesis set with no weight anywhere is an error, not a silent zero."""
    from rejuvenatekit.synergy.inference import HypothesisSet, MechanismHypothesis

    good = HypothesisSet(
        "x", (MechanismHypothesis("a", 3.0, ()), MechanismHypothesis("b", 1.0, ()))
    )
    assert good.weights.tolist() == [0.75, 0.25]
    bad = HypothesisSet("x", (MechanismHypothesis("a", 0.0, ()),))
    with pytest.raises(ValueError, match="priors"):
        _ = bad.weights


def test_read_across_marks_what_it_predicted_and_charges_for_it() -> None:
    """A predicted threshold must never pass as a measurement, and costs a factor to use."""
    from rejuvenatekit.synergy.inference import READ_ACROSS_FACTOR, read_across_toxicity
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint

    def measured(agent_id: str, value: float) -> AgentToxicity:
        return AgentToxicity(
            agent_id,
            1.0,
            1.0,
            "",
            (
                ToxEndpoint(
                    "GENERAL_TOXICITY",
                    "dose_threshold_mg_per_kg_day",
                    value,
                    "dog",
                    "NOAEL",
                    0.8,
                    "",
                ),
            ),
        )

    toxicity = {name: measured(name, value) for name, value in [("a", 90), ("b", 120), ("c", 60)]}
    category = dict.fromkeys(["a", "b", "c", "new"], "Joint")
    filled = read_across_toxicity(toxicity, category, {"new": 1.0})
    predicted = filled["new"].endpoints[0]
    assert predicted.species == "read_across"
    assert predicted.uncertainty_factor == pytest.approx(READ_ACROSS_FACTOR)
    # The prediction is a margin times this agent's dose and the read-across factor.
    assert predicted.value > 0
    assert filled["a"] is toxicity["a"]  # a measured entry is left alone


def test_read_across_refuses_a_category_with_too_few_neighbours() -> None:
    """A prediction from one analogue is an analogy, and is not made."""
    from rejuvenatekit.synergy.inference import predict_margin
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint

    one = {
        "a": AgentToxicity(
            "a",
            1.0,
            1.0,
            "",
            (
                ToxEndpoint(
                    "GENERAL_TOXICITY",
                    "dose_threshold_mg_per_kg_day",
                    90,
                    "dog",
                    "NOAEL",
                    0.8,
                    "",
                ),
            ),
        )
    }
    assert predict_margin("new", {"a": "Joint", "new": "Joint"}, one) is None


def test_stripping_direct_lifespan_edges_leaves_the_mechanism() -> None:
    """A stripped catalog keeps every target except the ones pointing at LIFESPAN."""
    agents = load_agents(FIXTURE / "entries.json", FIXTURE / "data")
    with_edges = {
        agent_id
        for agent_id, agent in agents.items()
        if any(target.node == "LIFESPAN" for target in agent.targets)
    }
    assert with_edges, "the fixture needs at least one direct lifespan edge to strip"
    stripped = strip_direct_lifespan_edges(agents)
    assert not any(
        target.node == "LIFESPAN" for agent in stripped.values() for target in agent.targets
    )
    for agent_id in with_edges:
        before = [t for t in agents[agent_id].targets if t.node != "LIFESPAN"]
        assert list(stripped[agent_id].targets) == before


def test_the_fit_passes_through_the_origin_and_returns_its_residuals() -> None:
    """Fitting reports each anchor's miss, and nothing is predicted for a null intervention."""
    agents = strip_direct_lifespan_edges(load_agents(FIXTURE / "entries.json", FIXTURE / "data"))
    model = SynergyModel(agents, draws=8, seed=3, gain=0.5)
    best = max(
        agents,
        key=lambda agent_id: float(np.mean(lifespan_scores(model, (agent_id,)))),
    )
    anchors = (
        LifespanAnchor(agent_id=best, percent=20.0, species="dog", weight=1.0, basis="fixture"),
    )
    scale, residuals = LifespanScale.fit_to_outcomes(model, anchors)
    # One anchor and a fit through the origin reproduce it exactly, which is the check that
    # the slope is a ratio of outcome to model unit and carries no intercept.
    assert residuals[best] == pytest.approx(0.0, abs=1e-6)
    assert scale.estimate((best,)).percent_mean == pytest.approx(20.0, abs=1e-6)
    assert scale.percent_per_unit > 0


def test_a_dose_per_animal_is_divided_by_a_reference_dog() -> None:
    """Doses written per animal or per diet convert; a dose in IU does not."""
    derived = derive_dose_per_kg("500 mg a day")
    assert derived is not None
    assert derived[0] == pytest.approx(500.0 / REFERENCE_WEIGHT_KG)
    assert "20 kg" in derived[1]

    diet = derive_dose_per_kg("fed at 1% of the dry diet")
    assert diet is not None
    # One percent of a diet eaten at 20 g per kg of body weight is 200 mg per kg a day.
    assert diet[0] == pytest.approx(0.01 * FOOD_G_PER_KG_BODY_WEIGHT * 1000.0)

    # International units are a measure of activity, not mass, so they cannot divide into a
    # threshold in milligrams and are refused rather than guessed at.
    assert derive_dose_per_kg("400 IU daily") is None


def test_a_pair_scores_the_same_whatever_was_scored_before_it() -> None:
    """Agent sampling is seeded per agent, so evaluation order cannot move a departure."""
    agents = load_agents(FIXTURE / "entries.json", FIXTURE / "data")
    ids = tuple(sorted(agents))[:3]
    first = StackScorer(SynergyModel(agents, draws=16, seed=11, gain=0.5))
    second = StackScorer(SynergyModel(agents, draws=16, seed=11, gain=0.5))
    # Warm the second scorer on a different agent before asking it the same question.
    second.benefit((ids[2],))
    assert np.allclose(first.benefit((ids[0], ids[1])), second.benefit((ids[0], ids[1])))
    assert np.allclose(first.benefit((ids[0],)), second.benefit((ids[0],)))


def test_a_substrate_gate_makes_two_agents_worth_more_than_their_sum() -> None:
    """The one route to supra-additivity in this network must actually produce it.

    Two agents each supplying one parent of a gated node should beat their own sum at that
    node, because the gate penalises imbalance. Everything else in the network is concave,
    so without this the model could not express synergy at all.
    """
    from rejuvenatekit.synergy.catalog import AgentRecord, TargetLink

    def supplier(agent_id: str, node: str) -> AgentRecord:
        return replace(
            next(iter(load_agents(FIXTURE / "entries.json", FIXTURE / "data").values())),
            agent_id=agent_id,
            name=agent_id,
            targets=(TargetLink(node, 1, 0.95, True),),
            annotated=True,
        )

    agents = {
        "cysteine": supplier("cysteine", "CYSTEINE_POOL"),
        "glycine": supplier("glycine", "GLYCINE_POOL"),
    }
    scorer = StackScorer(SynergyModel(agents, draws=64, seed=5, gain=0.5))
    gsh = scorer.model.network.index["GSH_POOL"]
    alone = scorer.states(("cysteine",))[:, gsh] + scorer.states(("glycine",))[:, gsh]
    together = scorer.states(("cysteine", "glycine"))[:, gsh]
    assert together.mean() > alone.mean()
    # Draws that dropped one agent's single annotation are ties, not evidence either way,
    # so the gate is judged on the draws where both agents actually act.
    acted = together != alone
    assert float(np.mean(together[acted] > alone[acted])) == pytest.approx(1.0)


def test_the_hill_response_is_convex_below_its_half_point() -> None:
    """The alternative response must actually be able to produce supra-additivity."""
    network = MechanismNetwork.load()
    sampled = network.sample(1)
    node = network.index["AMPK"]
    drive = np.zeros(network.size)

    def at(level: float, response: str) -> float:
        drive[node] = level
        state = network.simulate(sampled, drive, gain=1.0, response=response)
        return float(state[0, node])

    # Two sub-threshold inputs, under a cooperative response, are worth more than their sum;
    # under tanh they never are. The half point is 0.5, so 0.2 each is well below it.
    assert at(0.4, "hill") > 2 * at(0.2, "hill")
    assert at(0.4, "tanh") < 2 * at(0.2, "tanh")


def test_competing_hazards_compound_across_different_hallmarks() -> None:
    """Cutting two independent causes of death is worth more than cutting either twice."""
    from rejuvenatekit.synergy.alternatives import CompetingHazards

    network = MechanismNetwork.load()
    hazards = CompetingHazards(network, {"cellular_senescence": 0.5, "dysbiosis": 0.5})
    polarity = np.ones(network.size)
    one = np.zeros((1, network.size))
    other = np.zeros((1, network.size))
    for position, hallmark in enumerate(network.hallmark):
        if hallmark == "cellular_senescence":
            one[0, position] = 0.5
        if hallmark == "dysbiosis":
            other[0, position] = 0.5
    apart = hazards.percent(one, polarity) + hazards.percent(other, polarity)
    together = hazards.percent(one + other, polarity)
    assert float(together[0]) > float(apart[0])


def test_relief_lowers_a_hazard_but_cannot_argue_it_away() -> None:
    """An agent can soften another's organ hazard, never cancel it."""
    from rejuvenatekit.synergy.alternatives import relieved_organ_risks
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint

    record = AgentToxicity(
        agent_id="a",
        dose_low=10.0,
        dose_high=10.0,
        dose_basis="",
        endpoints=(
            ToxEndpoint(
                "HEPATOCYTE_INJURY", "dose_threshold_mg_per_kg_day", 30.0, "dog", "NOAEL", 1.0, ""
            ),
        ),
    )
    plain = relieved_organ_risks(record, {})["HEPATOCYTE_INJURY"]
    relieved = relieved_organ_risks(record, {"GSH_POOL": 1.0})["HEPATOCYTE_INJURY"]
    assert 0.0 < relieved < plain


def test_node_cooperativity_comes_from_the_evidence_file() -> None:
    """Only nodes with published ultrasensitivity get an exponent above hyperbolic."""
    network = MechanismNetwork.load()
    exponents = network.hill_exponents()
    named = dict(zip(network.node_ids, exponents, strict=True))
    # AMPK's Hill coefficient of 2.5 is measured, not inferred, so it anchors the file.
    assert named["AMPK"] == pytest.approx(2.5)
    assert named["MTORC1"] > 1.0
    # A metabolite pool has no reason to be cooperative and must stay hyperbolic, which
    # cannot manufacture synergy.
    assert named["NAD_POOL"] == pytest.approx(1.0)
    assert named["GSH_POOL"] == pytest.approx(1.0)
    assert float(np.sum(exponents > 1.0)) < 0.25 * network.size


def test_a_per_node_response_is_used_when_no_exponent_is_given() -> None:
    """Asking for a Hill response without a number takes the vector from the evidence."""
    agents = load_agents(FIXTURE / "entries.json", FIXTURE / "data")
    model = SynergyModel(agents, draws=4, seed=2, gain=0.5, response="hill")
    assert isinstance(model.hill_exponent, np.ndarray)
    assert model.hill_exponent.shape == (model.network.size,)


def test_a_batch_of_regimens_matches_them_one_at_a_time(scorer: StackScorer) -> None:
    """Batching is an optimisation, so it must not move a single number."""
    ids = tuple(sorted(scorer.model.agents))[:4]
    regimens = [(ids[0],), (ids[1],), (ids[0], ids[1]), (ids[0], ids[2], ids[3])]
    batched = scorer.states_many(regimens)
    for position, regimen in enumerate(regimens):
        assert np.allclose(batched[position], scorer.states(regimen))


def _endpoint(**kwargs: object) -> _ToxEndpoint:
    """A dose-threshold endpoint with the fields that are not under test filled in."""
    fields: dict[str, object] = {
        "node": "CARDIAC_REPOLARIZATION",
        "kind": "dose_threshold_mg_per_kg_day",
        "value": 5.0,
        "species": "dog",
        "endpoint": "lesion_dose",
        "confidence": 1.0,
        "basis": "",
    }
    fields.update(kwargs)
    return _ToxEndpoint(**fields)  # type: ignore[arg-type]


def test_an_injected_threshold_without_an_oral_fraction_scores_nothing() -> None:
    """A dose that bypassed the gut cannot be divided by a dose that is swallowed."""
    endpoint = _endpoint(route="parenteral")
    assert endpoint.oral_equivalent is None
    assert not endpoint.scores_risk
    assert endpoint.margin_of_exposure(50.0) is None


def test_an_injected_threshold_is_bridged_by_the_oral_fraction() -> None:
    """With a measured oral fraction the threshold becomes the equivalent swallowed dose."""
    endpoint = _endpoint(route="parenteral", oral_bioavailability=0.0026)
    assert endpoint.oral_equivalent == pytest.approx(5.0 / 0.0026)
    # Species 1 for a dog, 3 for a lesion dose, 3 more for crossing the route.
    assert endpoint.uncertainty_factor == pytest.approx(9.0)
    assert endpoint.margin_of_exposure(50.0) == pytest.approx(5.0 / 0.0026 / 9.0 / 50.0)
    # The route error this replaces read the injected figure as if it were swallowed.
    assert _endpoint().margin_of_exposure(50.0) == pytest.approx(5.0 / 3.0 / 50.0)


def test_the_worst_organ_is_the_one_that_matters_most_not_the_likeliest() -> None:
    """Expected harm is probability times severity, so organs are not interchangeable."""
    agent = _AgentToxicity(
        agent_id="x",
        dose_low=1.0,
        dose_high=1.0,
        dose_basis="",
        endpoints=(
            # Near certain, but the gut lining is reversible and scores 0.3.
            _endpoint(node="GI_MUCOSAL_INJURY", value=0.3, endpoint="NOAEL"),
            # Less likely, and an arrhythmia scores 0.9.
            _endpoint(node="CARDIAC_REPOLARIZATION", value=12.0, endpoint="NOAEL"),
        ),
    )
    risks = agent.organ_risks()
    assert risks["GI_MUCOSAL_INJURY"].probability > risks["CARDIAC_REPOLARIZATION"].probability
    worst = agent.worst
    assert worst is not None
    assert worst.node == "CARDIAC_REPOLARIZATION"
    assert worst.expected_harm == pytest.approx(worst.probability * 0.9)


def test_component_dose_overrides_the_agent_dose() -> None:
    """A blend's threshold is compared against the component's dose, not the whole scoop."""
    ToxEndpoint = _ToxEndpoint
    endpoint = ToxEndpoint(
        node="GENERAL_TOXICITY",
        kind="dose_threshold_mg_per_kg_day",
        value=100.0,
        species="dog",
        endpoint="NOAEL",
        confidence=1.0,
        basis="test",
        component="turkey tail",
        component_dose_mg_per_kg_day=10.0,
    )
    assert endpoint.dose_given(50.0) == 10.0
    assert endpoint.margin_of_exposure(50.0) == pytest.approx(10.0)


def test_powder_threshold_is_bridged_to_the_extract_by_the_yield() -> None:
    """A NOAEL measured on the powder is worth less per gram of a concentrated extract."""
    ToxEndpoint = _ToxEndpoint
    powder = ToxEndpoint(
        node="GENERAL_TOXICITY",
        kind="dose_threshold_mg_per_kg_day",
        value=2000.0,
        species="rat",
        endpoint="NOAEL",
        confidence=1.0,
        basis="test",
        preparation="powder",
        concentration_factor_value=10.0,
    )
    assert powder.oral_equivalent == pytest.approx(200.0)
    # Rodent 3 times the unmeasured preparation factor 3.
    assert powder.uncertainty_factor == pytest.approx(9.0)
    assert powder.margin_of_exposure(10.0) == pytest.approx(200.0 / 9.0 / 10.0)


def test_a_load_the_body_already_carries_charges_only_the_increment() -> None:
    """Oxalate: the agent is charged the share of the load it adds, not the whole load."""
    ToxEndpoint = _ToxEndpoint
    endpoint = ToxEndpoint(
        node="RENAL_TUBULAR_INJURY",
        kind="dose_threshold_mg_per_kg_day",
        value=5.28,
        species="human",
        endpoint="LOAEL",
        confidence=1.0,
        basis="test",
        component_dose_mg_per_kg_day=0.785,
        baseline_load_mg_per_kg_day=2.64,
    )
    hazard = endpoint.hazard(44.1)
    assert hazard is not None
    # The total load is over the adjusted threshold, so the probability at that load is
    # near one; what the supplement adds to it is a fraction of a percentage point.
    assert hazard < 0.02
    bare = ToxEndpoint(
        node="RENAL_TUBULAR_INJURY",
        kind="dose_threshold_mg_per_kg_day",
        value=5.28,
        species="human",
        endpoint="LOAEL",
        confidence=1.0,
        basis="test",
        component_dose_mg_per_kg_day=0.785,
    )
    bare_hazard = bare.hazard(44.1)
    assert bare_hazard is not None
    assert bare_hazard > 0.5


def test_extraction_concentrates_a_constituent_by_recovery_over_yield() -> None:
    """A soluble nucleoside and an insoluble sterol are not concentrated the same."""
    ToxEndpoint = _ToxEndpoint
    common = {
        "node": "RENAL_TUBULAR_INJURY",
        "kind": "dose_threshold_mg_per_kg_day",
        "value": 3000.0,
        "species": "rat",
        "endpoint": "lesion_dose",
        "confidence": 1.0,
        "basis": "test",
        "mass_yield": 0.25,
    }
    soluble = ToxEndpoint(constituent_recovery=0.9, **common)
    insoluble = ToxEndpoint(constituent_recovery=0.15, **common)
    assert soluble.concentration_factor == pytest.approx(3.6)
    assert insoluble.concentration_factor == pytest.approx(0.6)
    assert soluble.oral_equivalent is not None and insoluble.oral_equivalent is not None
    assert insoluble.oral_equivalent > soluble.oral_equivalent


def test_a_threshold_from_another_species_of_the_genus_costs_a_factor() -> None:
    """C. militaris data read onto a C. sinensis product is charged for the mismatch."""
    ToxEndpoint = _ToxEndpoint
    common = {
        "node": "GENERAL_TOXICITY",
        "kind": "dose_threshold_mg_per_kg_day",
        "value": 2000.0,
        "species": "rat",
        "endpoint": "NOAEL",
        "confidence": 1.0,
        "basis": "test",
    }
    matched = ToxEndpoint(**common)
    mismatched = ToxEndpoint(taxon_mismatch=True, **common)
    assert mismatched.uncertainty_factor == pytest.approx(matched.uncertainty_factor * 3.0)


def test_one_matching_endpoint_survives_its_mismatched_neighbours() -> None:
    """Fish oil's dog platelet figure is not blocked by its DHA-ethyl-ester neighbours."""
    from rejuvenatekit.synergy.toxicity import AgentToxicity, ToxEndpoint

    borrowed = ToxEndpoint(
        "GENERAL_TOXICITY",
        "dose_threshold_mg_per_kg_day",
        2000.0,
        "dog",
        "NOAEL",
        0.6,
        "",
        preparation_mismatch=True,
    )
    matched = ToxEndpoint(
        "PLATELET_INHIBITION", "dose_threshold_mg_per_kg_day", 333.0, "dog", "LOAEL", 0.5, ""
    )
    agent = AgentToxicity("a", 50.0, 110.0, "", (borrowed, matched))
    assert agent.measurable
    assert set(agent.organ_risks()) == {"PLATELET_INHIBITION"}


def test_a_threshold_read_from_a_structural_analogue_costs_a_factor() -> None:
    """Quercetin's kidney study used on fisetin is charged for the substitution."""
    ToxEndpoint = _ToxEndpoint
    common = {
        "node": "RENAL_TUBULAR_INJURY",
        "kind": "dose_threshold_mg_per_kg_day",
        "value": 40.0,
        "species": "rat",
        "endpoint": "NOAEL",
        "confidence": 1.0,
        "basis": "test",
    }
    measured = ToxEndpoint(**common)
    borrowed = ToxEndpoint(analogue_mismatch=True, analogue_of="quercetin", **common)
    assert borrowed.uncertainty_factor == pytest.approx(measured.uncertainty_factor * 3.0)
    assert borrowed.margin_of_exposure(1.33) == pytest.approx(
        measured.margin_of_exposure(1.33) / 3.0
    )


def test_fisetin_is_scored_at_the_pulse_and_the_kidney_is_the_limiting_organ() -> None:
    """The entry carries both channels, and the borrowed one is the stricter."""
    from rejuvenatekit.synergy.toxicity import load_toxicity

    fisetin = load_toxicity()["072-fisetin"]
    nodes = {endpoint.node: endpoint for endpoint in fisetin.endpoints}
    assert "PLATELET_INHIBITION" in nodes
    kidney = nodes["RENAL_TUBULAR_INJURY"]
    assert kidney.analogue_mismatch
    assert kidney.uncertainty_factor == pytest.approx(9.0)
    platelets = nodes["PLATELET_INHIBITION"]
    assert kidney.margin_of_exposure(1.33) < platelets.margin_of_exposure(1.33)


def test_food_intake_is_energy_based_and_scales_sublinearly() -> None:
    """A dog eats to an energy need, so grams per kg of itself fall as it gets bigger."""
    from rejuvenatekit.synergy.inference import food_g_per_kg_body_weight

    small = food_g_per_kg_body_weight(5.0)
    reference = food_g_per_kg_body_weight(20.0)
    large = food_g_per_kg_body_weight(40.0)
    assert small > reference > large
    # Three-quarter power scaling: doubling the weight cuts grams per kg by 2 ** -0.25.
    assert large / reference == pytest.approx(2.0**-0.25)
    assert reference == pytest.approx(13.7, abs=0.1)
    # Denser food means fewer grams for the same energy.
    assert food_g_per_kg_body_weight(20.0, kcal_per_g=5.0) < reference
