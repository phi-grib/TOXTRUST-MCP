import random

import pytest

from toxtrust_mcp import engine as E
from toxtrust_mcp import server as S
from toxtrust_mcp.upstream import run_upstream


def piece(i, outcome="positive", rel=0.8, relevance="certain", **kw):
    d = {"id": f"e{i}", "source": "in silico", "outcome": outcome, "relevance": relevance, **kw}
    if outcome == "positive":
        d.setdefault("reliability_positive", rel)
    elif outcome == "negative":
        d.setdefault("reliability_negative", rel)
    return d


def test_single_piece_matches_upstream_examples():
    p = E.parse_piece(piece(1, "positive", 0.8))
    assert p.masses() == {"negative": 0.0, "uncertain": 0.2, "positive": 0.8}
    p = E.parse_piece(piece(2, "positive", 0.8, "probable", probability_positive=0.7))
    assert p.masses()["positive"] == 0.5
    p = E.parse_piece({"id": "b", "source": "in vitro", "outcome": "both", "probability_negative": 0.3,
                       "probability_positive": 0.7, "reliability_negative": 0.9, "reliability_positive": 0.6})
    assert p.masses() == {"negative": 0.27, "uncertain": 0.31, "positive": 0.42}


def test_upstream_payload_aligns_reliabilities():
    p = E.parse_piece({"id": "b", "source": "in vitro", "outcome": "both", "probability_negative": 0.3,
                       "probability_positive": 0.7, "reliability_negative": 0.9, "reliability_positive": 0.6})
    up = run_upstream([p.upstream_payload()])
    assert up["status"] == "ok"
    assert up["pieces"][0]["probabilities"] == {"negative": 0.27, "uncertain": 0.31, "positive": 0.42}


@pytest.mark.parametrize("bad", [
    piece(1, "positive", 80),                                  # percent not rescaled upstream
    {**piece(1, "both"), "probability_positive": 0.7},           # both without two probabilities
    {**piece(1, "positive"), "weight": 9},
    {**piece(1, "positive"), "source": "qsar"},
    {**piece(1, "negative"), "probability_positive": 0.4},
])
def test_rejects_inputs_upstream_accepts_or_mishandles(bad):
    with pytest.raises(E.InputError):
        E.parse_piece(bad)


def _random_case(rng):
    return [piece(i, rng.choice(["positive", "negative"]), round(rng.uniform(0.3, 0.99), 2),
                  rng.choice(["certain", "probable", "plausible", "equivocal"])) for i in range(rng.randint(2, 4))]


def test_parity_with_upstream_on_terminating_cases_and_no_hang():
    rng = random.Random(7)
    agree = hang = 0
    for _ in range(40):
        pieces = E.parse_pieces(_random_case(rng))
        for rule in ("auto", "Dempster", "Yager", "Inagaki"):
            mine = E.combine(pieces, rule)
            opts = {"autoRule": rule == "auto", "autoExplanation": None, "rule": None if rule == "auto" else rule,
                    "inagakiScale": 0.5, "maxUncertainty": 0.3, "woe": False, "weights": [], "shouldCombine": []}
            up = run_upstream([p.upstream_payload() for p in pieces], opts, combine=True, timeout=3)
            if up["status"] == "timeout" or (up["status"] == "error" and "rule failed" in up.get("combination_message", "")):
                hang += 1
                continue
            assert up["status"] == "ok", up
            assert up["rule"] == mine["rule"]
            for k in ("negative", "positive"):
                assert abs(up["combination"]["probabilities"][k] - mine["masses"][k]) < 1e-9
            assert abs(up["combination"]["probabilities"]["uncertain"] - mine["masses"]["uncertain"]) <= 0.011
            agree += 1
            assert abs(sum(mine["masses"].values()) - 1) < 1e-9
    assert agree > 50
    assert hang > 0  # upstream defect reproduced, engine still returned


def test_known_hang_case_returns_and_upstream_times_out():
    # Fixed example that sums to 1.01 after rounding under Yager (upstream infinite loop).
    ev = [piece(1, "positive", 0.8), piece(2, "negative", 0.7), piece(3, "positive", 0.6, "plausible")]
    res = S.toxtrust_combine_evidence([S.EvidenceIn(**d) for d in ev], rule="Yager")
    assert res["status"] == "ok"
    assert res["combination"]["masses"] == {"negative": 0.08, "uncertain": 0.65, "positive": 0.27}
    assert res["upstream_check"]["agreement"] is None


def test_plausibility_dst_upper_bound():
    p = E.parse_piece(piece(1, "negative", 0.7))
    bel, pl = E.belief_plausibility(p.masses())
    assert pl["upstream"]["positive"] == 0  # upstream convention
    assert pl["dst"]["positive"] == 0.3     # textbook upper bound


def test_independence_warning_and_sensitivity():
    ev = [piece(1, "positive", 0.8, independence_group="ames-study-1"),
          piece(2, "positive", 0.7, independence_group="ames-study-1"),
          piece(3, "negative", 0.6)]
    res = S.toxtrust_rule_sensitivity([S.EvidenceIn(**d) for d in ev])
    assert res["status"] == "ok"
    assert any("NON-INDEPENDENT" in w for w in res["warnings"])
    assert any(v["variant"].startswith("one-piece-per") for v in res["variants"])


def test_compare_substances_relations():
    subs = [
        S.SubstanceIn(id="target", role="target", evidence=[S.EvidenceIn(**piece(1, "positive", 0.9)),
                                                           S.EvidenceIn(**piece(2, "positive", 0.8))]),
        S.SubstanceIn(id="cand-neg", role="candidate", evidence=[S.EvidenceIn(**piece(3, "negative", 0.9)),
                                                                S.EvidenceIn(**piece(4, "negative", 0.85))]),
        S.SubstanceIn(id="cand-weak", role="candidate", evidence=[S.EvidenceIn(**piece(5, "negative", 0.4, "doubted"))]),
        S.SubstanceIn(id="cand-none", role="candidate", evidence=[]),
    ]
    res = S.toxtrust_compare_substances("genotoxicity", "Ames positive?", subs)
    rel = {c["candidate"]: c["relation_to_target"] for c in res["comparisons"]}
    assert rel == {"cand-neg": "lower_hazard_supported", "cand-weak": "lower_hazard_indicated_weak", "cand-none": "unknown"}


def test_compare_requires_one_target():
    res = S.toxtrust_compare_substances("x", "q", [S.SubstanceIn(id="a", role="candidate", evidence=[])])
    assert res["status"] == "error"
