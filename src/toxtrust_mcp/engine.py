"""Validated Dempster-Shafer engine faithful to phi-grib/TOXTRUST (commit 185b6e8).

Frame of discernment: {negative, positive}; masses on {negative}, {positive} and
Theta ("uncertain"). Formulas reproduce toxtrust/evidence.py and
toxtrust/combination.py, with three deliberate deviations documented in
UPSTREAM_DEVIATIONS:

1. the upstream renormalisation loop ``while not isclose(sum, 1): ignorance += 0.01``
   never terminates when rounding drift exceeds 0.01 (it never recomputes the sum);
   here the residual is assigned to uncertainty in one step;
2. inputs are validated strictly (reliability/probability in [0, 1], 'both'
   outcomes require both probabilities), whereas upstream silently accepts
   values that yield negative uncertainty;
3. exact (unrounded) masses are computed alongside the upstream-compatible
   2-decimal masses, so rounding-sensitive decisions can be flagged.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

UPSTREAM_COMMIT = "185b6e8"
UPSTREAM_REPO = "https://github.com/phi-grib/TOXTRUST"

RELEVANCE = {
    "certain": 1.0, "probable": 0.9, "plausible": 0.75, "equivocal": 0.5,
    "doubted": 0.25, "improbable": 0.1, "impossible": 0.0,
}
UPSTREAM_SOURCES = {"in silico", "in vitro", "expert", "alert", "read-across"}
# Extra labels for substitution work; they do not change the arithmetic (upstream
# never uses `source` numerically) and are mapped to 'expert' for the upstream run.
EXTENDED_SOURCES = UPSTREAM_SOURCES | {"in vivo", "human data", "regulatory", "literature", "supplier"}
RULES = ("auto", "Dempster", "Yager", "Inagaki")

UPSTREAM_DEVIATIONS = [
    "Upstream Dempster/Yager/Inagaki renormalisation `while` loop does not update the sum it tests and "
    "hangs whenever rounded masses sum outside 1±0.01 (≈16-20% of random 2-4 piece combinations in a "
    "2000-case probe); bare `except:` hides the hang as 'rule failed' if interrupted. Here: one-step residual to uncertainty.",
    "Upstream accepts reliability on 0-100 (table.md says so) but never rescales: 80 gives uncertainty -79. Here: rejected; give 0-1.",
    "Upstream with outcome 'both' and only one probability silently ignores probabilities (masses can exceed 1). Here: rejected.",
    "TOXTRUST_web add-evidence form pushes reliability positive-then-negative while outcomes are negative-then-positive; "
    "with both outcomes the reliabilities are swapped. Here: explicit reliability_positive/reliability_negative fields.",
    "table.md lists sources 'qsar', 'positive alert', 'negative alert' but code accepts only "
    "'in silico','in vitro','expert','alert','read-across'.",
]

METHOD_CAVEATS = [
    "Dempster/Inagaki/Yager combination assumes the evidence pieces are independent. Pieces derived from the same study, "
    "dataset or training set (e.g. a registrant study and the classification based on it; two QSARs trained on the same data) "
    "must share an independence_group and must not be combined as independent.",
    "Weight-of-evidence (woe=true) replicates a piece `weight` times and combines it with itself; Dempster's rule is not "
    "idempotent, so this inflates certainty. Prefer encoding trust via reliability/relevance.",
    "The output is an integrated belief about a binary hazard question (positive/negative), not a measurement, potency or "
    "classification. 'uncertain' never means 'negative'.",
    "Reliability values (e.g. PPV/NPV, sensitivity/specificity, expert confidence) are user design choices and drive the result; record their origin.",
]


class InputError(ValueError):
    pass


def _r2(x: float) -> float:
    # Upstream operates on numpy float64, whose round() scales by 100 and applies rint
    # (e.g. 0.015 -> 0.02) unlike Python's correctly-rounded round() (0.015 -> 0.01).
    return float(np.round(np.float64(x), 2))


@dataclass
class Piece:
    id: str
    source: str
    outcome: str  # positive | negative | both
    probability_positive: float | None
    probability_negative: float | None
    reliability_positive: float | None
    reliability_negative: float | None
    relevance: str = "certain"
    weight: int = 1
    independence_group: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    # --- derived -------------------------------------------------------
    def vectors(self) -> tuple[float, float, float, float]:
        """(result_neg, result_pos, rel_neg, rel_pos) as upstream process_result/process_reliability."""
        rn = rp = 0.0
        if self.outcome in ("negative", "both"):
            rn = 1.0 if self.probability_negative is None else self.probability_negative
        if self.outcome in ("positive", "both"):
            rp = 1.0 if self.probability_positive is None else self.probability_positive
        return rn, rp, self.reliability_negative or 0.0, self.reliability_positive or 0.0

    def masses_exact(self) -> dict[str, float]:
        rn, rp, ln, lp = self.vectors()
        rel = RELEVANCE[self.relevance]
        n, p = rn * ln * rel, rp * lp * rel
        return {"negative": n, "uncertain": 1 - n - p, "positive": p}

    def masses(self) -> dict[str, float]:
        """Upstream-compatible (2-decimal) masses: Evidence.basicProbabilityMasses."""
        rn, rp, ln, lp = self.vectors()
        rel = RELEVANCE[self.relevance]
        n, p = _r2(rn * ln * rel), _r2(rp * lp * rel)
        return {"negative": n, "uncertain": _r2(1 - (n + p)), "positive": p}

    def upstream_payload(self) -> dict[str, Any]:
        """Equivalent input for upstream Evidence.addEvidence (outcomes negative-first, aligned reliabilities)."""
        outcome, values, metric, rel = [], [], [], []
        proba = False
        for cls in ("negative", "positive"):
            if self.outcome in (cls, "both"):
                outcome.append(cls)
                pv = getattr(self, f"probability_{cls}")
                values.append(1.0 if pv is None else pv)
                proba = proba or pv is not None
                metric.append(f"reliability_{cls}")
                rel.append(getattr(self, f"reliability_{cls}"))
        if not proba:
            values = []
        return {
            "name": self.id,
            "source": self.source if self.source in UPSTREAM_SOURCES else "expert",
            "result": {"outcome": outcome, "proba": proba, "value": values},
            "reliability": {"metric": metric, "value": rel},
            "relevance": self.relevance,
            "weight": self.weight,
        }


def _unit(name: str, v: Any, pid: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v):
        raise InputError(f"{pid}: {name} must be a number in [0, 1]")
    if not 0.0 <= float(v) <= 1.0:
        raise InputError(f"{pid}: {name}={v} outside [0, 1] (percentages are not rescaled; divide by 100)")
    return float(v)


def parse_piece(d: dict[str, Any], idx: int = 0) -> Piece:
    if not isinstance(d, dict):
        raise InputError(f"evidence[{idx}] must be an object")
    pid = d.get("id") or d.get("name")
    if not isinstance(pid, str) or not pid.strip():
        raise InputError(f"evidence[{idx}]: 'id' (non-empty string) is required")
    src = d.get("source")
    if src not in EXTENDED_SOURCES:
        raise InputError(f"{pid}: source must be one of {sorted(EXTENDED_SOURCES)}")
    outcome = d.get("outcome")
    if outcome not in ("positive", "negative", "both"):
        raise InputError(f"{pid}: outcome must be 'positive', 'negative' or 'both'")
    pp = _unit("probability_positive", d.get("probability_positive"), pid)
    pn = _unit("probability_negative", d.get("probability_negative"), pid)
    lp = _unit("reliability_positive", d.get("reliability_positive"), pid)
    ln = _unit("reliability_negative", d.get("reliability_negative"), pid)
    # convenience: single 'reliability' applies to the reported class(es)
    if d.get("reliability") is not None:
        r = _unit("reliability", d.get("reliability"), pid)
        lp = lp if lp is not None else (r if outcome in ("positive", "both") else None)
        ln = ln if ln is not None else (r if outcome in ("negative", "both") else None)
    if outcome == "both":
        if pp is None or pn is None:
            raise InputError(f"{pid}: outcome 'both' requires probability_positive and probability_negative")
        if pp + pn > 1 + 1e-9:
            raise InputError(f"{pid}: probability_positive + probability_negative must be <= 1")
        if lp is None or ln is None:
            raise InputError(f"{pid}: outcome 'both' requires reliability_positive and reliability_negative")
    elif outcome == "positive":
        if lp is None:
            raise InputError(f"{pid}: reliability_positive (or reliability) is required")
        if pn is not None:
            raise InputError(f"{pid}: probability_negative given but outcome is 'positive' (use 'both')")
    else:
        if ln is None:
            raise InputError(f"{pid}: reliability_negative (or reliability) is required")
        if pp is not None:
            raise InputError(f"{pid}: probability_positive given but outcome is 'negative' (use 'both')")
    rel = d.get("relevance") or "certain"
    if rel not in RELEVANCE:
        raise InputError(f"{pid}: relevance must be one of {list(RELEVANCE)}")
    w = d.get("weight", 1)
    w = 1 if w is None else w
    if isinstance(w, bool) or not isinstance(w, int) or not 1 <= w <= 5:
        raise InputError(f"{pid}: weight must be an integer 1-5 (upstream limit)")
    grp = d.get("independence_group")
    if grp is not None and not isinstance(grp, str):
        raise InputError(f"{pid}: independence_group must be a string")
    prov = d.get("provenance") or {}
    if not isinstance(prov, dict):
        raise InputError(f"{pid}: provenance must be an object")
    return Piece(pid.strip(), src, outcome, pp, pn, lp, ln, rel, w, grp, prov)


def parse_pieces(items: list[dict[str, Any]]) -> list[Piece]:
    if not isinstance(items, list) or not items:
        raise InputError("evidence must be a non-empty list")
    pieces = [parse_piece(d, i) for i, d in enumerate(items)]
    ids = [p.id for p in pieces]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise InputError(f"duplicate evidence ids: {dup}")
    return pieces


def belief_plausibility(m: dict[str, float], rounded: bool = True) -> tuple[dict, dict]:
    """Upstream beliefPlausibility: Pl = 0 when Bel = 0 (upstream convention, see note)."""
    f = _r2 if rounded else float
    bel = {"negative": m["negative"], "positive": m["positive"]}
    pl = {k: (0 if bel[k] == 0 else f(bel[k] + m["uncertain"])) for k in bel}
    pl_dst = {k: f(bel[k] + m["uncertain"]) for k in bel}  # textbook DST plausibility
    return bel, {"upstream": pl, "dst": pl_dst}


def decide(m: dict[str, float], max_uncertainty: float, min_belief: float) -> str:
    """Upstream Endpoint.makeDecision (negative checked first)."""
    decision = "uncertain"
    for key in ("negative", "positive"):
        if m["uncertain"] >= max_uncertainty or m[key] <= min_belief:
            decision = "uncertain"
        else:
            decision = key
            break
    return decision


def ground_masses(bpms: list[dict[str, float]]) -> dict[str, float]:
    """Upstream Combination.groundProbabilityMasses (conjunctive combination on the binary frame)."""
    n = len(bpms)
    key = {"N": "negative", "P": "positive", "U": "uncertain"}

    def total(letters: str) -> float:
        s = 0.0
        for combo in list(itertools.product(letters, repeat=n))[:-1]:  # drop all-U
            prod = 1.0
            for i, c in enumerate(combo):
                prod *= bpms[i][key[c]]
            s += prod
        return s

    gn, gp = total("NU"), total("PU")
    gu = math.prod(b["uncertain"] for b in bpms)
    return {"negative": gn, "uncertain": gu, "positive": gp, "conflict": 1 - (gn + gp + gu)}


def auto_rule(bpms: list[dict[str, float]], max_uncertainty: float) -> tuple[str, str]:
    """Upstream Combination.autoRuleSelection."""
    flags = []
    for v in bpms:
        mid = (v["negative"] + v["positive"]) / 2
        if v["negative"] > mid:
            flags.append("n")
        if v["uncertain"] > max_uncertainty:
            flags.append("u")
        if v["positive"] > mid:
            flags.append("p")
    s = set(flags)
    if len(s) == 1:
        return "Dempster", "Executed Dempster's rule: Agreement between sources and none exceeding the uncertainty threshold."
    if "u" in s:
        return "Yager", "Executed Yager's rule: Uncertainty threshold exceeded."
    return "Inagaki", "Executed Inagaki's rule: No agreement between sources."


def apply_rule(rule: str, g: dict[str, float], inagaki_scale: float, rounded: bool = True) -> dict[str, float]:
    f = _r2 if rounded else float
    N, U, P, K = g["negative"], g["uncertain"], g["positive"], g["conflict"]
    if rule == "Dempster":
        k = 1 - K
        if k <= 1e-12:
            raise InputError("total conflict (K=1): Dempster's rule undefined")
        n, p = f(N / k), f(P / k)
    elif rule == "Yager":
        n, p = f(N), f(P)
    elif rule == "Inagaki":
        den = 1 - U - K
        if den <= 1e-12:
            raise InputError("Inagaki rule undefined when U + K = 1")
        c = (1 / den) * inagaki_scale
        n, p = f(N * (1 + c * K)), f(P * (1 + c * K))
    else:
        raise InputError(f"unknown rule {rule}")
    u = 1 - n - p
    return {"negative": n, "uncertain": f(u) if rounded else u, "positive": p}


def expand_woe(pieces: list[Piece], woe: bool) -> list[Piece]:
    if not woe:
        return pieces
    return [p for p in pieces for _ in range(p.weight)]


def inputs_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def combine(pieces: list[Piece], rule: str = "auto", inagaki_scale: float = 0.5,
            max_uncertainty: float = 0.3, min_belief: float = 0.5, woe: bool = False) -> dict[str, Any]:
    if rule not in RULES:
        raise InputError(f"rule must be one of {RULES}")
    if not 0 <= inagaki_scale <= 1:
        raise InputError("inagaki_scale must be in [0, 1]")
    for nm, v in (("max_uncertainty", max_uncertainty), ("min_belief", min_belief)):
        if not 0 <= v <= 1:
            raise InputError(f"{nm} must be in [0, 1]")
    used = expand_woe(pieces, woe)
    bpm_r = [p.masses() for p in used]
    bpm_x = [p.masses_exact() for p in used]
    if len(pieces) < 2:
        raise InputError("combination needs at least 2 evidence pieces (upstream shoudCombine)")
    explanation = None
    chosen = rule
    if rule == "auto":
        # upstream auto-selection inspects the non-replicated pieces
        chosen, explanation = auto_rule([p.masses() for p in pieces], max_uncertainty)
    g_r, g_x = ground_masses(bpm_r), ground_masses(bpm_x)
    m_r = apply_rule(chosen, g_r, inagaki_scale, rounded=True)
    m_x = apply_rule(chosen, g_x, inagaki_scale, rounded=False)
    bel, pl = belief_plausibility(m_r)
    _, pl_x = belief_plausibility(m_x, rounded=False)
    d_r = decide(m_r, max_uncertainty, min_belief)
    d_x = decide(m_x, max_uncertainty, min_belief)
    return {
        "rule": chosen,
        "rule_explanation": explanation,
        "ground_masses": {k: round(v, 4) for k, v in g_r.items()},
        "conflict_K": round(g_r["conflict"], 4),
        "masses": m_r,
        "belief": bel,
        "plausibility": pl["upstream"],
        "plausibility_dst": pl["dst"],
        "decision": d_r,
        "exact": {"masses": {k: round(v, 6) for k, v in m_x.items()},
                  "plausibility_dst": {k: round(v, 6) for k, v in pl_x["dst"].items()},
                  "decision": d_x},
        "rounding_sensitive": d_r != d_x,
    }


def piece_report(p: Piece, max_uncertainty: float, min_belief: float) -> dict[str, Any]:
    m = p.masses()
    bel, pl = belief_plausibility(m)
    return {"id": p.id, "source": p.source, "outcome": p.outcome, "relevance": p.relevance,
            "relevance_factor": RELEVANCE[p.relevance], "weight": p.weight,
            "independence_group": p.independence_group, "masses": m, "belief": bel,
            "plausibility": pl["upstream"], "plausibility_dst": pl["dst"],
            "decision": decide(m, max_uncertainty, min_belief), "provenance": p.provenance}


def warnings_for(pieces: list[Piece], combo: dict[str, Any] | None, woe: bool) -> list[str]:
    w = []
    groups: dict[str, list[str]] = {}
    for p in pieces:
        if p.independence_group:
            groups.setdefault(p.independence_group, []).append(p.id)
    for g, ids in groups.items():
        if len(ids) > 1:
            w.append(f"NON-INDEPENDENT: pieces {ids} share independence_group '{g}'; DST combination assumes "
                     "independence — combine only one of them or merge them before combining.")
    if woe and any(p.weight > 1 for p in pieces):
        w.append("WoE replication active: weighted pieces are self-combined, which inflates certainty.")
    if any(p.relevance == "impossible" for p in pieces):
        w.append("A piece with relevance 'impossible' contributes only ignorance; consider removing it.")
    if combo:
        if combo["conflict_K"] >= 0.5:
            w.append(f"HIGH CONFLICT K={combo['conflict_K']}: sources disagree; inspect them rather than trusting a single fused value.")
        if combo["rule"] == "Dempster" and combo["conflict_K"] >= 0.3:
            w.append("Dempster's rule renormalises away conflict; with K>=0.3 compare with Yager/Inagaki (use toxtrust_rule_sensitivity).")
        if combo["rounding_sensitive"]:
            w.append("Decision changes between 2-decimal (upstream) and exact arithmetic: treat as borderline.")
    return w
