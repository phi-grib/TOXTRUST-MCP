"""TOXTRUST MCP server: Dempster-Shafer integration of toxicological evidence.

Stateless (no endpoint YAML repository is written). Every tool returns the
input hash, engine/upstream versions and caveats so results can be archived in an
assessment's audit trail.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import os
from typing import Any, Literal

from pydantic import BaseModel, Field

from mcp.server.mcpserver import MCPServer

from . import engine as E
from .upstream import compare, run_upstream

__version__ = "0.1.0"

INSTRUCTIONS = (
    "TOXTRUST (phi-grib, UPF) combines independent toxicological evidence pieces for ONE binary hazard "
    "question (e.g. 'Is substance X mutagenic in Ames?') using Dempster-Shafer theory. Each piece gives an "
    "outcome (positive/negative/both), optional class probabilities, a reliability per reported class (0-1, "
    "e.g. model PPV/NPV or expert confidence) and a relevance term. Output: masses {negative, uncertain, "
    "positive}, belief, plausibility, the rule used, conflict K and a thresholded decision. Combine only "
    "pieces that answer the same question and are independent. 'uncertain' never means 'negative'. "
    "Results are integrated weight-of-evidence statements, not measurements or classifications."
)

mcp = MCPServer("toxtrust", instructions=INSTRUCTIONS, version=__version__)


class EvidenceIn(BaseModel):
    id: str = Field(description="Unique identifier of the evidence piece within this call.")
    source: Literal["in silico", "in vitro", "expert", "alert", "read-across", "in vivo", "human data",
                    "regulatory", "literature", "supplier"] = Field(
        description="Evidence type label (does not change the arithmetic). Upstream accepts the first five; "
                    "extended labels are mapped to 'expert' for the upstream cross-check.")
    outcome: Literal["positive", "negative", "both"] = Field(
        description="Result class reported by the piece. Use 'both' when class probabilities for both are given.")
    probability_positive: float | None = Field(None, ge=0, le=1,
        description="Probability of the positive class (e.g. QSAR probability). Optional for 'positive', required for 'both'.")
    probability_negative: float | None = Field(None, ge=0, le=1,
        description="Probability of the negative class. Optional for 'negative', required for 'both'.")
    reliability: float | None = Field(None, ge=0, le=1,
        description="Shortcut: one reliability (0-1) applied to the reported class(es).")
    reliability_positive: float | None = Field(None, ge=0, le=1,
        description="Reliability of a positive call (0-1), e.g. model PPV or sensitivity; record its origin in provenance.")
    reliability_negative: float | None = Field(None, ge=0, le=1,
        description="Reliability of a negative call (0-1), e.g. model NPV or specificity.")
    relevance: Literal["certain", "probable", "plausible", "equivocal", "doubted", "improbable", "impossible"] = Field(
        "certain", description="Relevance of the evidence source to the question: certain=1, probable=0.9, plausible=0.75, "
                               "equivocal=0.5, doubted=0.25, improbable=0.1, impossible=0. Use it for applicability domain, "
                               "read-across similarity, species/route relevance.")
    weight: int = Field(1, ge=1, le=5, description="Integer weight 1-5; only used when woe=true (replicates the piece).")
    independence_group: str | None = Field(None,
        description="Pieces sharing a value derive from the same data (same study, dataset, training set) and are NOT independent.")
    provenance: dict[str, Any] = Field(default_factory=dict,
        description="Free-form provenance echoed back: citation, url, model id/version, retrieved_at, evidence_state, etc.")


class SubstanceIn(BaseModel):
    id: str = Field(description="Substance label, ideally with CAS RN or other identifier.")
    role: Literal["target", "candidate"] = Field(description="'target' = substance to replace (exactly one); 'candidate' = substitute.")
    evidence: list[EvidenceIn] = Field(default_factory=list,
        description="Evidence pieces for THIS substance and THIS endpoint question; empty list = no evidence (UNKNOWN).")


def _versions() -> dict[str, Any]:
    try:
        up = md.version("toxtrust")
    except md.PackageNotFoundError:
        up = None
    return {"toxtrust_mcp": __version__, "toxtrust_package": up, "upstream_repo": E.UPSTREAM_REPO,
            "upstream_commit": E.UPSTREAM_COMMIT}


def _envelope(tool: str, inputs: Any, body: dict[str, Any]) -> dict[str, Any]:
    return {"tool": tool, "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "inputs_sha256": E.inputs_hash(inputs), "versions": _versions(), **body,
            "caveats": E.METHOD_CAVEATS}


def _dump(items: list[EvidenceIn]) -> list[dict[str, Any]]:
    return [i.model_dump() for i in items]


def _error(tool: str, inputs: Any, exc: Exception) -> dict[str, Any]:
    return _envelope(tool, inputs, {"status": "error", "error": str(exc)})


def _combine_block(pieces: list[E.Piece], rule: str, inagaki_scale: float, max_uncertainty: float,
                   min_belief: float, woe: bool, upstream_check: bool) -> dict[str, Any]:
    combo = E.combine(pieces, rule, inagaki_scale, max_uncertainty, min_belief, woe)
    out: dict[str, Any] = {"combination": combo}
    if upstream_check:
        options = {"autoRule": rule == "auto", "autoExplanation": None, "rule": None if rule == "auto" else rule,
                   "inagakiScale": inagaki_scale, "maxUncertainty": max_uncertainty, "woe": woe,
                   "weights": [], "shouldCombine": []}
        up = run_upstream([p.upstream_payload() for p in pieces], options, combine=True,
                          timeout=float(os.environ.get("TOXTRUST_UPSTREAM_TIMEOUT", "8")))
        out["upstream_check"] = compare(combo["masses"], up)
    out["warnings"] = E.warnings_for(pieces, combo, woe)
    return out


@mcp.tool()
def toxtrust_info() -> dict[str, Any]:
    """Describe TOXTRUST semantics, input fields, rules, decision thresholds, known upstream defects and caveats.
    Call this once before building evidence pieces."""
    return {
        "versions": _versions(),
        "question_scope": "One binary hazard question per call (positive vs negative), e.g. one endpoint for one substance.",
        "relevance_scale": E.RELEVANCE,
        "sources": sorted(E.EXTENDED_SOURCES),
        "mass_formula": "m(neg)=p_neg*rel_neg*relevance; m(pos)=p_pos*rel_pos*relevance; m(uncertain)=1-m(neg)-m(pos); "
                        "rounded to 2 decimals as upstream.",
        "rules": {
            "auto": "Upstream heuristic: all pieces agree and none exceeds max_uncertainty -> Dempster; any piece above "
                    "max_uncertainty -> Yager; otherwise (disagreement) -> Inagaki.",
            "Dempster": "Conflict K is renormalised away (m/(1-K)). Fragile under high conflict.",
            "Yager": "Conflict K is moved to uncertainty. Conservative.",
            "Inagaki": "Interpolates: inagaki_scale=0 -> Yager, 1 -> Dempster (k = scale/(1-U-K)).",
        },
        "decision": "Upstream makeDecision: class c is decided if m(uncertain) < max_uncertainty and Bel(c) > min_belief "
                    "(defaults 0.3 / 0.5); otherwise 'uncertain'.",
        "plausibility_note": "Upstream reports Pl(c)=0 when Bel(c)=0; textbook DST gives Pl(c)=Bel(c)+m(uncertain). Both are "
                             "returned ('plausibility' vs 'plausibility_dst'). Use plausibility_dst as the upper bound of hazard.",
        "upstream_deviations_fixed_here": E.UPSTREAM_DEVIATIONS + [
            "Upstream plausibility convention Pl(c)=0 when Bel(c)=0 understates the upper bound; plausibility_dst added."],
        "caveats": E.METHOD_CAVEATS,
    }


@mcp.tool()
def toxtrust_assess_evidence(evidence: EvidenceIn, max_uncertainty: float = 0.3, min_belief: float = 0.5,
                             upstream_check: bool = True) -> dict[str, Any]:
    """Convert ONE evidence piece into DST masses, belief, plausibility and a thresholded decision
    (upstream Evidence class). Optionally cross-checks with the unmodified upstream package."""
    raw = evidence.model_dump()
    inputs = {"evidence": raw, "max_uncertainty": max_uncertainty, "min_belief": min_belief}
    try:
        p = E.parse_piece(raw)
        body: dict[str, Any] = {"status": "ok", "piece": E.piece_report(p, max_uncertainty, min_belief),
                                "exact_masses": {k: round(v, 6) for k, v in p.masses_exact().items()}}
        if upstream_check:
            up = run_upstream([p.upstream_payload()])
            if up.get("status") == "ok":
                um = up["pieces"][0]["probabilities"]
                body["upstream_check"] = {"agreement": all(abs(float(um[k]) - body["piece"]["masses"][k]) <= 0.011
                                                           for k in um), "upstream_masses": um}
            else:
                body["upstream_check"] = {"agreement": None, **up}
        body["warnings"] = E.warnings_for([p], None, False)
        return _envelope("toxtrust_assess_evidence", inputs, body)
    except E.InputError as exc:
        return _error("toxtrust_assess_evidence", inputs, exc)


@mcp.tool()
def toxtrust_combine_evidence(evidence: list[EvidenceIn], question: str = "",
                              rule: Literal["auto", "Dempster", "Yager", "Inagaki"] = "auto",
                              inagaki_scale: float = 0.5, max_uncertainty: float = 0.3, min_belief: float = 0.5,
                              woe: bool = False, upstream_check: bool = True) -> dict[str, Any]:
    """Combine >=2 independent evidence pieces answering the SAME binary question (one substance, one endpoint).
    Returns per-piece masses, the combination (rule, conflict K, masses, belief, plausibility, decision),
    exact-arithmetic shadow values, an upstream cross-check and warnings."""
    raw = _dump(evidence)
    inputs = {"evidence": raw, "question": question, "rule": rule, "inagaki_scale": inagaki_scale,
              "max_uncertainty": max_uncertainty, "min_belief": min_belief, "woe": woe}
    try:
        pieces = E.parse_pieces(raw)
        body = {"status": "ok", "question": question,
                "pieces": [E.piece_report(p, max_uncertainty, min_belief) for p in pieces],
                **_combine_block(pieces, rule, inagaki_scale, max_uncertainty, min_belief, woe, upstream_check)}
        return _envelope("toxtrust_combine_evidence", inputs, body)
    except E.InputError as exc:
        return _error("toxtrust_combine_evidence", inputs, exc)


def _sensitivity(pieces: list[E.Piece], max_uncertainty: float, min_belief: float) -> dict[str, Any]:
    variants: list[dict[str, Any]] = []

    def add(label: str, ps: list[E.Piece], rule: str, scale: float = 0.5) -> None:
        try:
            c = E.combine(ps, rule, scale, max_uncertainty, min_belief, False)
            variants.append({"variant": label, "rule": c["rule"], "masses": c["masses"], "conflict_K": c["conflict_K"],
                             "decision": c["decision"]})
        except E.InputError as exc:
            variants.append({"variant": label, "error": str(exc)})

    for r in ("Dempster", "Yager"):
        add(f"rule={r}", pieces, r)
    for s in (0.0, 0.25, 0.5, 0.75, 1.0):
        add(f"rule=Inagaki scale={s}", pieces, "Inagaki", s)
    if len(pieces) > 2:
        for p in pieces:
            add(f"leave-out={p.id} (auto)", [q for q in pieces if q is not p], "auto")
    groups: dict[str, list[E.Piece]] = {}
    for p in pieces:
        if p.independence_group:
            groups.setdefault(p.independence_group, []).append(p)
    if any(len(v) > 1 for v in groups.values()):
        dedup, seen = [], set()
        for p in pieces:
            g = p.independence_group
            if g and g in seen:
                continue
            if g:
                seen.add(g)
            dedup.append(p)
        if len(dedup) >= 2:
            add("one-piece-per-independence-group (auto)", dedup, "auto")
    decisions = sorted({v["decision"] for v in variants if "decision" in v})
    pos = [v["masses"]["positive"] for v in variants if "masses" in v]
    neg = [v["masses"]["negative"] for v in variants if "masses" in v]
    return {"variants": variants, "decisions_observed": decisions, "robust": len(decisions) == 1,
            "range_m_positive": [min(pos), max(pos)] if pos else None,
            "range_m_negative": [min(neg), max(neg)] if neg else None}


@mcp.tool()
def toxtrust_rule_sensitivity(evidence: list[EvidenceIn], max_uncertainty: float = 0.3,
                              min_belief: float = 0.5) -> dict[str, Any]:
    """Robustness check: re-run the combination under Dempster, Yager, Inagaki (scale 0-1), leave-one-out and
    one-piece-per-independence-group. A decision is 'robust' only if every variant agrees."""
    raw = _dump(evidence)
    inputs = {"evidence": raw, "max_uncertainty": max_uncertainty, "min_belief": min_belief}
    try:
        pieces = E.parse_pieces(raw)
        if len(pieces) < 2:
            raise E.InputError("sensitivity needs at least 2 evidence pieces")
        body = {"status": "ok", **_sensitivity(pieces, max_uncertainty, min_belief),
                "warnings": E.warnings_for(pieces, None, False)}
        return _envelope("toxtrust_rule_sensitivity", inputs, body)
    except E.InputError as exc:
        return _error("toxtrust_rule_sensitivity", inputs, exc)


def _substance_result(s: SubstanceIn, rule: str, inagaki_scale: float, max_uncertainty: float,
                      min_belief: float, upstream_check: bool) -> dict[str, Any]:
    raw = _dump(s.evidence)
    if not raw:
        return {"id": s.id, "role": s.role, "status": "UNKNOWN", "n_pieces": 0,
                "note": "No evidence supplied: hazard unknown, not negative."}
    pieces = E.parse_pieces(raw)
    reports = [E.piece_report(p, max_uncertainty, min_belief) for p in pieces]
    if len(pieces) == 1:
        r = reports[0]
        res = {"masses": r["masses"], "belief": r["belief"], "plausibility_dst": r["plausibility_dst"],
               "decision": r["decision"], "rule": None, "conflict_K": None}
        extra: dict[str, Any] = {"warnings": E.warnings_for(pieces, None, False)}
    else:
        blk = _combine_block(pieces, rule, inagaki_scale, max_uncertainty, min_belief, False, upstream_check)
        c = blk["combination"]
        res = {k: c[k] for k in ("masses", "belief", "plausibility_dst", "decision", "rule", "conflict_K")}
        extra = {"warnings": blk["warnings"], "upstream_check": blk.get("upstream_check"),
                 "robustness": _sensitivity(pieces, max_uncertainty, min_belief)}
    hazard_interval = [res["belief"]["positive"], res["plausibility_dst"]["positive"]]
    return {"id": s.id, "role": s.role, "status": "EVALUATED", "n_pieces": len(pieces), **res,
            "hazard_interval_positive": hazard_interval, "pieces": reports, **extra}


@mcp.tool()
def toxtrust_compare_substances(endpoint: str, question: str, substances: list[SubstanceIn],
                                rule: Literal["auto", "Dempster", "Yager", "Inagaki"] = "auto",
                                inagaki_scale: float = 0.5, max_uncertainty: float = 0.3, min_belief: float = 0.5,
                                upstream_check: bool = True) -> dict[str, Any]:
    """Substitution helper for ONE endpoint: integrate evidence per substance (target + candidates) and compare each
    candidate with the target by belief/plausibility interval separation on the POSITIVE (hazard) class.
    'lower_hazard_supported' requires Pl_dst(pos|candidate) < Bel(pos|target) AND a 'negative' candidate decision
    (separation without a decisive candidate is 'lower_hazard_indicated_weak'); 'higher_hazard_supported' requires
    Bel(pos|candidate) > Pl_dst(pos|target); otherwise 'not_distinguishable'. Never aggregates across endpoints."""
    raw = {"endpoint": endpoint, "question": question, "substances": [s.model_dump() for s in substances],
           "rule": rule, "inagaki_scale": inagaki_scale, "max_uncertainty": max_uncertainty, "min_belief": min_belief}
    try:
        targets = [s for s in substances if s.role == "target"]
        if len(targets) != 1:
            raise E.InputError("exactly one substance with role 'target' is required")
        ids = [s.id for s in substances]
        if len(set(ids)) != len(ids):
            raise E.InputError("substance ids must be unique")
        results = [_substance_result(s, rule, inagaki_scale, max_uncertainty, min_belief, upstream_check)
                   for s in substances]
        t = next(r for r in results if r["role"] == "target")
        comparisons = []
        for r in results:
            if r["role"] != "candidate":
                continue
            if r["status"] == "UNKNOWN" or t["status"] == "UNKNOWN":
                rel, why = "unknown", "missing evidence for candidate or target"
            else:
                cb, cp = r["hazard_interval_positive"]
                tb, tp = t["hazard_interval_positive"]
                if cp < tb and r.get("decision") == "negative":
                    rel, why = "lower_hazard_supported", f"Pl(pos|cand)={cp} < Bel(pos|target)={tb} and candidate decided negative"
                elif cp < tb:
                    rel, why = ("lower_hazard_indicated_weak",
                                f"Pl(pos|cand)={cp} < Bel(pos|target)={tb} but candidate evidence is not decisive "
                                f"(decision '{r.get('decision')}'): data gap, not an advantage")
                elif cb > tp:
                    rel, why = "higher_hazard_supported", f"Bel(pos|cand)={cb} > Pl(pos|target)={tp}"
                else:
                    rel, why = "not_distinguishable", f"intervals overlap: cand [{cb},{cp}] vs target [{tb},{tp}]"
            robust = (r.get("robustness") or {}).get("robust")
            comparisons.append({"candidate": r["id"], "relation_to_target": rel, "basis": why,
                                "candidate_decision": r.get("decision"), "target_decision": t.get("decision"),
                                "candidate_robust": robust, "target_robust": (t.get("robustness") or {}).get("robust")})
        body = {"status": "ok", "endpoint": endpoint, "question": question, "substances": results,
                "comparisons": comparisons,
                "interpretation": "Relations are endpoint-specific weight-of-evidence statements on the inputs supplied. "
                                  "'lower_hazard_supported' is not 'safe'; 'not_distinguishable' and 'unknown' must not "
                                  "be reported as an advantage."}
        return _envelope("toxtrust_compare_substances", raw, body)
    except E.InputError as exc:
        return _error("toxtrust_compare_substances", raw, exc)


def main() -> None:
    ap = argparse.ArgumentParser(description="TOXTRUST MCP server")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8005)
    a = ap.parse_args()
    if a.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.run("streamable-http", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
