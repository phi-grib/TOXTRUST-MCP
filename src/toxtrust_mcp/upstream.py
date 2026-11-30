"""Run the unmodified upstream TOXTRUST classes in a killable subprocess.

Upstream rule functions can loop forever (see engine.UPSTREAM_DEVIATIONS) and print
to stdout, which would corrupt a stdio MCP stream. Each call therefore runs in a
forkserver child with stdout redirected and a hard timeout.
"""
from __future__ import annotations

import contextlib
import io
import multiprocessing as mp
from typing import Any

_CTX = mp.get_context("forkserver")
try:
    _CTX.set_forkserver_preload(["toxtrust.evidence", "toxtrust.combination", "pandas", "numpy"])
except Exception:  # pragma: no cover
    pass


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
    except Exception:  # pragma: no cover
        pass
    return o


def _worker(payloads, options, combine, q):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from toxtrust.evidence import Evidence
            from toxtrust.combination import Combination
            pieces = []
            for p in payloads:
                e = Evidence()
                ok, msg = e.addEvidence(p)
                if not ok:
                    q.put({"status": "error", "message": f"{p['name']}: {msg}"})
                    return
                ok, res = e.returnResults()
                pieces.append({"id": p["name"], "weight": p["weight"], **res})
            out = {"status": "ok", "pieces": pieces}
            if combine:
                c = Combination(dict(options))
                for p in pieces:
                    c.addItem(p["id"], p["weight"], p["probabilities"])
                ok, msg = c.executeCombination()
                out["combination_message"] = msg
                if not ok:
                    out["status"] = "error"
                else:
                    ok, res = c.returnResults()
                    out["combination"] = res
                    out["rule"] = c.rule.get("rule")
        q.put(_clean(out))
    except Exception as exc:  # pragma: no cover
        q.put({"status": "error", "message": repr(exc)})


def run_upstream(payloads: list[dict], options: dict | None = None, combine: bool = False,
                 timeout: float = 8.0) -> dict[str, Any]:
    q = _CTX.Queue()
    proc = _CTX.Process(target=_worker, args=(payloads, options or {}, combine, q), daemon=True)
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.kill()
        proc.join(2)
        return {"status": "timeout",
                "message": f"upstream TOXTRUST did not terminate within {timeout}s "
                           "(known non-terminating renormalisation loop)"}
    try:
        return q.get(timeout=1)
    except Exception:
        return {"status": "error", "message": f"upstream worker exited with code {proc.exitcode} and no result"}


def compare(engine_masses: dict, upstream: dict, tol: float = 0.011) -> dict[str, Any]:
    if upstream.get("status") != "ok" or "combination" not in upstream:
        return {"agreement": None, "upstream_status": upstream.get("status"),
                "upstream_message": upstream.get("message") or upstream.get("combination_message")}
    um = upstream["combination"]["probabilities"]
    diffs = {k: round(abs(float(um[k]) - float(engine_masses[k])), 4) for k in ("negative", "uncertain", "positive")}
    return {"agreement": all(d <= tol for d in diffs.values()), "abs_diff": diffs,
            "upstream_masses": um, "upstream_rule": upstream.get("rule"), "upstream_status": "ok"}
