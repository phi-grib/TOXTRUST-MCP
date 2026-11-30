#!/usr/bin/env python3
"""Generate the illustrative worked example used in the integration proposal (SYNTHETIC inputs)."""
import json
import sys

from toxtrust_mcp import server as S



def main():
    E = S.EvidenceIn
    subs = [
        S.SubstanceIn(id="TARGET (synthetic)", role="target", evidence=[
            E(id="T-flame-ames", source="in silico", outcome="positive", probability_positive=0.86,
              reliability_positive=0.80, relevance="certain", independence_group="ames-public-training-set",
              provenance={"state": "MODEL PREDICTION", "note": "synthetic"}),
            E(id="T-ames-OECD471", source="in vitro", outcome="positive", reliability_positive=0.85,
              provenance={"state": "MEASURED", "note": "synthetic"}),
            E(id="T-alert", source="alert", outcome="positive", reliability_positive=0.60,
              provenance={"state": "MODEL PREDICTION", "note": "synthetic aromatic-amine alert"}),
        ]),
        S.SubstanceIn(id="CANDIDATE A (synthetic)", role="candidate", evidence=[
            E(id="A-flame-ames", source="in silico", outcome="negative", probability_negative=0.90,
              reliability_negative=0.85, relevance="certain", independence_group="ames-public-training-set"),
            E(id="A-ames-OECD471", source="in vitro", outcome="negative", reliability_negative=0.90),
        ]),
        S.SubstanceIn(id="CANDIDATE B (synthetic)", role="candidate", evidence=[
            E(id="B-flame-ames", source="in silico", outcome="negative", probability_negative=0.70,
              reliability_negative=0.85, relevance="doubted", provenance={"AD": "outside"}),
        ]),
        S.SubstanceIn(id="CANDIDATE C (synthetic)", role="candidate", evidence=[
            E(id="C-flame-ames", source="in silico", outcome="negative", reliability_negative=0.80),
            E(id="C-ames-lit", source="literature", outcome="positive", reliability_positive=0.75),
        ]),
        S.SubstanceIn(id="CANDIDATE D (synthetic)", role="candidate", evidence=[]),
    ]
    res = S.toxtrust_compare_substances("genotoxicity", "Is the substance mutagenic in bacteria (Ames, OECD TG 471)?", subs)
    json.dump(res, open(sys.argv[1], "w"), indent=1, default=str)
    for s in res["substances"]:
        print(s["id"], s["status"], s.get("rule"), s.get("conflict_K"), s.get("masses"), s.get("hazard_interval_positive"),
              s.get("decision"), (s.get("robustness") or {}).get("robust"), (s.get("robustness") or {}).get("decisions_observed"))
    for c in res["comparisons"]:
        print(c["candidate"], c["relation_to_target"], c["candidate_robust"], "|", c["basis"])
    print("inputs_sha256", res["inputs_sha256"])


if __name__ == "__main__":  # required: upstream cross-check uses a forkserver
    main()
