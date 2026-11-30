"""End-to-end stdio smoke test through the MCP client SDK (the path Hermes uses)."""
import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXE = sys.argv[1]


async def main():
    params = StdioServerParameters(command=EXE, args=[])
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", [t.name for t in tools.tools])
            ev = [
                {"id": "flame-ames-v14", "source": "in silico", "outcome": "positive", "probability_positive": 0.82,
                 "reliability_positive": 0.78, "relevance": "probable",
                 "provenance": {"model": "FLAME AMES v14 (demo)", "AD": "inside"}},
                {"id": "derek-alert", "source": "alert", "outcome": "positive", "reliability": 0.65},
                {"id": "ames-OECD471", "source": "in vitro", "outcome": "negative", "reliability_negative": 0.9,
                 "provenance": {"citation": "demo"}},
            ]
            res = await s.call_tool("toxtrust_combine_evidence", {"evidence": ev, "question": "Ames mutagenicity"})
            payload = res.structured_content or json.loads(res.content[0].text)
            print(json.dumps({k: payload[k] for k in ("status", "combination", "upstream_check", "warnings")}, indent=1))
            res = await s.call_tool("toxtrust_rule_sensitivity", {"evidence": ev})
            p = res.structured_content or json.loads(res.content[0].text)
            print("sensitivity robust:", p["robust"], p["decisions_observed"], p["range_m_positive"])


asyncio.run(main())
