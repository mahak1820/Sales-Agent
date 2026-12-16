"""Tools that the AI models can call (function calling).

The model decides WHEN to call them and with WHAT arguments. The role and account are fixed by the system,
so a model can never read another account or act as a different role.
"""
import json
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable  # run(ctx, agent, args) -> JSON-serialisable result

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def search_docs_tool(kinds: list[str], account_id: str, seen: set[str]) -> Tool:
    """RAG tool. `seen` collects every citation returned, so the pipeline can later check the model only cites real ones."""
    def run(ctx, agent, args):
        kind = args.get("kind")
        use = [kind] if kind in kinds else kinds
        found = ctx.retrieve(agent, str(args.get("query", "")), kinds=use, account_id=account_id, k=3)
        seen.update(f["citation"] for f in found)
        return [{"citation": f["citation"], "text": f["text"], "relevance": f["score"], "coverage": f["coverage"]}
                for f in found]

    return Tool(
        "search_docs",
        "Search the company documents. Returns up to 3 excerpts, each with a citation label. Relevance and coverage "
        "(share of your query words found) tell you how well it matches; if no excerpt really answers the question, "
        "treat it as NOT FOUND. Allowed kinds: " + ", ".join(kinds) + ".",
        {"type": "object", "properties": {
            "query": {"type": "string", "description": "Short search query, e.g. 'SSO Okta support'"},
            "kind": {"type": "string", "enum": kinds, "description": "Type of document to search"}},
         "required": ["query"]},
        run)


def crm_tools(account_id: str) -> list[Tool]:
    """Read-only CRM tools. Each one is a real MCP call to the CRM server."""
    def opps(ctx, agent, args):
        return ctx.mcp(agent, "list_opportunities", account_id=account_id)["items"]

    def acts(ctx, agent, args):
        return ctx.mcp(agent, "list_activities", account_id=account_id)["items"]

    empty = {"type": "object", "properties": {}}
    return [Tool("crm_get_opportunity", "Get the current CRM opportunity record for this account (stage, amount, close "
                 "date, next step).", empty, opps),
            Tool("crm_list_activities", "List previously logged CRM activities for this account.", empty, acts)]


def result_for_model(result, limit: int = 3500) -> str:
    text = json.dumps(result, default=str)
    return text if len(text) <= limit else text[:limit] + '..."(truncated)'
