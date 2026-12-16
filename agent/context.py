"""Ctx = everything an agent needs for one run, plus helpers that log every MCP call and document search."""
import time
import uuid

from .events import EventLog, Masker
from .mcp_client import MCPClient, ToolError
from .rag import Retriever


class Span:
    """A step that takes time. Emits a 'running' event now and a final event (same ref) when it ends."""

    def __init__(self, ctx: "Ctx", type: str, agent: str, title: str, details=None):
        self.ctx, self.type, self.agent, self.title = ctx, type, agent, title
        self.ref = uuid.uuid4().hex[:8]
        self.t0 = time.monotonic()
        self.start_details = dict(details or {})
        ctx.events.emit(ctx.run_id, ctx.role, type, agent, title, "running", self.start_details, None, self.ref)

    def end(self, status: str = "ok", details=None, title: str | None = None) -> dict:
        """The final event repeats the start details, so a finished card is complete on its own."""
        ms = int((time.monotonic() - self.t0) * 1000)
        return self.ctx.events.emit(self.ctx.run_id, self.ctx.role, self.type, self.agent, title or self.title,
                                    status, {**self.start_details, **(details or {})}, ms, self.ref)


class Ctx:
    def __init__(self, run_id: str, role: str, events: EventLog, masker: Masker, retriever: Retriever,
                 crm: MCPClient, llm, call_date=None):
        self.run_id, self.role, self.events, self.masker = run_id, role, events, masker
        self.retriever, self.crm, self.llm, self.call_date = retriever, crm, llm, call_date

    # -- logging helpers
    def emit(self, type, agent, title, status="ok", details=None):
        return self.events.emit(self.run_id, self.role, type, agent, title, status, details)

    def span(self, type, agent, title, details=None) -> Span:
        return Span(self, type, agent, title, details)

    def stage(self, name: str, state: str, detail: str = ""):
        """Progress marker for the pipeline bar in the UI. state: running | done | error | skipped"""
        self.emit("stage", "Supervisor", name, state, {"stage": name, "state": state, "detail": detail})

    # -- MCP (CRM) calls
    def _learn_names(self, obj):
        """Teach the masker any person names that come back from the CRM before they are logged."""
        if isinstance(obj, dict):
            if "name" in obj and "email" in obj:
                self.masker.add_names(obj["name"])
            if "owner" in obj:
                self.masker.add_names(obj["owner"])
            for v in obj.values():
                self._learn_names(v)
        elif isinstance(obj, list):
            for v in obj:
                self._learn_names(v)

    def mcp(self, agent: str, tool: str, **args) -> dict:
        """One call to the CRM MCP server. The role is added here, so an AI model can never choose it."""
        span = self.span("mcp", agent, f"CRM MCP server: {tool}",
                         {"server": "crm (MCP over stdio)", "tool": tool, "arguments": {"role": self.role, **args}})
        try:
            result = self.crm.call(tool, role=self.role, **args)
        except ToolError as exc:
            span.end("refused", {"error": str(exc), "hint": "The tool checked the role and refused the action."})
            raise
        self._learn_names(result)
        span.end("ok", {"response": result})
        return result

    # -- document search (RAG)
    def retrieve(self, agent: str, query: str, kinds=None, account_id=None, k=3) -> list[dict]:
        span = self.span("rag", agent, "Document search", {"query": query, "document_types": kinds or "all"})
        found = self.retriever.search(query, kinds=kinds, account_id=account_id, k=k)
        span.end("ok", {"results": [{"citation": f["citation"], "relevance": f["score"],
                                     "coverage": f["coverage"], "excerpt": f["text"][:200]} for f in found]})
        return found
