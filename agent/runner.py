"""Runs one agent: prompt -> model -> (tool calls -> model)* -> JSON answer.  Also: checks of what the model says."""
import json
import re
from difflib import SequenceMatcher

from .context import Ctx
from .groq_client import LLMError
from .tools import Tool, result_for_model
from .transcript import Turn, sentences


# ------------------------------------------------------------------ JSON handling
def extract_json(text: str) -> dict:
    """Pull one JSON object out of a model reply (handles ```json fences and chatter around the object)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M)
    try:
        value = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object found")
        value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("JSON answer is not an object")
    return value


def run_agent(ctx: Ctx, agent: str, system: str, user: str, tools: list[Tool] | None = None, *,
              purpose: str, model: str | None = None, max_tokens: int = 1800, max_rounds: int = 4,
              required_keys: tuple[str, ...] = ()) -> dict:
    """Let a model work as an agent. It may call tools for up to `max_rounds` rounds, then must answer in JSON."""
    tools = tools or []
    by_name = {t.name: t for t in tools}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    rounds = 0
    repaired = False
    while True:
        offer = tools if (tools and rounds < max_rounds) else None
        reply = ctx.llm.chat(ctx, agent, f"{purpose} (round {rounds + 1})" if rounds else purpose, messages,
                             [t.spec() for t in offer] if offer else None, model, max_tokens)
        if reply["tool_calls"] and offer:
            rounds += 1
            messages.append({"role": "assistant", "content": reply["content"] or None, "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in reply["tool_calls"]]})
            for call in reply["tool_calls"]:
                messages.append({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                 "content": _execute(ctx, agent, by_name, call)})
            continue
        try:
            data = extract_json(reply["content"])
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise ValueError(f"missing keys {missing}")
            return data
        except ValueError as exc:
            if repaired:
                raise LLMError(f"{agent}: the model did not return valid JSON ({exc}).") from exc
            repaired = True
            ctx.emit("guard", agent, "Answer was not valid JSON: asking the model to fix it", "info", {"problem": str(exc)})
            messages.append({"role": "assistant", "content": reply["content"] or "(empty)"})
            messages.append({"role": "user", "content": "Your reply was not usable (" + str(exc) + "). Reply again with "
                             "ONLY the JSON object described in the instructions, no other text."})


def _execute(ctx: Ctx, agent: str, by_name: dict, call: dict) -> str:
    """Run one tool the model asked for. Errors are given back to the model instead of crashing the run."""
    tool = by_name.get(call["name"])
    span = ctx.span("tool", agent, f"Tool call: {call['name']}", {"requested_by_model": True, "arguments": call["arguments"]})
    if tool is None:
        span.end("error", {"error": "unknown tool"})
        return json.dumps({"error": f"unknown tool {call['name']}"})
    try:
        result = tool.run(ctx, agent, call["arguments"] if isinstance(call["arguments"], dict) else {})
    except Exception as exc:  # includes a role refusal from the MCP tool
        span.end("error", {"error": str(exc)})
        return json.dumps({"error": str(exc)})
    text = result_for_model(result)
    span.end("ok", {"result_preview": text[:600]})
    return text


# ------------------------------------------------------------------ checks on model output (guardrails)
def _norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip(" .…\"'")


def norm_ts(ts) -> str:
    """'14:20' or '00:14:20' -> '00:14:20'; anything else -> ''."""
    m = re.fullmatch(r"\s*(?:(\d+):)?(\d+):(\d+)\s*", str(ts or ""))
    return f"{int(m.group(1) or 0):02d}:{int(m.group(2)):02d}:{int(m.group(3)):02d}" if m else ""


def snap_quote(turns: list[Turn], quote: str, ts: str = "", role: str | None = None):
    """Find `quote` in the transcript. Returns (turn, exact_transcript_sentence) or None if the model made it up.
    A near-match (>= 0.85 similar) is snapped to the real sentence, so only real words are ever shown."""
    q = _norm(quote or "")
    if len(q) < 5:
        return None
    ts = norm_ts(ts)
    pool = [t for t in turns if t.ts == ts] + [t for t in turns if t.ts != ts]
    pool = [t for t in pool if role is None or t.role == role]
    for t in pool:
        if q in _norm(t.text):
            real = next((s for s in sentences(t.text) if q in _norm(s)), None)
            return t, (real if real and len(_norm(real)) <= len(q) * 1.6 else quote.strip())
    best, best_ratio = None, 0.0
    for t in pool:
        for s in sentences(t.text):
            ratio = SequenceMatcher(None, q, _norm(s)).ratio()
            if ratio > best_ratio:
                best, best_ratio = (t, s), ratio
    return best if best_ratio >= 0.85 else None
