"""Client for Groq's OpenAI-compatible chat API (free tier: openai/gpt-oss-120b / gpt-oss-20b).

What it adds on top of a plain HTTP call:
* every AI call is logged as a live event (prompt preview, answer, reasoning, tool calls, tokens, time)
* a token-budget throttle so we stay under the free plan's tokens-per-minute limit
* automatic wait-and-retry on HTTP 429 (rate limit) and 5xx errors, each wait is visible in the log
"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
TEXT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
VISION_MODEL = "qwen/qwen3.8-27b"


class LLMError(Exception):
    pass


@dataclass
class Settings:
    """Runtime settings. The key lives in server memory only (or in the GROQ_API_KEY environment variable)."""
    api_key: str = ""
    model: str = TEXT_MODELS[0]
    vision_model: str = VISION_MODEL
    base_url: str = DEFAULT_BASE_URL
    tpm_limit: int = 7000  # free plan allows 8,000 tokens per minute; keep a safety margin
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class TokenBudget:
    """Sliding 60-second window of tokens used. wait_time() says how long to pause before the next call."""

    def __init__(self, limit: int, clock=time.monotonic):
        self.limit, self.clock = limit, clock
        self.used: deque[tuple[float, int]] = deque()
        self.lock = threading.Lock()

    def _trim(self, now):
        while self.used and now - self.used[0][0] >= 60:
            self.used.popleft()

    def wait_time(self, estimate: int) -> float:
        with self.lock:
            now = self.clock()
            self._trim(now)
            total = sum(t for _, t in self.used)
            if total + estimate <= self.limit or not self.used:
                return 0.0
            for stamp, tokens in self.used:  # wait until enough old usage has expired
                total -= tokens
                if total + estimate <= self.limit:
                    return max(stamp + 60 - now, 0.0) + 0.5
            return max(self.used[-1][0] + 60 - now, 0.0) + 0.5

    def record(self, tokens: int):
        with self.lock:
            self.used.append((self.clock(), tokens))


def _preview(messages: list[dict], limit: int = 900) -> str:
    """Readable preview of the last user message (images are shown as a placeholder, never as base64)."""
    for m in reversed(messages):
        if m["role"] in ("user", "tool"):
            c = m["content"]
            if isinstance(c, list):
                c = " ".join(p["text"] if p.get("type") == "text" else "[image]" for p in c)
            return (c or "")[:limit]
    return ""


def _estimate_tokens(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            n += sum(len(p.get("text", "")) if p.get("type") == "text" else 1500 for p in c)  # image ~ 1.5k tokens
        else:
            n += len(c or "")
        n += len(json.dumps(m.get("tool_calls", [])))
    return int(n / 3.3)


class GroqClient:
    def __init__(self, settings: Settings, sleep=time.sleep, clock=time.monotonic):
        self.settings, self.sleep, self.clock = settings, sleep, clock
        self.budgets: dict[str, TokenBudget] = {}
        self._blk = threading.Lock()

    @property
    def name(self) -> str:
        return self.settings.model

    def _budget(self, model: str) -> TokenBudget:
        with self._blk:
            if model not in self.budgets or self.budgets[model].limit != self.settings.tpm_limit:
                self.budgets[model] = TokenBudget(self.settings.tpm_limit, self.clock)
            return self.budgets[model]

    # ---- the only place that touches the network (tests replace it)
    def _post(self, payload: dict, timeout: int = 90) -> tuple[int, dict, dict]:
        req = urllib.request.Request(
            self.settings.base_url.rstrip("/") + "/chat/completions", json.dumps(payload).encode(),
            {"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json",
             "User-Agent": "sales-call-intelligence/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers), json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw)
            except ValueError:
                body = {"error": {"message": raw[:300]}}
            return exc.code, dict(exc.headers), body
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f"Could not reach the Groq API ({exc}). Check your internet connection.") from exc

    @staticmethod
    def _retry_seconds(headers: dict, body: dict) -> float:
        h = {k.lower(): v for k, v in headers.items()}
        if "retry-after" in h:
            try:
                return float(h["retry-after"])
            except ValueError:
                pass
        m = re.search(r"try again in ([\d.]+)\s*(ms|s|m)", json.dumps(body))
        if m:
            v = float(m.group(1))
            return v / 1000 if m.group(2) == "ms" else v * 60 if m.group(2) == "m" else v
        return 5.0

    def chat(self, ctx, agent: str, purpose: str, messages: list[dict], tools: list[dict] | None = None,
             model: str | None = None, max_tokens: int = 1500, effort: str = "low") -> dict:
        """One AI call. Returns {content, tool_calls, reasoning, usage, finish_reason, message}."""
        s = self.settings
        if not s.api_key:
            raise LLMError("No Groq API key. Open Settings in the page (or set GROQ_API_KEY) and paste your key.")
        model = model or s.model
        is_oss = model.startswith("openai/gpt-oss")
        payload = {"model": model, "messages": messages, "temperature": 0.2, "max_completion_tokens": max_tokens,
                   "stream": False}
        if is_oss:
            payload["reasoning_effort"] = effort
            payload["include_reasoning"] = True
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = "auto"

        span = ctx.span("llm", agent, f"AI call: {purpose}", {
            "model": model, "provider": "Groq", "messages_in_context": len(messages),
            "prompt_preview": _preview(messages), "tools_offered": [t["name"] for t in tools or []],
            "max_output_tokens": max_tokens})
        budget = self._budget(model)
        estimate = _estimate_tokens(messages) + min(max_tokens, 900)
        attempt = 0
        while True:
            wait = budget.wait_time(estimate)
            if wait > 0:
                ctx.emit("wait", agent, f"Waiting {wait:.0f}s to stay inside the free plan's token limit", "info",
                         {"reason": f"free plan allows about 8,000 tokens per minute for {model}", "seconds": round(wait, 1)})
                self.sleep(wait)
                continue
            status, headers, body = self._post(payload)
            if status == 200:
                break
            err = (body.get("error") or {}).get("message", str(body))[:400]
            attempt += 1
            if status == 400 and "reasoning" in err.lower() and "include_reasoning" in payload:
                payload.pop("include_reasoning")  # this model/endpoint does not accept it: retry without
                ctx.emit("guard", agent, "Retrying without include_reasoning", "info", {"error": err})
                continue
            if status in (429, 500, 502, 503) and attempt <= 5:
                secs = self._retry_seconds(headers, body) if status == 429 else 2.0 * attempt
                ctx.emit("wait", agent, f"Groq answered {status}; retrying in {secs:.0f}s (attempt {attempt}/5)", "info",
                         {"status": status, "message": err, "seconds": round(secs, 1)})
                self.sleep(secs + 0.5)
                continue
            span.end("error", {"http_status": status, "error": err})
            if status == 401:
                raise LLMError("Groq rejected the API key (401). Check the key in Settings.")
            raise LLMError(f"Groq API error {status}: {err}")

        choice = body["choices"][0]
        msg = choice["message"]
        usage = body.get("usage") or {}
        budget.record(int(usage.get("total_tokens") or estimate))
        calls = []
        for tc in msg.get("tool_calls") or []:
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except ValueError:
                args = {"_unparsed": raw}
            calls.append({"id": tc["id"], "name": tc["function"]["name"], "arguments": args})
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        span.end("ok", {"model": body.get("model", model),
                        "finish_reason": choice.get("finish_reason"),
                        "answer_preview": (msg.get("content") or "")[:1200],
                        "reasoning_preview": reasoning[:700],
                        "tool_calls_requested": [{"tool": c["name"], "arguments": c["arguments"]} for c in calls],
                        "tokens": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens"),
                                   "total": usage.get("total_tokens")}})
        return {"content": msg.get("content") or "", "tool_calls": calls, "reasoning": reasoning,
                "usage": usage, "finish_reason": choice.get("finish_reason"), "message": msg}
