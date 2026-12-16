"""Event log = the audit log AND the live activity feed shown in the UI.

Every AI call, MCP call, tool call, document search, guardrail check, approval and refusal becomes one event.
Personal data (names, phones, e-mails, account numbers) and API keys are masked BEFORE an event is stored.
"""
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

PHONE = re.compile(r"(?<![\d-])(?!\d{4}-\d{2}-\d{2})\+?\d[\d\s().-]{7,}\d")  # not ISO dates like 2027-06-30
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
ACCOUNT_NO = re.compile(r"\b(ACC)-(\d+)\b")
LICENCE = re.compile(r"\b[A-Z]{2,3}\d{6,}\b")
API_KEY = re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b")


class Masker:
    """Hides names, phone numbers, e-mails, account/licence numbers and API keys."""

    def __init__(self):
        self.names: set[str] = set()
        self._lock = threading.Lock()

    def add_names(self, *names: str) -> None:
        with self._lock:
            for full in names:
                if not full:
                    continue
                self.names.add(full)
                self.names.update(p for p in full.split() if len(p) > 2)

    @staticmethod
    def _hide(word: str) -> str:
        return word[0] + "*" * (len(word) - 1)

    def mask(self, text: str) -> str:
        text = API_KEY.sub("[API KEY]", text)
        text = EMAIL.sub("[EMAIL]", text)
        text = PHONE.sub(lambda m: "[PHONE ***" + re.sub(r"\D", "", m.group())[-2:] + "]"
                         if len(re.sub(r"\D", "", m.group())) >= 8 else m.group(), text)
        text = ACCOUNT_NO.sub(lambda m: f"{m.group(1)}-{'*' * max(len(m.group(2)) - 2, 0)}{m.group(2)[-2:]}", text)
        text = LICENCE.sub("[LICENCE ***]", text)
        with self._lock:
            names = sorted(self.names, key=len, reverse=True)  # longest first: "Priya Raman" before "Priya"
        for name in names:
            text = re.sub(rf"\b{re.escape(name)}\b",
                          lambda m: " ".join(self._hide(w) for w in m.group().split()), text)
        return text

    def mask_obj(self, obj):
        if isinstance(obj, str):
            return self.mask(obj)
        if isinstance(obj, dict):
            return {k: self.mask_obj(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.mask_obj(v) for v in obj]
        return obj


class EventLog:
    def __init__(self, path: Path, masker: Masker):
        self.path, self.masker = Path(path), masker
        self.lock = threading.Lock()
        self.mem: dict[str, list[dict]] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, run_id: str, role: str, type: str, agent: str, title: str, status: str = "ok",
             details=None, duration_ms: int | None = None, ref: str | None = None) -> dict:
        """type: stage | llm | tool | mcp | rag | guard | step | human | wait | system
        status: running | ok | error | refused | blocked | info"""
        with self.lock:
            events = self.mem.setdefault(run_id, [])
            entry = {"seq": len(events) + 1, "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                     "run_id": run_id, "role": role, "type": type, "agent": agent,
                     "title": self.masker.mask(title), "status": status, "duration_ms": duration_ms,
                     "ref": ref or uuid.uuid4().hex[:8], "details": self.masker.mask_obj(details or {})}
            events.append(entry)
            with self.path.open("a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def since(self, run_id: str, after: int = 0) -> list[dict]:
        with self.lock:
            return [e for e in self.mem.get(run_id, []) if e["seq"] > after]

    def all(self, run_id: str) -> list[dict]:
        return self.since(run_id, 0)
