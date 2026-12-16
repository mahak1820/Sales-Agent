"""The agents and the Supervisor.

Vision reader   -> reads slides/screenshots shared on the call (multimodal model)
Summary agent   -> summarises the call; every quote is checked against the transcript
Deal agent      -> scores the deal; calls tools (document search, CRM over MCP) and must back scores with quotes
Follow-up agent -> drafts the email; answers customer questions ONLY from retrieved documents, with citations
Compliance      -> blocks unapproved discounts / product promises (AI review + deterministic safety net)
CRM agent       -> proposes CRM updates; a human must approve before anything is written

All analysis is done by the AI model. The code around it only orchestrates, verifies and enforces rules.
"""
import base64
import io
import json
import re
import threading
import time
import uuid
from datetime import date
from pathlib import Path

from PIL import Image

from .context import Ctx
from .events import EventLog, Masker
from .groq_client import GroqClient, LLMError
from .mcp_client import MCPClient, ToolError
from .rag import Retriever
from .runner import norm_ts, run_agent, snap_quote
from .tools import crm_tools, search_docs_tool
from .transcript import Turn, parse_transcript, sentences

STAGES = ["Discovery", "Evaluation", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]
DIMENSIONS = ["budget", "decision_maker", "need", "timeline", "competition"]
PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|per cent)", re.I)
DISCOUNT_CTX = re.compile(r"discount|\boff\b|get you to|stretch|reduction|saving", re.I)
PROMISE = re.compile(r"\bguarantee[sd]?\b|\bpromise[sd]?\b|\bwill (?:definitely )?(?:add|build|release|deliver|have)\b|"
                     r"\broadmap\b|\bcoming soon\b|\b100% uptime\b", re.I)
SOURCE_TAG = re.compile(r"\[Source:\s*([^\]]+)\]")

# ------------------------------------------------------------------ prompts
SUMMARY_SYSTEM = """You are the Summary agent in an enterprise sales-intelligence system.
Read a speaker-labelled sales call transcript. Each line looks like: [hh:mm:ss] Speaker (Rep|Customer): text
You may also get notes extracted from slides or screenshots shared on the call.
Reply with ONLY one JSON object (no markdown, no commentary) of exactly this shape:
{"overview": "2-3 sentences for a sales leader",
 "key_points": [{"topic": "pain|budget|decision|timeline|product|pricing|competition|other", "text": "...", "timestamp": "hh:mm:ss"}],
 "customer_questions": [{"timestamp": "hh:mm:ss", "question": "question asked by the customer, copied word for word"}],
 "commitments": [{"timestamp": "hh:mm:ss", "quote": "sentence where the REP promised to do something, copied word for word"}],
 "discounts": [{"timestamp": "hh:mm:ss", "percent": 30, "quote": "sentence that mentions a discount, copied word for word"}],
 "competitors": [{"name": "...", "timestamp": "hh:mm:ss", "quote": "sentence naming the competitor, copied word for word"}],
 "shared_material": ["what the shared slides or screenshots show and how it relates to the call"]}
Rules: timestamps must exist in the transcript. Everything in "quote" or "question" must be copied exactly from the
transcript. Only report what was said. Use [] when nothing applies. Customer requests for a discount belong in
"discounts", not in "customer_questions"."""

DEAL_SYSTEM = """You are the Deal agent in an enterprise sales-intelligence system. Score the opportunity on five
dimensions using ONLY evidence in the transcript. Scores: 2 = strong, 1 = partial, 0 = absent or negative, null = not discussed.
- budget: the customer names an amount or says funds are approved
- decision_maker: it is clear who decides or signs and that person is engaged
- need: the customer describes a concrete, costly business problem
- timeline: a dated decision or go-live deadline exists
- competition: 2 = no competitor or we are preferred; 1 = competitor evaluated, no clear leader; 0 = a competitor is ahead or cheaper; null = not discussed
FIRST call your tools: search_docs with kind=past_deal for notes about earlier deals with this account, and
crm_get_opportunity for the CRM record. THEN answer.
Reply with ONLY one JSON object (no markdown) of exactly this shape:
{"dimensions": {"budget": {"score": 2, "rationale": "...", "evidence": [{"timestamp": "hh:mm:ss", "quote": "..."}]},
 "decision_maker": {...}, "need": {...}, "timeline": {...}, "competition": {...}},
 "risks": [{"type": "competitor|price_pressure|timeline|budget|champion|other", "severity": "high|medium|low", "detail": "...", "timestamp": "hh:mm:ss", "quote": "..."}],
 "unknowns": ["things still unknown or to be confirmed before the deal can progress"],
 "past_deal_context": [{"insight": "...", "citation": "citation label exactly as returned by search_docs"}]}
Every quote must be copied word for word from the transcript with its timestamp. A competitor mention is always a risk."""

FOLLOWUP_SYSTEM = """You are the Follow-up agent. Write a concise, professional follow-up email from the sales rep to the
customer contact, and list next steps.
Process: for EACH customer question you are given, call search_docs (kind product or pricing) and answer ONLY from what it
returns. If no excerpt really answers the question, do NOT guess: say the rep will confirm with the product team.
Cite every answer inline as [Source: <citation label exactly as returned>].
Faithfully recap the commitments the rep made on the call, including any price or discount the rep mentioned (a separate
Compliance agent reviews the draft before it can be sent). Do not invent prices, features, dates or numbers.
Reply with ONLY one JSON object (no markdown):
{"subject": "...", "body": "plain-text email, addressed to the contact, signed by the rep",
 "next_steps": ["..."],
 "answered_questions": [{"question": "...", "answer": "...", "citation": "..."}],
 "unanswered_questions": ["..."]}"""

COMPLIANCE_SYSTEM = """You are the Compliance agent. Check a customer email draft against the company policy excerpts.
Flag: (1) any discount above the maximum allowed in customer emails, (2) any promise of features, roadmap items, delivery
dates or performance that the product documentation does not support, (3) other commitments that need approval.
Statements with a [Source: ...] tag come from approved documentation and are allowed.
Reply with ONLY one JSON object (no markdown):
{"violations": [{"type": "unapproved_discount|product_promise|other", "text": "the offending sentence, copied exactly from the draft",
 "detail": "why it breaks the policy", "citation": "policy citation label", "fix": "how to rewrite it"}],
 "summary": "one sentence"}
Use "violations": [] when the draft complies. Do not flag compliant text."""

CRM_SYSTEM = """You are the CRM update agent. Propose updates to ONE opportunity based on the sales call.
Only change a field when the call clearly supports it. Allowed stages: Discovery, Evaluation, Proposal, Negotiation,
Closed Won, Closed Lost. next_step: one short imperative sentence based on what the rep committed to. close_date: ISO
YYYY-MM-DD, resolved from the customer's stated decision or signing date relative to the call date (the next such date
after the call). Keep the current value when the call gives no basis for a change.
Reply with ONLY one JSON object: {"stage": "...", "next_step": "...", "close_date": "YYYY-MM-DD", "reasoning": "..."}"""

VISION_PROMPT = ("This image was shared during a sales call (a slide or screenshot). Transcribe all visible text and "
                 "numbers exactly, then add one sentence saying what it shows.")


def fmt_transcript(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.ts}] {t.speaker} ({t.role}): {t.text}" for t in turns)


def _list(raw: dict, key: str) -> list:
    v = raw.get(key)
    return v if isinstance(v, list) else []


# ------------------------------------------------------------------ vision
def _image_data_url(data: bytes) -> tuple[str, tuple[int, int]]:
    with Image.open(io.BytesIO(data)) as im:
        im.thumbnail((1400, 1400))
        size = im.size
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "PNG")
        mime = "image/png"
        if buf.tell() > 3_000_000:  # Groq limit for base64 images is 4 MB
            buf = io.BytesIO()
            im.convert("RGB").save(buf, "JPEG", quality=85)
            mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode(), size


def read_shared_material(ctx: Ctx, files: list[dict], notes: str) -> list[dict]:
    agent, items = "Vision reader", []
    for f in files:
        try:
            url, size = _image_data_url(f["bytes"])
        except Exception:
            items.append({"name": f["name"], "description": "", "note": "Not an image: stored only."})
            ctx.emit("guard", agent, f"Skipped {f['name']}: not an image", "info")
            continue
        item = {"name": f["name"], "width": size[0], "height": size[1], "description": ""}
        try:
            reply = ctx.llm.chat(ctx, agent, f"Read shared slide/screenshot: {f['name']}", [{"role": "user", "content": [
                {"type": "text", "text": VISION_PROMPT}, {"type": "image_url", "image_url": {"url": url}}]}],
                model=ctx.llm.settings.vision_model, max_tokens=900)
            item["description"] = reply["content"].strip()
        except LLMError as exc:  # the call can still be analysed without the image
            item["error"] = str(exc)
            ctx.emit("guard", agent, f"Vision model unavailable; continuing without {f['name']}", "error", {"error": str(exc)})
        items.append(item)
    if notes.strip():
        items.append({"name": "Notes typed by the user", "description": notes.strip()})
    return items


# ------------------------------------------------------------------ Summary agent
def summary_agent(ctx: Ctx, turns: list[Turn], account: str, shared: list[dict]) -> dict:
    agent = "Summary agent"
    shared_text = "\n".join(f"- {s['name']}: {s['description']}" for s in shared if s.get("description")) or "(none)"
    user = f"Account: {account}\nTranscript:\n{fmt_transcript(turns)}\n\nNotes from shared slides/screenshots:\n{shared_text}"
    raw = run_agent(ctx, agent, SUMMARY_SYSTEM, user, purpose="Summarise the call", max_tokens=2500,
                    required_keys=("overview",))
    valid_ts = {t.ts for t in turns}
    out = {"overview": str(raw.get("overview", "")).strip(), "key_points": [], "customer_questions": [],
           "commitments": [], "discounts": [], "competitors": [],
           "shared_material": [str(x) for x in _list(raw, "shared_material")]}
    dropped, verified = [], 0
    for kp in _list(raw, "key_points"):
        ts = norm_ts(kp.get("timestamp"))
        if ts in valid_ts and kp.get("text"):
            out["key_points"].append({"topic": str(kp.get("topic", "other")), "text": str(kp["text"]), "timestamp": ts})
        else:
            dropped.append({"item": "key_point", "value": kp})
    for q in _list(raw, "customer_questions"):
        hit = snap_quote(turns, q.get("question"), q.get("timestamp"), role="Customer")
        if hit:
            out["customer_questions"].append({"timestamp": hit[0].ts, "speaker": hit[0].speaker, "question": hit[1]})
            verified += 1
        else:
            dropped.append({"item": "question", "value": q})
    for c in _list(raw, "commitments"):
        hit = snap_quote(turns, c.get("quote"), c.get("timestamp"), role="Rep")
        if hit:
            out["commitments"].append({"timestamp": hit[0].ts, "speaker": hit[0].speaker, "quote": hit[1]})
            verified += 1
        else:
            dropped.append({"item": "commitment", "value": c})
    for d in _list(raw, "discounts"):
        hit = snap_quote(turns, d.get("quote"), d.get("timestamp"))
        m = PERCENT.search(hit[1]) if hit else None
        if hit and m:
            out["discounts"].append({"timestamp": hit[0].ts, "who": hit[0].role, "percent": float(m.group(1)),
                                     "quote": hit[1]})
            verified += 1
        else:
            dropped.append({"item": "discount", "value": d})
    for c in _list(raw, "competitors"):
        hit = snap_quote(turns, c.get("quote"), c.get("timestamp"))
        name = str(c.get("name", "")).strip()
        if hit and name and name.lower() in hit[0].text.lower():
            out["competitors"].append({"name": name, "timestamp": hit[0].ts, "quote": hit[1]})
            verified += 1
        else:
            dropped.append({"item": "competitor", "value": c})
    ctx.emit("guard", agent, f"Verified {verified} quotes against the transcript"
             + (f"; removed {len(dropped)} unsupported item(s)" if dropped else ""),
             "info" if dropped else "ok", {"removed_because_not_in_transcript": dropped})
    return out


# ------------------------------------------------------------------ Deal agent
def deal_agent(ctx: Ctx, turns: list[Turn], summary: dict, account_id: str) -> dict:
    agent, seen = "Deal agent", set()
    tools = [search_docs_tool(["past_deal"], account_id, seen), *crm_tools(account_id)]
    facts = {"competitors_found": [c["name"] for c in summary["competitors"]],
             "discounts_found": [{"who": d["who"], "percent": d["percent"]} for d in summary["discounts"]]}
    user = f"Transcript:\n{fmt_transcript(turns)}\n\nFacts already extracted by the Summary agent: {json.dumps(facts)}"
    raw = run_agent(ctx, agent, DEAL_SYSTEM, user, tools, purpose="Score the deal", max_tokens=3500,
                    required_keys=("dimensions",))
    dims, notes = {}, []
    for name in DIMENSIONS:
        d = (raw.get("dimensions") or {}).get(name) or {}
        score = d.get("score")
        score = int(score) if isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= 2 else None
        evidence = []
        for e in d.get("evidence") or []:
            hit = snap_quote(turns, e.get("quote"), e.get("timestamp"))
            if hit:
                evidence.append({"timestamp": hit[0].ts, "speaker": hit[0].speaker, "quote": hit[1]})
        if score and not evidence:  # no proof, no points
            notes.append(f"{name}: score {score} lowered to 0 because no quote could be verified")
            score = 0
        dims[name] = {"score": score, "rationale": str(d.get("rationale", "")), "evidence": evidence}
    total = sum(d["score"] or 0 for d in dims.values())
    score = round(total / 10 * 100)
    risks = []
    for r in _list(raw, "risks"):
        hit = snap_quote(turns, r.get("quote"), r.get("timestamp"))
        if not hit:
            notes.append(f"risk removed (quote not in transcript): {str(r.get('detail'))[:80]}")
            continue
        sev = str(r.get("severity", "medium")).lower()
        risks.append({"type": str(r.get("type", "other")), "severity": sev if sev in ("high", "medium", "low") else "medium",
                      "detail": str(r.get("detail", "")), "timestamp": hit[0].ts, "quote": hit[1]})
    for c in summary["competitors"]:  # safety net: a competitor mention must always become a risk
        if not any(r["type"] == "competitor" and c["name"].lower() in (r["detail"] + r["quote"]).lower() for r in risks):
            sev = "high" if dims["competition"]["score"] == 0 else "medium"
            risks.append({"type": "competitor", "severity": sev, "detail": f"Customer mentioned competitor {c['name']}.",
                          "timestamp": c["timestamp"], "quote": c["quote"], "added_by": "guardrail"})
            notes.append(f"added competitor risk for {c['name']} from the Summary agent's findings")
    context = []
    for p in _list(raw, "past_deal_context"):
        if p.get("citation") in seen:
            context.append({"insight": str(p.get("insight", "")), "citation": p["citation"]})
        else:
            notes.append("past-deal insight removed: citation was not returned by document search")
    rating = "Strong" if score >= 70 else "Moderate" if score >= 40 else "Weak"
    ctx.emit("guard", agent, f"Score {score}/100 calculated in code from the model's 0-2 ratings; "
             f"evidence verified against the transcript", "info" if notes else "ok", {"notes": notes})
    return {"score": score, "rating": rating, "dimensions": dims, "risks": risks,
            "unknowns": [str(u) for u in _list(raw, "unknowns")], "context": context}


# ------------------------------------------------------------------ Follow-up agent
def followup_agent(ctx: Ctx, summary: dict, account: str, contact: str, rep: str, account_id: str) -> dict:
    agent, seen = "Follow-up agent", set()
    brief = {"account": account, "recipient": contact, "rep": rep,
             "customer_questions": [{"timestamp": q["timestamp"], "question": q["question"]} for q in summary["customer_questions"]],
             "rep_commitments": [c["quote"] for c in summary["commitments"]],
             "discounts_mentioned": [{"who": d["who"], "percent": d["percent"], "quote": d["quote"]} for d in summary["discounts"]],
             "call_overview": summary["overview"]}
    raw = run_agent(ctx, agent, FOLLOWUP_SYSTEM, json.dumps(brief), [search_docs_tool(["product", "pricing"], "", seen)],
                    purpose="Draft the follow-up email", max_tokens=3000, required_keys=("body",))
    body, removed = str(raw.get("body", "")), []

    def keep(m):
        if m.group(1).strip() in seen:
            return m.group(0)
        removed.append(m.group(1).strip())
        return ""
    body = SOURCE_TAG.sub(keep, body).replace("  ", " ")
    answered, unanswered = [], [str(q) for q in _list(raw, "unanswered_questions")]
    for a in _list(raw, "answered_questions"):
        if a.get("citation") in seen:
            answered.append({"question": str(a.get("question", "")), "answer": str(a.get("answer", "")), "citation": a["citation"]})
        else:
            removed.append(str(a.get("citation")))
            unanswered.append(str(a.get("question", "")))
    ctx.emit("guard", agent, f"Checked citations: {len(answered)} answer(s) grounded in retrieved documents"
             + (f"; removed {len(removed)} citation(s) that document search never returned" if removed else ""),
             "info" if removed else "ok", {"retrieved_citations": sorted(seen), "removed": removed})
    return {"subject": str(raw.get("subject", f"Follow-up: {account}")), "body": body,
            "next_steps": [str(s) for s in _list(raw, "next_steps")], "answered_questions": answered,
            "unanswered_questions": unanswered}


# ------------------------------------------------------------------ Compliance agent
def compliance_agent(ctx: Ctx, draft: str) -> dict:
    agent = "Compliance agent"
    chunks, seen = [], set()
    for q in ("maximum discount allowed in customer email draft", "product commitments promise features roadmap guarantee"):
        for c in ctx.retrieve(agent, q, kinds=["policy"], k=2):
            if c["citation"] not in seen:
                seen.add(c["citation"])
                chunks.append(c)
    excerpts = "\n".join(f"[{c['citation']}] {c['text']}" for c in chunks)
    limit = next((float(m.group(1)) for c in chunks for m in [re.search(r"[Mm]aximum discount[^.]*?(\d+(?:\.\d+)?)\s*%", c["text"])] if m), None)
    raw = run_agent(ctx, agent, COMPLIANCE_SYSTEM, f"POLICY EXCERPTS:\n{excerpts}\n\nEMAIL DRAFT:\n{draft}",
                    purpose="Review the draft against policy", max_tokens=1500, required_keys=("violations",))
    default_cite = chunks[0]["citation"] if chunks else "policy"
    cite_text = {c["citation"]: c["text"] for c in chunks}
    violations, notes = [], []
    draft_norm = re.sub(r"\s+", " ", draft.lower())
    for v in _list(raw, "violations"):
        text = str(v.get("text", "")).strip()
        if not text or re.sub(r"\s+", " ", text.lower()).strip(" .-") not in draft_norm:
            notes.append(f"ignored a flagged sentence that is not in the draft: {text[:60]}")
            continue
        pct = PERCENT.search(text)
        if v.get("type") == "unapproved_discount" and pct and limit is not None and float(pct.group(1)) <= limit:
            notes.append(f"ignored: {pct.group(1)}% is within the {limit:g}% limit")
            continue
        cite = v.get("citation") if v.get("citation") in cite_text else default_cite
        violations.append({"type": str(v.get("type", "other")), "severity": "block", "text": text,
                           "detail": str(v.get("detail", "")), "citation": cite, "policy_text": cite_text.get(cite, ""),
                           "fix": str(v.get("fix", "")), "found_by": "AI review"})
    flagged = " ".join(v["text"].lower() for v in violations)
    for line in draft.splitlines():  # deterministic safety net: the AI must never be the only gate
        for s in sentences(line):
            if s.lower().strip("- ") in flagged:
                continue
            m = PERCENT.search(s)
            if m and DISCOUNT_CTX.search(s) and limit is not None and float(m.group(1)) > limit:
                cite = next((c["citation"] for c in chunks if "discount" in c["text"].lower()), default_cite)
                violations.append({"type": "unapproved_discount", "severity": "block", "text": s.strip("- "),
                                   "detail": f"Offers {float(m.group(1)):g}% but policy allows at most {limit:g}% in customer emails.",
                                   "citation": cite, "policy_text": cite_text.get(cite, ""),
                                   "fix": f"Remove the number or use {limit:g}% or less, and get approval first.",
                                   "found_by": "safety-net rule"})
                notes.append("safety-net rule caught a discount the AI review missed")
            elif PROMISE.search(s) and "[Source:" not in s:
                cite = next((c["citation"] for c in chunks if "commitment" in c["text"].lower()), default_cite)
                violations.append({"type": "product_promise", "severity": "block", "text": s.strip("- "),
                                   "detail": "Promises something not backed by the documentation.",
                                   "citation": cite, "policy_text": cite_text.get(cite, ""),
                                   "fix": "Rephrase and say you will confirm with the product team.", "found_by": "safety-net rule"})
                notes.append("safety-net rule caught a promise the AI review missed")
    status = "blocked" if violations else "approved"
    ctx.emit("guard", agent, f"Draft {status}: {len(violations)} violation(s); discount limit from policy = "
             f"{'%g%%' % limit if limit is not None else 'not found'}", "blocked" if violations else "ok",
             {"notes": notes, "violations": [v["detail"] for v in violations]})
    return {"status": status, "violations": violations, "summary": str(raw.get("summary", "")),
            "rules_checked": [{"citation": c["citation"], "text": c["text"]} for c in chunks]}


# ------------------------------------------------------------------ CRM agent
def crm_agent(ctx: Ctx, opp: dict, summary: dict, deal: dict, call_date: date) -> dict:
    agent = "CRM agent"
    brief = {"call_date": call_date.isoformat(),
             "current_opportunity": {k: opp[k] for k in ("stage", "next_step", "close_date")},
             "rep_commitments": [c["quote"] for c in summary["commitments"]],
             "timeline_evidence": [e["quote"] for e in deal["dimensions"]["timeline"]["evidence"]],
             "deal_score": deal["score"], "deal_rating": deal["rating"]}
    raw = run_agent(ctx, agent, CRM_SYSTEM, json.dumps(brief), purpose="Propose CRM updates", max_tokens=1200,
                    required_keys=("stage",))
    after, notes = {}, []
    stage = str(raw.get("stage", "")).strip()
    if stage in STAGES:
        after["stage"] = stage
    elif stage:
        notes.append(f"stage '{stage}' ignored: not a valid CRM stage")
    step = str(raw.get("next_step", "")).strip()
    if step:
        after["next_step"] = step[:200]
    cd = str(raw.get("close_date", "")).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cd):
        try:
            if date.fromisoformat(cd) >= call_date:
                after["close_date"] = cd
            else:
                notes.append(f"close date {cd} ignored: it is before the call date")
        except ValueError:
            notes.append(f"close date {cd} ignored: not a real date")
    changes = [{"field": f, "before": opp[f], "after": v} for f, v in after.items() if opp[f] != v]
    ctx.emit("guard", agent, f"Validated proposal: {len(changes)} change(s) to write after human approval",
             "info" if notes else "ok", {"notes": notes})
    return {"opportunity_id": opp["id"], "changes": changes, "reasoning": str(raw.get("reasoning", "")),
            "status": "pending" if changes else "none"}


# ------------------------------------------------------------------ supervisor
class Supervisor:
    def __init__(self, crm: MCPClient, llm: GroqClient, events_path: Path, upload_dir: Path,
                 retriever: Retriever | None = None):
        self.crm, self.llm = crm, llm
        self.masker = Masker()
        self.events = EventLog(events_path, self.masker)
        self.retriever = retriever or Retriever()
        self.upload_dir = Path(upload_dir)
        self.runs: dict[str, dict] = {}

    def ctx(self, run_id: str, role: str, call_date: date | None = None) -> Ctx:
        return Ctx(run_id, role, self.events, self.masker, self.retriever, self.crm, self.llm, call_date)

    # ---- start an analysis in the background; the UI follows its events
    def start_run(self, role: str, account_id: str, transcript: str, files: list[dict] | None = None,
                  notes: str = "", call_date: date | None = None) -> str:
        turns = parse_transcript(transcript)  # raises ValueError for a bad transcript before anything starts
        run_id = uuid.uuid4().hex[:8]
        call_date = call_date or date.today()
        self.runs[run_id] = {"state": "running", "error": None, "result": None, "role": role}
        self.masker.add_names(*{t.speaker for t in turns})
        threading.Thread(target=self._execute, args=(run_id, role, account_id, turns, files or [], notes, call_date),
                         daemon=True).start()
        return run_id

    def _stage(self, ctx: Ctx, name: str, fn):
        ctx.stage(name, "running")
        try:
            out = fn()
        except Exception as exc:
            ctx.stage(name, "error", str(exc))
            raise
        ctx.stage(name, "done")
        return out

    def _execute(self, run_id, role, account_id, turns, files, notes, call_date):
        ctx = self.ctx(run_id, role, call_date)
        t0 = time.monotonic()
        try:
            ctx.emit("system", "Supervisor", "Run started", "info", {
                "role": role, "account_id": account_id, "transcript_turns": len(turns), "files": [f["name"] for f in files],
                "model": self.llm.settings.model, "vision_model": self.llm.settings.vision_model})

            def crm_context():
                account = ctx.mcp("Supervisor", "get_account", account_id=account_id)
                contacts = ctx.mcp("Supervisor", "list_contacts", account_id=account_id)["items"]
                opps = ctx.mcp("Supervisor", "list_opportunities", account_id=account_id)["items"]
                return account, contacts, opps
            account, contacts, opps = self._stage(ctx, "CRM context", crm_context)
            first = next(t.speaker for t in turns if t.role == "Customer")
            contact = next((c["name"] for c in contacts if c["name"].split()[0] == first.split()[0]), first)

            if files or notes.strip():
                shared = self._stage(ctx, "Shared material", lambda: read_shared_material(ctx, self._save(run_id, files), notes))
            else:
                shared = []
                ctx.stage("Shared material", "skipped", "No slides or screenshots uploaded")
            summary = self._stage(ctx, "Summary", lambda: summary_agent(ctx, turns, account["name"], shared))
            deal = self._stage(ctx, "Deal scoring", lambda: deal_agent(ctx, turns, summary, account_id))
            followup = self._stage(ctx, "Follow-up draft", lambda: followup_agent(
                ctx, summary, account["name"], contact, account["owner"], account_id))
            compliance = self._stage(ctx, "Compliance", lambda: compliance_agent(ctx, followup["body"]))
            if opps:
                crm_changes = self._stage(ctx, "CRM proposal", lambda: crm_agent(ctx, opps[0], summary, deal, call_date))
            else:
                crm_changes = {"opportunity_id": None, "changes": [], "reasoning": "", "status": "none"}
                ctx.stage("CRM proposal", "skipped", "No opportunity on this account")

            result = {"run_id": run_id, "role": role, "model": self.llm.settings.model,
                      "account": {"id": account_id, "name": account["name"]}, "contact": contact, "rep": account["owner"],
                      "call_date": call_date.isoformat(), "shared_material": shared, "summary": summary, "deal": deal,
                      "followup": followup, "compliance": compliance, "crm_changes": crm_changes,
                      "status": "blocked_by_compliance" if compliance["status"] == "blocked" else "ready"}
            self.runs[run_id].update(result=result, state="done")
            ctx.emit("system", "Supervisor",
                     f"Run finished in {time.monotonic() - t0:.0f}s: draft {compliance['status']}, "
                     f"{len(crm_changes['changes'])} CRM change(s) waiting for human approval", "ok")
        except (LLMError, ToolError, ValueError, KeyError, StopIteration) as exc:
            msg = str(exc) or exc.__class__.__name__
            self.runs[run_id].update(state="error", error=msg)
            ctx.emit("system", "Supervisor", f"Run stopped: {msg}", "error", {"error": msg})
        except Exception as exc:  # unexpected bug: still show it instead of hanging the UI
            self.runs[run_id].update(state="error", error=f"Unexpected error: {exc}")
            ctx.emit("system", "Supervisor", f"Unexpected error: {exc}", "error", {"error": repr(exc)})

    def _save(self, run_id, files):
        folder = self.upload_dir / run_id
        folder.mkdir(parents=True, exist_ok=True)
        for f in files:
            (folder / re.sub(r"[^\w.-]", "_", f["name"])).write_bytes(f["bytes"])
        return files

    # ---- results
    def metrics(self, run_id: str) -> dict:
        ev = self.events.all(run_id)
        done = [e for e in ev if e["status"] != "running"]
        llm = [e for e in done if e["type"] == "llm" and e["status"] == "ok"]
        tok = lambda k: sum((e["details"].get("tokens") or {}).get(k) or 0 for e in llm)
        return {"ai_calls": len(llm), "tokens_in": tok("prompt"), "tokens_out": tok("completion"),
                "mcp_calls": sum(e["type"] == "mcp" for e in done), "tool_calls": sum(e["type"] == "tool" for e in done),
                "searches": sum(e["type"] == "rag" for e in done), "guardrails": sum(e["type"] == "guard" for e in done),
                "seconds": round((_secs(ev[-1]["time"]) - _secs(ev[0]["time"])), 1) if ev else 0}

    # ---- human decisions
    def approve(self, run_id: str, role: str) -> dict:
        run = self._done(run_id)
        ch = run["crm_changes"]
        if ch["status"] != "pending":
            raise ValueError(f"Changes are already {ch['status']}.")
        ctx = self.ctx(run_id, role)
        ctx.emit("human", f"role:{role}", "Approval requested: write proposed changes to the CRM", "info", {"changes": ch["changes"]})
        args = {c["field"]: c["after"] for c in ch["changes"]}
        ctx.mcp("Approval", "update_opportunity", opportunity_id=ch["opportunity_id"], **args)  # refused for read-only roles
        today = date.today().isoformat()
        ctx.mcp("Approval", "create_activity", account_id=run["account"]["id"], kind="call", date=today,
                summary=f"Sales call analysed by AI agents. Deal score {run['deal']['score']}/100.")
        ctx.mcp("Approval", "create_task", account_id=run["account"]["id"],
                title="Fix blocked follow-up draft (compliance), then send" if run["status"] == "blocked_by_compliance"
                else "Review and send follow-up email")
        ch["status"] = "approved"
        ctx.emit("human", f"role:{role}", "CRM changes approved and written", "ok", {"changes": ch["changes"]})
        return run

    def reject(self, run_id: str, role: str) -> dict:
        run = self._done(run_id)
        if run["crm_changes"]["status"] != "pending":
            raise ValueError(f"Changes are already {run['crm_changes']['status']}.")
        run["crm_changes"]["status"] = "rejected"
        self.ctx(run_id, role).emit("human", f"role:{role}", "CRM changes rejected; nothing was written", "ok")
        return run

    def start_recheck(self, run_id: str, role: str, draft: str) -> None:
        """The rep edited the draft: run the Compliance agent again (in the background)."""
        run = self._done(run_id)
        rec = self.runs[run_id]
        rec["state"] = "running"

        def work():
            ctx = self.ctx(run_id, role)
            try:
                ctx.stage("Compliance", "running", "Re-checking the edited draft")
                run["followup"]["body"] = draft
                run["compliance"] = compliance_agent(ctx, draft)
                run["status"] = "blocked_by_compliance" if run["compliance"]["status"] == "blocked" else "ready"
                ctx.stage("Compliance", "done")
                rec["state"] = "done"
            except Exception as exc:
                rec.update(state="error", error=str(exc))
                ctx.emit("system", "Supervisor", f"Re-check failed: {exc}", "error")
        threading.Thread(target=work, daemon=True).start()

    def _done(self, run_id: str) -> dict:
        rec = self.runs.get(run_id)
        if not rec or not rec["result"]:
            raise KeyError("Unknown or unfinished run.")
        return rec["result"]


def _secs(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso).timestamp()
