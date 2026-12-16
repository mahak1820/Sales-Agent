"""Web server.   Run:  python app.py   then open http://localhost:5000"""
import atexit
import json
import os
from datetime import date
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from agent.context import Ctx
from agent.groq_client import TEXT_MODELS, VISION_MODEL, GroqClient, LLMError, Settings
from agent.mcp_client import MCPClient, ToolError
from agent.pipeline import Supervisor

ROOT = Path(__file__).parent


def load_env(path: Path) -> None:
    """Read KEY=value lines from a .env file into the environment (real environment variables win)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            if value.strip().strip('"\''):
                os.environ.setdefault(key.strip(), value.strip().strip('"\''))


load_env(ROOT / ".env")
SAMPLES = ROOT / "data" / "samples"
ROLES = ["analyst", "account_executive", "manager"]


def create_app(crm_db: str | None = None, events_path: Path | None = None, llm: GroqClient | None = None) -> Flask:
    app = Flask(__name__)
    crm = MCPClient(env={"CRM_DB": crm_db} if crm_db else None)
    atexit.register(crm.close)
    settings = llm.settings if llm else Settings(api_key=os.environ.get("GROQ_API_KEY", ""),
                                                 model=os.environ.get("GROQ_MODEL", TEXT_MODELS[0]),
                                                 vision_model=os.environ.get("GROQ_VISION_MODEL", VISION_MODEL),
                                                 base_url=os.environ.get("GROQ_BASE_URL", Settings.base_url))
    sup = Supervisor(crm, llm or GroqClient(settings), events_path or ROOT / "runtime" / "events.jsonl",
                     ROOT / "runtime" / "uploads")
    app.supervisor = sup

    def bad(msg, code=400):
        return jsonify({"error": msg}), code

    def role_of(data):
        if data.get("role") not in ROLES:
            raise ValueError(f"Choose a role: {', '.join(ROLES)}")
        return data["role"]

    # ---------------------------------------------------------------- pages and settings
    @app.get("/")
    def index():
        return render_template("index.html", roles=ROLES)

    def config_view():
        key = settings.api_key
        return {"has_key": bool(key), "key_hint": ("…" + key[-4:]) if key else "", "model": settings.model,
                "vision_model": settings.vision_model, "models": TEXT_MODELS}

    @app.get("/api/config")
    def get_config():
        return jsonify(config_view())

    @app.post("/api/config")
    def set_config():
        data = request.get_json() or {}
        if data.get("api_key") is not None and data["api_key"].strip():
            settings.api_key = data["api_key"].strip()
        if data.get("model") in TEXT_MODELS:
            settings.model = data["model"]
        return jsonify(config_view())

    @app.post("/api/config/test")
    def test_connection():
        ctx = Ctx("connection-test", "analyst", sup.events, sup.masker, sup.retriever, crm, sup.llm)
        try:
            reply = sup.llm.chat(ctx, "Settings", "Connection test", [{"role": "user", "content": "Reply with the single word: ready"}],
                                 max_tokens=200)
            return jsonify({"ok": True, "model": settings.model, "reply": reply["content"].strip()[:80],
                            "events": sup.events.all("connection-test")[-2:]})
        except LLMError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    # ---------------------------------------------------------------- samples
    @app.get("/api/samples")
    def samples():
        out = []
        for s in json.loads((SAMPLES / "samples.json").read_text()):
            out.append({**s, "transcript": (SAMPLES / s["transcript_file"]).read_text()})
        return jsonify(out)

    @app.get("/api/accounts")
    def accounts():
        try:
            return jsonify(crm.call("list_accounts", role=request.args.get("role", "analyst"))["items"])
        except ToolError as exc:
            return bad(str(exc), 403)

    # ---------------------------------------------------------------- runs
    @app.post("/api/run")
    def run():
        try:
            role = role_of(request.form)
            files = [{"name": f.filename, "mime": f.mimetype, "bytes": f.read()}
                     for f in request.files.getlist("files") if f.filename]
            for name in request.form.getlist("sample_files"):  # attachments that belong to a built-in sample
                path = (SAMPLES / "files" / Path(name).name)
                if path.exists():
                    files.append({"name": path.name, "mime": "image/png", "bytes": path.read_bytes()})
            if not settings.api_key:
                return bad("No Groq API key yet. Click 'Connect Groq' at the top right and paste your key.")
            cd = request.form.get("call_date")
            run_id = sup.start_run(role, request.form["account_id"], request.form["transcript"], files,
                                   request.form.get("notes", ""), date.fromisoformat(cd) if cd else None)
            return jsonify({"run_id": run_id})
        except (ValueError, KeyError) as exc:
            return bad(str(exc))

    @app.get("/api/runs/<run_id>")
    def run_status(run_id):
        rec = sup.runs.get(run_id)
        if not rec:
            return bad("Unknown run.", 404)
        events = sup.events.since(run_id, int(request.args.get("after", 0)))
        return jsonify({"state": rec["state"], "error": rec["error"], "events": events,
                        "result": rec["result"] if rec["state"] != "error" else None,
                        "metrics": sup.metrics(run_id)})

    def decision(fn):
        data = request.get_json() or {}
        try:
            fn(data["run_id"], role_of(data), data)
            return jsonify({"ok": True})
        except ToolError as exc:
            return bad(f"Refused by the CRM tool: {exc}", 403)
        except (ValueError, KeyError) as exc:
            return bad(str(exc))

    @app.post("/api/approve")
    def approve():
        return decision(lambda rid, role, d: sup.approve(rid, role))

    @app.post("/api/reject")
    def reject():
        return decision(lambda rid, role, d: sup.reject(rid, role))

    @app.post("/api/recheck")
    def recheck():
        return decision(lambda rid, role, d: sup.start_recheck(rid, role, d["draft"]))

    @app.get("/api/runs/<run_id>/audit.jsonl")
    def audit_download(run_id):
        lines = "\n".join(json.dumps(e) for e in sup.events.all(run_id))
        return Response(lines, mimetype="application/x-ndjson",
                        headers={"Content-Disposition": f"attachment; filename=audit-{run_id}.jsonl"})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
