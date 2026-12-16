# Sales Call Intelligence Agent (Level 3 capstone, task 4)

Turns a sales call transcript (plus shared slides) into a summary, a deal score backed by quotes, a policy-checked
follow-up email and proposed CRM updates. **Nothing is written to the CRM until a person approves it.**
All analysis is done by real AI models on **Groq's free plan** (`openai/gpt-oss-120b` or `gpt-oss-20b`).

## Run it
```bash
pip install -r requirements.txt
python app.py                 # open http://localhost:5000
```
1. Get a free key at https://console.groq.com/keys (no credit card).
2. In the page click **Connect Groq**, paste the key, press **Save & test connection**
   (or put it in the `.env` file next to `app.py`: `GROQ_API_KEY=gsk_...`, then restart).
3. Pick one of the three sample calls and press **Analyse call**. Watch the **Live activity** panel.

Tests (no internet or key needed, they use a local stub of the Groq API): `python -m pytest -q`

## The three sample calls
| Call | What it shows |
|---|---|
| Northwind Logistics (competitive) | Cheaper rival (risk with timestamp), rep floats 30% discount (blocked), one product question not in the docs |
| Contoso Freight (ready to close) | High score, 8% discount passes Compliance, pricing / data residency / CSV answered with citations |
| Fabrikam Retail (early, at risk) | Low score, no budget or decision power, unsupported feature promise and 12% discount blocked |

Northwind and Contoso also come with a slide image that the vision model reads.

## What is visible in the Live activity feed
Every step is a card you can expand: **AI** calls (model, prompt, reasoning, answer, tokens, time), **MCP** calls to the
CRM server (request and response), **TOOL** calls the model chose to make, document **SEARCH** (query, citations, scores),
**GUARD** checks of the model's output, **HUMAN** approvals, and **WAIT** (free-plan rate limit pauses).
The same events form the **Audit log** tab (downloadable). Names, phones, emails, account numbers and API keys are masked.

## How it works
```
transcript + slides -> Vision reader (qwen3.8-27b) -> Summary agent -> Deal agent -> Follow-up agent -> Compliance -> CRM agent
                                      CRM via MCP  <-- tools the models call: crm_get_opportunity, search_docs (RAG)
                                      proposed changes -> HUMAN approves -> CRM written via MCP (role checked by the tool)
```
No output is hard-coded. The code around the models only orchestrates and **verifies**: quotes must exist in the
transcript, citations must have been returned by document search, the score is computed from the model's 0-2 ratings,
and Compliance has a deterministic safety net so the AI is never the only gate.

| Requirement | Where |
|---|---|
| MCP CRM server, role checked inside each tool | `mcp_servers/crm_server.py`, `agent/mcp_client.py` |
| RAG with citations | `agent/rag.py`, `data/docs/` |
| Agents + supervisor, tool calling loop | `agent/pipeline.py`, `agent/runner.py`, `agent/tools.py` |
| Groq client, rate-limit handling | `agent/groq_client.py` |
| Multimodal | Vision reader in `agent/pipeline.py` |
| Approval, audit, masking | `Supervisor.approve`, `agent/events.py` |

## Important notes
- **Not yet run against the real Groq API.** It was built from Groq's docs and tested against a local stub. If the first
  real run shows an error, the Live activity feed shows the exact message; tell me and I will fix it.
- **Free plan limits** (about 30 requests and 8,000 tokens per minute). A full run makes about 8-10 AI calls and may take
  1-3 minutes; the app waits automatically and shows each pause. Check your limits at console.groq.com/settings/limits.
- Vision uses `qwen/qwen3.8-27b` because gpt-oss is text-only. Change it with `GROQ_VISION_MODEL` if Groq renames it.
- The role dropdown stands in for a login. Approving as **Analyst** is refused by the CRM tool.
- The `scripts/make_sample_images.py` script regenerates the sample slides.
