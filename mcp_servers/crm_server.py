"""Mock CRM exposed as an MCP server (stdio).

Tools: accounts, contacts, opportunities, activities, tasks (read + update).
Every tool takes a `role` argument and REFUSES actions that role may not do.
(In a real system the role would come from the login, not from the caller.)
"""
import json
import os
import re
import threading
from pathlib import Path

try:  # mcp 2.x renamed FastMCP to MCPServer; support both
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP

DB_PATH = Path(os.environ.get("CRM_DB", Path(__file__).parent.parent / "data" / "crm.json"))
LOCK = threading.Lock()
STAGES = ["Discovery", "Evaluation", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]

# What each role may do. "analyst" is read-only.
PERMISSIONS = {
    "analyst": {"read"},
    "account_executive": {"read", "write"},
    "manager": {"read", "write"},
}

mcp = FastMCP("crm")


try:  # ToolError messages are passed on to the caller (other exceptions are hidden in mcp 2.x)
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    from mcp.server.fastmcp.exceptions import ToolError


def _check(role: str, action: str) -> None:
    allowed = PERMISSIONS.get(role)
    if allowed is None:
        raise ToolError(f"Unknown role '{role}'.")
    if action not in allowed:
        raise ToolError(f"Role '{role}' is not allowed to {action} CRM data.")


def _load() -> dict:
    return json.loads(DB_PATH.read_text())


def _save(db: dict) -> None:
    DB_PATH.write_text(json.dumps(db, indent=2))


def _next_id(db: dict, table: str, prefix: str) -> str:
    return f"{prefix}-{len(db[table]) + 1}"


# ---------------------------------------------------------------- read tools
@mcp.tool()
def list_accounts(role: str) -> dict:
    """List all accounts."""
    _check(role, "read")
    return {"items": _load()["accounts"]}


@mcp.tool()
def get_account(role: str, account_id: str) -> dict:
    """Get one account by id."""
    _check(role, "read")
    for a in _load()["accounts"]:
        if a["id"] == account_id:
            return a
    raise ValueError(f"Account {account_id} not found.")


@mcp.tool()
def list_contacts(role: str, account_id: str) -> dict:
    """List contacts of an account."""
    _check(role, "read")
    return {"items": [c for c in _load()["contacts"] if c["account_id"] == account_id]}


@mcp.tool()
def list_opportunities(role: str, account_id: str) -> dict:
    """List opportunities of an account."""
    _check(role, "read")
    return {"items": [o for o in _load()["opportunities"] if o["account_id"] == account_id]}


@mcp.tool()
def list_activities(role: str, account_id: str) -> dict:
    """List logged activities of an account."""
    _check(role, "read")
    return {"items": [a for a in _load()["activities"] if a["account_id"] == account_id]}


@mcp.tool()
def list_tasks(role: str, account_id: str) -> dict:
    """List tasks of an account."""
    _check(role, "read")
    return {"items": [t for t in _load()["tasks"] if t["account_id"] == account_id]}


# --------------------------------------------------------------- write tools
@mcp.tool()
def update_opportunity(role: str, opportunity_id: str, stage: str = "", next_step: str = "",
                       close_date: str = "") -> dict:
    """Update stage, next step and/or close date (YYYY-MM-DD). Empty values are left unchanged."""
    _check(role, "write")
    if stage and stage not in STAGES:
        raise ValueError(f"Invalid stage '{stage}'. Allowed: {STAGES}")
    if close_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", close_date):
        raise ValueError("close_date must be YYYY-MM-DD.")
    with LOCK:
        db = _load()
        for o in db["opportunities"]:
            if o["id"] == opportunity_id:
                if stage:
                    o["stage"] = stage
                if next_step:
                    o["next_step"] = next_step
                if close_date:
                    o["close_date"] = close_date
                _save(db)
                return o
    raise ValueError(f"Opportunity {opportunity_id} not found.")


@mcp.tool()
def create_activity(role: str, account_id: str, kind: str, summary: str, date: str) -> dict:
    """Log an activity (call, email, note) on an account."""
    _check(role, "write")
    with LOCK:
        db = _load()
        act = {"id": _next_id(db, "activities", "ACT"), "account_id": account_id,
               "kind": kind, "summary": summary, "date": date}
        db["activities"].append(act)
        _save(db)
        return act


@mcp.tool()
def create_task(role: str, account_id: str, title: str, due_date: str = "") -> dict:
    """Create a follow-up task for the account owner."""
    _check(role, "write")
    with LOCK:
        db = _load()
        task = {"id": _next_id(db, "tasks", "TASK"), "account_id": account_id,
                "title": title, "due_date": due_date, "status": "open"}
        db["tasks"].append(task)
        _save(db)
        return task


if __name__ == "__main__":
    mcp.run(transport="stdio")
