"""
Vera Bot — FastAPI server for the magicpin AI Challenge.

Run:   uvicorn bot:app --host 0.0.0.0 --port 8080 --reload
Test:  python judge_simulator.py

5 endpoints the judge calls:
  GET  /v1/healthz   — liveness probe
  GET  /v1/metadata  — bot identity
  POST /v1/context   — receive context push (idempotent by scope+id+version)
  POST /v1/tick      — periodic wake-up; bot decides what to send
  POST /v1/reply     — receive merchant/customer reply; bot responds
"""

import os
import re
import time
import asyncio
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import FastAPI
from pydantic import BaseModel

# Load .env if present (so ANTHROPIC_API_KEY can be set there)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from composer_s3 import compose, compose_reply

app = FastAPI(title="Vera Bot")
_START = time.time()

# ─── In-memory state ─────────────────────────────────────────────────────────

# (scope, context_id) → {"version": int, "payload": dict}
_contexts: dict[tuple[str, str], dict] = {}

# conversation_id → conversation state dict
_conversations: dict[str, dict] = {}

# suppression keys that have already been sent (prevent duplicate sends)
_suppressed: set[str] = set()

# (merchant_id, trigger_id) → conv_id  — prevents double-starting a conversation
_active_conv_for: dict[tuple[str, str], str] = {}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _get_ctx(scope: str, cid: str) -> Optional[dict]:
    entry = _contexts.get((scope, cid))
    return entry["payload"] if entry else None


def _context_counts() -> dict[str, int]:
    counts: dict[str, int] = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in _contexts:
        if scope in counts:
            counts[scope] += 1
    return counts


# ─── Pydantic request models ──────────────────────────────────────────────────

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# ─── Endpoints ───────────────────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - _START),
        "contexts_loaded": _context_counts(),
    }


@app.get("/v1/metadata")
async def metadata():
    # ╔══════════════════════════════════════════════════╗
    # ║  TODO — CHANGE THE 4 VALUES BELOW BEFORE SUBMIT ║
    # ╚══════════════════════════════════════════════════╝
    _provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    _model = (
        os.environ.get("OLLAMA_MODEL", "llama3.1:8b") if _provider == "ollama"
        else os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7") if _provider == "anthropic"
        else os.environ.get("OPENAI_MODEL", "gpt-4.1-mini") if _provider == "openai"
        else os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    )
    return {
        "team_name": "Team Raman",
        "team_members": ["Aayush Raman"],
        "contact_email": "aayushraman520@gmail.com",
        "model": _model,
        "approach": (
            "5-stage compose pipeline: plan → 3-candidate generation → rerank → LLM judge score → refine. "
            "Trigger-kind dispatch with per-kind data extraction (CTR, peer benchmarks, exact payload fields). "
            "Loss-first framing with COMPUTED RATIOS block. Auto-reply detection, hostile exit, intent-mode switching. "
            "Post-validation CTA hardening. Anti-fabrication enforced at prompt + output layer."
        ),
        "version": "3.0.0",
        "submitted_at": "2026-05-03T18:00:00+05:30",
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    key = (body.scope, body.context_id)
    current = _contexts.get(key)

    if current and current["version"] >= body.version:
        return {
            "accepted": False,
            "reason": "stale_version",
            "current_version": current["version"],
        }

    _contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": _now(),
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    # ── Phase 1: validate triggers synchronously (no I/O) ────────────────────
    valid: list[dict] = []   # each entry has the context objects ready
    for trg_id in body.available_triggers[:20]:   # respect 20-action cap early
        trg = _get_ctx("trigger", trg_id)
        if not trg:
            continue
        merchant_id = trg.get("merchant_id")
        customer_id = trg.get("customer_id")
        supp_key = trg.get("suppression_key", "")

        if supp_key and supp_key in _suppressed:
            continue
        pair_key = (merchant_id, trg_id)
        if pair_key in _active_conv_for:
            if _conversations.get(_active_conv_for[pair_key], {}).get("state") != "ended":
                continue

        merchant = _get_ctx("merchant", merchant_id) if merchant_id else None
        if not merchant:
            continue
        category_slug = merchant.get("category_slug")
        category = _get_ctx("category", category_slug) if category_slug else None
        if not category:
            continue

        customer = None
        if customer_id:
            customer = _get_ctx("customer", customer_id)
            if trg.get("scope") == "customer" and not customer:
                continue

        valid.append({
            "trg_id": trg_id, "trg": trg,
            "merchant_id": merchant_id, "customer_id": customer_id,
            "supp_key": supp_key, "pair_key": pair_key,
            "merchant": merchant, "category": category, "customer": customer,
        })

    if not valid:
        return {"actions": []}

    # ── Phase 2: compose all messages in parallel (Gemini calls) ─────────────
    async def _compose_one(v: dict) -> dict:
        return await asyncio.to_thread(
            compose, v["category"], v["merchant"], v["trg"], v["customer"]
        )

    results = await asyncio.gather(*[_compose_one(v) for v in valid], return_exceptions=True)

    # ── Phase 3: build actions and store state ────────────────────────────────
    actions = []
    for v, result in zip(valid, results):
        if isinstance(result, Exception):
            continue
        body_text = result.get("body", "")
        if not body_text:
            continue

        trg_id = v["trg_id"]
        merchant_id = v["merchant_id"]
        customer_id = v["customer_id"]
        supp_key = v["supp_key"]
        pair_key = v["pair_key"]
        merchant = v["merchant"]
        trg = v["trg"]

        conv_id = f"conv_{merchant_id}_{trg_id}"
        kind = trg.get("kind", "general")
        owner = (
            merchant.get("identity", {}).get("owner_first_name")
            or merchant.get("identity", {}).get("name", "")
        )

        # Enforce send_as: customer-scoped triggers must be merchant_on_behalf
        is_cx = v.get("customer") is not None and trg.get("scope") == "customer"
        send_as = "merchant_on_behalf" if is_cx else result.get("send_as", "vera")

        # Validate CTA value
        valid_ctas = {"open_ended", "binary_yes_no", "binary_confirm_cancel", "multi_choice_slot", "none"}
        cta = result.get("cta", "open_ended")
        if cta not in valid_ctas:
            cta = "open_ended"

        action = {
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,       # may be None — that's valid
            "send_as": send_as,
            "trigger_id": trg_id,
            "template_name": f"vera_{kind}_v1",
            "template_params": [owner, body_text, ""],   # no truncation
            "body": body_text,
            "cta": cta,
            "suppression_key": result.get("suppression_key") or supp_key,
            "rationale": result.get("rationale", ""),
        }
        actions.append(action)

        _conversations[conv_id] = {
            "merchant_id": merchant_id, "customer_id": customer_id,
            "trigger_id": trg_id, "state": "cold_start",
            "turns": [{"from": "vera", "body": body_text}],
            "auto_reply_count": 0, "intent_committed": False,
            "sent_bodies": {body_text},
        }
        _active_conv_for[pair_key] = conv_id
        if supp_key:
            _suppressed.add(supp_key)

    return {"actions": actions}


@app.post("/v1/reply")
async def reply_endpoint(body: ReplyBody):
    conv_id = body.conversation_id

    # ── Fetch or create conversation state ────────────────────────────────────
    conv_state = _conversations.get(conv_id)
    if not conv_state:
        _conversations[conv_id] = {
            "merchant_id": body.merchant_id,
            "customer_id": body.customer_id,
            "trigger_id": None,
            "state": "active",
            "turns": [],
            "auto_reply_count": 0,
            "intent_committed": False,
            "sent_bodies": set(),
        }
        conv_state = _conversations[conv_id]

    # ── Record incoming message ───────────────────────────────────────────────
    conv_state.setdefault("turns", []).append({
        "from": body.from_role,
        "body": body.message,
    })

    # ── State transitions on incoming message ─────────────────────────────────
    current_state = conv_state.get("state", "active")
    if current_state in ("cold_start", "waiting"):
        # Merchant replied — session is now open / resumed
        conv_state["state"] = "active"
    from composer_s3 import is_intent_committed as _is_committed
    if _is_committed(body.message) and current_state not in ("ended",):
        conv_state["state"] = "action_committed"
        conv_state["intent_committed"] = True

    # ── Resolve context objects ───────────────────────────────────────────────
    merchant_id = conv_state.get("merchant_id") or body.merchant_id
    customer_id = conv_state.get("customer_id") or body.customer_id
    trigger_id = conv_state.get("trigger_id")

    merchant = _get_ctx("merchant", merchant_id) if merchant_id else {}
    customer = _get_ctx("customer", customer_id) if customer_id else None
    trigger = _get_ctx("trigger", trigger_id) if trigger_id else {}
    category_slug = (merchant or {}).get("category_slug", "")
    category = _get_ctx("category", category_slug) if category_slug else {}

    # Safe defaults — composer handles empty dicts gracefully
    merchant = merchant or {}
    trigger = trigger or {}
    category = category or {}

    # ── Compose reply ─────────────────────────────────────────────────────────
    result = compose_reply(
        conv_state=conv_state,
        merchant_message=body.message,
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
    )

    # ── Guarantee response shape (action + required fields always present) ──────
    valid_actions = {"send", "wait", "end"}
    if result.get("action") not in valid_actions:
        result["action"] = "send"
    if result["action"] == "send":
        result.setdefault("body", "")
        result.setdefault("cta", "open_ended")
        result.setdefault("rationale", "")
        # Strip any URL that slipped through
        result["body"] = re.sub(r"https?://\S+", "", result["body"]).strip()
    elif result["action"] == "wait":
        result.setdefault("wait_seconds", 3600)
        result.setdefault("rationale", "")
    elif result["action"] == "end":
        result.setdefault("rationale", "")

    # ── Update conversation state ─────────────────────────────────────────────
    action = result["action"]
    if action == "send":
        reply_body = result.get("body", "")
        conv_state["turns"].append({"from": "vera", "body": reply_body})
        conv_state.setdefault("sent_bodies", set()).add(reply_body)
    elif action == "end":
        conv_state["state"] = "ended"
    elif action == "wait":
        conv_state["state"] = "waiting"

    return result


@app.post("/v1/teardown")
async def teardown():
    """Optional endpoint — wipes all state when judge signals end of test."""
    _contexts.clear()
    _conversations.clear()
    _suppressed.clear()
    _active_conv_for.clear()
    return {"wiped": True}
