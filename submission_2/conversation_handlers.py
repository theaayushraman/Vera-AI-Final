"""
Optional multi-turn handler (§7.4 of challenge brief).
Used for the standalone submission mode. The HTTP bot (bot.py) handles
multi-turn via /v1/reply — this module exposes the same logic under the
signature the judge expects.
"""

from typing import Optional, TypedDict
from composer import compose_reply


class ConversationState(TypedDict, total=False):
    """Minimal state bag for a single conversation thread."""
    conversation_id: str
    merchant_id: Optional[str]
    customer_id: Optional[str]
    trigger_id: Optional[str]
    turns: list[dict]               # [{"from": "vera"|"merchant", "body": str}]
    auto_reply_count: int
    intent_committed: bool
    sent_bodies: set                 # set[str]
    state: str                       # "active" | "waiting" | "ended"
    # Full context objects (required for standalone use)
    category: dict
    merchant: dict
    trigger: dict
    customer: Optional[dict]


def respond(state: ConversationState, merchant_message: str) -> dict:
    """
    Given the conversation state so far and the merchant's latest message,
    produce the next Vera response.

    The state dict must contain:
      - category: dict
      - merchant: dict
      - trigger:  dict
      - customer: dict | None  (for customer-facing conversations)

    Returns:
      {"action": "send", "body": str, "cta": str, "rationale": str}
      {"action": "wait", "wait_seconds": int, "rationale": str}
      {"action": "end", "rationale": str}
    """
    category = state.get("category", {})
    merchant = state.get("merchant", {})
    trigger = state.get("trigger", {})
    customer = state.get("customer")

    # Record the incoming message before compose_reply reads conv_state.turns
    state.setdefault("turns", []).append({
        "from": "merchant",
        "body": merchant_message,
    })

    result = compose_reply(
        conv_state=state,
        merchant_message=merchant_message,
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
    )

    # Record Vera's reply in state
    if result.get("action") == "send":
        state["turns"].append({"from": "vera", "body": result.get("body", "")})
        state.setdefault("sent_bodies", set()).add(result.get("body", ""))
    elif result.get("action") == "end":
        state["state"] = "ended"
    elif result.get("action") == "wait":
        state["state"] = "waiting"

    return result
