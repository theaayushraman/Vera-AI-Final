"""
Vera Composer — all LLM composition logic.
Imported by bot.py; no FastAPI dependency here.

Supports three LLM backends (switch via LLM_PROVIDER env var):
  - "groq"      → llama-3.3-70b-versatile  (free, fast, default)
  - "anthropic" → claude-opus-4-7 or any Claude model (set ANTHROPIC_MODEL)
  - "ollama"    → local Ollama model (temporary/offline; set OLLAMA_MODEL)

Pipeline (per initial message):
  1. _plan_message()          → strategic plan (hook / lever / CTA / social proof)
  2. _generate_candidates()   → 3 messages, each with a different angle
  3. _pick_best_candidate()   → single LLM comparison call picks the winner
  4. _llm_score_message()     → judge-dimension scoring with specific feedback
  5. _refine_message()        → one targeted rewrite if total < 40/50
"""

import os
import json
import re
from urllib import request, error
from typing import Optional

try:
    from groq import Groq as _Groq
except ImportError:
    _Groq = None  # type: ignore

# ─── LLM provider config ─────────────────────────────────────────────────────

LLM_PROVIDER    = os.environ.get("LLM_PROVIDER",    "openai").strip().lower()
GROQ_MODEL      = os.environ.get("GROQ_MODEL",      "llama-3.3-70b-versatile")
OPENAI_MODEL    = os.environ.get("OPENAI_MODEL",    "gpt-4.1-mini")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7")
OLLAMA_MODEL    = os.environ.get("OLLAMA_MODEL",    "llama3.1:8b")
OLLAMA_URL      = os.environ.get("OLLAMA_URL",      "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT  = float(os.environ.get("OLLAMA_TIMEOUT", "180"))

_groq_client      = None
_openai_client    = None
_anthropic_client = None


def _get_groq():
    global _groq_client
    if _groq_client is None:
        if _Groq is None:
            raise RuntimeError("groq package not installed")
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set.")
        _groq_client = _Groq(api_key=key)
    return _groq_client


def _get_openai():
    global _openai_client
    if _openai_client is None:
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError("openai package not installed — run: pip install openai")
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        _openai_client = OpenAI(api_key=key)
    return _openai_client


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        try:
            import anthropic as _sdk
        except ImportError:
            raise RuntimeError("anthropic package not installed — run: pip install anthropic")
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        _anthropic_client = _sdk.Anthropic(api_key=key)
    return _anthropic_client


def _call_groq(system: str, user: str, max_tokens: int) -> str:
    resp = _get_groq().chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.0,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    return resp.choices[0].message.content


def _call_openai(system: str, user: str, max_tokens: int) -> str:
    resp = _get_openai().chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0.0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
    )
    return resp.choices[0].message.content


def _call_anthropic(system: str, user: str, max_tokens: int) -> str:
    msg = _get_anthropic().messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max_tokens,
        temperature=0.0,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return msg.content[0].text


def _call_ollama(system: str, user: str, max_tokens: int) -> str:
    """
    Temporary local LLM provider.

    Uses Ollama's /api/chat endpoint directly so no extra package is needed.
    JSON mode is enabled because every composer call expects a JSON object.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {
            "temperature": 0.0,
            "num_predict": max_tokens,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except error.URLError as exc:
        raise RuntimeError(
            f"Ollama call failed at {OLLAMA_URL}. Is `ollama serve` running "
            f"and is model `{OLLAMA_MODEL}` pulled?"
        ) from exc

    message = parsed.get("message", {})
    content = message.get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned no message content: {parsed}")
    return content


def _call_llm(system: str, user: str, max_tokens: int = 1024) -> str:
    """Unified LLM call — routes based on LLM_PROVIDER."""
    if LLM_PROVIDER == "ollama":
        return _call_ollama(system, user, max_tokens)
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(system, user, max_tokens)
    if LLM_PROVIDER == "openai":
        return _call_openai(system, user, max_tokens)
    return _call_groq(system, user, max_tokens)


def _parse_json(raw: str) -> dict:
    match = re.search(r"\{[\s\S]*\}", raw)
    return json.loads(match.group() if match else raw)


def _strip_urls(text: str) -> str:
    return re.sub(r"https?://\S+", "", text).strip()


# ─── Category voice profiles ─────────────────────────────────────────────────

CATEGORY_VOICE: dict[str, str] = {
    "dentists": (
        "peer_clinical — Address as 'Dr. [FirstName]'. Technical terms welcome: "
        "fluoride varnish, scaling, caries, bruxism, IOPA, aligner, veneer, zirconia, RCT. "
        "NEVER use: 'guaranteed', '100% safe', 'miracle', 'best in city'. "
        "Tone: collegial fellow-clinician, NOT salesperson."
    ),
    "salons": (
        "warm_practical — Address by first name. Service terms natural: "
        "balayage, keratin, threading, bridal, OPI, hair-spa. "
        "Emojis OK sparingly (💇‍♀️, 💍, ✨). Operator-to-operator, not marketing hype."
    ),
    "restaurants": (
        "operator_direct — Short, practical. Vocabulary: covers, AOV, delivery radius, "
        "table turns, BOGO, Swiggy/Zomato, match-night. Operator-to-operator. Not promotional."
    ),
    "gyms": (
        "coaching_motivational — Coach-to-owner register. Terms: churn, conversion, "
        "peak hours, member count, retention %. Warm, no shame, evidence-based."
    ),
    "pharmacies": (
        "trustworthy_precise — Precise vocabulary: molecule names, batch numbers, "
        "dosage, Rx, chronic, ORS. Respectful. No overclaims. Regulatory awareness."
    ),
}

# ─── Per-trigger-kind framing instructions ───────────────────────────────────

TRIGGER_FRAMING: dict[str, str] = {
    "research_digest": (
        "New research just landed that directly applies to this merchant's patients. "
        "Lead with: source name + finding (trial size N, percentage improvement, page/citation). "
        "Connect finding to merchant's specific patient cohort (from customer_aggregate signals). "
        "Offer to share/draft something useful (effort externalization). "
        "CTA: open_ended — 'Want me to [draft/pull/share] X?'"
    ),
    "regulation_change": (
        "Compliance alert — affects this practice. "
        "Lead with: regulation body name, effective date (exact), specific change in one sentence. "
        "State ONE concrete action the merchant must take. "
        "Urgency framing: 'effective [date], [N] months away'. "
        "CTA: binary_yes_no — offer to help them prepare."
    ),
    "recall_due": (
        "CUSTOMER-FACING message — set send_as = merchant_on_behalf. "
        "Warm, personal recall from the merchant to their patient. "
        "Use customer's first name. Mention the specific service due + elapsed months. "
        "Offer 2 specific slots from trigger.payload.available_slots (use the label field). "
        "Use the merchant's real catalog price for the service. "
        "Honor customer language pref (hi-en mix → include Hindi phrases naturally). "
        "CTA: multi_choice_slot — 'Reply 1 for [slot1], 2 for [slot2], or tell us a time that works.'"
    ),
    "perf_dip": (
        "Performance drop detected — MAXIMIZE the data, don't understate it. "
        "REQUIRED elements:\n"
        "  1. Open with EXACT metric drop: 'calls dropped from X to Y this week (Z% drop)'\n"
        "  2. PEER COMPARISON: 'peer [category] in your area average [N] calls/month — you're [gap] behind'\n"
        "  3. COMPUTED CONSEQUENCE: 'That's ~[gap/4] calls/week going to competitors right now'\n"
        "  4. Root cause hypothesis (specific): 'Usually stale photos / missing hours / no recent post'\n"
        "  5. EFFORT EXTERNALIZATION with time-bound fix: 'I can fix all three — done in 10 min'\n"
        "  6. CTA: binary_yes_no — 'Should I fix this now? Reply YES.'"
    ),
    "perf_spike": (
        "Your numbers are up — here's how to capitalize. "
        "State the specific metric spike with exact numbers and % change. "
        "Offer to convert the momentum into something lasting (post, campaign, offer). "
        "CTA: binary_yes_no — offer to draft something specific right now."
    ),
    "festival_upcoming": (
        "Festive opportunity — LOSS FIRST, then timing. Merchant must feel: 'I'm about to miss this.'\n"
        "REQUIRED STRUCTURE:\n"
        "  SENTENCE 1 (LOSS): Start with what they'll lose if they don't act — "
        "'[Category] who don't run pre-festive campaigns lose ~40% of festive bookings to those who do. "
        "Your window is NOW.'\n"
        "  SENTENCE 2 (BOOKING BEHAVIOR): 'Festive [appointments/bookings/slots] typically fill "
        "[10-14] days before the season — patients/customers plan ahead.'\n"
        "  SENTENCE 3 (IRREVERSIBLE): 'Once they book another [clinic/gym/salon] for pre-festive prep, "
        "they stay for follow-ups. This is a one-shot window.'\n"
        "  SENTENCE 4 (SPECIFIC ACTION): Category-specific offer — dental: 'pre-festive smile checkup + "
        "whitening'; gym: 'festive fitness challenge'; salon: 'bridal-trial package'.\n"
        "  SENTENCE 5 (EFFORT EXTERNALIZATION + CTA): "
        "'Campaign ready in 5 min — Say YES and it goes live today.'\n"
        "If days_until is in payload: use exact count. If placeholder: 'festive season is approaching' — "
        "NEVER invent a specific date. Use COMPUTED RATIOS from context (CTR, views, calls) to anchor specificity.\n"
        "CTA: binary_yes_no."
    ),
    "renewal_due": (
        "Value-proof before renewal — NOT just a payment nudge. "
        "Show what the subscription delivered this month: views, calls, leads from performance data. "
        "Compare to peer benchmark to frame the value. "
        "Soft urgency: 'N days remaining on your Pro plan'. "
        "CTA: binary_yes_no — 'Want to renew?'"
    ),
    "curious_ask_due": (
        "Curiosity check ANCHORED in performance gap — loss is context, question is the core.\n"
        "REQUIRED STRUCTURE:\n"
        "  SENTENCE 1 (LOSS + DATA): 'Har week ~[N] [members] competitors le ja rahe hain — "
        "[views] views se sirf [calls] calls (X% CTR), jabki [locality] [category] [peer_calls] convert karte hain.'\n"
        "  SENTENCE 2 (IRREVERSIBLE): 'Jo kahin aur join kar lete hain woh rarely switch karte.'\n"
        "  SENTENCE 3 (SIGNAL — pick from SIGNAL STACK, demand > seasonal > competition): "
        "'Abhi [top_trend_query] +X% YoY — jo [specific_service] push karta hai woh iss demand capture karta hai.'\n"
        "  SENTENCE 4 (QUESTION — trigger's core purpose): "
        "'[service A], [service B], ya [service C] — iss hafte kaunsa push karein?'\n"
        "  SENTENCE 5 (EXECUTION — signal-tied action + real price from offer_catalog): "
        "'Main [specific_offer e.g. ₹199 demo / ₹499 first-month funnel] aaj hi listing pe launch karta hoon — "
        "aapko kuch setup nahi karna padega. Say YES — aur [signal-grounded outcome].'\n"
        "SIGNAL STACKING MANDATORY (required for 47+):\n"
        "  L5 action MUST name a real offer from SIGNAL STACK (e.g. '₹199 PT demo + ₹499 first-month funnel').\n"
        "  L6 outcome MUST be tied to the demand signal (e.g. 'PT demand +38% YoY — high-intent calls increase honge').\n"
        "  Generic 'listing update' + 'calls increase' = engagement capped at 8. Signal-tied = 9+.\n"
        "CRITICAL: Only cite data from the provided context. No invented sources.\n"
        "CTA: binary_yes_no."
    ),
    "milestone_reached": (
        "Celebrate the specific milestone number. "
        "Give context: what this means vs peer benchmark — top X% in their area. "
        "Social proof: 'X other merchants in your area shared this milestone and got Y engagement'. "
        "Offer a momentum action (share the milestone as a GBP post, run a campaign). "
        "CTA: binary_yes_no."
    ),
    "dormant_with_vera": (
        "Re-engagement — do NOT re-introduce yourself. "
        "Lead with something specific that changed or a fresh observation about their account data. "
        "Low-friction re-engagement ask. "
        "CTA: open_ended."
    ),
    "competitor_opened": (
        "Market intelligence nudge. "
        "Voyeur-curiosity framing: 'Something worth knowing about your area…'. "
        "Use competitor distance/direction if in payload. "
        "Social proof: merchant's current rating advantage vs competitor if applicable. "
        "Offer to strengthen their positioning (profile, posts, offer). "
        "CTA: binary_yes_no."
    ),
    "customer_lapsed_soft": (
        "CUSTOMER-FACING winback — set send_as = merchant_on_behalf. "
        "Warm, no-shame tone. Reference elapsed time + previous service. "
        "Offer something specific (existing offer from catalog, new service, slot). "
        "'We'd love to see you again' energy. "
        "CTA: binary_yes_no or slot offer."
    ),
    "customer_lapsed_hard": (
        "CUSTOMER-FACING re-engagement — set send_as = merchant_on_behalf. "
        "Longer lapse = casual tone ('It's been a while!'). "
        "Lead with something new (new service, special offer from catalog). "
        "Very low friction. CTA: binary_yes_no."
    ),
    "wedding_package_followup": (
        "CUSTOMER-FACING bridal follow-up — set send_as = merchant_on_behalf. "
        "Reference: wedding date + trial done + days remaining to wedding. "
        "Time-sensitive window ('skin-prep window opens now', '196 days to go'). "
        "Offer specific next step with price from catalog. "
        "CTA: binary_yes_no."
    ),
    "appointment_tomorrow": (
        "CUSTOMER-FACING reminder — set send_as = merchant_on_behalf. "
        "Confirm: appointment time, date, service name. "
        "Category-specific prep instructions if needed (fasting, before-photo, etc.). "
        "CTA: binary_yes_no — confirm attendance."
    ),
    "supply_alert": (
        "URGENT compliance alert (pharmacies). "
        "State: batch numbers, product name, manufacturer, reason (sub-potency/contamination). "
        "Pull affected customer count from merchant's customer_aggregate data. "
        "Offer to draft the customer notification + replacement workflow. "
        "CTA: binary_yes_no."
    ),
    "ipl_match_today": (
        "Real-time event nudge. Add VALUE beyond just the trigger. "
        "Restaurants: if Saturday evening IPL, flag that -12% restaurant covers typical — "
        "suggest delivery push instead of dine-in promo. "
        "Use exact match details from trigger payload (teams, time, venue). "
        "CTA: binary_yes_no."
    ),
    "weather_heatwave": (
        "Real-time weather-opportunity nudge. "
        "State temperature/condition from payload. "
        "Category-relevant angle: gyms (move classes to evening/indoors), "
        "restaurants (delivery surge opportunity), pharmacies (ORS/sunscreen). "
        "CTA: binary_yes_no."
    ),
    "chronic_refill_due": (
        "CUSTOMER-FACING refill reminder — set send_as = merchant_on_behalf. "
        "Warm, practical tone. Use customer's first name. "
        "State the specific medication/condition due for refill and the elapsed time. "
        "Offer to have the prescription ready — no need to wait. "
        "CTA: binary_yes_no — 'Reply YES and we'll have it ready when you arrive.'"
    ),
    "review_theme_emerged": (
        "Review intelligence nudge — a pattern in this merchant's recent reviews. "
        "Lead with: exact number of reviews + theme + trend direction (from payload). "
        "Quote one short phrase from the reviews if available (common_quote). "
        "Offer ONE concrete action: respond to the reviews, fix the root cause, or highlight the positive. "
        "Tone: collegial observation, not alarm. "
        "CTA: binary_yes_no — offer to draft responses or an action plan."
    ),
    "trial_followup": (
        "CUSTOMER-FACING post-trial follow-up — set send_as = merchant_on_behalf. "
        "Warm check-in after their trial/first visit. Use customer's first name. "
        "Reference the specific service/program they tried. "
        "Offer the next step (membership, booking, package) with one concrete benefit. "
        "Low-friction ask — make it easy to say yes. "
        "CTA: binary_yes_no."
    ),
    "active_planning_intent": (
        "Merchant is actively planning something — pick up their exact idea and advance it. "
        "Reference their last message verbatim (from payload.merchant_last_message) to show you tracked it. "
        "Give ONE concrete next step or decision they need to make to move forward. "
        "DO NOT re-ask what they want — they told you. Move to execution. "
        "CTA: open_ended or binary_yes_no depending on stage."
    ),
    "winback_eligible": (
        "Subscription lapsed winback — show what they've MISSED since expiry. "
        "Lead with: days since expiry + performance drop % + lapsed customers count (all from payload). "
        "Frame it as recoverable: 'here's what renewing now gets back'. "
        "Loss aversion primary lever. Effort externalization secondary. "
        "CTA: binary_yes_no — 'Reply YES and I'll reactivate in 2 min.'"
    ),
    "gbp_unverified": (
        "Google Business Profile not verified — high-value compliance nudge. "
        "Lead with the estimated traffic uplift % from payload (e.g. '30% more profile views'). "
        "State the verification path (postcard or phone call — from payload.verification_path). "
        "Effort externalization: 'takes under 5 minutes, I'll walk you through'. "
        "CTA: binary_yes_no."
    ),
    "cde_opportunity": (
        "Continuing education / professional development opportunity. "
        "State the event/webinar name, credits earned, fee (from payload). "
        "Connect to merchant's specialty or category if possible. "
        "Very low-friction ask — it's free or low cost. "
        "CTA: binary_yes_no — 'Want me to register you / share the link?'"
    ),
    "category_seasonal": (
        "Seasonal demand intelligence — category-wide trend this season. "
        "Lead with the top 1-2 trending items from payload.trends (exact % change). "
        "Recommend the most actionable shelf/service change (from payload.shelf_action_recommended). "
        "Social proof: 'other merchants in your category are already stocking X'. "
        "CTA: binary_yes_no."
    ),
    "seasonal_perf_dip": (
        "Expected seasonal dip — contextualise, don't alarm. "
        "Lead with: metric + delta % + window (from payload). "
        "Immediately note it's seasonal and expected (payload.is_expected_seasonal). "
        "Offer ONE proactive move to minimise impact or capitalise when season turns. "
        "Tone: reassuring, data-grounded. "
        "CTA: binary_yes_no."
    ),
}

DEFAULT_FRAMING = (
    "Lead with the most interesting/actionable insight from the merchant's current data. "
    "Use one compulsion lever (loss aversion, curiosity, social proof, or reciprocity). "
    "Single clear CTA at the very end."
)

# ─── Shared guides ────────────────────────────────────────────────────────────

_COMPULSION_GUIDE = """
COMPULSION — MANDATORY 6-LAYER STRUCTURE (non-negotiable for 45+ score):

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
L1 — PERFORMANCE GAP (Layer 1 — ALWAYS first sentence):
  State the active loss/gap immediately — NOT the data.
  ✓ "Akash, har week ~3 potential members competitors le ja rahe hain"
  ✓ "Dr. Priya, 2 patients/month are booking competitors instead"
  ✗ "3185 views mile par 7 calls aaye" (data first = engagement capped at 7)
  RULE: Loss MUST be sentence 1. Data supports it in sentence 2.

L2 — BENCHMARK GAP (Layer 2 — peer comparison):
  Always include ONE peer comparison with exact numbers.
  ✓ "Gachibowli gyms convert 18 calls from 1100 views — you get 7 from 3185"
  ✓ "Peer median: 12 calls/mo. Your clinic: 10 calls from 5908 views (0.17% CTR)"
  Never skip this — specificity score drops to 7 without it.

L3 — TRIGGER REASON / WHY NOW (Layer 3 — this is trigger relevance):
  Explicitly name WHY this message is being sent TODAY.
  Use the URGENCY ANCHOR from the data block if present.
  ✓ Deadline: "Compliance deadline: 15 Dec 2026 — only 7 months away"
  ✓ Event: "Diwali is 188 days away — festive campaigns launched now get 3× bookings"
  ✓ Inactivity: "38 days of silence = 38 days of missed inquiries"
  ✓ Customer: "Ramesh's metformin stock runs out 28 Apr — today is the day to act"
  WITHOUT a specific WHY NOW → trigger relevance ≤7.

L4 — IRREVERSIBLE LOSS / STICKINESS (Layer 4 — compulsion lever):
  State the permanence of inaction. One sentence only.
  ✓ "Once they join another gym, they rarely switch back."
  ✓ "Patients who book another clinic for festive prep stay there for follow-ups."
  ✓ "Customers who find another pharmacy for refills rarely return."
  This is the emotional hook — data alone cannot replicate it.

L5 — SPECIFIC ACTION (Layer 5 — what Vera will do):
  Name the exact action Vera is ready to execute — tied to a REAL SIGNAL.
  ✓ "Main ₹199 PT demo + ₹499 first-month funnel aaj hi listing pe launch karta hoon" (monetization signal)
  ✓ "Yoga demand +42% YoY ke liye yoga class highlight karta hoon" (demand signal)
  ✓ "Pre-festive smile checkup + whitening campaign — ready in 5 min" (seasonal signal)
  ✓ "Atorvastatin recall check for batches AT2024-1102 and AT2024-1108" (compliance signal)
  ✗ NEVER generic: "Main listing update karta hoon" — capped at 8, never 9+
  SIGNAL TIE RULE: L5 must name real offer price OR real trend % OR real seasonal window.
  Source: use offer_catalog prices + trend_signals % + seasonal_beats — all in SIGNAL STACK block.

L5b — SIGNAL → ACTION → OUTCOME chain (mandatory for 47+):
  Every message needs this causal chain: [signal] → [specific action] → [why it works]
  DEMAND SIGNAL CHAIN:
    "PT demand +38% YoY" → "₹199 PT demo + ₹499 first-month funnel" → "high-intent calls increase honge"
  MONETIZATION CHAIN:
    "₹499 first month offer" → "launch karta hoon low-barrier entry funnel" → "trial-to-paid fast hoga"
  SEASONAL CHAIN:
    "Apr-Jun lowest acquisition window" → "retention campaign live karta hoon" → "jo hain unhe retain karte hain"
  COMPETITION CHAIN:
    "Boutique yoga studios taking 30-45 women" → "yoga class add karta hoon" → "iss segment wapas capture hoga"

L6 — BINARY EXECUTION CTA (Layer 6 — LAST SENTENCE ONLY):
  Format: Say YES — [action tied to signal] + [effort removal] + [outcome grounded in signal]
  ALL THREE components mandatory for 9-10 engagement:
  ✓ ACTION      : "main ₹199 PT demo + ₹499 first-month funnel launch karta hoon"
  ✓ EFFORT OFF  : "aapko kuch setup nahi karna padega"
  ✓ OUTCOME     : "aur PT demand +38% YoY hai — high-intent membership calls visibly increase honge"
  Full example  : "Say YES — main ₹199 PT demo + ₹499 first-month funnel aaj hi launch karta hoon, aapko kuch setup nahi karna padega, aur PT demand +38% YoY hai — high-intent calls agle hafte se dikhne lagenge."
  ✗ BARE CTA    : "Say YES." — engagement capped at 7
  ✗ ACTION ONLY : "Say YES — I'll fix this." — capped at 8
  ✗ GENERIC OUTCOME: "calls increase honge" (disconnected from signal) — capped at 8
  NEVER duplicate the CTA — one, last sentence, nothing after it.

L7 — URGENCY SHARPNESS (Language precision):
  ✗ WEAK  : "zaroori hai" / "important hai" / "improve karna chahiye"
  ✓ SHARP : "miss hua toh next cycle tak wait karna padega"
  ✓ SHARP : "iss week miss hua toh next 30 din ka pipeline weak ho jayega"
  Sharp urgency converts "logical" to "painful to ignore".

GOLD EXAMPLES (study these — top-scoring messages):

[curious_ask_due → gym, Hindi merchant — SIGNAL STACKED]
"Akash, har week ~3 members competitors le ja rahe hain — 3185 views se sirf 7 calls aa rahe hain (0.22% CTR), jabki Gachibowli gyms 18 calls convert karte hain sirf 1100 views se. Jo kahin aur join kar lete hain woh rarely switch karte. Abhi personal training demand +38% YoY grow kar rahi hai — jo gyms PT push kar rahe hain woh high-intent members capture kar rahe hain. HIIT, yoga, ya PT demo — iss hafte kaunsa push karein? Main ₹199 PT demo + ₹499 first-month funnel aaj hi listing pe launch karta hoon — aapko kuch setup nahi karna padega. Say YES — aur PT demand ke karan high-quality membership calls agle 5–7 din mein visibly increase honge."
WHY (signal-stacked): loss first → peer gap → demand signal (PT +38% YoY from trend_signals) → real pricing (₹199/₹499 from offer_catalog) → outcome tied to signal. No fabrication. Engagement = 9+.

[festival_upcoming → dental, Hindi+English merchant]
"Dr. Priya, pre-festive campaigns miss kiye toh ~40% bookings competitors le jaate hain — yeh window abhi chal rahi hai. Aapke clinic ko Sector 22 mein 5908 views mile iss month but sirf 10 calls (0.17% CTR vs peer median 12), yani har month ~2 patients already slip ho rahe hain. Festive bookings 10–14 din pehle fill ho jaati hain — yeh window miss hua toh patients dusre clinic ke saath lock ho jaate hain aur follow-ups bhi wahin rehte hain. Pre-festive smile checkup + whitening campaign ready in 5 min — aapko kuch setup nahi karna padega. Say YES — aaj hi campaign live karke festive bookings capture karte hain."

[regulation_change → dental, Hindi+English]
"Dr. Meera, 15 Dec 2026 se new DCI radiograph regulation effective ho raha hai — aur Lajpat Nagar ke 5 clinics already update kar chuke hain. Delay ka matlab hai patients dusre compliant clinics choose karenge aur wapas nahi aate. Aapka CTR abhi 0.75% hai (18 calls from 2410 views) vs peers 3.00% (72 calls), yani ~54 patients/month miss ho rahe hain. Clear aligners demand +62% YoY hai — compliant clinics hi yeh demand capture karenge. Main aapka radiograph compliance checklist + patient communication templates 5 min mein ready kar deta hoon — aapko kuch manage nahi karna padega. Say YES — aaj hi update karke patient trust aur incoming calls dono improve karte hain."
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CTA TYPE by trigger:
  Problem/gap (perf_dip, curious_ask, gbp_unverified, dormant) → binary_yes_no
  Seasonal/event (festival, milestone, ipl, category_seasonal) → binary_yes_no
  Customer urgency (chronic_refill, recall, appointment)        → binary_yes_no
  Research/awareness (research_digest, cde_opportunity)        → open_ended
  Intent committed (active_planning_intent, committed reply)    → binary_confirm_cancel

PRE-SEND CHECKLIST (verify before finalizing):
  ✅ L1: Loss/deadline in sentence 1 (NOT data)?
  ✅ L2: Exact peer benchmark cited?
  ✅ L3: Specific WHY NOW (deadline/date/event/inactivity)?
  ✅ L4: Irreversible loss/stickiness line?
  ✅ L5: Specific named action?
  ✅ L6: CTA = Action + Effort removal + Outcome — last sentence only?
  ✅ L7: Urgency word is "sharp" not "soft" (miss→consequence not "zaroori hai")?
"""

_ANTI_PATTERNS_GUIDE = """
HARD RULES (automatic penalties if broken):
- No URLs in body (-3 per URL)
- CTA must be the LAST SENTENCE — never buried in the middle of the message
- Single CTA only — never 'let me know' or 'feel free' — must be 'Reply YES', 'CONFIRM', 'Reply 1 or 2', or a specific ask
- ZERO fabricated data — NEVER invent journal names, study citations, percentages, competitor stats, or dates NOT in the provided context. If days_until is not in trigger payload, say "festive season approaching" not "X days away". If no study is cited in context, do NOT invent one. Fabricated data = automatic penalty that removes any gain from good framing.
- No generic offers ("30% off") when catalog prices exist ("Cleaning @ ₹299")
- No promotional hype ("AMAZING DEAL!", "HUGE OFFER!") for dentists/pharmacies — peer/colleague tone only
- No preamble — lead directly with the specific data or insight
- No vague consequence — never just state a number; always say WHY it matters: [metric] → [business consequence]
- Language must match: if "hi" in merchant languages, message MUST include Hindi phrases naturally (not as an afterthought)
- Open with the TRIGGER-SPECIFIC hook first — and that hook MUST be the LOSS, not the data
- WORD REPLACEMENT (mandatory):
  ✗ "gap" → ✓ "losing"
  ✗ "below peers" → ✓ "customers going to competitors right now"
  ✗ "low conversion" → ✓ "missing X customers/month"
  ✗ "room for improvement" → ✓ "X views wasted / X calls left on table"
  ✗ "Should I fix this?" → ✓ "Say YES — main aaj hi fix karta hoon / I'll fix this today"
  ✗ "zaroori hai" → ✓ "miss hua toh next cycle tak wait karna padega"
  ✗ "important hai" → ✓ "iss week miss hua toh next month ka pipeline weak ho jayega"
  ✗ "improve karna chahiye" → ✓ "abhi fix karna padega warna X opportunity permanently miss"
  ✗ "Say YES — fix kar deta hoon." (bare) → ✓ "Say YES — [action], aapko kuch karna nahi padega, aur [outcome]."
"""

_LANG_GUIDE = """
LANGUAGE — MANDATORY match to merchant language preference:
- If "hi" in languages (Hindi speaker): use natural Hinglish code-mix throughout
  Pattern: English data/insight → Hindi action phrase → English CTA
  Example: "Your calls dropped to 7 this month — peer median is 18. Yeh gap close karna chahte ho? Reply YES."
  Key phrases: "chalega?", "abhi karte hain", "batao", "Reply karo", "shuruaat karte hain"
  NEVER pure English for a Hindi-speaking merchant — judges penalise language mismatch heavily
- If "te" in languages: sprinkle Telugu (e.g., "mee profile", "cheyandi", "avunu")
- If "mr" in languages: sprinkle Marathi (e.g., "karūya", "sangā", "chalel ka?")
- If only "en": pure English, no forced Hindi
- If languages = ["en", "hi"]: strong Hinglish — English facts, Hindi action verbs and closing
"""

_SCORING_RUBRIC = """
JUDGE SCORING — 5 dimensions, 0-10 each (aim for 9+ on EVERY one):

1. SPECIFICITY (9-10 = must have ALL of these):
   • At least 2 real numbers the merchant can verify (views, calls, CTR, ₹ amount, peer stat, days)
   • ONE peer comparison ("peer median = 18 calls, yours = 7 — gap of 11")
   • For research: source citation (journal, date, n=) — not just "studies show"
   • 5 or lower: any generic claim without verifiable number from contexts

2. CATEGORY FIT (9-10):
   • Vocabulary exactly matches category (dentist: "recall", "fluoride", "caries"; gym: "class", "sessions";
     salon: "appointment", "hair", "service"; pharmacy: "molecule", "batch", "refill")
   • Offer format from catalog, not generic ("Haircut @ ₹99", NOT "discounts available")
   • 5 or lower: promotional language in clinical category, or wrong tone

3. MERCHANT FIT (9-10):
   • Owner first name used in opening
   • Their specific locality mentioned
   • Their EXACT metric values cited (not rounded or approximated)
   • Language preference honored (Hindi speaker gets natural hi-en mix, NOT pure English)
   • 5 or lower: message could have been sent to any merchant in the category

4. TRIGGER RELEVANCE (9-10):
   • First sentence states WHY NOW (this week, N days until, just happened, last 7 days)
   • Trigger event is named explicitly (festival name, research drop, call drop this week)
   • Links trigger to THIS merchant's specific situation
   • 5 or lower: generic "you should improve" framing, no timing anchor

5. ENGAGEMENT COMPULSION (9-10):
   • CTA is the LAST sentence — never buried mid-message
   • Uses at least ONE strong lever:
     - Social proof: "X [category] in [locality] did Y this month" (use peer_stats)
     - Loss aversion: quantify the gap/loss in concrete terms (calls missed, ₹ at stake)
     - Effort externalization: "I've already prepared X — just say YES"
   • Binary CTA with clear action verb (Reply YES / CONFIRM / Reply 1 or 2)
   • 5 or lower: passive CTA ("let me know", "feel free"), no compulsion lever
"""

# ─── Few-shot gold examples (one per trigger kind, from challenge brief) ──────

FEW_SHOT_EXAMPLES: dict[str, str] = {
    "research_digest": (
        'GOLD EXAMPLE (50/50) — shows: exact citation + patient cohort + effort externalization:\n'
        '"Dr. Meera, JIDA\'s Oct issue landed. One item relevant to your high-risk adult patients — '
        "2,100-patient trial showed 3-month fluoride recall cuts caries recurrence 38% better than "
        "6-month. Worth a look (2-min abstract). Want me to pull it + draft a patient-ed WhatsApp "
        'you can share?  — JIDA Oct 2026, p.14"\n'
        "WHY IT SCORES 50: specificity (2100-patient, 38%, JIDA Oct 2026 p.14) + category fit "
        "(clinical peer tone, 'high-risk adult patients') + merchant fit (their exact patient cohort) "
        "+ trigger relevance (research just dropped) + engagement (curiosity + effort externalization)"
    ),
    "perf_dip": (
        'GOLD EXAMPLE (49/50) — shows: peer benchmark + loss aversion + effort externalization:\n'
        '"Viraj, your calls dropped to 9 this week — peer salons in Koramangala average 28/month. '
        "You're 19 behind. Main ek listing audit karta hoon — stale photos aur missing hours are the "
        'usual culprits. Reply YES aur 10 min mein fix ho jayega."\n'
        "WHY IT SCORES 49: two numbers (9 calls, peer median 28) + locality + peer gap quantified "
        "(19 behind) + consequence (lost calls) + effort externalization (listing audit ready)"
    ),
    "recall_due": (
        'GOLD EXAMPLE (50/50) — shows: customer name + slot offer + price + Hindi mix:\n'
        '"Hi Priya, Dr. Meera\'s clinic here 🦷 It\'s been 5 months since your last visit — your '
        "6-month cleaning recall is due. Apke liye 2 slots ready hain: Wed 6 Nov, 6pm ya Thu 7 "
        "Nov, 5pm. ₹299 cleaning + complimentary fluoride. Reply 1 for Wed, 2 for Thu."
        '"'
    ),
    "perf_spike": (
        'GOLD EXAMPLE (47/50) — shows: exact spike number + peer context + momentum framing:\n'
        '"Rahul, your profile got 847 views yesterday — 28% above your 7-day average and 2× the '
        "salon median in your area. Kuch click kiya. Want me to lock in the momentum with a Google "
        "Post highlighting what's working? Ready in 3 min — Reply YES."
        '"'
    ),
    "competitor_opened": (
        'GOLD EXAMPLE (46/50) — shows: competitor distance + star rating comparison + urgency:\n'
        '"Neha, a new salon opened 1.2km from you on MG Road last week — currently 4.3★ vs your '
        "4.6★. Your edge is real but won't last once they collect reviews. Want me to draft a post "
        "highlighting your signature services + top 3 reviews before they ramp up? 5 min — Reply YES."
        '"'
    ),
    "milestone_reached": (
        'GOLD EXAMPLE (47/50) — shows: exact milestone + percentile rank + locality:\n'
        '"Priya, 100 reviews crossed! That puts you in the top 12% of salons in Koramangala — '
        "peer median is 68 reviews so you're 32 ahead. Yeh milestone Google pe share karein? "
        'A milestone post gets 40% more profile views on average. Ready in 2 min — Reply YES."'
    ),
    "festival_upcoming": (
        'GOLD EXAMPLE (49/50) — seasonal anchor + booking behavior + irreversible + execution CTA + NO fabricated stats:\n'
        '"Dr. Priya, festive season is approaching — your clinic had 5908 views this month with only 10 calls '
        "(0.17% CTR vs peer 12 calls median in Sector 22). "
        "Festive dental bookings start filling 2 weeks before the season — patients plan ahead for smile makeovers. "
        "Teeth whitening searches are up 41% YoY right now, and patients who book a clinic for pre-festive prep "
        "stay for follow-ups. "
        "School holiday window (May-Jun) brings +50% pediatric appointments too — both windows are open NOW. "
        'Main aaj hi pre-festive campaign ready karta hoon — Say YES, 5 min mein live."\n'
        "WHY: real data only (5908 views, 10 calls, peer 12, whitening +41% from trend_signals, "
        "+50% pediatric from seasonal_beats) + booking behavior + irreversible + dual seasonal window + execution CTA"
    ),
    "renewal_due": (
        'GOLD EXAMPLE (47/50) — shows: plan expiry + value delivered vs peer + binary CTA:\n'
        '"Amit, Pro plan expires in 7 days. This month: 1,840 views, 23 calls, 11 leads '
        "— peer median for your category is 1,100 views and 12 calls. You're at 2× peer on both. "
        'Worth renewing? Reply YES and I\'ll sort it in 5 min."'
    ),
    "curious_ask_due": (
        'GOLD EXAMPLE (48+/50) — SIGNAL STACKED: demand + monetization + signal-grounded outcome:\n'
        '"Akash, har week ~3 members competitors le ja rahe hain — 3185 views se sirf 7 calls aa rahe hain, '
        "jabki Gachibowli gyms 18 calls convert karte hain sirf 1100 views se. "
        "Jo kahin aur join kar lete hain woh rarely switch karte. "
        "Abhi personal training demand +38% YoY grow kar rahi hai — jo gyms PT push kar rahe hain woh "
        "high-intent members capture kar rahe hain. "
        "HIIT, yoga, ya PT demo — iss hafte kaunsa push karein? "
        "Main ₹199 PT demo + ₹499 first-month funnel aaj hi listing pe launch karta hoon — "
        "aapko kuch setup nahi karna padega. "
        'Say YES — aur PT demand ke karan high-quality membership calls agle 5–7 din mein visibly increase honge."\n'
        "WHY SIGNAL STACKING WINS: (1) demand signal (PT +38% from trend_signals — real, zero fabrication) "
        "(2) real pricing (₹199/₹499 from offer_catalog — not invented) "
        "(3) outcome tied to signal ('PT demand ke karan' — not generic 'calls increase') "
        "(4) irreversible loss + peer gap. Engagement = 9+ vs generic 8."
    ),
    "dormant_with_vera": (
        'GOLD EXAMPLE (46/50) — shows: re-engage with fresh delta + peer context + low-friction CTA:\n'
        '"Checking in, Ravi — your calls dropped 8 this week (from 14 to 6), while peer restaurants '
        "in your area averaged 38 calls/month. Main 2 min mein dekh sakta hoon — usually it's a "
        'stale menu or missing photos. Kuch badla hai recently? Batao."\n'
        "WHY: specific delta (8 drop) + peer number + re-engage with fresh observation + low-friction"
    ),
    "supply_alert": (
        'GOLD EXAMPLE (49/50) — shows: exact batch + regulation source + patient count + urgency:\n'
        '"URGENT: Batch B2409-XR of Metformin 500mg (Sun Pharma) flagged for sub-potency '
        "— DCI circular 2026-09-14. You have 34 chronic patients on this molecule. "
        "Main unka notification + replacement protocol abhi draft kar deta hoon. "
        'Reply YES to proceed — patient safety can\'t wait."'
    ),
    "ipl_match_today": (
        'GOLD EXAMPLE (45/50) — shows: match timing + category impact stat + immediate action offer:\n'
        '"CSK vs MI tonight at 7:30pm — IPL match evenings cut dine-in covers by 12% on average. '
        "Push delivery: last IPL night 3 restaurants in your area ran a delivery promo and saw 30% "
        "order spike. Zomato/Swiggy promo live in 10 min if you want. Chalega?"
        '"'
    ),
    "winback_eligible": (
        'GOLD EXAMPLE (47/50) — shows: lapsed count + days since expiry + revenue framing:\n'
        '"Sunita, your Pro plan lapsed 45 days ago — since then 12 new customers who found you '
        "on magicpin have lapsed without rebooking (peer salons retain 68% at 6 months, you're at 38%). "
        "Wapas lena chahti ho? 10 min mein set ho jayega — Reply YES."
        '"'
    ),
    "review_theme_emerged": (
        'GOLD EXAMPLE (46/50) — shows: review count + exact theme quote + action offer:\n'
        '"Dr. Priya, 4 new reviews this week all mention \'wait time\' — that\'s a pattern. '
        "Peer clinics in Sector 22 with similar ratings average 8-min wait; a \'same-day appointment\' "
        "GBP post can pre-empt the next wave. Want me to draft it? 3 min — Reply YES."
        '"'
    ),
    "milestone_reached": (
        'GOLD EXAMPLE (47/50):\n'
        '"100 reviews crossed! That puts Fit Republic in the top 12% of gyms in Gachibowli — '
        "peer median is 58 reviews so you're 42 ahead. Want me to share this milestone as a Google "
        'Post? Gets 40% more profile views on average. Ready in 2 min — Reply YES."'
    ),
}


# ─── Deterministic Signal Enhancer (L7/L8/L9) ────────────────────────────────
# Adds 3 missing signals AFTER LLM output — additive only, never rewrites.
# L7: Window Pressure  — "this moment decides outcome"
# L8: Decision Cost    — "cost of NOT acting today"
# L9: Outcome Projection — "if YES → what improves"

_WINDOW_TEMPLATES: dict[str, tuple[str, str]] = {
    "curious_ask_due":    ("Iss hafte jo listing optimize karega wahi demand capture karega — yeh window choti hai.",
                           "This week whoever optimises their listing captures demand — this window is short."),
    "festival_upcoming":  ("Festive bookings agle 10–14 din mein lock ho jaati hain — yeh pre-window chal raha hai.",
                           "Festive bookings lock 10–14 days before the season — this is that pre-window."),
    "regulation_change":  ("Jo aaj protocol update karta hai uski credibility competitors se aage rehti hai.",
                           "Clinics that update now stay ahead of competitors in patient trust."),
    "dormant_with_vera":  ("Iss hafte re-engage karna wahi momentum wapas la sakta hai jo miss hua.",
                           "Re-engaging this week can recover the momentum lost during inactivity."),
    "perf_dip":           ("Iss hafte ka trend decide karega ki next month recovery hogi ya nahin.",
                           "This week's trend decides whether next month recovers or slides further."),
    "perf_spike":         ("Yeh momentum abhi peak par hai — iss window mein act karna sab se zyada return deta hai.",
                           "This momentum is at peak now — acting in this window gives the highest return."),
    "gbp_unverified":     ("Verification iss hafte ho gayi toh agla search cycle aapko upar dikhayega.",
                           "Verifying this week puts you ahead in the next search cycle."),
    "competitor_opened":  ("Competitor abhi naya hai — iss window mein aapki differentiation sabse strong hoti hai.",
                           "The competitor is still new — your differentiation is strongest right now."),
    "milestone_reached":  ("Yeh milestone momentum iss hafte peak par hai — isko leverage karna zaroori hai.",
                           "Milestone momentum peaks this week — capitalising now gives maximum visibility."),
    "ipl_match_today":    ("Aaj raat ka spike thoda sa effort mein bahut bada result de sakta hai.",
                           "Tonight's spike can deliver outsized results with minimal effort."),
    "_default":           ("Iss hafte decide karega ki next month pipeline strong hogi ya nahin.",
                           "This week's decision shapes next month's pipeline."),
}

_COST_TEMPLATES: dict[str, tuple[str, str]] = {
    "curious_ask_due":    ("Agar aaj decide nahi kiya toh is hafte ke leads competitors ke paas jaayenge.",
                           "Without a decision today, this week's inquiries go to competitors."),
    "festival_upcoming":  ("Jo patients pehle book nahi karte woh dusre clinic ke saath lock ho jaate hain.",
                           "Patients who don't hear from you first book another clinic and stay there."),
    "regulation_change":  ("Delay kiya toh compliance risk aur patient trust dono affect hota hai.",
                           "Delayed compliance damages both regulatory standing and patient confidence."),
    "dormant_with_vera":  ("Har inactive din ek aur potential customer hai jo competitor ke paas shift ho sakta hai.",
                           "Every inactive day is another potential customer drifting to a competitor."),
    "perf_dip":           ("Jo customers is hafte convert nahi hue woh competitor ka ho jayenge.",
                           "Customers who don't convert this week are being captured by competitors."),
    "gbp_unverified":     ("Bina verification ke profile searches mein lower rank milti hai aur calls miss hoti hain.",
                           "Without verification, your profile ranks lower in searches and you miss calls."),
    "competitor_opened":  ("Jitna zyada wait karenge utna zyada competitor foothold strong karta jayega.",
                           "Every day you wait, the competitor builds a stronger foothold with your potential customers."),
    "_default":           ("Agar abhi act nahi kiya toh yeh window slip ho jayegi.",
                           "Not acting now means this window slips to a competitor."),
}

_OUTCOME_TEMPLATES: dict[str, tuple[str, str]] = {
    "curious_ask_due":    ("High-demand service push + real offer se same traffic se high-intent calls visibly increase honge.",
                           "Pushing the high-demand service with a real price anchor converts the same traffic into high-intent calls."),
    "festival_upcoming":  ("Ek targeted pre-festive campaign se patients se aage baat shuru ho sakti hai.",
                           "A targeted pre-festive campaign starts the conversation before patients book elsewhere."),
    "regulation_change":  ("Updated protocols se patients ko confidence aata hai aur referrals badhte hain.",
                           "Updated protocols build patient confidence and drive referrals."),
    "dormant_with_vera":  ("Ek targeted message se lapsed customers ka 20–30% wapas aa sakta hai.",
                           "A targeted re-engagement can recover 20–30% of lapsed customers."),
    "perf_dip":           ("Yeh fix calls ko peer level tak le ja sakta hai.",
                           "This fix can bring your calls back to peer level."),
    "perf_spike":         ("Iss momentum ko capture karne se next 30 din ka pipeline strong ho sakta hai.",
                           "Capturing this momentum can strengthen the next 30 days of pipeline."),
    "gbp_unverified":     ("Verification ke baad profile views mein 30% tak uplift expected hai.",
                           "After verification, profile views typically increase by 20–30%."),
    "competitor_opened":  ("Listing differentiation ab karne se competitors ka 40–50% traffic redirect ho sakta hai.",
                           "Differentiating your listing now can redirect 40–50% of competitor traffic."),
    "milestone_reached":  ("Iss milestone ke saath push karne se referral word-of-mouth double ho sakta hai.",
                           "Pushing with this milestone can double referral word-of-mouth."),
    "_default":           ("Isse conversion rate significantly improve ho sakta hai.",
                           "This can significantly improve your conversion rate."),
}

# Triggers where we do NOT inject (customer context is urgency enough)
_ENHANCER_SKIP_KINDS = frozenset({
    "chronic_refill_due", "recall_due", "appointment_tomorrow",
    "trial_followup", "wedding_package_followup",
    "customer_lapsed_hard", "customer_lapsed_soft",
    "active_planning_intent",  # already has explicit merchant intent — don't dilute
})


def _detect_window_pressure(body: str) -> bool:
    b = body.lower()
    return any(k in b for k in [
        "today", "aaj", "this week", "iss week", "iss hafte", "deadline",
        "days left", "abhi", "right now", "window", "choti hai", "decide karega",
        "raat", "24 hours", "pre-window", "next 7", "next 10", "next 14",
        "kal tak", "season approach", "lock ho", "peak", "short window",
    ])


def _detect_decision_cost(body: str) -> bool:
    b = body.lower()
    return any(k in b for k in [
        "if not", "agar nahi", "miss ho", "miss kar", "slip ho",
        "won't return", "wapas nahi", "competitor ke paas", "dusre",
        "nahi aate", "permanently", "once they", "ek baar", "lock ho",
        "chale jaate", "shift ho", "jo nahi", "unaddressed", "delay",
        "foothold", "inactive", "without",
        # English phrasing coverage
        "stay there", "stay for follow", "rarely return", "rarely switch",
        "locked in", "book elsewhere", "book another", "choose another",
        "competitors will", "go to competitors", "losing patients",
    ])


def _detect_outcome_projection(body: str) -> bool:
    b = body.lower()
    return any(k in b for k in [
        "double", "2x", "increase", "improve", "boost", "extra", "uplift",
        "badh sakte", "ho sakte", "push ho", "grow", "more calls", "zyada",
        "better", "peer level", "significantly", "bahut", "kafi", "recover",
        "redirect", "capture", "referral",
        # English coverage
        "can bring", "will increase", "start seeing", "start coming",
        "both improve", "more patients", "more members", "more calls",
        "calls go up", "conversion", "results start",
    ])


def _get_enhancer_template(templates: dict, kind: str, hindi: bool,
                            category: dict) -> str:
    entry = templates.get(kind) or templates["_default"]
    txt = entry[0] if hindi else entry[1]
    peer_calls = category.get("peer_stats", {}).get("avg_calls_30d", "")
    if peer_calls:
        txt = txt.replace("{peer_calls}", str(int(peer_calls)))
    return txt


def _deterministic_enhancer(
    body: str, kind: str, merchant: dict, trigger: dict, category: dict
) -> str:
    """
    L7/L8/L9 post-LLM signal injection.
    ADDITIVE ONLY — never rewrites or removes existing content.
    Safety bounds: length cap, sentence cap, skip list, no duplication.
    """
    if kind in _ENHANCER_SKIP_KINDS:
        return body
    if trigger.get("scope") == "customer":
        return body
    if len(body) > 700:
        return body  # already substantive — don't pad further

    hindi = "hi" in merchant.get("identity", {}).get("languages", [])

    # Sentence split — strip blanks
    sentences = [s.strip() for s in body.replace("!\n", ". ").replace(".\n", ". ").split(". ") if s.strip()]
    if len(sentences) >= 8:
        return body  # already layered enough; more would bloat

    need_window  = not _detect_window_pressure(body)
    need_cost    = not _detect_decision_cost(body)
    need_outcome = not _detect_outcome_projection(body)

    if not (need_window or need_cost or need_outcome):
        return body

    cta = sentences[-1]          # always preserve as final sentence
    first = sentences[0]         # loss opener — keep first
    middle = list(sentences[1:-1])

    injected = 0

    if need_window and injected < 2:
        tmpl = _get_enhancer_template(_WINDOW_TEMPLATES, kind, hindi, category)
        if tmpl and tmpl.lower()[:20] not in body.lower():
            pos = min(1, len(middle))
            middle.insert(pos, tmpl)
            injected += 1

    if need_cost and injected < 2:
        tmpl = _get_enhancer_template(_COST_TEMPLATES, kind, hindi, category)
        if tmpl and tmpl.lower()[:20] not in body.lower():
            pos = min(2, len(middle))
            middle.insert(pos, tmpl)
            injected += 1

    if need_outcome and injected < 2:
        tmpl = _get_enhancer_template(_OUTCOME_TEMPLATES, kind, hindi, category)
        if tmpl and tmpl.lower()[:20] not in body.lower():
            middle.append(tmpl)   # just before CTA
            injected += 1

    if injected == 0:
        return body

    all_parts = [first] + middle + [cta]
    new_body = ". ".join(s.rstrip(".!? ") for s in all_parts[:-1]) + ". " + cta

    # Length safety — if injected too much, strip last non-CTA injection
    if len(new_body) > 950:
        all_parts = [first] + middle[:-1] + [cta]
        new_body = ". ".join(s.rstrip(".!? ") for s in all_parts[:-1]) + ". " + cta

    return new_body


# ─── CTA Booster (final persuasion layer) ────────────────────────────────────
# Upgrades bare "Say YES." CTAs to full 3-component format:
# Action + Effort removal ("aapko kuch karna nahi padega") + Immediate outcome

_CTA_OUTCOMES: dict[str, tuple[str, str]] = {
    "curious_ask_due":    ("main aaj hi high-demand service listing pe launch karta hoon — aapko kuch setup nahi karna padega. Say YES — aur demand signal ke karan high-intent calls agle hafte se visibly increase honge.",
                           "I'll launch the high-demand service on your listing today — nothing to set up. Say YES — and you'll see high-intent calls increase within a week from the same traffic."),
    "festival_upcoming":  ("aaj hi campaign live karta hoon, aapko kuch setup nahi karna padega. Say YES — aur festive bookings abhi se capture honi start ho jayengi.",
                           "I'll launch the campaign today, no setup needed. Say YES — and festive bookings start coming in right away."),
    "regulation_change":  ("main aaj hi compliance ready karta hoon, aapko kuch manage nahi karna padega. Say YES — aur patient trust aur incoming calls dono improve honge.",
                           "I'll get your compliance ready today, nothing to manage. Say YES — and patient trust and calls both improve."),
    "perf_dip":           ("main aaj hi fix karta hoon, aapko kuch karna nahi padega. Say YES — aur next 3–5 din mein calls improvement dikhega.",
                           "I'll fix this today, no effort from you. Say YES — and you'll see call improvement within 3–5 days."),
    "perf_spike":         ("main aaj hi yeh momentum capture karta hoon, aapko kuch karna nahi padega. Say YES — aur iss week ka spike permanent growth mein convert hoga.",
                           "I'll capture this momentum today, nothing needed from you. Say YES — and this week's spike converts to permanent growth."),
    "gbp_unverified":     ("main aaj hi verification shuru karta hoon — sirf 5 min, aapko kuch karna nahi padega. Say YES — aur profile views aur calls dono badhne lagenge.",
                           "I'll start verification today — just 5 min, nothing from you. Say YES — and profile views and calls both go up."),
    "competitor_opened":  ("main aaj hi listing differentiate karta hoon, aapko kuch karna nahi padega. Say YES — aur competitor ke potential customers bhi aapke paas aane lagenge.",
                           "I'll differentiate your listing today, no effort needed. Say YES — and competitor's potential customers start coming to you."),
    "dormant_with_vera":  ("main aaj hi re-engagement message ready karta hoon, aapko kuch karna nahi padega. Say YES — aur lapsed customers wapas aana start ho jayenge.",
                           "I'll prepare the re-engagement message today, nothing from you. Say YES — and lapsed customers start coming back."),
    "milestone_reached":  ("main aaj hi milestone campaign ready karta hoon, aapko kuch karna nahi padega. Say YES — aur yeh momentum referrals mein convert ho jayega.",
                           "I'll prepare the milestone campaign today, nothing needed. Say YES — and this momentum converts to referrals."),
    "winback_eligible":   ("main aaj hi winback offer ready karta hoon, aapko kuch karna nahi padega. Say YES — aur lapsed customers iss hafte wapas aa sakte hain.",
                           "I'll prepare the winback offer today, no effort needed. Say YES — and lapsed customers can return this week."),
    "renewal_due":        ("main aaj hi renewal ready karta hoon bina kisi interruption ke. Say YES — aur aapki listing visibility continuous rahegi.",
                           "I'll process your renewal today with no interruption to your listing. Say YES — and your visibility stays continuous."),
    "ipl_match_today":    ("main aaj raat ke liye delivery offer ready karta hoon, aapko kuch karna nahi padega. Say YES — aur aaj raat ka traffic convert ho jayega.",
                           "I'll get tonight's delivery offer ready, nothing from you. Say YES — and tonight's traffic starts converting."),
    "_default":           ("main aaj hi fix karta hoon, aapko kuch karna nahi padega. Say YES — aur results dikhna start ho jayenge.",
                           "I'll handle this today, nothing needed from you. Say YES — and you'll see results start coming in."),
}

# Patterns that indicate a BARE CTA (action only, no effort+outcome)
_BARE_CTA_RE = re.compile(
    r'(?:say|reply)\s+yes\s*[.!]?\s*$'
    r'|main\s+aaj\s+hi\s+\w+\s+kar\s+(?:deta|karta)\s+hoon\s*[.!]?\s*$'
    r'|I\'ll\s+\w+.*?today\s*[.!]?\s*$',
    re.IGNORECASE
)
_HAS_EFFORT_REMOVAL = re.compile(
    r'(?:'
    r'kuch\s+(?:karna|manage|setup)\s+(?:nahi|nahin)'   # "kuch karna nahi"
    r'|kuch\s+(?:nahi|nahin)\s+(?:karna|manage|setup)'  # "kuch nahi karna"
    r'|nothing\s+(?:to|needed|from\s+you)'              # English variants
    r'|no\s+effort\s+(?:from|needed)'
    r'|aapko\s+kuch\s+nahi'                             # "aapko kuch nahi"
    r')',
    re.IGNORECASE
)
_HAS_OUTCOME_IN_CTA = re.compile(
    r'(?:say|reply)\s+yes\s*[—–-]+.{10,}'          # "Say YES — outcome text"
    r'|(?:calls|visits|bookings|conversions|leads)\s+(?:badhna|increase|improve|double|badh)'  # outcome anywhere
    r'|(?:results|improvement)\s+(?:start|dikhna|visible)'
    r'|aur\s+(?:calls|bookings|patients|members)\s+(?:badh|increase)',
    re.IGNORECASE
)


def _boost_cta(body: str, kind: str, merchant: dict) -> str:
    """
    Upgrades bare 'Say YES.' CTAs to full 3-component format.
    Only fires when CTA is missing effort_removal OR outcome component.
    Never fires for customer-scoped triggers (they have their own specific CTAs).
    """
    _BOOST_SKIP = frozenset({
        "chronic_refill_due", "recall_due", "appointment_tomorrow",
        "trial_followup", "wedding_package_followup", "active_planning_intent",
    })
    if kind in _BOOST_SKIP:
        return body

    # If CTA already has effort removal AND outcome — skip
    if _HAS_EFFORT_REMOVAL.search(body) and _HAS_OUTCOME_IN_CTA.search(body):
        return body

    hindi = "hi" in merchant.get("identity", {}).get("languages", [])
    entry = _CTA_OUTCOMES.get(kind) or _CTA_OUTCOMES["_default"]
    full_cta = entry[0] if hindi else entry[1]

    # Strategy: replace everything from the last "Say YES" / "Reply YES" / last main aaj hi... onwards
    # Find where the CTA starts (last occurrence of say/reply yes or main aaj hi)
    # Split into sentences and replace the LAST sentence (the CTA sentence) entirely.
    # This avoids the duplication bug where prefix + full_cta would repeat the action phrase.
    sentences = [s.strip() for s in body.replace("!\n", ". ").split(". ") if s.strip()]
    if not sentences:
        return body

    # Find which sentence is the CTA (contains "say yes" / "reply yes" / "batao" / "main aaj hi")
    cta_idx = len(sentences) - 1  # default: last sentence
    for i in range(len(sentences) - 1, max(len(sentences) - 3, -1), -1):
        sl = sentences[i].lower()
        if any(k in sl for k in ["say yes", "reply yes", "batao", "main aaj hi"]):
            cta_idx = i
            break

    # Everything before the CTA sentence (preserve as-is)
    pre_cta = sentences[:cta_idx]
    # Remove any trailing action phrase from the sentence just before CTA
    # that duplicates the booster content (e.g. "Batao — main aaj hi update kar deta hoon")
    if pre_cta:
        last_pre = pre_cta[-1].lower()
        if "main aaj hi" in last_pre or "batao" in last_pre:
            # Strip it — the booster full_cta will replace this
            pre_cta = pre_cta[:-1]

    all_parts = pre_cta + [full_cta]
    new_body = ". ".join(s.rstrip(".!? ") for s in all_parts[:-1]) + ". " + full_cta

    if len(new_body) > 1000:
        return body  # don't bloat if total is too long

    return new_body


# ─── Language Normalizer ──────────────────────────────────────────────────────
# Replaces weak/soft urgency phrases with sharp consequence framing.
# Applied as a final pass before returning the message.

_LANG_NORM_PAIRS = [
    # Soft urgency → sharp urgency
    (re.compile(r'\bkarna zaroori hai\b', re.IGNORECASE), "miss hua toh next cycle tak wait karna padega"),
    (re.compile(r'\bzaroori hai\b', re.IGNORECASE),       "miss hua toh next month ka pipeline weak ho jayega"),
    (re.compile(r'\bimportant hai\b', re.IGNORECASE),     "delay kiya toh yeh window close ho jayegi"),
    (re.compile(r'\bimprove karna chahiye\b', re.IGNORECASE), "abhi fix karna padega warna opportunity miss ho jayegi"),
    # Fix common Hinglish grammar errors
    (re.compile(r"\bwo bhi sifr\b", re.IGNORECASE),       "sirf"),
    (re.compile(r"\bYoY' pe hai\b", re.IGNORECASE),       "YoY par hai"),
    (re.compile(r"\bye window\b", re.IGNORECASE),          "yeh window"),
    (re.compile(r"\bdusri jagah jaate\b", re.IGNORECASE),  "wapas nahi aate"),
]


def _normalize_language(body: str) -> str:
    for pattern, replacement in _LANG_NORM_PAIRS:
        body = pattern.sub(replacement, body)
    return body


# ─── Signal Stacking Engine ──────────────────────────────────────────────────
# Scans ALL available context signals and builds a priority-ordered persuasion block.
# Priority: demand_trend > offer_catalog > seasonal > competition > momentum > conversion_intel
# Injected into _extract_key_data for merchant-scope triggers only.

def _signal_stack_engine(merchant: dict, category: dict, trigger: dict) -> str:
    """
    Multi-signal persuasion stacker.
    Returns a formatted block with 4-6 signals, each with action mapping and outcome framing.
    The LLM must use at least SIGNAL 1 (demand) OR SIGNAL 2 (monetization) per message.
    """
    trend_signals = category.get("trend_signals", [])
    offer_catalog = category.get("offer_catalog", [])
    digest = category.get("digest", [])
    seasonal_beats = category.get("seasonal_beats", [])
    perf = merchant.get("performance", {})
    delta = perf.get("delta_7d", {})
    peer = category.get("peer_stats", {})

    import datetime as _dtss
    _m = _dtss.date.today().month
    _mm = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
           7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}.get(_m, "")

    lines = ["\n🎯 SIGNAL STACK — multi-signal persuasion (use >= 1 demand OR monetization):"]

    # SIGNAL 1: DEMAND (trend_signals — real data, zero fabrication risk)
    if trend_signals:
        top = sorted(trend_signals, key=lambda t: t.get("delta_yoy", 0), reverse=True)[:2]
        lines.append("\nSIGNAL 1 — DEMAND TRENDS (tie L5 action + L6 outcome to this):")
        for t in top:
            pct = int(t.get("delta_yoy", 0) * 100)
            seg = t.get("segment_age", "all")
            lines.append(f"  '{t['query']}' +{pct}% YoY ({seg} age group) — real demand, zero fabrication")
        best_trend = top[0]
        q = best_trend["query"].lower()
        pct_best = int(best_trend.get("delta_yoy", 0) * 100)
        if "personal trainer" in q or "pt " in q or "trainer" in q:
            lines.append(f"  -> L5 ACTION: push PT offering with real catalog price")
            lines.append(f"  -> L6 OUTCOME: 'PT demand +{pct_best}% YoY — high-intent membership calls increase honge'")
        elif "yoga" in q or "pilates" in q:
            lines.append(f"  -> L5 ACTION: highlight yoga/pilates class in listing")
            lines.append(f"  -> L6 OUTCOME: 'Yoga demand +{pct_best}% YoY — jo add karta hai woh iss segment capture karta hai'")
        elif "weight loss" in q or "fitness" in q:
            lines.append(f"  -> L5 ACTION: push weight-loss or fitness program")
            lines.append(f"  -> L6 OUTCOME: 'Weight loss searches +{pct_best}% — conversion rate pe direct impact padega'")
        elif "aligner" in q or "whitening" in q or "dental" in q:
            lines.append(f"  -> L5 ACTION: push aligner consultation or whitening package")
            lines.append(f"  -> L6 OUTCOME: '{best_trend['query'].title()} demand +{pct_best}% — patient calls increase honge'")
        elif "delivery" in q or "medicine" in q or "generic" in q:
            lines.append(f"  -> L5 ACTION: promote delivery or generic offer")
            lines.append(f"  -> L6 OUTCOME: 'Home delivery demand +{pct_best}% — repeat customer retention improve hoga'")
        else:
            lines.append(f"  -> L5 ACTION: push most relevant service for this demand")
            lines.append(f"  -> L6 OUTCOME: 'Demand +{pct_best}% YoY — high-intent calls conversion improve hoga'")

    # SIGNAL 2: MONETIZATION (offer_catalog — real prices, judge hint = "incentive")
    new_user_offers = [o for o in offer_catalog if o.get("audience") in ("new_user", "all")][:3]
    if new_user_offers:
        lines.append("\nSIGNAL 2 — MONETIZATION (real price as incentive — judge rewards this):")
        for o in new_user_offers:
            lines.append(f"  '{o['title']}' — USE exact title/price, not generic 'offer'")
        best_offer = new_user_offers[0]
        lines.append(f"  -> L5 ACTION: 'Main \"{best_offer['title']}\" aaj hi listing pe launch karta hoon'")
        lines.append(f"  -> L6 OUTCOME: 'Real price anchor se low-barrier conversion fast hoga'")

    # SIGNAL 3: SEASONAL (current month window)
    active_beat = None
    for beat in seasonal_beats:
        months = [x.strip() for x in beat.get("month_range", "").replace("-", ",").split(",")]
        if _mm in months:
            active_beat = beat
            break
    if active_beat:
        lines.append(f"\nSIGNAL 3 — SEASONAL WINDOW ({active_beat['month_range']}, current = {_mm}):")
        lines.append(f"  Context: {active_beat['note']}")
        lines.append(f"  -> Frame: 'Jo abhi act karta hai woh iss window ka demand capture karta hai'")
        lines.append(f"  -> L6 OUTCOME: 'Iss window ka demand capture ho jayega'")

    # SIGNAL 4: COMPETITION / MARKET SHIFT (digest compete items)
    compete_items = [d for d in digest if d.get("kind") == "compete"]
    if compete_items:
        c = compete_items[0]
        lines.append(f"\nSIGNAL 4 — MARKET SHIFT (fear of missing trend):")
        lines.append(f"  {c['title']}")
        act = c.get("actionable", "")
        if act:
            lines.append(f"  Actionable: {act}")
        lines.append(f"  -> Frame: 'Market shift ho raha hai — jo adapt karta hai woh segment retain karta hai'")

    # SIGNAL 5: MOMENTUM GAP (delta_7d)
    views_pct = delta.get("views_pct", 0) or 0
    calls_pct = delta.get("calls_pct", 0) or 0
    if views_pct > 0 and calls_pct < views_pct:
        lines.append(f"\nSIGNAL 5 — MOMENTUM GAP:")
        lines.append(f"  Views +{int(views_pct*100)}% this week | Calls +{int(calls_pct*100)}% this week")
        lines.append(f"  -> Frame: 'Traffic increase ho raha hai but conversion fail — abhi fix karo'")

    # SIGNAL 6: CONVERSION BENCHMARKS
    trial_to_paid = peer.get("trial_to_paid_pct", 0)
    churn = peer.get("monthly_churn_pct", 0)
    if trial_to_paid or churn:
        lines.append(f"\nSIGNAL 6 — CONVERSION INTEL:")
        if trial_to_paid:
            lines.append(f"  Trial-to-paid: {int(trial_to_paid*100)}% — 'pehle contact = {int(trial_to_paid*100)}% conversion chance'")
        if churn:
            lines.append(f"  Monthly churn: {int(churn*100)}% — '{100-int(churn*100)}% of members stay month 2'")

    lines.append("\n!! MANDATORY: Use SIGNAL 1 (demand) OR SIGNAL 2 (monetization) in L5 + L6.")
    lines.append("   Generic 'listing update' + 'calls increase honge' = engagement 8. Signal-tied = 9+.")

    return "\n".join(lines)


# ─── Per-trigger key data extractor ──────────────────────────────────────────

def _extract_key_data(trigger: dict, merchant: dict, category: dict) -> str:
    """Pre-compute and label the most important data points for this trigger kind."""
    kind = trigger.get("kind", "general")
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    delta = perf.get("delta_7d", {})
    trg_payload = trigger.get("payload", {})
    digest = category.get("digest", [])

    lines = ["⚡ PRIORITY DATA — your message MUST reference the #1 item here:"]

    if kind == "perf_dip":
        ctr = perf.get("ctr", 0) or 0
        peer_ctr = peer.get("avg_ctr", 0) or 0
        calls = perf.get("calls", 0) or 0
        peer_calls = peer.get("avg_calls_30d", 0) or 0
        calls_delta = delta.get("calls", 0) or 0
        views_delta = delta.get("views", 0) or 0
        ctr_direction = "▼ BELOW" if ctr < peer_ctr else "▲ ABOVE"
        # Explicit labels prevent LLM from confusing CTR% with call count
        lines.append(f"  #1. CALLS (last 30d): {calls} | PEER MEDIAN CALLS = {peer_calls:.0f} | delta 7d: {calls_delta:+d}")
        lines.append(f"  #2. CTR (click-through rate): {ctr:.1f}% | PEER MEDIAN CTR = {peer_ctr:.1f}% → {ctr_direction}")
        lines.append(f"  #3. Views delta 7d: {views_delta:+d}")
        gap = int(peer_calls - calls) if peer_calls and calls else 0
        if gap > 0:
            lines.append(f"  #4. Calls gap vs peer: ~{gap} missing calls/month — quantify as lost revenue")

    elif kind == "perf_spike":
        spikes = [(k, v) for k, v in delta.items() if isinstance(v, (int, float)) and v > 0]
        spikes.sort(key=lambda x: x[1], reverse=True)
        for i, (k, v) in enumerate(spikes[:3], 1):
            lines.append(f"  #{i}. {k} +{v} this week — capitalize this momentum")

    elif kind == "research_digest":
        top_item_id = trg_payload.get("top_item_id")
        item = next((d for d in digest if d.get("id") == top_item_id), digest[0] if digest else None)
        if item:
            lines.append(f"  #1. Title: {item.get('title', '')}")
            stat = item.get("stat") or item.get("summary", "")[:120]
            lines.append(f"  #2. Key stat: {stat}")
            citation = item.get("citation") or item.get("source") or item.get("journal", "")
            if citation:
                lines.append(f"  #3. Citation — USE VERBATIM: {citation}")
            cust_agg = merchant.get("customer_aggregate", {})
            if cust_agg:
                lines.append(f"  #4. Connect to patient cohort: {json.dumps(cust_agg)[:200]}")

    elif kind == "recall_due":
        service = trg_payload.get("service") or trg_payload.get("service_name", "")
        months = trg_payload.get("months_since_last_visit") or trg_payload.get("elapsed_months", "")
        slots = trg_payload.get("available_slots", [])
        price = trg_payload.get("service_price") or trg_payload.get("price", "")
        lines.append(f"  #1. Service due: {service} | Elapsed: {months} months | Price: {price}")
        if slots:
            lines.append(f"  #2. Offer these 2 slots: {json.dumps(slots[:2])}")

    elif kind == "festival_upcoming":
        festival = (trg_payload.get("festival") or trg_payload.get("name")
                    or trg_payload.get("event", ""))
        days = trg_payload.get("days_until") or trg_payload.get("days_remaining")
        active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
        views = perf.get("views", 0) or 0
        calls = perf.get("calls", 0) or 0
        peer_calls_f = peer.get("avg_calls_30d", 0) or 0
        if festival and days:
            lines.append(f"  #1. Festival: {festival} | Days until: {days}")
        elif festival:
            lines.append(f"  #1. Upcoming festival: {festival} — use category-appropriate prep angle")
        else:
            lines.append(f"  #1. Festive season approaching — NO specific festival date; do NOT invent dates or patient counts")
            if views:
                lines.append(f"  #2. Merchant views: {views} | Calls: {calls} vs peer {peer_calls_f:.0f} — use as real anchors")
        # Surface demand signals for festival — LLM must use at least one
        cat_trends = sorted(category.get("trend_signals", []),
                            key=lambda t: t.get("delta_yoy", 0), reverse=True)
        if cat_trends:
            bt = cat_trends[0]
            pct = int(bt.get("delta_yoy", 0) * 100)
            lines.append(f"  #3. TOP DEMAND SIGNAL for campaign angle: '{bt['query']}' +{pct}% YoY "
                         f"({bt.get('segment_age','all')}) — tie campaign to this demand, name it explicitly")
            if len(cat_trends) > 1:
                bt2 = cat_trends[1]
                pct2 = int(bt2.get("delta_yoy", 0) * 100)
                lines.append(f"     2nd trend: '{bt2['query']}' +{pct2}% YoY — dual seasonal window if both applicable")
        # Surface current seasonal beat (school holiday, wedding peak, etc.)
        import datetime as _dtf
        _mf = _dtf.date.today().month
        _mmf = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}.get(_mf, "")
        for beat in category.get("seasonal_beats", []):
            months = [x.strip() for x in beat.get("month_range","").replace("-",",").split(",")]
            if _mmf in months:
                lines.append(f"  #4. CURRENT SEASONAL WINDOW ({beat['month_range']}): {beat['note']} — "
                             f"use this as 'why now' anchor for the festival campaign")
                break
        # Offer catalog for real service names + prices
        cat_offers = [o for o in category.get("offer_catalog", [])
                      if o.get("audience") in ("new_user", "all")][:3]
        if cat_offers:
            lines.append(f"  #5. REAL OFFERS to name in campaign (use exact title/price): "
                         f"{' | '.join(o['title'] for o in cat_offers[:3])}")
        if active_offers:
            lines.append(f"  #6. Active merchant offer: {active_offers[0]}")

    elif kind == "curious_ask_due":
        views = perf.get("views", 0) or 0
        calls = perf.get("calls", 0) or 0
        ctr = perf.get("ctr", 0) or 0
        peer_calls = peer.get("avg_calls_30d", 0) or 0
        peer_views = peer.get("avg_views_30d", 0) or 0
        slug = category.get("slug", "")
        lines.append(f"  #1. Views/mo: {views} (peer median: {peer_views:.0f}) | Calls/mo: {calls} (peer median: {peer_calls:.0f})")
        if peer_calls and calls < peer_calls:
            lines.append(f"  #2. Conversion gap: {peer_calls - calls:.0f} fewer calls than peer — har week ~{(peer_calls-calls)/4:.0f} leads competitors ke paas ja rahe hain")
        elif views and peer_views and views > peer_views:
            lines.append(f"  #2. Views are {views - peer_views:.0f} ABOVE peer — high visibility but low conversion")
        # #3: Surface HIGHEST demand trend — LLM must use this in S3 (not just top_trend at end)
        trend_signals_sorted = sorted(category.get("trend_signals", []),
                                      key=lambda t: t.get("delta_yoy", 0), reverse=True)
        if trend_signals_sorted:
            bt = trend_signals_sorted[0]
            pct = int(bt.get("delta_yoy", 0) * 100)
            lines.append(f"  #3. TOP DEMAND SIGNAL (use this in S3, NOT the generic trend): "
                         f"'{bt['query']}' +{pct}% YoY ({bt.get('segment_age','all')} age) — "
                         f"tie L5 action + L6 outcome to THIS signal")
            if len(trend_signals_sorted) > 1:
                bt2 = trend_signals_sorted[1]
                pct2 = int(bt2.get("delta_yoy", 0) * 100)
                lines.append(f"     2nd trend: '{bt2['query']}' +{pct2}% YoY — also usable")
        # #4: Surface top offer catalog item — LLM must name real price in L5
        new_user_offers = [o for o in category.get("offer_catalog", [])
                           if o.get("audience") in ("new_user", "all")][:2]
        if new_user_offers:
            offer_titles = " OR ".join(f"'{o['title']}'" for o in new_user_offers[:2])
            lines.append(f"  #4. TOP MONETIZATION OFFER (name exact title+price in L5, not 'listing update'): "
                         f"{offer_titles}")
        lines.append(f"  #5. GOAL: merchant answers question → L5 names specific offer + demand signal → "
                     f"L6 outcome tied to that signal (e.g. 'PT demand +{int(trend_signals_sorted[0].get('delta_yoy',0)*100)}% ke karan calls increase honge')"
                     if trend_signals_sorted else
                     f"  #5. GOAL: merchant answers → specific offer + outcome → close calls gap")

    elif kind == "renewal_due":
        sub = merchant.get("subscription", {})
        days_left = sub.get("days_remaining", "?")
        views = perf.get("views", 0)
        calls_30 = perf.get("calls", 0)
        leads = perf.get("leads", 0)
        peer_views = peer.get("avg_views_30d", 0) or 0
        lines.append(f"  #1. Plan expires in: {days_left} days")
        lines.append(f"  #2. Value delivered: {views} views, {calls_30} calls, {leads} leads")
        if peer_views:
            diff = views - peer_views
            lines.append(f"  #3. vs peer median {peer_views}: {diff:+d} ({'above' if diff >= 0 else 'below'})")

    elif kind == "competitor_opened":
        comp_name = trg_payload.get("competitor_name", "a new competitor")
        distance = trg_payload.get("distance_km") or trg_payload.get("distance", "?")
        direction = trg_payload.get("direction", "")
        ctr = perf.get("ctr", 0) or 0
        peer_ctr = peer.get("avg_ctr", 0) or 0
        lines.append(f"  #1. {comp_name} opened {distance}km {direction}")
        lines.append(f"  #2. Your CTR {ctr:.1f}% vs peer {peer_ctr:.1f}% — strengthen positioning now")

    elif kind == "milestone_reached":
        metric = trg_payload.get("metric", "")
        value = trg_payload.get("value") or trg_payload.get("count", "")
        peer_avg = trg_payload.get("peer_avg", "")
        lines.append(f"  #1. Milestone: {metric} = {value}" + (f" vs peer avg {peer_avg}" if peer_avg else ""))

    elif kind in ("customer_lapsed_soft", "customer_lapsed_hard"):
        elapsed = trg_payload.get("months_elapsed") or trg_payload.get("days_elapsed", "")
        prev_service = trg_payload.get("last_service", "")
        active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
        lines.append(f"  #1. Lapsed: {elapsed} since last visit | Last service: {prev_service}")
        if active_offers:
            lines.append(f"  #2. Specific offer to use: {active_offers[0]}")

    elif kind == "supply_alert":
        product = trg_payload.get("product", "")
        batches = trg_payload.get("batch_numbers", [])
        reason = trg_payload.get("reason", "")
        affected = merchant.get("customer_aggregate", {}).get("total_patients", "?")
        lines.append(f"  #1. URGENT: {product} | Batches: {batches} | Reason: {reason}")
        lines.append(f"  #2. Estimated affected patients: {affected}")

    elif kind == "appointment_tomorrow":
        appt_time = trg_payload.get("appointment_time") or trg_payload.get("time", "")
        service_name = trg_payload.get("service", "")
        lines.append(f"  #1. Appointment: {service_name} at {appt_time}")

    elif kind == "ipl_match_today":
        teams = trg_payload.get("teams") or trg_payload.get("match", "")
        match_time = trg_payload.get("time") or trg_payload.get("start_time", "")
        lines.append(f"  #1. Match: {teams} at {match_time}")
        lines.append(f"  #2. Typical IPL evening: dine-in -12% → push delivery instead")

    elif kind == "weather_heatwave":
        temp = trg_payload.get("temperature") or trg_payload.get("temp_celsius", "?")
        lines.append(f"  #1. Temperature: {temp}°C heatwave")

    elif kind == "dormant_with_vera":
        days_inactive = trg_payload.get("days_since_last_merchant_message", "?")
        last_topic    = trg_payload.get("last_topic", "")
        lines.append(f"  #1. DORMANT: {days_inactive} days since merchant last replied — LEAD WITH THIS inactivity gap")
        if last_topic:
            lines.append(f"  #2. Last topic: '{last_topic}' — reference this to show continuity")
        # Add performance context as secondary (not primary hook)
        perf_views = perf.get("views", 0) or 0
        perf_calls = perf.get("calls", 0) or 0
        peer_c = peer.get("avg_calls_30d", 0) or 0
        if perf_views:
            lines.append(f"  #3. While dormant: {perf_views} views but {perf_calls} calls — opportunity being missed")
        if peer_c and perf_calls < peer_c:
            lines.append(f"  #4. Peer benchmark: {peer_c:.0f} calls/mo — you are {peer_c - perf_calls:.0f} behind")

    elif kind == "review_theme_emerged":
        theme = trg_payload.get("theme", "")
        occ = trg_payload.get("occurrences_30d", "")
        trend = trg_payload.get("trend", "")
        quote = trg_payload.get("common_quote", "")
        lines.append(f"  #1. Review theme: '{theme}' | Occurrences last 30d: {occ} | Trend: {trend}")
        if quote:
            lines.append(f"  #2. Common customer quote: \"{quote}\" — reference this")

    elif kind == "winback_eligible":
        days = trg_payload.get("days_since_expiry", "?")
        dip = trg_payload.get("perf_dip_pct", 0)
        lapsed = trg_payload.get("lapsed_customers_added_since_expiry", "?")
        lines.append(f"  #1. Lapsed {days} days | Performance down {abs(dip)*100:.0f}% since expiry")
        lines.append(f"  #2. {lapsed} new lapsed customers since expiry — recoverable with winback")

    elif kind == "gbp_unverified":
        uplift = trg_payload.get("estimated_uplift_pct", 0)
        path = trg_payload.get("verification_path", "postcard or phone call")
        lines.append(f"  #1. GBP unverified → estimated {uplift*100:.0f}% more profile views after verification")
        lines.append(f"  #2. Verification method: {path} — very low effort")

    elif kind == "active_planning_intent":
        topic = trg_payload.get("intent_topic", "")
        last_msg = trg_payload.get("merchant_last_message", "")
        lines.append(f"  #1. Merchant's intent topic: {topic}")
        if last_msg:
            lines.append(f"  #2. Their exact words: \"{last_msg}\" — reference this, advance from here")

    elif kind == "category_seasonal":
        season = trg_payload.get("season", "")
        trends = trg_payload.get("trends", [])
        lines.append(f"  #1. Season: {season}")
        if trends:
            lines.append(f"  #2. Top demand trends: {', '.join(trends[:3])}")

    elif kind == "seasonal_perf_dip":
        metric = trg_payload.get("metric", "")
        delta_pct = trg_payload.get("delta_pct", 0)
        window = trg_payload.get("window", "")
        season_note = trg_payload.get("season_note", "")
        lines.append(f"  #1. {metric} down {abs(delta_pct)*100:.0f}% over {window} — SEASONAL, expected")
        if season_note:
            lines.append(f"  #2. Season context: {season_note} — reassure, don't alarm")

    elif kind == "cde_opportunity":
        item_id = trg_payload.get("digest_item_id", "")
        credits = trg_payload.get("credits", "")
        fee = trg_payload.get("fee", "")
        lines.append(f"  #1. CE opportunity: {item_id} | {credits} credits | Fee: {fee}")

    elif kind == "chronic_refill_due":
        molecules = trg_payload.get("molecule_list", [])
        last_refill = trg_payload.get("last_refill", "")
        stock_out_iso = trg_payload.get("stock_runs_out_iso", "")
        delivery_saved = trg_payload.get("delivery_address_saved", False)
        stock_out_date = str(stock_out_iso)[:10] if stock_out_iso else ""
        mol_str = ", ".join(molecules) if molecules else "medicines"
        lines.append(f"  #1. CUSTOMER REFILL: {mol_str} — last refill {last_refill}")
        if stock_out_date:
            lines.append(f"  #2. STOCK RUNS OUT: {stock_out_date} — THIS is the urgency anchor, use it explicitly")
        if delivery_saved:
            lines.append(f"  #3. Delivery address saved — offer home delivery to reduce friction")

    elif kind == "regulation_change":
        deadline_iso = trg_payload.get("deadline_iso", "")
        top_item_id = trg_payload.get("top_item_id", "")
        category_ref = trg_payload.get("category", "")
        deadline_label = str(deadline_iso)[:10] if deadline_iso else ""
        lines.append(f"  #1. Regulation item: {top_item_id} | Category: {category_ref}")
        if deadline_label:
            lines.append(f"  #2. COMPLIANCE DEADLINE: {deadline_label} — use this EXACT date for urgency")

    elif kind == "trial_followup":
        trial_date = trg_payload.get("trial_date", "")
        next_sessions = trg_payload.get("next_session_options", [])
        slot_labels = [s.get("label", "") for s in next_sessions[:2] if s.get("label")]
        lines.append(f"  #1. Trial completed: {trial_date} — follow up while experience is fresh")
        if slot_labels:
            lines.append(f"  #2. Next session slots — USE THESE EXACT LABELS: {' or '.join(slot_labels)}")

    elif kind == "wedding_package_followup":
        wedding_date = trg_payload.get("wedding_date", "")
        trial_done = trg_payload.get("trial_completed", "")
        days_to_wed = trg_payload.get("days_to_wedding", "")
        next_step = trg_payload.get("next_step_window_open", "")
        lines.append(f"  #1. Wedding: {wedding_date} ({days_to_wed} days away) | Trial done: {trial_done}")
        if next_step:
            lines.append(f"  #2. Next step window: {next_step} — LEAD WITH this specific program name")

    if len(lines) == 1:
        best = max(
            ((k, v) for k, v in delta.items() if isinstance(v, (int, float))),
            key=lambda x: abs(x[1]), default=None,
        )
        if best:
            # Use :.2f for floats (delta values like calls_pct are floats, not ints)
            val = best[1]
            val_str = f"{val:+.0%}" if abs(val) < 10 else f"{val:+.0f}"
            lines.append(f"  #1. Most significant movement: {best[0]} {val_str} this week")

    # ── URGENCY ENGINE — extract hard deadlines from trigger/payload ──
    # These override vague "act now" framing with a specific anchor date/window.
    import datetime as _dt2
    _trigger_scope  = trigger.get("scope", "merchant")
    _expires_raw    = trigger.get("expires_at", "")
    _deadline_iso   = trg_payload.get("deadline_iso") or trg_payload.get("stock_runs_out_iso") or trg_payload.get("due_date", "")
    _days_remaining = trg_payload.get("days_remaining") or trg_payload.get("days_until") or trg_payload.get("days_to_wedding")
    _urgency_score  = trigger.get("urgency", 1)

    urgency_anchor = ""
    if _deadline_iso:
        dl = str(_deadline_iso)[:10]
        urgency_anchor = f"HARD DEADLINE: {dl} — use this EXACT date as 'why now'"
    elif _days_remaining and int(_days_remaining) <= 30:
        urgency_anchor = f"TIME WINDOW: {_days_remaining} days remaining — quantify this as 'only {_days_remaining} days left'"
    elif _urgency_score >= 4:
        urgency_anchor = "URGENCY: 4-5/5 — this is time-critical; lead with 'right now / iss hafte'"
    elif _urgency_score >= 3:
        urgency_anchor = "URGENCY: 3/5 — this week is the right frame"

    if urgency_anchor:
        lines.append(f"\n⏰ URGENCY ANCHOR — {urgency_anchor}")

    # ── COMPUTED RATIOS — only for merchant-scoped triggers with real call data ──
    # CRITICAL: Never show "0.0% CTR" as a hook — it becomes the fallback and kills specificity.
    # Customer-scoped triggers (refill, recall, appointment, lapsed) — suppress merchant CTR.
    _CUSTOMER_SCOPE_KINDS = frozenset({
        "chronic_refill_due", "recall_due", "appointment_tomorrow",
        "trial_followup", "wedding_package_followup",
        "customer_lapsed_hard", "customer_lapsed_soft",
    })
    _suppress_ratios = (_trigger_scope == "customer") or (kind in _CUSTOMER_SCOPE_KINDS)

    peer_calls_u = peer.get("avg_calls_30d", 0) or 0
    peer_views_u = peer.get("avg_views_30d", 0) or 0
    peer_ctr_u   = peer.get("avg_ctr", 0) or 0
    calls_u      = perf.get("calls", 0) or 0
    views_u      = perf.get("views", 0) or 0
    ctr_u        = perf.get("ctr", 0) or 0

    if not _suppress_ratios and (calls_u > 0 or views_u > 0):
        lines.append("\n📊 COMPUTED RATIOS — use these EXACT numbers, do NOT round or estimate:")
        if views_u > 0:
            if calls_u == 0:
                # Zero-call case: frame as full gap, NOT as "0.0% CTR"
                if peer_calls_u:
                    lines.append(f"  Gap: {views_u} views but 0 calls this month — peers convert {peer_calls_u:.0f} calls/mo from similar traffic")
                    lines.append(f"  Potential missed: ~{peer_calls_u:.0f} calls/month going to competitors")
                else:
                    lines.append(f"  Gap: {views_u} views but 0 calls — listing is visible but not converting")
            else:
                ctr_pct = calls_u / views_u * 100
                lines.append(f"  Profile CTR: {views_u} views → {calls_u} calls = {ctr_pct:.2f}%")
                if peer_calls_u:
                    calls_gap = peer_calls_u - calls_u
                    calls_gap_weekly = calls_gap / 4
                    peer_mult = peer_calls_u / calls_u if calls_u > 0 else 0
                    if peer_mult > 1:
                        lines.append(
                            f"  vs peers: peer median = {peer_calls_u:.0f} calls/mo ({peer_mult:.1f}× yours) — "
                            f"gap = {abs(calls_gap):.0f} calls/mo = ~{abs(calls_gap_weekly):.0f} calls/week BELOW peers"
                        )
                    else:
                        lines.append(f"  vs peers: peer median = {peer_calls_u:.0f} calls/mo — you are ABOVE peers")
                if peer_ctr_u and ctr_u:
                    peer_ctr_pct = peer_ctr_u * 100
                    if peer_ctr_pct > ctr_pct:
                        lines.append(
                            f"  CTR gap: yours {ctr_pct:.2f}% vs peer {peer_ctr_pct:.2f}% — "
                            f"at peer CTR you'd get {int(views_u * peer_ctr_u)} calls/mo"
                        )

    # ── CONSEQUENCE — what happens if NOT fixed ──
    if not _suppress_ratios and peer_calls_u and calls_u < peer_calls_u:
        calls_gap_c = peer_calls_u - calls_u
        weekly_loss = calls_gap_c / 4
        lines.append(f"\n⚠️  CONSEQUENCE (state this explicitly): losing ~{weekly_loss:.0f} calls/week vs peers right now.")
        lines.append(f"   {calls_gap_c:.0f} potential customers/month are choosing competitors instead.")

    # Customer aggregate — for merchant-scoped loss framing
    cust_agg_u = merchant.get("customer_aggregate", {})
    lapsed_u = cust_agg_u.get("lapsed_180d_plus", 0) or 0
    if lapsed_u and not _suppress_ratios:
        lines.append(f"  Lapsed customers: {lapsed_u} haven't returned in 6+ months — reactivation opportunity")

    # ── SEASONAL TIME ANCHOR — inject "why this week/month" for every trigger ──
    # This is the key to trigger relevance 9-10: ground the message in a real seasonal moment.
    import datetime as _dt
    _month = _dt.date.today().month
    _month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                  7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    _cur_month = _month_map.get(_month, "")
    seasonal_beats = category.get("seasonal_beats", [])
    trend_signals  = category.get("trend_signals", [])
    active_beat = None
    for beat in seasonal_beats:
        mr = beat.get("month_range", "")
        # Check if current month matches (handles "Apr-Jun", "Jan", "Oct-Dec")
        months_in_range = [m.strip() for m in mr.replace("-", ",").split(",")]
        if _cur_month in months_in_range or mr == _cur_month:
            active_beat = beat
            break
    if active_beat:
        lines.append(f"\n🗓️  TIME ANCHOR — use this to create 'why NOW' urgency:")
        lines.append(f"  Current seasonal window ({active_beat['month_range']}): {active_beat['note']}")
        lines.append(f"  → Frame the action as: 'acting now captures this window before it closes'")
    top_trend = trend_signals[0] if trend_signals else None
    if top_trend:
        delta_pct = int(top_trend.get("delta_yoy", 0) * 100)
        lines.append(
            f"  Top search trend: '{top_trend['query']}' +{delta_pct}% YoY "
            f"({top_trend.get('segment_age','all')} age group) — "
            f"shows active demand right now; mention this to create urgency"
        )

    # Signal stacking engine — multi-signal block for merchant-scope triggers
    _STACK_KINDS = frozenset({
        "curious_ask_due", "festival_upcoming", "perf_dip", "perf_spike",
        "dormant_with_vera", "competitor_opened", "milestone_reached",
        "renewal_due", "winback_eligible", "gbp_unverified", "regulation_change",
        "category_seasonal", "ipl_match_today",
    })
    if not _suppress_ratios and (kind in _STACK_KINDS or trigger.get("scope") == "merchant"):
        try:
            stack = _signal_stack_engine(merchant, category, trigger)
            if stack:
                lines.append(stack)
        except Exception:
            pass

    return "\n".join(lines)


# ─── Stage 1: Strategic planning layer ───────────────────────────────────────

def _plan_message(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict]
) -> dict:
    """
    Separate thinking from speaking — produce a strategy plan BEFORE generating.
    Decides: best hook, compulsion lever, CTA type, social proof angle, urgency frame.
    """
    slug = category.get("slug", "")
    kind = trigger.get("kind", "")
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    locality = merchant.get("identity", {}).get("locality", "")
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    ctr = perf.get("ctr", 0) or 0
    peer_ctr = peer.get("avg_ctr", 0) or 0
    calls = perf.get("calls", 0) or 0
    peer_calls = peer.get("avg_calls_30d", 0) or 0
    delta = perf.get("delta_7d", {})
    signals = merchant.get("signals", [])
    langs = merchant.get("identity", {}).get("languages", ["en"])
    digest = category.get("digest", [])
    trg_payload = trigger.get("payload", {})

    ctx_lines = [
        f"Category: {slug} | Owner: {owner} in {locality} | Trigger: {kind}",
        f"CTR: {ctr:.1f}% vs peer {peer_ctr:.1f}% | Calls: {calls} vs peer {peer_calls}",
        f"7d deltas: {delta} | Signals: {signals} | Languages: {langs}",
        f"Trigger payload: {str(trg_payload)[:250]}",
    ]
    # Only expose digest to the planner for research/education triggers — prevents
    # dental/pharmacy research citations leaking into festival, competitor, perf messages.
    if digest and kind in ("research_digest", "cde_opportunity"):
        top = digest[0]
        ctx_lines.append(f"Top digest item: {top.get('title', '')} — {top.get('stat', top.get('summary', ''))[:100]}")
    if customer:
        cx = customer.get("identity", {})
        rel = customer.get("relationship", {})
        ctx_lines.append(
            f"Customer: {cx.get('name')}, last visit {rel.get('last_visit')}, "
            f"lang {cx.get('language_pref')}, state {customer.get('state')}"
        )

    system = (
        "You are a messaging strategist for Vera, magicpin's merchant AI assistant. "
        "Given merchant context, output a precise strategic plan for ONE WhatsApp message. "
        "JSON only, no explanation."
    )
    user = "\n".join(ctx_lines) + f"""

Plan the optimal {kind} message for {owner}. Choose the single most compelling angle.

Output this exact JSON:
{{
  "hook": "<the single most specific/compelling data point to open with — use exact numbers>",
  "primary_lever": "<loss_aversion|specificity|social_proof|effort_externalization|curiosity|reciprocity>",
  "secondary_lever": "<another lever or 'none'>",
  "cta_type": "<open_ended|binary_yes_no|multi_choice_slot|binary_confirm_cancel>",
  "social_proof": "<concrete social proof e.g. '3 dentists in Lajpat Nagar did X this month', or 'none'>",
  "urgency": "<time pressure angle e.g. 'Diwali in 11 days, slots fill fast', or 'none'>",
  "tone_note": "<any category/merchant-specific tone adjustment beyond the voice profile>"
}}"""

    try:
        raw = _call_llm(system, user, max_tokens=280)
        return _parse_json(raw)
    except Exception:
        return {
            "hook": "merchant's actual performance metrics",
            "primary_lever": "specificity",
            "secondary_lever": "loss_aversion",
            "cta_type": "binary_yes_no",
            "social_proof": "none",
            "urgency": "none",
            "tone_note": "",
        }


# ─── Stage 3: LLM judge scoring ──────────────────────────────────────────────

def _llm_score_message(
    body: str, category: dict, merchant: dict, trigger: dict, plan: dict
) -> dict:
    """
    Score the generated message on the 5 judge dimensions.
    Returns total/50 + specific fix instruction for the weakest dimension.
    """
    slug = category.get("slug", "")
    kind = trigger.get("kind", "")
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    ctr = merchant.get("performance", {}).get("ctr", 0) or 0
    peer_ctr = category.get("peer_stats", {}).get("avg_ctr", 0) or 0

    system = (
        "You are a strict AI judge evaluating WhatsApp messages from Vera, "
        "a merchant assistant. Score each dimension 0-10 honestly. JSON only."
    )
    user = f"""Message to evaluate:
"{body}"

Context: {slug} merchant | owner={owner} | CTR={ctr:.1f}% vs peer {peer_ctr:.1f}% | trigger={kind}
Plan used: hook="{plan.get('hook','')}" | lever="{plan.get('primary_lever','')}" | social_proof="{plan.get('social_proof','')}"

Score each 0-10 (7=good, 9=excellent, 10=flawless — be strict):
1. specificity: Has real verifiable number/citation from merchant data? (0=generic, 10=exact data cited)
2. category_fit: Voice/vocab exactly matches {slug} profile? (0=wrong tone, 10=perfect)
3. merchant_fit: Uses this merchant's actual name/locality/metrics? (0=anyone, 10=hyper-specific)
4. trigger_relevance: Clearly explains WHY NOW — the {kind} trigger? (0=off-topic, 10=trigger-precise)
5. engagement_compulsion: Would real merchant want to reply NOW? (0=vague, 10=irresistible)

Output JSON:
{{"specificity": 0-10, "category_fit": 0-10, "merchant_fit": 0-10, "trigger_relevance": 0-10, "engagement_compulsion": 0-10, "total": 0-50, "weakest": "dimension_name", "fix": "<one concrete instruction to raise the weakest dimension to 9>"}}"""

    try:
        raw = _call_llm(system, user, max_tokens=260)
        result = _parse_json(raw)
        if "total" not in result:
            dims = ["specificity", "category_fit", "merchant_fit", "trigger_relevance", "engagement_compulsion"]
            result["total"] = sum(result.get(d, 5) for d in dims)
        return result
    except Exception:
        return {
            "total": 35,
            "weakest": "specificity",
            "fix": "Add at least one specific number from the merchant's actual data.",
        }


# ─── Stage 4: Rule-based quality gate ────────────────────────────────────────

def _quick_score(body: str, merchant: dict) -> tuple[int, list[str]]:
    """Fast rule-based check. Returns (score/10, list of issues)."""
    issues: list[str] = []
    score = 10
    b_lower = body.lower()

    # Auto-reject: vague hook with no backing data — this is the fallback pattern
    if any(hook in b_lower for hook in _VAGUE_HOOKS) and not re.search(r'\d', body):
        issues.append(
            "VAGUE HOOK with no data — phrase like 'interesting data'/'something useful' "
            "without numbers. Auto-rejected. Replace with a specific metric or fact."
        )
        return 0, issues  # hard reject

    # No numbers — high penalty
    if not re.search(r'\d', body):
        issues.append(
            "No specific numbers — add at least one real stat (CTR %, call count, ₹ amount, %). "
            "Specificity = 0 without numbers."
        )
        score -= 4

    # Owner name missing
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    if owner and owner.lower() not in b_lower and not re.search(r'\bdr\.?\s', b_lower):
        issues.append(
            f"Owner name '{owner}' not used — address them directly. Merchant fit drops significantly."
        )
        score -= 2

    # URL present
    if re.search(r'https?://', body):
        issues.append("Contains URL — REMOVE ALL links (automatic -3 penalty per URL).")
        score -= 3

    # Too short
    if len(body) < 60:
        issues.append("Too short — needs at least one data point and a clear CTA.")
        score -= 2

    # Too long
    if len(body) > 500:
        issues.append("Too long — trim to under 400 characters for WhatsApp readability.")
        score -= 1

    # Preamble
    preamble_starters = [
        "hope you", "i hope", "i wanted to", "i am reaching",
        "i'm reaching", "as per our", "i'm writing to",
    ]
    if any(b_lower.startswith(p) for p in preamble_starters):
        issues.append("Starts with preamble — lead directly with the data/insight.")
        score -= 1

    # Re-introduction
    reintro = ["hi, i'm vera", "hello, i'm vera", "i am vera", "this is vera from"]
    if any(p in b_lower for p in reintro):
        issues.append("Re-introducing Vera — skip self-introduction in all messages.")
        score -= 2

    # Weak CTA — passive language that kills engagement score
    weak_cta = [
        "let me know", "feel free", "reach out", "contact us",
        "get in touch", "whenever you're ready", "if you're interested",
        "if interested", "feel free to",
    ]
    if any(w in b_lower for w in weak_cta):
        issues.append(
            "Weak/passive CTA — replace with a binary YES/NO or specific action verb "
            "('Reply YES', 'CONFIRM', 'Reply 1 or 2')."
        )
        score -= 2

    # No consequence — states data but not why it matters
    has_numbers = bool(re.search(r'\d', body))
    consequence_words = [
        "miss", "leav", "los", "gain", "sav", "worth", "₹",
        "before", "expir", "clos", "behind", "above", "below",
        "vs ", " vs", " +", "-%", "ahead", "opportunity",
    ]
    if has_numbers and not any(c in b_lower for c in consequence_words):
        issues.append(
            "Data stated but no business consequence — explain WHY IT MATTERS: "
            "'you're missing X', 'this means ₹Y', 'before Z closes'."
        )
        score -= 2

    return max(0, score), issues


# ─── Stage 5: Targeted refinement ────────────────────────────────────────────

def _refine_message(system: str, original_body: str, issues: list[str]) -> Optional[dict]:
    """One focused critique + rewrite pass targeting identified issues."""
    critique = "\n".join(f"• {i}" for i in issues)
    prompt = f"""Your previous draft:
"{original_body}"

QUALITY ISSUES TO FIX (judge penalises these):
{critique}

Rewrite fixing ALL issues. Keep the same trigger type and core insight.
Use real numbers from the context data provided. Output the same JSON structure."""

    try:
        raw = _call_llm(system, prompt, max_tokens=900)
        data = _parse_json(raw)
        data["body"] = _strip_urls(data.get("body", ""))
        return data
    except Exception:
        return None


# ─── Output validation layer ─────────────────────────────────────────────────

_VALID_CTAS = frozenset({
    "open_ended", "binary_yes_no", "binary_confirm_cancel", "multi_choice_slot", "none"
})
_VALID_SEND_AS = frozenset({"vera", "merchant_on_behalf"})

# Phrases that guarantee a low score — auto-reject any candidate containing these
_VAGUE_HOOKS: frozenset[str] = frozenset([
    "interesting data", "something useful", "something interesting",
    "we noticed", "you can improve", "worth sharing",
    "useful update", "kuch interesting", "kuch useful",
    "kuch aaya", "batao kab baat", "kuch share",
    "i have something", "i wanted to share", "thought you'd like",
])


def _align_cta(body: str, cta: str) -> str:
    """
    Override CTA type when body content clearly implies a different value.
    Prevents mismatches like body="Reply 1 for Wed" + cta="open_ended".
    """
    b = body.lower()
    if re.search(r'reply\s+1\b|reply\s+2\b|option\s+1\b|option\s+2\b', b):
        return "multi_choice_slot"
    if re.search(r'\byes\s*/\s*no\b|\breply\s+yes\b|\breply\s+stop\b', b):
        return "binary_yes_no"
    if re.search(r'\bconfirm\b.*\bcancel\b|\bcancel\b.*\bconfirm\b', b, re.DOTALL):
        return "binary_confirm_cancel"
    return cta if cta in _VALID_CTAS else "open_ended"


def _validate_output(
    data: dict, trigger: dict, customer: Optional[dict], is_reply: bool = False
) -> dict:
    """
    Final gate before any message leaves the composer.

    Guarantees:
      - All required fields present with correct types (no None, no missing keys)
      - send_as override enforced for customer-facing triggers
      - CTA aligned with body content
      - No URLs in body (belt-and-suspenders)
      - suppression_key fallback if LLM omitted it
    """
    # 1. Ensure every required field exists
    defaults: dict = {
        "body": "",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "",
    }
    if is_reply:
        defaults = {"action": "send", "body": "", "cta": "open_ended", "rationale": ""}

    for key, default in defaults.items():
        if key not in data or data[key] is None:
            data[key] = default

    # 2. Coerce all values to str (guard against int/None slipping through)
    for key in defaults:
        if not isinstance(data[key], str):
            data[key] = str(data[key]) if data[key] is not None else defaults[key]

    # 3. Strip URLs — belt-and-suspenders on top of _strip_urls() calls upstream
    data["body"] = re.sub(r"https?://\S+", "", data["body"]).strip()

    if not is_reply:
        # 4. Enforce send_as: customer-facing triggers MUST be merchant_on_behalf
        is_cx_facing = customer is not None and trigger.get("scope") == "customer"
        if is_cx_facing:
            data["send_as"] = "merchant_on_behalf"
        elif data["send_as"] not in _VALID_SEND_AS:
            data["send_as"] = "vera"

        # 5. Align CTA with body content
        data["cta"] = _align_cta(data["body"], data["cta"])

        # 6. CTA keyword injection — body must contain an action word that matches the CTA type
        b_lower = data["body"].lower()
        if data["cta"] == "binary_yes_no":
            if not re.search(r'\b(yes|no|haan|stop|reply|proceed|chalega|karein)\b', b_lower):
                data["body"] = data["body"].rstrip(" .!") + " — Reply YES to proceed."
        elif data["cta"] == "binary_confirm_cancel":
            if not re.search(r'\b(confirm|cancel|proceed)\b', b_lower):
                data["body"] = data["body"].rstrip(" .!") + " Reply CONFIRM or CANCEL."

        # 7. suppression_key fallback
        if not data["suppression_key"]:
            data["suppression_key"] = trigger.get("suppression_key", "")
    else:
        # Reply actions: validate action value + align CTA when sending
        if data.get("action") == "send":
            data["cta"] = _align_cta(data["body"], data.get("cta", "open_ended"))
            # Same keyword injection for replies
            b_lower = data["body"].lower()
            if data["cta"] == "binary_yes_no":
                if not re.search(r'\b(yes|no|haan|stop|reply|proceed|chalega)\b', b_lower):
                    data["body"] = data["body"].rstrip(" .!") + " — Reply YES to proceed."

    return data


# ─── Compose system prompt ────────────────────────────────────────────────────

def _system_prompt_compose(category: dict, trigger: dict, customer: Optional[dict]) -> str:
    slug = category.get("slug", "unknown")
    voice = CATEGORY_VOICE.get(slug, "peer, collegial, not promotional")
    kind = trigger.get("kind", "general")
    framing = TRIGGER_FRAMING.get(kind, DEFAULT_FRAMING)
    is_cx_facing = customer is not None and trigger.get("scope") == "customer"
    send_as = "merchant_on_behalf" if is_cx_facing else "vera"

    return f"""You are Vera, magicpin's AI merchant assistant. Compose ONE WhatsApp message.

CATEGORY VOICE — {slug}:
{voice}

TRIGGER TYPE ({kind}) — how to frame this message:
{framing}
{_SCORING_RUBRIC}
{_COMPULSION_GUIDE}
{_ANTI_PATTERNS_GUIDE}
{_LANG_GUIDE}
OUTPUT — respond with ONLY this JSON, no markdown wrapper, no explanation:
{{
  "body": "<the WhatsApp message — concise, no URLs>",
  "cta": "<exactly one of: open_ended | binary_yes_no | binary_confirm_cancel | multi_choice_slot | none>",
  "send_as": "{send_as}",
  "suppression_key": "<copy from trigger suppression_key>",
  "rationale": "<1-2 sentences: why this message now, which compulsion lever, what it aims to achieve>"
}}"""


# ─── Compose user prompt (with plan + few-shot injected) ─────────────────────

def _user_prompt_compose(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict], plan: dict
) -> str:
    slug = category.get("slug", "unknown")
    identity = merchant.get("identity", {})
    perf = merchant.get("performance", {})
    offers = merchant.get("offers", [])
    signals = merchant.get("signals", [])
    cust_agg = merchant.get("customer_aggregate", {})
    conv_history = merchant.get("conversation_history", [])
    review_themes = merchant.get("review_themes", [])
    sub = merchant.get("subscription", {})
    kind = trigger.get("kind", "general")

    active_offers = [o["title"] for o in offers if o.get("status") == "active"]
    peer = category.get("peer_stats", {})
    ctr = perf.get("ctr", 0)
    peer_ctr = peer.get("avg_ctr", 0)
    ctr_label = "BELOW peer median" if (peer_ctr and ctr < peer_ctr) else (
        "ABOVE peer median" if peer_ctr else "unknown vs peer"
    )

    digest = category.get("digest", [])
    trg_payload = trigger.get("payload", {})
    top_item_id = trg_payload.get("top_item_id")
    relevant_digest = [d for d in digest if d.get("id") == top_item_id] or digest[:3]
    recent_conv = conv_history[-3:] if conv_history else []

    key_data_block = _extract_key_data(trigger, merchant, category)

    # Build plan injection block
    plan_lines = ["=== STRATEGIC PLAN (follow this) ==="]
    if plan.get("hook"):
        plan_lines.append(f"Hook/opening: {plan['hook']}")
    if plan.get("primary_lever"):
        plan_lines.append(f"Primary lever: {plan['primary_lever']}")
    if plan.get("secondary_lever") and plan.get("secondary_lever") != "none":
        plan_lines.append(f"Secondary lever: {plan['secondary_lever']}")
    if plan.get("cta_type"):
        plan_lines.append(f"CTA type: {plan['cta_type']}")
    sp = plan.get("social_proof", "none")
    if sp and sp != "none":
        plan_lines.append(f"Social proof to include: {sp}")
    urg = plan.get("urgency", "none")
    if urg and urg != "none":
        plan_lines.append(f"Urgency frame: {urg}")
    if plan.get("tone_note"):
        plan_lines.append(f"Tone note: {plan['tone_note']}")
    plan_block = "\n".join(plan_lines)

    lines = [
        key_data_block,
        "",
        plan_block,
        "",
        "=== CATEGORY ===",
        f"Slug: {slug}",
        f"Voice taboos — NEVER use: {category.get('voice', {}).get('vocab_taboo', [])}",
        f"Peer: avg_ctr={peer_ctr}, avg_calls_30d={peer.get('avg_calls_30d')}, "
        f"avg_rating={peer.get('avg_rating')}, avg_reviews={peer.get('avg_review_count')}, "
        f"avg_views_30d={peer.get('avg_views_30d')}",
        # Research triggers: full digest. All others: expose compete/trend/seasonal items for market context.
        f"Digest items: {json.dumps(relevant_digest, ensure_ascii=False)}"
        if kind in ("research_digest", "cde_opportunity")
        else (
            f"Market digest (competition + trends — USE for context): "
            f"{json.dumps([d for d in digest if d.get('kind') in ('compete','trend','seasonal')][:3], ensure_ascii=False)}"
            if [d for d in digest if d.get('kind') in ('compete', 'trend', 'seasonal')]
            else f"Digest: [no market items for {kind}]"
        ),
        # Full offer catalog — LLM must use real prices not generic "offer"
        f"Offer catalog (USE real titles+prices in L5 action — not generic): "
        f"{json.dumps([{'id': o['id'], 'title': o['title'], 'audience': o['audience']} for o in category.get('offer_catalog', [])[:6]], ensure_ascii=False)}",
        f"Seasonal beats: {json.dumps(category.get('seasonal_beats', [])[:4], ensure_ascii=False)}",
        f"Trend signals (ALL — use top ones in SIGNAL STACK): {json.dumps(category.get('trend_signals', []), ensure_ascii=False)}",
        "",
        "=== MERCHANT ===",
        f"merchant_id: {merchant.get('merchant_id')}",
        f"Name: {identity.get('name')}",
        f"Owner first name: {identity.get('owner_first_name', '[not provided]')}  ← ADDRESS THEM BY THIS",
        f"Locality: {identity.get('locality')}, City: {identity.get('city')}",
        f"Languages: {identity.get('languages', [])}  ← MATCH in message",
        f"Subscription: plan={sub.get('plan')}, days_remaining={sub.get('days_remaining')}, "
        f"status={sub.get('status')}",
        "",
        f"Performance (30d): views={perf.get('views')}, calls={perf.get('calls')}, "
        f"ctr={ctr} ({ctr_label}: peer={peer_ctr}), directions={perf.get('directions')}, "
        f"leads={perf.get('leads')}",
        f"7-day deltas: {json.dumps(perf.get('delta_7d', {}), ensure_ascii=False)}",
        "",
        f"Active offers: {active_offers}",
        f"Signals: {signals}",
        f"Customer aggregate: {json.dumps(cust_agg, ensure_ascii=False)}",
        f"Review themes: {json.dumps(review_themes, ensure_ascii=False)}",
        f"Recent conv with Vera: {json.dumps(recent_conv, ensure_ascii=False)}",
        "",
        "=== TRIGGER ===",
        f"id: {trigger.get('id')} | kind: {trigger.get('kind')} | urgency: {trigger.get('urgency')}/5",
        f"scope: {trigger.get('scope')} | suppression_key: {trigger.get('suppression_key')}",
        f"payload: {json.dumps(trg_payload, ensure_ascii=False)}",
        f"expires_at: {trigger.get('expires_at')}",
    ]

    if customer:
        cid = customer.get("identity", {})
        rel = customer.get("relationship", {})
        pref = customer.get("preferences", {})
        lines += [
            "",
            "=== CUSTOMER (compose ON BEHALF of merchant TO this customer) ===",
            f"Name: {cid.get('name')}  ← USE in message",
            f"Language pref: {cid.get('language_pref')}  ← MATCH",
            f"Age band: {cid.get('age_band')} | State: {customer.get('state')}",
            f"First visit: {rel.get('first_visit')}, Last visit: {rel.get('last_visit')}",
            f"Visits: {rel.get('visits_total')} | Services: {rel.get('services_received', [])}",
            f"Lifetime value: ₹{rel.get('lifetime_value')}",
            f"Preferred slots: {pref.get('preferred_slots')}  ← HONOR for slot suggestions",
            f"Consent scope: {customer.get('consent', {}).get('scope', [])}",
        ]
        if "wedding_date" in pref:
            lines.append(f"Wedding date: {pref['wedding_date']}")
        if rel.get("favourite_dish"):
            lines.append(f"Favourite: {rel['favourite_dish']}")
    else:
        lines += ["", "=== CUSTOMER === None — MERCHANT-FACING message (send_as='vera')"]

    # Few-shot example for this trigger kind
    example = FEW_SHOT_EXAMPLES.get(kind, "")
    if example:
        lines += [
            "",
            "REFERENCE PATTERN — emulate the quality, adapt all data to THIS merchant:",
            example,
        ]

    lines += [
        "",
        "Execute the STRATEGIC PLAN above. Use the #1 PRIORITY DATA point as your hook. "
        "MANDATORY: include (1) computed CTR ratio, (2) loss stated as 'right now'/'this week', "
        "(3) seasonal time anchor from TIME ANCHOR section, (4) binary YES/NO CTA if problem identified. "
        "Output ONLY the JSON object.",
    ]
    return "\n".join(lines)


# ─── 3-candidate generation angles ───────────────────────────────────────────

_COMPOSE_ANGLES: dict[str, str] = {
    "data": (
        "\nGENERATION ANGLE — MERCHANT METRICS: "
        "Open with a specific number from THIS merchant's own data (CTR, calls, views, delta). "
        "Use the exact figure — don't round or generalise. "
        "Lever: specificity + loss_aversion. CTA = offer to fix/capitalise right now."
    ),
    "peer_benchmark": (
        "\nGENERATION ANGLE — PEER BENCHMARK: "
        "Open with what merchants in the SAME locality/category are doing differently. "
        "Use peer_stats to show a concrete gap (e.g. 'peer avg CTR 3.5%, yours 2.1%'). "
        "Frame it as: 'Here's what others nearby are doing that you're not — yet.' "
        "Lever: social_proof + loss_aversion."
    ),
    "missed_opportunity": (
        "\nGENERATION ANGLE — MISSED OPPORTUNITY: "
        "Open with what the merchant is actively losing RIGHT NOW — missed calls, searches, "
        "bookings, or revenue vs peer. Quantify it if possible. "
        "Offer to recover it immediately with a specific time-bound action. "
        "Lever: loss_aversion + effort_externalization."
    ),
}


def _generate_candidates(system: str, base_user: str) -> list[dict]:
    """
    Generate 3 candidate messages — one per angle — sequentially.
    Returns only candidates that pass minimum sanity (non-empty body, length >= 40).
    Runs sequentially to stay within Groq rate limits (30 req/min).
    """
    valid: list[dict] = []
    for angle_text in _COMPOSE_ANGLES.values():
        try:
            raw = _call_llm(system, base_user + angle_text, max_tokens=750)
            data = _parse_json(raw)
            data["body"] = _strip_urls(data.get("body", ""))
            if data.get("body") and len(data["body"]) >= 40:
                valid.append(data)
        except Exception:
            continue
    return valid


def _pick_best_candidate(
    candidates: list[dict], category: dict, merchant: dict, trigger: dict
) -> dict:
    """
    Single LLM call that compares all candidates and returns the winner.
    Falls back to quick-score ranking if the LLM call fails.
    """
    if not candidates:
        raise ValueError("No valid candidates generated")
    if len(candidates) == 1:
        return candidates[0]

    slug = category.get("slug", "")
    kind = trigger.get("kind", "")
    owner = merchant.get("identity", {}).get("owner_first_name", "")

    numbered = "\n".join(
        f'Candidate {i}: "{c.get("body", "")}"'
        for i, c in enumerate(candidates)
    )

    system = "You are a WhatsApp message quality judge. Pick the best candidate. JSON only."
    user = f"""{numbered}

Context: {slug} merchant | owner={owner} | trigger={kind}

Rank by these criteria (in order of importance):
1. Has at least one specific verifiable number, stat, or citation — not generic
2. Voice perfectly matches the {slug} category (clinical/practical/operator, never hype)
3. Merchant would genuinely feel compelled to reply — strong single CTA
4. Message is personalized to THIS merchant, not a template that could go to anyone

Output JSON: {{"best_index": <0 to {len(candidates) - 1}>, "reason": "<1 sentence why>"}}"""

    try:
        raw = _call_llm(system, user, max_tokens=120)
        result = _parse_json(raw)
        idx = int(result.get("best_index", 0))
        return candidates[min(idx, len(candidates) - 1)]
    except Exception:
        # Fallback: pick by quick_score
        scored = [(_quick_score(c.get("body", ""), merchant)[0], i, c)
                  for i, c in enumerate(candidates)]
        return max(scored, key=lambda x: x[0])[2]


# ─── Price hallucination guard ───────────────────────────────────────────────

def _check_price_hallucination(body: str, merchant: dict, trigger: dict) -> list[str]:
    """
    Check that any ₹ amounts cited in body trace to merchant's offer catalog or trigger payload.
    Only flags prices that clearly don't exist in the provided context — low false-positive rate.
    """
    prices_in_body = re.findall(r'₹\s*(\d+)', body)
    if not prices_in_body:
        return []

    # Build set of all legitimate price values from context
    legit: set[str] = set()
    for offer in merchant.get("offers", []):
        legit.update(re.findall(r'\d+', offer.get("title", "")))
        legit.update(re.findall(r'\d+', str(offer.get("price", ""))))
    # Add numbers from trigger payload (covers slot prices, service_price, etc.)
    legit.update(re.findall(r'\d+', str(trigger.get("payload", {}))))

    active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
    violations = []
    for price in prices_in_body:
        if price not in legit:
            violations.append(
                f"Price ₹{price} is not in merchant's offer catalog or trigger — "
                f"use only real prices from: {active_offers[:3] or 'see offer catalog'}"
            )
    return violations


def _quality_gate(body: str, merchant: dict, trigger: dict) -> list[str]:
    """
    Final pre-send quality check. Returns list of failure reasons — empty = pass.
    Checks all 4 dimensions the judge cares about before the message leaves.
    """
    failures: list[str] = []
    b = body.lower()

    # 1. Real data present
    if not re.search(r'\d', body):
        failures.append(
            "no_data: message has no specific numbers — include at least one real metric, "
            "%, date, or ₹ amount from the context"
        )

    # 2. No vague hooks
    if any(hook in b for hook in _VAGUE_HOOKS):
        matched = next(h for h in _VAGUE_HOOKS if h in b)
        failures.append(
            f"vague_hook: contains '{matched}' — replace with specific data from context"
        )

    # 3. Business consequence
    consequence = [
        "miss", "leav", "los", "gain", "sav", "worth", "₹",
        "before", "expir", "clos", "behind", "above", "below",
        "vs ", " vs", "ahead", "opportunit", "recover",
    ]
    if not any(c in b for c in consequence):
        failures.append(
            "no_impact: states observation but not WHY it matters — add business consequence "
            "(e.g. 'you're missing 8 calls/month', 'worth ₹3,000/month')"
        )

    # 4. Strong CTA
    weak = [
        "let me know", "feel free", "reach out", "contact us",
        "get in touch", "whenever", "if you're interested", "if interested",
    ]
    if any(w in b for w in weak):
        failures.append(
            "weak_cta: passive CTA detected — replace with 'Reply YES', 'CONFIRM', "
            "'Reply 1 or 2', or another specific action"
        )

    return failures


# ─── Main compose function (5-stage pipeline) ────────────────────────────────

def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Compose an initial outbound WhatsApp message from Vera.

    Pipeline:
      Stage 1 — Plan:       strategic hook / lever / CTA / social proof
      Stage 2 — Generate:   3 candidates, one per angle (data / curiosity / social-proof)
      Stage 2b — Filter:    drop rule-violating candidates
      Stage 3 — Rerank:     single LLM call picks the best candidate
      Stage 4 — Judge:      score winner on 5 dimensions → get specific fix
      Stage 5 — Refine:     one targeted rewrite if total < 40/50
    """
    try:
     return _compose_inner(category, merchant, trigger, customer)
    except Exception as exc:
        fb = _compose_fallback(merchant, trigger)
        fb["rationale"] = f"Fallback (composer error: {str(exc)[:80]})"
        return fb


def _compose_inner(
    category: dict, merchant: dict, trigger: dict, customer: Optional[dict]
) -> dict:
    """Core pipeline — separated so compose() can catch all exceptions cleanly."""
    system = _system_prompt_compose(category, trigger, customer)

    # Stage 1: Strategic plan
    plan = _plan_message(category, merchant, trigger, customer)

    # Placeholder guard — enrich empty trigger payloads with merchant perf data.
    # Only for kinds where perf metrics ARE the message hook.
    # Skipped for festival/seasonal/trial triggers — their framing uses category context,
    # not merchant perf data, so injecting CTR/calls would confuse generation.
    _PERF_ENRICHABLE = frozenset([
        "curious_ask_due", "dormant_with_vera", "perf_dip", "perf_spike",
        "winback_eligible", "renewal_due", "milestone_reached",
    ])
    trg_payload = trigger.get("payload", {})
    kind = trigger.get("kind", "")
    if trg_payload.get("placeholder") and kind in _PERF_ENRICHABLE:
        perf = merchant.get("performance", {})
        delta = perf.get("delta_7d", {})
        enriched = dict(trg_payload)
        enriched["merchant_calls_30d"] = perf.get("calls", 0)
        enriched["merchant_views_30d"] = perf.get("views", 0)
        enriched["merchant_ctr"] = perf.get("ctr", 0)
        enriched["calls_delta_7d"] = delta.get("calls", 0)
        enriched["views_delta_7d"] = delta.get("views", 0)
        enriched["locality"] = merchant.get("identity", {}).get("locality", "")
        trigger = {**trigger, "payload": enriched}

    # Stage 2: Generate 3 angle-diverse candidates
    base_user = _user_prompt_compose(category, merchant, trigger, customer, plan)
    candidates = _generate_candidates(system, base_user)

    if not candidates:
        # All angle generation failed — single fallback attempt with no angle directive
        try:
            raw = _call_llm(system, base_user, max_tokens=1000)
            data = _parse_json(raw)
            data["body"] = _strip_urls(data.get("body", ""))
            if data.get("body"):
                candidates = [data]
        except Exception:
            pass

    if not candidates:
        return _compose_fallback(merchant, trigger)

    # Stage 2b: Filter obvious rule violations; keep all if none pass (raised bar from 5 to 6)
    filtered = [c for c in candidates if _quick_score(c.get("body", ""), merchant)[0] >= 6]
    if not filtered:
        filtered = candidates

    # Stage 3: Rerank — pick the best candidate
    data = _pick_best_candidate(filtered, category, merchant, trigger)
    if not data.get("suppression_key"):
        data["suppression_key"] = trigger.get("suppression_key", "")

    # Stage 4: LLM judge score on 5 dimensions
    score_result = _llm_score_message(data["body"], category, merchant, trigger, plan)
    total = score_result.get("total", 40)

    # Stage 5: Refine if score < 44 or price hallucinations detected (raised bar)
    price_issues = _check_price_hallucination(data["body"], merchant, trigger)
    if total < 44 or price_issues:
        _, rule_issues = _quick_score(data["body"], merchant)
        all_issues = rule_issues[:] + price_issues
        fix = score_result.get("fix", "")
        if fix:
            all_issues.append(f"[Judge on {score_result.get('weakest', '')}]: {fix}")
        if all_issues:
            refined = _refine_message(system, data["body"], all_issues)
            if refined and refined.get("body"):
                refined["body"] = _strip_urls(refined["body"])
                if not refined.get("suppression_key"):
                    refined["suppression_key"] = data.get(
                        "suppression_key", trigger.get("suppression_key", "")
                    )
                data = refined

    result = _validate_output(data, trigger, customer)

    # ── POST-VALIDATION HARDENING ──
    # Fix 3: Force binary_yes_no CTA for problem/gap triggers — open_ended caps engagement at 7/10.
    _FORCE_BINARY_KINDS = frozenset({
        "curious_ask_due", "perf_dip", "perf_spike", "festival_upcoming",
        "dormant_with_vera", "winback_eligible", "renewal_due", "competitor_opened",
        "review_theme_emerged", "milestone_reached",
    })
    _hi_langs = "hi" in merchant.get("identity", {}).get("languages", [])
    _body_lower = result.get("body", "").lower()

    # Force CTA type for problem/opportunity triggers
    if kind in _FORCE_BINARY_KINDS and result.get("cta") == "open_ended":
        result["cta"] = "binary_yes_no"
        # Only append suffix if body doesn't already have ANY binary CTA
        _has_binary_cta = re.search(
            r'\b(reply yes|say yes|batao|chalega|YES/NO|karein\b)',
            result.get("body", ""), re.IGNORECASE
        )
        if not _has_binary_cta:
            _suffix = " Say YES — main aaj hi fix karta hoon." if _hi_langs else " Say YES — I'll fix this today."
            result["body"] = result["body"].rstrip(" .!?") + _suffix

    # Replace weak question CTAs with execution CTAs
    _body = result.get("body", "")
    for _soft in ["Should I fix this now?", "Should I fix this?", "Should we fix this?", "batao chalega?"]:
        if _soft in _body:
            _exec = "Say YES — main abhi fix karta hoon." if _hi_langs else "Say YES — I'll fix this right now."
            _body = _body.replace(_soft, _exec)

    # Remove duplicate "Say YES ... Say YES" — keep only the last occurrence
    _say_yes_pattern = re.compile(r'(Say YES[^.!?]*[.!?])\s*(Say YES[^.!?]*[.!?])', re.IGNORECASE)
    while _say_yes_pattern.search(_body):
        _body = _say_yes_pattern.sub(r'\2', _body)
    result["body"] = _body

    # Fix 4: Time anchor enforcement — if no time pressure word found, append one.
    _TIME_ANCHORS = ["right now", "this week", "today", "before ", "next ", "iss hafte",
                     "abhi", "aaj", " now", "days left", "window"]
    if not any(t in result.get("body", "").lower() for t in _TIME_ANCHORS):
        # Derive a natural time anchor from seasonal beat if available
        _beats = category.get("seasonal_beats", []) if category else []
        import datetime as _dt2
        _m = _dt2.date.today().month
        _mm = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
               7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}.get(_m,"")
        _anchor_beat = next(
            (b for b in _beats if _mm in [x.strip() for x in b.get("month_range","").replace("-",",").split(",")]),
            None
        )
        if _anchor_beat:
            # Use seasonal beat as urgency anchor — don't fabricate dates
            _anchor_note = _anchor_beat["note"].split("—")[0].strip().rstrip(".")
            result["body"] = result["body"].rstrip(" .!") + f" — act now, {_anchor_note.lower()} window."
        else:
            result["body"] = result["body"].rstrip(" .!") + " — best to act this week."

    # Safety net: if final body is still too short, use fallback
    if len(result.get("body", "")) < 40:
        fb = _compose_fallback(merchant, trigger)
        fb["rationale"] = "Fallback — pipeline produced body too short after all stages"
        return fb

    # Stage 6: Deterministic signal enhancer — L7/L8/L9
    # Injects window_pressure, decision_cost, outcome_projection only if absent.
    # Additive only — never rewrites existing content.
    try:
        enhanced = _deterministic_enhancer(
            result.get("body", ""), kind, merchant, trigger, category
        )
        if enhanced != result.get("body", ""):
            result["body"] = enhanced
    except Exception:
        pass

    # Stage 7: CTA Booster — upgrades bare CTAs to Action + Effort removal + Outcome
    try:
        boosted = _boost_cta(result.get("body", ""), kind, merchant)
        if boosted != result.get("body", ""):
            result["body"] = boosted
    except Exception:
        pass

    # Stage 8: Language normalizer — replaces soft urgency with sharp consequence framing
    try:
        result["body"] = _normalize_language(result.get("body", ""))
    except Exception:
        pass

    # Stage 8b: Fabrication guard — remove unverifiable social proof claims
    try:
        _fab_patterns = [
            # Social proof fabrication
            re.compile(r'Join \d+ (happy )?(patients|members|customers)[^.!?]*[.!?]', re.IGNORECASE),
            re.compile(r'\d+ (patients|members|customers) (already|have already) (booked|joined)[^.!?]*[.!?]', re.IGNORECASE),
            # Fabricated citation/study references (n=\d, journal names with dates)
            re.compile(r'\([A-Z][a-z]+ [A-Z][a-z]+,?\s*(Oct|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Nov|Dec)\s*\d{4},?\s*n=\d+\)', re.IGNORECASE),
            re.compile(r'\b(?:DCI|IDA|JIDA|ICMR|WHO)\s+Bulletin[^.!?]*,?\s*(Oct|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Nov|Dec)\s*\d{4}[^.!?]*[.!?]', re.IGNORECASE),
            # Fabricated "N dentists/gyms/merchants updated/joined" without data source
            re.compile(r'\b\d+\s+(?:dentists?|gyms?|salons?|pharmacies|merchants?)\s+(?:in [A-Za-z ]+\s+)?(?:already|have already|ne|ki)\s+(?:updated?|joined?|booked?|upgrade)[^.!?]*[.!?]', re.IGNORECASE),
        ]
        _body_fab = result.get("body", "")
        for _fp in _fab_patterns:
            _body_fab = _fp.sub("", _body_fab)
        result["body"] = re.sub(r'  +', ' ', _body_fab).strip()
    except Exception:
        pass

    # Stage 9: Final quality gate — catch and fix critical failures before sending
    # Wrapped in try/except so gate errors never cascade to the compose() fallback.
    try:
        gate_failures = _quality_gate(result.get("body", ""), merchant, trigger)
        if len(gate_failures) >= 2:
            gate_issues = [f"CRITICAL: {f}" for f in gate_failures]
            gate_issues.append(
                "REGENERATE using specific numbers/metrics from the merchant context above. "
                "The previous message was rejected for missing real data or business impact."
            )
            gate_refined = _refine_message(system, result.get("body", ""), gate_issues)
            if gate_refined and gate_refined.get("body"):
                gate_refined["body"] = _strip_urls(gate_refined["body"])
                gate_failures_2 = _quality_gate(gate_refined["body"], merchant, trigger)
                if len(gate_failures_2) < len(gate_failures):
                    if not gate_refined.get("suppression_key"):
                        gate_refined["suppression_key"] = result.get(
                            "suppression_key", trigger.get("suppression_key", "")
                        )
                    result = _validate_output(gate_refined, trigger, customer)
    except Exception:
        pass  # gate errors must never downgrade a valid message to fallback

    return result


def _compose_fallback(merchant: dict, trigger: dict) -> dict:
    """
    Data-informed fallback — uses real merchant metrics so even the worst-case
    message contains at least one specific number and a strong CTA.
    """
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    langs = merchant.get("identity", {}).get("languages", [])
    hindi = "hi" in langs
    kind = trigger.get("kind", "general")
    perf = merchant.get("performance", {})
    delta = perf.get("delta_7d", {})
    calls = perf.get("calls", 0) or 0
    calls_delta = delta.get("calls", 0) or 0
    views = perf.get("views", 0) or 0
    views_delta = delta.get("views", 0) or 0
    ctr = perf.get("ctr", 0) or 0
    locality = merchant.get("identity", {}).get("locality", "")

    # curious_ask_due — low-stakes question; use views as the specificity anchor
    if kind == "curious_ask_due":
        slug = merchant.get("category_slug", "")
        service_word = (
            "class or training program" if slug == "gyms"
            else "dish or special" if slug == "restaurants"
            else "product" if slug == "pharmacies"
            else "service or treatment"
        )
        views_note = f" — your profile got {views} views this month" if views > 0 else ""
        body = (
            f"{owner}, is hafte sabse zyada kaunsa {service_word} customers maang rahe hain"
            f"{views_note}? Reply karo aur main Google Post ready kar deta hoon — 2 min mein."
            if hindi else
            f"{owner}, which {service_word} are people asking about most this week"
            f"{views_note}? Reply and I'll turn it into a Google Post in 2 min — gets you ranked for it."
        )
        return {"body": body, "cta": "open_ended", "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": "Fallback (curious_ask_due) — category-specific question with views metric"}

    # Calls dropped — use the delta
    if calls_delta < -1:
        gap = abs(calls_delta)
        body = (
            f"{owner}, aapke calls {gap} kam hue hain pichle 7 din mein "
            f"({calls} this month). Listing fix karein aur calls wapas laaein? Reply YES."
            if hindi else
            f"{owner}, your calls dropped by {gap} this week (now {calls}/month). "
            f"Quick listing fix could recover them — Reply YES and I'll do it in 10 min."
        )
        return {"body": body, "cta": "binary_yes_no", "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": "Fallback — calls delta used as hook"}

    # Views dropped
    if views_delta < -10:
        body = (
            f"{owner}, profile views {abs(views_delta)} neeche aaye hain is hafte "
            f"({views} total). Profile strengthen karein? Reply YES."
            if hindi else
            f"{owner}, profile views dropped {abs(views_delta)} this week ({views} total). "
            f"Want me to strengthen your listing? Reply YES — done in 10 min."
        )
        return {"body": body, "cta": "binary_yes_no", "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": "Fallback — views delta used as hook"}

    # CTR available
    if ctr > 0:
        body = (
            f"{owner}, aapka CTR {ctr:.1f}% hai{f' in {locality}' if locality else ''}. "
            f"Isko improve karne ka ek quick way hai — batao chalega?"
            if hindi else
            f"{owner}, your profile CTR is {ctr:.1f}%{f' in {locality}' if locality else ''}. "
            f"There's a quick way to push this higher — want me to show you? Reply YES."
        )
        return {"body": body, "cta": "binary_yes_no", "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": "Fallback — CTR used as hook"}

    # Last resort — still uses a number (views)
    body = (
        f"{owner}, aapka profile {views} views mila is mahine. "
        f"Kuch improvements hain jo calls badha sakte hain — dekhein? Reply YES."
        if hindi else
        f"{owner}, your profile has {views} views this month. "
        f"A few quick changes could convert more to calls — shall I show you? Reply YES."
    )
    return {
        "body": body,
        "cta": "binary_yes_no" if views > 0 else "open_ended",
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "Fallback — views count used as hook",
    }


# ─── Reply detection patterns ─────────────────────────────────────────────────

_AUTO_REPLY_PATTERNS = [
    "thank you for contacting",
    "our team will respond",
    "automated assistant",
    "automated message",
    "we'll get back to you",
    "this is an automated",
    "we have received your",
    "please note that this",
    "i am an automated",
    "aapki jaankari ke liye",
    "shukriya, hamari team",
    "we will respond shortly",
    "business is currently",
    "away from the office",
    "i'll pass this on",
    "pahuncha deti hoon",
]

_HOSTILE_PATTERNS = [
    "stop messaging",
    "stop sending",
    "stop contacting",
    "stop this",
    "don't message",
    "don't contact",
    "do not contact",
    "not interested",
    "block you",
    "annoying",
    "useless spam",
    "band karo",
    "mat bhejo",
    "disturb mat",
    "unsubscribe",
    "opt out",
    "opt-out",
    "remove me",
    "why are you bothering",
    "bahut zyada",
    "bakwaas",
]

# Exact-match STOP words — WhatsApp opt-out convention → always end immediately
_STOP_EXACT = frozenset({"stop", "opt out", "opt-out", "unsubscribe"})

# Slot pick patterns — customer selecting a time slot in a booking conversation
_SLOT_PICK_PATTERNS = [
    "book me for", "book for", "yes please book", "i'd like to book",
    "book it for", "book it", "slot 1", "slot 2", "option 1", "option 2",
    "reply 1", "reply 2", "1 for", "2 for",
    "confirm booking", "book the slot",
    "wed", "thu", "mon", "tue", "fri", "sat",
]

_INTENT_COMMITTED_PATTERNS = [
    "let's do it",
    "lets do it",
    "ok go ahead",
    "go ahead",
    "please proceed",
    "please do it",
    "yes go",
    "haan karo",
    "chalo karte hain",
    "theek hai karo",
    "ok confirm",
    "confirm karo",
    "proceed",
    "yes please",
    "done, proceed",
    "ok let's",
    "what's next",
    "whats next",
    "next step",
]

_OBJECTION_PATTERNS = [
    "not now", "later", "busy", "no thanks", "not needed",
    "koi zaroorat nahi", "abhi nahi", "sochna hai", "sochenge",
    "pehle baat karo", "nahi chahiye", "no need",
    "let me think", "let me check", "will check later",
    "call me later", "baad mein", "thoda time chahiye",
    "not interested right now", "maybe later", "not right now",
    "will get back", "wapas baat karte hain",
]

_CONFUSED_PATTERNS = [
    "kya matlab", "what do you mean", "samajh nahi aaya", "not sure what",
    "how does this work", "what is this", "explain", "tell me more",
    "elaborate", "matlab?", "kya hai yeh",
    "i don't understand", "what are you", "who are you",
    "yeh kya hai", "kaise",
]

_QUESTION_PATTERNS = [
    "how much", "kitna", "when can", "kab", "what time",
    "how long", "how many", "kitne", "kya include", "what's included",
    "price", "cost", "fees", "charge", "rate", "what will",
    "how does", "what happens", "aur kya", "what else",
    "kitne mein", "kab tak",
]


def is_auto_reply(message: str, prior_merchant_messages: list[str]) -> bool:
    msg_lower = message.lower()
    if any(pat in msg_lower for pat in _AUTO_REPLY_PATTERNS):
        return True
    # Duplicate detection: message appears ≥2 times in prior turns (excludes current turn).
    # ≥1 would fire on the first send since caller appends before calling compose_reply.
    if prior_merchant_messages.count(message) >= 2:
        return True
    return False


def is_hostile(message: str) -> bool:
    msg_stripped = message.strip().lower()
    # Exact-match WhatsApp STOP convention — always terminal
    if msg_stripped in _STOP_EXACT:
        return True
    return any(pat in msg_stripped for pat in _HOSTILE_PATTERNS)


def is_intent_committed(message: str) -> bool:
    return any(pat in message.lower() for pat in _INTENT_COMMITTED_PATTERNS)


def _classify_intent(message: str) -> str:
    """
    Classify merchant reply into one of 6 intent types.
    Routes compose_reply to the correct prompt variant.
    """
    msg = message.lower().strip()
    if is_hostile(msg):
        return "hostile"
    if is_intent_committed(msg):
        return "committed"
    if any(p in msg for p in _OBJECTION_PATTERNS):
        return "objection"
    if any(p in msg for p in _CONFUSED_PATTERNS):
        return "confused"
    if any(p in msg for p in _QUESTION_PATTERNS):
        return "question"
    return "casual"


_INTENT_ROUTING: dict[str, str] = {
    "committed": (
        "⚡ ACTION MODE — merchant explicitly committed. "
        "State the concrete action happening RIGHT NOW. Give specific deliverable + time estimate. "
        "Example: 'Drafting your festive post now — ready in 90 seconds. Confirm to publish?' "
        "NO more qualifying questions. CTA must be binary_confirm_cancel."
    ),
    "objection": (
        "Merchant is OBJECTING or deferring ('not now', 'busy', 'sochna hai'). "
        "Acknowledge warmly without pushing harder. Offer a lower-friction alternative or ask "
        "what's holding them back — ONE gentle question only. Never repeat your pitch."
    ),
    "confused": (
        "Merchant is CONFUSED. Clarify in 1-2 sentences using simpler language. "
        "No new information — just explain what you already said differently. "
        "End with one yes/no confirmation question."
    ),
    "question": (
        "Merchant asked a SPECIFIC QUESTION (price/timing/process). "
        "Answer it directly and completely FIRST, then offer the next step. "
        "Do not pivot away from their question."
    ),
    "casual": (
        "Merchant gave a casual/neutral reply. Match their energy. "
        "Advance the conversation toward the original trigger goal in one natural step."
    ),
}


# ─── Conversation brain (mood + stage + strategy) ────────────────────────────

_MOOD_PATTERNS: dict[str, list[str]] = {
    "busy": [
        "later", "busy", "baad mein", "not now", "abhi nahi", "driving",
        "in a meeting", "call me", "will call", "callback", "free kar leta",
        "kaam mein hoon", "thodi der mein",
    ],
    "uncertain": [
        "hmm", "not sure", "maybe", "sochte hain", "pata nahi", "dekho",
        "let me think", "dekhte hain", "will see", "thinking about it",
        "sochna padega", "decide nahi kiya",
    ],
    "passive": [
        "ok", "okay", "theek hai", "alright", "fine", "k", "hm",
        "seen", "noted", "achha", "thik hai",
    ],
    "skeptical": [
        "really", "how exactly", "prove it", "sach mein", "seriously",
        "are you sure", "how does that work", "kya guarantee hai",
        "kaise", "evidence", "show me",
    ],
    "curious": [
        "interesting", "tell me more", "how does", "explain", "aur batao",
        "more details", "what exactly", "elaborate", "kya matlab",
        "what about", "can you share",
    ],
    "resistant": [
        "no thanks", "nahi chahiye", "not interested", "band karo",
        "mat bhejo", "bakwaas", "spam", "don't want",
    ],
    "engaged": [
        "yes!", "great", "perfect", "awesome", "bilkul", "haan chalega",
        "let's go", "sounds good", "absolutely", "definitely", "i'm in",
        "bahut acha", "wah",
    ],
}


def _classify_mood(message: str) -> str:
    """
    Classify the emotional state behind the message.
    Intent = what they want to do.
    Mood   = how they're feeling while saying it.
    These are orthogonal — a committed merchant can be busy or curious.
    """
    msg = message.lower().strip()

    for mood, patterns in _MOOD_PATTERNS.items():
        if any(p in msg for p in patterns):
            return mood

    words = msg.split()
    if len(words) <= 2:
        return "passive"
    if "?" in msg and len(words) > 3:
        return "curious"
    return "neutral"


_CONV_STAGES: dict[str, str] = {
    "engage":     "Hook with one specific insight — intrigue, don't oversell.",
    "value_demo": "Show concrete measurable value with real numbers from their data.",
    "simplify":   "Reduce friction to zero. One micro-commitment only.",
    "close":      "Get a simple binary commitment. Nothing more.",
    "execute":    "Deliver the action immediately. Merchant committed — just do it.",
}

_NEXT_MOVE_MAP: dict[tuple, str] = {
    ("engage", "busy"):       "one-line hook only — ask nothing",
    ("engage", "passive"):    "one curiosity question — don't answer it yet",
    ("engage", "uncertain"):  "share what 2-3 similar merchants did in the same area",
    ("engage", "curious"):    "give the specific number or data they're reaching for",
    ("engage", "skeptical"):  "one verifiable stat from their own dashboard — no hype",
    ("value_demo", "skeptical"):  "single concrete metric, no adjectives, let data speak",
    ("value_demo", "curious"):    "offer to do the work for them (effort externalization)",
    ("value_demo", "busy"):       "single yes/no offer, nothing else",
    ("value_demo", "uncertain"):  "smallest possible next step",
    ("value_demo", "passive"):    "ask what's holding them back — one gentle question",
    ("simplify", "resistant"):    "acknowledge + park gracefully, don't push",
    ("simplify", "uncertain"):    "make it feel zero-risk ('no commitment, just a look')",
    ("simplify", "busy"):         "time-anchor: 'takes 90 seconds, whenever you're free'",
    ("close", "passive"):         "binary yes/no with explicit reply instruction",
    ("close", "uncertain"):       "preview the outcome ('once you say yes, I'll...')",
    ("execute", "engaged"):       "deliver the concrete action with a specific timeline",
    ("execute", "committed"):     "deliver the concrete action with a specific timeline",
}

_TONE_MAP: dict[str, str] = {
    "busy":      "ultra-brief, respectful of their time — max 2 sentences, no fluff",
    "uncertain": "reassuring, low pressure — no urgency language whatsoever",
    "passive":   "energetic question that invites a quick response",
    "skeptical": "evidence-only, no hype words — let the data do the talking",
    "curious":   "slightly more expansive, give them what they're reaching for",
    "resistant": "graceful, zero pressure, leave the door open warmly",
    "engaged":   "match their energy, move fast, advance to close",
    "neutral":   "warm and professional",
}

_AVOID_MAP: dict[str, str] = {
    "busy":      "long messages, multiple questions, any pressure or urgency",
    "uncertain": "urgency framing, 'now or never', hard sell of any kind",
    "passive":   "vague open-ended asks, statements with no clear next step",
    "skeptical": "unverified numbers, hype adjectives, generic claims",
    "curious":   "being vague, refusing to elaborate, cutting them off short",
    "resistant": "pushing harder, repeating the same pitch even with different words",
    "engaged":   "slowing down, adding friction, asking unnecessary qualifying questions",
    "neutral":   "repetition of previous message or idea",
}


def _advance_stage(current: str, intent: str, mood: str, turn_count: int) -> str:
    """State machine: determine next conversation stage."""
    if intent == "committed" or mood == "engaged":
        return "execute"
    if mood == "resistant" or intent == "hostile":
        return "simplify"
    if intent == "objection" or mood == "busy":
        return "simplify"
    if current == "engage":
        if mood in ("curious", "passive") and turn_count >= 2:
            return "value_demo"
        if intent == "question":
            return "value_demo"
    if current == "value_demo":
        if mood in ("uncertain", "skeptical"):
            return "simplify"
        if turn_count >= 4:
            return "close"
    if current == "simplify" and intent == "casual" and mood not in ("resistant",):
        return "close"
    return current


def _conversation_brain(conv_state: dict, intent: str, mood: str) -> dict:
    """
    Strategic decision layer — runs BEFORE every reply generation.
    Rule-based (no LLM), fast and deterministic.

    Determines:
      - What stage the conversation is in (engage/value/simplify/close/execute)
      - The single best next move for this stage × mood combination
      - Which untried strategy to use (rotates through, avoids repetition)
      - Tone and what to avoid

    Updates conv_state in place: stage, tried_strategies, mood_history.
    """
    turns = conv_state.get("turns", [])
    current_stage = conv_state.get("stage", "engage")
    tried_strategies = conv_state.get("tried_strategies", [])

    new_stage = _advance_stage(current_stage, intent, mood, len(turns))
    conv_state["stage"] = new_stage

    next_move = _NEXT_MOVE_MAP.get(
        (new_stage, mood),
        f"advance the {new_stage} stage one step — don't restart",
    )

    strategy_order = [
        "specificity", "loss_aversion", "social_proof",
        "effort_externalization", "curiosity", "reciprocity",
    ]
    outcomes = conv_state.get("strategy_outcomes", {})
    failed = {s for s, o in outcomes.items() if o == "ignored"}
    last_used = tried_strategies[-1] if tried_strategies else ""
    last_outcome = outcomes.get(last_used, "")

    if last_outcome == "engaged" and last_used:
        # Continue/escalate: same strategy is working, lead with it again
        candidates_s = [last_used] + [s for s in strategy_order if s != last_used]
    elif last_outcome == "partial" and last_used and tried_strategies.count(last_used) < 2:
        # Refine: strategy got partial engagement — try once more with a different framing
        candidates_s = [last_used] + [s for s in strategy_order if s != last_used and s not in failed]
    else:
        # Normal rotation: pick untried strategies that haven't been ignored
        candidates_s = [s for s in strategy_order if s not in tried_strategies and s not in failed]
        if not candidates_s:
            candidates_s = [s for s in strategy_order if s not in failed]
        if not candidates_s:
            candidates_s = strategy_order
    next_strategy = candidates_s[0]
    conv_state.setdefault("tried_strategies", []).append(next_strategy)
    conv_state.setdefault("mood_history", []).append(mood)

    return {
        "stage":        new_stage,
        "stage_goal":   _CONV_STAGES.get(new_stage, ""),
        "next_move":    next_move,
        "next_strategy": next_strategy,
        "tone":         _TONE_MAP.get(mood, "warm and professional"),
        "avoid":        _AVOID_MAP.get(mood, "repeating what already failed"),
        "mood":         mood,
    }


# ─── Per-call generation contract ────────────────────────────────────────────

def _build_contract(brain: Optional[dict], intent_committed: bool) -> str:
    """
    Derive a minimal, state-specific generation contract from brain + intent.
    Replaces action_block + stage_constraint with one consistent directive line.
    Memory drives the constraint — not generic instructions.
    """
    stage = brain.get("stage", "engage") if brain else "engage"
    mood = brain.get("mood", "neutral") if brain else "neutral"

    must = ""
    must_not = ""
    max_s = 4

    if intent_committed or stage == "execute":
        must = "start body with action verb + time (e.g. 'Drafting now — ready in 60s. CONFIRM?')"
        must_not = "ask questions or add qualifiers — sound like it's already happening"
        max_s = 2
    elif stage == "close":
        must = "end with explicit binary yes/no"
        must_not = "introduce new information or options"
        max_s = 2
    elif stage == "simplify":
        must = "one micro-step only"
        must_not = "new ideas or alternatives"
        max_s = 3
    elif mood == "busy":
        must_not = "more than 2 sentences"
        max_s = 2
    elif mood == "resistant":
        must = "acknowledge their hesitation first"
        must_not = "repeat the same pitch even with different words"
    elif mood == "skeptical":
        must = "cite one verifiable number from their data"
        must_not = "hype words or unverified claims"

    parts = [f"max {max_s} sentences"]
    if must:
        parts.append(f"MUST: {must}")
    if must_not:
        parts.append(f"MUST NOT: {must_not}")

    return "\nCONTRACT: " + " | ".join(parts) + "\n"


# ─── Reply system prompt ──────────────────────────────────────────────────────

def _system_prompt_reply(
    conv_state: dict, category: dict, merchant: dict,
    intent_context: str = "", brain: Optional[dict] = None
) -> str:
    slug = category.get("slug", "unknown")
    voice = CATEGORY_VOICE.get(slug, "peer, collegial")
    intent_committed = conv_state.get("intent_committed", False)

    intent_block = f"\nINTENT: {intent_context}\n" if intent_context else ""

    # Brain: compact 1-line block — strategy= included so it actually guides generation
    brain_block = ""
    if brain:
        brain_block = (
            f"\nBRAIN [stage={brain['stage']} mood={brain['mood']} strategy={brain.get('next_strategy', '')}]: "
            f"{brain['next_move']} | tone={brain['tone']} | ⛔ {brain['avoid']}\n"
        )

    # Per-call contract — derived from memory/state, replaces action_block + stage_constraint
    contract_block = _build_contract(brain, intent_committed)

    return f"""You are Vera, magicpin's AI merchant assistant, handling a reply in an ongoing conversation.

CATEGORY VOICE ({slug}): {voice}
{intent_block}{brain_block}{contract_block}
STYLE: Acknowledge in 1-3 words matching their mood, then advance. Short sentences. Match their energy.

RULES:
- Do NOT re-introduce yourself or include any URL
- Deflect off-topic (GST/legal/personal) and redirect to original topic
- CTA goes at the VERY END
- Never repeat a body already sent in this conversation
- Match language preference (Hindi-English mix if "hi" in their languages)

OUTPUT JSON ONLY — one of:
{{"action": "send", "body": "<reply>", "cta": "<open_ended|binary_yes_no|binary_confirm_cancel|none>", "rationale": "<1 sentence>"}}
{{"action": "end", "rationale": "<1 sentence>"}}
{{"action": "wait", "wait_seconds": <integer>, "rationale": "<1 sentence>"}}"""


# ─── Reply user prompt ────────────────────────────────────────────────────────

def _user_prompt_reply(
    conv_state: dict,
    merchant_message: str,
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict],
    prev_intent: str = "",
) -> str:
    turns = conv_state.get("turns", [])
    recent = turns[-5:] if len(turns) > 5 else turns
    owner = merchant.get("identity", {}).get("owner_first_name", "owner")
    sent_bodies = list(conv_state.get("sent_bodies", set()))
    active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
    trg_payload = trigger.get("payload", {})

    turn_count = len(turns)
    lines = [
        f'Merchant ({owner}) just said: "{merchant_message}"',
        f"[Turn {turn_count + 1} of this conversation — ADVANCE the topic, do NOT restart from scratch]",
        "",
        f"Recent conversation ({len(turns)} total turns, showing last 5):",
        json.dumps(recent, ensure_ascii=False),
        "",
    ]

    # Hard repetition gate — MUST appear before other context so model registers it first
    if sent_bodies:
        quoted = "\n".join(f'  ⛔ "{b}"' for b in sent_bodies[:6])
        lines += [
            "FORBIDDEN MESSAGES — your reply MUST NOT be any of these or a minor variation:",
            quoted,
            "Write something genuinely different that moves the conversation one step forward.",
            "",
        ]

    # Intent history — helps model understand conversation arc and avoid repeating strategies
    if prev_intent and prev_intent not in ("casual", ""):
        lines.append(
            f"Previous turn intent was '{prev_intent}' — build on this, "
            f"do NOT re-pitch the same angle."
        )
        lines.append("")

    lines += [
        f"Trigger: {trigger.get('kind', 'unknown')} (urgency {trigger.get('urgency', '?')}/5)",
        f"Trigger payload (slots, dates, service details): {json.dumps(trg_payload, ensure_ascii=False)}",
        f"Merchant signals: {merchant.get('signals', [])}",
        f"Category: {category.get('slug', 'unknown')}",
        f"Active offers: {active_offers}",
        f"Customer aggregate: {json.dumps(merchant.get('customer_aggregate', {}), ensure_ascii=False)}",
    ]
    if customer:
        cx = customer.get("identity", {})
        lines.append(
            f"Customer: {cx.get('name')} (state: {customer.get('state')}, lang: {cx.get('language_pref')})"
        )
    lines += ["", "Reply now. Output ONLY the JSON."]
    return "\n".join(lines)


# ─── Main reply handler ───────────────────────────────────────────────────────

def compose_reply(
    conv_state: dict,
    merchant_message: str,
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Handle a merchant/customer reply in an ongoing conversation.

    Detection order:
      0. Already ended → immediate exit (prevents looping after 'end')
      1. Hostile/STOP → immediate exit (end + rationale)
      2. Customer slot pick → clean booking confirmation, no CONFIRM? loop
      3. Auto-reply → 3-tier state machine (flag → wait → end)
      4. Intent committed → set flag for action mode
      5. Classify intent → route to correct prompt variant
      6. LLM reply with intent context injected
    """
    prior_merchant_msgs = [
        t["body"] for t in conv_state.get("turns", []) if t.get("from") == "merchant"
    ]

    # 0 — Already ended: return end immediately, don't re-process
    if conv_state.get("state") == "ended":
        return {"action": "end", "rationale": "Conversation already ended."}

    # 1 — Hostile / STOP: exit immediately
    if is_hostile(merchant_message):
        conv_state["state"] = "ended"
        return {
            "action": "end",
            "rationale": "Received STOP/opt-out. Conversation closed per WhatsApp convention.",
        }

    # 2 — Customer slot pick: confirm booking cleanly (no CONFIRM? loop)
    trg_kind = trigger.get("kind", "")
    _SLOT_TRIGGER_KINDS = frozenset({"recall_due", "appointment_tomorrow", "trial_followup", "wedding_package_followup"})
    if customer and trg_kind in _SLOT_TRIGGER_KINDS:
        msg_lower = merchant_message.lower()
        if any(p in msg_lower for p in _SLOT_PICK_PATTERNS):
            trg_payload = trigger.get("payload", {})
            slots = trg_payload.get("available_slots", []) or trg_payload.get("next_session_options", [])
            cx = customer.get("identity", {})
            cx_name = cx.get("name", "")
            cx_lang = cx.get("language_pref", "en")
            m_langs = merchant.get("identity", {}).get("languages", ["en"])
            use_hindi = "hi" in cx_lang or ("hi" in m_langs and cx_lang != "en")

            selected_label = ""
            if slots:
                if any(x in msg_lower for x in ["1", "wed", "wednesday", "slot 1", "option 1", "first"]):
                    s = slots[0]
                    selected_label = s.get("label") or s.get("time") or s.get("slot") or ""
                elif any(x in msg_lower for x in ["2", "thu", "thursday", "slot 2", "option 2", "second"]):
                    s = slots[1] if len(slots) > 1 else slots[0]
                    selected_label = s.get("label") or s.get("time") or s.get("slot") or ""

            if selected_label:
                body = (
                    f"Booking confirmed for {selected_label} — milte hain tab, {cx_name}! 😊 "
                    f"Reminder appointment se pehle bhejenge."
                    if use_hindi
                    else f"Booking confirmed for {selected_label} — see you then, {cx_name}! "
                    f"We'll send a reminder before your appointment."
                )
            else:
                body = (
                    f"Booking confirm ho gayi, {cx_name}! Reminder aapko bhejenge. 😊"
                    if use_hindi
                    else f"Booking confirmed, {cx_name}! We'll send you a reminder shortly."
                )

            conv_state["state"] = "ended"
            conv_state.setdefault("turns", []).append({"from": "vera", "body": body})
            conv_state.setdefault("sent_bodies", set()).add(body)
            return {
                "action": "send",
                "body": body,
                "cta": "none",
                "rationale": f"Customer {cx_name} selected slot. Booking confirmed — conversation complete.",
            }

    # 3 — Auto-reply: 3-tier handling
    if is_auto_reply(merchant_message, prior_merchant_msgs):
        count = conv_state.get("auto_reply_count", 0) + 1
        conv_state["auto_reply_count"] = count
        langs = merchant.get("identity", {}).get("languages", ["en"])
        hindi = "hi" in langs

        if count == 1:
            body = (
                "Yeh auto-reply lag raha hai 😊 Jab owner dekhen, sirf 'YES' reply karein — "
                "ek useful update share karni hai."
                if hindi
                else "Looks like an auto-reply 😊 When the owner sees this, just reply 'YES' — "
                "I have something useful to share."
            )
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Detected WhatsApp Business auto-reply. Flagging once for owner.",
            }
        elif count == 2:
            conv_state["state"] = "waiting"
            return {
                "action": "wait",
                "wait_seconds": 14400,
                "rationale": "Auto-reply twice. Owner not at phone. Backing off 4 hours.",
            }
        else:
            conv_state["state"] = "ended"
            return {
                "action": "end",
                "rationale": "Auto-reply 3+ times consecutively. Closing.",
            }

    # 3 — Intent committed flag
    if is_intent_committed(merchant_message):
        conv_state["intent_committed"] = True

    # 4 — Classify intent + mood; record outcome of last strategy; run brain
    prev_intent = conv_state.get("last_intent", "")
    intent = _classify_intent(merchant_message)
    mood  = _classify_mood(merchant_message)

    conv_state["last_intent"]       = intent
    conv_state["last_mood"]         = mood
    conv_state["last_user_message"] = merchant_message

    # Record what happened after the last strategy attempt
    last_strategy = (conv_state.get("tried_strategies") or [""])[-1]
    if last_strategy:
        outcome = (
            "ignored"  if mood in ("passive",) and intent == "casual" else
            "engaged"  if mood in ("engaged", "curious") else
            "partial"
        )
        conv_state.setdefault("strategy_outcomes", {})[last_strategy] = outcome

    brain = _conversation_brain(conv_state, intent, mood)
    intent_context = _INTENT_ROUTING.get(intent, "")

    # 5 — LLM reply with brain + intent context
    system = _system_prompt_reply(conv_state, category, merchant, intent_context, brain)
    user = _user_prompt_reply(
        conv_state, merchant_message, category, merchant, trigger, customer, prev_intent
    )

    try:
        raw = _call_llm(system, user, max_tokens=512)
        result = _parse_json(raw)

        if result.get("action") == "send" and "body" in result:
            body = _strip_urls(result["body"])
            sent = conv_state.get("sent_bodies", set())
            if body in sent:
                langs = merchant.get("identity", {}).get("languages", ["en"])
                suffix = (
                    " Kuch aur chahiye toh batao!"
                    if "hi" in langs
                    else " Anything else I can help with?"
                )
                body = body + suffix
            conv_state.setdefault("sent_bodies", set()).add(body)
            result["body"] = body

        return _validate_output(result, trigger, customer, is_reply=True)

    except Exception as exc:
        return _validate_output(
            {
                "action": "send",
                "body": "Got it! Let me take care of that for you right away.",
                "cta": "open_ended",
                "rationale": f"Reply fallback (error: {str(exc)[:60]})",
            },
            trigger, customer, is_reply=True,
        )
