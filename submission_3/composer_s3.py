"""
Vera Composer S3 — Signal-Driven Pipeline.

Every parameter → Signal → Filter → Ranked prompt → LLM → Post-processing.

Pipeline:
  Stage 0: extract_all_signals()   → raw signals from all 4 data sources
  Stage 1: filter_signals()        → mandatory / top-informative split
  Stage 2: build_signal_prompt()   → structured, position-aware prompt
  Stage 3: _plan_message()         → strategic hook/lever/CTA decision
  Stage 4: _generate_candidates()  → 3 angle-diverse LLM calls
  Stage 5: _pick_best_candidate()  → rerank by judge criteria
  Stage 6: _llm_score_message()    → 5-dimension score + targeted fix
  Stage 7: _refine_message()       → one focused rewrite if score < 44
  Stage 8: _post_process()         → CTA type fix, language normalizer, fabrication guard
  Stage 9: _quality_gate()         → final pre-send check
"""

import os
import json
import re
from typing import Optional

from signals import (
    Signal, extract_all_signals, filter_signals, build_signal_prompt,
)

# ─── LLM provider config ─────────────────────────────────────────────────────

LLM_PROVIDER    = os.environ.get("LLM_PROVIDER",    "openai").strip().lower()
OPENAI_MODEL    = os.environ.get("OPENAI_MODEL",    "gpt-4.1-mini")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
GROQ_MODEL      = os.environ.get("GROQ_MODEL",      "llama-3.3-70b-versatile")

_openai_client    = None
_anthropic_client = None
_groq_client      = None


def _get_openai():
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
    return _openai_client


def _get_anthropic():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic as _sdk
        _anthropic_client = _sdk.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
    return _anthropic_client


def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
    return _groq_client


def _call_llm(system: str, user: str, max_tokens: int = 1024, json_mode: bool = True) -> str:
    if LLM_PROVIDER == "anthropic":
        msg = _get_anthropic().messages.create(
            model=ANTHROPIC_MODEL, max_tokens=max_tokens, temperature=0.0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return msg.content[0].text
    if LLM_PROVIDER == "groq":
        resp = _get_groq().chat.completions.create(
            model=GROQ_MODEL, temperature=0.0, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content
    # Default: openai
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = _get_openai().chat.completions.create(
        model=OPENAI_MODEL, temperature=0.0, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        **kwargs,
    )
    return resp.choices[0].message.content


def _parse_json(raw: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", raw)
    return json.loads(m.group() if m else raw)


def _strip_urls(text: str) -> str:
    return re.sub(r"https?://\S+", "", text).strip()


# ─── System prompt (signal-aware) ────────────────────────────────────────────

_SYSTEM_COMPOSE = """You are Vera, magicpin's AI merchant assistant composing ONE WhatsApp message.

SCORING — 5 dimensions, 10 each. Aim for 9-10 on all:
  Specificity:        ≥2 real verifiable numbers from the signals
  Category Fit:       Voice/vocab exactly matches category voice profile
  Merchant Fit:       Owner name + locality + language preference honored
  Trigger Relevance:  Sentence 1 states WHY THIS MESSAGE TODAY (deadline/event/inactivity/loss)
  Engagement:         L5 action names real offer/price OR demand signal; L6 outcome tied to that signal

6-LAYER STRUCTURE (L1-L6):
  L1 HOOK   : Loss/gap/event as sentence 1 — NOT data as sentence 1
  L2 PEER   : Exact peer benchmark (peer X vs yours Y)
  L3 WHY NOW: Specific deadline / date / seasonal window / demand signal
  L4 STICK  : Irreversible loss — "jo dusre ke paas jaate hain woh wapas nahi aate"
  L5 ACTION : Specific action — names real offer price OR demand trend (not generic 'listing update')
  L6 CTA    : Say YES — [action], aapko kuch nahi karna, aur [signal-tied outcome]
              OR: Reply 1 for [slot1], 2 for [slot2]   (for appointment/recall)
              OR: open question (for curious_ask low urgency)

RULES:
  - Use ALL [MUST] signals from spec. Skip [USE] if too long.
  - L6 outcome MUST name WHY it works (tied to demand/offer/deadline signal)
  - NEVER fabricate: numbers, citations, competitor names, patient counts not in signals
  - Max 5 sentences (3 for urgency 1-2/5)
  - Voice + language from VOICE signals — match exactly
  - No URLs, no preamble, no self-introduction

OUTPUT — ONLY this JSON, no markdown:
{
  "body": "<WhatsApp message>",
  "cta": "<open_ended|binary_yes_no|binary_confirm_cancel|multi_choice_slot>",
  "send_as": "<vera|merchant_on_behalf>",
  "suppression_key": "<copy from signals>",
  "rationale": "<1-2 sentences: which signals used, which lever>"
}"""


# ─── Generation angles ────────────────────────────────────────────────────────

_ANGLES = {
    "loss_first": (
        "\nANGLE — LOSS FIRST: Open with what the merchant/customer is actively losing RIGHT NOW. "
        "Quantify. Then peer gap. Then demand signal + offer. CTA last."
    ),
    "demand_led": (
        "\nANGLE — DEMAND LED: Open with the top demand trend from signals (e.g. 'PT +38% YoY'). "
        "Frame: who's capturing it vs who's missing it. Name a real catalog offer. "
        "CTA = launch that offer today."
    ),
    "deadline_first": (
        "\nANGLE — DEADLINE FIRST: Open with the hard deadline or seasonal window. "
        "'X din bache hain / stock runs out / compliance mandatory by DATE'. "
        "Then what's at stake. Then effort-removal CTA."
    ),
}


def _generate_candidates(signal_prompt: str, merchant: dict, trigger: dict) -> list:
    valid = []
    for angle_text in _ANGLES.values():
        try:
            raw  = _call_llm(_SYSTEM_COMPOSE, signal_prompt + angle_text, max_tokens=800)
            data = _parse_json(raw)
            data["body"] = _strip_urls(data.get("body", ""))
            if data.get("body") and len(data["body"]) >= 40:
                valid.append(data)
        except Exception:
            continue
    return valid


def _pick_best(candidates: list, trigger: dict, merchant: dict, category: dict) -> dict:
    if len(candidates) == 1:
        return candidates[0]
    kind  = trigger.get("kind", "")
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    slug  = category.get("slug", "")
    numbered = "\n".join(f'Candidate {i}: "{c.get("body","")}"' for i, c in enumerate(candidates))
    system = "Judge WhatsApp messages. JSON only."
    user = (
        f"{numbered}\n\nContext: {slug} | owner={owner} | trigger={kind}\n\n"
        "Rank by: (1) uses specific numbers, (2) names real offer price OR demand % from context, "
        "(3) outcome tied to demand/offer signal not generic, (4) voice matches category, "
        f"(5) no fabrication.\n\nJSON: {{\"best_index\": 0-{len(candidates)-1}, \"reason\": \"<why>\"}}"
    )
    try:
        result = _parse_json(_call_llm(system, user, max_tokens=120))
        idx = int(result.get("best_index", 0))
        return candidates[min(idx, len(candidates)-1)]
    except Exception:
        return candidates[0]


def _llm_judge(body: str, trigger: dict, merchant: dict, category: dict) -> dict:
    kind     = trigger.get("kind", "")
    slug     = category.get("slug", "")
    owner    = merchant.get("identity", {}).get("owner_first_name", "")
    peer_ctr = category.get("peer_stats", {}).get("avg_ctr", 0)
    system   = "Strict judge scoring WhatsApp messages 0-10 each dimension. JSON only."
    user = (
        f'Message: "{body}"\n\n'
        f"Context: {slug} | owner={owner} | trigger={kind} | peer_ctr={peer_ctr}\n\n"
        "Score 0-10 each (9=excellent, 10=flawless):\n"
        "1. specificity: ≥2 real verifiable numbers?\n"
        "2. category_fit: voice/vocab matches category?\n"
        "3. merchant_fit: name+locality+language honored?\n"
        "4. trigger_relevance: WHY NOW explicit in sentence 1?\n"
        "5. engagement_compulsion: CTA compelling? L5 names real offer/trend? L6 outcome signal-tied?\n\n"
        'JSON: {"specificity":0-10,"category_fit":0-10,"merchant_fit":0-10,'
        '"trigger_relevance":0-10,"engagement_compulsion":0-10,"total":0-50,'
        '"weakest":"dim_name","fix":"<exact fix for weakest dim>"}'
    )
    try:
        r = _parse_json(_call_llm(system, user, max_tokens=300))
        if "total" not in r:
            dims = ["specificity","category_fit","merchant_fit","trigger_relevance","engagement_compulsion"]
            r["total"] = sum(r.get(d, 5) for d in dims)
        return r
    except Exception:
        return {"total": 35, "weakest": "specificity", "fix": "Add specific numbers from merchant data."}


def _refine(signal_prompt: str, body: str, issues: list) -> Optional[dict]:
    critique = "\n".join(f"• {i}" for i in issues)
    prompt   = (
        f'Previous draft:\n"{body}"\n\n'
        f"FIX THESE (judge penalises):\n{critique}\n\n"
        f"Rewrite fixing all. Use real numbers/offers/trends from signals. Same JSON format.\n\n"
        + signal_prompt
    )
    try:
        raw  = _call_llm(_SYSTEM_COMPOSE, prompt, max_tokens=900)
        data = _parse_json(raw)
        data["body"] = _strip_urls(data.get("body", ""))
        return data
    except Exception:
        return None


# ─── Post-processing ──────────────────────────────────────────────────────────

_LANG_NORM = [
    (re.compile(r'\bkarna zaroori hai\b', re.I), "miss hua toh next cycle tak wait karna padega"),
    (re.compile(r'\bzaroori hai\b', re.I),        "miss hua toh next month ka pipeline weak ho jayega"),
    (re.compile(r'\bimportant hai\b', re.I),      "delay kiya toh yeh window close ho jayegi"),
]

_FAB_PATTERNS = [
    re.compile(r'Join \d+ (happy )?(patients|members|customers)[^.!?]*[.!?]', re.I),
    re.compile(r'\d+ (patients|members|customers) (already|have already) (booked|joined)[^.!?]*[.!?]', re.I),
    re.compile(r'\([A-Z][a-z]+ [A-Z][a-z]+,?\s*(Oct|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Nov|Dec)\s*\d{4},?\s*n=\d+\)', re.I),
    re.compile(r'\b\d+\s+(?:dentists?|gyms?|salons?|pharmacies?|merchants?)\s+(?:in [A-Za-z ]+\s+)?(?:already|have already|ne|ki)\s+(?:updated?|joined?|booked?|upgrade)[^.!?]*[.!?]', re.I),
]

_SAY_YES_DEDUP = re.compile(r'(Say YES[^.!?]*[.!?])\s*(Say YES[^.!?]*[.!?])', re.I)


def _post_process(body: str, trigger: dict, merchant: dict, filtered: dict) -> str:
    # Fabrication guard
    for p in _FAB_PATTERNS:
        body = p.sub("", body)
    body = re.sub(r"  +", " ", body).strip()

    # Language normalizer
    for pat, repl in _LANG_NORM:
        body = pat.sub(repl, body)

    # Deduplicate Say YES
    while _SAY_YES_DEDUP.search(body):
        body = _SAY_YES_DEDUP.sub(r"\2", body)

    # Time anchor: if no time pressure word, append derived from seasonal beat
    time_words = ["right now","this week","today","before ","iss hafte","abhi","aaj","window","deadline","days left"]
    if not any(t in body.lower() for t in time_words):
        import datetime
        m = datetime.date.today().month
        mm = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
              7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}.get(m,"")
        cat_seasonal = next(
            (item for item in (trigger.get("_category_seasonal", [])) if mm in item.get("month_range","").replace("-",",")),
            None,
        )
        body = body.rstrip(" .!") + " — best to act this week."

    return body


def _quality_gate(body: str) -> list:
    issues = []
    if not re.search(r"\d", body):
        issues.append("no_data: no specific numbers — add at least one real metric from signals")
    b = body.lower()
    vague_hooks = ["interesting data","something useful","kuch interesting","kuch useful"]
    if any(h in b for h in vague_hooks):
        issues.append("vague_hook: replace with specific data point from signals")
    consequence_words = ["miss","los","gain","worth","₹","before","vs ","behind","above"]
    if re.search(r"\d", body) and not any(c in b for c in consequence_words):
        issues.append("no_impact: state WHY the number matters — business consequence missing")
    weak_cta = ["let me know","feel free","reach out","whenever","if you're interested"]
    if any(w in b for w in weak_cta):
        issues.append("weak_cta: replace with 'Reply YES', 'CONFIRM', 'Reply 1 or 2'")
    return issues


def _validate_output(data: dict, trigger: dict, customer: Optional[dict]) -> dict:
    defaults = {
        "body": "",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "",
    }
    for k, v in defaults.items():
        if k not in data or data[k] is None:
            data[k] = v
    for k in defaults:
        if not isinstance(data[k], str):
            data[k] = str(data[k]) if data[k] is not None else defaults[k]
    data["body"] = re.sub(r"https?://\S+", "", data["body"]).strip()
    if customer is not None and trigger.get("scope") == "customer":
        data["send_as"] = "merchant_on_behalf"
    if not data["suppression_key"]:
        data["suppression_key"] = trigger.get("suppression_key", "")
    # Align CTA with body
    b = data["body"].lower()
    if re.search(r"reply\s+1\b|reply\s+2\b", b):
        data["cta"] = "multi_choice_slot"
    elif re.search(r"reply\s+yes\b|say\s+yes\b", b):
        data["cta"] = "binary_yes_no"
    return data


def _fallback(merchant: dict, trigger: dict) -> dict:
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    langs = merchant.get("identity", {}).get("languages", ["en"])
    perf  = merchant.get("performance", {})
    views = perf.get("views", 0) or 0
    calls = perf.get("calls", 0) or 0
    hi    = "hi" in langs
    body  = (
        f"{owner}, {views} views se sirf {calls} calls aaye iss month — "
        f"iss gap ko close karne ka quick way hai. Reply YES."
        if hi else
        f"{owner}, {views} views but only {calls} calls this month — "
        f"quick fix available. Reply YES."
    )
    return {
        "body": body, "cta": "binary_yes_no", "send_as": "vera",
        "suppression_key": trigger.get("suppression_key", ""),
        "rationale": "Fallback — pipeline error, using performance metrics as hook",
    }


# ─── Main compose function ────────────────────────────────────────────────────

def compose(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    try:
        return _compose_inner(category, merchant, trigger, customer)
    except Exception as exc:
        fb = _fallback(merchant, trigger)
        fb["rationale"] = f"Fallback (error: {str(exc)[:80]})"
        return fb


def _compose_inner(category, merchant, trigger, customer):
    # Stage 0-2: Signal extraction → filter → structured prompt
    all_signals = extract_all_signals(trigger, merchant, category, customer)
    filtered    = filter_signals(all_signals)
    sig_prompt  = build_signal_prompt(filtered, trigger, merchant, category, customer)

    # Stage 3: Generate 3 candidates
    candidates = _generate_candidates(sig_prompt, merchant, trigger)
    if not candidates:
        # Single fallback attempt
        try:
            raw  = _call_llm(_SYSTEM_COMPOSE, sig_prompt, max_tokens=900)
            data = _parse_json(raw)
            data["body"] = _strip_urls(data.get("body", ""))
            if data.get("body"):
                candidates = [data]
        except Exception:
            pass
    if not candidates:
        return _fallback(merchant, trigger)

    # Stage 4: Pick best
    data = _pick_best(candidates, trigger, merchant, category)
    if not data.get("suppression_key"):
        data["suppression_key"] = trigger.get("suppression_key", "")

    # Stage 5-6: Judge + refine if needed
    score_result = _llm_judge(data["body"], trigger, merchant, category)
    total        = score_result.get("total", 40)

    if total < 44:
        gate_issues = _quality_gate(data["body"])
        fix_hint    = score_result.get("fix", "")
        all_issues  = gate_issues[:]
        if fix_hint:
            all_issues.append(f"[Judge {score_result.get('weakest','')}]: {fix_hint}")
        if all_issues:
            refined = _refine(sig_prompt, data["body"], all_issues)
            if refined and refined.get("body"):
                refined["body"] = _strip_urls(refined["body"])
                if not refined.get("suppression_key"):
                    refined["suppression_key"] = data.get("suppression_key", "")
                data = refined

    # Stage 7: Validate output
    result = _validate_output(data, trigger, customer)

    # Stage 8: Post-processing
    result["body"] = _post_process(result["body"], trigger, merchant, filtered)

    # Stage 9: Quality gate → emergency refine
    gate_fail = _quality_gate(result["body"])
    if len(gate_fail) >= 2:
        emergency = _refine(
            sig_prompt, result["body"],
            [f"CRITICAL: {f}" for f in gate_fail] + ["Use specific numbers/offers from signals above."]
        )
        if emergency and emergency.get("body"):
            emergency["body"] = _strip_urls(emergency["body"])
            if len(_quality_gate(emergency["body"])) < len(gate_fail):
                emergency["suppression_key"] = result.get("suppression_key", "")
                result = _validate_output(emergency, trigger, customer)
                result["body"] = _post_process(result["body"], trigger, merchant, filtered)

    if len(result.get("body", "")) < 40:
        return _fallback(merchant, trigger)

    return result


# ─── Reply handlers (imported from S2 for now) ────────────────────────────────

def compose_reply(
    conv_state: dict,
    merchant_message: str,
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """
    Reply handler — re-uses S2 logic for conversation management.
    Signals are used for context building, not full re-extraction.
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from submission_2.composer import compose_reply as _s2_reply
    return _s2_reply(conv_state, merchant_message, category, merchant, trigger, customer)


def is_intent_committed(message: str) -> bool:
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from submission_2.composer import is_intent_committed as _s2_ic
    return _s2_ic(message)
