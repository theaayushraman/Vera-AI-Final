"""
Signal Extraction System — converts EVERY data parameter into a named Signal.

Architecture:
  1. extract_all_signals()   → raw Signal list from all 4 data sources
  2. filter_signals()        → mandatory / top-informative / context split
  3. build_signal_prompt()   → structured prompt assembled from filtered signals

Signal types:
  MANDATORY   — must appear in generated message (penalty if missing)
  INFORMATIVE — use if space/relevance allows (ranked by strength)
  CONTEXT     — shapes decisions but never appears as text

Signal positions (where in message it appears):
  VOICE       — applies throughout (tone, language, register, vocab)
  HOOK        — sentence 1-2 (loss/gap/event that opened the message)
  BODY        — supporting evidence, peer data, demand signals, WHY NOW
  CTA         — last sentence (action + effort removal + outcome)
  METADATA    — routing only (send_as, suppression, cta_type)

Signal strength 1-5:
  5 = must use — judge penalises if absent
  4 = very important — use unless message exceeds length
  3 = useful — include if relevant to trigger kind
  2 = nice-to-have — background colour
  1 = context only — never cite directly
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any
import datetime
import json


@dataclass
class Signal:
    name: str
    value: Any
    strength: int           # 1-5
    dimensions: List[str]   # which judge dimensions this helps
    signal_type: str        # MANDATORY | INFORMATIVE | CONTEXT
    position: str           # VOICE | HOOK | BODY | CTA | METADATA
    usage_hint: str = ""    # exact instruction for LLM


def _days_until(iso_str: str) -> Optional[int]:
    if not iso_str:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        now = datetime.datetime.now(datetime.timezone.utc)
        return max(0, (dt - now).days)
    except Exception:
        return None


def _days_since(iso_str: str) -> Optional[int]:
    if not iso_str:
        return None
    try:
        dt = datetime.datetime.fromisoformat(str(iso_str).replace("Z", "+00:00"))
        now = datetime.datetime.now(datetime.timezone.utc)
        return max(0, (now - dt).days)
    except Exception:
        return None


def _month_abbr() -> str:
    return {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
            7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"
            }[datetime.date.today().month]


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

def extract_all_signals(
    trigger: dict,
    merchant: dict,
    category: dict,
    customer: Optional[dict] = None,
) -> List[Signal]:
    """
    Extracts EVERY parameter from all 4 data sources as a Signal.
    Nothing skipped — strength determines whether it reaches the LLM.
    """
    sigs: List[Signal] = []

    # ──────────────────────────────────────
    # 1. TRIGGER SIGNALS
    # ──────────────────────────────────────
    kind       = trigger.get("kind", "")
    scope      = trigger.get("scope", "merchant")
    urgency    = trigger.get("urgency", 1)
    expires_at = trigger.get("expires_at", "")
    supp_key   = trigger.get("suppression_key", "")
    payload    = trigger.get("payload", {})

    sigs.append(Signal(
        name="trigger_kind", value=kind, strength=5,
        dimensions=["trigger_relevance"],
        signal_type="MANDATORY", position="HOOK",
        usage_hint=f"Entire message framed around trigger kind='{kind}'",
    ))
    sigs.append(Signal(
        name="trigger_scope", value=scope, strength=5,
        dimensions=["merchant_fit", "trigger_relevance"],
        signal_type="MANDATORY", position="METADATA",
        usage_hint=(
            "scope=customer → send_as=merchant_on_behalf, warm personal tone, customer name in hook; "
            "scope=merchant → send_as=vera, data-led hook"
        ),
    ))

    urgency_desc = {
        1: "soft — no pressure, curiosity/opportunity framing, max 3 sentences",
        2: "mild — 'this week' framing, no hard deadline",
        3: "moderate — 'this month' window, time matters",
        4: "high — exact date anchor required, 4-5 sentences",
        5: "critical — URGENT, immediate, mention exact consequence of delay",
    }.get(urgency, "")
    sigs.append(Signal(
        name="trigger_urgency", value=urgency, strength=urgency,
        dimensions=["trigger_relevance", "engagement_compulsion"],
        signal_type="MANDATORY", position="BODY",
        usage_hint=f"Urgency {urgency}/5: {urgency_desc}",
    ))

    days_exp = _days_until(expires_at)
    if days_exp is not None:
        exp_str = 5 if days_exp <= 3 else 4 if days_exp <= 7 else 3 if days_exp <= 14 else 2
        sigs.append(Signal(
            name="trigger_expires_at", value=expires_at, strength=exp_str,
            dimensions=["trigger_relevance"],
            signal_type="MANDATORY" if exp_str >= 4 else "INFORMATIVE",
            position="BODY",
            usage_hint=f"Expires in {days_exp} days — {'URGENT deadline' if exp_str >= 4 else 'timing context'}",
        ))

    sigs.append(Signal(
        name="trigger_suppression_key", value=supp_key, strength=1,
        dimensions=[], signal_type="CONTEXT", position="METADATA",
        usage_hint="Copy verbatim to suppression_key in output JSON",
    ))

    # Payload: hard deadline
    deadline_iso = payload.get("deadline_iso", "")
    if deadline_iso:
        days_dl = _days_until(deadline_iso) or 999
        dl_str = 5 if days_dl <= 30 else 4 if days_dl <= 90 else 3
        sigs.append(Signal(
            name="payload_deadline_iso", value=str(deadline_iso)[:10], strength=dl_str,
            dimensions=["trigger_relevance", "engagement_compulsion"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"HARD DEADLINE: {str(deadline_iso)[:10]} ({days_dl} days away) — use EXACT date as 'why now'",
        ))

    # Payload: stock runs out (refill)
    stock_out = payload.get("stock_runs_out_iso", "")
    if stock_out:
        days_st = _days_until(stock_out)
        st_str = 5 if (days_st is not None and days_st <= 5) else 4
        sigs.append(Signal(
            name="payload_stock_runs_out", value=str(stock_out)[:10], strength=st_str,
            dimensions=["trigger_relevance", "engagement_compulsion"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Stock runs out {str(stock_out)[:10]} — this IS the urgency anchor, name the date explicitly",
        ))

    # Payload: molecule list
    molecules = payload.get("molecule_list", [])
    if molecules:
        sigs.append(Signal(
            name="payload_molecule_list", value=molecules, strength=5,
            dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Name specific medicines: {', '.join(molecules)} — never say 'your medicines', say them by name",
        ))

    # Payload: delivery address saved
    if payload.get("delivery_address_saved"):
        sigs.append(Signal(
            name="payload_delivery_saved", value=True, strength=4,
            dimensions=["engagement_compulsion"],
            signal_type="MANDATORY", position="CTA",
            usage_hint="Delivery address already saved → offer home delivery, 'aapko aana bhi nahi padega'",
        ))

    # Payload: last refill
    last_refill = payload.get("last_refill", "")
    if last_refill:
        dr = _days_since(last_refill)
        sigs.append(Signal(
            name="payload_last_refill", value=last_refill, strength=3,
            dimensions=["specificity"], signal_type="INFORMATIVE", position="HOOK",
            usage_hint=f"Last refill: {last_refill} ({dr} days ago) — refill gap = {dr} days",
        ))

    # Payload: festival
    festival_name = payload.get("festival") or payload.get("name") or payload.get("event", "")
    if festival_name:
        sigs.append(Signal(
            name="payload_festival_name", value=festival_name, strength=5,
            dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Festival: '{festival_name}' — name it explicitly, do NOT say 'upcoming festival'",
        ))
    elif kind == "festival_upcoming":
        sigs.append(Signal(
            name="payload_festival_placeholder", value="placeholder", strength=1,
            dimensions=[], signal_type="CONTEXT", position="METADATA",
            usage_hint="No festival name in payload — use category seasonal + trend signals instead; NEVER invent festival name/date",
        ))

    # Payload: days until event
    days_event = payload.get("days_until") or payload.get("days_remaining")
    if days_event:
        ev_str = 5 if int(days_event) <= 7 else 4 if int(days_event) <= 14 else 3
        sigs.append(Signal(
            name="payload_days_until", value=int(days_event), strength=ev_str,
            dimensions=["trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Only {days_event} days until event — use exact count: '{days_event} din bache hain'",
        ))

    # Payload: top_item_id (regulation, research)
    top_item_id = payload.get("top_item_id", "")
    if top_item_id:
        sigs.append(Signal(
            name="payload_top_item_id", value=top_item_id, strength=5,
            dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="BODY",
            usage_hint=f"Digest item '{top_item_id}' — look up in category.digest, use its title + actionable",
        ))

    # Payload: active_planning_intent
    intent_topic = payload.get("intent_topic", "")
    if intent_topic:
        sigs.append(Signal(
            name="payload_intent_topic", value=intent_topic, strength=5,
            dimensions=["trigger_relevance", "merchant_fit"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Merchant planning: '{intent_topic}' — advance this, do NOT re-ask what they want",
        ))
    last_merch_msg = payload.get("merchant_last_message", "")
    if last_merch_msg:
        sigs.append(Signal(
            name="payload_merchant_last_msg", value=last_merch_msg, strength=5,
            dimensions=["trigger_relevance", "merchant_fit"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f'Merchant said: "{last_merch_msg}" — reference verbatim, move to execution',
        ))

    # Payload: competitor
    comp_name = payload.get("competitor_name", "")
    comp_dist = payload.get("distance_km") or payload.get("distance", "")
    comp_dir  = payload.get("direction", "")
    their_offer = payload.get("their_offer", "")
    opened_date = payload.get("opened_date", "")
    if comp_name or comp_dist:
        sigs.append(Signal(
            name="payload_competitor", strength=5,
            value={"name": comp_name, "distance_km": comp_dist, "direction": comp_dir, "their_offer": their_offer},
            dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Competitor '{comp_name}' opened {comp_dist}km {comp_dir}" +
                       (f", offering: {their_offer}" if their_offer else "") +
                       " — lead with this market intelligence",
        ))

    # Payload: dormant_with_vera
    days_inactive = payload.get("days_since_last_merchant_message", 0)
    if days_inactive:
        d_str = 5 if days_inactive >= 60 else 4 if days_inactive >= 30 else 3
        sigs.append(Signal(
            name="payload_days_inactive", value=days_inactive, strength=d_str,
            dimensions=["trigger_relevance"], signal_type="MANDATORY", position="HOOK",
            usage_hint=f"{days_inactive} days since merchant last replied — lead with this inactivity gap, reference last_topic",
        ))
    last_topic = payload.get("last_topic", "")
    if last_topic:
        sigs.append(Signal(
            name="payload_last_topic", value=last_topic, strength=3,
            dimensions=["merchant_fit"], signal_type="INFORMATIVE", position="HOOK",
            usage_hint=f"Last conversation topic: '{last_topic}' — reference to show continuity",
        ))

    # Payload: recall_due slots + service + price
    recall_service = payload.get("service") or payload.get("service_name", "")
    recall_months  = payload.get("months_since_last_visit") or payload.get("elapsed_months", "")
    recall_slots   = payload.get("available_slots", [])
    recall_price   = payload.get("service_price") or payload.get("price", "")
    if recall_service:
        sigs.append(Signal(
            name="payload_recall_service",
            value={"service": recall_service, "months": recall_months, "price": recall_price},
            strength=5, dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Service due: {recall_service} ({recall_months} months) @ {recall_price} — name all 3",
        ))
    if recall_slots:
        slot_labels = [s.get("label", "") for s in recall_slots[:2] if s.get("label")]
        sigs.append(Signal(
            name="payload_recall_slots", value=recall_slots[:2], strength=5,
            dimensions=["engagement_compulsion", "specificity"],
            signal_type="MANDATORY", position="CTA",
            usage_hint="Offer EXACTLY these slots: {} — 'Reply 1 for {}, 2 for {}'".format(slot_labels, slot_labels[0] if slot_labels else "slot1", slot_labels[1] if len(slot_labels) > 1 else "slot2"),
        ))

    # Payload: appointment_tomorrow
    appt_time = payload.get("appointment_time") or payload.get("time", "")
    appt_svc  = payload.get("service", "")
    if appt_time:
        sigs.append(Signal(
            name="payload_appointment",
            value={"time": appt_time, "service": appt_svc},
            strength=5, dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Appointment: {appt_svc} at {appt_time} — confirm exactly this booking",
        ))

    # Payload: trial_followup
    trial_date = payload.get("trial_date", "")
    trial_sessions = payload.get("next_session_options", [])
    if trial_date:
        sigs.append(Signal(
            name="payload_trial_date", value=trial_date, strength=4,
            dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Trial done: {trial_date} — follow up while experience fresh",
        ))
    if trial_sessions:
        labels = [s.get("label", "") for s in trial_sessions[:2] if s.get("label")]
        if labels:
            sigs.append(Signal(
                name="payload_trial_slots", value=labels, strength=5,
                dimensions=["specificity", "engagement_compulsion"],
                signal_type="MANDATORY", position="CTA",
                usage_hint=f"Next session: {labels} — offer these exact labels",
            ))

    # Payload: wedding_package_followup
    wedding_date    = payload.get("wedding_date", "")
    days_to_wedding = payload.get("days_to_wedding", "")
    next_step_win   = payload.get("next_step_window_open", "")
    if wedding_date:
        sigs.append(Signal(
            name="payload_wedding",
            value={"date": wedding_date, "days": days_to_wedding},
            strength=5, dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Wedding: {wedding_date} ({days_to_wedding} days) — time pressure anchor",
        ))
    if next_step_win:
        sigs.append(Signal(
            name="payload_next_step_window", value=next_step_win, strength=4,
            dimensions=["trigger_relevance", "engagement_compulsion"],
            signal_type="MANDATORY", position="BODY",
            usage_hint=f"Next step window: '{next_step_win}' — name this program explicitly",
        ))

    # Payload: gbp_unverified
    uplift_pct = payload.get("estimated_uplift_pct", 0)
    verif_path = payload.get("verification_path", "")
    if uplift_pct:
        sigs.append(Signal(
            name="payload_gbp_uplift", value=uplift_pct, strength=4,
            dimensions=["specificity", "engagement_compulsion"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Verification → +{int(uplift_pct*100)}% profile views — lead with this gain number",
        ))
    if verif_path:
        sigs.append(Signal(
            name="payload_verification_path", value=verif_path, strength=3,
            dimensions=["engagement_compulsion"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"Verification method: {verif_path} — low effort, name it explicitly",
        ))

    # Payload: winback_eligible
    days_since_exp = payload.get("days_since_expiry", 0)
    perf_dip_pct   = payload.get("perf_dip_pct", 0)
    lapsed_added   = payload.get("lapsed_customers_added_since_expiry", 0)
    if days_since_exp:
        sigs.append(Signal(
            name="payload_winback",
            value={"days": days_since_exp, "dip_pct": perf_dip_pct, "lapsed_added": lapsed_added},
            strength=4, dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Lapsed {days_since_exp} days | perf down {abs((perf_dip_pct or 0)*100):.0f}% | {lapsed_added} new lapsed customers",
        ))

    # Payload: perf_dip / perf_spike from trigger
    delta_pct_trg    = payload.get("delta_pct", 0)
    likely_driver_trg = payload.get("likely_driver", "")
    if delta_pct_trg:
        sigs.append(Signal(
            name="payload_perf_delta",
            value={"delta_pct": delta_pct_trg, "driver": likely_driver_trg},
            strength=5, dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Perf change: {delta_pct_trg*100:.0f}% | driver: '{likely_driver_trg}' — use exact %",
        ))

    # Payload: milestone
    ms_metric = payload.get("metric", "")
    ms_value  = payload.get("value") or payload.get("count", "")
    ms_peer   = payload.get("peer_avg", "")
    if ms_metric and ms_value:
        sigs.append(Signal(
            name="payload_milestone",
            value={"metric": ms_metric, "value": ms_value, "peer_avg": ms_peer},
            strength=5, dimensions=["specificity", "trigger_relevance"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Milestone: {ms_metric}={ms_value} (peer avg: {ms_peer}) — celebrate the specific number",
        ))

    # Payload: category_seasonal trends
    cat_season_trends = payload.get("trends", [])
    if cat_season_trends:
        sigs.append(Signal(
            name="payload_seasonal_trends", value=cat_season_trends[:3], strength=4,
            dimensions=["trigger_relevance", "specificity"],
            signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Seasonal demand: {cat_season_trends[:3]} — name top 2",
        ))

    # ──────────────────────────────────────
    # 2. MERCHANT SIGNALS
    # ──────────────────────────────────────
    identity   = merchant.get("identity", {})
    perf       = merchant.get("performance", {})
    offers     = merchant.get("offers", [])
    sub        = merchant.get("subscription", {})
    conv_hist  = merchant.get("conversation_history", [])
    m_signals  = merchant.get("signals", [])
    cust_agg   = merchant.get("customer_aggregate", {})
    reviews    = merchant.get("review_themes", [])

    # Owner name — salutation
    owner = identity.get("owner_first_name", "")
    if owner:
        sigs.append(Signal(
            name="merchant_owner_name", value=owner, strength=5,
            dimensions=["merchant_fit"], signal_type="MANDATORY", position="HOOK",
            usage_hint=f"Open with '{owner}' (check category voice for salutation format: Dr./Hi/etc.)",
        ))

    # Locality + city
    locality = identity.get("locality", "")
    city     = identity.get("city", "")
    if locality:
        sigs.append(Signal(
            name="merchant_locality", value=f"{locality}, {city}", strength=5,
            dimensions=["merchant_fit", "specificity"],
            signal_type="MANDATORY", position="BODY",
            usage_hint=f"Reference '{locality}' in peer comparisons ('{locality} ke gyms', '{locality} clinics')",
        ))

    # Languages — CRITICAL VOICE SIGNAL
    langs    = identity.get("languages", ["en"])
    has_hi   = "hi" in langs
    has_te   = "te" in langs
    has_mr   = "mr" in langs
    lang_hint = (
        "HINGLISH CODE-MIX: English data/numbers → Hindi action verbs → Hindi CTA. "
        "Key phrases: 'abhi', 'iss hafte', 'batao', 'chalega', 'karte hain'. "
        "NEVER pure English for Hindi speaker — score penalty." if has_hi else
        "Telugu: sprinkle 'mee profile', 'cheyandi', 'avunu'." if has_te else
        "Marathi: sprinkle 'karūya', 'sangā', 'chalel ka?'." if has_mr else
        "Pure English — no Hindi/regional forced."
    )
    sigs.append(Signal(
        name="merchant_language_profile", value=langs, strength=5,
        dimensions=["merchant_fit", "category_fit"],
        signal_type="MANDATORY", position="VOICE",
        usage_hint=f"MERCHANT LANGUAGE {langs}: {lang_hint}",
    ))

    # Established year — trust signal
    est_year = identity.get("established_year")
    if est_year:
        years = datetime.date.today().year - est_year
        sigs.append(Signal(
            name="merchant_established_year", value=est_year, strength=2,
            dimensions=["merchant_fit"], signal_type="CONTEXT", position="BODY",
            usage_hint=f"Established {est_year} ({years} years) — trust signal for compliance/quality messages",
        ))

    # Subscription
    sub_status = sub.get("status", "")
    sub_days   = sub.get("days_remaining")
    sub_plan   = sub.get("plan", "")
    if sub_status:
        sub_str = 4 if (sub_days and sub_days <= 14) else 3 if (sub_days and sub_days <= 30) else 2
        sigs.append(Signal(
            name="merchant_subscription", value={"status": sub_status, "days": sub_days, "plan": sub_plan},
            strength=sub_str, dimensions=["trigger_relevance"],
            signal_type="INFORMATIVE" if sub_str < 4 else "MANDATORY",
            position="BODY",
            usage_hint=f"Subscription: {sub_plan} {sub_status}, {sub_days} days remaining",
        ))

    # Performance metrics
    views    = perf.get("views", 0) or 0
    calls    = perf.get("calls", 0) or 0
    ctr_raw  = perf.get("ctr", 0) or 0
    leads    = perf.get("leads", 0) or 0
    dirs     = perf.get("directions", 0) or 0
    delta_7d = perf.get("delta_7d", {})

    if views > 0 or calls > 0:
        raw_ctr = calls / views * 100 if views else 0
        sigs.append(Signal(
            name="merchant_performance_core",
            value={"views": views, "calls": calls, "raw_ctr_pct": round(raw_ctr, 2), "leads": leads, "directions": dirs},
            strength=5, dimensions=["specificity", "merchant_fit"],
            signal_type="MANDATORY", position="BODY",
            usage_hint=(
                f"Core 30d metrics: {views} views → {calls} calls ({raw_ctr:.2f}% CTR) | {leads} leads | {dirs} directions. "
                f"Use raw_ctr_pct NOT the ctr field ({ctr_raw}) in messages."
            ),
        ))

    # 7-day delta momentum
    vp = delta_7d.get("views_pct", 0) or 0
    cp = delta_7d.get("calls_pct", 0) or 0
    if abs(vp) > 0.03 or abs(cp) > 0.03:
        d7_str = 4 if abs(cp) > 0.15 else 3
        momentum_hint = (
            "Traffic growing but calls lagging — gap to close NOW" if vp > 0 and cp < vp else
            "Calls declining despite views — act urgently" if cp < -0.05 else
            "Both growing — capitalize momentum with offer" if vp > 0 and cp > 0 else
            "Views dropping — listing issue likely"
        )
        sigs.append(Signal(
            name="merchant_delta_7d",
            value={"views_pct": vp, "calls_pct": cp},
            strength=d7_str, dimensions=["specificity", "trigger_relevance"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"7d momentum: views {'+' if vp>0 else ''}{vp*100:.0f}% | calls {'+' if cp>0 else ''}{cp*100:.0f}% | {momentum_hint}",
        ))

    # Active offers
    active_offers = [o for o in offers if o.get("status") == "active"]
    expired_offers = [o for o in offers if o.get("status") != "active"]
    if active_offers:
        sigs.append(Signal(
            name="merchant_active_offers",
            value=[{"id": o["id"], "title": o["title"]} for o in active_offers],
            strength=4, dimensions=["specificity", "engagement_compulsion"],
            signal_type="INFORMATIVE", position="CTA",
            usage_hint=f"Active merchant offers (real — use exact title): {[o['title'] for o in active_offers]}",
        ))

    # Conversation history — continuity signal
    if conv_hist:
        last = conv_hist[-1]
        days_ago = _days_since(last.get("ts", "")) or 0
        ch_str = 4 if days_ago <= 7 else 3 if days_ago <= 30 else 2
        sigs.append(Signal(
            name="merchant_conversation_history",
            value=conv_hist[-2:], strength=ch_str,
            dimensions=["merchant_fit", "trigger_relevance"],
            signal_type="INFORMATIVE", position="HOOK",
            usage_hint=f"Last Vera conversation ({days_ago}d ago): merchant said '{last.get('body','')[:80]}' — reference if relevant",
        ))

    # Pre-computed signals array
    for sig_str in m_signals:
        ms_str = 4 if any(x in sig_str for x in ["high_risk", "above_peer", "compliance"]) else 3
        sigs.append(Signal(
            name=f"merchant_flag_{sig_str}", value=sig_str, strength=ms_str,
            dimensions=["specificity", "merchant_fit"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"Platform signal: '{sig_str}'",
        ))

    # Customer aggregate
    lapsed_180    = cust_agg.get("lapsed_180d_plus", 0) or 0
    retention_pct = cust_agg.get("retention_6mo_pct", 0) or 0
    high_risk_cnt = cust_agg.get("high_risk_adult_count", 0) or 0
    chronic_cnt   = cust_agg.get("chronic_rx_count", 0) or 0
    repeat_pct    = cust_agg.get("repeat_customer_pct", 0) or 0

    if lapsed_180 > 0:
        sigs.append(Signal(
            name="merchant_lapsed_customers", value=lapsed_180, strength=3,
            dimensions=["specificity"], signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"{lapsed_180} customers lapsed 180+ days — reactivation opportunity",
        ))
    if high_risk_cnt > 0:
        sigs.append(Signal(
            name="merchant_high_risk_adults", value=high_risk_cnt, strength=4,
            dimensions=["specificity", "trigger_relevance"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"{high_risk_cnt} high-risk adults — connect to research/recall/compliance signals",
        ))
    if chronic_cnt > 0:
        sigs.append(Signal(
            name="merchant_chronic_rx_count", value=chronic_cnt, strength=3,
            dimensions=["specificity"], signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"{chronic_cnt} chronic Rx patients — refill reminder = high-retention play",
        ))

    # Review themes
    for rt in reviews:
        theme     = rt.get("theme", "")
        sentiment = rt.get("sentiment", "")
        count     = rt.get("occurrences_30d", 0)
        quote     = rt.get("common_quote", "")
        r_str = 4 if count >= 5 else 3 if count >= 3 else 2
        sigs.append(Signal(
            name=f"merchant_review_{theme}",
            value={"theme": theme, "sentiment": sentiment, "count": count, "quote": quote},
            strength=r_str, dimensions=["specificity", "merchant_fit"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"Review trend: '{theme}' {sentiment} × {count} reviews" + (f' — "{quote}"' if quote else ""),
        ))

    # ──────────────────────────────────────
    # 3. CATEGORY SIGNALS
    # ──────────────────────────────────────
    cat_voice   = category.get("voice", {})
    peer        = category.get("peer_stats", {})
    cat_digest  = category.get("digest", [])
    cat_offers  = category.get("offer_catalog", [])
    cat_seasonal = category.get("seasonal_beats", [])
    cat_trends  = category.get("trend_signals", [])
    cat_slug    = category.get("slug", "")

    # Voice — most critical category signal
    sigs.append(Signal(
        name="category_voice_profile",
        value={
            "tone": cat_voice.get("tone", ""),
            "register": cat_voice.get("register", ""),
            "code_mix": cat_voice.get("code_mix", ""),
            "vocab_allowed": cat_voice.get("vocab_allowed", [])[:8],
            "vocab_taboo": cat_voice.get("vocab_taboo", []),
            "salutation_examples": cat_voice.get("salutation_examples", []),
        },
        strength=5, dimensions=["category_fit"],
        signal_type="MANDATORY", position="VOICE",
        usage_hint=(
            f"VOICE [{cat_slug}]: tone={cat_voice.get('tone')} | register={cat_voice.get('register')} | "
            f"TABOO WORDS (never use): {cat_voice.get('vocab_taboo', [])} | "
            f"salutation format: {cat_voice.get('salutation_examples', [])}"
        ),
    ))

    # Peer stats — benchmark for gap/loss framing
    peer_calls = peer.get("avg_calls_30d", 0) or 0
    peer_views = peer.get("avg_views_30d", 0) or 0
    peer_ctr   = peer.get("avg_ctr", 0) or 0
    if peer_calls or peer_views:
        gap_calls = max(0, peer_calls - calls)
        weekly_loss = gap_calls / 4
        sigs.append(Signal(
            name="category_peer_stats", value=peer, strength=5,
            dimensions=["specificity", "merchant_fit"],
            signal_type="MANDATORY", position="BODY",
            usage_hint=(
                f"Peer benchmark: {peer_calls:.0f} calls/mo | {peer_views:.0f} views/mo | {peer_ctr*100:.1f}% CTR | "
                + (f"GAP: {gap_calls:.0f} calls/mo missing (~{weekly_loss:.0f}/week going to competitors)" if gap_calls > 0
                   else "ABOVE PEER — frame as advantage to protect")
            ),
        ))

    # Conversion benchmarks
    trial_to_paid = peer.get("trial_to_paid_pct", 0)
    monthly_churn = peer.get("monthly_churn_pct", 0)
    if trial_to_paid:
        sigs.append(Signal(
            name="category_trial_to_paid", value=trial_to_paid, strength=3,
            dimensions=["engagement_compulsion"], signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"Industry trial-to-paid: {int(trial_to_paid*100)}% — '1st contact = {int(trial_to_paid*100)}% conversion'",
        ))
    if monthly_churn:
        sigs.append(Signal(
            name="category_monthly_churn", value=monthly_churn, strength=3,
            dimensions=["engagement_compulsion"], signal_type="INFORMATIVE", position="BODY",
            usage_hint=f"Monthly churn: {int(monthly_churn*100)}% — backs up irreversible loss framing with real data",
        ))

    # Offer catalog — monetization (judge wants real prices, not generic "offer")
    new_user_offers = [o for o in cat_offers if o.get("audience") in ("new_user", "all")][:4]
    if new_user_offers:
        sigs.append(Signal(
            name="category_offer_catalog", value=new_user_offers, strength=4,
            dimensions=["specificity", "engagement_compulsion"],
            signal_type="INFORMATIVE", position="CTA",
            usage_hint=(
                f"Real catalog offers — use EXACT title+price in L5 action (not generic): "
                + " | ".join(o["title"] for o in new_user_offers)
            ),
        ))

    # Digest items
    digest_strength_map = {
        "compliance": 5, "alert": 5, "research": 4,
        "trend": 4, "compete": 4, "supply": 4,
        "seasonal": 3, "tech": 3,
    }
    for d in cat_digest:
        d_kind = d.get("kind", "")
        d_str  = digest_strength_map.get(d_kind, 2)
        if d.get("id") == top_item_id:
            d_str = 5  # boost: this is the trigger item
        sig_type = "MANDATORY" if d.get("id") == top_item_id else "INFORMATIVE"
        sigs.append(Signal(
            name=f"category_digest_{d.get('id', d_kind)}",
            value=d, strength=d_str,
            dimensions=["specificity", "category_fit"],
            signal_type=sig_type, position="BODY",
            usage_hint=(
                f"Digest [{d_kind}]: {d.get('title', '')} | "
                f"actionable: {d.get('actionable', '')} | "
                + ("USE VERBATIM — this is the trigger item" if d.get("id") == top_item_id
                   else f"{'USE — market intelligence, zero fabrication risk' if d_str >= 4 else 'background'}")
            ),
        ))

    # Seasonal beats — current month window
    cur_month = _month_abbr()
    for beat in cat_seasonal:
        months_in = [x.strip() for x in beat.get("month_range", "").replace("-", ",").split(",")]
        in_window = cur_month in months_in
        beat_str  = 4 if in_window else 1
        if in_window:
            sigs.append(Signal(
                name=f"category_seasonal_{beat['month_range'].replace('-','_')}",
                value=beat, strength=beat_str,
                dimensions=["trigger_relevance", "specificity"],
                signal_type="INFORMATIVE", position="BODY",
                usage_hint=f"CURRENT SEASONAL WINDOW ({beat['month_range']}): {beat['note']} — 'why NOW' anchor",
            ))

    # Trend signals — demand (sorted strongest first)
    for t in sorted(cat_trends, key=lambda x: x.get("delta_yoy", 0), reverse=True)[:5]:
        t_pct = t.get("delta_yoy", 0)
        t_str = 5 if t_pct >= 0.4 else 4 if t_pct >= 0.2 else 3 if t_pct >= 0.1 else 2
        sigs.append(Signal(
            name=f"category_trend_{t['query'].replace(' ','_')}",
            value=t, strength=t_str,
            dimensions=["specificity", "trigger_relevance", "engagement_compulsion"],
            signal_type="INFORMATIVE", position="BODY",
            usage_hint=(
                f"DEMAND: '{t['query']}' +{int(t_pct*100)}% YoY ({t.get('segment_age','all')} age) — "
                f"tie L5 action + L6 outcome to this signal; zero fabrication risk"
            ),
        ))

    # Patient content library (background only)
    for pc in category.get("patient_content_library", [])[:2]:
        sigs.append(Signal(
            name=f"category_content_{pc.get('id', '')}", value=pc, strength=1,
            dimensions=[], signal_type="CONTEXT", position="BODY",
            usage_hint=f"Content template available: '{pc.get('title','')}' — can be offered as value-add",
        ))

    # ──────────────────────────────────────
    # 4. CUSTOMER SIGNALS (customer-scope only)
    # ──────────────────────────────────────
    if customer:
        cx    = customer.get("identity", {})
        rel   = customer.get("relationship", {})
        pref  = customer.get("preferences", {})
        cons  = customer.get("consent", {})
        state = customer.get("state", "")

        cust_name = cx.get("name", "")
        if cust_name:
            sigs.append(Signal(
                name="customer_name", value=cust_name, strength=5,
                dimensions=["merchant_fit", "specificity"],
                signal_type="MANDATORY", position="HOOK",
                usage_hint=f"Address customer as '{cust_name}' — use in opening (not merchant name)",
            ))

        # Customer language pref — OVERRIDES merchant language for customer-facing
        lang_pref = cx.get("language_pref", "en")
        cust_lang_hint = (
            "CUSTOMER PREFERS HINDI — message must be in Hinglish regardless of merchant language" if lang_pref == "hi" else
            "Customer prefers English — use English primarily"
        )
        sigs.append(Signal(
            name="customer_language_pref", value=lang_pref, strength=5,
            dimensions=["merchant_fit", "category_fit"],
            signal_type="MANDATORY", position="VOICE",
            usage_hint=f"CUSTOMER LANGUAGE: '{lang_pref}' — {cust_lang_hint}. OVERRIDES merchant language preference.",
        ))

        # Senior citizen
        is_senior = cx.get("senior_citizen", False)
        age_band  = cx.get("age_band", "")
        if is_senior:
            sigs.append(Signal(
                name="customer_senior", value={"senior": True, "age_band": age_band}, strength=4,
                dimensions=["merchant_fit", "engagement_compulsion"],
                signal_type="MANDATORY", position="CTA",
                usage_hint="Senior citizen — mention 'Senior Citizen 15% OFF' if active; clear simple language; avoid jargon",
            ))

        # Channel — who actually reads the message
        channel = pref.get("channel", "")
        if channel == "whatsapp_via_son":
            sigs.append(Signal(
                name="customer_channel_via_son", value=channel, strength=4,
                dimensions=["merchant_fit"], signal_type="MANDATORY", position="VOICE",
                usage_hint="Message goes to patient's SON — message should be clear for intermediary; can mention 'papa ji ke liye'",
            ))

        # Last visit — recency
        last_visit = rel.get("last_visit", "")
        if last_visit:
            days_lapsed = _days_since(last_visit) or 0
            lv_str = 5 if days_lapsed >= 180 else 4 if days_lapsed >= 90 else 3 if days_lapsed >= 30 else 2
            sigs.append(Signal(
                name="customer_last_visit",
                value={"date": last_visit, "days_ago": days_lapsed},
                strength=lv_str, dimensions=["trigger_relevance", "specificity"],
                signal_type="MANDATORY" if kind in ("recall_due", "customer_lapsed_hard", "customer_lapsed_soft", "chronic_refill_due") else "INFORMATIVE",
                position="HOOK",
                usage_hint=f"Last visit: {last_visit} ({days_lapsed} days ago)",
            ))

        # Chronic conditions — specificity
        conditions = rel.get("chronic_conditions", [])
        if conditions:
            sigs.append(Signal(
                name="customer_chronic_conditions", value=conditions, strength=5,
                dimensions=["specificity", "trigger_relevance"],
                signal_type="MANDATORY", position="HOOK",
                usage_hint=f"Conditions: {conditions} — connect to molecules ({', '.join(molecules) if molecules else 'molecule_list'})",
            ))

        # Services received
        services = rel.get("services_received", [])
        if services:
            clean_services = [s for s in services if s != "..."][:3]
            sigs.append(Signal(
                name="customer_services_received", value=clean_services, strength=4,
                dimensions=["specificity", "merchant_fit"],
                signal_type="INFORMATIVE", position="HOOK",
                usage_hint=f"Service history: {clean_services} — reference for recall/lapsed context",
            ))

        # Lifetime value + visits
        ltv    = rel.get("lifetime_value", 0)
        visits = rel.get("visits_total", 0)
        if ltv or visits:
            sigs.append(Signal(
                name="customer_loyalty", value={"ltv": ltv, "visits": visits}, strength=3,
                dimensions=["merchant_fit"], signal_type="INFORMATIVE", position="BODY",
                usage_hint=f"Loyal: {visits} visits, ₹{ltv} LTV — warm retention tone, not cold marketing",
            ))

        # Preferred slots
        pref_slots = pref.get("preferred_slots", "")
        if pref_slots:
            sigs.append(Signal(
                name="customer_preferred_slots", value=pref_slots, strength=4,
                dimensions=["engagement_compulsion"],
                signal_type="MANDATORY" if kind in ("recall_due", "appointment_tomorrow", "chronic_refill_due") else "INFORMATIVE",
                position="CTA",
                usage_hint=f"Prefers: {pref_slots} — honor in slot suggestions or delivery timing",
            ))

        # Delivery address
        if pref.get("delivery_address") == "saved":
            sigs.append(Signal(
                name="customer_delivery_address_saved", value=True, strength=4,
                dimensions=["engagement_compulsion"],
                signal_type="MANDATORY", position="CTA",
                usage_hint="Delivery address saved — offer home delivery, 'ghar pe deliver kar denge'",
            ))

        # Reminder opt-in
        if pref.get("reminder_opt_in"):
            sigs.append(Signal(
                name="customer_reminder_opt_in", value=True, strength=2,
                dimensions=[], signal_type="CONTEXT", position="METADATA",
                usage_hint="Opted-in for reminders — message is welcome, not unsolicited",
            ))

        # Consent scope
        consent_scope = cons.get("scope", [])
        sigs.append(Signal(
            name="customer_consent_scope", value=consent_scope, strength=5,
            dimensions=["trigger_relevance"], signal_type="MANDATORY", position="METADATA",
            usage_hint=f"Allowed: {consent_scope} — ensure trigger type covered by consent",
        ))

        # State
        if state:
            sigs.append(Signal(
                name="customer_state", value=state, strength=3,
                dimensions=["trigger_relevance"], signal_type="INFORMATIVE", position="METADATA",
                usage_hint=f"Customer state: {state}",
            ))

    return sigs


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL FILTER + RANKER
# ─────────────────────────────────────────────────────────────────────────────

def filter_signals(signals: List[Signal]) -> dict:
    """
    Split into mandatory / top-informative / context.
    Deduplicates by name, sorts informative by strength descending.
    """
    seen = set()
    mandatory, informative, context = [], [], []
    for s in signals:
        if s.name in seen:
            continue
        seen.add(s.name)
        if s.signal_type == "MANDATORY":
            mandatory.append(s)
        elif s.signal_type == "INFORMATIVE":
            informative.append(s)
        else:
            context.append(s)

    informative_ranked = sorted(informative, key=lambda s: s.strength, reverse=True)[:15]
    return {
        "mandatory": mandatory,
        "informative": informative_ranked,
        "context": context,
        "all": signals,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIGNAL PROMPT BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_signal_prompt(filtered: dict, trigger: dict, merchant: dict, category: dict, customer=None) -> str:
    """
    Assembles structured signal-aware prompt from filtered signals.
    Grouped by position: VOICE → METADATA → HOOK → BODY → CTA
    """
    mandatory    = filtered["mandatory"]
    informative  = filtered["informative"]
    kind         = trigger.get("kind", "")
    urgency      = trigger.get("urgency", 1)

    def by_pos(lst, pos):
        return [s for s in lst if s.position == pos]

    lines = [
        "=" * 64,
        f"SIGNAL SPEC — {kind.upper()} (urgency {urgency}/5)",
        "=" * 64,
        "INSTRUCTIONS:",
        "  [MUST] = mandatory — every [MUST] signal must appear in the message",
        "  [USE]  = informative — use the top ones, skip if message exceeds length",
        "  Max 5 sentences (3 for urgency 1-2/5) | No fabrication outside signals",
        "=" * 64,
    ]

    # VOICE
    voice_sigs = by_pos(mandatory, "VOICE") + by_pos(informative, "VOICE")
    if voice_sigs:
        lines.append("\n🎤 VOICE (applies throughout — never explicit in message):")
        for s in voice_sigs:
            lines.append(f"  [MUST] {s.name}: {s.usage_hint}")

    # METADATA
    meta_sigs = by_pos(mandatory, "METADATA") + by_pos(informative, "METADATA")
    if meta_sigs:
        lines.append("\n⚙️  METADATA (routing):")
        for s in meta_sigs:
            lines.append(f"  [{s.signal_type[:4]}] {s.name}: {s.usage_hint}")

    # HOOK (sentence 1-2)
    hook_m = by_pos(mandatory, "HOOK")
    hook_i = by_pos(informative, "HOOK")[:2]
    if hook_m or hook_i:
        lines.append("\n🎯 HOOK — sentence 1-2 (loss/gap/event/name):")
        for s in hook_m:
            lines.append(f"  [MUST] str={s.strength} {s.name}: {s.usage_hint}")
        for s in hook_i:
            lines.append(f"  [USE]  str={s.strength} {s.name}: {s.usage_hint}")

    # BODY (sentences 2-4)
    body_m = by_pos(mandatory, "BODY")
    body_i = by_pos(informative, "BODY")[:6]
    if body_m or body_i:
        lines.append("\n📊 BODY — evidence + demand signal + WHY NOW (pick top 3):")
        for s in body_m:
            lines.append(f"  [MUST] str={s.strength} {s.name}: {s.usage_hint}")
        for s in body_i:
            lines.append(f"  [USE]  str={s.strength} {s.name}: {s.usage_hint}")

    # CTA (last sentence)
    cta_m = by_pos(mandatory, "CTA")
    cta_i = by_pos(informative, "CTA")[:3]
    if cta_m or cta_i:
        lines.append("\n📣 CTA — last sentence only:")
        for s in cta_m:
            lines.append(f"  [MUST] str={s.strength} {s.name}: {s.usage_hint}")
        for s in cta_i:
            lines.append(f"  [USE]  str={s.strength} {s.name}: {s.usage_hint}")

    lines.append("\n" + "=" * 64)
    lines.append("CTA FORMAT GUIDE:")
    lines.append("  Slot-based (recall/appointment): 'Reply 1 for [slot1], 2 for [slot2]'")
    lines.append("  Binary action: 'Say YES — [action], aapko kuch nahi karna, aur [signal-tied outcome]'")
    lines.append("  Open curiosity (curious_ask/dormant): question ending, not 'Say YES'")
    lines.append("OUTCOME RULE: L6 outcome must name WHY it works → tie to demand/offer/deadline signal")
    lines.append("  Good: 'PT demand +38% ke karan high-intent calls increase honge'")
    lines.append("  Bad:  'calls increase honge' (generic — engagement capped at 8)")
    lines.append("=" * 64)

    return "\n".join(lines)
