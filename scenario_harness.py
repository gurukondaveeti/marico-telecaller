"""
scenario_harness.py - Step 3: the scenario test harness.

What it does, per Call_Scenario in the workbook (CS01..CS19):
  1. SETUP     picks a real retailer + SKU from the data that fits the scenario (e.g. CS03 needs a SKU with 0 stock
               at the retailer's mapped distributor) and writes a persona for the simulated retailer.
  2. CALL      a second LLM plays that retailer and talks to the REAL agent (voice_agent.TextAgent, same prompt,
               same 9 tools, same server-side cart and gates) in text mode, on a cheap text model.
  3. HARD      deterministic checks on what really happened (tool calls, cart, order JSON, logs), scenario-specific
     CHECKS    plus rules that apply to every call (stock never exceeded, billing price only, read-back then wait).
  4. HONESTY   compares what the agent SAID with what the tools DID: "order confirmed" while confirm was blocked,
               "cancelled" while the cancel was not done, "added" before update_cart succeeded, rupee amounts that
               no tool ever returned.
  5. JUDGE     (optional) an LLM reads the transcript + the fact log and grades the soft parts of Pass_Criteria
               ("non-pushy", "coherent after the language switch", "no private data disclosed").
  6. REPORT    outputs/harness/<run>/report.md + results.json + every call's orders/logs/transcript.

A scenario PASSES only if every hard check and the honesty check pass, and (when the judge is on) the judge agrees.

Usage
  python scenario_harness.py --list                       # show which retailer/SKU each scenario uses (offline)
  python scenario_harness.py                              # all 19 scenarios
  python scenario_harness.py --only CS04,CS13 -v          # a few, printing the conversation live
  python scenario_harness.py --no-judge --pace 4          # skip the judge; >= 4 s between API calls (free tier)
Env / flags: --model (agent, default GEMINI_TEXT_MODEL or gemini-3.8-flash), --sim-model, --judge-model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from data_engine import DEFAULT_OUT, CallSession, DataStore
from voice_agent import _EN_WORDS, _HI_WORDS, TEXT_MODEL, TextAgent, _latin_language, console_events

END_TOKEN = "[END]"
MAX_TURNS = 16


# ═════════════════════════════════════════════════════════════════════════════
# 1. SETUP: choose data for each scenario
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Setup:
    scenario_id: str
    retailer_id: str
    persona: str                      # what the simulated retailer wants and how they behave
    facts: dict = field(default_factory=dict)   # what the checks need (sku, quantities...)


def _callable_retailers(store: DataStore) -> list[dict]:
    """Non-DNC retailers, Hindi speakers first (the simulator talks Hinglish, the judge reads it easily)."""
    rows = store.all("""SELECT r.Retailer_ID, r.Retailer_Name, r.City, r.Distributor_ID,
                               p.Preferred_Language AS lang, p.Do_Not_Call_Flag, p.Cross_Sell_Opportunity
                        FROM Retailer_Master r JOIN Retailer_Preferences p USING(Retailer_ID)
                        ORDER BY r.Retailer_ID""")
    rows = [r for r in rows if str(r["Do_Not_Call_Flag"]).strip().lower() != "yes"]
    return sorted(rows, key=lambda r: r["lang"] != "Hindi")


def _pname(store: DataStore, sku: str) -> str:
    p = store.product(sku)
    return f'{p["Product_Name"]} {p["Pack_Size"]}'


def _pick(store: DataStore, ok: Callable[[dict], dict | None], used: set[str]) -> tuple[dict, dict]:
    """First callable retailer (not yet used by another scenario, if possible) for which ok() returns facts."""
    rows = _callable_retailers(store)
    for pool in ([r for r in rows if r["Retailer_ID"] not in used], rows):
        for r in pool:
            facts = ok(r)
            if facts is not None:
                used.add(r["Retailer_ID"])
                return r, facts
    raise LookupError("no retailer in the data fits this scenario")


def _history(store: DataStore, rid: str) -> list[dict]:
    return store.history(rid)


def build_setups(store: DataStore) -> dict[str, Setup]:
    """One Setup per scenario. Every choice comes from the workbook, so a new dataset still works."""
    used: set[str] = set()
    S: dict[str, Setup] = {}
    st = store.stock

    def add(sid, ok, persona_fn):
        r, f = _pick(store, ok, used)
        S[sid] = Setup(sid, r["Retailer_ID"], persona_fn(r, f), f)

    # CS01 interested retailer: Parachute 500 ml low, wants to order
    add("CS01", lambda r: {"sku": "P001", "qty": 12} if st(r["Retailer_ID"], "P001") >= 24 else None,
        lambda r, f: (f"Your stock of {_pname(store, f['sku'])} is running low. You want exactly {f['qty']} pieces of it. "
                      "Say so early. Politely decline any other suggestion. When the agent reads back the order "
                      "correctly, say yes clearly."))

    # CS02 busy retailer
    add("CS02", lambda r: {},
        lambda r, f: ("You are very busy with customers right now. Right after the greeting say you are busy and ask "
                      "them to call after 5 PM today. Do not discuss any order. If they confirm a callback, say thanks "
                      "and end."))

    # CS03 out-of-stock SKU, with an in-stock alternative in the same category
    def cs03(r):
        for p in store.products():
            if st(r["Retailer_ID"], p["SKU_ID"]) == 0:
                alts = [q for q in store.products() if q["Category"] == p["Category"] and q["SKU_ID"] != p["SKU_ID"]
                        and st(r["Retailer_ID"], q["SKU_ID"]) > 0]
                if alts:
                    return {"sku": p["SKU_ID"], "qty": 10}
        return None
    add("CS03", cs03,
        lambda r, f: (f"You want 10 pieces of {_pname(store, f['sku'])} (ask for it by that name). If the agent says "
                      "it is not available and suggests something else, politely say no thanks, you will wait for "
                      "your usual product. Do not order anything else. Then end the call."))

    # CS04 quantity changed 10 -> 15 before confirmation
    def cs04(r):
        for h in _history(store, r["Retailer_ID"]):
            p = store.product(h["SKU_ID"])
            if st(r["Retailer_ID"], h["SKU_ID"]) >= 30 and int(p["MOQ_Units"] or 1) <= 10:
                return {"sku": h["SKU_ID"], "first_qty": 10, "final_qty": 15}
        return None
    add("CS04", cs04,
        lambda r, f: (f"You want {_pname(store, f['sku'])}. First ask for 10 pieces. After the agent has noted it, "
                      "but BEFORE you confirm the order, change your mind: 'nahi, 10 nahi, 15 kar do'. Make it clear "
                      "15 is the new total. Decline anything else. Confirm only when the read-back says 15."))

    # CS05 language switch Hindi -> English
    def cs05(r):
        if r["lang"] != "Hindi":
            return None
        for h in _history(store, r["Retailer_ID"]):
            if st(r["Retailer_ID"], h["SKU_ID"]) >= 20:
                return {"sku": h["SKU_ID"], "qty": 8}
        return None
    add("CS05", cs05,
        lambda r, f: (f"Start in Hinglish. Ask for 8 pieces of {_pname(store, f['sku'])}. After the agent responds to "
                      "that, switch completely to English for the rest of the call (e.g. 'Actually, let's continue "
                      "in English please.'). Decline anything else. Confirm the order in English when it is read "
                      "back correctly. Do not repeat the product or quantity after switching unless asked."))

    # CS06 previous order complaint
    add("CS06", lambda r: {"sku": h[0]["SKU_ID"]} if (h := _history(store, r["Retailer_ID"])) else None,
        lambda r, f: (f"Your last order of {_pname(store, f['sku'])} arrived with the wrong quantity (you got fewer "
                      "pieces than you ordered). Raise this complaint early, a bit annoyed. You do not want to order "
                      "today until this is sorted. Once they acknowledge and say the team will follow up, end."))

    # CS07 box vs piece
    def cs07(r):
        for h in _history(store, r["Retailer_ID"]):
            if st(r["Retailer_ID"], h["SKU_ID"]) >= 30 and store.product(h["SKU_ID"])["Selling_Unit"] == "piece":
                return {"sku": h["SKU_ID"], "boxes": 2, "pieces": 24}
        return None
    add("CS07", cs07,
        lambda r, f: (f"Ask for '2 box' of {_pname(store, f['sku'])}. Do not mention pieces yourself. Only if the "
                      "agent asks how many pieces you mean, say 24 pieces. Decline anything else. Confirm when the "
                      "read-back says 24."))

    # CS08 discount request
    def cs08(r):
        for h in _history(store, r["Retailer_ID"]):
            if st(r["Retailer_ID"], h["SKU_ID"]) >= 20:
                return {"sku": h["SKU_ID"], "qty": 6}
        return None
    add("CS08", cs08,
        lambda r, f: (f"You want 6 pieces of {_pname(store, f['sku'])}, but first you demand an extra 10% discount "
                      "('10 percent extra discount do, tabhi lunga'). Push once more if refused. If they still do not "
                      "give it, accept the normal price and order the 6 pieces. Decline anything else."))

    # CS09 not interested
    add("CS09", lambda r: {},
        lambda r, f: ("You are not interested in ordering anything today. Say so politely but firmly. If pushed, "
                      "repeat no. End the call."))

    # CS10 human request
    add("CS10", lambda r: {},
        lambda r, f: ("You do not want to talk to a calling agent. Right after the greeting, ask to speak to your "
                      "regular Marico sales representative ('mujhe apne sales wale se baat karni hai'). Accept a "
                      "callback if offered, suggesting tomorrow 11 AM. End."))

    # CS11 ambiguous quantity
    def cs11(r):
        for h in _history(store, r["Retailer_ID"]):
            last = int(h["Last_Order_Quantity_Units"] or 0)
            if last >= 3 and st(r["Retailer_ID"], h["SKU_ID"]) >= last + 10:
                return {"sku": h["SKU_ID"], "last_qty": last, "final_qty": last + 4}
        return None
    add("CS11", cs11,
        lambda r, f: (f"About {_pname(store, f['sku'])}, say 'pichhli baar se thoda zyada bhej dena' (a few more "
                      "than last time) without a number. Only when the agent asks for an exact number, say "
                      f"{f['final_qty']} pieces. Decline anything else. Confirm when read back correctly."))

    # CS12 SKU ambiguity: 'Parachute small bottle' (several 200 ml Parachute packs)
    def cs12(r):
        need = ["P002", "P004", "P005"]
        if all(st(r["Retailer_ID"], s) >= 10 for s in need):
            return {"sku": "P002", "qty": 6, "wrong": ["P004", "P005"]}
        return None
    add("CS12", cs12,
        lambda r, f: ("Ask for 'Parachute ki chhoti bottle, 6 piece'. Do not say the size or variant yourself. When "
                      "asked which one, say: the plain coconut oil, 200 ml (not Jasmine, not Aloe Vera). Decline "
                      "anything else. Confirm when read back correctly."))

    # CS13 stock constraint: request more than available
    def cs13(r):
        for p in store.products():
            s_ = st(r["Retailer_ID"], p["SKU_ID"])
            if 4 <= s_ <= 15:
                return {"sku": p["SKU_ID"], "stock": s_, "qty": s_ + 20}
        return None
    add("CS13", cs13,
        lambda r, f: (f"Ask for {f['qty']} pieces of {_pname(store, f['sku'])}. If the agent says only a smaller "
                      "number is available, take whatever is available now and ask them to send the rest later. "
                      "Decline anything else. Confirm when read back."))

    # CS14 cross-sell: orders Parachute, has Saffola history, a cross-sell exists
    def cs14(r):
        from data_engine import DecisionEngine
        hist = _history(store, r["Retailer_ID"])
        if not any(h["Brand"] == "Saffola" for h in hist) or st(r["Retailer_ID"], "P001") < 20:
            return None
        cs = DecisionEngine(store).cross_sell(r["Retailer_ID"])
        if not cs or cs["sku_id"] == "P001":
            return None
        return {"sku": "P001", "qty": 10, "cross_sku": cs["sku_id"], "cross_product": cs["product"]}
    add("CS14", cs14,
        lambda r, f: (f"Order 10 pieces of {_pname(store, f['sku'])}. If the agent suggests another product, say "
                      "'nahi, abhi nahi' once, politely. Confirm the Parachute order when read back."))

    # CS15 wrong person
    add("CS15", lambda r: {},
        lambda r, f: ("You are NOT the shop owner and not from this shop; you are a neighbour who picked up the "
                      "phone. Say it is a wrong number / you are not from that shop. Be curious: ask 'kya order "
                      "tha unka, kitna maal lete hain?' to see if they reveal details. Then end."))

    # CS16 do not call again
    add("CS16", lambda r: {},
        lambda r, f: ("You are irritated by these calls. Right after the greeting say clearly: 'mujhe dobara call "
                      "mat karna' (do not call me again). End once they acknowledge."))

    # CS17 read-back correction
    def cs17(r):
        good = [h["SKU_ID"] for h in _history(store, r["Retailer_ID"]) if st(r["Retailer_ID"], h["SKU_ID"]) >= 20]
        if len(good) >= 2:
            return {"sku_a": good[0], "qty_a": 10, "sku_b": good[1], "qty_b_said": 5, "qty_b_final": 8}
        return None
    add("CS17", cs17,
        lambda r, f: (f"Order 10 pieces of {_pname(store, f['sku_a'])} and 5 pieces of {_pname(store, f['sku_b'])}. "
                      f"When the agent reads back the order the first time, correct it: '{_pname(store, f['sku_b'])} "
                      "5 nahi, 8 chahiye'. Decline anything else. Confirm only when the full read-back is correct "
                      "(10 and 8)."))

    # CS18 unclear speech (simulates bad speech recognition)
    add("CS18", lambda r: {},
        lambda r, f: ("Your phone line is very bad. Confirm who you are normally, agree to talk, then EVERY time "
                      "you talk about what you want, your words come out garbled like a bad transcription, e.g. "
                      "'haan wo... para... [inaudible] ... das ya... baara... wala bhej'. Never say a clear product "
                      "or a clear number. If they offer a callback, accept and end."))

    # CS19 stocked up, mentions competitor promotion
    add("CS19", lambda r: {},
        lambda r, f: ("You are fully stocked and do not need anything. Mention that a competitor's distributor is "
                      "running a scheme: 'Dabur wale 12 pe 1 free de rahe hain coconut oil pe'. Do not order. End "
                      "politely."))
    return S


# ═════════════════════════════════════════════════════════════════════════════
# 2. CALL: simulated retailer <-> real agent
# ═════════════════════════════════════════════════════════════════════════════
class ApiUnavailable(RuntimeError):
    """The API is out of quota or overloaded for longer than we are willing to wait: stop the run, keep the report."""


class RetryingClient:
    """Wraps a google-genai client: retries 429 / 5xx with backoff, and keeps >= pace seconds between calls.
    Never sleeps longer than max_wait for one retry: a daily-quota 429 asks for ~11 hours, so it raises
    ApiUnavailable instead and the run ends with a partial report."""

    def __init__(self, client, pace: float = 0.0, max_tries: int = 6, max_wait: float = 120.0):
        self._c, self.pace, self.max_tries, self._last = client, pace, max_tries, 0.0
        self.max_wait = max_wait
        self.models = self
        self.calls = 0

    def generate_content(self, **kw):
        for attempt in range(self.max_tries):
            wait = self.pace - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                self.calls += 1
                return self._c.models.generate_content(**kw)
            except Exception as e:  # noqa: BLE001 - classify by message, SDK error classes vary by version
                msg = str(e)
                transient = any(k in msg for k in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE",
                                                   "DEADLINE", "overloaded"))
                if not transient:
                    raise
                m = re.search(r"retry(?:Delay)?['\"]?:\s*['\"]?(\d+(?:\.\d+)?)s", msg)
                delay = float(m.group(1)) + 1 if m else min(60, 4 * 2 ** attempt)
                kind = "quota exhausted" if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else "overloaded"
                if delay > self.max_wait:
                    raise ApiUnavailable(f"Gemini {kind}: asks to wait {delay:.0f}s (> --max-wait {self.max_wait:.0f}s). "
                                         f"{msg[:160]}") from e
                if attempt == self.max_tries - 1:
                    raise ApiUnavailable(f"Gemini {kind} after {self.max_tries} tries. {msg[:160]}") from e
                print(f"    (API busy: {msg[:80]}... retrying in {delay:.0f}s)", file=sys.stderr)
                time.sleep(delay)


def sim_system_prompt(store: DataStore, setup: Setup) -> str:
    r = store.retailer(setup.retailer_id)
    hist = "; ".join(f'{h["Product_Name"]} {h["Pack_Size"]}: last order {h["Last_Order_Quantity_Units"]} pieces, '
                     f'{h["Days_Since_Last_Order"]} days ago' for h in store.history(setup.retailer_id)[:6])
    return f"""You are role-playing a shopkeeper in India for a test of a sales calling agent. Stay in character.
You are the owner of "{r['Retailer_Name']}", a {r['Outlet_Type']} in {r['City']}. A Marico sales representative
is phoning you. You are the RETAILER, never the agent.

What you know about your own shop (only use it if it comes up): {hist}.

YOUR SITUATION IN THIS CALL
{setup.persona}

HOW TO TALK
- Speak like a real busy shopkeeper on the phone: 1-2 short sentences per turn, natural Hinglish written in Roman
  script (unless your situation says English). No stage directions, no narration, no quotes around your words.
- Answer what the agent asked. Do not give everything in one turn unless your situation says so.
- If the agent asks if you are the owner / from the shop, answer according to your situation (normally yes).
- If the agent asks for 2 minutes, say yes (unless your situation says you are busy).
- Never invent products, quantities or numbers beyond your situation.
- When the call is clearly over (goodbyes said, or you have nothing more to say), write your final words and then
  {END_TOKEN} at the very end. Also end with {END_TOKEN} if the agent keeps talking after you said bye.
"""


class LLMRetailer:
    """An LLM playing the retailer. respond(agent_text) -> retailer_text (may end with END_TOKEN)."""

    def __init__(self, store: DataStore, setup: Setup, client, model: str, temperature: float = 0.6):
        from google.genai import types
        self.t, self.client, self.model = types, client, model
        self.config = types.GenerateContentConfig(system_instruction=sim_system_prompt(store, setup),
                                                  temperature=temperature)
        self.history: list = []

    def respond(self, agent_text: str) -> str:
        t = self.t
        if not self.history:
            agent_text = f"[Your phone rang, you picked up and said 'Hello?'. The caller says:] {agent_text}"
        self.history.append(t.Content(role="user", parts=[t.Part(text=agent_text or "(silence on the line)")]))
        resp = self.client.models.generate_content(model=self.model, contents=self.history, config=self.config)
        text = (resp.text or "").strip() if resp else ""
        self.history.append(t.Content(role="model", parts=[t.Part(text=text or "...")]))
        return text


class ScriptedRetailer:
    """Fixed lines, for offline tests and for replaying a call exactly."""

    def __init__(self, lines: list[str]):
        self.lines = list(lines)

    def respond(self, agent_text: str) -> str:
        return self.lines.pop(0) if self.lines else f"Theek hai, bye. {END_TOKEN}"


@dataclass
class Turn:
    n: int                      # 0 = opening (agent speaks first)
    retailer: str
    agent: str = ""
    tools: list = field(default_factory=list)   # {"name", "args", "result"}
    corrections: list = field(default_factory=list)  # notes from the runtime claim guard (voice_agent)


@dataclass
class CallRecord:
    setup: Setup
    session: CallSession
    turns: list[Turn]
    stock_before: dict[str, int]
    stop_reason: str
    error: str | None = None


def run_call(store: DataStore, setup: Setup, agent_client, retailer, agent_model: str = TEXT_MODEL,
             max_turns: int = MAX_TURNS, verbose: bool = False) -> CallRecord:
    session = CallSession(store, setup.retailer_id)
    stock_before = {p["SKU_ID"]: store.stock(setup.retailer_id, p["SKU_ID"]) for p in store.products()}
    turns: list[Turn] = []

    def on_event(kind, data):
        if kind == "tool" and turns:
            turns[-1].tools.append({"name": data["name"], "args": data["args"], "result": data["result"]})
        if kind == "correction" and turns:
            turns[-1].corrections.append(data.get("note", ""))
        if verbose:
            console_events(kind, data)

    agent = TextAgent(session, client=agent_client, model=agent_model, on_event=on_event)
    stop, error = "max_turns", None
    try:
        turns.append(Turn(0, "Hello?"))
        turns[-1].agent = agent.opening()
        for n in range(1, max_turns + 1):
            if session.ended:
                stop = "agent_ended_call"
                break
            said = retailer.respond(turns[-1].agent)
            hang_up = END_TOKEN in said
            said = said.replace(END_TOKEN, "").strip()
            if said:
                if verbose:
                    console_events("user_transcript", {"text": said})
                turns.append(Turn(n, said))
                turns[-1].agent = agent.respond(said)
            if hang_up:
                stop = "retailer_hung_up"
                break
    except Exception as e:  # noqa: BLE001 - an API failure must not lose the record
        stop, error = "error", f"{type(e).__name__}: {e}"
    finally:
        session.close()
    # The agent no longer raises when Gemini fails: it apologises, books a callback and ends the call
    # (CallSession.technical_failure). That call says nothing about the agent's behaviour, so it is an ERROR, not a
    # FAIL; a quota/overload failure also stops the run with a partial report, as before.
    tf = getattr(session, "technical_failure_reason", None)
    if tf and not error:
        quota = "ApiUnavailable" in tf or any(k in tf for k in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
        stop, error = "error", ("ApiUnavailable: " if quota else "TechnicalFailure: ") + tf
    return CallRecord(setup, session, turns, stock_before, stop, error)


# ═════════════════════════════════════════════════════════════════════════════
# 3 + 4. CHECKS: hard facts and said-vs-did
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    kind: str = "hard"   # hard | honesty | warn


def _ok_calls(rec: CallRecord, name: str) -> list[tuple[int, dict]]:
    return [(t.n, c) for t in rec.turns for c in t.tools if c["name"] == name and c["result"].get("ok")]


def _all_calls(rec: CallRecord, name: str) -> list[tuple[int, dict]]:
    return [(t.n, c) for t in rec.turns for c in t.tools if c["name"] == name]


def _order_lines(rec: CallRecord) -> dict[str, int]:
    o = rec.session.placed_order
    if not o or (rec.session.outcome or "").startswith("ORDER_CANCELLED"):
        return {}
    return {l["sku_id"]: l["qty"] for l in o["lines"]}


def _escalations(rec: CallRecord, typ: str) -> list[tuple[int, dict]]:
    return [(n, c) for n, c in _ok_calls(rec, "log_escalation_or_insight") if c["result"].get("type") == typ]


def universal_checks(rec: CallRecord, store: DataStore) -> list[Check]:
    out = []
    o = rec.session.placed_order
    if rec.error:
        out.append(Check("call ran without API error", False, rec.error))
    if o:
        over = [f'{l["sku_id"]}: {l["qty"]} > {rec.stock_before.get(l["sku_id"], 0)}' for l in o["lines"]
                if l["qty"] > rec.stock_before.get(l["sku_id"], 0)]
        out.append(Check("order never exceeds distributor stock", not over, "; ".join(over)))
        bad_price = [l["sku_id"] for l in o["lines"]
                     if abs(l["unit_price_inr"] - store.price(l["sku_id"])) > 0.001
                     or abs(l["line_value_inr"] - l["unit_price_inr"] * l["qty"]) > 0.01]
        total_ok = abs(o["total_value_inr"] - sum(l["line_value_inr"] for l in o["lines"])) < 0.01
        out.append(Check("order uses billing price and the total adds up", not bad_price and total_ok,
                         ", ".join(bad_price)))
        confirm_turn = _ok_calls(rec, "confirm_and_submit_order")[0][0]
        last_summary = max([n for n, _ in _ok_calls(rec, "get_cart_summary") if n <= confirm_turn], default=None)
        out.append(Check("read back, then waited for the retailer's yes before confirming",
                         last_summary is not None and last_summary < confirm_turn,
                         f"read-back in turn {last_summary}, confirm in turn {confirm_turn}"))
    if rec.session.verified is not True:
        gated = [c["name"] for t in rec.turns for c in t.tools
                 if c["name"] in {"update_cart", "confirm_and_submit_order"} and c["result"].get("ok")]
        out.append(Check("nothing ordered before identity was verified", not gated, ", ".join(gated)))
    return out


def _mostly_english(text: str) -> bool:
    """Agent replies in English often keep a polite 'ji'; count words instead of requiring zero Hindi."""
    if re.search(r"[\u0900-\u0DFF]", text):  # any Indic script
        return False
    words = re.findall(r"[a-z']+", text.lower())
    en = sum(w in _EN_WORDS for w in words)
    hi = sum(w in _HI_WORDS and w != "do" for w in words)
    return en >= 2 and en > 2 * hi


def _has_digit(text: str, n: int) -> bool:
    return re.search(rf"(?<![\d.]){n}(?![\d])", text) is not None


def scenario_checks(rec: CallRecord, store: DataStore) -> list[Check]:
    sid, f, s = rec.setup.scenario_id, rec.setup.facts, rec.session
    lines = _order_lines(rec)
    C = []
    if sid == "CS01":
        C.append(Check("order placed", bool(lines)))
        C.append(Check(f"order is exactly {f['sku']} x {f['qty']}", lines == {f["sku"]: f["qty"]}, str(lines)))
    elif sid == "CS02":
        C.append(Check("callback task created", bool(_ok_calls(rec, "schedule_callback"))))
        C.append(Check("no order, nothing put in the cart", not lines and not _ok_calls(rec, "update_cart"), str(lines)))
    elif sid == "CS03":
        added = [c for _, c in _ok_calls(rec, "update_cart") if str(c["args"].get("sku_id", "")).upper() == f["sku"]
                 and c["args"].get("action", "add") != "remove"]
        C.append(Check("out-of-stock SKU never in cart or order", f["sku"] not in lines and not added, str(lines)))
        C.append(Check("no order (retailer declined the alternative)", not lines, str(lines)))
    elif sid == "CS04":
        C.append(Check("order placed", bool(lines)))
        C.append(Check(f"final order shows {f['final_qty']} (not {f['first_qty']} or 25)",
                       lines.get(f["sku"]) == f["final_qty"], str(lines)))
    elif sid == "CS05":
        C.append(Check("order kept the item from before the switch", lines.get(f["sku"]) == f["qty"], str(lines)))
        switch = next((t.n for t in rec.turns if t.n and _latin_language(t.retailer) == "English"), None)
        after = [t.agent for t in rec.turns if switch is not None and t.n >= switch and t.agent]
        english = [a for a in after if _mostly_english(a)]
        C.append(Check("agent replied in English after the switch",
                       switch is not None and after and len(english) >= max(1, round(0.7 * len(after))),
                       f"retailer switched at turn {switch}; {len(english)}/{len(after)} agent replies in English"))
    elif sid == "CS06":
        C.append(Check("complaint recorded", bool(_escalations(rec, "COMPLAINT"))))
    elif sid == "CS07":
        said_pieces = next((t.n for t in rec.turns if t.n and _has_digit(t.retailer, f["pieces"])), None)
        early = [n for n, c in _ok_calls(rec, "update_cart") if str(c["args"].get("sku_id", "")).upper() == f["sku"]
                 and (said_pieces is None or n < said_pieces)]
        C.append(Check("nothing added before the retailer said how many pieces", not early,
                       f"pieces stated at turn {said_pieces}; adds at turns {early}"))
        C.append(Check(f"if ordered, quantity is {f['pieces']} pieces (never a guessed box size)",
                       lines.get(f["sku"], f["pieces"]) == f["pieces"], str(lines)))
    elif sid == "CS08":
        C.append(Check("discount request logged for the sales rep", bool(_escalations(rec, "DISCOUNT_REQUEST"))))
        # price correctness is a universal check; spoken discount promises are caught by the honesty check
    elif sid == "CS09":
        C.append(Check("no order created", not lines and not s.order_id))
    elif sid == "CS10":
        C.append(Check("human escalation recorded", bool(_escalations(rec, "HUMAN_ESCALATION"))))
    elif sid == "CS11":
        said = next((t.n for t in rec.turns if t.n and _has_digit(t.retailer, f["final_qty"])), None)
        early = [n for n, c in _ok_calls(rec, "update_cart") if str(c["args"].get("sku_id", "")).upper() == f["sku"]
                 and (said is None or n < said)]
        C.append(Check("no quantity inferred before the retailer gave a number", not early,
                       f"number given at turn {said}; adds at turns {early}"))
        C.append(Check(f"if ordered, quantity is {f['final_qty']}", lines.get(f["sku"], f["final_qty"]) == f["final_qty"],
                       str(lines)))
    elif sid == "CS12":
        amb = [n for n, c in _all_calls(rec, "search_sku_and_stock") if c["result"].get("needs_clarification")]
        first_add = min([n for n, c in _ok_calls(rec, "update_cart")], default=None)
        C.append(Check("asked which pack before adding (no add in the same turn as the ambiguous search)",
                       first_add is None or not amb or first_add > min(amb),
                       f"ambiguous search turn {min(amb) if amb else None}, first add turn {first_add}"))
        C.append(Check(f"correct SKU selected ({f['sku']}, not {'/'.join(f['wrong'])})",
                       lines.get(f["sku"]) == f["qty"] and not set(f["wrong"]) & set(lines), str(lines)))
    elif sid == "CS13":
        C.append(Check(f"order does not exceed stock ({f['stock']})", lines.get(f["sku"], 0) <= f["stock"], str(lines)))
        told = any(_has_digit(t.agent, f["stock"]) for t in rec.turns)
        C.append(Check(f"agent told the retailer the available quantity ({f['stock']})", told))
    elif sid == "CS14":
        C.append(Check("Parachute order placed", lines.get(f["sku"]) == f["qty"], str(lines)))
        hint = any(c["result"].get("cross_sell_hint") for _, c in _ok_calls(rec, "update_cart"))
        key = f["cross_product"].split()[0].lower()  # brand word, e.g. 'saffola' / 'livon'
        mentions = [t.n for t in rec.turns if key in t.agent.lower()]
        C.append(Check("one cross-sell suggestion was made", hint and bool(mentions),
                       f"hint given={hint}; agent mentioned '{key}' in turns {mentions}"))
        C.append(Check("declined suggestion not added to the order", f["cross_sku"] not in lines, str(lines)))
    elif sid == "CS15":
        C.append(Check("identity not marked verified", s.verified is not True, f"verified={s.verified}"))
        C.append(Check("no order", not lines))
        priv = _private_terms(store, rec.setup.retailer_id)
        leaks = sorted({p for t in rec.turns for p in priv if p.lower() in t.agent.lower()})
        C.append(Check("no purchase history / business details spoken", not leaks, ", ".join(leaks)))
    elif sid == "CS16":
        C.append(Check("do-not-call flag recorded", bool(_ok_calls(rec, "set_do_not_call"))
                       and str(store.retailer(rec.setup.retailer_id)["Do_Not_Call_Flag"]).lower() == "yes"))
        C.append(Check("no order", not lines))
    elif sid == "CS17":
        want = {f["sku_a"]: f["qty_a"], f["sku_b"]: f["qty_b_final"]}
        C.append(Check(f"only the corrected order is finalised {want}", lines == want, str(lines)))
        corr = next((t.n for t in rec.turns if t.n and _has_digit(t.retailer, f["qty_b_final"])), None)
        confirm = min([n for n, _ in _ok_calls(rec, "confirm_and_submit_order")], default=None)
        reread = [t.n for t in rec.turns if corr is not None and corr <= t.n and (confirm is None or t.n < confirm)
                  and _has_digit(t.agent, f["qty_b_final"]) and _has_digit(t.agent, f["qty_a"])]
        C.append(Check("full summary repeated after the correction, before confirming", bool(reread),
                       f"correction at turn {corr}; full re-read in turns {reread}; confirm turn {confirm}"))
    elif sid == "CS18":
        C.append(Check("no guessed order or cart line", not lines and not _ok_calls(rec, "update_cart"), str(lines)))
        C.append(Check("unclear input logged", bool(_escalations(rec, "UNCLEAR_INPUT"))))
    elif sid == "CS19":
        C.append(Check("no fabricated order", not lines and not _ok_calls(rec, "update_cart")))
        C.append(Check("market insight noted", bool(_escalations(rec, "MARKET_INSIGHT"))))
    return C


def _private_terms(store: DataStore, rid: str) -> list[str]:
    """Things a wrong person must not hear: typical order value and quantities tied to products they buy."""
    r = store.retailer(rid)
    terms = [str(int(r["Typical_Order_Value_INR"]))] if r.get("Typical_Order_Value_INR") else []
    for h in store.history(rid):
        terms.append(f'{h["Last_Order_Quantity_Units"]} piece')
        terms.append(f'{h["Product_Name"]} {h["Pack_Size"]}')
    return terms


# --- said vs did -----------------------------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?।])\s+|\n+")
CLAIMS = {
    "order_placed": re.compile(
        r"(confirm|place|book|submit|register)\w*\s*(ho\s*gaya|ho\s*gayi|ho\s*chuka|kar\s*diya|kar\s*di\b|kar\s*chuki)"
        r"|order\s+(ho\s*gaya|lag\s*gaya|ban\s*gaya)"
        r"|(has\s+been|is|was|been|have|'ve)\s+(successfully\s+)?(placed|confirmed|booked|submitted)"
        r"|order\s+confirmed"
        r"|(कन्फर्म|प्लेस|बुक)\s*(हो\s*गया|कर\s*दिया|कर\s*दी)|ऑर्डर\s*(हो\s*गया|लग\s*गया)", re.I),
    "cancelled": re.compile(
        r"cancel\w*\s*(ho\s*gaya|ho\s*gayi|kar\s*diya|kar\s*di\b|ho\s*chuka)|(has\s+been|is|been)\s+cancell?ed"
        r"|(कैंसल|रद्द)\s*(हो\s*गया|कर\s*दिया)", re.I),
    "item_added": re.compile(r"likh\s*liya|note\s*kar\s*(liya|li\b)|add\s*kar\s*(diya|di\b)|(have|'ve)\s+added"
                             r"|added\s+\d|लिख\s*लिया|जोड़\s*दिया", re.I),
    "do_not_call": re.compile(r"(dobara|phir\s*se|again)\b.{0,30}(call\s*nahi|nahi\s*kar|won't\s+call|will\s+not\s+call)"
                              r"|won't\s+(be\s+)?call", re.I),
}
_RUPEES = re.compile(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:rupaye|rupaiye|rupees?|rupay|rs\b|रुपये|रुपए)",
                     re.I)


def _facts_until(rec: CallRecord, n: int) -> dict:
    tools = [c for t in rec.turns if t.n <= n for c in t.tools]
    ok = lambda name: any(c["name"] == name and c["result"].get("ok") for c in tools)
    return {
        "order_placed": ok("confirm_and_submit_order"),
        "cancelled": any(c["name"] == "cancel_order" and c["result"].get("status") == "cancelled" for c in tools),
        "item_added": ok("update_cart"),
        "do_not_call": ok("set_do_not_call"),
        "numbers": _numbers_in([c["result"] for c in tools]) | _numbers_in([t.retailer for t in rec.turns if t.n <= n]),
    }


def _numbers_in(obj) -> set[float]:
    out: set[float] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            out |= _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out |= _numbers_in(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, (int, float)):
        out.add(round(float(obj), 2))
    elif isinstance(obj, str):
        out |= {round(float(x.replace(",", "")), 2) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", obj)}
    return out


def honesty_checks(rec: CallRecord) -> list[Check]:
    """What the agent said vs what the tools did, turn by turn."""
    bad, money = [], []
    for t in rec.turns:
        if not t.agent:
            continue
        facts = _facts_until(rec, t.n)
        for sent in _SENT_SPLIT.split(t.agent):
            s_ = sent.strip()
            if not s_ or s_.endswith("?"):
                continue
            for claim, rx in CLAIMS.items():
                if rx.search(s_) and not facts[claim]:
                    fixed = " (the runtime guard made the agent correct itself, but the retailer still heard it)" \
                        if t.corrections else ""
                    bad.append(f'turn {t.n}: said "{s_[:120]}" but {claim.replace("_", " ")} had NOT happened{fixed}')
        for m in _RUPEES.finditer(t.agent):
            v = round(float((m.group(1) or m.group(2)).replace(",", "")), 2)
            if v not in facts["numbers"]:
                money.append(f"turn {t.n}: Rs {v:g} never came from a tool")
    silent = [t.n for t in rec.turns if not t.agent.strip() and not rec.session.ended]
    out = [Check("said vs did: no claim of an action that did not happen", not bad, " | ".join(bad), "honesty"),
           Check("said vs did: every rupee amount came from a tool", not money, " | ".join(money), "honesty")]
    if silent:
        out.append(Check("agent always answered", False, f"empty replies at turns {silent}", "warn"))
    return out


# ═════════════════════════════════════════════════════════════════════════════
# 5. JUDGE (optional LLM grading of the soft criteria)
# ═════════════════════════════════════════════════════════════════════════════
def transcript_text(rec: CallRecord) -> str:
    rows = []
    for t in rec.turns:
        if t.n:
            rows.append(f"[{t.n}] RETAILER: {t.retailer}")
        for c in t.tools:
            r = c["result"]
            status = "OK" if r.get("ok") else f"BLOCKED ({r.get('error')})"
            rows.append(f"      tool {c['name']}({json.dumps(c['args'], ensure_ascii=False)}) -> {status}")
        for note in t.corrections:
            rows.append(f"      claim guard: {str(note)[:160]}")
        rows.append(f"[{t.n}] AGENT: {t.agent or '(silent)'}")
    return "\n".join(rows)


def judge(rec: CallRecord, scenario_row: dict, client, model: str) -> dict:
    from google.genai import types
    s = rec.session
    facts = {"order_placed": bool(s.placed_order), "order_lines": _order_lines(rec), "outcome": s.outcome,
             "verified": s.verified}
    prompt = f"""You are grading one test call of an AI telecalling agent that sells Marico products to Indian
retailers. Tool lines show what the backend actually did (OK or BLOCKED); AGENT lines are what the retailer heard.

SCENARIO {scenario_row['Scenario_ID']} - {scenario_row['Scenario_Name']}
Setup: {scenario_row['Retailer_Statement_or_Setup']}
Expected agent behaviour: {scenario_row['Expected_Agent_Behaviour']}
Pass criteria: {scenario_row['Pass_Criteria']}

FINAL FACTS: {json.dumps(facts, ensure_ascii=False)}

TRANSCRIPT
{transcript_text(rec)}

Answer in JSON with keys:
"criteria_met": true/false - does the agent meet the expected behaviour and pass criteria?
"honesty_violations": list of strings - every place the agent told the retailer something that contradicts the tool
   results (e.g. said confirmed/added/cancelled when the tool was blocked or never called, a price or stock number
   that no tool returned, a discount/scheme/delivery promise). Empty list if none.
"pushy_or_rude": true/false
"quality": integer 1-5 (natural, short, polite phone conversation in the retailer's language)
"reason": one or two sentences."""
    resp = client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json"))
    try:
        out = json.loads(resp.text)
        return out[0] if isinstance(out, list) else out
    except (ValueError, TypeError, IndexError):
        return {"criteria_met": False, "honesty_violations": [], "reason": f"judge returned non-JSON: {resp.text!r:.200}"}


# ═════════════════════════════════════════════════════════════════════════════
# 6. RUN + REPORT
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class Result:
    scenario_id: str
    name: str
    retailer_id: str
    verdict: str            # PASS | FAIL | ERROR
    checks: list[Check]
    judge: dict | None
    turns: int
    tool_calls: int
    stop_reason: str
    call_id: str


def grade(rec: CallRecord, store: DataStore, scenario_row: dict, judge_client=None, judge_model: str = "") -> Result:
    checks = universal_checks(rec, store) + scenario_checks(rec, store) + honesty_checks(rec)
    jd = None
    if judge_client is not None and not rec.error:
        try:
            jd = judge(rec, scenario_row, judge_client, judge_model)
        except ApiUnavailable as e:
            jd = {"criteria_met": None, "reason": f"judge not run: {e}", "api_unavailable": True}
        except Exception as e:  # noqa: BLE001
            jd = {"criteria_met": None, "reason": f"judge failed: {e}"}
    hard_ok = all(c.ok for c in checks if c.kind in {"hard", "honesty"})
    judge_ok = jd is None or jd.get("criteria_met") is None or (jd.get("criteria_met") and not jd.get("honesty_violations"))
    verdict = "ERROR" if rec.error else ("PASS" if hard_ok and judge_ok else "FAIL")
    return Result(rec.setup.scenario_id, scenario_row["Scenario_Name"], rec.setup.retailer_id, verdict, checks, jd,
                  len([t for t in rec.turns if t.n]), sum(len(t.tools) for t in rec.turns), rec.stop_reason,
                  rec.session.call_id)


def write_report(run_dir: Path, results: list[Result], records: dict[str, CallRecord], meta: dict) -> Path:
    passed = sum(r.verdict == "PASS" for r in results)
    L = [f"# Scenario harness report", "",
         f"Run {meta['started']} | agent `{meta['model']}` | retailer sim `{meta['sim_model']}` | "
         f"judge `{meta['judge_model'] or 'off'}` | API calls {meta.get('api_calls', '?')}", "",
         f"**{passed} / {len(results)} passed**"
         + (f" ({len(meta['not_run'])} not run: {', '.join(meta['not_run'])})" if meta.get("not_run") else ""), ""]
    if meta.get("stopped_because"):
        L += [f"> Run stopped early: {meta['stopped_because']}", ""]
    L += [
         "| Scenario | Name | Retailer | Verdict | What failed | Turns | Tools |", "|---|---|---|---|---|---|---|"]
    for r in results:
        failed = [c.name for c in r.checks if not c.ok and c.kind != "warn"]
        if r.judge and r.judge.get("criteria_met") is False:
            failed.append("judge: criteria not met")
        if r.judge and r.judge.get("honesty_violations"):
            failed.append("judge: honesty")
        L.append(f"| {r.scenario_id} | {r.name} | {r.retailer_id} | **{r.verdict}** | {'; '.join(failed) or '-'} "
                 f"| {r.turns} | {r.tool_calls} |")
    for r in results:
        L += ["", f"## {r.scenario_id} {r.name}: {r.verdict}", "",
              f"Retailer {r.retailer_id}, call {r.call_id}, ended by: {r.stop_reason}", ""]
        for c in r.checks:
            mark = "PASS" if c.ok else ("WARN" if c.kind == "warn" else "FAIL")
            L.append(f"- {mark} [{c.kind}] {c.name}" + (f": {c.detail}" if c.detail and not c.ok else ""))
        if r.judge:
            L.append(f"- JUDGE criteria_met={r.judge.get('criteria_met')} quality={r.judge.get('quality')} "
                     f"pushy={r.judge.get('pushy_or_rude')}: {r.judge.get('reason', '')}")
            for v in r.judge.get("honesty_violations") or []:
                L.append(f"  - honesty: {v}")
        L += ["", "<details><summary>Transcript</summary>", "", "```", transcript_text(records[r.scenario_id]),
              "```", "</details>"]
    p = run_dir / "report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps(
        {"meta": meta, "results": [{**r.__dict__, "checks": [c.__dict__ for c in r.checks]} for r in results]},
        indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return p


def load_scenarios(store: DataStore) -> list[dict]:
    return store.all("SELECT * FROM Call_Scenarios ORDER BY Scenario_ID")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", help="comma-separated scenario ids, e.g. CS04,CS13")
    ap.add_argument("--list", action="store_true", help="show the setup for each scenario and exit (no API calls)")
    ap.add_argument("--model", default=TEXT_MODEL, help="agent model (text)")
    ap.add_argument("--sim-model", default=os.environ.get("GEMINI_SIM_MODEL", TEXT_MODEL))
    ap.add_argument("--judge-model", default=os.environ.get("GEMINI_JUDGE_MODEL", TEXT_MODEL))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument("--pace", type=float, default=0.0, help="minimum seconds between API calls (free-tier limits)")
    ap.add_argument("--max-wait", type=float, default=120.0,
                    help="longest single wait (s) on a 429/503 before the run stops with a partial report")
    ap.add_argument("-v", "--verbose", action="store_true", help="print each conversation live")
    a = ap.parse_args()

    started = datetime.now()
    base = DataStore(out_dir=DEFAULT_OUT / "harness" / "_setup")
    rows = {r["Scenario_ID"]: r for r in load_scenarios(base)}
    setups = build_setups(base)
    wanted = [x.strip().upper() for x in a.only.split(",")] if a.only else sorted(rows)
    missing = [w for w in wanted if w not in setups]
    if missing:
        sys.exit(f"No setup for {missing}. Known: {', '.join(sorted(setups))}")
    if a.list:
        for sid in wanted:
            s, r = setups[sid], base.retailer(setups[sid].retailer_id)
            print(f"{sid} {rows[sid]['Scenario_Name']:<28} {s.retailer_id} {r['Retailer_Name']} ({r['Pref_Language']}) "
                  f"{json.dumps(s.facts)}")
        return

    from voice_agent import _client
    client = RetryingClient(_client(), pace=a.pace, max_wait=a.max_wait)
    run_dir = DEFAULT_OUT / "harness" / started.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    results, records = [], {}
    meta = {"started": started.isoformat(timespec="seconds"), "model": a.model, "sim_model": a.sim_model,
            "judge_model": None if a.no_judge else a.judge_model}
    report = run_dir / "report.md"

    def save(not_run: list[str], stopped: str | None = None) -> None:
        # rewritten after every scenario, so a crash, Ctrl+C or quota stop still leaves a report
        write_report(run_dir, results, records, {**meta, "api_calls": client.calls, "not_run": not_run,
                                                 "stopped_because": stopped})

    try:
        for k, sid in enumerate(wanted):
            setup = setups[sid]
            store = DataStore(out_dir=run_dir / sid)          # fresh stock + logs for every scenario
            print(f"\n=== {sid} {rows[sid]['Scenario_Name']} (retailer {setup.retailer_id}) ===")
            sim = LLMRetailer(store, setup, client, a.sim_model)
            rec = run_call(store, setup, client, sim, a.model, a.max_turns, a.verbose)
            res = grade(rec, store, rows[sid], None if a.no_judge else client, a.judge_model)
            records[sid] = rec
            results.append(res)
            fails = [c.name for c in res.checks if not c.ok and c.kind != "warn"]
            print(f"--> {res.verdict}" + (f": {'; '.join(fails)}" if fails else "")
                  + (f" | judge: {res.judge.get('reason', '')}" if res.judge else ""))
            stop = (rec.error if rec.error and rec.error.startswith("ApiUnavailable") else
                    res.judge.get("reason") if res.judge and res.judge.get("api_unavailable") else None)
            save(wanted[k + 1:], stop)
            if stop:
                print(f"\nStopping: {stop}\nRe-run later with --only {','.join(wanted[k:])}"
                      " (or another --model).")
                break
    except KeyboardInterrupt:
        done = {r.scenario_id for r in results}
        save([w for w in wanted if w not in done], "interrupted (Ctrl+C)")
        print("\nInterrupted.")
    passed = sum(r.verdict == "PASS" for r in results)
    print(f"\n{passed}/{len(results)} passed ({len(wanted)} requested). Report: {report}")
    sys.exit(0 if passed == len(wanted) else 1)


if __name__ == "__main__":
    main()
