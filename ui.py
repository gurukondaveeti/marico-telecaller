"""
ui.py — Layer 4: demo console for the GT telecalling agent.

One local web page, three panels, so judges can SEE the business logic while Priya talks:
  left    call queue (DNC excluded, due callbacks first, then urgency-ranked), follow-ups (Priya redials / sales
          team / closed, with owner, due time, status) + the selected retailer's pre-call brief
  middle  live transcript (language switches and guard corrections inline) + text box for text mode
  right   live cart with billing prices and total, every tool call (OK / BLOCKED + reason), outputs, KPIs

    pip install fastapi uvicorn
    python ui.py                 # then open http://127.0.0.1:8000
    python ui.py --port 8080

Text mode uses the Gemini text model; voice mode runs Gemini Live on this computer's mic and speaker.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from data_engine import CallSession, DataStore, DecisionEngine
from voice_agent import LIVE_MODEL, TEXT_MODEL, TextAgent, run_voice


def _read_json(p: Path) -> dict | None:
    """One output file; None if it is empty or half-written (e.g. left by a crashed run)."""
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:  # a half-written line from a crashed run
            continue
    return out


class StartReq(BaseModel):
    retailer_id: str
    mode: str = "text"  # text | voice


class SayReq(BaseModel):
    text: str


class StatusReq(BaseModel):
    status: str
    note: str = ""


class Console:
    """Holds the single active demo call and the event feed the page polls."""

    def __init__(self, store: DataStore, client_factory: Callable[[], Any] | None = None,
                 text_model: str = TEXT_MODEL, live_model: str = LIVE_MODEL):
        self.store = store
        self.engine = DecisionEngine(store)
        self.client_factory = client_factory
        self.text_model, self.live_model = text_model, live_model
        self.lock = threading.Lock()
        self.events: list[dict] = []
        # Event numbers keep counting across calls. They used to restart at 1 for every call while the open page
        # kept asking for "events after <last number of the previous call>", so the second call's transcript did
        # not show until it had more events than the first call (guru, 2026-12-09).
        self._seq = itertools.count(1)
        self.session: CallSession | None = None
        self.agent: TextAgent | None = None
        self.mode: str | None = None
        self.voice_task: asyncio.Task | None = None
        self.voice_stop: asyncio.Event | None = None

    # ── events ──────────────────────────────────────────────────────────────
    def emit(self, kind: str, data: dict) -> None:
        ev = {"seq": next(self._seq), "t": time.strftime("%H:%M:%S"), "kind": kind, "data": data}
        if self.session is not None:
            ev["state"] = self.snapshot_state()
        self.events.append(ev)

    def snapshot_state(self) -> dict:
        s = self.session
        if s is None:
            return {"active": False}
        cart = s._cart_lines()
        order = s.placed_order
        return {"active": not s.ended, "mode": self.mode, "call_id": s.call_id, "retailer_id": s.retailer_id,
                "retailer_name": s.brief["public"]["retailer_name"], "language": s.language,
                "verified": s.verified, "cart": cart, "outcome": s.outcome, "order_id": s.order_id,
                "order_status": (order or {}).get("confirmation_status") or
                                ("CANCELLED" if getattr(s, "cancelled_orders", None) and not cart["lines"] else None),
                "order": order, "unclear_count": s.unclear_count, "amending": bool(getattr(s, "amending", False)),
                "claim_corrections": len(getattr(s, "claim_corrections", []) or []),
                "language_switches": s.language_switches}

    # ── calls ───────────────────────────────────────────────────────────────
    def _busy(self) -> bool:
        return self.session is not None and not self.session.ended

    def start(self, rid: str, mode: str) -> dict:
        if self._busy():
            raise HTTPException(409, "A call is already in progress. Hang up first.")
        try:
            session = CallSession(self.store, rid)
        except PermissionError as e:  # DNC
            raise HTTPException(403, str(e))
        except KeyError as e:
            raise HTTPException(404, str(e))
        self.events = []
        self.session, self.mode, self.agent = session, mode, None
        self.emit("call_started", {"retailer_id": rid, "mode": mode,
                                   "model": self.text_model if mode == "text" else self.live_model})
        return {"call_id": session.call_id}

    def start_text(self) -> str:
        client = self.client_factory() if self.client_factory else None
        self.agent = TextAgent(self.session, client=client, model=self.text_model, on_event=self.emit)
        with self.lock:
            reply = self.agent.opening()
        if self.session.ended:  # e.g. the model was unavailable: apology shown, callback booked
            self.emit("call_ended", self.session.close())
        return reply

    def say(self, text: str) -> str:
        if not self._busy() or self.mode != "text" or self.agent is None:
            raise HTTPException(409, "No text call in progress.")
        self.emit("user_transcript", {"text": text})
        with self.lock:
            reply = self.agent.respond(text)
        if self.session.ended:  # Priya ended the call (end_call) or a DNC request closed it
            self.emit("call_ended", self.session.close())
        return reply

    def hangup(self) -> dict:
        if self.session is None:
            raise HTTPException(409, "No call.")
        if self.mode == "voice" and self.voice_stop is not None:
            self.voice_stop.set()
            return {"status": "hanging_up"}
        rec = self.session.close()
        self.emit("call_ended", rec)
        return rec

    # ── read models for the page ────────────────────────────────────────────
    def queue(self, respect_window: bool) -> list[dict]:
        rows = self.engine.call_queue(respect_window=respect_window)
        keep = ("Retailer_ID", "Retailer_Name", "City", "Retailer_Segment", "Preferred_Language",
                "Preferred_Calling_Window", "lateness", "value_weight", "urgency", "in_window", "callback_due")
        return [{k: r.get(k) for k in keep} for r in rows]

    def retailer(self, rid: str) -> dict:
        r = self.store.retailer(rid)
        if not r:
            raise HTTPException(404, "Unknown retailer")
        brief = self.engine.build_brief(rid)
        return {"brief": brief, "cross_sell": self.engine.cross_sell(rid),
                "history": [{k: h[k] for k in ("SKU_ID", "Product_Name", "Pack_Size", "Last_Order_Quantity_Units",
                                                "Average_Monthly_Quantity_Units", "Days_Since_Last_Order")}
                            for h in self.store.history(rid)]}

    def follow_ups(self) -> dict:
        return self.engine.follow_ups.board()

    def set_follow_up(self, fid: str, status: str, note: str = "") -> dict:
        status = status.upper()
        if status not in {"OPEN", "IN_PROGRESS", "DONE", "CANCELLED"}:
            raise HTTPException(400, "status must be OPEN, IN_PROGRESS, DONE or CANCELLED")
        if not any(i["id"] == fid for i in self.engine.follow_ups.all()):
            raise HTTPException(404, "Unknown follow-up")
        return self.engine.follow_ups.set_status(fid, status, by="console", note=note)

    def outputs(self) -> dict:
        out = self.store.out_dir
        orders = sorted((out / "orders").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8] \
            if (out / "orders").exists() else []

        def tail(name: str, n: int = 8) -> list[dict]:
            return list(reversed(_read_jsonl(out / f"{name}.jsonl")[-n:]))

        return {"orders": [o for o in map(_read_json, orders) if o],
                "cancellations": tail("cancellations"), "callbacks": tail("callbacks"),
                "escalations": tail("escalations"), "insights": tail("insights"), "dnc_updates": tail("dnc_updates")}

    def kpis(self) -> dict:
        out = self.store.out_dir
        calls = _read_jsonl(out / "call_log.jsonl")
        orders = [o for o in map(_read_json, (out / "orders").glob("*.json")) if o] if (out / "orders").exists() else []
        live = [o for o in orders if o.get("confirmation_status") == "CONFIRMED"]
        value = sum(o["total_value_inr"] for o in live)
        verified = [c for c in calls if c.get("verified")]
        return {"calls": len(calls), "connected_verified": len(verified),
                "orders": len(live), "cancelled": len(orders) - len(live),
                "conversion_pct": round(100 * len(live) / len(verified), 1) if verified else 0.0,
                "order_value_inr": round(value, 2),
                "avg_order_value_inr": round(value / len(live), 2) if live else 0.0,
                "lines_per_order": round(sum(len(o["lines"]) for o in live) / len(live), 2) if live else 0.0}


def create_app(store: DataStore | None = None, client_factory: Callable[[], Any] | None = None,
               text_model: str = TEXT_MODEL, live_model: str = LIVE_MODEL) -> FastAPI:
    app = FastAPI(title="GT Telecalling Agent — demo console")
    con = Console(store or DataStore(), client_factory, text_model, live_model)
    app.state.console = con

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/api/queue")
    def queue(respect_window: bool = False):
        return con.queue(respect_window)

    @app.get("/api/retailer/{rid}")
    def retailer(rid: str):
        return con.retailer(rid.upper())

    @app.post("/api/call/start")
    async def start(req: StartReq):
        mode = req.mode if req.mode in {"text", "voice"} else "text"
        info = con.start(req.retailer_id.upper(), mode)
        if mode == "text":
            try:
                reply = await asyncio.to_thread(con.start_text)
            except Exception as e:  # API errors surface in the feed, call stays loggable
                con.emit("error", {"message": f"{type(e).__name__}: {e}"})
                raise HTTPException(502, f"Model call failed: {e}")
            return {**info, "reply": reply}
        con.voice_stop = asyncio.Event()

        async def voice():
            try:
                await run_voice(con.session.retailer_id, con.live_model, on_event=con.emit,
                                session=con.session, stop=con.voice_stop)
            except Exception as e:
                con.emit("error", {"message": f"{type(e).__name__}: {e}"})
                if con.session and not con.session.ended:
                    con.emit("call_ended", con.session.close())

        con.voice_task = asyncio.create_task(voice())
        return {**info, "status": "voice call started: speak into this computer's microphone"}

    @app.post("/api/call/say")
    async def say(req: SayReq):
        text = req.text.strip()
        if not text:
            raise HTTPException(400, "Empty message")
        try:
            reply = await asyncio.to_thread(con.say, text)
        except HTTPException:
            raise
        except Exception as e:
            con.emit("error", {"message": f"{type(e).__name__}: {e}"})
            raise HTTPException(502, f"Model call failed: {e}")
        return {"reply": reply}

    @app.post("/api/call/hangup")
    def hangup():
        return con.hangup()

    @app.get("/api/events")
    def events(after: int = 0):
        return {"events": [e for e in con.events if e["seq"] > after],
                "state": con.snapshot_state() if con.session else {"active": False}}

    @app.get("/api/followups")
    def followups():
        return con.follow_ups()

    @app.post("/api/followups/{fid}/status")
    def followup_status(fid: str, req: StatusReq):
        return con.set_follow_up(fid, req.status, req.note)

    @app.get("/api/outputs")
    def outputs():
        return con.outputs()

    @app.get("/api/kpis")
    def kpis():
        return con.kpis()

    return app


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>GT Telecalling Agent · demo console</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2433;--mute:#6b7385;--line:#e4e7ee;--acc:#1f6feb;--ok:#18794e;--okbg:#e8f5ee;
--bad:#b42318;--badbg:#fdecea;--warn:#9a6700;--warnbg:#fff4d6;--agent:#eef3ff;--ret:#f1f2f4}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;align-items:center;gap:16px;padding:10px 18px;background:var(--card);border-bottom:1px solid var(--line)}
header h1{font-size:16px;margin:0;font-weight:650}header .sub{color:var(--mute);font-size:12px}
.kpis{margin-left:auto;display:flex;gap:18px}.kpi b{display:block;font-size:16px}.kpi span{color:var(--mute);font-size:11px;text-transform:uppercase;letter-spacing:.04em}
main{display:grid;grid-template-columns:320px 1fr 380px;gap:12px;padding:12px;height:calc(100vh - 58px)}
.col{display:flex;flex-direction:column;gap:12px;min-height:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-height:0;display:flex;flex-direction:column}
.card h2{font-size:12px;margin:0 0 8px;color:var(--mute);text-transform:uppercase;letter-spacing:.05em;font-weight:600;display:flex;align-items:center;gap:8px}
.scroll{overflow:auto;min-height:0}
.q{display:grid;grid-template-columns:1fr auto;gap:2px 8px;padding:7px 8px;border-radius:7px;cursor:pointer;border:1px solid transparent}
.q:hover{background:#f3f5f9}.q.sel{border-color:var(--acc);background:#f2f7ff}
.q .n{font-weight:600}.q .m{color:var(--mute);font-size:12px}.q .u{font-variant-numeric:tabular-nums;font-weight:600;text-align:right}
.pill{display:inline-block;padding:1px 7px;border-radius:99px;font-size:11px;background:#eef0f4;color:#3b4252}
.pill.ok{background:var(--okbg);color:var(--ok)}.pill.bad{background:var(--badbg);color:var(--bad)}.pill.warn{background:var(--warnbg);color:var(--warn)}
.brief dl{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;margin:0 0 8px}.brief dt{color:var(--mute)}.brief dd{margin:0}
table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left}
th{color:var(--mute);font-weight:500;font-size:12px}td.r,th.r{text-align:right;font-variant-numeric:tabular-nums}
.controls{display:flex;gap:8px;flex-wrap:wrap}
button{font:inherit;padding:7px 12px;border-radius:7px;border:1px solid var(--line);background:#fff;cursor:pointer}
button.pri{background:var(--acc);border-color:var(--acc);color:#fff}button.danger{color:var(--bad)}
button:disabled{opacity:.45;cursor:default}
#transcript{flex:1;display:flex;flex-direction:column;gap:8px;padding:4px}
.msg{max-width:78%;padding:8px 11px;border-radius:10px;white-space:pre-wrap}
.msg.agent{background:var(--agent);align-self:flex-start}.msg.retailer{background:var(--ret);align-self:flex-end}
.msg .who{font-size:11px;color:var(--mute);margin-bottom:2px}
.sys{align-self:center;font-size:12px;color:var(--mute)}.sys.warn{color:var(--warn)}.sys.bad{color:var(--bad)}
.say{display:flex;gap:8px;margin-top:8px}.say input{flex:1;font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:7px}
.tool{padding:6px 8px;border-radius:7px;margin-bottom:6px;font-size:12px;border-left:3px solid var(--ok);background:#fafbfc}
.tool.blocked{border-left-color:var(--bad);background:#fffafa}.tool .nm{font-weight:600}.tool code{font-size:11px;color:#3b4252;word-break:break-word}
.total{display:flex;justify-content:space-between;font-weight:650;padding:6px 6px 0}
.status{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.empty,.tm{color:var(--mute);font-size:12px}
details{font-size:12px}summary{cursor:pointer;color:var(--mute)}pre{white-space:pre-wrap;font-size:11px;margin:6px 0}
.q.cb{background:#fff8ec}.fu{padding:6px 8px;border-radius:7px;border:1px solid var(--line);margin-bottom:6px;font-size:12px}
.fu .h{display:flex;gap:6px;align-items:center;flex-wrap:wrap}.fu .h b{font-size:13px}.fu .r{color:var(--mute);margin-top:2px}
.fu button{padding:2px 8px;font-size:11px;margin-left:auto}.fu button+button{margin-left:4px}
.fu.over{border-color:#f0c36d}.ftabs{display:flex;gap:6px;margin-bottom:6px}.ftabs button{padding:3px 9px;font-size:12px}
.ftabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
</style></head><body>
<header><div><h1>GT Telecalling Agent · demo console</h1><div class="sub">LLM owns the conversation · Python owns the facts (stock at mapped distributor, billing price, explicit confirmation)</div></div>
<div class="kpis" id="kpis"></div></header>
<main>
 <section class="col">
  <div class="card" style="flex:1"><h2>Call queue <input id="rid" placeholder="R002" title="Open any retailer by ID" style="width:62px;font:inherit;font-size:12px;padding:2px 6px;border:1px solid var(--line);border-radius:6px"><label style="margin-left:auto;font-weight:400;text-transform:none"><input type="checkbox" id="win"> in calling window now</label></h2>
   <div class="scroll" id="queue"></div></div>
  <div class="card" style="max-height:34%"><h2>Follow-ups <span id="fucount" style="text-transform:none;font-weight:400"></span></h2>
   <div class="ftabs"><button id="tRed" class="on">Priya redials</button><button id="tSales">Sales team</button><button id="tDone">Closed</button></div>
   <div class="scroll" id="followups"><div class="empty">Callbacks appear here with their owner, due time and status.</div></div></div>
  <div class="card brief" style="flex:1"><h2>Pre-call brief</h2><div class="scroll" id="brief"><div class="empty">Pick a retailer.</div></div></div>
 </section>
 <section class="col">
  <div class="card" style="flex:1">
   <h2>Conversation <span id="callinfo" style="text-transform:none;font-weight:400"></span></h2>
   <div class="controls">
    <button class="pri" id="bText" disabled>Start text call</button>
    <button id="bVoice" disabled>Start voice call</button>
    <button class="danger" id="bHang" disabled>Hang up</button>
   </div>
   <div class="scroll" style="flex:1;margin-top:10px"><div id="transcript"><div class="empty">The transcript appears here. Voice mode uses this computer's mic and speaker.</div></div></div>
   <div class="say"><input id="sayIn" placeholder="Type as the retailer (text mode)… e.g. Haan ji, main hi bol raha hoon" disabled><button id="bSay" disabled>Send</button></div>
  </div>
 </section>
 <section class="col">
  <div class="card"><h2>Live cart <span id="ostatus"></span></h2><div id="cart"><div class="empty">Empty.</div></div></div>
  <div class="card" style="flex:1"><h2>Tool calls &amp; guardrails</h2><div class="scroll" id="tools"><div class="empty">Every tool call shows here: green OK, red BLOCKED with the reason.</div></div></div>
  <div class="card" style="max-height:30%"><h2>Outputs</h2><div class="scroll" id="outputs"></div></div>
 </section>
</main>
<script>
const $=id=>document.getElementById(id);let sel=null,after=0,state={active:false},busy=false;
const inr=v=>"₹"+Number(v||0).toLocaleString("en-IN",{maximumFractionDigits:2});
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
async function api(p,o){const r=await fetch(p,o);const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.detail||r.statusText);return j}
const post=(p,b)=>api(p,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b||{})});
async function loadQueue(){const q=await api("/api/queue?respect_window="+$("win").checked);
 $("queue").innerHTML=q.length?q.map(r=>`<div class="q ${r.Retailer_ID===sel?"sel":""} ${r.callback_due?"cb":""}" data-id="${r.Retailer_ID}"><div class="n">${esc(r.Retailer_Name)} <span class="m">${r.Retailer_ID}</span>${r.callback_due?` <span class="pill warn" title="${esc(r.callback_due.reason)}">callback due ${esc(String(r.callback_due.due_at).slice(11,16))}${r.callback_due.attempts?" · try "+(r.callback_due.attempts+1):""}</span>`:""}</div><div class="u" title="urgency = lateness ${r.lateness} (days since last order ÷ purchase frequency) × value weight ${r.value_weight} (average of typical order and monthly sales, each vs the median)">${r.urgency}</div><div class="m">${esc(r.City)} · ${esc(r.Preferred_Language)} · ${esc(r.Preferred_Calling_Window)}</div><div class="m">${esc(r.Retailer_Segment)}</div></div>`).join(""):'<div class="empty">No retailer is in their calling window right now.</div>';
 document.querySelectorAll(".q").forEach(e=>e.onclick=()=>pick(e.dataset.id))}
async function pick(id){sel=id;loadQueue();const d=await api("/api/retailer/"+id);const p=d.brief.public,g=d.brief.gated;
 const recs=g.recommendations.map(r=>`<tr><td>${esc(r.product)}</td><td class="r">${r.last_qty}</td><td class="r"><b>${r.suggested_qty}</b></td><td class="r">${r.available_stock}</td><td class="r">${inr(r.unit_price_inr)}</td></tr>`).join("");
 const cs=d.cross_sell?`${esc(d.cross_sell.product)} <span class="pill">${esc(d.cross_sell.opportunity)}</span><div class="empty">Revealed to the agent only after the first cart line, and offered once.</div>`:'<span class="empty">No clear opportunity (from Retailer_Preferences).</span>';
 $("brief").innerHTML=`<dl><dt>Retailer</dt><dd><b>${esc(p.retailer_name)}</b>, ${esc(p.city)}</dd><dt>Language</dt><dd>${esc(p.language)} <span class="pill ${p.language_tier===2?"warn":""}">tier ${p.language_tier}</span></dd><dt>Window</dt><dd>${esc(p.calling_window)}</dd><dt>Distributor</dt><dd>${esc(g.distributor_id)} (stock checked here only)</dd><dt>Segment</dt><dd>${esc(g.segment)} · ${esc(g.outlet_type)}</dd><dt>Typical order</dt><dd>${inr(g.typical_order_value_inr)} every ${g.purchase_frequency_days} days</dd></dl>
 <table><tr><th>Recommend</th><th class="r">Last</th><th class="r">Suggest</th><th class="r">Stock</th><th class="r">Billing</th></tr>${recs||'<tr><td colspan=5 class="empty">Nothing in stock to recommend.</td></tr>'}</table>
 <div style="margin-top:8px"><b>Cross-sell:</b> ${cs}</div><div class="empty" style="margin-top:6px">History and recommendations unlock for the agent only after identity is verified.</div>`;
 buttons()}
function buttons(){const a=state.active;$("bText").disabled=!sel||a||busy;$("bVoice").disabled=!sel||a||busy;$("bHang").disabled=!a;
 const t=a&&state.mode==="text";$("sayIn").disabled=!t||busy;$("bSay").disabled=!t||busy}
function addMsg(who,text){const t=$("transcript");if(t.querySelector(":scope>.empty"))t.innerHTML="";
 const d=document.createElement("div");d.className="msg "+who;d.innerHTML=`<div class="who">${who==="agent"?"Priya (agent)":"Retailer"}</div>${esc(text)}`;t.appendChild(d);d.scrollIntoView({block:"end"})}
function addSys(text,cls){const t=$("transcript");if(t.querySelector(":scope>.empty"))t.innerHTML="";const d=document.createElement("div");d.className="sys "+(cls||"");d.textContent=text;t.appendChild(d);d.scrollIntoView({block:"end"})}
function addTool(d,tm){const box=$("tools");if(box.querySelector(":scope>.empty"))box.innerHTML="";const r=d.result||{};const ok=r.ok!==false;
 const why=ok?(r.status||(r.needs_clarification?"needs clarification":r.order_id?"order "+r.order_id:r.total_value_inr!==undefined?"cart total "+inr(r.total_value_inr):"ok")):(r.error+(r.available_stock!==undefined?` (available ${r.available_stock})`:""));
 const el=document.createElement("div");el.className="tool"+(ok?"":" blocked");
 el.innerHTML=`<div><span class="nm">${esc(d.name)}</span> <span class="pill ${ok?"ok":"bad"}">${ok?"OK":"BLOCKED"}</span> <span class="tm">${tm}</span></div><div>${esc(why)}</div><code>${esc(JSON.stringify(d.args))}</code>${r.message||r.instruction?`<details><summary>what the agent was told</summary><pre>${esc(r.message||"")}\n${esc(r.instruction||"")}</pre></details>`:""}`;
 box.prepend(el)}
function renderState(s){state=s||{active:false};buttons();if(!s||s.call_id===undefined){return}
 $("callinfo").textContent=`· ${s.retailer_name} · ${s.mode} · language ${s.language}${s.verified?" · verified":""}${s.active?"":" · ended"}`;
 const lines=(s.cart&&s.cart.lines)||[];const od=s.order&&s.order.lines?s.order:null;const show=lines.length?lines:(od?od.lines:[]);
 $("cart").innerHTML=show.length?`<table><tr><th>Item</th><th class="r">Qty</th><th class="r">Billing</th><th class="r">Value</th></tr>${show.map(l=>`<tr><td>${esc(l.product)}</td><td class="r">${l.qty}</td><td class="r">${inr(l.unit_price_inr)}</td><td class="r">${inr(l.line_value_inr)}</td></tr>`).join("")}</table><div class="total"><span>Total (distributor billing price)</span><span>${inr(lines.length?s.cart.total_value_inr:od.total_value_inr)}</span></div>`:'<div class="empty">Empty.</div>';
 const st=s.order_status==="CANCELLED"?'<span class="pill bad">order cancelled</span>':s.amending?`<span class="pill warn">change to ${esc(s.order_id)} not confirmed</span>`:s.order_id?`<span class="pill ok">order placed ${esc(s.order_id)}${s.order&&s.order.revision>1?" (rev "+s.order.revision+")":""}</span>`:lines.length?'<span class="pill warn">not confirmed</span>':"";
 $("ostatus").innerHTML=st+(s.outcome?` <span class="pill">${esc(s.outcome)}</span>`:"")}
async function poll(){try{const r=await api("/api/events?after="+after);for(const e of r.events){after=e.seq;const d=e.data||{};
  if(e.kind==="agent_transcript"&&d.text)addMsg("agent",d.text);
  else if(e.kind==="user_transcript"&&d.text)addMsg("retailer",d.text);
  else if(e.kind==="tool")addTool(d,e.t);
  else if(e.kind==="language")addSys("Retailer switched to "+d.lang+": agent told to follow");
  else if(e.kind==="correction")addSys("Guard: false claim caught, agent told to correct herself","warn");
  else if(e.kind==="held_back")addSys("Held back, not played to the retailer: "+e.data.text);
  else if(e.kind==="call_started"){$("transcript").innerHTML="";$("tools").innerHTML="";addSys(`Call started (${d.mode}, ${d.model})`)}
  else if(e.kind==="call_ended"){addSys(`Call ended: ${d.outcome||""}${d.order_id?" · "+d.order_id:""}`+((d.callbacks||[]).length?` · callback for ${d.callbacks.map(c=>c.owner).join(", ")}`:""));refreshSide();loadFu();loadQueue()}
  else if(e.kind==="line")addSys({nudge:"Line silent: Priya asks if they can hear her",no_reply:"Still silent: short goodbye, then the call ends with a callback",wrap_up:"6 minutes: Priya wraps up from her next reply",hard_stop:"8 minutes: one goodbye, then the call ends",cut:"Call ended by the time limit"}[e.data.action]||e.data.action,"warn");
  else if(e.kind==="retry")addSys(`Gemini busy (${d.error}), retrying ${d.model}, attempt ${d.attempt}`,"warn")
  else if(e.kind==="error")addSys(d.message,"bad")}
 renderState(r.state)}catch(err){}setTimeout(poll,700)}
async function refreshSide(){const k=await api("/api/kpis");
 $("kpis").innerHTML=[["calls",k.calls],["orders",k.orders],["conversion",k.conversion_pct+"%"],["order value",inr(k.order_value_inr)],["avg order",inr(k.avg_order_value_inr)],["lines/order",k.lines_per_order],["cancelled",k.cancelled]].map(([a,b])=>`<div class="kpi"><b>${b}</b><span>${a}</span></div>`).join("");
 const o=await api("/api/outputs");const blk=(t,arr,f)=>arr.length?`<details open><summary>${t} (${arr.length})</summary>${arr.map(f).join("")}</details>`:"";
 $("outputs").innerHTML=blk("Orders (OMS JSON)",o.orders,x=>`<details><summary>${esc(x.order_id)} · ${esc(x.retailer_name)} · ${inr(x.total_value_inr)} · ${esc(x.confirmation_status)}</summary><pre>${esc(JSON.stringify(x,null,2))}</pre></details>`)
 +blk("Cancellations",o.cancellations,x=>`<pre>${esc(x.reason_category||x.type)} · ${esc(x.details||x.retailer_words_after_request||x.retailer_words||"")}${x.improvement_suggestion?" · improve: "+esc(x.improvement_suggestion):""}</pre>`)
 +blk("Callbacks",o.callbacks,x=>`<pre>${esc(x.retailer_id)} · ${esc(x.owner||"")} · due ${esc(String(x.due_at||x.preferred_time||"").replace("T"," "))} · ${esc(x.reason)}</pre>`)
 +blk("Escalations",o.escalations,x=>`<pre>${esc(x.type)} · ${esc(x.retailer_id)} · ${esc(x.details)}</pre>`)
 +blk("Market insights",o.insights,x=>`<pre>${esc(x.retailer_id)} · ${esc(x.details)}</pre>`)
 +blk("Do-not-call updates",o.dnc_updates,x=>`<pre>${esc(x.retailer_id)} · ${esc(x.reason)}</pre>`)||'<div class="empty">Orders, callbacks, escalations and insights appear here.</div>'}
let fuTab="redial",fuData=null;
const when=s=>{s=String(s||"");return s.slice(5,10).split("-").reverse().join("/")+" "+s.slice(11,16)};
function fuItem(i){const kind=i.kind==="CALLBACK"?"":`<span class="pill">${i.kind==="COMPLAINT_CHECK"?"complaint check":"discount note"}</span>`;
 const st=i.status==="IN_PROGRESS"?'<span class="pill warn">in progress</span>':i.status==="ATTEMPT_FAILED"?`<span class="pill warn">not reached ×${i.attempts}</span>`:i.status==="OPEN"?'<span class="pill">open</span>':`<span class="pill ${i.status==="DONE"?"ok":""}">${esc(i.status.toLowerCase().replace(/_/g," "))}</span>`;
 const btn=i.status==="DONE"||i.status==="CANCELLED"||i.status==="HANDED_TO_HUMAN"?"":(i.lane==="HUMAN"&&i.status!=="IN_PROGRESS"?`<button data-fu="${i.id}" data-st="IN_PROGRESS">Start</button>`:"")+`<button data-fu="${i.id}" data-st="DONE">Done</button>`;
 const cart=i.open_cart&&i.open_cart.length?` · open cart: ${i.open_cart.map(l=>esc(l.qty+" × "+(l.product||l.sku_id))).join(", ")}`:"";
 return `<div class="fu ${i.overdue?"over":""}"><div class="h"><b>${esc(i.retailer_name||i.retailer_id)}</b><span class="m">${esc(i.retailer_id)}</span>${kind}${st}${btn}</div>
 <div class="r">${esc(i.owner)} · due ${when(i.due_at)}${i.overdue?" (overdue)":""}${i.outside_window?" · outside calling window, retailer asked":""}${i.no_callback?" · no call promised":""}</div>
 <div class="r">${esc(i.reason||"")}${i.preferred_time&&!String(i.preferred_time).startsWith("as soon")?" · asked: "+esc(i.preferred_time):""}${i.order_id?" · order "+esc(i.order_id):""}${cart}</div></div>`}
function renderFu(){if(!fuData)return;const list=fuTab==="redial"?fuData.redial:fuTab==="sales"?fuData.sales_team:fuData.closed;
 $("fucount").textContent=`· ${fuData.redial.length} redial · ${fuData.sales_team.length} sales team`;
 ["tRed","tSales","tDone"].forEach((id,k)=>$(id).classList.toggle("on",["redial","sales","closed"][k]===fuTab));
 $("followups").innerHTML=list.length?list.map(fuItem).join(""):`<div class="empty">${fuTab==="redial"?"No redial pending. Cut calls, unconfirmed carts and \"call me later\" land here.":fuTab==="sales"?"Nothing for the sales team. Sales-rep requests, half-done cancels, complaints and discount asks land here.":"Nothing closed yet."}</div>`;
 document.querySelectorAll("[data-fu]").forEach(b=>b.onclick=async()=>{try{await post(`/api/followups/${b.dataset.fu}/status`,{status:b.dataset.st});await loadFu();loadQueue()}catch(e){addSys(e.message,"bad")}})}
async function loadFu(){fuData=await api("/api/followups");renderFu()}
$("tRed").onclick=()=>{fuTab="redial";renderFu()};$("tSales").onclick=()=>{fuTab="sales";renderFu()};$("tDone").onclick=()=>{fuTab="closed";renderFu()};
async function start(mode){busy=true;buttons();try{await post("/api/call/start",{retailer_id:sel,mode});if(mode==="voice")addSys("Speak now: the agent is listening on this computer's microphone.")}catch(e){addSys(e.message,"bad")}busy=false;buttons()}
async function say(){const v=$("sayIn").value.trim();if(!v)return;$("sayIn").value="";busy=true;buttons();try{await post("/api/call/say",{text:v})}catch(e){addSys(e.message,"bad")}busy=false;buttons();$("sayIn").focus()}
$("bText").onclick=()=>start("text");$("bVoice").onclick=()=>start("voice");
$("bHang").onclick=async()=>{try{await post("/api/call/hangup")}catch(e){addSys(e.message,"bad")}};
$("bSay").onclick=say;$("sayIn").onkeydown=e=>{if(e.key==="Enter")say()};$("win").onchange=loadQueue;$("rid").onkeydown=e=>{if(e.key==="Enter"&&e.target.value.trim())pick(e.target.value.trim().toUpperCase()).catch(x=>addSys(x.message,"bad"))};
loadQueue();refreshSide();loadFu();poll();setInterval(refreshSide,8000);setInterval(()=>{loadFu();if(!state.active)loadQueue()},30000);
</script></body></html>"""


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description="Demo console for the GT telecalling agent")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--text-model", default=TEXT_MODEL)
    ap.add_argument("--live-model", default=LIVE_MODEL)
    a = ap.parse_args()
    print(f"Open http://{a.host}:{a.port}  (text model {a.text_model}, live model {a.live_model})")
    uvicorn.run(create_app(text_model=a.text_model, live_model=a.live_model), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
