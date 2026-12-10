# Marico GT telecalling agent

## Quick start

    pip install -r requirements.txt
    python -m pytest -q                                  # offline tests, no API key needed
    # set your Gemini key first (PowerShell: $env:GEMINI_API_KEY="..."; bash: export GEMINI_API_KEY=...)
    python ui.py                                         # demo console: open http://127.0.0.1:8000
    python voice_agent.py --mode text --retailer R002    # a call in the terminal, typing as the retailer

A real call from the demo console is in `samples/`: the transcript with every tool call, and the OMS order JSON
it produced.

An AI telecaller ("Priya") that phones General Trade retailers, recommends a replenishment order, offers one
cross-sell, takes the order in the retailer's language and writes an OMS-ready JSON. The LLM owns the
conversation; deterministic Python owns every fact (stock at the mapped distributor, billing price, units,
cart, totals, confirmation). See `architecture_final.md`.

## Run

    pip install -r requirements.txt
    python -m pytest -q                      # all offline tests, no API key needed

    # GEMINI_API_KEY must be set in the environment for the next commands
    python ui.py                             # demo console, open http://127.0.0.1:8000
    python voice_agent.py --mode text --retailer R002    # type as the retailer
    python voice_agent.py --mode voice --retailer R002   # talk through mic + speaker (Gemini Live)
    python live_smoke.py --scenario order|cancel|switch  # scripted Live check without a mic
    python scenario_harness.py --only CS01,CS04 -v     # the 19 Call_Scenarios with a simulated retailer
    python data_engine.py R002               # data validation, call queue, pre-call brief

Models are config: `TEXT_MODEL` / `LIVE_MODEL` in `voice_agent.py`, or `--model` / `--text-model` / `--live-model`.
`gemini-4-live` needs API version v1beta (`GEMINI_API_VERSION`, default v1beta).

## Files

| File | Layer | What it does |
|---|---|---|
| `data_engine.py` | 0, 1, 3 | Excel to SQLite + validation; decision engine (call queue, recommendations, cross-sell, pre-call brief); `CallSession` with the 10 guardrail tools; outputs under `outputs/` |
| `voice_agent.py` | 2 | System prompt from the brief; Gemini Live voice loop (16 kHz in, 24 kHz out, barge-in, transcripts); text mode with the same tools; language-switch notes; false-claim guard |
| `ui.py` | 4 | Demo console: call queue, pre-call brief, live transcript, live cart at billing price, every tool call (OK / BLOCKED + reason), outputs, KPIs; text or voice calls |
| `live_smoke.py` | test | Scripted Live calls (order, cancel, language switch) without a microphone |
| `samples/` | example | One real console call (`transcript_CALL-0B97A903.json`: verify, recommend, cross-sell refused, read-back, confirm, quantity changed after confirming and re-confirmed, a complaint logged, a switch to Telugu, goodbye) and the order it wrote (`order_ORD-20261209-2A2C6D.json`, revision 2, at billing price). Synthetic retailer data. Recorded before the read-back fix, so the read-back is said twice |
| `scenario_harness.py` | test | Runs the 19 Call_Scenarios against the agent with a simulated retailer and grades each call on facts; report in `outputs/harness/<run>/report.md` |
| `test_*.py` | test | Offline tests with a scripted fake model |

Outputs: `outputs/orders/*.json` (OMS), `callbacks`, `escalations`, `insights`, `cancellations`, `dnc_updates`,
`call_log` (.jsonl) and `transcripts/<call_id>.json`.

## Guardrails (enforced in code, not in the prompt)

- Identity gate (CS15): history and recommendations unlock only after the retailer is verified.
- Stock only at the retailer's mapped distributor; never above Available_Stock_Units, with alternatives offered (CS03, CS13).
- Order value at Distributor_Billing_Price_INR only, never MRP.
- Unit gate (CS07): box, case and peti are never converted; litres only for litre packs; dozen = 12.
- Change of quantity is an update, not an add, so 10 then 15 means 15 (CS04).
- Cross-sell revealed only after the first cart line, offered once.
- Confirm needs a read-back of the latest cart and an explicit yes (CS17), and the yes must be the retailer's own words spoken after the read-back: a "yes" the model says itself is refused. end_call needs the retailer to have spoken after the outcome (or said goodbye).
- One summary reply after tool calls (voice and text): whatever Priya says in the same breath as a tool call is not played; the retailer hears only the reply made after the last tool result, which sums up every result once. Dropped speech is logged as held_back_replies and the wait before each reply as reply_timing (voice, at most PRIYA_SUMMARY_HOLD_S).
- Second unclear input escalates to a human callback (CS18). DNC is persisted immediately (CS16).
- Cancellation is two-step and server-owned: the agent must ask why and how to improve. A confirmed order is never cancelled by the system: confirming closes any open cancel request, and a request left half-done at hang-up keeps the order, flags it for a person to check before dispatch and books a callback.
- Callbacks are never left to the model alone. Every call that ends with an unconfirmed cart, an unsaved change, a half-done cancel or a sales-rep request books an as-soon-as-possible callback (with the open cart), and so does every call the system cuts itself (8-minute limit, silent line, technical failure), even after an order. One per call: a time the retailer chose stands. Never after do-not-call or a wrong number.
- Every callback has an owner, a due time and a status (`callback_status.jsonl`). Two lanes: **Priya redials** (cut call, time limit, silent line, unconfirmed cart, "call me later"): due callbacks go to the top of the call queue, are held out until the time the retailer asked, are marked done when she reaches them, and after 3 failed tries go to a person. **Sales team** (the retailer's distributor team; the Excel has no rep names): sales rep wanted, half-done cancel or unsaved change (due in 2 h, before dispatch), complaint checks and discount notes (24 h, no call promised to the retailer). Priya never calls over an open sales-team callback. `notifications.jsonl` is the stub for email / WhatsApp / CRM. The console has a Follow-ups panel with Start / Done.
- A yes to Priya's offer of a sales rep or a call back is honoured by the code: it books the callback and escalation even if the model forgets, and it is never read as a yes to cancelling.
- Ending a call (voice): normally through end_call right after Priya's goodbye. Fallbacks, never while the retailer is talking: 8 s of silence after her closing line or 15 s after "anything else?" ends it; a silent line before any outcome gets one "can you hear me?" after 10 s and a goodbye + callback 10 s later; at 6 minutes she wraps up from her next reply; at 8 minutes one goodbye and the call ends (ASAP callback booked, unconfirmed cart saved and picked up by the next call).
- A placed order can be changed in place (only the lines the retailer mentions), then read back and re-confirmed as the same order with a revision number; the call ends through end_call once the retailer says that is all.
- The agent's words are checked against real state after every turn; a false "order confirmed / cancelled" is corrected.
- Language follows the retailer on every switch (script + Hinglish detection); Assamese is tier 2 (offer Hindi/English or a callback).
