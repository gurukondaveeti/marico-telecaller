# Marico GT telecalling agent

Step 1 done: `data_engine.py` = Layer 0 (data + outputs), Layer 1 (decision engine), Layer 3 (8 guardrail tools).

    pip install pandas openpyxl pytest
    python data_engine.py R002          # validation report, call queue, brief for a retailer
    python -m pytest -q test_data_engine.py   # 23 guardrail tests

- `DataStore`: Excel -> SQLite, validation issues in `store.issues`, outputs under `outputs/` (orders/*.json, callbacks / escalations / insights / dnc_updates / call_log .jsonl).
- `DecisionEngine`: `call_queue(now)`, `recommendations(rid)`, `cross_sell(rid)`, `build_brief(rid)` (public part vs identity-gated part).
- `CallSession(store, rid)`: refuses DNC retailers. `call_tool(name, args)` dispatches the 8 tools; `TOOL_SCHEMAS` are ready for Gemini function declarations. `close()` writes the call log.

Guardrails: identity gate (CS15), stock at mapped distributor only, billing price only, unit gate (box/case/peti never converted, CS07; litres only for litre packs; dozen = 12), add-on-existing blocked so 10 -> 15 is an update not 25 (CS04), stock cap with available qty + alternatives (CS03/CS13), cross-sell revealed only after the first cart line and only once, confirm requires a read-back of the latest cart (CS17), second UNCLEAR_INPUT escalates (CS18), DNC persisted (CS16).

Step 3: `scenario_harness.py` runs the 19 Call_Scenarios against the agent with a simulated retailer and writes a
pass/fail report (`outputs/harness/<run>/report.md`). See NEXT_STEPS.md for commands.
