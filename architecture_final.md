# Final architecture (agreed 2026-12-07, guru's v-final + Claude amendments)

Base: guru's final doc (posted in thread 2026-12-07 8:02 PM IST): L0 Excel->SQLite + outputs; L1 deterministic pre-call engine; L2 Gemini Live voice; L3 guardrail tools on server-side CallSession (8 agreed here, 10 today: see below); L4 demo UI (transcript / cart / tool calls) + 19-scenario text harness; 5-lakh scale roadmap; build order data_engine -> voice_agent -> test_scenarios -> ui + docs.

10 tools (the 8 agreed on 2026-12-07, plus cancel_order and end_call added in Step 2): verify_retailer_identity, search_sku_and_stock, update_cart, get_cart_summary, confirm_and_submit_order, schedule_callback, set_do_not_call, log_escalation_or_insight, cancel_order, end_call.

Amendments (Claude, built into Step 1):
1. confirm_and_submit_order hard-gated: requires get_cart_summary after last cart mutation (covers CS17).
2. "N litre Saffola Gold" -> P006 per README, but clarify if retailer history has P007 (5 L).
3. Failed-clarification counter in CallSession -> escalate at 2 (CS18).
4. Stock cap offers follow-up for remainder (CS13).
5. Data notes: README says 20 scenarios / 100 inventory rows; sheets have 19 / 200 (10 dist x 20 SKU). MOQ = 1 for all SKUs. DNC: R001, R025, R082. Stock snapshot date 2026-11-20.
6. Model id configurable; "gemini-4-live" unverified, latest found gemini-3.8-live.
7. language_tier in pre-call brief (Assamese = tier 2: offer Hindi/English or callback).
