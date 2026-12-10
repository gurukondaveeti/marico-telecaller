# Next steps

Done
- Step 1: `data_engine.py` (data, decision engine, 10 guardrail tools).
- Step 2: `voice_agent.py` (Gemini Live voice + text mode), cancel flow, language switching, false-claim guard. Live-tested in Hindi, Telugu and English with `live_smoke.py`.
- Step 4a: `ui.py` demo console (`python ui.py`, then http://127.0.0.1:8000).

Open
- Step 3: scenario harness (`scenario_harness.py`, merged from PR 1). An LLM plays the retailer for each of the 19
  Call_Scenarios against the real agent in text mode; each call is graded on facts (Pass_Criteria checks, stock,
  billing price, read-back then the retailer's yes, a said-vs-did honesty check). Still to do: run all 19 when the
  Gemini quota allows, in small batches, and fix any failures:
      python scenario_harness.py --list                                   # no API calls
      python scenario_harness.py --model gemini-3.5-flash --no-judge --only CS01,CS02,CS03
      python -m pytest -q test_scenario_harness.py                        # offline tests of the harness
- Step 4b: written deliverables: architecture and stack, business logic (when to call, what, how much, when to cross-sell, when to escalate), business impact, 5-lakh calls/day scale roadmap, production roadmap, data-quality notes (README says 20 scenarios and 100 inventory rows; the workbook has 19 and 200).
