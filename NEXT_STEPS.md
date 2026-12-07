# Next steps

Done: Step 1, data_engine.py (Layers 0, 1, 3), 23 tests passing.

## Step 2: voice_agent.py (Gemini Live), next
Needs from guru: the exact Live model ID you can access (gemini-3.8-live is the newest found; "gemini-4-live" not found) and a GEMINI_API_KEY (AI Studio) or Vertex project.
1. System prompt built from the pre-call brief: persona (Marico sales rep, warm, short turns), language + tier, call flow (greet & verify -> permission -> replenish -> 1x cross-sell -> full read-back -> explicit yes -> close), hard rules (never state a price/stock/total that did not come from a tool).
2. google-genai `client.aio.live.connect(model=MODEL_ID)` with TOOL_SCHEMAS as function declarations; route each tool call to `CallSession.call_tool` and send the FunctionResponse back.
3. Audio loop: mic 16 kHz PCM in, speaker 24 kHz PCM out (sounddevice), barge-in, input/output transcriptions printed with tool calls.
4. Text mode with the same tools and prompt (typing instead of mic), the demo fallback and the test harness's engine.
5. Smoke test in Hindi, Hinglish, Tamil and one Assamese retailer.

## Step 3: scenario_harness.py (built)
An LLM plays the retailer for each of the 19 Call_Scenarios and talks to the real agent in text mode (same prompt,
tools, cart and gates). Each call is graded on facts: scenario checks from Pass_Criteria, universal rules (stock,
billing price, read-back then wait for yes), a said-vs-did honesty check, and an optional LLM judge.

    python scenario_harness.py --list                 # which retailer/SKU each scenario uses (no API calls)
    python scenario_harness.py --only CS01,CS04 -v    # try two first, watching the conversation
    python scenario_harness.py                        # all 19 -> outputs/harness/<run>/report.md
    python -m pytest -q test_scenario_harness.py      # offline tests of the harness itself

Next: run all 19, then tighten the prompt until 19/19.

## Step 4: ui.py + deliverables
FastAPI page with 3 panels (transcript, live cart + billing total, tool calls / guardrail triggers). Write-ups: architecture, business logic (when/what/how much/cross-sell/escalate), impact, 5-lakh scale roadmap, production roadmap, data-quality notes.

## Run Step 1 now
    pip install pandas openpyxl pytest
    python data_engine.py R002
    python -m pytest -q test_data_engine.py
