"""
live_smoke.py — check the Gemini Live connection WITHOUT a mic.
Connects to the Live model with our prompt + 8 tools, sends scripted retailer turns as text,
prints the agent's transcribed speech and every tool call. Proves: model id, key, tool wiring.

    python live_smoke.py                 # R002, default model from voice_agent.LIVE_MODEL
    python live_smoke.py --model gemini-4-live --retailer R002
"""
import argparse
import asyncio
import json

from google.genai import types

from data_engine import CallSession, DataStore
from voice_agent import summary_reply, NOT_HEARD_NOTE, MAX_CLAIM_CORRECTIONS, human_note, language_note, observe_language, KICKOFF, LIVE_MODEL, _client, _function_declarations, build_system_prompt, console_events

SCENARIOS = {
    "order": [
        "Haan ji, main hi bol raha hoon, Modern Kirana Store.",
        "Haan bolo, do minute hai.",
        "Set Wet deo 4 piece de do.",
        "Bas itna hi.",
        "Haan, confirm kar do.",
    ],
    "cancel": [  # order, confirm, then cancel: Priya must ask why before cancel_order goes through
        "Haan ji, main hi bol raha hoon, Modern Kirana Store.",
        "Haan bolo, do minute hai.",
        "Set Wet deo 4 piece de do.",
        "Bas itna hi.",
        "Haan, confirm kar do.",
        "Arre nahi, yeh order cancel kar do.",
        "Abhi dukaan mein deo kaafi pada hai, bik nahi raha.",
        "Nahi, abhi kuch nahi chahiye.",
        "Agle mahine call karna, aur naye scheme ho to batana.",
    ],
    "switch": [  # starts in Hindi, switches to Telugu mid-call, then English: Priya must follow every switch
        "Haan ji, main hi bol raha hoon, Modern Kirana Store.",
        "Haan bolo, do minute hai.",
        "సెట్ వెట్ డియో నాలుగు పీసులు కావాలి.",
        "ఇంతే, ఇంకేమీ వద్దు.",
        "సరే, కన్ఫర్మ్ చేయండి.",
        "Okay, thank you. When will it be delivered?",
    ],
    "loop": [  # Telugu, from CALL-45C9AAB8 / CALL-1C55F6B1 (use --retailer R014): yes to last time's quantity,
               # a correction, then confirm. Checks one reply per turn and no order without the retailer's yes.
        "Avunandi, nenu Kumar Stores owner ni.",
        "Matladudam andi.",
        "Avunandi, kavalandi.",
        "Ledu, padhi peeculu cheseyandi.",
        "Inkemi ledu andi.",
        "Sare andi, confirm cheyandi.",
        "Ledu, chalu andi.",
    ],
}
TURNS = SCENARIOS["order"]
REPLY_TIMEOUT_S = 25


async def main(rid: str, model: str, turns: list[str] = TURNS) -> None:
    session = CallSession(DataStore(), rid)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system_prompt(session),
        tools=_function_declarations(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )
    client = _client(live=True)
    print(f"Connecting to {model} ...")
    try:
        async with client.aio.live.connect(model=model, config=config) as live:
            print("Connected.\n")
            for turn in [KICKOFF] + turns:
                model_text = turn
                if turn != KICKOFF:
                    session.note_user_turn(turn)
                    console_events("user_transcript", {"text": turn})
                    if (lang := observe_language(session, turn)):
                        console_events("language", {"lang": lang})
                        model_text = language_note(lang) + " " + turn
                    if (hn := human_note(session, turn)):
                        model_text = hn + " " + model_text
                await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=model_text)]),
                                               turn_complete=True)
                buf, audio, segs, cur = [], [0], [], []

                async def collect():
                    waiting = True
                    while waiting:  # after a tool response the model speaks in a NEW turn: keep listening
                        tool_used = False
                        async for msg in live.receive():
                            if msg.tool_call:
                                tool_used = True
                                said_with_call = "".join(cur).strip()  # same rule as the voice call: not heard
                                if said_with_call:
                                    segs.append((said_with_call, True))
                                cur.clear()
                                resps = []
                                calls = list(msg.tool_call.function_calls or [])
                                for i, fc in enumerate(calls):
                                    args = dict(fc.args or {})
                                    res = session.call_tool(fc.name, args)
                                    console_events("tool", {"name": fc.name, "args": args, "result": res})
                                    if said_with_call and i == len(calls) - 1:
                                        res = {**res, "retailer_heard": NOT_HEARD_NOTE}
                                    resps.append(types.FunctionResponse(id=fc.id, name=fc.name, response=res))
                                await live.send_tool_response(function_responses=resps)
                            sc = msg.server_content
                            if sc:
                                if sc.output_transcription and sc.output_transcription.text:
                                    buf.append(sc.output_transcription.text)
                                    cur.append(sc.output_transcription.text)
                                if sc.model_turn:
                                    for p in sc.model_turn.parts or []:
                                        if p.inline_data and p.inline_data.data:
                                            audio[0] += len(p.inline_data.data)
                                if sc.turn_complete:
                                    if "".join(cur).strip():
                                        segs.append(("".join(cur).strip(), False))
                                    cur.clear()
                                    break
                        waiting = tool_used

                try:
                    await asyncio.wait_for(collect(), timeout=REPLY_TIMEOUT_S)
                except asyncio.TimeoutError:  # model went quiet after a tool result: move on, don't hang
                    buf.append(f"  (no reply within {REPLY_TIMEOUT_S}s)")
                # Same rules as the voice call: what she said with a tool call is not heard (one summary reply
                # after the last tool result), and after her question further replies are held back.
                heard, held, _ = summary_reply(segs)
                finals = [t for t, with_call in segs if t and not with_call]
                if len(finals) > 1:
                    keep = next((i for i, t in enumerate(finals) if t.rstrip().endswith("?")), len(finals) - 1)
                    heard, held = " ".join(finals[:keep + 1]), held + finals[keep + 1:]
                if held:
                    session.held_back.append({"turn": session.user_turns, "text": " ".join(held)})
                    console_events("held_back", {"text": " | ".join(held)})
                buf = [heard] if segs else buf
                session.note_agent_text("".join(buf))
                console_events("agent_transcript", {"text": "".join(buf).strip() + f"  [{len(segs)} model turns]"})
                # Guard, same as voice mode: a false "confirmed"/"cancelled" claim gets corrected at once.
                fix = session.check_agent_claims("".join(buf))
                if fix and len(session.claim_corrections) <= MAX_CLAIM_CORRECTIONS:
                    console_events("correction", {"note": fix})
                    await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=fix)]),
                                                   turn_complete=True)
                    buf, audio = [], [0]
                    try:
                        await asyncio.wait_for(collect(), timeout=REPLY_TIMEOUT_S)
                    except asyncio.TimeoutError:
                        buf.append(f"  (no reply within {REPLY_TIMEOUT_S}s)")
                    session.note_agent_text("".join(buf))
                    console_events("agent_transcript", {"text": "".join(buf).strip() + f"  [{audio[0]} bytes audio]"})
                if session.ended:
                    break
    finally:  # always log the call, even if the connection drops
        print("\nCall log:", json.dumps(session.close(), ensure_ascii=False))
        print("Order:", session.order_id, "| outcome:", session.outcome,
              "| replies held back:", len(session.held_back))
        cancels = [e for e in session.events if e["tool"] == "cancel_order"]
        for e in cancels:
            print("  cancel_order ->", e["result"].get("status") or e["result"].get("error"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retailer", default="R002")
    ap.add_argument("--model", default=LIVE_MODEL)
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), default="order")
    a = ap.parse_args()
    asyncio.run(main(a.retailer, a.model, SCENARIOS[a.scenario]))
