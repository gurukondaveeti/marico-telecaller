"""Offline test of the text-mode tool loop with a scripted fake model (no API key needed)."""
import json
from google.genai import types

from data_engine import CallSession, DataStore
from voice_agent import TextAgent, build_system_prompt


def _resp(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


class FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate_content(self, model, contents, config):
        self.calls.append(contents[-1])
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script):
        self.models = FakeModels(script)


def fc(name, **args):
    return types.Part(function_call=types.FunctionCall(name=name, args=args))


def test_prompt_has_no_gated_data(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    p = build_system_prompt(s)
    assert "Modern Kirana Store" in p and "Hindi" in p
    assert "D001" not in p and "3555" not in p          # gated data only after verification


def test_text_loop_runs_tools_and_places_order(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    script = [
        _resp(types.Part(text="Namaste! Main Marico se Priya bol rahi hoon. Kya Modern Kirana Store se baat ho rahi hai?")),
        _resp(fc("verify_retailer_identity", is_verified=True)),
        _resp(types.Part(text="Dhanyavaad ji. Do minute hai?")),
        _resp(fc("search_sku_and_stock", query="Set Wet deodorant")),
        _resp(fc("update_cart", sku_id="P015", qty=4, unit="piece", action="add")),
        _resp(fc("get_cart_summary")),
        _resp(types.Part(text="Set Wet Deodorant 150 ml ke 4 pieces, total 704 rupaye. Confirm kar doon?")),
        _resp(fc("confirm_and_submit_order", retailer_said_yes=True)),
        _resp(types.Part(text="Order ho gaya. Dhanyavaad!")),
    ]
    events = []
    a = TextAgent(s, client=FakeClient(script), model="fake", on_event=lambda k, d: events.append((k, d)))
    assert "Marico" in a.opening()
    assert "Do minute" in a.respond("Haan ji, main hi hoon")
    assert "704" in a.respond("Set Wet deo 4 piece")
    assert "Order" in a.respond("Haan confirm")
    assert s.order_id and s.outcome == "ORDER_PLACED"
    tools = [d["name"] for k, d in events if k == "tool"]
    assert tools == ["verify_retailer_identity", "search_sku_and_stock", "update_cart", "get_cart_summary",
                     "confirm_and_submit_order"]
    assert s._cart_lines()["total_value_inr"] == 4 * 176


def test_model_cannot_skip_readback(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True  # identity gate is tested in test_identity_*
    script = [
        _resp(fc("update_cart", sku_id="P015", qty=2, unit="piece", action="add")),
        _resp(fc("confirm_and_submit_order", retailer_said_yes=True)),   # tries to skip the read-back
        _resp(types.Part(text="Pehle main order padh ke sunati hoon.")),
    ]
    a = TextAgent(s, client=FakeClient(script), model="fake")
    a.respond("2 Set Wet deo, confirm kar do")
    assert s.order_id is None and s.events[-1]["result"]["error"] == "readback_required"



def test_prompt_follows_every_language_switch(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R002"))
    assert "MOST RECENT sentence" in p and "Telugu" in p
    assert "Do not wait for them" in p and "EXAMPLES of tone only" in p


def test_language_detection_script_and_latin(tmp_path):
    from voice_agent import observe_language
    s = CallSession(DataStore(out_dir=tmp_path), "R002")          # home language Hindi
    assert observe_language(s, "Haan bolo, do minute hai.") is None
    assert observe_language(s, "సెట్ వెట్ డియో నాలుగు పీసులు కావాలి.") == "Telugu"
    assert observe_language(s, "ఇంతే, ఇంకేమీ వద్దు.") is None       # still Telugu: no repeat note
    assert observe_language(s, "Okay, thank you. When will it be delivered?") == "English"
    assert observe_language(s, "Theek hai, kal bhej dena bhai.") == "Hindi"
    assert [x["to"] for x in s.language_switches] == ["Telugu", "English", "Hindi"]


def test_text_mode_tells_model_about_switch(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    client = FakeClient([_resp(types.Part(text="సరే అండి."))])
    a = TextAgent(s, client=client, model="fake")
    a.respond("సెట్ వెట్ డియో నాలుగు పీసులు కావాలి.")
    sent = client.models.calls[-1].parts[0].text
    assert sent.startswith("[Note: the retailer is now speaking Telugu.")


def test_claim_detector_multilingual():
    from data_engine import agent_claims
    assert agent_claims("I have now confirmed your order for 4 pieces.") == {"confirmed"}
    assert agent_claims("Aapka order confirm ho gaya hai!") == {"confirmed"}
    assert agent_claims("మీ ఆర్డర్ కన్ఫర్మ్ అయిపోయింది!") == {"confirmed"}
    assert agent_claims("Aapka order cancel ho gaya hai.") == {"cancelled"}
    assert agent_claims("Kya main yeh order confirm kar doon?") == set()      # a question is not a claim
    assert agent_claims("ఈ ఆర్డర్ని కన్ఫర్మ్ చేయమంటారా?") == set()


def test_blocked_confirm_says_not_placed(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True  # identity gate is tested in test_identity_*
    s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})
    s.note_user_turn("haan")
    r = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})   # no read-back yet
    assert r["error"] == "readback_required" and "NOT PLACED" in r["NOT_DONE"]


def test_false_confirmation_is_corrected_in_text_mode(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.call_tool("verify_retailer_identity", {"is_verified": True})
    s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})
    script = [
        _resp(fc("confirm_and_submit_order", retailer_said_yes=True)),        # blocked: readback_required
        _resp(types.Part(text="I have now confirmed your order. Thank you!")),  # the lie
        _resp(types.Part(text="Sorry ji, the order is not placed yet. Let me read it back first.")),
    ]
    events = []
    a = TextAgent(s, client=FakeClient(script), model="fake", on_event=lambda k, d: events.append((k, d)))
    reply = a.respond("Okay confirm it")
    assert s.order_id is None
    assert any(k == "correction" for k, d in events)
    assert "not placed" in reply
    assert len(s.claim_corrections) == 1 and s.close()["claim_corrections"]


def test_true_confirmation_is_not_flagged(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True  # identity gate is tested in test_identity_*
    s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert s.check_agent_claims("Aapka order confirm ho gaya hai!") is None


def test_call_81163acb_telugu_in_assamese_script_switches(tmp_path):
    """Real voice call: Assamese opening, retailer spoke Telugu, ASR wrote it in Assamese/Bengali script."""
    from voice_agent import observe_language
    s = CallSession(DataStore(out_dir=tmp_path), "R080")             # opening language Assamese
    assert s.language == "Assamese"
    assert observe_language(s, "নাই নাই। চেপ্পু।") == "Telugu"         # "చెప్పు" written in Bengali script
    assert observe_language(s, "অ' হয়, হয়। সেইটো চেপ্পু।") is None    # still Telugu
    assert observe_language(s, "নাগে, আমি একদম খালি আছোঁ।") is None    # Assamese script alone doesn't switch back
    assert observe_language(s, "నేను ఏ భాషలో మాట్లాడుతున్నానో అర్థమవుతుందా మీకు?") is None
    assert s.language == "Telugu"
    assert observe_language(s, "মই অসমীয়াত কথা কম, বাৰু মোক দিয়ক") == "Assamese"   # real Assamese words do


def test_assamese_call_stays_assamese(tmp_path):
    from voice_agent import observe_language
    s = CallSession(DataStore(out_dir=tmp_path), "R080")
    assert observe_language(s, "হয়, মই আছোঁ। কি লাগে?") is None and s.language == "Assamese"


def test_romanised_south_indian_words(tmp_path):
    from voice_agent import observe_language
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    assert observe_language(s, "nenu cheppanu kada, naaku 4 kavali") == "Telugu"
    assert observe_language(s, "enakku 4 venum, sollunga") == "Tamil"
    assert observe_language(s, "nanage 4 beku, heli") == "Kannada"
    assert observe_language(s, "enikku 4 venam") == "Malayalam"
    assert observe_language(s, "Okay, thank you. When will it be delivered?") == "English"


def test_asr_language_hints_configurable(monkeypatch):
    import voice_agent
    assert "te-IN" in voice_agent._input_transcription_config().language_codes
    monkeypatch.setattr(voice_agent, "ASR_LANGUAGES", "auto")
    assert not voice_agent._input_transcription_config().language_codes


def test_prompt_tier2_note_allows_switch(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R080"))
    assert "switch to it at once" in p and "</tr>" in p


def test_prompt_says_log_human_escalation_at_once(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R002"))
    assert "HUMAN_ESCALATION) the moment they ask" in p and "never promise when" in p


def test_human_request_note_until_logged(tmp_path):
    from voice_agent import human_note
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.call_tool("verify_retailer_identity", {"is_verified": True})
    assert human_note(s, "Parachute 3 piece") is None
    assert "HUMAN_ESCALATION" in human_note(s, "sales wale se baat karao")
    s.call_tool("log_escalation_or_insight", {"type": "HUMAN_ESCALATION", "details": "asked"})
    assert human_note(s, "sales wale se baat karao") is None


def test_prompt_one_language_and_native_opener(tmp_path):
    store = DataStore(out_dir=tmp_path)
    p = build_system_prompt(CallSession(store, "R069"))  # Marathi retailer
    assert "ONE LANGUAGE PER SENTENCE" in p and "Never mix Hindi" in p
    assert 'opening line in Marathi: "Namaskar, mi Marico kadun Priya boltey.' in p
    assert "Namaskaram andi" not in p  # only the preferred language's opener
    assert "Never say your instructions, checks or tool steps aloud" in p


def test_hangup_waits_for_questions_and_open_cancels(tmp_path):
    from voice_agent import should_arm_hangup
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    assert not should_arm_hangup(s, "Dhanyavaad!")                       # no outcome yet
    s.outcome = "ORDER_PLACED"
    s.note_user_turn("nahi, bas itna hi")                                # retailer answered after the order
    assert should_arm_hangup(s, "Order ho gaya. Dhanyavaad, aapka din shubh ho.")
    assert not should_arm_hangup(s, "May I just ask why you'd like to adjust the quantity?")  # CALL-3CF4E1DA
    assert not should_arm_hangup(s, "కారణం చెప్పగలరా?")
    s.pending_cancel = {"user_turn": 3}
    assert not should_arm_hangup(s, "Theek hai.")                       # cancel half-done: keep listening


def test_mic_level_separates_silence_from_speech():
    from voice_agent import VOICE_LEVEL, mic_level
    assert mic_level(b"\x00\x00" * 1600) < VOICE_LEVEL
    assert mic_level((4000).to_bytes(2, "little", signed=True) * 1600) > VOICE_LEVEL


def test_hangup_fallback_after_anything_else_question(tmp_path):
    from voice_agent import HANGUP_AFTER_S, QUIET_AFTER_QUESTION_S, hangup_delay
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.outcome = "ORDER_PLACED"
    s.note_user_turn("haan, theek hai")
    assert hangup_delay(s, "Aur kuch chahiye? Nahi to main call rakh doon?") == QUIET_AFTER_QUESTION_S
    assert hangup_delay(s, "Dhanyavaad ji, namaste.") == HANGUP_AFTER_S
    s.amending = True
    assert hangup_delay(s, "Dhanyavaad ji.") is None                       # order change not confirmed yet


def test_prompt_has_end_call_and_in_place_change(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R002"))
    assert "end_call" in p and "CHANGING A PLACED ORDER" in p and "Do NOT cancel it" in p



def test_telugu_written_in_devanagari_is_detected(tmp_path):
    """CALL-5AF6AF49 turn 4: Telugu speech transcribed in Hindi letters on a Hindi call."""
    from voice_agent import observe_language
    s = CallSession(DataStore(out_dir=tmp_path), "R062")
    assert s.language == "Hindi"
    assert observe_language(s, "हाँ भेज दो, ले लो भाई, ठीक है") is None
    assert observe_language(s, "मुन्ने, नेई भाषा लो माटलुन्नानो कनपेटको।") == "Telugu"


def test_yes_to_an_unsaved_change_nudges_the_save(tmp_path):
    from voice_agent import confirm_note
    store = DataStore(out_dir=tmp_path)
    s = CallSession(store, "R002")
    s.verified = True  # identity gate is tested in test_identity_*
    sku = s.brief["gated"]["recommendations"][0]["sku_id"]
    s.call_tool("update_cart", {"sku_id": sku, "qty": 1, "action": "add"})
    assert confirm_note(s, "haan theek hai") is None            # not read back yet
    s.call_tool("get_cart_summary")
    assert "confirm_and_submit_order" in confirm_note(s, "haan theek hai")
    assert confirm_note(s, "nahi, ek aur add karo") is None
    s.note_user_turn("haan")
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert confirm_note(s, "haan") is None                      # nothing left to save
    s.note_user_turn("2 kar do")
    s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "action": "update"})
    assert "CHANGE" in confirm_note(s, "ठीक है")



def test_hindi_words_in_telugu_are_flagged(tmp_path):
    from voice_agent import MAX_LANGUAGE_NUDGES, hindi_leak_note
    s = CallSession(DataStore(out_dir=tmp_path), "R074")
    s.language = "Telugu"
    assert "Telugu" in hindi_leak_note(s, "Pichhli baar meeru 20 items teesukunnaru.")
    assert hindi_leak_note(s, "Gatha saari meeru 20 teesukunnaru andi.") is None
    s.language = "Hindi"
    assert hindi_leak_note(s, "Pichhli baar aapne 20 liye the.") is None
    s.language = "Telugu"
    for _ in range(MAX_LANGUAGE_NUDGES):
        hindi_leak_note(s, "theek hai")
    assert hindi_leak_note(s, "theek hai") is None                       # capped per call


def test_prompt_quotes_no_hindi_phrases_as_lines_to_say(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R074"))
    for phrase in ("Kya main yeh order confirm kar doon", "Aur kuch chahiye", "Aage ke liye", "Bilkul ji",
                   "Pichhli baar 500"):
        assert phrase not in p


def test_silence_after_the_order_waits_for_the_retailer(tmp_path):
    """Live CALL-1C55F6B1: the order was placed in the same turn as the retailer's correction (no yes from them),
    and the 15 s silence timer then cut the call. With no retailer words since the outcome, only a long silence
    may end it."""
    from voice_agent import QUIET_AFTER_QUESTION_S, HANGUP_AFTER_S, hangup_delay
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True
    sku = s.brief["gated"]["recommendations"][0]["sku_id"]
    s.call_tool("update_cart", {"sku_id": sku, "qty": 1, "action": "add"})
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert hangup_delay(s, "Selavu andi, manchi roju!") == QUIET_AFTER_QUESTION_S
    s.note_user_turn("chalu, bye")
    assert hangup_delay(s, "Selavu andi, manchi roju!") == HANGUP_AFTER_S


def test_summary_reply_keeps_only_the_reply_after_the_last_tool_result():
    from voice_agent import summary_reply
    steps = [("Sare andi, add chestunnanu.", True), ("", True), ("Parachute 10 pieces, total 1,760. Confirm cheyamantara?", False)]
    reply, dropped, idx = summary_reply(steps)
    assert reply.startswith("Parachute 10") and dropped == ["Sare andi, add chestunnanu."] and idx == [0]
    assert summary_reply([("Namaste ji. Kya yeh Modern Kirana hai?", False)]) == ("Namaste ji. Kya yeh Modern Kirana hai?", [], [])
    # nothing said after the tool result: the last thing she said with a tool call is used, not silence
    assert summary_reply([("Dhanyavaad ji, namaste!", True), ("", False)]) == ("Dhanyavaad ji, namaste!", [], [])


def test_text_mode_one_summary_reply_and_history_matches_what_was_heard(tmp_path):
    """CALL-D83C1688 in text mode: 'confirmed, thanks, bye' said together with the confirm call, then the reply
    after the result. The retailer gets one reply, and the dropped words are removed from the model's history."""
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    script = [
        _resp(types.Part(text="Namaste ji, kya yeh Modern Kirana Store hai?")),
        _resp(types.Part(text="Dhanyavaad ji, do minute hai?"), fc("verify_retailer_identity", is_verified=True)),
        _resp(types.Part(text="Dhanyavaad ji. Do minute baat kar sakte hain?")),
    ]
    events = []
    a = TextAgent(s, client=FakeClient(script), model="fake", on_event=lambda k, d: events.append((k, d)))
    a.opening()
    assert a.respond("Haan ji, main hi hoon") == "Dhanyavaad ji. Do minute baat kar sakte hain?"
    assert s.held_back[-1]["text"] == "Dhanyavaad ji, do minute hai?" and s.held_back[-1]["why"] == "spoken_with_tool_call"
    model_texts = [p.text for c in a.history if c.role == "model" for p in (c.parts or []) if p.text]
    assert "Dhanyavaad ji, do minute hai?" not in model_texts
    assert any(p.function_call for c in a.history for p in (c.parts or []))  # the tool call itself is kept


def test_reply_gate_drops_speech_before_a_tool_call_and_bounds_the_delay():
    from voice_agent import ReplyGate
    clock = [0.0]
    g = ReplyGate(2.0, lambda: clock[0])
    assert g.add_audio(b"a1") == [] and g.add_text("Order confirm ayindi.") is None
    assert g.tool_call() == ("", "Order confirm ayindi.")       # dropped, kept as fallback
    assert g.add_text(" Dhanyavadalu.") == " Dhanyavadalu."     # late transcript of the dropped speech
    assert g.fallback[1] == "Order confirm ayindi. Dhanyavadalu."
    assert g.add_audio(b"s1") == []                             # the summary reply: held until complete
    assert g.fallback is None                                   # she spoke again, the fallback is not needed
    assert g.finish() == ([b"s1"], "")
    # a long reply with no tool call starts playing after hold_s and then streams
    assert g.add_audio(b"l1") == []
    clock[0] = 2.5
    assert g.add_audio(b"l2") == [b"l1", b"l2"] and g.add_audio(b"l3") == [b"l3"]
    assert g.tool_call() == ("", "")                            # already heard: nothing to drop
    # dropped speech and then silence: played after SUMMARY_FALLBACK_S
    g.add_audio(b"bye"); g.add_text("Selavu andi!")
    g.tool_call()
    assert g.due_fallback() is None
    clock[0] = 10.0
    assert g.due_fallback() == ([b"bye"], "Selavu andi!")
    assert [e["end"] for e in g.log] == ["dropped_tool_call", "released_at_turn_end", "released_at_cap",
                                         "tool_call_after_heard", "dropped_tool_call"]
    assert g.log[2]["held_ms"] == 2500


def test_default_hold_is_under_a_second():
    import voice_agent
    assert voice_agent.SUMMARY_HOLD_S <= 1.0


def _placed_ready_r002(tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.note_user_turn("Haan ji, main hi hoon")
    s.call_tool("verify_retailer_identity", {"is_verified": True})
    s.note_user_turn("Set Wet deo 4 piece")
    assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})["ok"]
    s.call_tool("get_cart_summary", {})
    return s


def test_voice_replay_of_call_d83c1688_says_confirmed_once(monkeypatch, tmp_path):
    """Live CALL-D83C1688: 'confirmed, thanks, bye' spoken with confirm + end_call, end_call refused, then
    'confirmed... anything else?'. Now only the reply after the tool results is played."""
    s = _placed_ready_r002(tmp_path)
    script = [
        _msg(heard="Sare, confirm cheyandi."),
        _msg(said="Mee order confirm ayindi. Dhanyavadalu, selavu.", audio=b"early"),
        _msg(tool=("confirm_and_submit_order", {"retailer_said_yes": True})),
        _msg(tool=("end_call", {"reason": "done"})),
        _msg(said="Mee order confirm ayindi andi. Inkemaina kavala?", audio=b"summary"), _msg(done=True),
    ]
    played, rec = _replay(monkeypatch, s, script)
    assert played == [b"summary"]
    assert s.order_id and s.outcome == "ORDER_PLACED"
    assert s.held_back[0]["why"] == "spoken_with_tool_call" and s.held_back[0]["text"].startswith("Mee order confirm ayindi.")
    assert [t for n, t in s.agent_texts] == ["Mee order confirm ayindi andi. Inkemaina kavala?"]


def test_voice_replay_dropped_reply_is_played_if_nothing_follows(monkeypatch, tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    script = [
        _msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(heard="Avunandi."),
        _msg(said="Dhanyavadalu andi. Rendu nimishalu unda?", audio=b"early"),
        _msg(tool=("verify_retailer_identity", {"is_verified": True})), _msg(done=True),
    ]
    played, _ = _replay(monkeypatch, s, script)
    assert played == [b"open", b"early"]                          # never dead air


def test_prompt_says_she_speaks_only_as_priya(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R002"))
    assert "Never say the retailer's part" in p


# ── Voice loop replay (fake Gemini Live + fake sound card) ──────────────────
def _msg(**kw):
    from types import SimpleNamespace as NS
    sc = None
    if any(k in kw for k in ("heard", "said", "audio", "done", "interrupted")):
        sc = NS(interrupted=kw.get("interrupted", False),
                input_transcription=NS(text=kw["heard"]) if "heard" in kw else None,
                output_transcription=NS(text=kw["said"]) if "said" in kw else None,
                model_turn=NS(parts=[NS(inline_data=NS(data=kw["audio"]))]) if "audio" in kw else None,
                turn_complete=kw.get("done", False))
    tc = None
    if "tool" in kw:
        name, args = kw["tool"]
        tc = NS(function_calls=[NS(id="fc-" + name, name=name, args=args)])
    return NS(server_content=sc, tool_call=tc)


def _replay(monkeypatch, session, script, linger=0.3):
    """Runs run_voice against a scripted Live session. Returns (audio chunks played, call log). The demo-UI
    hang-up comes `linger` seconds after the script ends (longer to let the silence timers act first)."""
    import asyncio
    import sys
    from types import SimpleNamespace as NS
    import voice_agent

    played = []

    class _Stream:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def write(self, data): played.append(bytes(data))

    monkeypatch.setitem(sys.modules, "sounddevice", NS(RawInputStream=_Stream, RawOutputStream=_Stream))
    script_done = asyncio.Event()

    class _Live:
        async def send_client_content(self, **k): pass
        async def send_realtime_input(self, **k): pass
        async def send_tool_response(self, **k): pass
        async def receive(self):
            for m in script:
                if isinstance(m, BaseException):  # the connection drops here
                    script_done.set()
                    raise m
                yield m
                await asyncio.sleep(0)
            script_done.set()
            await asyncio.Event().wait()

    class _Connect:
        async def __aenter__(self): return _Live()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(voice_agent, "_client", lambda **kw: NS(aio=NS(live=NS(connect=lambda **k: _Connect()))))
    monkeypatch.setattr(voice_agent, "print", lambda *a, **k: None, raising=False)

    async def go():
        stop = asyncio.Event()
        async def stopper():
            await script_done.wait()
            await asyncio.sleep(linger)
            stop.set()
        t = asyncio.create_task(stopper())
        rec = await voice_agent.run_voice(session.retailer_id, "fake-live", on_event=lambda *a: None,
                                          session=session, stop=stop)
        await t
        return rec

    return played, asyncio.run(go())


def test_voice_replay_of_call_1c55f6b1_one_reply_and_no_self_yes(monkeypatch, tmp_path):
    """Live CALL-1C55F6B1: after one retailer sentence she spoke four more times (repeat read-back, the retailer's
    'yes' in her voice, 'confirmed', goodbye) and the order was placed. Replayed: only the first reply is played,
    the order is not placed and the call stays open."""
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    sku = "P001"
    script = [
        _msg(said="Namaskaram andi, idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(heard="Yes, yes."), _msg(tool=("verify_retailer_identity", {"is_verified": True})),
        _msg(said="Dhanyavadalu andi. Enni packets kavali?", audio=b"ask"), _msg(done=True),
        _msg(heard="50 packets."), _msg(tool=("update_cart", {"sku_id": sku, "qty": 50, "action": "add"})),
        _msg(tool=("get_cart_summary", {})),
        _msg(said="Parachute 50 packets, total vachindi. Confirm cheyamantara?", audio=b"readback"), _msg(done=True),
        _msg(said="Parachute 50 packets. Confirm cheyamantara?", audio=b"repeat"), _msg(done=True),
        _msg(said="Yes andi, order confirm cheyavachu.", audio=b"selfyes"),
        _msg(tool=("confirm_and_submit_order", {"retailer_said_yes": True})), _msg(done=True),
        _msg(said="Mee order confirm ayindi. Inkemaina kavala?", audio=b"confirmed"),
        _msg(tool=("end_call", {"reason": "done"})), _msg(done=True),
        _msg(said="Selavu andi!", audio=b"bye"), _msg(done=True),
    ]
    played, rec = _replay(monkeypatch, s, script)
    assert played == [b"open", b"ask", b"readback"]
    assert s.order_id is None and s.end_reason is None             # her own "yes" placed nothing, no end_call
    assert [e for e in s.events if e["tool"] == "end_call"][0]["result"]["ok"] is False
    assert [h["text"][:12] for h in s.held_back] == ["Parachute 50", "Yes andi, or", "Mee order co", "Selavu andi!"]
    confirm = [e for e in s.events if e["tool"] == "confirm_and_submit_order"][0]
    assert confirm["result"]["error"] == "retailer_has_not_answered"
    assert rec["held_back_replies"] == s.held_back


def test_voice_replay_retailer_answer_reopens_her_voice(monkeypatch, tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    script = [
        _msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(said="Idi Kumar Stores na andi?", audio=b"dup"), _msg(done=True),
        _msg(heard="Avunandi."), _msg(tool=("verify_retailer_identity", {"is_verified": True})),
        _msg(said="Dhanyavadalu andi.", audio=b"thanks"), _msg(done=True),
        _msg(said="Rendu nimishalu unda?", audio=b"two-min"), _msg(done=True),
    ]
    played, _ = _replay(monkeypatch, s, script)
    assert played == [b"open", b"thanks", b"two-min"]


def test_prompt_first_line_is_identity_only_and_replies_are_short(tmp_path):
    p = build_system_prompt(CallSession(DataStore(out_dir=tmp_path), "R011"))
    assert "first line is ONLY" in p and "no two-minutes question" in p and '"Pesuren"' in p
    assert "at most TWO short sentences and ONE question" in p and "One product per question" in p
    assert "never in the opening line" in p and "a big store like yours" in p


def test_command_line_entry_points_exist():
    """run_text was lost in 352610a and `python voice_agent.py --mode text` crashed."""
    import voice_agent
    assert callable(voice_agent.run_text) and callable(voice_agent.run_voice) and callable(voice_agent.main)


def test_retry_then_success_and_fallback_model():
    from voice_agent import ModelUnavailable, generate_with_retry
    import pytest

    class Flaky:
        def __init__(self, fail_models, fail_times):
            self.fail_models, self.fail_times, self.calls = fail_models, fail_times, []
            self.models = self
        def generate_content(self, model, contents, config):
            self.calls.append(model)
            if model in self.fail_models and self.calls.count(model) <= self.fail_times:
                raise RuntimeError("503 UNAVAILABLE: model is experiencing high demand")
            return "ok:" + model
    events = []
    c = Flaky({"main"}, 2)
    assert generate_with_retry(c, "main", [], None, fallback="lite", delays=(0.0, 0.0),
                               on_event=lambda k, d: events.append(d)) == "ok:main"
    assert c.calls == ["main", "main", "main"] and len(events) == 2
    c = Flaky({"main"}, 99)
    assert generate_with_retry(c, "main", [], None, fallback="lite", delays=(0.0,)) == "ok:lite"
    c = Flaky({"main", "lite"}, 99)
    with pytest.raises(ModelUnavailable):
        generate_with_retry(c, "main", [], None, fallback="lite", delays=(0.0,))


def test_voice_connection_drop_books_a_callback_and_logs_the_call(monkeypatch, tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    script = [
        _msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(heard="Avunandi."),
        ConnectionError("1006 connection closed abnormally"),
    ]
    played, rec = _replay(monkeypatch, s, script)
    assert rec["outcome"] == "TECHNICAL_FAILURE_CALLBACK" and "1006" in rec["technical_failure"]
    assert "TECHNICAL_FAILURE" in (tmp_path / "callbacks.jsonl").read_text(encoding="utf-8")


def test_live_connect_retries_a_busy_server(monkeypatch):
    import asyncio
    import voice_agent
    monkeypatch.setattr(voice_agent, "LIVE_CONNECT_RETRY_S", (0.0, 0.0))
    attempts = []

    class CM:
        async def __aenter__(self):
            attempts.append(1)
            if len(attempts) < 3:
                raise RuntimeError("503 UNAVAILABLE")
            return "live"
        async def __aexit__(self, *a):
            return False

    from types import SimpleNamespace as NS
    client = NS(aio=NS(live=NS(connect=lambda **k: CM())))

    async def go():
        async with voice_agent._live_connect(client, "m", None, lambda *a: None) as live:
            return live
    assert asyncio.run(go()) == "live" and len(attempts) == 3


# ── Silence timers, silent line, call length ─────────────────────────────────
def test_silence_timers_are_8_and_15_seconds():
    import voice_agent
    assert voice_agent.HANGUP_AFTER_S == 8 and voice_agent.QUIET_AFTER_QUESTION_S == 15
    assert voice_agent.WRAP_UP_AFTER_S == 360 and voice_agent.HARD_STOP_S == 480


def test_line_watch_silent_line_asks_once_then_ends():
    from voice_agent import NO_REPLY_S, LineWatch
    clock = [0.0]
    w = LineWatch(lambda: clock[0])
    assert w.check(playing=False, timer_armed=False) is None        # she has not spoken yet
    clock[0] = 1.0; assert w.check(playing=True, timer_armed=False) is None   # greeting playing
    clock[0] = 1.0 + NO_REPLY_S - 1; assert w.check(False, False) is None
    clock[0] = 1.0 + NO_REPLY_S; assert w.check(False, False) == "nudge"
    clock[0] += 1; assert w.check(True, False) is None              # "can you hear me?" playing
    clock[0] += NO_REPLY_S - 1; assert w.check(False, False) is None
    clock[0] += 1; assert w.check(False, False) == "no_reply"
    clock[0] += 30; assert w.check(False, False) is None            # goodbye under way: nothing more


def test_line_watch_retailer_words_reset_and_noise_only_delays():
    from voice_agent import NO_REPLY_S, LineWatch
    clock = [0.0]
    w = LineWatch(lambda: clock[0])
    w.priya_speaking()
    clock[0] = NO_REPLY_S; assert w.check(False, False) == "nudge"
    clock[0] += 2; w.retailer_spoke()                                # "haan, boliye"
    clock[0] += 3 * NO_REPLY_S; assert w.check(False, False) is None  # her turn now, not a silent line
    w.priya_speaking()
    clock[0] += NO_REPLY_S - 2; w.sound()                            # shop noise: delays, does not reset
    clock[0] += 3; assert w.check(False, False) is None
    clock[0] += NO_REPLY_S; assert w.check(False, False) == "nudge"   # asked again only after real words
    w2 = LineWatch(lambda: clock[0]); w2.priya_speaking()
    clock[0] += 5 * NO_REPLY_S
    assert w2.check(False, timer_armed=True) is None                 # an outcome timer is running: it decides


def test_line_watch_wrap_up_only_in_a_quiet_gap_and_hard_stop():
    from voice_agent import HARD_STOP_GOODBYE_S, HARD_STOP_S, WRAP_UP_AFTER_S, LineWatch
    clock = [0.0]
    w = LineWatch(lambda: clock[0])
    clock[0] = WRAP_UP_AFTER_S; w.retailer_spoke()                   # the retailer is talking at 6 minutes
    assert w.check(False, False) is None
    clock[0] += 1; w.sound()
    assert w.check(True, False) is None                              # Priya talking: still no
    clock[0] += 2.5
    assert w.check(False, False) == "wrap_up"                        # quiet gap: wrap up from her next reply
    assert w.check(False, False) is None                             # once only
    clock[0] = HARD_STOP_S; w.retailer_spoke()
    assert w.check(True, False) == "hard_stop"                       # whatever is happening
    clock[0] += HARD_STOP_GOODBYE_S - 1; assert w.check(False, False) is None
    clock[0] += 1; assert w.check(True, False) is None               # her goodbye still playing
    assert w.check(False, False) == "cut"
    w3 = LineWatch(lambda: clock[0]); start = clock[0]
    clock[0] = start + HARD_STOP_S; assert w3.check(True, False) == "hard_stop"
    clock[0] += 2 * HARD_STOP_GOODBYE_S; assert w3.check(True, False) == "cut"   # never waits forever


def _fast_line_timers(monkeypatch, **over):
    import voice_agent
    vals = {"NO_REPLY_S": 0.6, "NO_REPLY_GOODBYE_S": 0.4, "HARD_STOP_S": 60.0, "HARD_STOP_GOODBYE_S": 0.4,
            "WRAP_UP_AFTER_S": 50.0}
    vals.update(over)
    for k, v in vals.items():
        monkeypatch.setattr(voice_agent, k, v)


def test_voice_replay_silent_line_ends_with_a_callback(monkeypatch, tmp_path):
    _fast_line_timers(monkeypatch)
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    script = [_msg(said="Namaskaram andi, idi Kumar Stores na andi?", audio=b"open"), _msg(done=True)]
    _, rec = _replay(monkeypatch, s, script, linger=5.0)
    assert [e["action"] for e in rec["line_events"]] == ["nudge", "no_reply"]
    assert rec["outcome"] == "NO_RESPONSE_CALLBACK" and rec["runtime_end"] == "NO_RESPONSE"
    cbs = [json.loads(l) for l in (tmp_path / "callbacks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert cbs[-1]["reason"].startswith("NO_RESPONSE") and cbs[-1]["auto_logged"] is True


def test_voice_replay_hard_stop_keeps_the_cart_for_a_callback(monkeypatch, tmp_path):
    _fast_line_timers(monkeypatch, HARD_STOP_S=1.0, NO_REPLY_S=100.0)
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    s.verified = True
    sku = s.engine.recommendations("R014")[0]["sku_id"]
    script = [_msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
              _msg(heard="Avunu, 5 ivvandi."), _msg(tool=("update_cart", {"sku_id": sku, "qty": 5, "action": "add"})),
              _msg(said="Sare andi.", audio=b"ok"), _msg(done=True)]
    _, rec = _replay(monkeypatch, s, script, linger=5.0)
    assert [e["action"] for e in rec["line_events"]] == ["hard_stop", "cut"]
    assert rec["outcome"] == "MAX_CALL_LENGTH_CALLBACK" and s.order_id is None   # nothing placed unconfirmed
    assert rec["open_cart"] and rec["open_cart"][0]["sku_id"] == sku


def test_voice_replay_keeps_the_line_she_was_interrupted_in(monkeypatch, tmp_path):
    """CALL-1DC20C41: the retailer talked over her sales-rep offer ("haan, theek hai"). The transcript of what she
    had said so far was thrown away, so the offer was missing and the yes could not be tied to it."""
    import voice_agent
    monkeypatch.setattr(voice_agent, "SUMMARY_HOLD_S", 0.0)         # her audio streams at once
    s = CallSession(DataStore(out_dir=tmp_path), "R014")
    script = [
        _msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(heard="Avunu."), _msg(tool=("verify_retailer_identity", {"is_verified": True})),
        _msg(said="Kya main sales representative se call karwa doon", audio=b"offer"),
        _msg(interrupted=True),
        _msg(heard="हां। ठीक है, ठीक है।"), _msg(done=True),
    ]
    _, rec = _replay(monkeypatch, s, script)
    lines = [t for _, t in s.agent_texts]
    assert any("sales representative" in l for l in lines), lines
    assert not s.held_back


def test_voice_replay_interrupted_before_it_was_played_is_held_back_not_lost(monkeypatch, tmp_path):
    s = CallSession(DataStore(out_dir=tmp_path), "R014")             # default hold: audio not yet playing
    script = [
        _msg(said="Idi Kumar Stores na andi?", audio=b"open"), _msg(done=True),
        _msg(heard="Avunu."), _msg(tool=("verify_retailer_identity", {"is_verified": True})),
        _msg(said="Aapko ek offer hai", audio=b"offer"),
        _msg(interrupted=True),
        _msg(heard="ruko"), _msg(done=True),
    ]
    played, rec = _replay(monkeypatch, s, script)
    assert b"offer" not in played
    assert [h["why"] for h in s.held_back] == ["interrupted_before_played"]
    assert "Aapko ek offer hai" in s.held_back[0]["text"]
