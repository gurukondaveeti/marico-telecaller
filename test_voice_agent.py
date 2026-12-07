"""Offline test of the text-mode tool loop with a scripted fake model (no API key needed)."""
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
    s.call_tool("verify_retailer_identity", {"is_verified": True})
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
