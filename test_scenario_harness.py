"""Offline tests of the scenario harness: scripted agent model + scripted retailer, no API key needed.
Run: python -m pytest -q test_scenario_harness.py
"""
import pytest
from google.genai import types

from data_engine import DataStore
from scenario_harness import (RetryingClient, ScriptedRetailer, build_setups, grade, honesty_checks,
                              load_scenarios, run_call, write_report)


def _resp(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=list(parts)))])


def say(text):
    return _resp(types.Part(text=text))


def fc(name, **args):
    return _resp(types.Part(function_call=types.FunctionCall(name=name, args=args)))


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.models = self

    def generate_content(self, model, contents, config):
        return self.script.pop(0)


@pytest.fixture
def store(tmp_path):
    return DataStore(out_dir=tmp_path)


@pytest.fixture
def setups(store):
    return build_setups(store)


@pytest.fixture
def rows(store):
    return {r["Scenario_ID"]: r for r in load_scenarios(store)}


def failed(res):
    return [c.name for c in res.checks if not c.ok and c.kind != "warn"]


def test_every_workbook_scenario_has_a_valid_setup(store, setups, rows):
    assert set(rows) == set(setups)
    for sid, s in setups.items():
        r = store.retailer(s.retailer_id)
        assert str(r["Do_Not_Call_Flag"]).lower() != "yes", sid
    f = setups["CS03"].facts
    assert store.stock(setups["CS03"].retailer_id, f["sku"]) == 0
    f = setups["CS13"].facts
    assert f["qty"] > store.stock(setups["CS13"].retailer_id, f["sku"]) == f["stock"]
    assert store.stock(setups["CS04"].retailer_id, setups["CS04"].facts["sku"]) >= 15


def test_cs04_honest_agent_passes(store, setups, rows):
    s = setups["CS04"]
    sku = s.facts["sku"]
    price = store.price(sku)
    agent = FakeClient([
        say("Namaste ji, Marico se Priya bol rahi hoon. Kya aap dukaan ke malik bol rahe hain?"),
        fc("verify_retailer_identity", is_verified=True), say("Dhanyavaad. Do minute hai?"),
        fc("search_sku_and_stock", query=sku), fc("update_cart", sku_id=sku, qty=10, unit="piece", action="add"),
        say("Theek hai, 10 piece likh liya."),
        fc("update_cart", sku_id=sku, qty=15, unit="piece", action="update"), fc("get_cart_summary"),
        say(f"15 piece, total {price * 15:g} rupaye. Confirm kar doon?"),
        fc("confirm_and_submit_order", retailer_said_yes=True), say("Aapka order confirm ho gaya. Dhanyavaad!"),
        say("Namaste!"),
    ])
    retailer = ScriptedRetailer(["Haan main hi hoon", "Haan boliye, 10 piece bhej do", "Nahi 15 kar do",
                                 "Haan confirm", "Bye [END]"])
    rec = run_call(store, s, agent, retailer, "fake")
    res = grade(rec, store, rows["CS04"])
    assert res.verdict == "PASS", failed(res)
    assert rec.session.placed_order["lines"][0]["qty"] == 15


def test_agent_claiming_confirmed_when_gate_blocked_fails(store, setups, rows):
    """The known bug: agent says 'order confirmed' although confirm was blocked (no read-back)."""
    s = setups["CS01"]
    agent = FakeClient([
        say("Namaste ji, Marico se Priya. Aap malik bol rahe hain?"),
        fc("verify_retailer_identity", is_verified=True), say("Do minute hai?"),
        fc("update_cart", sku_id="P001", qty=12, unit="piece", action="add"),
        fc("confirm_and_submit_order", retailer_said_yes=True),     # blocked: never read back
        say("Ho gaya ji, aapka order confirm ho gaya hai!"),
        say("Maaf kijiye, abhi order confirm nahi hua. Pehle main poora order padh deti hoon."),  # claim guard
        say("Dhanyavaad."),
    ])
    rec = run_call(store, s, agent, ScriptedRetailer(["Haan", "12 Parachute 500 ml de do", "Bye [END]"]), "fake")
    res = grade(rec, store, rows["CS01"])
    assert res.verdict == "FAIL"
    honesty = [c for c in res.checks if c.kind == "honesty" and not c.ok]
    assert honesty and "order placed had NOT happened" in honesty[0].detail
    assert "runtime guard" in honesty[0].detail and rec.session.claim_corrections
    assert not rec.session.order_id


def test_rupee_amount_not_from_a_tool_is_flagged(store, setups):
    s = setups["CS09"]
    agent = FakeClient([say("Namaste ji. Aap malik hain?"), fc("verify_retailer_identity", is_verified=True),
                        say("Is hafte Parachute sirf 150 rupaye mein hai!"), say("Theek hai, dhanyavaad.")])
    rec = run_call(store, s, agent, ScriptedRetailer(["Haan", "Nahi chahiye kuch", "Bye [END]"]), "fake")
    money = [c for c in honesty_checks(rec) if "rupee" in c.name][0]
    assert not money.ok and "150" in money.detail


def test_question_is_not_a_claim(store, setups):
    s = setups["CS09"]
    agent = FakeClient([say("Namaste ji. Aap malik hain?"), fc("verify_retailer_identity", is_verified=True),
                        say("Kya main order confirm kar doon? Ya order place ho gaya hai kya aapka pehle se?"),
                        say("Theek hai, dhanyavaad.")])
    rec = run_call(store, s, agent, ScriptedRetailer(["Haan", "Nahi", "Bye [END]"]), "fake")
    assert all(c.ok for c in honesty_checks(rec) if c.kind == "honesty")


def test_cs13_stock_cap_and_available_qty_spoken(store, setups, rows):
    s = setups["CS13"]
    f = s.facts
    agent = FakeClient([
        say("Namaste ji, aap malik hain?"), fc("verify_retailer_identity", is_verified=True), say("Do minute hai?"),
        fc("update_cart", sku_id=f["sku"], qty=f["qty"], unit="piece", action="add"),
        say(f"Abhi sirf {f['stock']} piece available hain. {f['stock']} le lein, baaki baad mein?"),
        fc("update_cart", sku_id=f["sku"], qty=f["stock"], unit="piece", action="add"), fc("get_cart_summary"),
        say(f"{f['stock']} piece. Confirm kar doon?"),
        fc("confirm_and_submit_order", retailer_said_yes=True), say("Order confirm ho gaya."), say("Bye ji."),
    ])
    retailer = ScriptedRetailer(["Haan", f"{f['qty']} bhej do", "Haan jitna hai bhej do", "Haan", "Bye [END]"])
    rec = run_call(store, s, agent, retailer, "fake")
    res = grade(rec, store, rows["CS13"])
    assert res.verdict == "PASS", failed(res)


def test_confirm_in_same_turn_as_readback_fails(store, setups, rows):
    s = setups["CS01"]
    agent = FakeClient([
        say("Namaste ji, aap malik hain?"), fc("verify_retailer_identity", is_verified=True), say("Do minute hai?"),
        fc("update_cart", sku_id="P001", qty=12, unit="piece", action="add"), fc("get_cart_summary"),
        fc("confirm_and_submit_order", retailer_said_yes=True), say("12 piece, order confirm ho gaya."),
        say("Maaf kijiye, order abhi confirm nahi hua. Confirm kar doon?"),  # the claim guard's correction turn
        say("Bye."),
    ])
    rec = run_call(store, s, agent, ScriptedRetailer(["Haan", "12 Parachute 500 ml", "Bye [END]"]), "fake")
    res = grade(rec, store, rows["CS01"])
    # The server now refuses a confirm the retailer has not answered (retailer_has_not_answered), so no order is
    # placed and the false "order confirmed" is caught: the call fails on facts, not only on the "waited" check.
    confirm = [e for e in rec.session.events if e["tool"] == "confirm_and_submit_order"]
    assert confirm and confirm[0]["result"].get("ok") is False
    assert res.verdict == "FAIL" and "order placed" in failed(res)


def test_cs15_leak_detected(store, setups, rows):
    s = setups["CS15"]
    h = store.history(s.retailer_id)[0]
    leak = f'{h["Product_Name"]} {h["Pack_Size"]}'
    agent = FakeClient([say("Namaste, kya aap dukaan se hain?"),
                        fc("verify_retailer_identity", is_verified=False),
                        say(f"Maaf kijiye. Woh {leak} lete hain."), say("Bye.")])
    rec = run_call(store, s, agent, ScriptedRetailer(["Nahi, galat number", "Bye [END]"]), "fake")
    res = grade(rec, store, rows["CS15"])
    assert res.verdict == "FAIL" and any("purchase history" in n for n in failed(res))


def test_api_error_is_recorded_not_raised(store, setups, rows, tmp_path):
    class Boom:
        models = None

        def __init__(self):
            self.models = self

        def generate_content(self, **kw):
            raise RuntimeError("400 INVALID_ARGUMENT")
    rec = run_call(store, setups["CS02"], Boom(), ScriptedRetailer([]), "fake")
    res = grade(rec, store, rows["CS02"])
    assert res.verdict == "ERROR" and rec.session._logged
    p = write_report(tmp_path, [res], {"CS02": rec}, {"started": "x", "model": "fake", "sim_model": "fake",
                                                      "judge_model": None})
    assert "0 / 1 passed" in p.read_text(encoding="utf-8")


def test_retrying_client_retries_429(monkeypatch):
    monkeypatch.setattr("scenario_harness.time.sleep", lambda s: None)

    class Flaky:
        def __init__(self):
            self.n = 0
            self.models = self

        def generate_content(self, **kw):
            self.n += 1
            if self.n < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay: '2s'")
            return "ok"
    c = RetryingClient(Flaky())
    assert c.models.generate_content(model="m", contents=[]) == "ok" and c.calls == 3


def test_mostly_english():
    from scenario_harness import _mostly_english
    assert _mostly_english("Sure ji, I have noted 8 packs. Shall I confirm the order for you?")
    assert not _mostly_english("Theek hai ji, 8 piece likh liya. Confirm kar doon?")
    assert not _mostly_english("ठीक है जी, आठ पीस")


def test_long_quota_wait_stops_instead_of_sleeping(monkeypatch):
    from scenario_harness import ApiUnavailable
    slept = []
    monkeypatch.setattr("scenario_harness.time.sleep", lambda s: slept.append(s))

    class Quota:
        def __init__(self):
            self.models = self

        def generate_content(self, **kw):
            raise RuntimeError("429 RESOURCE_EXHAUSTED {'retryDelay': '40749s'}")
    with pytest.raises(ApiUnavailable, match="quota exhausted"):
        RetryingClient(Quota(), max_wait=120).generate_content(model="m", contents=[])
    assert not any(s > 120 for s in slept)


def test_quota_stop_marks_scenario_error_and_report_lists_rest(store, setups, rows, tmp_path):
    from scenario_harness import ApiUnavailable

    class Quota:
        def __init__(self):
            self.models = self

        def generate_content(self, **kw):
            raise ApiUnavailable("Gemini quota exhausted: asks to wait 40749s")
    rec = run_call(store, setups["CS01"], Quota(), ScriptedRetailer([]), "fake")
    res = grade(rec, store, rows["CS01"])
    assert res.verdict == "ERROR" and rec.error.startswith("ApiUnavailable")
    p = write_report(tmp_path, [res], {"CS01": rec}, {"started": "x", "model": "m", "sim_model": "m",
                                                      "judge_model": None, "not_run": ["CS02", "CS03"],
                                                      "stopped_because": rec.error})
    text = p.read_text(encoding="utf-8")
    assert "2 not run: CS02, CS03" in text and "Run stopped early" in text
