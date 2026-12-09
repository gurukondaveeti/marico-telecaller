"""Offline tests of the demo console (ui.py) with a scripted fake Gemini client: no API key, no mic."""
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from data_engine import DataStore
from test_voice_agent import FakeClient, _resp, fc
from ui import create_app


def _app(tmp_path, script=None, boom=False):
    class Boom:
        class models:
            @staticmethod
            def generate_content(**kw):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

    factory = (lambda: Boom()) if boom else (lambda: FakeClient(list(script or [])))
    return TestClient(create_app(store=DataStore(out_dir=tmp_path), client_factory=factory, text_model="fake"))


ORDER_SCRIPT = [
    _resp(types.Part(text="Namaste! Main Marico se Priya bol rahi hoon. Kya Modern Kirana Store se baat ho rahi hai?")),
    _resp(fc("verify_retailer_identity", is_verified=True)),
    _resp(types.Part(text="Dhanyavaad ji. Do minute hai?")),
    _resp(fc("search_sku_and_stock", query="Set Wet deodorant")),
    _resp(fc("update_cart", sku_id="P015", qty=4, unit="piece", action="add")),
    _resp(fc("update_cart", sku_id="P015", qty=999999, unit="piece", action="update")),  # blocked: over stock
    _resp(fc("get_cart_summary")),
    _resp(types.Part(text="Set Wet Deodorant 150 ml ke 4 pieces, total 704 rupaye. Confirm kar doon?")),
    _resp(fc("confirm_and_submit_order", retailer_said_yes=True)),
    _resp(types.Part(text="Order ho gaya. Dhanyavaad!")),
]


def test_page_and_queue(tmp_path):
    c = _app(tmp_path)
    assert "demo console" in c.get("/").text
    q = c.get("/api/queue").json()
    ids = [r["Retailer_ID"] for r in q]
    assert ids and not {"R001", "R025", "R082"} & set(ids)      # DNC retailers never queued
    urg = [r["urgency"] for r in q]
    assert urg == sorted(urg, reverse=True)


def test_retailer_brief(tmp_path):
    d = _app(tmp_path).get("/api/retailer/r002").json()
    assert d["brief"]["public"]["retailer_name"] == "Modern Kirana Store"
    assert d["brief"]["gated"]["recommendations"] and d["history"]
    assert _app(tmp_path).get("/api/retailer/R999").status_code == 404


def test_text_call_end_to_end(tmp_path):
    c = _app(tmp_path, ORDER_SCRIPT)
    r = c.post("/api/call/start", json={"retailer_id": "R002", "mode": "text"})
    assert r.status_code == 200 and "Marico" in r.json()["reply"]
    assert c.post("/api/call/start", json={"retailer_id": "R003", "mode": "text"}).status_code == 409  # one call at a time
    assert "Do minute" in c.post("/api/call/say", json={"text": "Haan ji, main hi hoon"}).json()["reply"]
    assert "704" in c.post("/api/call/say", json={"text": "Set Wet deo 4 piece"}).json()["reply"]

    ev = c.get("/api/events").json()
    tools = [e["data"] for e in ev["events"] if e["kind"] == "tool"]
    assert [t["name"] for t in tools] == ["verify_retailer_identity", "search_sku_and_stock", "update_cart",
                                          "update_cart", "get_cart_summary"]
    assert tools[3]["result"]["ok"] is False                  # the guardrail shows up as BLOCKED in the feed
    st = ev["state"]
    assert st["verified"] and st["cart"]["total_value_inr"] == 704 and st["order_id"] is None

    assert "Order" in c.post("/api/call/say", json={"text": "Haan confirm"}).json()["reply"]
    last = c.get("/api/events", params={"after": ev["events"][-1]["seq"]}).json()
    assert all(e["seq"] > ev["events"][-1]["seq"] for e in last["events"])
    assert last["state"]["order_id"] and last["state"]["order_status"] == "CONFIRMED"

    rec = c.post("/api/call/hangup").json()
    assert rec["outcome"] == "ORDER_PLACED"
    kinds = [e["kind"] for e in c.get("/api/events").json()["events"]]
    assert kinds[0] == "call_started" and kinds[-1] == "call_ended"
    assert "user_transcript" in kinds and "agent_transcript" in kinds

    out = c.get("/api/outputs").json()
    assert out["orders"][0]["total_value_inr"] == 704
    assert out["orders"][0]["price_basis"] == "Distributor_Billing_Price_INR"
    k = c.get("/api/kpis").json()
    assert k["calls"] == 1 and k["orders"] == 1 and k["order_value_inr"] == 704 and k["conversion_pct"] == 100.0
    assert c.post("/api/call/say", json={"text": "hello?"}).status_code == 409  # call is over
    assert c.post("/api/call/start", json={"retailer_id": "R003", "mode": "text"}).status_code != 409


def test_dnc_and_unknown_are_refused(tmp_path):
    c = _app(tmp_path)
    assert c.post("/api/call/start", json={"retailer_id": "R001", "mode": "text"}).status_code == 403
    assert c.post("/api/call/start", json={"retailer_id": "R999", "mode": "text"}).status_code == 404
    assert c.post("/api/call/say", json={"text": "hi"}).status_code == 409
    assert c.post("/api/call/hangup").status_code == 409


def test_model_error_is_shown_and_call_can_end(tmp_path):
    c = _app(tmp_path, boom=True)
    r = c.post("/api/call/start", json={"retailer_id": "R002", "mode": "text"})
    assert r.status_code == 502 and "429" in r.json()["detail"]
    ev = c.get("/api/events").json()["events"]
    assert any(e["kind"] == "error" and "429" in e["data"]["message"] for e in ev)
    assert c.post("/api/call/hangup").json()["outcome"] == "NO_ORDER"


def test_broken_output_files_do_not_break_the_page(tmp_path):
    (tmp_path / "orders").mkdir()
    (tmp_path / "orders" / "ORD-EMPTY.json").write_text("", encoding="utf-8")       # left by a crashed run
    (tmp_path / "call_log.jsonl").write_text('{"call_id": "C1", "verified": true}\n{"call_id": "C2", "verif\n',
                                             encoding="utf-8")
    c = _app(tmp_path)
    k = c.get("/api/kpis")
    assert k.status_code == 200 and k.json()["calls"] == 1 and k.json()["orders"] == 0
    assert c.get("/api/outputs").status_code == 200


def test_priya_can_end_a_text_call(tmp_path):
    script = [
        _resp(types.Part(text="Namaste! Main Marico se Priya bol rahi hoon. Kya Modern Kirana Store se baat ho rahi hai?")),
        _resp(fc("verify_retailer_identity", is_verified=True)),
        _resp(types.Part(text="Dhanyavaad ji. Do minute hai?")),
        _resp(fc("end_call", reason="retailer is busy and said bye")),
        _resp(types.Part(text="Theek hai ji, namaste!")),
    ]
    c = _app(tmp_path, script)
    c.post("/api/call/start", json={"retailer_id": "R002", "mode": "text"})
    c.post("/api/call/say", json={"text": "Haan main hi hoon"})
    assert "namaste" in c.post("/api/call/say", json={"text": "Nahi abhi kuch nahi, bye"}).json()["reply"]
    ev = c.get("/api/events").json()
    assert ev["events"][-1]["kind"] == "call_ended" and not ev["state"]["active"]
    assert c.post("/api/call/say", json={"text": "hello?"}).status_code == 409


def test_second_call_transcript_reaches_the_page(tmp_path):
    """Bug seen 2026-12-09: after one call ended and a call to another retailer started, the page showed no
    transcript. Each call restarted seq at 1 while the page kept asking for events after the old call's last seq."""
    script = [
        _resp(types.Part(text="Namaste! Main Marico se Priya bol rahi hoon. Kya Modern Kirana Store se baat ho rahi hai?")),
        _resp(fc("verify_retailer_identity", is_verified=True)),
        _resp(types.Part(text="Dhanyavaad ji. Do minute hai?")),
        _resp(fc("end_call", reason="retailer is busy and said bye")),
        _resp(types.Part(text="Theek hai ji, namaste!")),
    ]
    c = _app(tmp_path, script)
    c.post("/api/call/start", json={"retailer_id": "R002", "mode": "text"})
    c.post("/api/call/say", json={"text": "Haan main hi hoon"})
    c.post("/api/call/say", json={"text": "Nahi abhi kuch nahi, bye"})
    seen = c.get("/api/events").json()["events"][-1]["seq"]   # where the page's poll stands after call 1

    c.post("/api/call/start", json={"retailer_id": "R003", "mode": "text"})
    c.post("/api/call/say", json={"text": "Haan main hi hoon"})
    new = c.get("/api/events", params={"after": seen}).json()["events"]
    kinds = [e["kind"] for e in new]
    assert kinds[0] == "call_started" and "agent_transcript" in kinds and "user_transcript" in kinds
