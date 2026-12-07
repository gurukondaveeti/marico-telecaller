"""Guardrail tests for data_engine.py — one or more per Call_Scenario the deterministic layer owns.
Run: python -m pytest -q test_data_engine.py
"""
import json
from datetime import datetime

import pytest

from data_engine import CallSession, DataStore, DecisionEngine


@pytest.fixture
def store(tmp_path):
    return DataStore(out_dir=tmp_path)


def session(store, rid="R002", verify=True):
    s = CallSession(store, rid)
    if verify:
        s.call_tool("verify_retailer_identity", {"is_verified": True})
    return s


def in_stock_sku(store, rid, min_stock=5):
    return store.one("""SELECT i.SKU_ID, i.Available_Stock_Units s FROM Distributor_Inventory i
                        JOIN Retailer_Master r ON r.Distributor_ID=i.Distributor_ID
                        WHERE r.Retailer_ID=? AND i.Available_Stock_Units>=? ORDER BY i.SKU_ID""", rid, min_stock)


# ── Layer 0 ──────────────────────────────────────────────────────────────────
def test_load_and_validation(store):
    assert store.one("SELECT COUNT(*) n FROM Retailer_Master")["n"] == 100
    assert any("19" in i for i in store.issues)              # README/sheet mismatch is reported
    assert not [i for i in store.issues if i.startswith("ERROR")]


def test_stock_uses_mapped_distributor(store):
    r = store.retailer("R002")
    expected = store.one("SELECT Available_Stock_Units a FROM Distributor_Inventory WHERE Distributor_ID=? AND SKU_ID='P001'",
                         r["Distributor_ID"])["a"]
    assert store.stock("R002", "P001") == expected


def test_billing_price_not_mrp(store):
    p = store.product("P001")
    assert store.price("P001") == p["Distributor_Billing_Price_INR"] != p["MRP_INR"]


# ── Layer 1 ──────────────────────────────────────────────────────────────────
def test_queue_excludes_dnc_and_respects_window(store):
    eng = DecisionEngine(store)
    ids = {r["Retailer_ID"] for r in eng.call_queue(respect_window=False)}
    assert not ids & {"R001", "R025", "R082"}
    at_6pm = eng.call_queue(now=datetime(2026, 12, 7, 18, 0))
    assert at_6pm and all(r["Preferred_Calling_Window"] == "17:00-19:00" for r in at_6pm)


def test_recommendations_in_stock_and_capped(store):
    for rid in ("R002", "R010", "R050", "R099"):
        for rec in DecisionEngine(store).recommendations(rid):
            assert 0 < rec["suggested_qty"] <= rec["available_stock"]


def test_dnc_retailer_cannot_be_called(store):
    with pytest.raises(PermissionError):
        CallSession(store, "R001")


def test_assamese_is_tier2(store):
    rid = store.one("SELECT Retailer_ID FROM Retailer_Preferences WHERE Preferred_Language='Assamese' AND Do_Not_Call_Flag='No'")["Retailer_ID"]
    assert DecisionEngine(store).build_brief(rid)["public"]["language_tier"] == 2


# ── Layer 3: scenarios ───────────────────────────────────────────────────────
def test_cs15_wrong_person_gets_no_history(store):
    s = session(store, verify=False)
    assert s.call_tool("update_cart", {"sku_id": "P001", "qty": 2, "action": "add"})["error"] == "identity_not_verified"
    r = s.call_tool("verify_retailer_identity", {"is_verified": False})
    assert "recommendations" not in r and s.ended


def test_cs01_happy_path_writes_oms_json(store, tmp_path):
    s = session(store)
    sku = in_stock_sku(store, "R002")
    before = store.stock("R002", sku["SKU_ID"])
    assert s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 3, "unit": "pieces", "action": "add"})["ok"]
    summ = s.call_tool("get_cart_summary")
    assert summ["total_value_inr"] == 3 * store.price(sku["SKU_ID"])
    r = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert r["ok"]
    order = json.loads(open(r["file"]).read())
    assert order["distributor_id"] == store.retailer("R002")["Distributor_ID"]
    assert order["confirmation_status"] == "CONFIRMED" and order["lines"][0]["qty"] == 3
    assert store.stock("R002", sku["SKU_ID"]) == before - 3


def test_cs03_out_of_stock_rejected_with_alternative(store):
    row = store.one("""SELECT r.Retailer_ID, i.SKU_ID FROM Distributor_Inventory i JOIN Retailer_Master r
                       ON r.Distributor_ID=i.Distributor_ID JOIN Retailer_Preferences p ON p.Retailer_ID=r.Retailer_ID
                       WHERE i.Available_Stock_Units=0 AND p.Do_Not_Call_Flag='No' LIMIT 1""")
    s = session(store, row["Retailer_ID"])
    r = s.call_tool("update_cart", {"sku_id": row["SKU_ID"], "qty": 1, "action": "add"})
    assert r["error"] == "out_of_stock" and not s.cart
    assert all(a["available_stock"] > 0 for a in r["alternatives"])


def test_cs04_quantity_change_keeps_latest_only(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 15)["SKU_ID"]
    s.call_tool("update_cart", {"sku_id": sku, "qty": 10, "action": "add"})
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 15, "action": "add"})["error"] == "already_in_cart"
    s.call_tool("update_cart", {"sku_id": sku, "qty": 15, "action": "update"})
    assert s.cart[sku] == 15


def test_cs07_box_is_never_converted(store):
    s = session(store)
    sku = in_stock_sku(store, "R002")["SKU_ID"]
    for unit in ("box", "boxes", "peti", "case", "2 dabba"):
        assert s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "unit": unit, "action": "add"})["error"] == "unit_mismatch"
    assert not s.cart


def test_saffola_gold_litres_readme_rule(store):
    s = session(store)
    if store.stock("R002", "P006") >= 10:
        r = s.call_tool("update_cart", {"sku_id": "P006", "qty": 10, "unit": "litre", "action": "add"})
        assert r["ok"] and s.cart["P006"] == 10


def test_saffola_10_litre_search_interpretation(store):
    s = session(store)
    r = s.call_tool("search_sku_and_stock", {"query": "Saffola Gold 10 litre"})
    assert "volume_interpretation" in r
    assert {c["sku_id"] for c in r["candidates"]} <= {"P006", "P007"}


def test_cs08_discount_logged_not_applied(store):
    s = session(store)
    r = s.call_tool("log_escalation_or_insight", {"type": "DISCOUNT_REQUEST", "details": "wants 5% extra"})
    assert r["ok"] and "cannot" in r["instruction"]


def test_cs11_vague_quantity_rejected(store):
    s = session(store)
    sku = in_stock_sku(store, "R002")["SKU_ID"]
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": "a few more", "action": "add"})["error"] == "unclear_quantity"


def test_cs12_ambiguous_sku_needs_clarification(store):
    s = session(store)
    r = s.call_tool("search_sku_and_stock", {"query": "Parachute small bottle"})
    assert r["needs_clarification"] and len(r["candidates"]) > 1
    r2 = s.call_tool("search_sku_and_stock", {"query": "parachute nariyal tel 500 ml"})
    assert [c["sku_id"] for c in r2["candidates"]] == ["P001"]


def test_cs13_exceeds_stock_reports_available(store):
    s = session(store)
    sku = in_stock_sku(store, "R002")
    r = s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": sku["s"] + 5, "action": "add"})
    assert r["error"] == "exceeds_stock" and r["available_stock"] == sku["s"] and not s.cart


def test_cs16_dnc_persists(store):
    s = session(store)
    s.call_tool("set_do_not_call", {"reason": "asked"})
    assert store.retailer("R002")["Do_Not_Call_Flag"] == "Yes"
    assert "R002" not in {r["Retailer_ID"] for r in DecisionEngine(store).call_queue(respect_window=False)}


def test_cs17_confirm_requires_fresh_readback(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)["SKU_ID"]
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 4, "action": "add"})["ok"]
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    s.call_tool("get_cart_summary")
    s.call_tool("update_cart", {"sku_id": sku, "qty": 6, "action": "update"})  # correction after read-back
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    s.call_tool("get_cart_summary")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]


def _cancel(s, args):
    """Retailer says cancel -> agent registers it and asks why -> retailer answers -> agent completes."""
    s.note_user_turn("order cancel kar do")
    first = s.call_tool("cancel_order", args)
    assert first["ok"] and first["status"] == "cancel_requested_not_done"
    s.note_user_turn("abhi maal kaafi pada hai")
    return s.call_tool("cancel_order", args)


def test_cancel_cannot_skip_asking_why(store):
    s, sku = _placed(store)
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    s.note_user_turn("cancel kar do")
    assert s.call_tool("cancel_order", {})["status"] == "cancel_requested_not_done"
    # agent calls again in the same breath, without the retailer speaking: still not cancelled
    r = s.call_tool("cancel_order", {"reason_category": "OTHER"})
    assert r["status"] == "waiting_for_retailer_answer" and r["order_status"] == "PLACED_ACTIVE"
    s.note_user_turn("rate zyada hai")
    r = s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH", "details": "rate zyada hai"})
    assert r["status"] == "cancelled" and s.outcome == "ORDER_CANCELLED"
    assert r["retailer_words_after_request"] == "rate zyada hai"     # server-captured, not model-written


def test_changed_mind_keeps_order(store, tmp_path):
    s, sku = _placed(store)
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    s.note_user_turn("cancel kar do")
    s.call_tool("cancel_order", {})
    s.note_user_turn("achha theek hai, 2 kar do")
    r = s.call_tool("cancel_order", {"retailer_changed_mind": True})
    assert r["status"] == "cancel_withdrawn" and s.outcome == "ORDER_PLACED"
    s.close()
    assert s.placed_order["confirmation_status"] == "CONFIRMED"


def test_feedback_after_cancel_is_captured(store, tmp_path):
    s, sku = _placed(store)
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    r = _cancel(s, {"reason_category": "ENOUGH_STOCK", "details": "maal pada hai"})
    assert "behtar" in r["instruction"]                       # agent is told to ask the improvement question
    s.note_user_turn("chhote pack laao, aur credit 15 din ka do")
    s.close()
    last = json.loads((tmp_path / "cancellations.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "FEEDBACK_AFTER_CANCEL" and "chhote pack" in last["retailer_words"]


def test_unfinished_cancel_completed_at_hang_up(store, tmp_path):
    s, sku = _placed(store)
    before = store.stock("R002", sku["SKU_ID"])
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    s.note_user_turn("yeh order cancel kar do")
    s.call_tool("cancel_order", {})
    s.note_user_turn("deo bik nahi raha")          # agent never calls cancel_order again
    s.close()
    assert s.outcome == "ORDER_CANCELLED" and store.stock("R002", sku["SKU_ID"]) == before
    rec = json.loads((tmp_path / "cancellations.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["completed_by"] == "SYSTEM_AT_HANG_UP" and rec["needs_human_follow_up"]
    assert rec["retailer_words_after_request"] == "deo bik nahi raha"


def test_call_log_written_once(store, tmp_path):
    s = session(store)
    s.close()
    assert s.close().get("already_logged")
    assert len((tmp_path / "call_log.jsonl").read_text().splitlines()) == 1


def _placed(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)
    s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 3, "action": "add"})
    s.call_tool("get_cart_summary")
    return s, sku


def test_cancel_before_confirmation_logs_reason(store, tmp_path):
    s = session(store)
    sku = in_stock_sku(store, "R002")["SKU_ID"]
    s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "action": "add"})
    r = _cancel(s, {"reason_category": "ENOUGH_STOCK", "details": "abhi maal pada hai",
                    "improvement_suggestion": "call after 15 days"})
    assert r["ok"] and r["stage"] == "BEFORE_CONFIRMATION" and not s.cart
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "empty_cart"
    log = (tmp_path / "cancellations.jsonl").read_text(encoding="utf-8")
    assert "ENOUGH_STOCK" in log and "15 days" in log


def test_cancel_after_confirmation_restores_stock(store, tmp_path):
    s, sku = _placed(store)
    before = store.stock("R002", sku["SKU_ID"])
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert store.stock("R002", sku["SKU_ID"]) == before - 3
    assert s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 5, "action": "update"})["error"] == "order_already_placed"
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "order_already_placed"
    r = _cancel(s, {"reason_category": "PRICE_TOO_HIGH", "details": "रेट ज़्यादा है",   # Hindi script must save
                    "improvement_suggestion": "scheme ho to batana"})
    assert r["ok"] and r["stage"] == "AFTER_CONFIRMATION" and s.outcome == "ORDER_CANCELLED"
    assert store.stock("R002", sku["SKU_ID"]) == before
    order = json.loads((tmp_path / "orders" / (s.order_id + ".json")).read_text(encoding="utf-8"))
    assert order["confirmation_status"] == "CANCELLED" and order["cancel_reason"] == "PRICE_TOO_HIGH"
    assert order["cancel_details"] == "रेट ज़्यादा है"


def test_cancel_unknown_reason_becomes_other(store):
    s = session(store)
    s.call_tool("update_cart", {"sku_id": in_stock_sku(store, "R002")["SKU_ID"], "qty": 1, "action": "add"})
    assert _cancel(s, {"reason_category": "BAD", "details": "x"})["reason_category"] == "OTHER"


def test_cs18_second_unclear_escalates(store):
    s = session(store)
    assert "auto_escalated" not in s.call_tool("log_escalation_or_insight", {"type": "UNCLEAR_INPUT"})
    assert s.call_tool("log_escalation_or_insight", {"type": "UNCLEAR_INPUT"})["auto_escalated"]


def test_cs02_callback_creates_no_order(store, tmp_path):
    s = session(store)
    s.call_tool("schedule_callback", {"preferred_time": "after 5 PM", "reason": "busy"})
    assert not (tmp_path / "orders").exists() and (tmp_path / "callbacks.jsonl").exists()


def test_cross_sell_only_after_first_line_and_once(store):
    rid = next(r["Retailer_ID"] for r in DecisionEngine(store).call_queue(respect_window=False)
               if DecisionEngine(store).cross_sell(r["Retailer_ID"]))
    s = session(store, rid)
    assert "cross_sell" not in json.dumps(s.events)          # not revealed at verification
    cs = s._cross_sell["sku_id"]
    sku = next(x["SKU_ID"] for x in store.all("""SELECT i.SKU_ID FROM Distributor_Inventory i JOIN Retailer_Master r
               ON r.Distributor_ID=i.Distributor_ID WHERE r.Retailer_ID=? AND i.Available_Stock_Units>=2""", rid)
               if x["SKU_ID"] != cs)
    first = s.call_tool("update_cart", {"sku_id": sku, "qty": 1, "action": "add"})
    assert "cross_sell_hint" in first
    s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "action": "update"})
    assert "cross_sell_hint" not in s.events[-1]["result"]


def test_detect_script_language():
    from data_engine import detect_script_language as d
    assert d("నాకు సెట్ వెట్ డియో నాలుగు కావాలి") == "Telugu"
    assert d("मुझे चार सेट वेट चाहिए") == "Hindi"
    assert d("मला चार सेट वेट हवे", home_language="Marathi") == "Marathi"
    assert d("எனக்கு நான்கு வேண்டும்") == "Tamil"
    assert d("Set Wet 4 piece de do") is None          # Latin: left to the model
    assert d("ok") is None


def test_language_switch_tracked_and_transcript_saved(store, tmp_path):
    s = session(store)
    assert s.language == "Hindi"
    s.note_user_turn("నాకు సెట్ వెట్ డియో నాలుగు కావాలి")
    assert s.observe_language("నాకు సెట్ వెట్ డియో నాలుగు కావాలి") == "Telugu"
    assert s.observe_language("నాలుగు చాలు") is None   # no change
    s.note_agent_text("సరే అండి")
    rec = s.close()
    assert rec["language"] == "Telugu" and rec["language_switches"][0]["to"] == "Telugu"
    t = json.loads((tmp_path / "transcripts" / (s.call_id + ".json")).read_text(encoding="utf-8"))
    assert [x["speaker"] for x in t["turns"]] == ["retailer", "agent"]
