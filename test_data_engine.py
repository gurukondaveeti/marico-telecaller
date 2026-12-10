"""Guardrail tests for data_engine.py — one or more per Call_Scenario the deterministic layer owns.
Run: python -m pytest -q test_data_engine.py
"""
import json
from datetime import datetime, timedelta

import pytest

from data_engine import CallSession, DataStore, DecisionEngine, value_weight


@pytest.fixture
def store(tmp_path):
    return DataStore(out_dir=tmp_path)


def session(store, rid="R002", verify=True):
    s = CallSession(store, rid)
    if verify:  # the identity gate itself is tested in test_identity_*; these tests drive tools directly
        s.verified = True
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


def test_value_weight_blends_order_size_and_monthly_sales():
    assert value_weight(200, 100, 300, 100) == 2.5       # average of 2.0 and 3.0
    assert value_weight(100, 100, 100, 100) == 1.0       # the median retailer
    assert value_weight(None, 100, 300, 100) == 3.0      # missing typical order -> monthly sales alone
    assert value_weight(200, 100, None, 100) == 2.0      # missing monthly sales -> typical order alone
    assert value_weight(None, 100, None, 100) == 1.0


def test_queue_ranks_by_lateness_times_blended_value(store):
    q = DecisionEngine(store).call_queue(respect_window=False)
    assert [r["urgency"] for r in q] == sorted((r["urgency"] for r in q), reverse=True)
    for r in q:
        assert r["urgency"] == pytest.approx(r["lateness"] * r["value_weight"], abs=0.02)
    # monthly sales now moves the order: make the last-ranked late retailer a very big outlet
    late = [r for r in q if r["lateness"] > 0]
    rid = late[-1]["Retailer_ID"]
    store.db.execute("UPDATE Retailer_Master SET Estimated_Monthly_Sales_INR = 50000000 WHERE Retailer_ID = ?", (rid,))
    q2 = DecisionEngine(store).call_queue(respect_window=False)
    ids = [r["Retailer_ID"] for r in q2]
    assert ids.index(rid) < [r["Retailer_ID"] for r in q].index(rid)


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
    s.note_user_turn("haan")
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
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    s.call_tool("get_cart_summary")
    s.note_user_turn("nahi, 6 kar do")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 6, "action": "update"})["ok"]  # correction
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan")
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
    s.note_user_turn("haan")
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
    s.note_user_turn("haan")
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
    s.note_user_turn("haan")
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    r = _cancel(s, {"reason_category": "ENOUGH_STOCK", "details": "maal pada hai"})
    assert "do better" in r["instruction"]                    # agent is told to ask the improvement question
    s.note_user_turn("chhote pack laao, aur credit 15 din ka do")
    s.close()
    last = json.loads((tmp_path / "cancellations.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "FEEDBACK_AFTER_CANCEL" and "chhote pack" in last["retailer_words"]


def _lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_unfinished_cancel_never_cancels_a_confirmed_order(store, tmp_path):
    """guru 2026-12-10: confirmed orders are never cancelled by the system. Hang-up with the cancel half-done keeps
    the order, flags it for a person to check before dispatch, escalates and books an ASAP callback."""
    s, sku = _placed(store)
    s.note_user_turn("haan")
    oid = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    after_order = store.stock("R002", sku["SKU_ID"])
    s.note_user_turn("yeh order cancel kar do")
    s.call_tool("cancel_order", {})
    s.note_user_turn("deo bik nahi raha")          # agent never calls cancel_order again
    rec = s.close()
    assert s.outcome == "ORDER_PLACED" and rec["order_id"] == oid and store.stock("R002", sku["SKU_ID"]) == after_order
    order = json.loads((tmp_path / "orders" / f"{oid}.json").read_text(encoding="utf-8"))
    assert order["confirmation_status"] == "CONFIRMED" and "deo bik nahi" in order["cancel_request_open"]["retailer_words"]
    can = _lines(tmp_path / "cancellations.jsonl")[-1]
    assert can["stage"] == "NOT_COMPLETED_ORDER_KEPT" and can["needs_human_follow_up"]
    assert [e["type"] for e in rec["auto_escalations"]] == ["CANCEL_NOT_COMPLETED"]
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["trigger"] == "CANCEL_NOT_COMPLETED" and cb[0]["priority"] == "ASAP"
    assert cb[0]["order_id"] == oid and rec["callbacks"][0]["booked_by"] == "system"


def test_confirm_closes_an_open_cancel_so_hang_up_keeps_the_order(store, tmp_path):
    """CALL-B93D3BA3: cancel opened, quantity fixed, order confirmed, then close() cancelled the confirmed order."""
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)["SKU_ID"]
    said(s, "3 de do")
    assert add(s, sku, 3)["ok"]
    said(s, "nahi, cancel kar do")
    assert s.call_tool("cancel_order", {})["status"] == "cancel_requested_not_done"
    said(s, "achha 5 kar do")
    assert add(s, sku, 5, action="update")["ok"]
    s.call_tool("get_cart_summary")
    said(s, "haan confirm")
    oid = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    assert s.pending_cancel is None
    rec = s.close()
    assert rec["outcome"] == "ORDER_PLACED" and rec["order_id"] == oid and rec["cancelled_order_ids"] == []
    assert json.loads((tmp_path / "orders" / f"{oid}.json").read_text(encoding="utf-8"))["confirmation_status"] == "CONFIRMED"
    assert [c["stage"] for c in _lines(tmp_path / "cancellations.jsonl")] == ["WITHDRAWN_BY_CONFIRM"]
    assert not (tmp_path / "callbacks.jsonl").exists()             # settled call: nothing to call back about


def test_retailer_can_still_cancel_a_confirmed_order_in_two_steps(store):
    s, _ = _placed(store)
    s.note_user_turn("haan")
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert _cancel(s, {"reason_category": "ENOUGH_STOCK"})["status"] == "cancelled"
    assert s.close()["outcome"] == "ORDER_CANCELLED"


def test_unconfirmed_cart_at_call_end_books_a_callback(store, tmp_path):
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)["SKU_ID"]
    said(s, "4 de do")
    assert add(s, sku, 4)["ok"]
    said(s, "achha bye")                                           # hangs up before confirming
    rec = s.close()
    assert rec["outcome"] == "ABANDONED_WITH_CART" and rec["open_cart"][0]["qty"] == 4
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["trigger"] == "ORDER_NOT_CONFIRMED" and cb[0]["open_cart"][0]["sku_id"] == sku


def test_unfinished_cancel_of_a_cart_keeps_it_open_for_the_callback(store, tmp_path):
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)["SKU_ID"]
    said(s, "4 de do")
    add(s, sku, 4)
    said(s, "cancel karo")
    s.call_tool("cancel_order", {})
    said(s, "baad mein dekhte hain")
    rec = s.close()
    assert rec["open_cart"][0]["qty"] == 4 and rec["outcome"] == "ABANDONED_WITH_CART"
    assert _lines(tmp_path / "cancellations.jsonl")[-1]["stage"] == "NOT_COMPLETED_CART_KEPT"
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and "asked to cancel" in cb[0]["reason"]


def test_sales_rep_request_without_a_callback_books_one(store, tmp_path):
    """CALL-B93D3BA3: HUMAN_ESCALATION logged, Priya promised a rep call, no schedule_callback ran."""
    s = session(store)
    said(s, "sales representative se baat karni hai")
    s.call_tool("log_escalation_or_insight", {"type": "HUMAN_ESCALATION", "details": "wants rep"})
    s.close()
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["trigger"] == "SALES_REP_REQUESTED"


def test_callback_the_retailer_chose_is_not_duplicated(store, tmp_path):
    s = session(store)
    said(s, "sales wale ko bolo shaam 5 baje call kare")
    s.call_tool("log_escalation_or_insight", {"type": "HUMAN_ESCALATION"})
    s.call_tool("schedule_callback", {"preferred_time": "5 PM today", "reason": "rep"})
    s.runtime_end("MAX_CALL_LENGTH", "call reached 8 minutes")
    rec = s.close()
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert [c["preferred_time"] for c in cb] == ["5 PM today"] and rec["callbacks"][0]["booked_by"] == "agent"


def test_no_callback_after_do_not_call_or_wrong_person(tmp_path):
    store = DataStore(out_dir=tmp_path)
    s = CallSession(store, "R002")
    s.verified = True
    said(s, "sales wale se baat karao, aur ab call mat karna")
    s.call_tool("set_do_not_call", {"reason": "asked"})
    s.close()
    s2 = CallSession(store, "R011")
    said(s2, "galat number hai")
    s2.call_tool("verify_retailer_identity", {"is_verified": False})
    s2.runtime_end("NO_RESPONSE")
    s2.close()
    assert not (tmp_path / "callbacks.jsonl").exists()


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
    s.note_user_turn("order cancel kar do")
    s.call_tool("cancel_order", {})
    s.note_user_turn("abhi maal kaafi pada hai")
    s.note_user_turn("15 din baad call karna")          # their answer to "what could we do better"
    r = s.call_tool("cancel_order", {"reason_category": "ENOUGH_STOCK", "details": "abhi maal pada hai",
                                     "improvement_suggestion": "call after 15 days"})
    assert r["ok"] and r["stage"] == "BEFORE_CONFIRMATION" and not s.cart
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "empty_cart"
    log = (tmp_path / "cancellations.jsonl").read_text(encoding="utf-8")
    assert "ENOUGH_STOCK" in log and "15 days" in log


def test_cancel_after_confirmation_restores_stock(store, tmp_path):
    s, sku = _placed(store)
    before = store.stock("R002", sku["SKU_ID"])
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert store.stock("R002", sku["SKU_ID"]) == before - 3
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "order_already_placed"
    r = _cancel(s, {"reason_category": "PRICE_TOO_HIGH", "details": "रेट ज़्यादा है",   # Hindi script must save
                    "improvement_suggestion": "scheme ho to batana"})
    assert r["ok"] and r["stage"] == "AFTER_CONFIRMATION" and s.outcome == "ORDER_CANCELLED"
    assert store.stock("R002", sku["SKU_ID"]) == before
    order = json.loads((tmp_path / "orders" / (r["order_id"] + ".json")).read_text(encoding="utf-8"))
    assert order["confirmation_status"] == "CANCELLED" and order["cancel_reason"] == "PRICE_TOO_HIGH"
    assert order["cancel_details"] == "रेट ज़्यादा है"


def test_new_order_after_cancelling_a_confirmed_one(store, tmp_path):
    """guru 2026-12-08: confirm 5, then 'cancel that and make it 10'. The fresh order must be possible."""
    s, sku = _placed(store)
    s.note_user_turn("haan")
    first = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    r = _cancel(s, {"reason_category": "OTHER", "details": "wants 10 instead of 3"})
    assert r["stage"] == "AFTER_CONFIRMATION" and s.order_id is None and not s.cart
    assert s._order_status() == "CANCELLED"
    s.note_user_turn("10 piece bhej do")
    assert s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 10, "action": "add"})["ok"]
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan")
    second = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert second["ok"] and second["order_id"] != first and s.outcome == "ORDER_PLACED"
    assert json.loads((tmp_path / "orders" / (first + ".json")).read_text(encoding="utf-8"))["confirmation_status"] == "CANCELLED"
    assert s.placed_order["lines"][0]["qty"] == 10
    rec = s.close()
    assert rec["order_id"] == second["order_id"] and rec["cancelled_order_ids"] == [first]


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


# ── Quantity evidence guard (CS10 / CS11 / CS18) ─────────────────────────────
from data_engine import ambiguous_quantity, asks_for_human, clear_yes, spoken_numbers, vague_quantity


def said(s, retailer, agent_before=None):
    if agent_before:
        s.note_agent_text(agent_before)
    s.note_user_turn(retailer)


def add(s, sku, qty, action="add"):
    return s.call_tool("update_cart", {"sku_id": sku, "qty": qty, "action": action})


def test_number_words_in_many_languages():
    assert spoken_numbers("Set Wet deo 4 piece de do") == {4.0}
    assert spoken_numbers("मुझे चार पीस चाहिए।") == {4.0}
    assert spoken_numbers("సెట్ వెట్ డియో నాలుగు పీసులు కావాలి.") == {4.0}
    assert 12.0 in spoken_numbers("ek darjan bhejo")  # dozen = 12
    assert spoken_numbers("one dozen") == {1.0, 12.0}


def test_bhej_do_is_not_the_number_two():
    assert spoken_numbers("bhej do bhai") == set()
    assert spoken_numbers("do piece bhejo") == {2.0}


def test_quantity_helpers():
    assert vague_quantity("thoda zyada bhej dena") and vague_quantity("pehle jitna hi")
    assert ambiguous_quantity("ek ya do packet") and ambiguous_quantity("5 or 6")
    assert not ambiguous_quantity("6 packet")
    assert clear_yes("Haan theek hai") and clear_yes("సరే, కన్ఫర్మ్ చేయండి.")
    assert not clear_yes("nahi, haan nahi") and not clear_yes("haan thoda zyada")
    assert asks_for_human("mujhe sales wale se baat karni hai") and not asks_for_human("Parachute chahiye")


def test_add_blocked_without_a_stated_number(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "Parachute bhej do")
    r = add(s, sku, 6)
    assert r["error"] == "quantity_not_stated" and not s.cart


def test_add_allowed_when_retailer_said_it(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "Parachute 3 piece bhej do")
    assert add(s, sku, 3)["ok"]


def test_number_from_previous_turn_counts(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "Parachute 3 chahiye")
    said(s, "100 ml wala", agent_before="Kaunsa size?")
    assert add(s, sku, 3)["ok"]


def test_vague_quantity_blocked_then_second_unclear_asks_for_callback(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "pichli baar se thoda zyada bhej dena")
    r1 = add(s, sku, 12)
    assert r1["error"] == "vague_quantity" and "exact number" in r1["message"]
    said(s, "same as last time hi kar do", agent_before="Kitne piece?")
    r2 = add(s, sku, 10)
    assert r2["unclear_in_a_row"] == 2 and "UNCLEAR_INPUT" in r2["message"] and "callback" in r2["message"]
    assert not s.cart


def test_x_or_y_numbers_never_added(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "ek ya do packet de dena")
    for q in (1, 2):
        r = add(s, sku, q)
        assert r["error"] == "ambiguous_quantity" and "UNCLEAR_INPUT" in r["message"]
    assert not s.cart


def test_garbled_turn_numbers_not_used_and_second_asks_for_callback(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "Haan wo... safo... [inaudible] ... do... nahi... teen... wala bhej do.")
    assert add(s, sku, 3)["error"] == "unclear_speech"
    said(s, "awaaz kat rahi hai... paanch bhej do", agent_before="Kitne packet?")
    r = add(s, sku, 5)
    assert r["unclear_in_a_row"] == 2 and "callback" in r["message"] and not s.cart
    said(s, "5 packet", agent_before="Maaf kijiye, kitne packet?")
    assert add(s, sku, 5)["ok"]  # a clear repeat is fine


def test_clear_yes_to_exact_proposed_number(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "pichli baar jitna", agent_before=None)
    said(s, "haan theek hai", agent_before="Pichli baar aapne 6 piece liye the. 6 piece kar doon?")
    assert add(s, sku, 6)["ok"]


def test_whatever_is_available_accepts_offered_stock(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "Haan jitna hai bhej do", agent_before="Abhi sirf 7 piece available hain. 7 le lein?")
    assert add(s, sku, 7)["ok"]
    assert vague_quantity("pehle jitna bhej do")


def test_yes_does_not_cover_a_different_number(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "haan theek hai", agent_before="6 piece kar doon?")
    assert add(s, sku, 8)["error"] == "quantity_not_stated"


def test_stated_number_resets_unclear_streak(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "thoda zyada")
    add(s, sku, 5)
    said(s, "5 piece", agent_before="Kitne piece?")
    assert add(s, sku, 5)["ok"] and s.unclear_qty_streak == 0


def test_close_auto_logs_unlogged_human_request(store, tmp_path):
    s = session(store)
    said(s, "Mujhe sales wale se baat karni hai")
    rec = s.close()
    esc = [json.loads(l) for l in (tmp_path / "escalations.jsonl").read_text(encoding="utf-8").splitlines()]
    auto = [e for e in esc if e["type"] == "HUMAN_ESCALATION"]
    assert auto and auto[0]["auto_logged"] and auto[0]["needs_human_follow_up"]
    assert rec["auto_escalations"][0]["type"] == "HUMAN_ESCALATION"


def test_close_does_not_duplicate_logged_human_request(store):
    s = session(store)
    said(s, "sales rep se baat karao")
    assert s.call_tool("log_escalation_or_insight", {"type": "HUMAN_ESCALATION", "details": "asked for rep"})["ok"]
    assert s.close()["auto_escalations"] == []


def test_close_auto_logs_unclear_input(store):
    s, sku = session(store), in_stock_sku(store, "R002")["SKU_ID"]
    said(s, "ek ya do")
    add(s, sku, 1)
    assert [e["type"] for e in s.close()["auto_escalations"]] == ["UNCLEAR_INPUT"]


def test_change_a_placed_order_in_place(store, tmp_path):
    """guru 2026-12-08: keep the placed order, change only what the retailer asks, re-confirm the same order."""
    s, sku = _placed(store)                                   # 3 units in the cart, read back
    sid = sku["SKU_ID"]
    before = store.stock("R002", sid)
    s.note_user_turn("haan")
    oid = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    assert store.stock("R002", sid) == before - 3
    s.note_user_turn("isko 5 kar do")
    r = s.call_tool("update_cart", {"sku_id": sid, "qty": 5, "action": "update"})
    assert r["ok"] and r["order_status"] == "PLACED_CHANGE_NOT_SAVED" and s.amending
    assert s.check_agent_claims("Aapka order confirm ho gaya hai.")      # change not saved: claim is caught
    assert s.call_tool("end_call", {})["error"] == "change_not_saved"
    assert s.check_agent_claims("మీ ఆర్డర్ వివరాలు అప్‌డేట్ అయ్యాయి.")   # CALL-5AF6AF49: "updated" while unsaved
    assert s.awaiting_confirmation()                          # update_cart's reply carried the full order
    s.note_user_turn("haan")
    done = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert done["ok"] and done["status"] == "order_updated" and done["order_id"] == oid and done["revision"] == 2
    assert store.stock("R002", sid) == before - 5            # only the extra 2 came out of stock
    order = json.loads((tmp_path / "orders" / (oid + ".json")).read_text(encoding="utf-8"))
    assert order["lines"][0]["qty"] == 5 and order["previous_revisions"][0]["lines"][0]["qty"] == 3
    assert not s.amending and s.outcome == "ORDER_PLACED"
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "order_already_placed"


def test_amendment_can_use_units_the_order_already_holds(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 4)
    sid, stock = sku["SKU_ID"], sku["s"]
    s.call_tool("update_cart", {"sku_id": sid, "qty": stock, "action": "add"})   # take all of it
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert store.stock("R002", sid) == 0
    s.note_user_turn(f"{stock - 1} kar do")
    assert s.call_tool("update_cart", {"sku_id": sid, "qty": stock - 1, "action": "update"})["ok"]
    s.note_user_turn(f"nahi {stock + 1} chahiye")
    assert s.call_tool("update_cart", {"sku_id": sid, "qty": stock + 1, "action": "update"})["error"] == "exceeds_stock"


def test_unsaved_change_keeps_the_original_order(store, tmp_path):
    s, sku = _placed(store)
    s.note_user_turn("haan")
    oid = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    s.note_user_turn("8 kar do")
    s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 8, "action": "update"})
    rec = s.close()
    assert rec["unsaved_order_change"] and rec["order_id"] == oid
    order = json.loads((tmp_path / "orders" / (oid + ".json")).read_text(encoding="utf-8"))
    assert order["lines"][0]["qty"] == 3 and order["confirmation_status"] == "CONFIRMED"


def test_end_call_only_when_nothing_is_open(store):
    s, sku = _placed(store)
    s.note_user_turn("haan")
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    s.note_user_turn("cancel kar do")
    s.call_tool("cancel_order", {})
    assert s.call_tool("end_call", {})["error"] == "cancel_open"
    s.note_user_turn("nahi nahi, rehne do, order rakho")
    s.call_tool("cancel_order", {"retailer_changed_mind": True})
    r = s.call_tool("end_call", {"reason": "retailer said that's all"})
    assert r["ok"] and s.ended and s.outcome == "ORDER_PLACED"
    assert s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 1, "action": "add"})["error"] == "call_ended"



def test_invented_improvement_is_dropped_and_call_waits_for_feedback(store, tmp_path):
    """CALL-9375158E: she completed the cancel in the reason turn with a made-up suggestion and said goodbye."""
    s, sku = _placed(store)
    s.note_user_turn("haan")
    s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    s.note_user_turn("Order cancel chesey")
    s.call_tool("cancel_order", {})
    s.note_user_turn("Rates ekkuva unnai")
    r = s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH", "details": "rates high",
                                     "improvement_suggestion": "Lower the rates"})
    assert r["status"] == "cancelled" and r["improvement_suggestion"] == ""
    assert "do better" in r["instruction"] and s.feedback_open()
    assert s.call_tool("end_call", {})["error"] == "feedback_question_open"
    s.note_user_turn("Chinna packs pettandi")
    assert not s.feedback_open() and s.call_tool("end_call", {})["ok"]


def test_question_then_end_call_reopens_the_call(store):
    s = session(store)
    s.outcome = "CALLBACK_SCHEDULED"
    s.note_user_turn("sare, inkemi ledu")
    assert s.call_tool("end_call", {})["ok"] and s.ended
    assert s.reopen_if_question("Malli eppudu call cheyyamantaru?") and not s.ended
    s.note_agent_text("Malli eppudu call cheyyamantaru?")
    assert s.call_tool("end_call", {})["error"] == "question_unanswered"   # she must wait for the answer
    s.note_user_turn("repu saayantram")
    assert s.call_tool("end_call", {})["ok"]
    assert s.reopen_if_question("Dhanyavadalu, malli kaluddam.") is None and s.ended


def test_priya_cannot_say_yes_for_the_retailer(store, tmp_path):
    """Live CALL-1C55F6B1: after 'No, I ordered 50 only' she updated the cart, read it back, said 'yes, confirm'
    in her own voice and placed the order with the retailer silent."""
    s = session(store)
    sku = in_stock_sku(store, "R002", 60)["SKU_ID"]
    s.note_user_turn("150 packets")
    s.call_tool("update_cart", {"sku_id": sku, "qty": 150, "action": "add"})
    s.note_user_turn("No, I ordered 50 packets only")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 50, "action": "update"})["ok"]
    s.call_tool("get_cart_summary")
    r = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})     # nobody answered the read-back
    assert r["error"] == "retailer_has_not_answered" and "NOT PLACED" in r["NOT_DONE"] and not s.order_id
    s.note_user_turn("nahi, ruko")                                               # a no is not a yes
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "retailer_did_not_say_yes"
    s.call_tool("get_cart_summary")
    s.note_user_turn("Yes, confirm it")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]


def test_end_call_needs_the_retailer_after_the_order(store):
    s, sku = _placed(store)
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert s.call_tool("end_call", {})["error"] == "retailer_not_asked"           # same turn as the order
    s.note_agent_text("Inkemaina kavala, leka call cut cheyyana?")
    assert s.call_tool("end_call", {})["error"] in {"retailer_not_asked", "question_unanswered"}
    s.note_user_turn("Ledu, chalu")
    assert s.call_tool("end_call", {"reason": "retailer said that's all"})["ok"]


def test_retailer_goodbye_ends_at_once(store):
    s, sku = _placed(store)
    s.note_user_turn("haan, confirm karo, bye")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert s.call_tool("end_call", {"reason": "retailer said bye"})["ok"]


def test_telugu_yes_and_padhi_are_understood(store):
    """Live CALL-45C9AAB8: 'Avunandi, kavalandi' to 'last time 6 pieces, want them?' and 'badhi (padhi) cheseyandi'
    were both blocked, and she kept re-asking 'how many?'."""
    s = session(store)
    sku = in_stock_sku(store, "R002", 12)["SKU_ID"]
    s.note_user_turn("Matladudam andi")
    s.note_agent_text("Poyinasari meeru aaru peeculu teesukunnaru. Ippudu kavala andi?")
    s.note_user_turn("Avunandi, kavalandi.")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 6, "action": "add"})["ok"]
    s.note_user_turn("Ayyo badhi, badhi cheseyandi.")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 10, "action": "update"})["ok"]


def test_blocked_quantity_says_back_the_number_and_added_claim_is_caught(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 12)["SKU_ID"]
    s.note_user_turn("Endukandi enni sarlu adugutunnaru?")
    r = s.call_tool("update_cart", {"sku_id": sku, "qty": 10, "action": "add"})
    assert r["error"] == "quantity_not_stated" and "correct?" in r["message"] and "NOT ADDED" in r["message"]
    fix = s.check_agent_claims("Parachute dasapeeculu add chesanu andi.")
    assert fix and "not added" in fix.lower()
    assert s.check_agent_claims("Padi peeculu, correct ena andi?") is None     # asking back is fine
    s.note_agent_text("Padi peeculu, correct ena andi?")
    s.note_user_turn("Avunandi")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 10, "action": "add"})["ok"]
    assert s.check_agent_claims("Padi peeculu add chesanu.") is None           # true now


def test_yes_with_nothing_else_still_confirms(store):
    s, sku = _placed(store)
    s.note_user_turn("Sare andi, inkemi ledu, confirm cheyandi")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]


def test_complaint_is_for_a_person_to_verify_with_the_retailers_words(tmp_path):
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R033")
    s.note_user_turn("Avunandi, nene owner ni")
    s.call_tool("verify_retailer_identity", {"is_verified": True})
    s.note_user_turn("Poyina order lo 10 cheppanu, 16 vachayi")
    r = s.call_tool("log_escalation_or_insight", {"type": "COMPLAINT", "details": "received 16 instead of 10"})
    assert r["ok"] and r["needs_human_verification"] is True
    assert "16 vachayi" in r["retailer_words"]
    assert "call back" in r["instruction"] and "Do NOT promise" in r["instruction"]
    assert not (tmp_path / "callbacks.jsonl").exists()                # no callback is booked for a complaint
    assert "16 vachayi" in (tmp_path / "escalations.jsonl").read_text(encoding="utf-8")


def test_identity_needs_the_retailers_own_yes_or_shop_name(tmp_path):
    """CALL-7D3C044D: 'Pesuren' ('I'll talk') was taken as 'yes, this is Ganesh Traders'."""
    from data_engine import CallSession, DataStore
    store = DataStore(out_dir=tmp_path)
    def answer(*said):
        s = CallSession(store, "R011")
        for t in said:
            s.note_user_turn(t)
        return s, s.call_tool("verify_retailer_identity", {"is_verified": True})
    for said in [(), ("Hello?",), ("Pesuren",), ("ji",), ("okay, boliye",), ("Kaun bol rahe ho?",),
                 ("Who is speaking?",), ("Owner nahi hai abhi",)]:
        s, r = answer(*said)
        assert r["ok"] is False and r["error"] == "identity_not_confirmed" and s.verified is not True, said
        assert "recommendations" not in r                                   # no history leaks
    for said in [("Haan ji, main hi hoon",), ("Avunandi",), ("అవునండి",), ("Yes, Ganesh Traders",),
                 ("Ganesh here",), ("Pesuren", "aama")]:
        s, r = answer(*said)
        assert r["ok"] and s.verified is True, said
    s, r = answer("Nahi, galat number")
    r = s.call_tool("verify_retailer_identity", {"is_verified": False})   # a denial needs no proof
    assert r["ok"] and r["verified"] is False


def test_cancel_with_no_order_or_cart_records_nothing(tmp_path):
    """CALL-DCCF8D4E: 'daanni aapu' (stop it) became a recorded cancellation with no order in the call."""
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R033")
    s.verified = True
    s.note_user_turn("daanni aapu")
    r = s.call_tool("cancel_order", {})
    assert r["ok"] and r["status"] == "nothing_to_cancel" and "never say" in r["instruction"]
    s.note_user_turn("aapu")
    assert s.call_tool("cancel_order", {"reason_category": "OTHER"})["status"] == "nothing_to_cancel"
    assert s.pending_cancel is None and s.outcome is None
    assert not (tmp_path / "cancellations.jsonl").exists()


def test_spoken_readback_with_the_total_counts_no_second_readback(tmp_path):
    """CALL-77235983: she read the order back from update_cart's reply, the retailer said yes, confirm was refused
    (readback_required) and she read everything back again. A spoken read-back with the total now counts."""
    from data_engine import CallSession, DataStore
    def ready():
        s = CallSession(DataStore(out_dir=tmp_path), "R002")
        s.verified = True
        s.note_user_turn("Set Wet deo 4 piece")
        assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})["ok"]
        return s
    s = ready()
    s.note_agent_text("Set Wet Deodorant 150 ml, 4 pieces, total 704 rupaye. Confirm kar doon?")
    s.note_user_turn("Haan, confirm kar do")
    r = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})
    assert r["ok"] and s.order_id
    assert "anything else" in r["instruction"] and "No goodbye" in r["instruction"]
    # no total in what she said -> still needs the read-back
    s = ready()
    s.note_agent_text("Noted ji. Aur kuch chahiye?")
    s.note_user_turn("Haan confirm")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    # read back, then the cart changed: the old read-back no longer counts
    s = ready()
    s.note_agent_text("4 pieces, total 704 rupaye. Confirm kar doon?")
    s.note_user_turn("Nahi, 5 kar do")
    assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 5, "unit": "piece", "action": "update"})["ok"]
    s.note_user_turn("haan")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "readback_required"
    # Indian digit grouping is understood
    s = ready()
    s.note_user_turn("10 piece kar do")
    assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 10, "unit": "piece", "action": "update"})["ok"]
    s.note_agent_text("Set Wet 10 pieces, total 1,760 rupaye. Confirm?")
    s.note_user_turn("haan ji")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]


def test_next_call_picks_up_a_call_that_dropped_with_an_open_cart(tmp_path):
    """guru: if the call is cut and the retailer is called again, does Priya remember? Now yes (gated)."""
    from data_engine import CallSession, DataStore, SAFE_LINES
    store = DataStore(out_dir=tmp_path)
    s = CallSession(store, "R002")
    s.verified = True
    s.note_user_turn("Set Wet deo 4 piece")
    assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})["ok"]
    line = s.technical_failure("voice connection: 1006")
    assert line == SAFE_LINES["Hindi"] and s.ended and s.outcome == "TECHNICAL_FAILURE_CALLBACK"
    rec = s.close()
    assert rec["open_cart"][0]["sku_id"] == "P015"
    stock_before = store.stock("R002", "P015")
    s2 = CallSession(store, "R002")
    assert "previous_call" not in s2.brief["public"]                       # never before verification
    s2.note_user_turn("Haan ji, main hi hoon")
    v = s2.call_tool("verify_retailer_identity", {"is_verified": True})
    assert v["previous_call"]["open_cart"] == [{"sku_id": "P015", "product": "Set Wet Deodorant 150 ml", "qty": 4}]
    assert not s2.cart and store.stock("R002", "P015") == stock_before       # nothing ordered automatically
    s2.close()
    s3 = CallSession(store, "R002")                                         # that call ended normally
    s3.note_user_turn("haan")
    assert "previous_call" not in s3.call_tool("verify_retailer_identity", {"is_verified": True})


def test_technical_failure_keeps_a_placed_order(tmp_path):
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True
    s.note_user_turn("Set Wet deo 4 piece")
    s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan confirm")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    s.technical_failure("text model unavailable")
    assert s.outcome == "ORDER_PLACED" and s.close()["open_cart"] == []


def test_runtime_end_silent_line_books_a_callback_and_next_call_resumes(tmp_path):
    from data_engine import CallSession, DataStore
    store = DataStore(out_dir=tmp_path)
    s = CallSession(store, "R002")
    s.verified = True
    s.note_user_turn("Set Wet deo 4 piece")
    assert s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})["ok"]
    s.runtime_end("NO_RESPONSE", "no answer after asking if they can hear")
    assert s.ended and s.outcome == "NO_RESPONSE_CALLBACK" and s.order_id is None
    rec = s.close()
    assert rec["runtime_end"] == "NO_RESPONSE" and rec["open_cart"][0]["sku_id"] == "P015"
    cb = json.loads((tmp_path / "callbacks.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert cb["reason"].startswith("NO_RESPONSE") and cb["open_cart"][0]["qty"] == 4
    s2 = CallSession(store, "R002")
    s2.note_user_turn("haan ji, main hi hoon")
    assert s2.call_tool("verify_retailer_identity", {"is_verified": True})["previous_call"]["open_cart"]


def test_runtime_end_keeps_the_order_and_still_books_an_asap_callback(tmp_path):
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True
    s.note_user_turn("Set Wet deo 4 piece")
    s.call_tool("update_cart", {"sku_id": "P015", "qty": 4, "unit": "piece", "action": "add"})
    s.call_tool("get_cart_summary")
    s.note_user_turn("haan confirm")
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    s.runtime_end("MAX_CALL_LENGTH", "call reached 8 minutes")
    assert s.outcome == "ORDER_PLACED" and s.runtime_end_kind == "MAX_CALL_LENGTH"
    cb = json.loads((tmp_path / "callbacks.jsonl").read_text(encoding="utf-8"))   # guru: any cut call gets one
    assert cb["priority"] == "ASAP" and cb["reason"].startswith("MAX_CALL_LENGTH") and cb["order_id"] == s.order_id
    rec = s.close()
    assert rec["open_cart"] == [] and len(rec["callbacks"]) == 1                  # close() adds no second one


# ── Follow-ups: lanes, owners, due times, status (guru, 2026-12-10) ─────────────
def test_callback_time_parsing():
    from data_engine import parse_callback_time
    now = datetime(2026, 12, 10, 11, 0)
    assert parse_callback_time("after 5 PM", now) == datetime(2026, 12, 10, 17, 0)
    assert parse_callback_time("shaam 5 baje", now) == datetime(2026, 12, 10, 17, 0)
    assert parse_callback_time("kal 11 baje", now) == datetime(2026, 12, 11, 11, 0)
    assert parse_callback_time("tomorrow evening", now) == datetime(2026, 12, 11, 17, 0)
    assert parse_callback_time("2:00 AM", now) == datetime(2026, 12, 11, 2, 0)        # passed today -> tomorrow
    assert parse_callback_time("in 2 hours", now) == datetime(2026, 12, 10, 13, 0)
    assert parse_callback_time("10 baje", now) == datetime(2026, 12, 11, 10, 0)
    assert parse_callback_time("17:30", now) == datetime(2026, 12, 10, 17, 30)
    for vague in ["later", "jab free ho", "", "as soon as possible (system retry, within their calling window)"]:
        assert parse_callback_time(vague, now) is None


def test_next_window_slot():
    from data_engine import next_window_slot
    d = datetime(2026, 12, 10, 9, 0)
    assert next_window_slot(d, "10:00-12:00") == datetime(2026, 12, 10, 10, 0)
    assert next_window_slot(d.replace(hour=11), "10:00-12:00") == d.replace(hour=11)
    assert next_window_slot(d.replace(hour=13), "10:00-12:00") == datetime(2026, 12, 11, 10, 0)


def _cut_call(store, rid="R002"):
    s = CallSession(store, rid)
    s.verified = True
    sku = in_stock_sku(store, rid, 10)["SKU_ID"]
    said(s, "4 de do")
    assert add(s, sku, 4)["ok"]
    s.runtime_end("MAX_CALL_LENGTH", "call reached 8 minutes")
    s.close()
    return s


def test_cut_call_goes_to_priyas_redial_queue_at_the_top(store, tmp_path):
    s = _cut_call(store)
    cb = _lines(tmp_path / "callbacks.jsonl")[0]
    assert cb["lane"] == "AI_REDIAL" and cb["owner"] == "Priya (AI redial)" and cb["status"] == "OPEN"
    due = datetime.fromisoformat(cb["due_at"])
    eng = DecisionEngine(store)
    q = eng.call_queue(now=due, respect_window=False)
    assert q[0]["Retailer_ID"] == "R002" and q[0]["callback_due"]["id"] == cb["callback_id"]
    assert [r["urgency"] for r in q[1:]] == sorted([r["urgency"] for r in q[1:]], reverse=True)
    before = eng.call_queue(now=due - timedelta(minutes=5), respect_window=False) if due.minute or due.hour else q
    if before is not q:                                                     # not due yet: held out of the queue
        assert "R002" not in [r["Retailer_ID"] for r in before]


def test_reaching_the_retailer_closes_the_redial(store, tmp_path):
    s = _cut_call(store)
    s2 = CallSession(store, "R002")
    s2.verified = True
    s2.close()
    item = next(i for i in DecisionEngine(store).follow_ups.all() if i["id"] == s.callbacks_booked[0]["callback_id"])
    assert item["status"] == "DONE"


def test_three_failed_redials_hand_over_to_the_sales_team(store, tmp_path):
    s = _cut_call(store)
    first = s.callbacks_booked[0]["callback_id"]
    for _ in range(3):
        n = CallSession(store, "R002")                       # nobody answers
        n.runtime_end("NO_RESPONSE", "silent")
        n.close()
    fu = DecisionEngine(store).follow_ups
    item = next(i for i in fu.all() if i["id"] == first)
    assert item["status"] == "HANDED_TO_HUMAN" and item["attempts"] == 3
    human = fu.open_items("R002", "HUMAN")
    assert len(human) == 1 and human[0]["owner"].startswith("Sales team D") and "redials" in human[0]["reason"]
    assert fu.open_items("R002", "AI_REDIAL") == []                      # failed redials never pile up
    assert "R002" not in [r["Retailer_ID"] for r in DecisionEngine(store).call_queue(respect_window=False)]


def test_sales_rep_callback_is_owned_by_the_distributor_team_and_holds_priya(store, tmp_path):
    s = session(store)
    said(s, "sales wale se baat karni hai, kal 11 baje")
    s.call_tool("log_escalation_or_insight", {"type": "HUMAN_ESCALATION"})
    r = s.call_tool("schedule_callback", {"preferred_time": "kal 11 baje", "reason": "sales rep"})
    assert r["ok"] and "owner" not in r and "due_at" not in r              # the model is not given the routing
    s.close()
    cb = _lines(tmp_path / "callbacks.jsonl")[-1]
    dist = store.retailer("R002")["Distributor_ID"]
    assert cb["lane"] == "HUMAN" and cb["owner"].startswith(f"Sales team {dist}") and cb["due_at"].endswith("11:00")
    assert len(_lines(tmp_path / "callbacks.jsonl")) == 1                   # close() adds no second one
    note = _lines(tmp_path / "notifications.jsonl")[-1]
    assert note["to"] == cb["owner"] and note["follow_up_id"] == cb["callback_id"]
    eng = DecisionEngine(store)
    assert "R002" not in [r["Retailer_ID"] for r in eng.call_queue(respect_window=False)]   # sales team has it
    eng.follow_ups.set_status(cb["callback_id"], "DONE", note="rep called")
    assert "R002" in [r["Retailer_ID"] for r in eng.call_queue(respect_window=False)]


def test_busy_retailer_callback_waits_for_the_time_they_asked(store, tmp_path):
    s = session(store)
    said(s, "abhi busy hoon, shaam 5 baje call karna")
    s.call_tool("schedule_callback", {"preferred_time": "5 PM", "reason": "busy"})
    s.close()
    cb = _lines(tmp_path / "callbacks.jsonl")[-1]
    assert cb["lane"] == "AI_REDIAL" and cb["due_at"].endswith("17:00")
    due = datetime.fromisoformat(cb["due_at"])
    eng = DecisionEngine(store)
    assert "R002" not in [r["Retailer_ID"] for r in eng.call_queue(now=due - timedelta(hours=1), respect_window=False)]
    assert eng.call_queue(now=due, respect_window=False)[0]["Retailer_ID"] == "R002"


def test_new_time_replaces_the_earlier_one(store, tmp_path):
    s = session(store)
    said(s, "5 baje")
    first = s.call_tool("schedule_callback", {"preferred_time": "5 PM", "reason": "busy"})["callback_id"]
    said(s, "nahi, 6 baje")
    s.call_tool("schedule_callback", {"preferred_time": "6 PM", "reason": "busy"})
    s.close()
    fu = DecisionEngine(store).follow_ups
    assert next(i for i in fu.all() if i["id"] == first)["status"] == "CANCELLED"
    assert [i["due_at"][-5:] for i in fu.open_items("R002")] == ["18:00"]


def test_complaint_is_a_sales_team_check_without_a_callback(store, tmp_path):
    s = session(store)
    said(s, "pichli baar 16 aaye, 10 bole the")
    s.call_tool("log_escalation_or_insight", {"type": "COMPLAINT", "details": "16 instead of 10"})
    s.close()
    assert not (tmp_path / "callbacks.jsonl").exists()
    items = DecisionEngine(store).follow_ups.board()["sales_team"]
    assert items[0]["kind"] == "COMPLAINT_CHECK" and items[0]["no_callback"] and items[0]["owner"].startswith("Sales team")
    assert _lines(tmp_path / "notifications.jsonl")[-1]["follow_up_id"] == items[0]["id"]
    assert "R002" in [r["Retailer_ID"] for r in DecisionEngine(store).call_queue(respect_window=False)]  # never held


def test_do_not_call_cancels_open_callbacks(store, tmp_path):
    _cut_call(store)
    s = CallSession(store, "R002")
    s.verified = True
    said(s, "ab call mat karna")
    s.call_tool("set_do_not_call", {"reason": "asked"})
    s.close()
    assert DecisionEngine(store).follow_ups.open_items("R002") == []


# ── A yes to Priya's sales-rep offer is not a yes to cancelling (CALL-1DC20C41) ─────────────────────────
REP_OFFER = "Samajh sakti hoon. Kya main aapke liye hamare sales representative se baat karwa doon?"


def _confirmed_then_price_complaint(store):
    s, sku = _placed(store)
    s.note_user_turn("haan")
    oid = s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["order_id"]
    said(s, "ab wo price bahut hai, cancel karo")
    assert s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})["status"] == "cancel_requested_not_done"
    return s, oid


def test_yes_to_the_rep_offer_does_not_cancel_the_confirmed_order(store, tmp_path):
    s, oid = _confirmed_then_price_complaint(store)
    said(s, "हां। ठीक है, ठीक है।", agent_before=REP_OFFER)
    r = s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})
    assert r["status"] == "cancel_paused_offer_accepted" and "NOT for cancelling" in r["instruction"]
    assert s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})["status"] == "cancel_paused_offer_accepted"
    assert s.placed_order["confirmation_status"] == "CONFIRMED" and s.order_id == oid
    rec = s.close()
    assert rec["outcome"] == "ORDER_PLACED" and rec["cancelled_order_ids"] == []
    assert {e["type"] for e in rec["auto_escalations"]} == {"HUMAN_ESCALATION", "CANCEL_NOT_COMPLETED"}
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["lane"] == "HUMAN" and cb[0]["owner"].startswith("Sales team")
    assert "sales representative" in cb[0]["reason"] and cb[0]["order_id"] == oid


def test_after_the_offer_a_clear_cancel_still_cancels(store):
    s, oid = _confirmed_then_price_complaint(store)
    said(s, "haan theek hai", agent_before=REP_OFFER)
    assert s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})["status"] == "cancel_paused_offer_accepted"
    said(s, "nahi, order cancel kar do", agent_before="Sales team aapko call karegi. Aur kuch chahiye?")
    r = s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})
    assert r["status"] == "cancelled" and s.close()["outcome"] == "ORDER_CANCELLED"


def test_cancel_goes_through_when_the_yes_was_for_the_cancel(store):
    s, oid = _confirmed_then_price_complaint(store)
    said(s, "haan, cancel hi karo", agent_before="Kya aap order cancel karna chahte hain?")
    assert s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH"})["status"] == "cancelled"


def test_accepted_rep_offer_without_a_tool_call_still_books_the_sales_team(store, tmp_path):
    s = session(store)
    said(s, "haan ji", agent_before="Kya main hamare sales team se call karwa doon?")
    rec = s.close()
    assert [e["type"] for e in rec["auto_escalations"]] == ["HUMAN_ESCALATION"]
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["lane"] == "HUMAN" and cb[0]["trigger"] == "SALES_REP_REQUESTED"
    assert "haan ji" in cb[0]["reason"]


def test_accepted_plain_callback_offer_books_a_redial(store, tmp_path):
    s = session(store)
    said(s, "ha theek hai", agent_before="Kya main aapko shaam ko call back kar doon?")
    s.close()
    cb = _lines(tmp_path / "callbacks.jsonl")
    assert len(cb) == 1 and cb[0]["lane"] == "AI_REDIAL" and cb[0]["trigger"] == "CALLBACK_ACCEPTED"


def test_offers_that_were_not_accepted_book_nothing(store, tmp_path):
    for agent, retailer in [("Sales representative aapko call karega.", "haan"),          # a statement, not a question
                            ("Kya sales representative se baat karwa doon?", "nahi chahiye"),
                            ("Kya sales representative se baat karwa doon?", "kal dekhte hain"),
                            ("Kya aap 5 piece lena chahenge?", "haan")]:                  # not an offer of a person
        s = session(store)
        said(s, retailer, agent_before=agent)
        s.close()
    assert not (tmp_path / "callbacks.jsonl").exists()


# ── CALL-24701808: "do" (2) and pack sizes, Devanagari/Hinglish yes (guru, 2026-12-10) ───────────────────
def test_do_is_two_before_a_pack_word_size_or_take_word_but_not_in_kar_do():
    from data_engine import spoken_numbers
    assert spoken_numbers("Is baar bhi do le lunga.") == {2.0}
    assert spoken_numbers("Saffola Active ke do 1-litre pack.") == {2.0}          # the 1 is the pack size
    assert spoken_numbers("do 500 ml") == {2.0}
    assert spoken_numbers("mujhe do chahiye") == {2.0} and spoken_numbers("do packet") == {2.0}
    for verb in ["kar do", "de do", "bhej do", "Thik hai, kar do.", "wapas kar do"]:
        assert spoken_numbers(verb) == set(), verb


def test_pack_sizes_are_never_quantities_but_litres_alone_still_are():
    from data_engine import spoken_numbers
    assert spoken_numbers("500 ml ke 3 packets") == {3.0}
    assert spoken_numbers("340 g ka peanut butter 3") == {3.0}
    assert spoken_numbers("do 1-litre packs confirm kar doon?") == {2.0}           # Priya's own question
    assert spoken_numbers("10 litre") == {10.0}                                    # README litre rule (10 x 1 L)


def test_short_hindi_yes_forms_and_no_cancel_hijack():
    from data_engine import clear_yes
    for yes in ["सही।", "Karo.", "kar lo", "daal do", "Thik hai, kar do.", "haan karo", "करो"]:
        assert clear_yes(yes), yes
    for no in ["cancel karo", "mat karo", "nahi karo", "pehle ye karo aur woh bhi", "order cancel kar do", "nahi"]:
        assert not clear_yes(no), no


def test_call_24701808_saffola_two_packs_goes_in(tmp_path):
    """Replay of the retailer's words: the same item was refused 13 times and Priya repeated herself."""
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True
    sku = "P008"
    s.note_agent_text("Aapko kitne Saffola Active chahiye?")
    s.note_user_turn("Is baar bhi do le lunga.")
    assert s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "unit": "piece", "action": "add"})["ok"]
    s2 = CallSession(DataStore(out_dir=tmp_path), "R002")
    s2.verified = True
    s2.note_user_turn("Saffola Active chahiye")
    r = s2.call_tool("update_cart", {"sku_id": sku, "qty": 2, "unit": "piece", "action": "add"})
    assert r["error"] == "quantity_not_stated"                                    # still no number said
    s2.note_agent_text("Toh main Saffola Active ke do 1-litre packs add kar doon?")
    s2.note_user_turn("सही।")
    assert s2.call_tool("update_cart", {"sku_id": sku, "qty": 2, "unit": "piece", "action": "add"})["ok"]


def test_repeated_refusals_change_the_question_then_stop_and_escalate(tmp_path):
    from data_engine import CallSession, DataStore
    s = CallSession(DataStore(out_dir=tmp_path), "R002")
    s.verified = True
    msgs = []
    for _ in range(3):
        s.note_user_turn("haan wahi wala")                                         # never says a number
        msgs.append(s.call_tool("update_cart", {"sku_id": "P008", "qty": 2, "unit": "piece", "action": "add"}))
    assert all(m["error"] == "quantity_not_stated" for m in msgs)
    assert "digits and in words" in msgs[1]["message"] and "Do NOT repeat" in msgs[1]["message"]
    assert "Stop asking about this item" in msgs[2]["message"] and msgs[2]["asked_times"] == 3
    assert [e["type"] for e in s.auto_escalations] == ["UNCLEAR_INPUT"]


def test_note_kar_liye_hain_counts_as_an_added_claim():
    from data_engine import claims_added
    assert claims_added("Maine note kar liye hain.") and claims_added("Do packs note kar liya.")
    assert not claims_added("Kya main note kar loon?")
