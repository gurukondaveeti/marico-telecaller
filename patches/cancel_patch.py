"""Patch: order cancellation with reason capture + prompt fixes + voice auto hang-up.
Run from the marico_telecaller folder:  python patches/cancel_patch.py
Idempotent: a pair whose NEW text is already present is skipped."""
from pathlib import Path

DE, VA, T1, T2 = "data_engine.py", "voice_agent.py", "test_data_engine.py", "test_voice_agent.py"
P = []  # (file, old, new)

# ---------------- data_engine.py ----------------
P.append((DE, '''    order_id: str | None = None
    events: list[dict] = field(default_factory=list)''',
'''    order_id: str | None = None
    placed_order: dict | None = None
    events: list[dict] = field(default_factory=list)'''))

P.append((DE, '''        sku_id = str(sku_id).strip().upper()
        p = self.store.product(sku_id)
        if not p:
            return {"ok": False, "error": "unknown_sku"''',
'''        if self.order_id:
            return {"ok": False, "error": "order_already_placed",
                    "message": "The order is already placed. If the retailer wants changes, ask whether to cancel it "
                               "(cancel_order) and take a fresh order."}
        sku_id = str(sku_id).strip().upper()
        p = self.store.product(sku_id)
        if not p:
            return {"ok": False, "error": "unknown_sku"'''))

P.append((DE, '''        if (e := self._need_verified()):
            return e
        if not self.cart:
            return {"ok": False, "error": "empty_cart", "message": "Nothing to confirm."}''',
'''        if (e := self._need_verified()):
            return e
        if self.order_id:
            return {"ok": False, "error": "order_already_placed", "order_id": self.order_id,
                    "message": "This order is already placed. Do not place it twice."}
        if not self.cart:
            return {"ok": False, "error": "empty_cart", "message": "Nothing to confirm."}'''))

P.append((DE, '''        path = self.store.write_json("orders", self.order_id, order)
        self._finish("ORDER_PLACED")
        return {"ok": True, "order_id": self.order_id, "total_value_inr": c["total_value_inr"],
                "file": str(path), "instruction": "Thank the retailer and close."}''',
'''        path = self.store.write_json("orders", self.order_id, order)
        self.placed_order = order
        self.outcome = "ORDER_PLACED"  # call stays open: the retailer can still cancel before hanging up
        return {"ok": True, "order_id": self.order_id, "total_value_inr": c["total_value_inr"],
                "file": str(path), "instruction": "Thank the retailer and close."}

    # ── Tool 9 ──────────────────────────────────────────────────────────────
    def cancel_order(self, reason_category: str = "NOT_SHARED", details: str = "",
                     improvement_suggestion: str = "") -> dict:
        """Cancel the cart (before confirmation) or the order placed in THIS call, and record why.
        The reason feeds the insights log so the sales team learns how to improve future orders."""
        if (e := self._need_verified()):
            return e
        cat = str(reason_category).upper().strip()
        if cat not in CANCEL_REASONS:
            return {"ok": False, "error": "bad_reason_category", "allowed": sorted(CANCEL_REASONS)}
        now = datetime.now().isoformat(timespec="seconds")
        rec = {"id": "CAN-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id,
               "retailer_id": self.retailer_id, "reason_category": cat, "details": details,
               "improvement_suggestion": improvement_suggestion, "at": now}
        if self.order_id and self.placed_order:
            for line in self.placed_order["lines"]:  # give the stock back to the distributor snapshot
                self.store.decrement_stock(self.retailer_id, line["sku_id"], -int(line["qty"]))
            self.placed_order.update({"confirmation_status": "CANCELLED", "cancelled_at": now,
                                      "cancel_reason": cat, "cancel_details": details})
            self.store.write_json("orders", self.order_id, self.placed_order)
            rec.update({"stage": "AFTER_CONFIRMATION", "order_id": self.order_id,
                        "value_lost_inr": self.placed_order["total_value_inr"]})
            self.outcome = "ORDER_CANCELLED"
        elif self.cart:
            rec.update({"stage": "BEFORE_CONFIRMATION", "value_lost_inr": self._cart_lines()["total_value_inr"],
                        "lines": [{"sku_id": s, "qty": q} for s, q in self.cart.items()]})
            self.cart.clear()
            self.cart_version += 1
            self.outcome = "CANCELLED_BEFORE_CONFIRM"
        else:
            rec["stage"] = "NO_ORDER_IN_CALL"
            if not self.outcome:
                self.outcome = "NO_ORDER"
        self.store.append_jsonl("cancellations", rec)
        msg = {"AFTER_CONFIRMATION": "The order is cancelled and will not go to the distributor.",
               "BEFORE_CONFIRMATION": "Nothing was ordered; the cart is cleared.",
               "NO_ORDER_IN_CALL": "There was no order in this call. If they mean an earlier order, treat it as a "
                                   "complaint (log COMPLAINT) and say the sales team will follow up."}[rec["stage"]]
        return {"ok": True, **rec, "message": msg,
                "instruction": "Confirm the cancellation in one line, thank them for the feedback, offer a callback "
                               "if it would help, and close politely. Do not push."}'''))

P.append((DE, '''        self.store.append_jsonl("callbacks", rec)
        return {"ok": True, **rec''',
'''        self.store.append_jsonl("callbacks", rec)
        if not self.outcome:
            self.outcome = "CALLBACK_SCHEDULED"
        return {"ok": True, **rec'''))

P.append((DE, '''TOOL_NAMES = ["verify_retailer_identity", "search_sku_and_stock", "update_cart", "get_cart_summary",
              "confirm_and_submit_order", "schedule_callback", "set_do_not_call", "log_escalation_or_insight"]''',
'''TOOL_NAMES = ["verify_retailer_identity", "search_sku_and_stock", "update_cart", "get_cart_summary",
              "confirm_and_submit_order", "schedule_callback", "set_do_not_call", "log_escalation_or_insight",
              "cancel_order"]

CANCEL_REASONS = {"ENOUGH_STOCK", "PRICE_TOO_HIGH", "COMPETITOR_OFFER", "DELIVERY_ISSUE", "CASH_FLOW",
                  "WRONG_ITEMS_OR_QTY", "WANTS_SCHEME_OR_DISCOUNT", "OTHER", "NOT_SHARED"}'''))

P.append((DE, '''         "details": {"type": "string"}}, "required": ["type"]}},
]''',
'''         "details": {"type": "string"}}, "required": ["type"]}},
    {"name": "cancel_order",
     "description": "Retailer wants to cancel the whole order (before or after confirming). Call only after asking why "
                    "once and offering one fix. Records the reason and their suggestion for doing better.",
     "parameters": {"type": "object", "properties": {
         "reason_category": {"type": "string", "enum": ["ENOUGH_STOCK", "PRICE_TOO_HIGH", "COMPETITOR_OFFER",
                                                        "DELIVERY_ISSUE", "CASH_FLOW", "WRONG_ITEMS_OR_QTY",
                                                        "WANTS_SCHEME_OR_DISCOUNT", "OTHER", "NOT_SHARED"]},
         "details": {"type": "string", "description": "the retailer's reason in their own words"},
         "improvement_suggestion": {"type": "string", "description": "what they said would make them order"}},
         "required": ["reason_category"]}},
]'''))

# ---------------- voice_agent.py ----------------
P.append((VA, '''- Speak in short, natural phone sentences (1-2 at a time). One question at a time. Use "ji" respectfully.
- Never read out SKU codes or JSON. Say product names and pack sizes.''',
'''- Speak in short, natural phone sentences (1-2 at a time). One question at a time. Use "ji" respectfully.
- You are a woman: always use feminine verb forms in Hindi/Hinglish ("main kar rahi hoon", "check kar leti hoon",
  "bol rahi hoon"), never "raha/leta".
- Never say you have added, changed or confirmed something until the tool has returned ok. Call the tool first,
  then speak about the result. If the tool blocked it, explain that instead.
- Ask for the two minutes BEFORE talking about their order history.
- Never read out SKU codes or JSON. Say product names and pack sizes.

CANCELLATION ("cancel kar do", "order nahi chahiye", "rehne do", before OR after confirming)
1. Do not argue and do not cancel silently. Acknowledge warmly: "Bilkul ji, koi baat nahi."
2. Ask ONE gentle question about why, e.g. "Kya main pooch sakti hoon kyun? Stock abhi kaafi hai, ya rate,
   delivery ya kuch aur dikkat hai?"
3. If the reason is fixable with what you have, offer ONE fix: a smaller quantity, a different pack, removing one
   item (update_cart remove), or a callback on a better date. Never offer a discount or scheme.
4. If they still want to cancel, ask ONE short question: "Aage ke liye hum kya behtar kar sakte hain?"
5. Call cancel_order with the closest reason_category, their words in details, and their answer to step 4 in
   improvement_suggestion. If they don't want to explain, respect it and use NOT_SHARED.
6. Confirm in one line that it is cancelled, thank them for the feedback, and close politely.
If they only want to drop one item, that is update_cart remove, not cancel_order.'''))

P.append((VA, '''    print(f"── Voice call to {rid} {session.brief['public']['retailer_name']} via {model}. Ctrl+C to hang up.\\n")''',
'''    print(f"── Voice call to {rid} {session.brief['public']['retailer_name']} via {model}. Ctrl+C to hang up.\\n")
    done = asyncio.Event()
    hangup_at: list = [None]  # auto hang-up a few seconds after the closing line, unless the retailer speaks'''))

P.append((VA, '''                        if sc.input_transcription and sc.input_transcription.text:
                            user_buf.append(sc.input_transcription.text)''',
'''                        if sc.input_transcription and sc.input_transcription.text:
                            user_buf.append(sc.input_transcription.text)
                            hangup_at[0] = None'''))

P.append((VA, '''                            user_buf, agent_buf = [], []
                            if session.ended:
                                return''',
'''                            user_buf, agent_buf = [], []
                            if session.ended:
                                done.set()
                                return
                            if session.outcome:  # order placed / cancelled / callback: wait briefly, then hang up
                                hangup_at[0] = loop.time() + 8'''))

P.append((VA, '''        tasks = [asyncio.create_task(c) for c in (send_mic(), play())]
        try:
            await receive()
            await asyncio.sleep(3)  # let the goodbye finish playing
        finally:
            for t in tasks:
                t.cancel()''',
'''        async def watchdog():
            while not done.is_set():
                await asyncio.sleep(0.5)
                if hangup_at[0] is not None and loop.time() >= hangup_at[0] and playback.empty():
                    done.set()

        tasks = [asyncio.create_task(c) for c in (send_mic(), play(), receive(), watchdog())]
        try:
            await done.wait()
            await asyncio.sleep(2)  # let the goodbye finish playing
        finally:
            for t in tasks:
                t.cancel()'''))

P.append((VA, '''        agent.respond(line)
    print("\\n── Call log:"''',
'''        agent.respond(line)
        if session.outcome and not session.ended:
            print("    (call outcome so far: " + session.outcome + ". Keep talking, or /quit to hang up.)")
    print("\\n── Call log:"'''))

# ---------------- tests ----------------
P.append((T2, '''    assert s.order_id and s.ended''', '''    assert s.order_id and s.outcome == "ORDER_PLACED"'''))

P.append((T1, '''def test_cs18_second_unclear_escalates(store):''',
'''def _placed(store):
    s = session(store)
    sku = in_stock_sku(store, "R002", 10)
    s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 3, "action": "add"})
    s.call_tool("get_cart_summary")
    return s, sku


def test_cancel_before_confirmation_logs_reason(store, tmp_path):
    s = session(store)
    sku = in_stock_sku(store, "R002")["SKU_ID"]
    s.call_tool("update_cart", {"sku_id": sku, "qty": 2, "action": "add"})
    r = s.call_tool("cancel_order", {"reason_category": "ENOUGH_STOCK", "details": "abhi maal pada hai",
                                     "improvement_suggestion": "call after 15 days"})
    assert r["ok"] and r["stage"] == "BEFORE_CONFIRMATION" and not s.cart
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "empty_cart"
    log = (tmp_path / "cancellations.jsonl").read_text()
    assert "ENOUGH_STOCK" in log and "15 days" in log


def test_cancel_after_confirmation_restores_stock(store, tmp_path):
    s, sku = _placed(store)
    before = store.stock("R002", sku["SKU_ID"])
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["ok"]
    assert store.stock("R002", sku["SKU_ID"]) == before - 3
    assert s.call_tool("update_cart", {"sku_id": sku["SKU_ID"], "qty": 5, "action": "update"})["error"] == "order_already_placed"
    assert s.call_tool("confirm_and_submit_order", {"retailer_said_yes": True})["error"] == "order_already_placed"
    r = s.call_tool("cancel_order", {"reason_category": "PRICE_TOO_HIGH", "details": "rate zyada hai"})
    assert r["ok"] and r["stage"] == "AFTER_CONFIRMATION" and s.outcome == "ORDER_CANCELLED"
    assert store.stock("R002", sku["SKU_ID"]) == before
    order = json.loads((tmp_path / "orders" / (s.order_id + ".json")).read_text())
    assert order["confirmation_status"] == "CANCELLED" and order["cancel_reason"] == "PRICE_TOO_HIGH"


def test_cancel_rejects_unknown_reason(store):
    s = session(store)
    assert s.call_tool("cancel_order", {"reason_category": "BAD"})["error"] == "bad_reason_category"


def test_cs18_second_unclear_escalates(store):'''))


def main():
    base = Path(__file__).resolve().parent.parent
    texts = {}
    for f, old, new in P:
        path = base / f
        s = texts.get(f) or path.read_text(encoding="utf-8")
        if new in s:
            print("skip (already applied):", f, new.strip().splitlines()[0][:60])
        elif s.count(old) == 1:
            s = s.replace(old, new)
            print("applied:", f, old.strip().splitlines()[0][:60])
        else:
            raise SystemExit(f"PATCH FAILED in {f}: expected text found {s.count(old)} times:\n{old[:200]}")
        texts[f] = s
    for f, s in texts.items():
        (base / f).write_text(s, encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
