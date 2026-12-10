"""
data_engine.py — Layers 0, 1 and 3 of the Marico GT telecalling agent.

Layer 0  DataStore       Excel -> SQLite, validation, structured outputs (JSON / JSONL)
Layer 1  DecisionEngine  who to call, what / how much to recommend, cross-sell, escalation rules
Layer 3  CallSession     server-side call state + the 8 guardrail tools the LLM is allowed to call

Core principle: the LLM owns the conversation; this file owns every fact.
Prices, stock, units, cart contents and order totals never come from the model.

Data rules enforced here (from the brief / workbook README):
  * stock is always checked at the retailer's MAPPED distributor (Retailer_Master.Distributor_ID)
  * a quantity above Available_Stock_Units is never accepted
  * order value uses Distributor_Billing_Price_INR, never MRP
  * an order is only written after a full read-back AND explicit confirmation
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_XLSX = HERE / "data" / "Marico_Synthetic_Data.xlsx"
DEFAULT_OUT = HERE / "outputs"

SHEETS = ["Retailer_Master", "Product_Master", "Purchase_History",
          "Distributor_Inventory", "Retailer_Preferences", "Call_Scenarios"]

# Script of a transcript -> language. Used to follow a retailer who switches language mid-call.
SCRIPT_RANGES = [
    (0x0900, 0x097F, "Hindi"),      # Devanagari (Marathi if that is the retailer's language)
    (0x0980, 0x09FF, "Bengali"),    # Bengali script (Assamese if that is the retailer's language)
    (0x0A00, 0x0A7F, "Punjabi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Odia"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
]
SHARED_SCRIPT = {("Hindi", "Marathi"): "Marathi", ("Bengali", "Assamese"): "Assamese"}


def detect_script_language(text: str, home_language: str | None = None, min_letters: int = 4) -> str | None:
    """Language implied by the dominant Indic script in `text`, or None (Latin / too short / mixed).
    Latin text is ambiguous (English or romanised Hindi), so it is left to the model."""
    counts: dict[str, int] = {}
    letters = 0
    for ch in text:
        if not ch.isalpha():
            continue
        letters += 1
        cp = ord(ch)
        for lo, hi, lang in SCRIPT_RANGES:
            if lo <= cp <= hi:
                counts[lang] = counts.get(lang, 0) + 1
                break
    if not counts:
        return None
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    if n < min_letters or n < 0.6 * letters:
        return None
    return SHARED_SCRIPT.get((lang, home_language), lang)


# Languages Gemini Live handles directly (tier 1) vs. long-tail routed elsewhere (tier 2).
TIER2_LANGUAGES = {"Assamese"}

# Units that map 1:1 to the SKU's sellable unit.
UNIT_WORDS = {"piece", "pieces", "pc", "pcs", "unit", "units", "bottle", "bottles", "pack", "packs",
              "packet", "packets", "sachet", "sachets", "jar", "jars", "tin", "tins", "tube", "tubes",
              "can", "cans", "nag", "piece(s)", "1-litre pack", "5-litre pack", ""}
# Well-defined multipliers (not a guess).
DOZEN_WORDS = {"dozen", "darjan", "darzan", "dz"}
# Container words with NO documented conversion (CS07): never guess, always clarify.
UNDEFINED_CONTAINER_WORDS = {"box", "boxes", "case", "cases", "peti", "petti", "carton", "cartons",
                             "crate", "crates", "dabba", "dabbe", "outer", "outers", "bundle", "bundles"}
LITRE_WORDS = {"l", "lt", "ltr", "ltrs", "litre", "litres", "liter", "liters"}

# Cross-sell text in Retailer_Preferences -> candidate SKUs, in order of preference.
CROSS_SELL_MAP = {
    "parachute 200 ml to 500 ml trade-up": ["P001"],
    "saffola gold replenishment": ["P006", "P007"],
    "livon / set wet personal care cross-sell": ["P012", "P014", "P015", "P013"],
    "saffola oats cross-sell": ["P009", "P010", "P011"],
}

# Colloquial / Hinglish words -> catalogue vocabulary for SKU search.
SYNONYMS = {
    "nariyal": "coconut", "naariyal": "coconut", "tel": "oil", "tail": "oil",
    "jasmine": "jasmine", "chameli": "jasmine", "aloe": "aloe", "aloevera": "aloe vera",
    "deo": "deodorant", "deodrant": "deodorant", "gel": "gel", "cream": "cream",
    "oat": "oats", "oats": "oats", "masala": "masala", "shahad": "honey", "shehad": "honey",
    "peanut": "peanut", "butter": "butter", "serum": "serum", "setwet": "set wet",
    "parashoot": "parachute", "parachut": "parachute", "safola": "saffola", "saffolla": "saffola",
    "livan": "livon", "nihaar": "nihar",
}
SIZE_ADJECTIVES = {"small", "chhota", "chhoti", "chota", "choti", "big", "bada", "badi", "large",
                   "medium", "beech", "wala", "wali", "bottle", "packet", "pack"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9. ]", " ", str(s).lower())).strip()


def _pack_volume(pack_size: str) -> tuple[float, str] | None:
    """'500 ml' -> (500,'ml'); '1 litre' -> (1000,'ml'); '1 kg' -> (1000,'g')."""
    m = re.match(r"\s*([\d.]+)\s*([a-z]+)", str(pack_size).lower())
    if not m:
        return None
    n, u = float(m.group(1)), m.group(2)
    if u in LITRE_WORDS:
        return n * 1000, "ml"
    if u in {"kg", "kgs"}:
        return n * 1000, "g"
    if u in {"ml"}:
        return n, "ml"
    if u in {"g", "gm", "gms", "gram", "grams"}:
        return n, "g"
    return None


# ═════════════════════════════════════════════════════════════════════════════
# LAYER 0 — Data & Output
# ═════════════════════════════════════════════════════════════════════════════
class DataStore:
    def __init__(self, xlsx_path: str | Path = DEFAULT_XLSX, out_dir: str | Path = DEFAULT_OUT,
                 db_path: str = ":memory:"):
        self.xlsx_path = Path(xlsx_path)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.issues: list[str] = []
        self._load()
        self.issues += self._validate()

    # ── load ────────────────────────────────────────────────────────────────
    def _load(self) -> None:
        frames = pd.read_excel(self.xlsx_path, sheet_name=None)
        missing = [s for s in SHEETS if s not in frames]
        if missing:
            raise ValueError(f"Workbook is missing sheets: {missing}")
        for name in SHEETS:
            df = frames[name].copy()
            df.columns = [str(c).strip() for c in df.columns]
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].astype(str).str.strip().where(df[c].notna(), None)
            df.to_sql(name, self.db, index=False, if_exists="replace")
        if "README" in frames:
            self.readme = {str(r.iloc[0]): str(r.iloc[1]) for _, r in frames["README"].iterrows()}
        else:
            self.readme = {}
        cur = self.db.cursor()
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_inv ON Distributor_Inventory(Distributor_ID, SKU_ID)")
        cur.execute("CREATE INDEX IF NOT EXISTS ix_ph ON Purchase_History(Retailer_ID)")
        self.db.commit()

    # ── validation (imperfect, interconnected data) ─────────────────────────
    def _validate(self) -> list[str]:
        q = lambda sql: [tuple(r) for r in self.db.execute(sql).fetchall()]
        issues = []
        for rid, did in q("""SELECT r.Retailer_ID, r.Distributor_ID FROM Retailer_Master r
                             WHERE r.Distributor_ID NOT IN (SELECT DISTINCT Distributor_ID FROM Distributor_Inventory)"""):
            issues.append(f"ERROR retailer {rid} maps to distributor {did} with no inventory rows")
        for (sku,) in q("SELECT DISTINCT SKU_ID FROM Purchase_History WHERE SKU_ID NOT IN (SELECT SKU_ID FROM Product_Master)"):
            issues.append(f"ERROR purchase history references unknown SKU {sku}")
        for (rid,) in q("SELECT DISTINCT Retailer_ID FROM Purchase_History WHERE Retailer_ID NOT IN (SELECT Retailer_ID FROM Retailer_Master)"):
            issues.append(f"ERROR purchase history references unknown retailer {rid}")
        for (rid,) in q("SELECT Retailer_ID FROM Retailer_Master WHERE Retailer_ID NOT IN (SELECT Retailer_ID FROM Retailer_Preferences)"):
            issues.append(f"WARN retailer {rid} has no preferences row")
        for (n,) in q("SELECT COUNT(*) FROM Purchase_History p JOIN Retailer_Master r USING(Retailer_ID) "
                      "LEFT JOIN Distributor_Inventory i ON i.Distributor_ID=r.Distributor_ID AND i.SKU_ID=p.SKU_ID "
                      "WHERE i.SKU_ID IS NULL"):
            if n:
                issues.append(f"WARN {n} purchase-history lines have no inventory row at the mapped distributor")
        for (n,) in q("SELECT COUNT(*) FROM Distributor_Inventory WHERE Available_Stock_Units < 0"):
            if n:
                issues.append(f"ERROR {n} inventory rows have negative stock")
        for (n,) in q("""SELECT COUNT(*) FROM Distributor_Inventory WHERE
                         (Available_Stock_Units = 0 AND Stock_Status != 'Out of stock') OR
                         (Available_Stock_Units > 0 AND Stock_Status = 'Out of stock')"""):
            if n:
                issues.append(f"WARN {n} inventory rows where Stock_Status disagrees with Available_Stock_Units "
                              "(units are trusted)")
        for (n,) in q("""SELECT COUNT(*) FROM Retailer_Master r JOIN Retailer_Preferences p USING(Retailer_ID)
                         WHERE r.Preferred_Language != p.Preferred_Language"""):
            if n:
                issues.append(f"WARN {n} retailers have different languages in Master vs Preferences (Preferences used)")
        # README record counts vs reality
        rec = self.readme.get("Records", "")
        counts = {
            "test scenarios": q("SELECT COUNT(*) FROM Call_Scenarios")[0][0],
            "distributor-SKU inventory rows": q("SELECT COUNT(*) FROM Distributor_Inventory")[0][0],
            "retailers": q("SELECT COUNT(*) FROM Retailer_Master")[0][0],
            "SKUs": q("SELECT COUNT(*) FROM Product_Master")[0][0],
        }
        for label, actual in counts.items():
            m = re.search(r"([\d,]+)\s+" + re.escape(label), rec)
            if m and int(m.group(1).replace(",", "")) != actual:
                issues.append(f"NOTE README says {m.group(1)} {label}; workbook has {actual}")
        return issues

    # ── reads ───────────────────────────────────────────────────────────────
    def one(self, sql: str, *args) -> dict | None:
        r = self.db.execute(sql, args).fetchone()
        return dict(r) if r else None

    def all(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def retailer(self, rid: str) -> dict | None:
        return self.one("""SELECT r.*, p.Preferred_Calling_Window, p.Preferred_Language AS Pref_Language,
                                  p.Preferred_Brands, p.Purchase_Frequency_Days, p.Typical_Order_Value_INR,
                                  p.Cross_Sell_Opportunity, p.Do_Not_Call_Flag
                           FROM Retailer_Master r LEFT JOIN Retailer_Preferences p USING(Retailer_ID)
                           WHERE r.Retailer_ID = ?""", rid)

    def product(self, sku: str) -> dict | None:
        return self.one("SELECT * FROM Product_Master WHERE SKU_ID = ?", sku)

    def products(self) -> list[dict]:
        return self.all("SELECT * FROM Product_Master ORDER BY SKU_ID")

    def history(self, rid: str) -> list[dict]:
        return self.all("""SELECT h.*, p.Brand, p.Product_Name, p.Pack_Size, p.Selling_Unit
                           FROM Purchase_History h JOIN Product_Master p USING(SKU_ID)
                           WHERE h.Retailer_ID = ? ORDER BY h.Days_Since_Last_Order DESC""", rid)

    def stock(self, rid: str, sku: str) -> int:
        """Stock for a SKU at the retailer's MAPPED distributor. 0 if no row."""
        r = self.one("""SELECT i.Available_Stock_Units FROM Retailer_Master r
                        JOIN Distributor_Inventory i ON i.Distributor_ID = r.Distributor_ID
                        WHERE r.Retailer_ID = ? AND i.SKU_ID = ?""", rid, sku)
        return int(r["Available_Stock_Units"]) if r else 0

    def price(self, sku: str) -> float:
        """Distributor billing price — the ONLY price used for order value."""
        return float(self.product(sku)["Distributor_Billing_Price_INR"])

    # ── writes ──────────────────────────────────────────────────────────────
    def decrement_stock(self, rid: str, sku: str, qty: int) -> None:
        self.db.execute("""UPDATE Distributor_Inventory SET Available_Stock_Units = Available_Stock_Units - ?
                           WHERE SKU_ID = ? AND Distributor_ID =
                                 (SELECT Distributor_ID FROM Retailer_Master WHERE Retailer_ID = ?)""",
                        (qty, sku, rid))
        self.db.commit()

    def set_dnc(self, rid: str) -> None:
        self.db.execute("UPDATE Retailer_Preferences SET Do_Not_Call_Flag='Yes' WHERE Retailer_ID=?", (rid,))
        self.db.commit()

    def write_json(self, sub: str, name: str, obj: dict) -> Path:
        d = self.out_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.json"
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")  # Windows default is cp1252
        return p

    def append_jsonl(self, name: str, obj: dict) -> None:
        with open(self.out_dir / f"{name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ═════════════════════════════════════════════════════════════════════════════
# LAYER 1 — Pre-call Decision Engine (deterministic rules, no LLM)
# ═════════════════════════════════════════════════════════════════════════════
def _parse_window(w: str) -> tuple[time, time] | None:
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})", str(w or ""))
    if not m:
        return None
    a, b, c, d = map(int, m.groups())
    return time(a, b), time(c, d)


def _median(values) -> float:
    vals = sorted(v for v in values if v)
    return vals[len(vals) // 2] if vals else 0


def value_weight(order_value, order_median, monthly_sales, sales_median) -> float:
    """How valuable a retailer is, relative to the median retailer (1.0 = median).
    Blends the typical order (what this call can win) with estimated monthly sales (how big the
    outlet is). Either figure missing -> the other alone; both missing -> 1.0."""
    parts = []
    if order_value and order_median:
        parts.append(order_value / order_median)
    if monthly_sales and sales_median:
        parts.append(monthly_sales / sales_median)
    return sum(parts) / len(parts) if parts else 1.0


# ── Follow-ups: who acts on each callback, and by when ───────────────────────
# Two lanes (guru, 2026-12-10). AI_REDIAL: Priya calls again (line cut, time limit, silent line, unconfirmed cart,
# "call me later"); due callbacks go to the top of her call queue, done when she reaches the retailer, handed to a
# person after MAX_REDIAL_ATTEMPTS failed tries. HUMAN: the sales team of the retailer's distributor follows up
# (sales rep wanted, half-done cancel, unsaved order change, a language Priya cannot serve), plus complaint checks
# and discount notes, which never promise the retailer a call. The Excel has no rep names, so the owner is the
# distributor's sales team; production maps it to a named rep in the CRM. Status changes are appended to
# callback_status.jsonl (the callback records themselves are never rewritten).
HUMAN_TRIGGERS = ("CANCEL_NOT_COMPLETED", "ORDER_CHANGE_NOT_CONFIRMED", "SALES_REP_REQUESTED", "REDIALS_FAILED")
BEFORE_DISPATCH_H = 2      # a half-done cancel or unsaved change must be checked before the order ships
CHECK_DUE_H = 24           # complaint checks and discount notes
MAX_REDIAL_ATTEMPTS = 3
OPEN_STATES = ("OPEN", "IN_PROGRESS", "ATTEMPT_FAILED")
CLOSED_STATES = ("DONE", "CANCELLED", "HANDED_TO_HUMAN")
_HUMAN_WORDS = re.compile(r"\b(rep|representative|sales|human|person|manager|team|executive|salesman|language)\b", re.I)
_DAY_AFTER = re.compile(r"\b(day after|parso|parson)\b", re.I)
_TOMORROW = re.compile(r"\b(tomorrow|tmrw|kal|naale|nalai|naalai|repu|udya|kaal|agle din)\b", re.I)
_EVENING = re.compile(r"\b(evening|shaam|sham|saam|night|raat|malai|sanje|saayantram|sayantram|sandhya)\b", re.I)
_MORNING = re.compile(r"\b(morning|subah|subha|kaalai|beligge|udayam|sakali|sakaale)\b", re.I)
_AFTERNOON = re.compile(r"\b(afternoon|dopahar|dopehar|madhyanam|lunch)\b", re.I)


def next_window_slot(now: datetime, window: str | None) -> datetime:
    """The earliest moment at or after now inside the retailer's calling window (now if no window is known)."""
    w = _parse_window(window or "")
    if not w:
        return now
    start, end = datetime.combine(now.date(), w[0]), datetime.combine(now.date(), w[1])
    if now < start:
        return start
    if now < end:
        return now
    return start + timedelta(days=1)


def in_window(when: datetime, window: str | None) -> bool:
    w = _parse_window(window or "")
    return bool(w and w[0] <= when.time() < w[1])


def parse_callback_time(text: str, now: datetime) -> datetime | None:
    """The time a retailer asked to be called, from free text: 'after 5 PM', 'kal 11 baje', 'tomorrow evening',
    'in 2 hours', '17:30'. None when it names no time at all ('later', 'jab free ho'). A bare hour of 1-7 is
    afternoon/evening (a shop's day), 8-11 is morning, unless the words say otherwise."""
    t = str(text or "").lower()
    if not t.strip():
        return None
    if (m := re.search(r"(\d{1,2})\s*(hours?|hrs?|ghante|ghanta|gante)\b", t)):
        return now + timedelta(hours=int(m.group(1)))
    if (m := re.search(r"(\d{1,3})\s*(minutes?|mins?|minat|nimisham)\b", t)):
        return now + timedelta(minutes=int(m.group(1)))
    days = 2 if _DAY_AFTER.search(t) else 1 if _TOMORROW.search(t) else 0
    hour = minute = None
    for m in re.finditer(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?)?(?![\d])", t):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if h > 23 or mi > 59:
            continue
        ampm = (m.group(3) or "").replace(".", "").replace(" ", "")
        if ampm == "pm" and h < 12:
            h += 12
        elif ampm == "am" and h == 12:
            h = 0
        elif not ampm and h < 12 and (_EVENING.search(t) or _AFTERNOON.search(t)
                                      or (h <= 7 and not _MORNING.search(t))):
            h += 12
        hour, minute = h, mi
        break
    if hour is None:
        if _EVENING.search(t):
            hour, minute = 17, 0
        elif _AFTERNOON.search(t):
            hour, minute = 14, 0
        elif _MORNING.search(t):
            hour, minute = 10, 0
        elif days:
            return None  # "tomorrow" with no time: the caller uses the retailer's window that day
        else:
            return None
    when = datetime.combine(now.date() + timedelta(days=days), time(hour, minute))
    if not days and when <= now:
        when += timedelta(days=1)
    return when


class FollowUps:
    """Reads callbacks (+ complaint checks and discount notes from escalations) with their current owner, due
    time and status; changes status; feeds the call queue and the console."""

    def __init__(self, store: DataStore):
        self.s = store

    def _jsonl(self, name: str) -> list[dict]:
        p = self.s.out_dir / f"{name}.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out

    # booking -------------------------------------------------------------------------------------------
    def owner_for(self, rid: str, lane: str) -> str:
        if lane != "HUMAN":
            return "Priya (AI redial)"
        r = self.s.retailer(rid) or {}
        return f"Sales team {r.get('Distributor_ID') or '?'}" + (f" ({r['City']})" if r.get("City") else "")

    def plan(self, rid: str, lane: str, trigger: str, preferred_time: str, now: datetime | None = None) -> dict:
        """Owner and due time for a new callback. A time the retailer named is kept even outside their calling
        window (flagged); otherwise the next slot in their window. A half-done cancel or unsaved change is due
        within BEFORE_DISPATCH_H hours."""
        now = now or datetime.now()
        window = (self.s.retailer(rid) or {}).get("Preferred_Calling_Window")
        asked = parse_callback_time(preferred_time, now)
        if lane == "HUMAN" and trigger in ("CANCEL_NOT_COMPLETED", "ORDER_CHANGE_NOT_CONFIRMED"):
            due = now + timedelta(hours=BEFORE_DISPATCH_H)
        elif asked:
            due = asked
        elif _TOMORROW.search(str(preferred_time or "")):  # "tomorrow", no time: their window opens tomorrow
            w = _parse_window(window or "")
            due = datetime.combine((now + timedelta(days=1)).date(), w[0]) if w else now + timedelta(days=1)
        else:
            due = next_window_slot(now, window)
        return {"lane": lane, "owner": self.owner_for(rid, lane), "due_at": due.isoformat(timespec="minutes"),
                "outside_window": bool(asked and _parse_window(window or "") and not in_window(asked, window)),
                "time_understood": bool(asked) or not str(preferred_time or "").strip()
                                   or preferred_time.startswith("as soon as possible"),
                "status": "OPEN"}

    def notify(self, item: dict, summary: str) -> None:
        """Tells the owner (console + notifications.jsonl; email / WhatsApp / CRM task in production)."""
        self.s.append_jsonl("notifications", {
            "id": "NTF-" + uuid.uuid4().hex[:6].upper(), "to": item.get("owner"), "follow_up_id": item.get("id"),
            "retailer_id": item.get("retailer_id"), "due_at": item.get("due_at"), "summary": summary[:300],
            "channel": "console (email / WhatsApp / CRM task in production)",
            "at": datetime.now().isoformat(timespec="seconds")})

    # status --------------------------------------------------------------------------------------------
    def set_status(self, fid: str, status: str, by: str = "sales team", note: str = "", call_id: str | None = None,
                   due_at: str | None = None) -> dict:
        status = str(status).upper()
        if status not in OPEN_STATES + CLOSED_STATES:
            raise ValueError(f"unknown status {status}")
        rec = {"id": fid, "status": status, "by": by, "note": note[:300], "call_id": call_id,
               "at": datetime.now().isoformat(timespec="seconds")}
        if due_at:
            rec["due_at"] = due_at
        self.s.append_jsonl("callback_status", rec)
        return rec

    def all(self) -> list[dict]:
        log: dict[str, list] = {}
        for u in self._jsonl("callback_status"):
            log.setdefault(u.get("id"), []).append(u)
        items = []
        for c in self._jsonl("callbacks"):
            lane = c.get("lane") or ("HUMAN" if c.get("trigger") in HUMAN_TRIGGERS
                                     or _HUMAN_WORDS.search(str(c.get("reason") or "")) else "AI_REDIAL")
            items.append({"id": c.get("callback_id"), "kind": "CALLBACK", "retailer_id": c.get("retailer_id"),
                          "lane": lane, "owner": c.get("owner") or self.owner_for(c.get("retailer_id"), lane),
                          "due_at": c.get("due_at") or str(c.get("created_at") or "")[:16],
                          "reason": c.get("reason"), "preferred_time": c.get("preferred_time"),
                          "booked_by": c.get("booked_by") or "agent", "outside_window": c.get("outside_window", False),
                          "open_cart": c.get("open_cart") or [], "order_id": c.get("order_id"),
                          "call_id": c.get("call_id"), "created_at": c.get("created_at"), "language": c.get("language")})
        for e in self._jsonl("escalations"):
            if e.get("type") not in ("COMPLAINT", "DISCOUNT_REQUEST"):
                continue
            try:
                due = (datetime.fromisoformat(str(e.get("at"))) + timedelta(hours=CHECK_DUE_H)).isoformat(timespec="minutes")
            except ValueError:
                due = str(e.get("at") or "")[:16]
            items.append({"id": e.get("id"), "kind": "COMPLAINT_CHECK" if e["type"] == "COMPLAINT" else "DISCOUNT_NOTE",
                          "retailer_id": e.get("retailer_id"), "lane": "HUMAN",
                          "owner": self.owner_for(e.get("retailer_id"), "HUMAN"), "due_at": due,
                          "reason": e.get("details") or e.get("retailer_words") or e["type"],
                          "retailer_words": e.get("retailer_words"), "preferred_time": None, "booked_by": "agent",
                          "outside_window": False, "open_cart": [], "order_id": None, "call_id": e.get("call_id"),
                          "created_at": e.get("at"), "no_callback": True})
        for it in items:
            ups = log.get(it["id"], [])
            it["status"] = ups[-1]["status"] if ups else "OPEN"
            it["attempts"] = sum(u["status"] == "ATTEMPT_FAILED" for u in ups)
            it["due_at"] = next((u["due_at"] for u in reversed(ups) if u.get("due_at")), it["due_at"])
            it["history"] = [{k: u.get(k) for k in ("status", "by", "note", "at")} for u in ups]
        return items

    def open_items(self, rid: str | None = None, lane: str | None = None) -> list[dict]:
        return [i for i in self.all() if i["status"] in OPEN_STATES and (rid is None or i["retailer_id"] == rid)
                and (lane is None or i["lane"] == lane)]

    def queue_state(self, now: datetime) -> dict[str, dict]:
        """Per retailer: open AI redials due now / later, and whether a sales-team callback is open."""
        st: dict[str, dict] = {}
        for i in self.open_items():
            if i["kind"] != "CALLBACK":
                continue  # complaint checks and discount notes never hold or move a call
            e = st.setdefault(i["retailer_id"], {"human": [], "due": [], "later": []})
            if i["lane"] == "HUMAN":
                e["human"].append(i)
            else:
                e["due" if str(i["due_at"]) <= now.isoformat(timespec="minutes") else "later"].append(i)
        for e in st.values():
            e["due"].sort(key=lambda x: str(x["due_at"]))
            e["later"].sort(key=lambda x: str(x["due_at"]))
        return st

    def board(self, now: datetime | None = None) -> dict:
        now = now or datetime.now()
        stamp = now.isoformat(timespec="minutes")
        names = {}

        def view(i):
            rid = i["retailer_id"]
            if rid not in names:
                r = self.s.retailer(rid) or {}
                names[rid] = (r.get("Retailer_Name"), r.get("City"), r.get("Preferred_Calling_Window"))
            n, city, win = names[rid]
            return {**i, "retailer_name": n, "city": city, "calling_window": win,
                    "overdue": i["status"] in OPEN_STATES and str(i["due_at"]) < stamp}

        items = [view(i) for i in self.all()]
        by_due = lambda i: str(i["due_at"])
        return {"redial": sorted([i for i in items if i["lane"] == "AI_REDIAL" and i["status"] in OPEN_STATES], key=by_due),
                "sales_team": sorted([i for i in items if i["lane"] == "HUMAN" and i["status"] in OPEN_STATES], key=by_due),
                "closed": sorted([i for i in items if i["status"] in CLOSED_STATES],
                                 key=lambda i: str((i["history"] or [{}])[-1].get("at")), reverse=True)[:8],
                "now": stamp}

    # after each call -----------------------------------------------------------------------------------
    def on_call_closed(self, session: "CallSession") -> list[dict]:
        """Updates the retailer's earlier AI redials after a call: reached -> DONE; not reached -> ATTEMPT_FAILED
        and re-planned for the next window slot; the MAX_REDIAL_ATTEMPTS-th failure hands it to the sales team.
        A do-not-call request cancels every open callback for the retailer. Callbacks booked in this call are
        left alone."""
        new_ids = {c["callback_id"] for c in session.callbacks_booked}
        changed = []
        dnc = session.outcome == "DO_NOT_CALL"
        for i in self.open_items(session.retailer_id):
            if i["id"] in new_ids or i["kind"] != "CALLBACK":
                continue
            if dnc:
                changed.append(self.set_status(i["id"], "CANCELLED", "system", "retailer asked not to be called",
                                               session.call_id))
            elif i["lane"] != "AI_REDIAL":
                continue
            elif session.verified is True:
                changed.append(self.set_status(i["id"], "DONE", "Priya", f"retailer reached in {session.call_id}",
                                               session.call_id))
            elif i["attempts"] + 1 >= MAX_REDIAL_ATTEMPTS:
                self.set_status(i["id"], "ATTEMPT_FAILED", "Priya", "not reached", session.call_id)
                changed.append(self.set_status(i["id"], "HANDED_TO_HUMAN", "system",
                                               f"{MAX_REDIAL_ATTEMPTS} redials did not reach the retailer",
                                               session.call_id))
                session._system_callback("REDIALS_FAILED", f"{MAX_REDIAL_ATTEMPTS} redials did not reach the "
                                                           f"retailer; first callback {i['id']}: {i['reason']}",
                                         lane="HUMAN", force=True)
            else:
                window = (self.s.retailer(session.retailer_id) or {}).get("Preferred_Calling_Window")
                nxt = next_window_slot(datetime.now() + timedelta(hours=1), window)
                changed.append(self.set_status(i["id"], "ATTEMPT_FAILED", "Priya", "not reached", session.call_id,
                                               due_at=nxt.isoformat(timespec="minutes")))
        return changed


class DecisionEngine:
    def __init__(self, store: DataStore):
        self.s = store
        self.follow_ups = FollowUps(store)

    # When to call ----------------------------------------------------------
    def call_queue(self, now: datetime | None = None, respect_window: bool = True) -> list[dict]:
        """Callable retailers, most urgent first.
        urgency = (days since last order of anything / Purchase_Frequency_Days) x value weight,
        value weight = average of (Typical_Order_Value / its median) and (Estimated_Monthly_Sales / its
        median): the order at stake on this call and the size of the outlet's business, so bigger
        outlets rank higher at equal lateness. A missing figure falls back to the other one.
        DNC retailers are never returned.
        Follow-ups come first: a retailer with an AI redial that is due goes to the top (earliest due first,
        row["callback_due"]); a retailer whose redial is due later, or whose sales team follow-up is still open,
        is held out until then, so Priya never calls over the sales team or before the time the retailer asked."""
        now = now or datetime.now()
        follow = self.follow_ups.queue_state(now)
        rows = self.s.all("""SELECT r.Retailer_ID, r.Retailer_Name, r.City, r.Retailer_Segment,
                                    r.Estimated_Monthly_Sales_INR, p.Preferred_Calling_Window,
                                    p.Preferred_Language, p.Purchase_Frequency_Days,
                                    p.Typical_Order_Value_INR, p.Do_Not_Call_Flag,
                                    (SELECT MIN(Days_Since_Last_Order) FROM Purchase_History h
                                     WHERE h.Retailer_ID = r.Retailer_ID) AS days_since_any
                             FROM Retailer_Master r JOIN Retailer_Preferences p USING(Retailer_ID)""")
        order_median = _median(r["Typical_Order_Value_INR"] for r in rows)
        sales_median = _median(r["Estimated_Monthly_Sales_INR"] for r in rows)
        out = []
        for r in rows:
            if str(r["Do_Not_Call_Flag"]).strip().lower() == "yes":
                continue
            f = follow.get(r["Retailer_ID"])
            if f and (f["human"] or (f["later"] and not f["due"])):
                continue  # with the sales team, or the retailer asked for a later time
            due = f["due"][0] if f and f["due"] else None
            win = _parse_window(r["Preferred_Calling_Window"])
            in_window = bool(win and win[0] <= now.time() < win[1])
            if respect_window and not in_window and not (due and due.get("outside_window")):
                continue
            freq = r["Purchase_Frequency_Days"] or 30
            lateness = (r["days_since_any"] or 0) / freq
            weight = value_weight(r["Typical_Order_Value_INR"], order_median,
                                  r["Estimated_Monthly_Sales_INR"], sales_median)
            out.append({**r, "in_window": in_window, "lateness": round(lateness, 2),
                        "value_weight": round(weight, 2), "urgency": round(lateness * weight, 3),
                        "callback_due": {k: due.get(k) for k in ("id", "reason", "due_at", "attempts",
                                                                 "preferred_time", "outside_window")}
                        if due else None})
        return sorted(out, key=lambda x: (x["callback_due"] is None,
                                          (x["callback_due"] or {}).get("due_at") or "", -x["urgency"]))

    # What & how much --------------------------------------------------------
    def recommendations(self, rid: str, top_n: int = 3) -> list[dict]:
        """SKUs most likely to be running low, in stock at the mapped distributor.
        depletion = estimated units sold since last order / last order qty
                  = (Avg_Monthly x days_since/30) / Last_Order_Qty
        qty = min(max(MOQ, round(Avg_Monthly x days_since/30)), stock), kept within 0.5x-1.5x of the
        last order so a single long gap cannot produce a spike."""
        recs = []
        for h in self.s.history(rid):
            stock = self.s.stock(rid, h["SKU_ID"])
            if stock <= 0:
                continue
            avg, days = h["Average_Monthly_Quantity_Units"] or 0, h["Days_Since_Last_Order"] or 0
            last = h["Last_Order_Quantity_Units"] or avg or 1
            consumed = avg * days / 30
            depletion = consumed / last if last else 0
            moq = int(self.s.product(h["SKU_ID"])["MOQ_Units"] or 1)
            qty = round(consumed)
            qty = max(qty, round(0.5 * last), moq)
            qty = min(qty, round(1.5 * last) if last else qty, stock)
            qty = max(qty, min(moq, stock))
            recs.append({
                "sku_id": h["SKU_ID"], "product": f'{h["Product_Name"]} {h["Pack_Size"]}',
                "selling_unit": h["Selling_Unit"], "last_qty": h["Last_Order_Quantity_Units"],
                "previous_qty": h["Previous_Order_Quantity_Units"], "avg_monthly_qty": avg,
                "days_since_last_order": days, "depletion": round(depletion, 2),
                "suggested_qty": int(qty), "available_stock": stock,
                "unit_price_inr": self.s.price(h["SKU_ID"]),
                "reason": f"last ordered {days} days ago ({last} units); sells ~{avg}/month",
            })
        recs.sort(key=lambda r: (r["depletion"], r["avg_monthly_qty"]), reverse=True)
        return recs[:top_n]

    # When to cross-sell ----------------------------------------------------
    def cross_sell(self, rid: str) -> dict | None:
        """One in-stock item from Retailer_Preferences.Cross_Sell_Opportunity.
        Only revealed to the agent AFTER the core order has a line in it (see CallSession)."""
        r = self.s.retailer(rid)
        opp = _norm(r.get("Cross_Sell_Opportunity") or "")
        if not opp or "no clear" in opp:
            return None
        bought = {h["SKU_ID"] for h in self.s.history(rid)}
        for key, skus in CROSS_SELL_MAP.items():
            if _norm(key) == opp:
                if key.startswith("parachute 200 ml") and "P002" not in bought:
                    return None
                if key.startswith("saffola gold"):  # replenishment: prefer the pack they already buy
                    skus = sorted(skus, key=lambda s: s not in bought)
                    pool = skus
                else:  # cross-sell / trade-up: something they do NOT already buy
                    pool = [s for s in skus if s not in bought]
                for sku in pool:
                    if self.s.stock(rid, sku) > 0:
                        p = self.s.product(sku)
                        return {"sku_id": sku, "product": f'{p["Product_Name"]} {p["Pack_Size"]}',
                                "opportunity": r["Cross_Sell_Opportunity"],
                                "unit_price_inr": float(p["Distributor_Billing_Price_INR"]),
                                "available_stock": self.s.stock(rid, sku)}
        return None

    # Brief -----------------------------------------------------------------
    RESUME_OUTCOMES = {"TECHNICAL_FAILURE_CALLBACK", "ABANDONED_WITH_CART", "NO_RESPONSE_CALLBACK",
                       "MAX_CALL_LENGTH_CALLBACK"}

    def last_call(self, rid: str, within_days: int = 3) -> dict | None:
        """The retailer's latest call if it ended before finishing (connection/model failure, or hung up with an
        unconfirmed cart) in the last few days, so the next call can pick up where it stopped. Gated: told to the
        agent only after identity is verified."""
        path = self.s.out_dir / "call_log.jsonl"
        if not path.exists():
            return None
        last = None
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("retailer_id") == rid:
                last = rec
        if not last or (last.get("outcome") not in self.RESUME_OUTCOMES and not last.get("open_cart")):
            return None
        try:
            ended = datetime.fromisoformat(str(last.get("ended_at")))
        except ValueError:
            return None
        if (datetime.now() - ended).days >= within_days:
            return None
        return {"call_id": last["call_id"], "ended_at": last["ended_at"], "outcome": last["outcome"],
                "open_cart": [{k: l.get(k) for k in ("sku_id", "product", "qty")} for l in last.get("open_cart") or []]}

    def build_brief(self, rid: str) -> dict:
        """Pre-call brief. 'public' is safe to say before identity is verified; 'gated' is released to
        the agent only by verify_retailer_identity(True) (CS15)."""
        r = self.s.retailer(rid)
        if not r:
            raise KeyError(f"Unknown retailer {rid}")
        lang = r.get("Pref_Language") or r["Preferred_Language"]
        return {
            "retailer_id": rid,
            "public": {
                "retailer_name": r["Retailer_Name"], "city": r["City"], "language": lang,
                "language_tier": 2 if lang in TIER2_LANGUAGES else 1,
                "brands_to_mention": [b.strip() for b in str(r.get("Preferred_Brands") or "").split(",") if b.strip()][:2],
                "do_not_call": str(r.get("Do_Not_Call_Flag")).lower() == "yes",
                "calling_window": r.get("Preferred_Calling_Window"),
            },
            "gated": {
                "outlet_type": r["Outlet_Type"], "segment": r["Retailer_Segment"],
                "distributor_id": r["Distributor_ID"],
                "typical_order_value_inr": r.get("Typical_Order_Value_INR"),
                "purchase_frequency_days": r.get("Purchase_Frequency_Days"),
                "recommendations": self.recommendations(rid),
                "previous_call": self.last_call(rid),
            },
            "escalation_rules": ESCALATION_RULES,
        }


# Said (text) or shown when the model or the connection fails beyond retries (CallSession.technical_failure).
SAFE_LINES = {
    "English": "Sorry, we have a technical problem on our side. We will call you back shortly. Thank you.",
    "Hindi": "Maaf kijiye, hamari taraf technical problem aa gayi hai. Hum aapko thodi der mein dobara call karenge. "
             "Dhanyavaad.",
    "Telugu": "Kshaminchandi andi, maa vaipu technical samasya vachindi. Konchem sepatlo malli call chestamu. "
              "Dhanyavaadalu.",
    "Tamil": "Mannikkavum, engal pakkam technical prachanai. Konjam neram kazhithu thirumbi azhaikkirom. Nandri.",
    "Kannada": "Kshamisi, nammalli technical samasye aagide. Swalpa hottinalli matte call maadteevi. Dhanyavaadagalu.",
    "Marathi": "Maaf kara, aamchya baajune technical adchan aali aahe. Aamhi thodya velaat parat call karu. Dhanyavaad.",
    "Gujarati": "Maaf karjo, amari baju technical takleef aavi chhe. Ame thodi vaar ma pacho call karishu. Aabhar.",
    "Bengali": "Dukkhito, amader dike ekta technical somossa hoyeche. Amra kichukkhoner moddhe abar phone korbo. "
               "Dhonnobad.",
    "Malayalam": "Kshamikkanam, njangalude bhagathu technical prashnam undu. Kurachu kazhinju thirichu vilikkam. "
                 "Nanni.",
}

ESCALATION_RULES = [
    "Complaint about a previous order (wrong qty, damage, late) -> log COMPLAINT for a person to verify; acknowledge; "
    "no callback promised; no pushing (CS06)",
    "Discount / scheme beyond billing price -> do not promise; log DISCOUNT_REQUEST for the sales rep (CS08)",
    "Retailer asks for a person -> log HUMAN_ESCALATION and offer a callback; never obstruct (CS10)",
    "Same item/quantity still unclear after asking twice -> log UNCLEAR_INPUT each time; the 2nd escalates (CS18)",
    "Tier-2 language and the retailer declines Hindi/English -> log LANGUAGE_MISMATCH, offer callback",
]


# ═════════════════════════════════════════════════════════════════════════════
# LAYER 3 — Call session + 8 guardrail tools
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class CallSession:
    store: DataStore
    retailer_id: str
    language: str | None = None
    call_id: str = field(default_factory=lambda: "CALL-" + uuid.uuid4().hex[:8].upper())
    verified: bool | None = None
    cart: dict[str, int] = field(default_factory=dict)
    cart_version: int = 0
    cart_changed_at: int = 0  # len(agent_texts) at the latest cart change: a spoken read-back must come after it
    summary_version: int = -1
    unclear_count: int = 0
    cross_sell_offered: bool = False
    ended: bool = False
    outcome: str | None = None
    order_id: str | None = None
    placed_order: dict | None = None
    cancelled_orders: list = field(default_factory=list)  # orders placed then cancelled in this call
    amending: bool = False  # the retailer is changing a placed order; changes are saved only on re-confirmation
    end_reason: str | None = None  # set by end_call
    language_nudges: int = 0  # times the runtime told her to drop Hindi words
    readback_turn: int = -1   # retailer turn during which the latest cart was read back; the yes must come after it
    outcome_turn: int = -1    # retailer turn during which the current outcome was reached
    question_turn: int = -1   # retailer turn after which Priya last ended on a question
    user_turns: int = 0                 # incremented by the agent runtime each time the retailer speaks
    user_texts: list = field(default_factory=list)  # (turn number, what the retailer said)
    agent_texts: list = field(default_factory=list)  # (retailer turn number it followed, what the agent said)
    language_switches: list = field(default_factory=list)
    claim_corrections: list = field(default_factory=list)  # times the agent claimed something the tools say is false
    held_back: list = field(default_factory=list)  # extra replies after her question, never played to the retailer
    reply_timing: list = field(default_factory=list)  # voice: how long each reply was held before playing (ms)
    unclear_qty_streak: int = 0      # vague / "x or y" quantity blocks in a row (reset by a successful add)
    unclear_qty_blocks: int = 0      # total such blocks in the call
    qty_block_counts: dict = field(default_factory=dict)  # (sku, qty) -> times update_cart was refused for it
    technical_failure_reason: str | None = None  # set when Gemini / the connection failed and a callback was booked
    runtime_end_kind: str | None = None  # NO_RESPONSE / MAX_CALL_LENGTH: the runtime ended the call itself
    line_events: list = field(default_factory=list)  # voice: silence nudges, wrap-up note, hard stop (with call time)
    auto_escalations: list = field(default_factory=list)   # logged by close() because the agent did not
    pending_cancel: dict | None = None  # set by the first cancel_order call; the reason must come after it
    completed_cancel: dict | None = None  # the cancellation done in this call (for the feedback follow-up)
    callbacks_booked: list = field(default_factory=list)  # every callback of this call (retailer-chosen or system)
    _logged: bool = False
    events: list[dict] = field(default_factory=list)
    allow_dnc: bool = False  # tests only

    def __post_init__(self):
        self.engine = DecisionEngine(self.store)
        self.brief = self.engine.build_brief(self.retailer_id)
        if self.brief["public"]["do_not_call"] and not self.allow_dnc:
            raise PermissionError(f"{self.retailer_id} is on the do-not-call list; the call must not be placed.")
        self.language = self.language or self.brief["public"]["language"]
        self._cross_sell = self.engine.cross_sell(self.retailer_id)
        self.started_at = datetime.now().isoformat(timespec="seconds")

    # ── dispatcher used by the voice / text agent ───────────────────────────
    def call_tool(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        fn = getattr(self, name, None)
        if name not in TOOL_NAMES or fn is None:
            res = {"ok": False, "error": "unknown_tool", "message": f"No tool named {name}"}
        elif self.ended and name not in {"get_cart_summary"}:
            res = {"ok": False, "error": "call_ended", "message": "This call is already closed."}
        else:
            before = self.outcome
            try:
                res = fn(**args)
            except TypeError as e:
                res = {"ok": False, "error": "bad_arguments", "message": str(e)}
            if self.outcome and self.outcome != before and name != "end_call":
                self.outcome_turn = self.user_turns
        if not res.get("ok"):
            # Spell it out: models tend to narrate the intended outcome even when the tool refused.
            res["NOT_DONE"] = NOT_DONE_NOTES.get(name, NOT_DONE_NOTES["_default"])
        self.events.append({"t": datetime.now().isoformat(timespec="seconds"), "turn": self.user_turns, "tool": name,
                            "args": args, "result": res})
        return res

    def check_agent_claims(self, text: str) -> str | None:
        """Runtime guard (not an LLM tool): if the agent just told the retailer the order is confirmed/placed or
        cancelled while the tools say otherwise, return a correction note to send to the model at once."""
        claims = agent_claims(text)
        note = None
        if self.amending and ("confirmed" in claims or claims_update(text)):
            note = ("[System check: the CHANGE to the order is NOT saved yet. You just said it is confirmed. Correct "
                    "yourself in the retailer's language: read back the updated order and ask for their yes.]")
        elif "confirmed" in claims and not (self.order_id and self.outcome == "ORDER_PLACED"):
            if self.cancelled_orders and not self.order_id and self.outcome in CANCELLED_OUTCOMES:
                note = ("[System check: the order was CANCELLED, but you just said it is confirmed. Correct yourself "
                        "now in the retailer's language: the order is cancelled.]")
            else:
                note = ("[System check: the order is NOT placed. confirm_and_submit_order has not succeeded, but you "
                        "just told the retailer it is confirmed. Correct yourself now, in the retailer's language: "
                        "apologise, say the order is not placed yet, call get_cart_summary, read every line and the "
                        "total, and ask for a clear yes. Only after that yes call confirm_and_submit_order.]")
        elif "cancelled" in claims and self.outcome not in CANCELLED_OUTCOMES:
            note = ("[System check: nothing has been cancelled, but you just told the retailer it is cancelled. If they "
                    "want to cancel, call cancel_order now (after asking why, if you have not). Otherwise correct "
                    "yourself in the retailer's language.]")
        if note is None and claims_added(text) and self._cart_attempts_all_failed():
            note = ("[System check: nothing was added in this turn (update_cart was refused), but you just said it was "
                    "added. Correct yourself now in the retailer's language: say it is not added yet, say back the "
                    "quantity you think they meant and ask if it is right.]")
        if note:
            self.claim_corrections.append({"turn": self.user_turns, "agent_text": text.strip()[:300],
                                           "claims": sorted(claims), "order_id": self.order_id,
                                           "outcome": self.outcome,
                                           "at": datetime.now().isoformat(timespec="seconds")})
        return note

    def _cart_attempts_all_failed(self) -> bool:
        """update_cart was tried since the retailer last spoke and never succeeded."""
        tries = [e for e in self.events if e["tool"] == "update_cart" and e.get("turn") == self.user_turns]
        return bool(tries) and not any(e["result"].get("ok") for e in tries)

    def note_user_turn(self, text: str = "") -> None:
        """Called by the runtime (voice/text) whenever the retailer starts a new utterance."""
        self.user_turns += 1
        self.user_texts.append((self.user_turns, text))

    def note_agent_text(self, text: str) -> None:
        if text.strip():
            self.agent_texts.append((self.user_turns, text.strip()))
            if ends_with_question(text):
                self.question_turn = self.user_turns

    def retailer_spoke_since(self, turn: int) -> bool:
        return self.user_turns > turn and bool(self._retailer_words_since(turn))

    def observe_language(self, text: str) -> str | None:
        """Update the call language from what the retailer said. Returns the new language if it changed."""
        lang = detect_script_language(text, self.brief["public"]["language"])
        if lang and lang != self.language:
            self.language_switches.append({"turn": self.user_turns, "from": self.language, "to": lang,
                                           "at": datetime.now().isoformat(timespec="seconds")})
            self.language = lang
            return lang
        return None

    def add_user_text(self, chunk: str) -> None:
        """Voice transcripts arrive in pieces: extend the current retailer turn."""
        if not self.user_texts:
            self.note_user_turn()
        n, t = self.user_texts[-1]
        self.user_texts[-1] = (n, t + chunk)

    def _need_verified(self) -> dict | None:
        if self.verified is not True:
            return {"ok": False, "error": "identity_not_verified",
                    "message": "Confirm you are speaking to the named retailer before discussing orders or history."}
        return None

    def _line(self, sku: str, qty: int) -> dict:
        p = self.store.product(sku)
        price = float(p["Distributor_Billing_Price_INR"])
        return {"sku_id": sku, "product": f'{p["Product_Name"]} {p["Pack_Size"]}',
                "qty": qty, "selling_unit": p["Selling_Unit"], "unit_price_inr": price,
                "line_value_inr": round(price * qty, 2)}

    def _alternatives(self, sku: str, limit: int = 2) -> list[dict]:
        """In-stock alternatives: same brand+product other pack first, then same category."""
        p = self.store.product(sku)
        cands = self.store.all("SELECT * FROM Product_Master WHERE SKU_ID != ? AND Category = ?", sku, p["Category"])
        cands.sort(key=lambda c: (c["Product_Name"] != p["Product_Name"], c["Brand"] != p["Brand"]))
        out = []
        for c in cands:
            st = self.store.stock(self.retailer_id, c["SKU_ID"])
            if st > 0:
                out.append({"sku_id": c["SKU_ID"], "product": f'{c["Product_Name"]} {c["Pack_Size"]}',
                            "available_stock": st, "unit_price_inr": float(c["Distributor_Billing_Price_INR"])})
            if len(out) >= limit:
                break
        return out

    # ── Tool 1 ──────────────────────────────────────────────────────────────
    def identity_confirmed(self) -> bool:
        """The retailer's own words say yes / it's me / the shop name. Seen live (CALL-7D3C044D): 'Pesuren' ('I'll
        talk') was taken as identity confirmation; 'Hello?', 'ji' or 'okay' are not confirmation either."""
        words = " ".join(t for _, t in self.user_texts if t.strip()).lower()
        if not words:
            return False
        toks = set(_qty_tokens(words))
        if toks & _ID_YES:
            return True
        if toks & _NO:  # "owner nahi hai", "illa": no yes, so the shop name or "owner" alone does not count
            return False
        if any(p in words for p in _ID_PHRASES):
            return True
        name = self.brief["public"]["retailer_name"].lower()
        own = {w for w in _qty_tokens(name) if len(w) >= 3 and w not in _GENERIC_SHOP_WORDS}
        return bool(own & toks)

    def verify_retailer_identity(self, is_verified: bool) -> dict:
        """CS15 privacy gate. A 'yes' only counts when the retailer's own words confirm it (identity_confirmed)."""
        if is_verified and not self.identity_confirmed():
            shop = self.brief["public"]["retailer_name"]
            return {"ok": False, "error": "identity_not_confirmed",
                    "retailer_said": self._retailer_words_since(0)[:200],
                    "message": f"The person has not confirmed this is {shop}. Ask only that, naturally, in their "
                               f"language (meaning: 'Is this {shop}?'), then stop and wait for a yes or the shop "
                               "name. Do not mention orders, products or the two minutes yet."}
        if not is_verified:
            self.verified = False
            self._finish("WRONG_PERSON")
            return {"ok": True, "verified": False,
                    "instruction": "Apologise for the trouble and end the call politely. Do NOT mention any "
                                   "purchase history, orders or business details."}
        self.verified = True
        g = self.brief["gated"]
        prev = {"previous_call": g["previous_call"]} if g.get("previous_call") else {}
        return {"ok": True, "verified": True, "recommendations": g["recommendations"], **prev,
                "typical_order_value_inr": g["typical_order_value_inr"],
                "instruction": "Ask permission for 2 minutes, then discuss replenishment using these lines. "
                               "Quote last quantities from the data, never invent them."}

    # ── Tool 2 ──────────────────────────────────────────────────────────────
    def search_sku_and_stock(self, query: str) -> dict:
        """Fuzzy SKU search + live stock at the mapped distributor (CS01, CS03, CS12)."""
        q = _norm(query)
        toks = [SYNONYMS.get(t, t) for t in q.split()]
        qn = " ".join(toks)
        # explicit size e.g. '500 ml', '1 litre', '5l', '200ml'
        size = None
        m = re.search(r"(\d+(?:\.\d+)?)\s*(ml|l|lt|ltr|ltrs|litre|litres|liter|liters|g|gm|gms|gram|grams|kg|kgs)\b", qn)
        if m:
            size = _pack_volume(f"{m.group(1)} {m.group(2)}")
        products = self.store.products()
        scored = []
        for p in products:
            name = _norm(f'{p["Brand"]} {p["Product_Name"]} {p["Category"]}')
            name_words = set(name.split())
            hits = sum(1 for t in toks if t in name_words or (len(t) > 3 and t in name))
            fuzzy = max((SequenceMatcher(None, t, w).ratio() for t in toks for w in name_words if len(t) > 3),
                        default=0)
            score = hits + (0.8 if fuzzy > 0.82 and hits == 0 else 0)
            if score > 0:
                scored.append((score, p))
        if not scored:
            return {"ok": True, "candidates": [], "needs_clarification": True,
                    "message": "No matching Marico product. Ask the retailer to name the brand and pack size."}
        best = max(s for s, _ in scored)
        cands = [p for s, p in scored if s >= best - 0.01]
        bought = {h["SKU_ID"] for h in self.store.history(self.retailer_id)} if self.verified else set()
        volume_note = None
        if size:
            exact = [p for p in cands if _pack_volume(p["Pack_Size"]) == size]
            if exact:
                cands = exact
            elif size[1] == "ml":  # e.g. '10 litre Saffola Gold': a total volume, not a pack size
                div = [p for p in cands if (v := _pack_volume(p["Pack_Size"])) and v[1] == "ml"
                       and size[0] % v[0] == 0]
                if div:
                    in_hist = [p for p in div if p["SKU_ID"] in bought]
                    if len(in_hist) == 1:
                        cands = in_hist
                    elif not in_hist:  # README rule: Saffola Gold litres are 1-litre packs
                        cands = [min(div, key=lambda p: _pack_volume(p["Pack_Size"])[0])]
                    else:
                        cands = div
                    volume_note = {"total_ml": size[0], "options": [
                        {"sku_id": p["SKU_ID"], "pack": p["Pack_Size"],
                         "qty": int(size[0] // _pack_volume(p["Pack_Size"])[0])} for p in cands]}
        elif not size:  # bare number like 'Nihar 500' -> match pack-size number
            nums = {float(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\b", qn)}
            numbered = [p for p in cands if (v := re.match(r"([\d.]+)", str(p["Pack_Size"]))) and float(v.group(1)) in nums]
            if numbered:
                cands = numbered
        # order for a voice prompt: what they usually buy, then by size adjective, then catalogue order
        want_big = any(t in {"big", "bada", "badi", "large"} for t in toks)
        want_small = any(t in {"small", "chhota", "chhoti", "chota", "choti"} for t in toks)
        def _key(p):
            v = (_pack_volume(p["Pack_Size"]) or (0, ""))[0]
            return (-v if want_big else v if want_small else 0, p["SKU_ID"] not in bought, p["SKU_ID"])
        cands = sorted(cands, key=_key)
        more = max(0, len(cands) - 4)
        cands = cands[:4]
        out = []
        for p in cands:
            st = self.store.stock(self.retailer_id, p["SKU_ID"])
            out.append({"sku_id": p["SKU_ID"], "product": f'{p["Product_Name"]} {p["Pack_Size"]}',
                        "brand": p["Brand"], "pack_size": p["Pack_Size"], "selling_unit": p["Selling_Unit"],
                        "unit_price_inr": float(p["Distributor_Billing_Price_INR"]), "available_stock": st,
                        "in_stock": st > 0, "retailer_usually_buys": p["SKU_ID"] in bought})
        res = {"ok": True, "candidates": out, "needs_clarification": len(out) > 1}
        if more:
            res["more_matches"] = more
        if volume_note:
            res["volume_interpretation"] = volume_note
        if len(out) > 1:
            res["instruction"] = ("More than one pack matches. Ask which pack size/variant before adding. "
                                  "You may mention the one they usually buy.")
        elif out and not out[0]["in_stock"]:
            res["instruction"] = "Out of stock at their distributor. Say so honestly; offer an in-stock alternative once, no pressure."
            res["alternatives"] = self._alternatives(out[0]["sku_id"])
        return res

    # ── Tool 3 ──────────────────────────────────────────────────────────────
    def update_cart(self, sku_id: str, qty: int | float | str = 0, unit: str = "piece",
                    action: str = "add") -> dict:
        """add / update / remove. Unit gate (CS07), stock cap (CS03/CS13), quantity change (CS04)."""
        if (e := self._need_verified()):
            return e
        sku_id = str(sku_id).strip().upper()
        p = self.store.product(sku_id)
        if not p:
            return {"ok": False, "error": "unknown_sku", "message": "Use search_sku_and_stock to find the right SKU first."}
        action = str(action).lower()
        if action == "remove":
            if sku_id in self.cart:
                del self.cart[sku_id]
                self.cart_version += 1
                self.cart_changed_at = len(self.agent_texts)
                self._mark_amending()
            return {"ok": True, "cart": self._cart_lines(), **self._amend_note()}
        if action not in {"add", "update"}:
            return {"ok": False, "error": "bad_action", "message": "action must be add, update or remove"}

        # ---- unit gate ----
        u = _norm(unit)
        try:
            n = float(qty)
        except (TypeError, ValueError):
            return {"ok": False, "error": "unclear_quantity",
                    "message": "Quantity is not a number. Ask for an exact number of units; do not infer (CS11)."}
        if u in UNDEFINED_CONTAINER_WORDS or any(w in UNDEFINED_CONTAINER_WORDS for w in u.split()):
            return {"ok": False, "error": "unit_mismatch",
                    "message": f"'{unit}' has no documented conversion for {p['Product_Name']} {p['Pack_Size']}. "
                               f"Ask how many {p['Selling_Unit']}s they mean. Do not guess (CS07)."}
        if u in DOZEN_WORDS:
            n *= 12
        elif u in LITRE_WORDS:
            vol = _pack_volume(p["Pack_Size"])
            if not vol or vol[1] != "ml" or (n * 1000) % vol[0]:
                return {"ok": False, "error": "unit_mismatch",
                        "message": f"{qty} litres does not convert cleanly to {p['Pack_Size']} packs. Ask for a number of packs."}
            n = n * 1000 / vol[0]
        elif u not in UNIT_WORDS and u != _norm(p["Selling_Unit"]):
            return {"ok": False, "error": "unit_mismatch",
                    "message": f"Unit '{unit}' not recognised for this SKU. Ask for a number of {p['Selling_Unit']}s."}
        if n != int(n) or n <= 0:
            return {"ok": False, "error": "bad_quantity", "message": "Quantity must be a whole number of units above zero."}
        n = int(n)

        # ---- quantity must come from the retailer (CS11 / CS18) ----
        if (blocked := self._quantity_gate(qty, n, p)):
            return blocked

        if action == "add" and sku_id in self.cart:
            return {"ok": False, "error": "already_in_cart", "current_qty": self.cart[sku_id],
                    "message": "This SKU is already in the cart. If the retailer is changing the quantity, call "
                               "update with the NEW TOTAL (not the difference). Confirm with them if unsure."}
        moq = int(p["MOQ_Units"] or 1)
        if n < moq:
            return {"ok": False, "error": "below_moq", "moq": moq, "message": f"Minimum order is {moq} units."}

        # ---- stock cap (mapped distributor; units this call's placed order already holds count as available) ----
        stock = self.store.stock(self.retailer_id, sku_id) + self._reserved(sku_id)
        if stock <= 0:
            return {"ok": False, "error": "out_of_stock", "available_stock": 0,
                    "alternatives": self._alternatives(sku_id),
                    "message": "Out of stock at the retailer's distributor. Do not add. Offer an alternative once, no pressure (CS03)."}
        if n > stock:
            return {"ok": False, "error": "exceeds_stock", "requested": n, "available_stock": stock,
                    "alternatives": self._alternatives(sku_id),
                    "message": f"Only {stock} available. Ask whether to take {stock} now (and log the remaining "
                               f"{n - stock} as a follow-up via schedule_callback) or choose an alternative (CS13)."}

        self.cart[sku_id] = n
        self.unclear_qty_streak = 0
        self.cart_version += 1
        self.cart_changed_at = len(self.agent_texts)
        self._mark_amending()
        res = {"ok": True, "line": self._line(sku_id, n), "cart": self._cart_lines(), **self._amend_note()}
        # Cross-sell is revealed only once the core order has started, and only once.
        if (not self.cross_sell_offered and self._cross_sell and self._cross_sell["sku_id"] not in self.cart):
            self.cross_sell_offered = True
            res["cross_sell_hint"] = {**self._cross_sell, "instruction":
                                      "After the retailer finishes their core items, make ONE short, contextual "
                                      "suggestion. Accept a no immediately."}
        return res

    def _reserved(self, sku_id: str) -> int:
        """Units of this SKU already taken out of stock by this call's placed (active) order."""
        if not (self.order_id and self.placed_order):
            return 0
        return sum(int(l["qty"]) for l in self.placed_order["lines"] if l["sku_id"] == sku_id)

    def _placed_qty(self) -> dict[str, int]:
        return {l["sku_id"]: int(l["qty"]) for l in (self.placed_order or {}).get("lines", [])}

    def _mark_amending(self) -> None:
        if self.order_id:
            self.amending = dict(self.cart) != self._placed_qty()

    def _amend_note(self) -> dict:
        if not self.order_id:
            return {}
        if not self.amending:
            return {"order_status": "PLACED_ACTIVE", "note": "The cart matches the placed order again; nothing to save."}
        self.summary_version = self.cart_version  # this reply carries the full updated order: it IS the read-back
        self.readback_turn = self.user_turns
        c = self._cart_lines()
        return {"order_status": "PLACED_CHANGE_NOT_SAVED", "updated_order_total_inr": c["total_value_inr"],
                "instruction": f"NOT SAVED YET. This changes placed order {self.order_id}. Read back the full updated "
                               "order from 'cart' (every line and the new total) and ask for a yes. As soon as they "
                               "say yes, call confirm_and_submit_order: only that saves the change. Never say the "
                               "order is updated before it returns ok. Until then the original order stands."}

    def _spoken_readback_turn(self) -> int | None:
        """Turn of Priya's latest line, spoken after the latest cart change, that says the cart total and asks
        (a question). None if she has not read the current cart back aloud."""
        total = self._cart_lines()["total_value_inr"]
        if not self.cart or total <= 0:
            return None
        for turn, text in reversed(self.agent_texts[self.cart_changed_at:]):
            said = {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)} | spoken_numbers(text)
            if round(total, 2) in {round(v, 2) for v in said} and "?" in text:
                return turn
        return None

    def awaiting_confirmation(self) -> bool:
        """The latest cart (new order or a change to a placed one) has been read back and only needs a yes."""
        return bool(self.cart) and self.summary_version == self.cart_version and (self.amending or not self.order_id)

    def _cart_lines(self) -> dict:
        lines = [self._line(s, q) for s, q in self.cart.items()]
        return {"lines": lines, "total_value_inr": round(sum(l["line_value_inr"] for l in lines), 2)}

    # ── Tool 4 ──────────────────────────────────────────────────────────────
    def get_cart_summary(self) -> dict:
        """Mandatory read-back. Marks the current cart version as read back (confirm gate, CS17)."""
        c = self._cart_lines()
        if not c["lines"]:
            return {"ok": True, **c, "message": "Cart is empty."}
        self.summary_version = self.cart_version
        self.readback_turn = self.user_turns
        return {"ok": True, **c, "instruction": "Read back EVERY line (product, pack size, quantity) and the total, "
                                                "then ask for an explicit yes. If they correct anything, update the "
                                                "cart and read back again."}

    # ── Tool 5 ──────────────────────────────────────────────────────────────
    def confirm_and_submit_order(self, retailer_said_yes: bool = True) -> dict:
        """Hard confirm gate: verified, non-empty, latest cart read back, explicit yes, stock re-checked."""
        if (e := self._need_verified()):
            return e
        if self.order_id and not self.amending:
            return {"ok": False, "error": "order_already_placed", "order_id": self.order_id,
                    "message": "This order is already placed. Do not place it twice. If the retailer wants a change, "
                               "update only the lines they mention (update_cart), then read back and confirm again."}
        if not self.cart:
            return {"ok": False, "error": "empty_cart",
                    "message": "Nothing to confirm." + (" If they want nothing at all, that is cancel_order."
                                                        if self.order_id else "")}
        if self.summary_version != self.cart_version and (turn := self._spoken_readback_turn()) is not None:
            # Seen live (CALL-77235983): she read the order back from update_cart's reply, the retailer said yes,
            # confirm was refused, she called get_cart_summary and read the whole order back a second time. A
            # read-back she actually spoke after the latest change, with the cart total in it, counts.
            self.summary_version, self.readback_turn = self.cart_version, turn
        if self.summary_version != self.cart_version:
            return {"ok": False, "error": "readback_required",
                    "message": "The cart changed after the last read-back (or was never read back). Call "
                               "get_cart_summary, read it back in full, and get an explicit yes."}
        if not retailer_said_yes:
            return {"ok": False, "error": "no_explicit_confirmation",
                    "message": "Do not place the order without a clear yes from the retailer."}
        # The yes must be the RETAILER's, spoken after the read-back. Seen live: the model read back, then voiced
        # "yes, confirm it" itself and placed the order with the retailer silent.
        answer = self._retailer_words_since(self.readback_turn)
        if not self.retailer_spoke_since(self.readback_turn):
            return {"ok": False, "error": "retailer_has_not_answered",
                    "message": "The retailer has not said anything since you read the order back. Ask once whether "
                               "to confirm, then STOP and wait silently for their answer. Never answer for them."}
        toks = _qty_tokens(answer)
        if any(t in _NO for t in toks) and not any(t in _YES for t in toks):
            return {"ok": False, "error": "retailer_did_not_say_yes", "retailer_said": answer[:200],
                    "message": "What the retailer said after the read-back is not a yes. Ask what they want to "
                               "change, update the cart, read back again and wait for a clear yes."}
        for sku, q in self.cart.items():  # stock may have moved since the line was added
            st = self.store.stock(self.retailer_id, sku) + self._reserved(sku)
            if q > st:
                return {"ok": False, "error": "stock_changed", "sku_id": sku, "available_stock": st,
                        "message": "Stock changed since this line was added. Tell the retailer and revise."}
        self._cancel_closed_by_confirm()
        if self.order_id:  # amendment of the order placed earlier in this call
            return self._save_amendment()
        r = self.store.retailer(self.retailer_id)
        c = self._cart_lines()
        self.order_id = "ORD-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper()
        order = {
            "order_id": self.order_id, "call_id": self.call_id,
            "retailer_id": self.retailer_id, "retailer_name": r["Retailer_Name"],
            "distributor_id": r["Distributor_ID"],
            "lines": [{k: l[k] for k in ("sku_id", "product", "qty", "selling_unit", "unit_price_inr", "line_value_inr")}
                      for l in c["lines"]],
            "total_value_inr": c["total_value_inr"], "price_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": "CONFIRMED", "language": self.language,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        for sku, q in self.cart.items():
            self.store.decrement_stock(self.retailer_id, sku, q)
        path = self.store.write_json("orders", self.order_id, order)
        self.placed_order = order
        self.outcome = "ORDER_PLACED"  # call stays open: the retailer can still cancel before hanging up
        return {"ok": True, "order_id": self.order_id, "total_value_inr": c["total_value_inr"],
                "file": str(path), "instruction": "Say in one short line that the order is placed, then ask if they "
                                                  "need anything else. No goodbye yet: end_call only after they "
                                                  "answer."}

    def _cancel_closed_by_confirm(self) -> None:
        """The retailer confirmed after asking to cancel: they chose the order, so the cancel request is closed and
        the order can never be cancelled at hang-up. Seen live (CALL-B93D3BA3): cancel opened, quantity fixed,
        order confirmed, and close() then cancelled the confirmed Rs 3,700 order."""
        if self.pending_cancel:
            self.store.append_jsonl("cancellations", {**self._cancel_base("WITHDRAWN", "", ""),
                                                      "stage": "WITHDRAWN_BY_CONFIRM"})
            self.pending_cancel = None

    def _save_amendment(self) -> dict:
        """Re-confirmation of a changed placed order: same order_id, stock moved by the difference only."""
        old = self._placed_qty()
        c = self._cart_lines()
        for sku in set(old) | set(self.cart):
            delta = self.cart.get(sku, 0) - old.get(sku, 0)
            if delta:
                self.store.decrement_stock(self.retailer_id, sku, delta)
        now = datetime.now().isoformat(timespec="seconds")
        prev = self.placed_order
        order = {**prev,
                 "lines": [{k: l[k] for k in ("sku_id", "product", "qty", "selling_unit", "unit_price_inr",
                                              "line_value_inr")} for l in c["lines"]],
                 "total_value_inr": c["total_value_inr"], "confirmation_status": "CONFIRMED",
                 "revision": int(prev.get("revision", 1)) + 1, "amended_at": now,
                 "previous_revisions": prev.get("previous_revisions", []) + [
                     {"revision": int(prev.get("revision", 1)), "lines": prev["lines"],
                      "total_value_inr": prev["total_value_inr"]}]}
        path = self.store.write_json("orders", self.order_id, order)
        self.placed_order, self.amending = order, False
        self.outcome = "ORDER_PLACED"
        return {"ok": True, "order_id": self.order_id, "status": "order_updated", "revision": order["revision"],
                "total_value_inr": c["total_value_inr"], "file": str(path),
                "instruction": "Tell them the order is updated, then ask if there is anything else."}

    # ── Tool 10 ─────────────────────────────────────────────────────────────
    def end_call(self, reason: str = "") -> dict:
        """The retailer agreed to end the call (or said goodbye). The runtime hangs up after Priya's goodbye."""
        if self.pending_cancel:
            return {"ok": False, "error": "cancel_open",
                    "message": "A cancellation is half-done. Finish it (ask why, then cancel_order again) first."}
        if self.amending:
            return {"ok": False, "error": "change_not_saved",
                    "message": f"The retailer changed placed order {self.order_id} but the change is not confirmed. "
                               "Read it back and ask for a yes, or ask if they want to keep the original order."}
        if self.feedback_open():
            return {"ok": False, "error": "feedback_question_open",
                    "message": "You asked what Marico could do better and the retailer has not answered yet. Wait "
                               "for their answer before ending the call."}
        latest = self.user_texts[-1][1] if self.user_texts else ""
        if not says_goodbye(latest):
            if self.outcome and not self.retailer_spoke_since(self.outcome_turn):
                return {"ok": False, "error": "retailer_not_asked",
                        "message": "The retailer has not spoken since the outcome. Ask if they need anything else "
                                   "or whether you may end the call, then STOP and wait for their answer."}
            if self.question_turn >= 0 and not self.retailer_spoke_since(self.question_turn):
                return {"ok": False, "error": "question_unanswered",
                        "message": "You asked the retailer a question and they have not answered. Wait for them."}
        self.end_reason = reason or "retailer agreed to end"
        if not self.outcome:
            self.outcome = "NO_ORDER" if not self.cart else "ABANDONED_WITH_CART"
        self.ended = True
        return {"ok": True, "instruction": "Say one short, warm goodbye in their language now. Nothing else."}

    def feedback_open(self) -> bool:
        """Priya asked (or must ask) what Marico could do better after a cancel and the retailer has not answered."""
        return bool(self.completed_cancel and not self.completed_cancel["has_improvement"]
                    and not self._retailer_words_since(self.completed_cancel["turn"]))

    def reopen_if_question(self, said: str) -> str | None:
        """Runtime check after Priya's turn: if end_call ran but her last words were a question, the call is NOT
        over; reopen it and return a note telling her to wait for the answer."""
        import re
        if not (self.ended and self.end_reason) or self._logged:
            return None
        if not ends_with_question(said):
            return None
        self.ended, self.end_reason = False, None
        return ("[System check: you asked the retailer a question and tried to end the call in the same turn. The call "
                "is still on. Wait for their answer; end_call only after they have answered.]")

    # ── Tool 9 ──────────────────────────────────────────────────────────────
    def cancel_order(self, reason_category: str = "OTHER", details: str = "", improvement_suggestion: str = "",
                     retailer_changed_mind: bool = False) -> dict:
        """Cancellation is owned by the server, in two steps.
        1st call: registers the request. The order stays ACTIVE; the agent is told to ask why.
        2nd call (after the retailer has spoken again): completes it, or withdraws it if the retailer changed
        their mind. If the call ends with a request still open, close() completes it and flags it for a human,
        so an order the retailer asked to cancel never silently goes to the distributor."""
        if (e := self._need_verified()):
            return e
        if not self.order_id and not self.cart and not self.pending_cancel:
            # Seen live (CALL-DCCF8D4E): "stop it" was taken as a cancel with no order in the call, and Priya then
            # said "the order is cancelled". Nothing exists to cancel, so nothing is recorded.
            return {"ok": True, "status": "nothing_to_cancel", "order_status": self._order_status(),
                    "instruction": "There is no order or cart in this call, so nothing was cancelled: never say "
                                   "anything was cancelled. Ask briefly what they mean: end the call, or a problem "
                                   "with an earlier order (then log COMPLAINT)."}
        if retailer_changed_mind:
            if not self.pending_cancel:
                return {"ok": True, "status": "nothing_pending", "order_status": self._order_status()}
            self.store.append_jsonl("cancellations", {**self._cancel_base("WITHDRAWN", details, improvement_suggestion),
                                                      "stage": "WITHDRAWN_KEPT_ORDER"})
            self.pending_cancel = None
            return {"ok": True, "status": "cancel_withdrawn", "order_status": self._order_status(),
                    "instruction": "Great: the order stays as it is. Thank them and continue or close."}
        cat = str(reason_category).upper().strip()
        if cat not in CANCEL_REASONS:
            cat = "OTHER"
        if self.pending_cancel is None:
            self.pending_cancel = {"user_turn": self.user_turns, "at": datetime.now().isoformat(timespec="seconds")}
            return {"ok": True, "status": "cancel_requested_not_done", "order_status": self._order_status(),
                    "instruction": "The order is NOT cancelled yet and is still active. Reassure them briefly and ask ONE "
                                   "gentle question about why. Offer one fix if the reason is fixable. If they still "
                                   "want to cancel, ask what Marico could do better. After they answer, you MUST call "
                                   "cancel_order again to complete it (or with retailer_changed_mind=true if they keep "
                                   "the order). Do not say it is cancelled until cancel_order returns status cancelled."}
        if self.user_turns <= self.pending_cancel["user_turn"]:
            return {"ok": True, "status": "waiting_for_retailer_answer", "order_status": self._order_status(),
                    "instruction": "Still not cancelled. Ask why and wait for the retailer to answer, then call again."}
        if (paused := self._cancel_paused_for_offer()):
            return paused
        if improvement_suggestion.strip() and self.user_turns <= self.pending_cancel["user_turn"] + 1:
            # The retailer has spoken only once since asking to cancel (their reason), so they cannot have answered
            # "what could we do better" yet: a suggestion here was invented (seen live). Ask for it instead.
            improvement_suggestion = ""
        return self._complete_cancel(cat, details, improvement_suggestion)

    def _cancel_paused_for_offer(self) -> dict | None:
        """The retailer asked to cancel, Priya offered a sales rep / call back, and their yes was for THAT offer:
        nothing is cancelled. The cancel stays open (the order or cart is kept and flagged at hang-up) and only
        completes if the retailer then says they still want to cancel."""
        pc = self.pending_cancel
        if pc.get("offer_turn") is not None:
            if self.user_turns > pc["offer_turn"] and wants_to_cancel(self._retailer_words_since(pc["offer_turn"])):
                pc["offer_turn"] = None
                return None
        else:
            acc = self.rep_offer_accepted(after_turn=pc["user_turn"])
            if not acc or acc["turn"] <= pc["user_turn"]:
                return None
            pc["offer_turn"], pc["offer_kind"] = acc["turn"], acc["kind"]
            self._note_rep_accepted(acc)
        who = "a sales representative" if pc.get("offer_kind", "PERSON") == "PERSON" else "a call back"
        return {"ok": True, "status": "cancel_paused_offer_accepted", "order_status": self._order_status(),
                "instruction": f"The retailer said yes to {who} contacting them. That yes was NOT for cancelling: "
                               "nothing is cancelled and the order stays exactly as it is. Tell them in one short line "
                               "that the sales team will contact them, ask which time suits them and call "
                               "schedule_callback with the time they say (never promise a time you were not given). "
                               "Then ask if they need anything else. Only if they say again that they want to "
                               "cancel, call cancel_order again."}

    def _order_status(self) -> str:
        if self.order_id:
            return "PLACED_CHANGE_NOT_SAVED" if self.amending else "PLACED_ACTIVE"
        if self.cart:
            return "CART_OPEN"
        return "CANCELLED" if self.cancelled_orders else "NO_ORDER"

    def _retailer_words_since(self, turn: int) -> str:
        return " | ".join(t for n, t in self.user_texts if n > turn and t.strip())

    def _cancel_base(self, cat: str, details: str, improvement: str) -> dict:
        since = self.pending_cancel["user_turn"] if self.pending_cancel else self.user_turns
        return {"id": "CAN-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id,
                "retailer_id": self.retailer_id, "reason_category": cat, "details": details,
                "improvement_suggestion": improvement,
                "retailer_words_after_request": self._retailer_words_since(since),  # server-captured evidence
                "at": datetime.now().isoformat(timespec="seconds")}

    def _complete_cancel(self, cat: str, details: str, improvement: str, auto: bool = False) -> dict:
        now = datetime.now().isoformat(timespec="seconds")
        rec = self._cancel_base(cat, details, improvement)
        if auto:
            rec.update({"completed_by": "SYSTEM_AT_HANG_UP", "needs_human_follow_up": True})
        self.pending_cancel = None
        if self.order_id and self.placed_order:
            cancelled = {**self.placed_order, "confirmation_status": "CANCELLED", "cancelled_at": now,
                         "cancel_reason": cat, "cancel_details": details or rec["retailer_words_after_request"]}
            self.store.write_json("orders", self.order_id, cancelled)  # file first, then stock
            self.placed_order = cancelled
            for line in cancelled["lines"]:  # give the stock back to the distributor snapshot
                self.store.decrement_stock(self.retailer_id, line["sku_id"], -int(line["qty"]))
            rec.update({"stage": "AFTER_CONFIRMATION", "order_id": self.order_id,
                        "value_lost_inr": cancelled["total_value_inr"]})
            self.outcome = "ORDER_CANCELLED"
            # the retailer may want a different order instead: start again from an empty cart
            self.cancelled_orders.append(cancelled)
            self.order_id, self.placed_order = None, None
            self.amending = False
            self.cart.clear()
            self.cart_version += 1
            self.cart_changed_at = len(self.agent_texts)
        elif self.cart:
            rec.update({"stage": "BEFORE_CONFIRMATION", "value_lost_inr": self._cart_lines()["total_value_inr"],
                        "lines": [{"sku_id": s, "qty": q} for s, q in self.cart.items()]})
            self.cart.clear()
            self.cart_version += 1
            self.cart_changed_at = len(self.agent_texts)
            self.outcome = "CANCELLED_BEFORE_CONFIRM"
        else:
            rec["stage"] = "NO_ORDER_IN_CALL"
            if not self.outcome:
                self.outcome = "NO_ORDER"
        self.store.append_jsonl("cancellations", rec)
        self.completed_cancel = {"id": rec["id"], "turn": self.user_turns, "has_improvement": bool(improvement.strip())}
        msg = {"AFTER_CONFIRMATION": "The order is cancelled and will not go to the distributor. The cart is empty: "
                                     "if they want a different order instead, take it fresh and confirm it as usual.",
               "BEFORE_CONFIRMATION": "Nothing was ordered; the cart is cleared.",
               "NO_ORDER_IN_CALL": "There was no order in this call. If they mean an earlier order, treat it as a "
                                   "complaint (log COMPLAINT) and say it is noted for the team to check."}[rec["stage"]]
        if improvement.strip() or auto:
            instr = ("Now confirm in one line that it is cancelled and thank them for the feedback. If they want a "
                     "different order instead, take it now. If you promise a callback, call schedule_callback. Never "
                     "mention schemes. Otherwise close politely.")
        else:
            instr = ("Confirm in one line that it is cancelled, then ask exactly once, in the retailer's current "
                     "language, what Marico could do better next time, and STOP: wait for the answer (do not end the "
                     "call in this turn). Their answer is recorded automatically. If they want a "
                     "different order instead, take it now; otherwise thank them and close. If you promise a callback, call schedule_callback. Never mention schemes.")
        return {"ok": True, "status": "cancelled", **rec, "message": msg, "instruction": instr}

    # ── Tool 6 ──────────────────────────────────────────────────────────────
    def schedule_callback(self, preferred_time: str, reason: str = "") -> dict:
        """CS02 / CS09 / CS13 follow-up. Never creates an order. Goes to the sales team when the retailer wants a
        person (or the reason says so), otherwise to Priya's redial queue; due at the time they named."""
        lane = "HUMAN" if self._wants_person() or _HUMAN_WORDS.search(str(reason or "")) else "AI_REDIAL"
        trigger = "SALES_REP_REQUESTED" if lane == "HUMAN" else "RETAILER_ASKED"
        for c in self.callbacks_booked:  # a new time from the retailer replaces the one booked earlier in this call
            if c.get("lane") == lane:
                self.engine.follow_ups.set_status(c["callback_id"], "CANCELLED", "Priya", "replaced by a new time",
                                                  self.call_id)
        rec = {"callback_id": "CB-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id,
               "retailer_id": self.retailer_id, "preferred_time": preferred_time, "reason": reason,
               "trigger": trigger, "language": self.language, "booked_by": "agent",
               "open_cart": self._open_cart(), "order_id": self.order_id,
               "created_at": datetime.now().isoformat(timespec="seconds"),
               **self.engine.follow_ups.plan(self.retailer_id, lane, trigger, preferred_time)}
        self.store.append_jsonl("callbacks", rec)
        self.callbacks_booked.append(rec)
        if lane == "HUMAN":
            self.engine.follow_ups.notify({**rec, "id": rec["callback_id"]},
                                          f"Call back {self.retailer_id} ({preferred_time}): {reason}")
        if not self.outcome:
            self.outcome = "CALLBACK_SCHEDULED"
        return {"ok": True, **{k: rec[k] for k in ("callback_id", "call_id", "retailer_id", "preferred_time",
                                                    "reason", "language", "created_at")},
                "instruction": "Confirm the time back to the retailer. Do not push an order."}

    # ── Tool 7 ──────────────────────────────────────────────────────────────
    def set_do_not_call(self, reason: str = "") -> dict:
        """CS16. Immediate, and persisted."""
        self.store.set_dnc(self.retailer_id)
        self.store.append_jsonl("dnc_updates", {"retailer_id": self.retailer_id, "call_id": self.call_id,
                                                "reason": reason, "at": datetime.now().isoformat(timespec="seconds")})
        self.cart.clear()
        self._finish("DO_NOT_CALL")
        return {"ok": True, "instruction": "Apologise briefly, confirm they will not be called again, and end the call."}

    # ── Tool 8 ──────────────────────────────────────────────────────────────
    def log_escalation_or_insight(self, type: str, details: str = "") -> dict:
        """COMPLAINT | HUMAN_ESCALATION | DISCOUNT_REQUEST | MARKET_INSIGHT | UNCLEAR_INPUT | LANGUAGE_MISMATCH"""
        t = str(type).upper().strip()
        allowed = {"COMPLAINT", "HUMAN_ESCALATION", "DISCOUNT_REQUEST", "MARKET_INSIGHT",
                   "UNCLEAR_INPUT", "LANGUAGE_MISMATCH"}
        if t not in allowed:
            return {"ok": False, "error": "bad_type", "allowed": sorted(allowed)}
        rec = {"id": "ESC-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id,
               "retailer_id": self.retailer_id, "type": t, "details": details,
               # the retailer's own recent words, so the person checking it need not open the transcript
               "retailer_words": self._retailer_words_since(max(0, self.user_turns - 3)),
               "at": datetime.now().isoformat(timespec="seconds")}
        if t == "COMPLAINT":
            rec["needs_human_verification"] = True  # a person checks it; no callback is booked (guru, 2026-12-09)
        instr = {
            "COMPLAINT": "Acknowledge and apologise. Say you have noted it for the team to check. Do NOT promise a "
                         "call back, a visit or a time. Ask if they still want to order today; do not push.",
            "HUMAN_ESCALATION": "Agree, offer a callback time from a sales representative (schedule_callback). Do not obstruct.",
            "DISCOUNT_REQUEST": "Say you cannot offer extra discount; the sales representative will be informed. Prices stay at billing price.",
            "MARKET_INSIGHT": "Thank them for the information. Do not force an order.",
            "LANGUAGE_MISMATCH": "Offer a callback from someone who speaks their language.",
        }
        if t == "UNCLEAR_INPUT":
            self.unclear_count += 1
            if self.unclear_count >= 2:
                rec["auto_escalated"] = True
                instr["UNCLEAR_INPUT"] = ("Second failed clarification: apologise, do not add the item, and offer a "
                                          "callback from a sales representative (CS18).")
            else:
                instr["UNCLEAR_INPUT"] = "Ask once more, offering the likely options explicitly."
        log = "insights" if t == "MARKET_INSIGHT" else "escalations"
        self.store.append_jsonl(log, rec)
        if t in ("COMPLAINT", "DISCOUNT_REQUEST"):  # the sales team checks it; no call is promised to the retailer
            fu = self.engine.follow_ups
            fu.notify({"id": rec["id"], "owner": fu.owner_for(self.retailer_id, "HUMAN"), "retailer_id": self.retailer_id,
                       "due_at": (datetime.now() + timedelta(hours=CHECK_DUE_H)).isoformat(timespec="minutes")},
                      f"{t.replace('_', ' ').lower()} from {self.retailer_id}: {details or rec['retailer_words']}")
        return {"ok": True, **rec, "unclear_count": self.unclear_count, "instruction": instr[t]}

    # ── end of call ─────────────────────────────────────────────────────────
    def _finish(self, outcome: str) -> None:
        self.ended = True
        self.outcome = outcome

    # ── quantity evidence (runtime guard, not an LLM tool) ─────────────────────
    def _retailer_turn_texts(self) -> tuple[int, str, str]:
        """(current turn number, current retailer text, previous retailer text)."""
        if not self.user_texts:
            return 0, "", ""
        cur_n, cur = self.user_texts[-1]
        prev = self.user_texts[-2][1] if len(self.user_texts) > 1 else ""
        return cur_n, cur or "", prev or ""

    def _quantity_gate(self, qty_raw, n_units: int, product: dict) -> dict | None:
        """Block update_cart unless the retailer said this quantity (or clearly said yes to Priya proposing it).
        Skipped when the runtime records no retailer turns (unit tests that drive tools directly)."""
        cur_n, cur, prev = self._retailer_turn_texts()
        if not cur_n:
            return None
        try:
            wanted = {float(qty_raw), float(n_units)}
        except (TypeError, ValueError):
            wanted = {float(n_units)}
        unit_word = product.get("Selling_Unit") or "piece"
        amb = ambiguous_quantity(cur)
        if amb:
            return self._unclear_qty_block("ambiguous_quantity", f"The retailer gave two different numbers ({amb}). "
                                           "Do not pick one and do not add anything.")
        if garbled_speech(cur):
            return self._unclear_qty_block("unclear_speech", "Part of what the retailer said was not heard, so the "
                                           "number may be wrong. Do not add anything from this turn.")
        if wanted & spoken_numbers(cur):
            return None
        if vague_quantity(cur):
            return self._unclear_qty_block("vague_quantity", f"The retailer gave a vague quantity (\"{cur.strip()[:60]}\"). "
                                           f"Ask for the exact number of {unit_word}s. Do not guess, and do not use "
                                           "last time's or a suggested quantity.")
        proposed = " ".join(t for n, t in self.agent_texts if n == cur_n - 1)
        if clear_yes(cur) and wanted & spoken_numbers(proposed):
            return None  # Priya said this exact number and the retailer clearly said yes
        if prev and not ambiguous_quantity(prev) and not vague_quantity(prev) and not garbled_speech(prev) \
                and wanted & spoken_numbers(prev):
            return None  # number given in the previous turn (e.g. before a pack-size question)
        key = (product.get("SKU_ID") or product.get("Product_Name"), n_units)
        self.qty_block_counts[key] = tries = self.qty_block_counts.get(key, 0) + 1
        if tries >= 3:  # CALL-24701808: the same refusal 13 times and the same question over and over
            if not any(e["type"] == "UNCLEAR_INPUT" for e in self.auto_escalations):
                self._auto_escalate("UNCLEAR_INPUT", f"{tries} refusals for {n_units} x {product.get('Product_Name')}: "
                                                     f"the number was never clear (retailer said \"{cur.strip()[:80]}\")")
            return {"ok": False, "error": "quantity_not_stated", "retailer_said": cur.strip()[:120], "asked_times": tries,
                    "message": f"NOT ADDED, and you have asked {tries} times. Stop asking about this item. Apologise "
                               "once, say the sales team will confirm this item with them, and carry on with the rest of "
                               "the order. Do not say it is added."}
        if tries == 2:
            return {"ok": False, "error": "quantity_not_stated", "retailer_said": cur.strip()[:120], "asked_times": tries,
                    "message": f"NOT ADDED, and you have already asked about this number once. Do NOT repeat that "
                               f"question. Ask ONE short new question that gives the number in digits and in words "
                               f"together (meaning: '{n_units}, that is {n_units} {unit_word}s, right?') and wait. "
                               "Do not say it is added."}
        return {"ok": False, "error": "quantity_not_stated", "retailer_said": cur.strip()[:120],
                "message": f"NOT ADDED: the number {n_units} is not in what the retailer said. Do not say it is added. "
                           f"Do not ask an open 'how many?' again. Say back the number you think they meant and ask "
                           f"if it is right (meaning: '{n_units} {unit_word}s, correct?'), then wait. Once they say "
                           "yes to that number, call update_cart again."}

    def _unclear_qty_block(self, error: str, why: str) -> dict:
        self.unclear_qty_streak += 1
        self.unclear_qty_blocks += 1
        if self.unclear_qty_streak >= 2 or error == "ambiguous_quantity":
            todo = ("Call log_escalation_or_insight(UNCLEAR_INPUT) now. Apologise, ask once for the exact number, and "
                    "if it is still unclear (or the line is bad) offer a callback from a sales representative "
                    "(schedule_callback).") if self.unclear_qty_streak < 2 else (
                    "Second unclear quantity in a row: add nothing. Call log_escalation_or_insight(UNCLEAR_INPUT), "
                    "apologise and offer a callback from a sales representative (schedule_callback).")
        else:
            todo = "Ask for the exact number."
        return {"ok": False, "error": error, "unclear_in_a_row": self.unclear_qty_streak, "message": why + " " + todo}

    def _logged_ok(self, typ: str) -> bool:
        return any(e["tool"] == "log_escalation_or_insight" and e["result"].get("ok")
                   and e["result"].get("type") == typ for e in self.events)

    def _auto_escalate(self, typ: str, details: str) -> None:
        rec = {"id": "ESC-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id, "retailer_id": self.retailer_id,
               "type": typ, "details": details, "auto_logged": True, "needs_human_follow_up": True,
               "at": datetime.now().isoformat(timespec="seconds")}
        self.store.append_jsonl("escalations", rec)
        self.auto_escalations.append(rec)

    def human_requested(self) -> str:
        """Retailer words asking for a person / sales rep in this call ('' if none)."""
        return " | ".join(t for _, t in self.user_texts if t and asks_for_human(t))

    def technical_failure(self, reason: str) -> str:
        """Gemini or the voice connection failed beyond retries. Books a callback (with any unconfirmed cart, so the
        next call can pick it up), ends the call and returns the apology line to say/show in the call's language.
        A placed order stays placed. Called by the runtime, never by the model."""
        if self.technical_failure_reason is None:
            self.technical_failure_reason = reason
            self._system_callback("TECHNICAL_FAILURE", reason)
            if self.outcome != "ORDER_PLACED":
                self.outcome = "TECHNICAL_FAILURE_CALLBACK"
            self.end_reason = "technical failure: " + reason[:120]
            self.ended = True
        lang = self.language or self.brief["public"]["language"]
        return SAFE_LINES.get(lang, SAFE_LINES["English"])

    def runtime_end(self, kind: str, detail: str = "") -> None:
        """The runtime ends the call by itself (never the model): NO_RESPONSE (the line stayed silent after "can you
        hear me?") or MAX_CALL_LENGTH (hard stop). Always books an as-soon-as-possible callback, even when an order
        was placed (guru, 2026-12-10), with any unconfirmed cart saved as open_cart so the next call can pick it up.
        A placed order stays placed; an unconfirmed change to it is escalated by close() and the original stands."""
        if self.ended:
            return
        reasons = self._follow_up_reasons()
        human = [trig for trig, _ in reasons if trig in HUMAN_TRIGGERS]
        why = [detail] if detail else []
        why += [text for _, text in reasons]
        if self.order_id and not self.amending:
            why.append(f"order {self.order_id} was placed in this call")
        if human:  # a person must follow up anyway: one sales-team callback that also says the call was cut
            self._system_callback(human[0], kind + ": " + "; ".join(why))
        else:
            self._system_callback(kind, "; ".join(why))
        if not self.outcome:
            self.outcome = kind + "_CALLBACK"
        self.runtime_end_kind = kind
        self.end_reason = kind.lower().replace("_", " ") + (": " + detail[:120] if detail else "")
        self.ended = True

    SYSTEM_CALLBACK_TIME = "as soon as possible (system retry, within their calling window)"

    def _open_cart(self) -> list:
        return self._cart_lines()["lines"] if self.cart and not self.order_id else []

    def rep_offer_accepted(self, after_turn: int = -1) -> dict | None:
        """Priya offered a sales rep (PERSON) or a call back (CALLBACK) in a question and the retailer's very next
        words were a clear yes to it (CALL-1DC20C41: their 'haan, theek hai' was taken as a yes to cancelling).
        Latest such offer with agent turn >= after_turn. None if there is none."""
        found = None
        for n, line in self.agent_texts:
            kind = offer_kind(line)
            if not kind or n < after_turn:
                continue
            nxt = next((t for k, t in self.user_texts if k > n and t.strip()), None)
            k_turn = next((k for k, t in self.user_texts if k > n and t.strip()), None)
            if nxt and clear_yes(nxt) and not wants_to_cancel(nxt):
                found = {"kind": kind, "offer": line, "reply": nxt, "turn": k_turn, "agent_turn": n}
        return found

    def _note_rep_accepted(self, acc: dict) -> None:
        """Once per call: the retailer said yes to a person (or a call back). Log it for the sales team now."""
        if acc["kind"] == "PERSON" and not self._logged_ok("HUMAN_ESCALATION") and not any(
                e["type"] == "HUMAN_ESCALATION" for e in self.auto_escalations):
            self._auto_escalate("HUMAN_ESCALATION", f"Retailer said yes to a sales representative contacting them "
                                                    f"(\"{acc['reply'][:120]}\") after: {acc['offer'][:160]}")

    def _wants_person(self) -> bool:
        """The retailer asked for a person, or the call reached a point where the rules offer a sales rep callback
        (HUMAN_ESCALATION, LANGUAGE_MISMATCH, second unclear answer). Complaints are not here: a person verifies
        them and no callback is booked (guru, 2026-12-09)."""
        acc = self.rep_offer_accepted()
        return bool(self.human_requested() or self._logged_ok("HUMAN_ESCALATION")
                    or self._logged_ok("LANGUAGE_MISMATCH") or self.unclear_count >= 2
                    or (acc and acc["kind"] == "PERSON"))

    def _follow_up_reasons(self) -> list[tuple[str, str]]:
        """What is still open at the end of the call and needs a callback: (trigger, reason)."""
        out = []
        if self.pending_cancel and self.order_id:
            out.append(("CANCEL_NOT_COMPLETED", f"retailer asked to cancel confirmed order {self.order_id} but the "
                                                "cancel was not completed, so the order stands: check with them "
                                                "before dispatch"))
        if self.cart and not self.order_id:
            out.append(("ORDER_NOT_CONFIRMED", "order not confirmed" + (" (they had asked to cancel it)"
                                                                        if self.pending_cancel else "")
                        + ": open cart attached"))
        if self.amending:
            out.append(("ORDER_CHANGE_NOT_CONFIRMED", f"change to order {self.order_id} not confirmed; the original "
                                                      "order stands"))
        if self._wants_person():
            acc = self.rep_offer_accepted()
            out.append(("SALES_REP_REQUESTED", "a sales representative should call the retailer"
                        + (f" (retailer said yes to the offer: \"{acc['reply'][:100]}\")" if acc else "")))
        elif (acc := self.rep_offer_accepted()) and acc["kind"] == "CALLBACK" and not self.callbacks_booked:
            out.append(("CALLBACK_ACCEPTED", f"retailer said yes to a call back (\"{acc['reply'][:100]}\")"))
        return out

    def _system_callback(self, trigger: str, detail: str = "", lane: str | None = None,
                         force: bool = False) -> dict | None:
        """A callback the system books by itself (never the model), as soon as possible. Lane HUMAN (sales team
        of the distributor) for the HUMAN_TRIGGERS, else AI_REDIAL (Priya). At most one per lane per call, and
        none once a sales-team callback exists (the person handles everything): a callback already booked in
        this call stands, so the retailer's chosen time wins. Never after do-not-call or a wrong number (force:
        failed redials still reach a person). Carries any unconfirmed cart and the placed order id."""
        lane = lane or ("HUMAN" if trigger in HUMAN_TRIGGERS else "AI_REDIAL")
        if not force and (self.outcome in ("DO_NOT_CALL", "WRONG_PERSON") or self.verified is False):
            return None
        if self.outcome == "DO_NOT_CALL":
            return None
        if any(c.get("lane", "AI_REDIAL") in ("HUMAN", lane) for c in self.callbacks_booked):
            return None
        reason = trigger + (": " + detail[:300] if detail else "")
        fu = self.engine.follow_ups
        earlier = [i for i in fu.open_items(self.retailer_id, lane) if i["kind"] == "CALLBACK"
                   and i["call_id"] != self.call_id]
        if earlier and (lane == "HUMAN" or self.verified is not True):
            # Already open from an earlier call: a failed redial counts as an attempt on it (on_call_closed), and
            # the sales team gets this call's reason as a note on their open item instead of a second task.
            if lane == "HUMAN":
                fu.set_status(earlier[0]["id"], earlier[0]["status"], "system", f"again in {self.call_id}: {reason}",
                              self.call_id)
            return None
        rec = {"callback_id": "CB-" + uuid.uuid4().hex[:6].upper(), "call_id": self.call_id,
               "retailer_id": self.retailer_id, "preferred_time": self.SYSTEM_CALLBACK_TIME, "priority": "ASAP",
               "trigger": trigger, "reason": reason,
               "language": self.language, "auto_logged": True, "booked_by": "system",
               "open_cart": self._open_cart(), "order_id": self.order_id,
               "created_at": datetime.now().isoformat(timespec="seconds"),
               **self.engine.follow_ups.plan(self.retailer_id, lane, trigger, self.SYSTEM_CALLBACK_TIME)}
        self.store.append_jsonl("callbacks", rec)
        self.callbacks_booked.append(rec)
        if lane == "HUMAN":
            self.engine.follow_ups.notify({**rec, "id": rec["callback_id"]}, rec["reason"])
        return rec

    def _keep_order_with_open_cancel(self) -> None:
        """Hang-up with a cancel request still open. A confirmed order is never cancelled by the system (guru,
        2026-12-10): it stands, its file is flagged for a person to check with the retailer before dispatch, and
        the call books a callback. An unconfirmed cart stays as the open cart (nothing goes to the distributor)."""
        rec = {**self._cancel_base("NOT_COMPLETED", "", ""), "needs_human_follow_up": True}
        if self.order_id and self.placed_order:
            rec.update({"stage": "NOT_COMPLETED_ORDER_KEPT", "order_id": self.order_id})
            self.placed_order = {**self.placed_order, "cancel_request_open": {
                "cancel_id": rec["id"], "retailer_words": rec["retailer_words_after_request"], "at": rec["at"],
                "note": "Retailer asked to cancel; the cancel was not completed. Check with them before dispatch."}}
            self.store.write_json("orders", self.order_id, self.placed_order)
            self._auto_escalate("CANCEL_NOT_COMPLETED",
                                f"Order {self.order_id} stands as confirmed; the retailer asked to cancel it but the "
                                f"cancel was not completed: {rec['retailer_words_after_request'][:200]}")
        else:
            rec["stage"] = "NOT_COMPLETED_CART_KEPT"
        self.store.append_jsonl("cancellations", rec)
        self.pending_cancel = None

    def close(self, outcome: str | None = None) -> dict:
        """Called by the agent runtime when the conversation ends (not an LLM tool). Safe to call twice."""
        if self._logged:
            return {"call_id": self.call_id, "outcome": self.outcome, "already_logged": True}
        self._logged = True
        follow_up = self._follow_up_reasons() if self.verified else []  # read before anything below changes it
        if self.pending_cancel and self.verified:  # retailer asked to cancel; the agent never completed it
            self._keep_order_with_open_cancel()
        if self.completed_cancel and not self.completed_cancel["has_improvement"]:
            words = self._retailer_words_since(self.completed_cancel["turn"])
            if words:  # what the retailer said after the cancel, i.e. their answer to "what could we do better"
                self.store.append_jsonl("cancellations", {"type": "FEEDBACK_AFTER_CANCEL",
                                                          "cancel_id": self.completed_cancel["id"],
                                                          "call_id": self.call_id, "retailer_id": self.retailer_id,
                                                          "retailer_words": words,
                                                          "at": datetime.now().isoformat(timespec="seconds")})
        if (asked := self.human_requested()) and not self._logged_ok("HUMAN_ESCALATION"):
            self._auto_escalate("HUMAN_ESCALATION", f"Retailer asked for a person; the agent did not log it: {asked[:200]}")
        elif (acc := self.rep_offer_accepted()) and acc["kind"] == "PERSON":
            self._note_rep_accepted(acc)
        if self.amending:  # the retailer changed a placed order but never confirmed the change
            self._auto_escalate("ORDER_CHANGE_NOT_CONFIRMED",
                                f"Order {self.order_id} kept as originally confirmed; the retailer asked for changes "
                                f"that were not confirmed: {self._cart_lines()['lines']}")
        if self.unclear_qty_blocks and not self._logged_ok("UNCLEAR_INPUT"):
            self._auto_escalate("UNCLEAR_INPUT", f"{self.unclear_qty_blocks} unclear quantity answer(s) blocked; the "
                                                 "agent did not log UNCLEAR_INPUT")
        if follow_up:  # unconfirmed order, open cancel, unsaved change or a sales rep wanted: book the callback
            human = [trig for trig, _ in follow_up if trig in HUMAN_TRIGGERS]
            self._system_callback((human or [follow_up[0][0]])[0], "; ".join(text for _, text in follow_up))
        self.engine.follow_ups.on_call_closed(self)  # earlier redials to this retailer: done, retried or handed over
        if not self.outcome:
            self.outcome = outcome or ("NO_ORDER" if not self.cart else "ABANDONED_WITH_CART")
        self.ended = True
        rec = {"call_id": self.call_id, "retailer_id": self.retailer_id, "language": self.language,
               "started_at": self.started_at, "ended_at": datetime.now().isoformat(timespec="seconds"),
               "outcome": self.outcome, "order_id": self.order_id, "verified": self.verified,
               "cancelled_order_ids": [o["order_id"] for o in self.cancelled_orders],
               "unsaved_order_change": bool(self.amending), "end_reason": self.end_reason,
               "tool_calls": len(self.events), "unclear_count": self.unclear_count, "retailer_turns": self.user_turns,
               "opening_language": self.brief["public"]["language"], "language_switches": self.language_switches,
               "claim_corrections": self.claim_corrections, "auto_escalations": self.auto_escalations,
               "held_back_replies": self.held_back, "reply_timing": self.reply_timing,
               "technical_failure": self.technical_failure_reason,
               "runtime_end": self.runtime_end_kind, "line_events": self.line_events,
               "callbacks": [{k: c.get(k) for k in ("callback_id", "preferred_time", "reason", "booked_by", "lane",
                                                    "owner", "due_at")} for c in self.callbacks_booked],
               # what was still open, so the next call to this retailer can pick it up (DecisionEngine.last_call)
               "open_cart": self._cart_lines()["lines"] if self.cart and not self.order_id else []}
        self.store.append_jsonl("call_log", rec)
        turns = sorted([{"turn": n, "speaker": "retailer", "text": t} for n, t in self.user_texts if t.strip()] +
                       [{"turn": n, "speaker": "agent", "text": t} for n, t in self.agent_texts],
                       key=lambda x: (x["turn"], x["speaker"] == "agent"))
        self.store.write_json("transcripts", self.call_id, {**rec, "turns": turns,
                                                             "tool_calls_detail": self.events})
        return rec


TOOL_NAMES = ["verify_retailer_identity", "search_sku_and_stock", "update_cart", "get_cart_summary",
              "confirm_and_submit_order", "schedule_callback", "set_do_not_call", "log_escalation_or_insight",
              "cancel_order", "end_call"]

# ── Quantity words (CS11 / CS18) ─────────────────────────────────────────────
_NUM_WORDS = {
    # Hinglish / Hindi (romanised)
    "ek": 1, "do": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "che": 6,
    "chah": 6, "saat": 7, "sat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12,
    "baara": 12, "terah": 13, "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19,
    "bees": 20, "pachees": 25, "pachchees": 25, "tees": 30, "chalis": 40, "pachas": 50, "sau": 100,
    "darjan": 12, "darzan": 12, "dozen": 12,
    # English
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "fifteen": 15, "eighteen": 18, "twenty": 20, "thirty": 30, "fifty": 50,
    "hundred": 100,
    # Telugu / Tamil / Kannada (romanised)
    "okati": 1, "rendu": 2, "moodu": 3, "mudu": 3, "naalugu": 4, "nalugu": 4, "aidu": 5, "ayidu": 5, "aaru": 6,
    "edu": 7, "enimidi": 8, "tommidi": 9, "padi": 10, "padhi": 10, "paddi": 10, "badhi": 10, "pannendu": 12, "iravai": 20,
    "onnu": 1, "moonu": 3, "naalu": 4, "anju": 5, "ezhu": 7, "ettu": 8, "pathu": 10,
    "ondu": 1, "eradu": 2, "mooru": 3, "naalku": 4, "elu": 7, "entu": 8, "hattu": 10,
    # Devanagari
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "छः": 6, "सात": 7, "आठ": 8, "नौ": 9,
    "दस": 10, "बारह": 12, "पंद्रह": 15, "बीस": 20, "पच्चीस": 25, "दर्जन": 12,
    # Telugu
    "ఒకటి": 1, "రెండు": 2, "మూడు": 3, "నాలుగు": 4, "ఐదు": 5, "ఆరు": 6, "ఏడు": 7, "ఎనిమిది": 8, "తొమ్మిది": 9,
    "పది": 10, "పన్నెండు": 12, "ఇరవై": 20, "డజను": 12,
    # Tamil
    "ஒன்று": 1, "இரண்டு": 2, "மூன்று": 3, "நான்கு": 4, "ஐந்து": 5, "ஆறு": 6, "ஏழு": 7, "எட்டு": 8, "பத்து": 10,
    # Kannada
    "ಒಂದು": 1, "ಎರಡು": 2, "ಮೂರು": 3, "ನಾಲ್ಕು": 4, "ಐದು": 5, "ಆರು": 6, "ಏಳು": 7, "ಎಂಟು": 8, "ಹತ್ತು": 10,
    # Bengali / Assamese
    "এক": 1, "দুই": 2, "তিন": 3, "চাৰি": 4, "চার": 4, "পাঁচ": 5, "ছয়": 6, "দহ": 10, "দশ": 10,
}
# Romanised words that are also everyday verbs/words ("bhej do" = send!). They count as numbers only next to a unit
# word, after "sirf/bas/only", or in an "x ya y" pair.
_AMBIGUOUS_NUM = {"do", "ek", "che", "sat", "tin", "edu", "padi", "elu"}
_QTY_UNITS = {"piece", "pieces", "pc", "pcs", "peice", "packet", "packets", "pack", "packs", "peti", "box", "boxes",
              "dabba", "dabbe", "bottle", "bottles", "carton", "cartons", "case", "cases", "darjan", "dozen", "kilo",
              "kg", "litre", "liter", "litres", "unit", "units", "sachet", "sachets", "jar", "jars", "tube", "tubes",
              "nag", "pisulu", "peeculu", "piecelu", "packetlu", "पीस", "पैकेट", "डिब्बा", "పీసులు", "పీస్", "ప్యాకెట్లు", "ప్యాకెట్"}
_QTY_LEAD = {"sirf", "bas", "only", "just", "kewal"}
# "do" is 2, but also the verb "give" (kar do, de do, bhej do). It counts as 2 only before a pack word, a pack size
# ("do 1-litre pack", "do 500 ml") or a take word ("do le lunga", "do chahiye") (CALL-24701808: 13 blocks).
_TAKE_WORDS = {"le", "lunga", "lungi", "lena", "lenge", "lelo", "bhej", "bhejo", "bhejna", "chahiye", "chahie", "chaiye",
               "chahiyen", "लूंगा", "लूँगा", "लूंगी", "चाहिए", "ले"}
_MEASURES_ALWAYS = {"ml", "g", "gm", "gms", "gram", "grams", "ग्राम", "मिली"}      # a pack size, never a quantity
_MEASURES_UNIT = {"l", "ltr", "litre", "liter", "litres", "liters", "kg", "kilo", "लीटर", "किलो"}  # size only before a pack word
_PACK_WORDS = {"pack", "packs", "packet", "packets", "pouch", "pouches", "bottle", "bottles", "can", "cans", "jar", "jars",
               "tin", "tins", "पैक", "पैकेट", "बोतल"}
# short affirmatives that are only a yes when they are (nearly) the whole answer; never with a cancel word
_YES_WEAK = {"karo", "करो"}
_YES_PAIRS = {("kar", "do"), ("kar", "lo"), ("daal", "do"), ("dal", "do"), ("bhej", "do"), ("कर", "दो"), ("कर", "लो"),
              ("डाल", "दो"), ("भेज", "दो")}
_OR_WORDS = {"ya", "or", "athva", "athwa", "ki", "leda", "या", "अथवा", "లేదా", "அல்லது", "ಅಥವಾ", "নে"}
_VAGUE = {"thoda", "thodi", "thode", "zyada", "jyada", "jada", "kam", "kuch", "few", "some", "more", "less",
          "around", "about", "approx", "approximately", "lagbhag", "roughly", "utna", "itna", "jitna", "same",
          "kaafi", "bahut", "konchem", "ekkuva", "takkuva", "thodasa",
          "थोड़ा", "थोड़ी", "ज़्यादा", "ज्यादा", "कम", "कुछ", "लगभग", "జాస్తి", "కొంచెం", "ఎక్కువ", "తక్కువ"}
_YES = {"haan", "han", "haa", "ha", "hanji", "ji", "theek", "thik", "thick", "sahi", "सही", "ok", "okay", "yes", "yeah",
        "bilkul", "done", "pakka", "avunu", "sare", "sari", "houdu", "aama", "seri", "हाँ", "हां", "ठीक", "जी",
        "అవును", "సరే", "ಹೌದು", "ಸರಿ", "சரி", "ஆமா", "হয়", "aamam", "ஆமாம்", "ஆம்", "హా", "হ্যাঁ", "હા",
        "ହଁ", "ശരി", "അതെ",
        # Telugu / Tamil / Kannada "yes / want it / do it" forms seen live ("Avunandi, kavalandi")
        "avunandi", "avunu andi", "sareandi", "kavali", "kavalandi", "kaavali", "kaavalandi", "kavalsindi",
        "cheseyandi", "cheyyandi", "cheyandi", "ivvandi", "pettandi", "pampandi", "pampinchandi", "teesukuntanu",
        "అవునండి", "సరేనండి", "కావాలి", "కావాలండి", "చేసేయండి", "చేయండి", "ఇవ్వండి", "పెట్టండి", "పంపండి",
        "venum", "vendum", "podunga", "kudunga", "anuppunga", "வேணும்", "வேண்டும்", "போடுங்க", "குடுங்க",
        "beku", "kodi", "kalisi", "haaki", "ಬೇಕು", "ಕೊಡಿ", "ಕಳಿಸಿ"}
_NO = {"nahi", "nahin", "nai", "no", "not", "mat", "nope", "नहीं", "मत", "వద్దు", "లేదు", "ಬೇಡ", "இல்லை", "নাই",
       "vaddu", "vaddandi", "ledu", "kavaledu", "venda", "vendam", "beda", "వద్దండి", "కావాలేదు", "வேண்டாம்"}


# Identity answers (verify_retailer_identity). Stricter than _YES: "ji", "ok", "theek", "sare" or "kavali" alone do
# not confirm WHO is speaking.
_ID_YES = {"haan", "han", "haa", "ha", "hanji", "haanji", "yes", "yeah", "yep", "yup", "bilkul", "avunu", "avunandi",
           "avnu", "aama", "aamam", "aam", "houdu", "hoy", "hoi", "हाँ", "हां", "होय", "అవును",
           "అవునండి", "ಹೌದು", "ஆமா", "ஆமாம்", "ஆம்", "হ্যাঁ", "হয়", "হয়", "હા", "ହଁ", "അതെ", "ശരിയാണ്"}
_ID_PHRASES = ("main hi", "main hoon", "mai hi", "owner", "malik", "maalik", "मालिक", "मैं ही", "nene",
               "naan thaan", "naane", "naanu", "yajamani", "నేనే", "ఓనర్", "நான் தான்", "ನಾನೇ", "this is the shop")
_GENERIC_SHOP_WORDS = {"store", "stores", "shop", "traders", "trader", "general", "kirana", "provisions", "provision",
                       "mart", "supermarket", "super", "market", "enterprises", "agencies", "and", "the", "sons",
                       "brothers", "bros", "retail", "centre", "center", "emporium", "bhandar", "dukaan", "new"}


def _qty_tokens(text: str) -> list[str]:
    import re
    # \w alone splits Indic words at vowel signs, so the Indic blocks are listed explicitly (dandas excluded).
    return re.findall(r"[\wऀ-ॣ०-෿]+", (text or "").lower())


def _token_number(tok: str) -> int | None:
    if tok.isdigit():
        return int(tok)  # also Devanagari/Telugu/... digits
    if tok in _NUM_WORDS:
        return _NUM_WORDS[tok]
    return next((v for w, v in _NUM_WORDS.items() if len(w) >= 3 and not w.isascii() and tok.startswith(w)), None)


def spoken_numbers(text: str) -> set:
    """Numbers the speaker actually said (digits or number words, any of our languages)."""
    toks = _qty_tokens(text)
    out = set()
    sizes = _pack_size_positions(toks)
    for i, t in enumerate(toks):
        v = _token_number(t)
        if v is None or i in sizes:
            continue  # a pack size ("1-litre pack", "500 ml") is never a quantity
        if t in _AMBIGUOUS_NUM:
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            prv = toks[i - 1] if i else ""
            if not (nxt in _QTY_UNITS or nxt in _TAKE_WORDS or (i + 1) in sizes
                    or prv in _QTY_LEAD or nxt in _OR_WORDS or prv in _OR_WORDS):
                continue
        out.add(float(v))
    return out


def _pack_size_positions(toks: list[str]) -> set[int]:
    """Indexes of the number tokens that are a pack size: '500 ml', '340 g', '1 litre pack(s)'. A bare '10 litre'
    stays a quantity (the README litre rule: 10 L of a 1 L pack = 10 packs)."""
    out = set()
    for i, t in enumerate(toks[:-1]):
        if not t.isdigit():
            continue
        m = toks[i + 1]
        after = toks[i + 2] if i + 2 < len(toks) else ""
        if m in _MEASURES_ALWAYS or (m in _MEASURES_UNIT and after in _PACK_WORDS):
            out.add(i)
    return out


def ambiguous_quantity(text: str) -> str:
    """'ek ya do' / '5 or 6' -> 'ek ya do' (two different numbers joined by 'or'); '' otherwise."""
    toks = _qty_tokens(text)
    nums = [(i, _token_number(t)) for i, t in enumerate(toks)]
    for i, t in enumerate(toks):
        if t in _OR_WORDS and 0 < i < len(toks) - 1:
            left = next((v for j, v in reversed(nums[max(0, i - 2):i]) if v is not None), None)
            right = next((v for j, v in nums[i + 1:i + 3] if v is not None), None)
            if left is not None and right is not None and left != right:
                return f"{left} {t} {right}"
    return ""


def vague_quantity(text: str) -> bool:
    # "jitna hai bhej do" = "send whatever you have": a clear answer to Priya offering the available stock (CS13),
    # unlike "pehle jitna" (as much as before), which stays vague.
    import re
    text = re.sub(r"\b(jitna|jitne|jitni|jo)\s+(bhi\s+)?(hai|hain|available)\b", " ", (text or "").lower())
    return any(t in _VAGUE for t in _qty_tokens(text))


_GARBLED_PHRASES = ("awaaz kat", "awaz kat", "aawaz kat", "sunai nahi", "network nahi", "line kharab", "can't hear",
                    "cannot hear", "breaking up", "आवाज़ कट", "आवाज कट", "సరిగా వినిపించ")


def garbled_speech(text: str) -> bool:
    """Transcript marks part of the turn as not heard ([inaudible], <noise>, (static)) or the retailer says the
    line is breaking. A number heard in such a turn may be wrong, so it is not used for the cart (CS18)."""
    import re
    low = (text or "").lower()
    return bool(re.search(r"[\[<(]\s*(inaudible|unclear|static|noise|crosstalk|garbled|unintelligible)", low)) or \
        any(p in low for p in _GARBLED_PHRASES)


def ends_with_question(text: str) -> bool:
    import re
    return re.sub(r"[\s.!\"'\u0964]+$", "", text or "").endswith(("?", "\uff1f"))


_BYE = ("bye", "goodbye", "alvida", "rakhta hoon", "rakhti hoon", "rakh do", "rakh dijiye", "phone rakho", "cut kar",
        "call cut", "cut the call", "end the call", "busy hoon", "baad mein baat", "ఉంటాను", "బై", "ఫోన్ పెట్టేయ్",
        "बाय", "रखता हूँ", "रखता हूं", "फोन रखो", "போன் வைக்கிறேன்", "ಫೋನ್ ಇಡುತ್ತೇನೆ")


def says_goodbye(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in _BYE)


def clear_yes(text: str) -> bool:
    toks = _qty_tokens(text)
    strong = any(t in _YES for t in toks)
    weak = len(toks) <= 4 and not wants_to_cancel(text) and (
        any(t in _YES_WEAK for t in toks) or any(pair in _YES_PAIRS for pair in zip(toks, toks[1:])))
    return (strong or weak) and not any(t in _NO for t in toks) and not vague_quantity(text)


_HUMAN_PHRASES = ("sales wale", "sales wala", "sales waale", "salesman", "sales man", "sales rep", "sales person",
                  "salesperson", "representative", "human", "real person", "insaan se", "aadmi se", "manager se",
                  "supervisor", "kisi aur se baat", "kisi se baat", "officer se", "asli aadmi", "agent se baat",
                  "सेल्स वाले", "इंसान से", "आदमी से", "మనిషితో", "సేల్స్", "మేనేజర్")


def asks_for_human(text: str) -> bool:
    low = (text or "").lower()
    return any(p in low for p in _HUMAN_PHRASES)


# What Priya says when she offers the retailer a person or a call back (any language: she often keeps the English
# words). Used only with her line ending in a question AND the retailer's clear yes right after it.
_OFFER_PERSON = _HUMAN_PHRASES + ("sales team", "sales executive", "team member", "someone from", "सेल्स", "रिप्रेज़ेंटेटिव",
                                  "रिप्रेजेंटेटिव", "प्रतिनिधि", "सेल्स टीम", "రిప్రజెంటేటివ్", "ప్రతినిధి", "టీమ్",
                                  "பிரதிநிதி", "விற்பனை", "ಪ್ರತಿನಿಧಿ", "ಸೇಲ್ಸ್", "પ્રતિનિધિ", "প্রতিনিধি")
_OFFER_CALLBACK = ("call back", "callback", "call you back", "ring you back", "कॉल बैक", "वापस कॉल", "फिर से कॉल",
                   "फिर कॉल", "दोबारा कॉल", "మళ్ళీ కాల్", "మళ్లీ కాల్", "కాల్ బ్యాక్", "திரும்ப அழைக்க", "மீண்டும் அழை",
                   "ಮತ್ತೆ ಕರೆ", "wapas call", "dobara call", "phir call", "malli call")
_CANCEL_WORDS = ("cancel", "kaincal", "कैंसिल", "रद्द", "radd", "रद", "cancel kar", "nahi chahiye", "नहीं चाहिए",
                 "mat bhejo", "मत भेजो", "వద్దు", "రద్దు", "క్యాన్సిల్", "vendam", "வேண்டாம்", "ரத்து", "ಬೇಡ", "ರದ್ದು",
                 "no order", "don't want", "do not want", "dont want")


def offer_kind(agent_line: str) -> str | None:
    """'PERSON' if Priya's line (a question) offers a sales rep / person, 'CALLBACK' if it offers a call back."""
    low = (agent_line or "").lower()
    if not ends_with_question(agent_line):
        return None
    if any(p in low for p in _OFFER_PERSON):
        return "PERSON"
    if any(p in low for p in _OFFER_CALLBACK):
        return "CALLBACK"
    return None


def wants_to_cancel(text: str) -> bool:
    low = (text or "").lower()
    return any(w in low for w in _CANCEL_WORDS)


CANCELLED_OUTCOMES = {"ORDER_CANCELLED", "CANCELLED_BEFORE_CONFIRM"}

NOT_DONE_NOTES = {
    "confirm_and_submit_order": "THE ORDER IS NOT PLACED. Do not tell the retailer it is confirmed or placed. Fix what "
                                "the error says, then ask again and wait for their yes.",
    "cancel_order": "NOTHING IS CANCELLED YET. Do not tell the retailer it is cancelled. Follow the message.",
    "end_call": "THE CALL IS STILL ON. Do not say goodbye yet. Finish what the message says first.",
    "update_cart": "THE ITEM WAS NOT ADDED OR CHANGED. Do not say it was added. Tell the retailer what happened.",
    "_default": "THIS ACTION DID NOT HAPPEN. Do not tell the retailer it is done.",
}

# Words that mean "it is done" (Hinglish / Hindi / Telugu / English). A claim needs a topic word AND a done word
# in the same sentence, and questions ("confirm kar doon?") never count.
_CONFIRM_TOPIC = ("confirm", "कन्फर्म", "कंफर्म", "కన్ఫర్మ్", "కన్ఫమ్", "placed", "place ho", "प्लेस",
                  "order ho gaya", "order ho chuka", "ऑर्डर हो गया", "ఆర్డర్ అయిపోయింది", "ఆర్డర్ అయింది")
_CANCEL_TOPIC = ("cancel", "कैंसिल", "कैंसल", "క్యాన్సిల్", "క్యాన్సల్", "కేన్సిల్", "రద్దు")
_DONE = ("ho gaya", "ho gayi", "ho chuka", "हो गया", "हो गई", "हो चुका", "kar diya", "kar di ", "कर दिया", "कर दी",
         "confirmed", "cancelled", "canceled", "been placed", "is placed", "is now", "have placed",
         "అయిపోయింది", "అయింది", "చేశాను", "చేసాను", "చేసేసాను", "అయ్యింది")


def agent_claims(text: str) -> set:
    """{'confirmed'} / {'cancelled'} if a sentence of `text` states the order was confirmed / cancelled."""
    import re
    out = set()
    for sent in re.findall(r"[^.!?।\n]+[.!?।]?", text or ""):
        low = sent.lower().strip()
        if not low or low.endswith("?"):
            continue
        done = any(d in low for d in _DONE)
        if not done:
            continue
        if any(w in low for w in _CANCEL_TOPIC):
            out.add("cancelled")
        elif any(w in low for w in _CONFIRM_TOPIC):
            out.add("confirmed")
    return out


_UPDATE_WORDS = ("updated", "update ho", "update kar", "badal diya", "badal di", "badal gaya", "change ho gaya",
                 "change kar diya", "change kar di", "अपडेट", "बदल दिया", "बदल दी", "बदल गया", "चेंज कर",
                 "అప్‌డేట్", "అప్డేట్", "మార్చా", "మారింది", "మార్చేశా", "అప్ డేట్")


_ADDED_WORDS = ("added", "have add", "add kar diya", "add kar di", "add ho gaya", "jod diya", "jod di", "note kar liya",
                "note kar liye", "note kar li ", "add kar liye", "add kar li ", "add chesanu", "add chesaanu", "add chesa", "add chesam", "add chesesanu", "add chesindi",
                "book chesanu", "note chesanu", "add pannitten", "add panniten", "serthuten", "add maadide",
                "ऐड कर दिया", "ऐड कर दी", "जोड़ दिया", "जोड़ दी", "नोट कर लिया", "యాడ్ చేశాను", "యాడ్ చేసాను",
                "జోడించాను", "చేర్చాను", "నోట్ చేసుకున్నాను")


def claims_added(text: str) -> bool:
    """True if a statement (not a question) in `text` says an item was added to the order."""
    import re
    for sent in re.findall(r"[^.!?।\n]+[.!?।]?", text or ""):
        low = re.sub(r"\s+", " ", sent.lower().strip())
        if low and not low.endswith("?") and any(w in low for w in _ADDED_WORDS):
            return True
    return False


def claims_update(text: str) -> bool:
    """True if a statement (not a question) in `text` says the order was updated / changed."""
    import re
    for sent in re.findall(r"[^.!?।\n]+[.!?।]?", text or ""):
        low = sent.lower().strip()
        if low and not low.endswith("?") and any(w in low for w in _UPDATE_WORDS):
            return True
    return False


CANCEL_REASONS = {"ENOUGH_STOCK", "PRICE_TOO_HIGH", "COMPETITOR_OFFER", "DELIVERY_ISSUE", "CASH_FLOW",
                  "WRONG_ITEMS_OR_QTY", "WANTS_SCHEME_OR_DISCOUNT", "OTHER", "NOT_SHARED"}
# NOT_CAPTURED is used only by the system when a requested cancel is completed at hang-up.

# Provider-neutral JSON-schema declarations (map 1:1 to Gemini FunctionDeclaration).
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"name": "verify_retailer_identity",
     "description": "Call once the person confirms (or denies) they are the named retailer/owner. Unlocks history and recommendations.",
     "parameters": {"type": "object", "properties": {"is_verified": {"type": "boolean"}}, "required": ["is_verified"]}},
    {"name": "search_sku_and_stock",
     "description": "Find Marico SKUs matching what the retailer said (brand, product, pack, colloquial words) with live stock and billing price at their distributor.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "update_cart",
     "description": "Add, update (set NEW TOTAL) or remove a line. Pass the unit exactly as the retailer said it (piece, litre, dozen, box...).",
     "parameters": {"type": "object", "properties": {
         "sku_id": {"type": "string"}, "qty": {"type": "number"},
         "unit": {"type": "string", "description": "unit word the retailer used"},
         "action": {"type": "string", "enum": ["add", "update", "remove"]}},
         "required": ["sku_id", "action"]}},
    {"name": "get_cart_summary",
     "description": "Get exact lines, billing prices and total for the full read-back. Required before confirming.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "confirm_and_submit_order",
     "description": "Place the order. Only after a full read-back of the latest cart and an explicit yes.",
     "parameters": {"type": "object", "properties": {"retailer_said_yes": {"type": "boolean"}}, "required": ["retailer_said_yes"]}},
    {"name": "schedule_callback",
     "description": "Log a callback (busy, wants a person, follow-up for remaining quantity). Never creates an order.",
     "parameters": {"type": "object", "properties": {"preferred_time": {"type": "string"}, "reason": {"type": "string"}},
                    "required": ["preferred_time"]}},
    {"name": "set_do_not_call",
     "description": "Retailer asked not to be called again.",
     "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}},
    {"name": "log_escalation_or_insight",
     "description": "Log COMPLAINT, HUMAN_ESCALATION, DISCOUNT_REQUEST, MARKET_INSIGHT, UNCLEAR_INPUT (each failed clarification) or LANGUAGE_MISMATCH.",
     "parameters": {"type": "object", "properties": {
         "type": {"type": "string", "enum": ["COMPLAINT", "HUMAN_ESCALATION", "DISCOUNT_REQUEST", "MARKET_INSIGHT",
                                             "UNCLEAR_INPUT", "LANGUAGE_MISMATCH"]},
         "details": {"type": "string"}}, "required": ["type"]}},
    {"name": "cancel_order",
     "description": "Retailer wants to cancel the whole order (before or after confirming). Call it as soon as they "
                    "ask: the first call only registers the request (order stays active) and tells you to ask why. "
                    "Call it AGAIN after they answer to complete it, or with retailer_changed_mind=true if they keep "
                    "the order. Records their reason and suggestion for doing better.",
     "parameters": {"type": "object", "properties": {
         "reason_category": {"type": "string", "enum": ["ENOUGH_STOCK", "PRICE_TOO_HIGH", "COMPETITOR_OFFER",
                                                        "DELIVERY_ISSUE", "CASH_FLOW", "WRONG_ITEMS_OR_QTY",
                                                        "WANTS_SCHEME_OR_DISCOUNT", "OTHER", "NOT_SHARED"]},
         "details": {"type": "string", "description": "the retailer's reason in their own words"},
         "improvement_suggestion": {"type": "string", "description": "what they said would make them order"},
         "retailer_changed_mind": {"type": "boolean", "description": "true if, after the fix you offered, they keep the order"}},
         "required": []}},
    {"name": "end_call",
     "description": "End the call after the retailer agrees there is nothing else (or says goodbye). Say a short "
                    "goodbye in the same turn. Refused while a cancel or an order change is unfinished.",
     "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}}},
]


if __name__ == "__main__":  # quick look: python data_engine.py [R00x]
    import sys
    s = DataStore()
    print("Validation:")
    for i in s.issues:
        print("  -", i)
    eng = DecisionEngine(s)
    q = eng.call_queue(respect_window=False)
    print(f"\nCallable retailers (DNC excluded): {len(q)}. Top 5 by urgency:")
    for r in q[:5]:
        print(f'  {r["Retailer_ID"]} {r["Retailer_Name"]:<24} lateness={r["lateness"]} urgency={r["urgency"]} '
              f'window={r["Preferred_Calling_Window"]}')
    rid = sys.argv[1] if len(sys.argv) > 1 else q[0]["Retailer_ID"]
    print(f"\nBrief for {rid}:")
    print(json.dumps(eng.build_brief(rid), indent=2, ensure_ascii=False, default=str))
    print("Cross-sell:", eng.cross_sell(rid))
