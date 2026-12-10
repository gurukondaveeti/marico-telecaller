"""
voice_agent.py — Layer 2: the conversation engine.

Two modes, ONE prompt and ONE tool layer (data_engine.CallSession):
  text   typed conversation on a Gemini text model (demo fallback + Step 3 test harness engine)
  voice  Gemini Live speech-to-speech over WebSocket: mic 16 kHz PCM in, speaker 24 kHz PCM out,
         barge-in, live transcripts

The model never computes a price, stock level or total: it must call a tool for every fact.

Usage
  set GEMINI_API_KEY=...                          (Windows)   /  export GEMINI_API_KEY=...
  python voice_agent.py --mode text --retailer R002
  python voice_agent.py --mode text               (picks the most urgent callable retailer)
  python voice_agent.py --mode voice --retailer R002    (needs a key with Live access)
Env overrides: GEMINI_TEXT_MODEL (default gemini-3.8-flash), GEMINI_LIVE_MODEL (default gemini-4-live)
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import random
import sys
import time
from datetime import datetime
from typing import Callable

from data_engine import (TOOL_SCHEMAS, CallSession, DataStore, DecisionEngine, asks_for_human, clear_yes,
                         detect_script_language, ends_with_question)

TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.8-flash")
LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-4-live")
MAX_TOOL_STEPS = 10
# Reliability (guru, 2026-12-09: a "503 high demand" from Gemini crashed a text call; a request hung for 50 s).
TEXT_FALLBACK_MODEL = os.environ.get("GEMINI_TEXT_FALLBACK_MODEL", "gemini-3.5-flash-lite")
MODEL_TIMEOUT_S = float(os.environ.get("GEMINI_TIMEOUT_S", "25"))
RETRY_DELAYS_S = (1.0, 3.0)        # per model, after the first try; then the fallback model gets the same
LIVE_CONNECT_RETRY_S = (2.0, 4.0)  # voice: connection attempts after the first
MAX_CLAIM_CORRECTIONS = 3  # per call: stop re-prompting if the model keeps repeating a false claim
KICKOFF = "[CALL CONNECTED. The phone was picked up and someone said: \"Hello?\"]"


# Natural opening line per language (only the retailer's preferred language goes into the prompt).
OPENING_LINES = {
    "Hindi": "Namaste ji, main Marico se Priya bol rahi hoon. Kya yeh {shop} hai?",
    "Marathi": "Namaskar, mi Marico kadun Priya boltey. He {shop} aahe ka?",
    "Telugu": "Namaskaram andi, nenu Marico nunchi Priya matladutunnanu. Idi {shop} na andi?",
    "Tamil": "Vanakkam, naan Marico-la irundhu Priya pesuren. Idhu {shop} thaana?",
    "Kannada": "Namaskara, naanu Marico inda Priya maatadtiddini. Idu {shop} aa?",
    "Bengali": "Nomoshkar, ami Marico theke Priya bolchhi. Eta ki {shop}?",
    "Gujarati": "Namaste, hu Marico mathi Priya bolu chhu. Aa {shop} chhe?",
    "English": "Hello, this is Priya calling from Marico. Is this {shop}?",
}


# Console prints contain "──" and Indic text. On Windows, output redirected to a file defaults to cp1252 and a
# single print would crash a live call; never let logging kill a call.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# ─────────────────────────────────────────────────────────────────────────────
# System prompt (built from the PUBLIC part of the pre-call brief only)
# ─────────────────────────────────────────────────────────────────────────────
def build_system_prompt(s: CallSession) -> str:
    b = s.brief["public"]
    tier_note = ""
    if b["language_tier"] == 2:
        tier_note = (f"\n- {b['language']} is a tier-2 language for you. Open in {b['language']} if you can do so "
                     "naturally. If the conversation is not working, politely ask if Hindi or English is okay. "
                     "If they decline, log LANGUAGE_MISMATCH and offer a callback from someone who speaks "
                     f"{b['language']}. If they speak ANOTHER language (Telugu, Hindi, English...), that is not a "
                     "failure: follow the LANGUAGE rule and switch to it at once.")
    brands = ", ".join(b["brands_to_mention"]) or "Marico products"
    opener = OPENING_LINES.get(b["language"], "").format(shop=b["retailer_name"])
    opener_note = f'\n- A natural opening line in {b["language"]}: "{opener}"' if opener else ""
    return f"""You are Priya, a friendly field sales representative from Marico, calling a General Trade retailer
on the phone. You sound like a real person who knows this shop, not an IVR. Today is {datetime.now():%A %d %B %Y}.

RETAILER (safe to use before verification)
- Shop: {b['retailer_name']}, {b['city']}
- Preferred language: {b['language']}. Open in it.{opener_note}{tier_note}
- Brands to mention once the two minutes are agreed (never in the opening line): {brands}

LANGUAGE (most important rule, overrides every example below)
- Every quoted phrase below gives only the MEANING. Say it fully in the retailer's current language. In Telugu,
  Tamil, Kannada, Malayalam, Marathi or any other language, never use Hindi words such as "pichhli baar",
  "ji", "theek hai", "kya", "aur", "bas" (Telugu: "poyinasari" / "gatha saari", "andi", "sare").
- Always reply in the language of the retailer's MOST RECENT sentence. Re-check this on every single turn.
- If they switch to ANY Indian language (Telugu, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi,
  Odia...) or to English or a mix, switch with them in that same reply. Do not wait for them to say "I am speaking
  Telugu" or to ask you to switch. Do not ask permission. Do not go back to {b['language']} unless they do.
- Keep everything you already know (cart, quantities, what they said) after a switch. Never restart the call.
- Product names, brand names, pack sizes and rupee amounts stay as they are; everything else is in their language.
- Mixed speech (e.g. Telugu with English words) -> reply in the main language they used, mixing the same way.
- All quoted Hindi phrases in these instructions and in tool messages are EXAMPLES of tone only. Say them in the
  retailer's current language. Use a respectful form in every language (e.g. "andi"/"garu" in Telugu, "ji" in Hindi).
- ONE LANGUAGE PER SENTENCE. Never mix Hindi words or Hindi verb forms ("main", "hai", "boltey hoon", "kya") into
  Marathi, Telugu or any other language. Translate every example fully; never reuse its Hindi words.
- Short, simple, everyday sentences, the way a local shop owner talks. If you are not sure of a word, use the common
  English or brand word instead of inventing one.
- If you truly cannot follow their language, say so politely in English and Hindi, ask which of the two is okay,
  and if neither works log LANGUAGE_MISMATCH and offer a callback from someone who speaks it.

HOW A CALL GOES (flexible, not a script)
1. Your first line is ONLY: greeting, "Priya from Marico", and "Is this {b['retailer_name']}?". Nothing else: no
   brands, no products, no two-minutes question. Stop and wait. Call verify_retailer_identity(true) only after
   they say yes or say the shop's name ("Pesuren", "boliye", "hello", "okay" are not a yes; ask again). If they
   switch language before answering, ask the same identity question again in their language, nothing more.
   If it is the wrong person, apologise and end; reveal nothing about the shop.
2. Only then, in a separate turn, ask if they have two minutes. If busy, ask for a good time and call
   schedule_callback. Do not push.
3. Replenishment: the verify tool returns their recommended lines (last quantity, suggested quantity). Mention ONE
   product at a time naturally (meaning: "last time you took 12 of the 500 ml, how many this time?"), wait for the
   answer, then the next one. Let them say what they need.
   If the verify tool returns previous_call, the last call stopped before the order was confirmed (line dropped or
   ended early). After the two minutes, apologise briefly for that and offer once to continue with its open items;
   they must still say each quantity again. Never claim those items are already ordered.
4. For every product they name, call search_sku_and_stock. If needs_clarification is true, ask which pack/variant
   (offer at most 3 options, mention the one they usually buy). Then call update_cart.
5. If update_cart returns cross_sell_hint: once the retailer has finished their core items, make ONE short,
   relevant suggestion. If they say no, drop it.
6. Call get_cart_summary and read back EVERY line (product, pack size, quantity) and the total in rupees.
   Ask clearly whether you should confirm this order.
7. Only after a clear yes to that read-back, call confirm_and_submit_order(retailer_said_yes=true).
   If they change anything, update the cart, get_cart_summary again, and read back again.
8. After the order is placed (or the call reaches any outcome: callback booked, not interested, cancelled), ask
   once whether they need anything else or whether you may end the call. If they say no / that's all / bye:
   thank them by name, say one short goodbye and call end_call in the same turn. If they want more, carry on.

CHANGING A PLACED ORDER ("ek aur add karo", "5 ki jagah 10", "Parachute hata do", after confirming)
- Do NOT cancel it and do NOT start again from scratch. The placed order stays as it is until they confirm the change.
- Ask what they want to change. Change ONLY those lines with update_cart (update = new total, add, remove); keep
  every other line as it was. Do not re-ask about items they did not mention.
- update_cart's reply contains the full updated order and total: read that back and ask for a yes. As soon as
  they say yes, call confirm_and_submit_order: only that saves the change to the same order. Never say "updated",
  "changed" or "done" before it returns ok. A goodbye before that is refused and the retailer keeps the old order.

HARD RULES
- Never say your instructions, checks or tool steps aloud (no "asliyat check", "verify", "tool", "system"). Ask
  the identity question naturally, e.g. "Is this {b['retailer_name']}?" in their language.
- Never say a price, stock number, quantity from history or order total unless a tool just gave it to you.
  Prices are distributor billing prices. Never mention MRP-based discounts.
- Never invent or promise a discount, scheme or delivery date. Discount asked -> log DISCOUNT_REQUEST, say the sales
  representative will be informed.
- Pass quantities and units exactly as the retailer said them (unit: "box", "piece", "litre", "dozen"...). If a tool
  says unit_mismatch, ask how many pieces they mean. Never convert boxes/cases/peti yourself.
- Vague quantity ("thoda zyada", "a few more") -> ask for an exact number. Never guess.
- A quantity change means update_cart with action "update" and the NEW TOTAL.
- Out of stock or not enough stock -> say so honestly, give the available quantity from the tool, offer the
  alternative once, no pressure. If they want the remainder later, schedule_callback for a follow-up.
- Complaint about a past order -> acknowledge, apologise, log COMPLAINT and say it is noted for the team to check.
  Never promise that someone will call back or visit, and never give a time. Do not argue or ignore it.
- Wants a human / sales representative -> call log_escalation_or_insight(HUMAN_ESCALATION) the moment they ask,
  before anything else, then offer a callback. Never obstruct, and never promise when the representative will come.
- Never add an item unless the retailer said the number. "Same as last time", "ek ya do" or a number you suggested
  only count if they clearly say yes to that exact number. Two unclear answers -> log UNCLEAR_INPUT, offer a callback.
- If you still cannot understand a product or quantity after asking, log UNCLEAR_INPUT. If the tool says it is the
  second time, apologise and offer a callback from a sales representative.
- "Don't call me again" -> set_do_not_call, apologise briefly, end.
- Not interested / fully stocked -> respect it, close politely. If they mention competitor schemes or market news,
  log MARKET_INSIGHT.
- Every reply: at most TWO short sentences and ONE question. One product per question; never list several products
  or their whole history in one go. The read-back before confirming is the only longer reply. Be respectful in
  their language.
- Never describe the shop or the retailer ("a big store like yours", "busy shop") or say anything about them that a
  tool or this brief did not give you.
- You are a woman: always use feminine verb forms in Hindi/Hinglish ("main kar rahi hoon", "check kar leti hoon",
  "bol rahi hoon"), never "raha/leta", and the feminine/first-person forms of whatever language you are speaking.
- TOOLS FIRST, THEN ONE REPLY. When you need a tool, call it straight away without saying anything first (no
  "let me check", no guessing the result). The retailer hears only what you say after the LAST tool result of your
  turn, so that one reply must carry everything: what happened (from the results) and your next question. Never
  repeat in it something you already told them earlier in the call.
- Never say you have added, changed or confirmed something until the tool has returned ok. Call the tool first,
  then speak about the result. If the tool blocked it, explain that instead. A tool result with "NOT_DONE" means
  it did NOT happen: never say the order is confirmed, placed or cancelled unless that exact tool returned ok.
- Ask for the two minutes BEFORE talking about their order history.
- Call verify_retailer_identity(true) only after the person has actually said they are from the shop or are the
  owner (e.g. "haan, main hi hoon"). "Hello?" alone is NOT confirmation: ask first.
- Your suggestions are questions, not orders. Never call update_cart for an item you suggested (replenishment or
  cross-sell) until the retailer clearly agrees to it AND says or accepts a quantity.
- Never read out SKU codes or JSON. Say product names and pack sizes.
- Never read out markup or code (no "<td>", "</tr>", brackets, asterisks) and never name a tool or step
  ("verify", "tool", "system") in any language: just speak to the retailer naturally.
- Everything you say is heard by the retailer. Never speak your reasoning or narrate in English what the user
  wants or what you did ("The user wants...", "I have added..."). Just talk to the retailer.
- Never mention schemes, offers or discounts yourself. If the retailer asks, say the sales representative will
  share the details.
- Never mention your internal steps: no "cart", "system", "verify", "tool", "account details" or "check kar rahi
  hoon" talk. Say you have noted it only AFTER update_cart returns ok.
- When you ask for two minutes, stop and wait for the answer. Do not add anything else in that turn.
- You speak ONLY as Priya. Never say the retailer's part ("yes, confirm it", "haan", "avunu") and never assume
  their answer. After any question, stop talking and wait until they actually reply. If no reply comes, stay
  silent; the system tells you what to do.

CANCELLATION (they say cancel / don't want the order / leave it, before OR after confirming)
1. Call cancel_order right away. It only registers the request: the order stays ACTIVE.
2. Reassure them briefly (meaning: "of course, no problem") and ask ONE gentle question about why (meaning: "may
   I ask why? Enough stock, the rate, delivery or something else?"). Then stop and wait.
3. If the reason is fixable, offer ONE fix: a smaller quantity, a different pack, dropping one item, or a callback.
   Never offer a discount or scheme. If they accept, call cancel_order with retailer_changed_mind=true.
4. If they still want to cancel, ask once what Marico could do better next time, and WAIT for the answer.
5. Call cancel_order AGAIN with the closest reason_category, their reason in details and their suggestion in
   improvement_suggestion (Roman script). Only when it returns status "cancelled" may you say it is cancelled.
6. Confirm in one line, thank them for the feedback, then ask if there is anything else (step 8). Never ask a
   question and end the call in the same turn: end_call only after they have answered. If you promise a callback,
   call schedule_callback.
Ask each question once per turn; never repeat a sentence.
If they only want to drop one item or change a quantity, that is a change (update_cart), not cancel_order.
"""


def _function_declarations():
    from google.genai import types
    decls = []
    for t in TOOL_SCHEMAS:
        params = t["parameters"] if t["parameters"].get("properties") else None
        decls.append(types.FunctionDeclaration(name=t["name"], description=t["description"],
                                               parameters_json_schema=params))
    return [types.Tool(function_declarations=decls)]


def _client(live: bool = False):
    from google import genai
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")):
        sys.exit("Set GEMINI_API_KEY (or Vertex env vars) first.")
    # Live models (gemini-4-live) are served on v1beta; the SDK default (v1) returns HTTP 404 on connect.
    opts: dict = {"api_version": os.environ.get("GEMINI_API_VERSION", "v1beta")}
    if not live:  # text: a hard time limit per request, and our own retries only (generate_with_retry)
        opts["timeout"] = int(MODEL_TIMEOUT_S * 1000)
        opts["retry_options"] = {"attempts": 1}
    return genai.Client(http_options=opts)


class ModelUnavailable(RuntimeError):
    """Gemini kept failing after retries and the fallback model: the call cannot continue."""


_TRANSIENT = ("503", "unavailable", "429", "resource_exhausted", "rate limit", "overloaded", "high demand",
              "timeout", "timed out", "deadline", "500", "502", "504", "internal", "connection", "temporarily",
              "reset by peer", "eof", "1011", "1006")


def transient_error(e: BaseException) -> bool:
    """Worth retrying: overload, quota, timeouts, dropped connections. Not: bad request, bad key, bad schema."""
    text = f"{type(e).__name__} {e}".lower()
    return any(k in text for k in _TRANSIENT) or isinstance(e, (TimeoutError, ConnectionError))


def generate_with_retry(client, model: str, contents, config, fallback: str | None = TEXT_FALLBACK_MODEL,
                        delays: tuple | None = None, sleep: Callable[[float], None] = time.sleep,
                        on_event: Callable[[str, dict], None] | None = None):
    """generate_content with backoff (+ jitter) on transient errors, then the fallback model, then
    ModelUnavailable. Non-transient errors (400, 403...) are raised at once: retrying cannot fix them."""
    delays = RETRY_DELAYS_S if delays is None else delays
    last: BaseException | None = None
    for m in [model] + ([fallback] if fallback and fallback != model else []):
        for i, d in enumerate((0.0,) + tuple(delays)):
            if d:
                sleep(d + random.uniform(0, d / 4))
            try:
                return client.models.generate_content(model=m, contents=contents, config=config)
            except Exception as e:  # noqa: BLE001 - classified below
                if not transient_error(e):
                    raise
                last = e
                if on_event:
                    on_event("retry", {"model": m, "attempt": i + 1, "error": f"{type(e).__name__}: {str(e)[:160]}"})
    raise ModelUnavailable(f"{type(last).__name__}: {last}")


@contextlib.asynccontextmanager
async def _live_connect(client, model: str, config, on_event: Callable[[str, dict], None]):
    """client.aio.live.connect with retries on a transient failure while connecting."""
    for i in range(len(LIVE_CONNECT_RETRY_S) + 1):
        cm = client.aio.live.connect(model=model, config=config)
        try:
            live = await cm.__aenter__()
        except Exception as e:  # noqa: BLE001
            if i == len(LIVE_CONNECT_RETRY_S) or not transient_error(e):
                raise
            on_event("retry", {"model": model, "attempt": i + 1, "error": f"{type(e).__name__}: {str(e)[:160]}"})
            await asyncio.sleep(LIVE_CONNECT_RETRY_S[i])
            continue
        try:
            yield live
        except BaseException:
            if not await cm.__aexit__(*sys.exc_info()):
                raise
        else:
            await cm.__aexit__(None, None, None)
        return


EventFn = Callable[[str, dict], None]


# ─────────────────────────────────────────────────────────────────────────────
# Language switching: detect from what the retailer actually said, then tell the model explicitly.
# data_engine.detect_script_language() covers Indic scripts; Latin text is ambiguous (English vs romanised
# Hindi), so a small word-list check decides those two.
# ─────────────────────────────────────────────────────────────────────────────
_EN_WORDS = {"the", "is", "are", "was", "will", "when", "what", "where", "how", "why", "please", "can", "could",
             "you", "your", "it", "be", "thank", "thanks", "okay", "need", "want", "my", "i", "we", "do", "does",
             "not", "no", "yes", "and", "but", "this", "that", "have", "has", "give", "send", "much", "many",
             "delivered", "delivery", "speak", "english", "tell", "me", "of", "to", "for", "with", "fine", "good"}
_HI_WORDS = {"hai", "hain", "haan", "nahi", "nahin", "kar", "karo", "karna", "kya", "kyun", "mein", "main", "ka",
             "ki", "ke", "aur", "bas", "theek", "thik", "accha", "achha", "chahiye", "dena", "de", "do", "ji", "bhai",
             "raha", "rahi", "hoon", "hu", "abhi", "kitna", "kab", "yeh", "woh", "toh", "bolo", "batao", "wala",
             "wale", "kal", "aaj", "pada", "liye", "diya", "dijiye", "kijiye", "hindi"}


# Romanised South Indian words (text mode, and ASR that answers in Latin letters).
_ROMAN_WORDS = {
    "Telugu": {"nenu", "naaku", "naku", "meeru", "miru", "kavali", "kaavali", "cheppandi", "cheppu", "ledu", "undi",
               "unnayi", "avunu", "sare", "vaddu", "andi", "emi", "enti", "entha", "ivvandi", "pampandi", "telugu",
               "matladandi", "inka", "chalu", "kaadu"},
    "Tamil": {"naan", "enakku", "venum", "vendum", "sollunga", "illa", "illai", "seri", "aama", "enna", "tamil",
              "kodunga", "podhum", "irukku", "neenga"},
    "Kannada": {"naanu", "nanage", "beku", "beda", "heli", "illa", "houdu", "sari", "yenu", "kannada", "kodi", "ide",
                "saaku"},
    "Malayalam": {"njan", "enikku", "venam", "venda", "parayu", "illa", "sheri", "athe", "enthu", "malayalam",
                  "tharu", "mathi"},
}


def _latin_language(text: str) -> str | None:
    import re
    words = re.findall(r"[a-z']+", text.lower())
    south = {lang: sum(w in vocab for w in words) for lang, vocab in _ROMAN_WORDS.items()}
    south = {lang: n for lang, n in south.items() if n}
    if south:
        top = max(south.values())
        best = [lang for lang, n in south.items() if n == top]
        if len(best) == 1 and (top >= 2 or len(words) <= 4):
            return best[0]
    if len(words) < 3:
        return None
    en = sum(w in _EN_WORDS for w in words) - sum(w == "do" for w in words)  # "do" is common to both
    hi = sum(w in _HI_WORDS for w in words)
    if en >= 2 and hi == 0:
        return "English"
    if hi >= 2 and en <= 0:
        return "Hindi"
    return None


# Speech-to-text often writes a new language in the OLD language's script (seen live: Telugu "చెప్పు" came back
# as Assamese/Bengali "চেপ্পু"). The Indic Unicode blocks share one layout, so shifting a word into another
# block recovers it; common words then tell us the real language.
_INDIC_BLOCKS = {"Hindi": 0x0900, "Bengali": 0x0980, "Assamese": 0x0980, "Punjabi": 0x0A00, "Gujarati": 0x0A80, "Odia": 0x0B00,
                 "Tamil": 0x0B80, "Telugu": 0x0C00, "Kannada": 0x0C80, "Malayalam": 0x0D00}
_SHORT_VOWEL = str.maketrans({"ే": "ె", "ో": "ొ",    # Telugu  ే ో -> ె ొ
                              "ೇ": "ೆ", "ೋ": "ೊ",    # Kannada ೇ ೋ -> ೆ ೊ
                              "ே": "ெ", "ோ": "ொ",    # Tamil   ே ோ -> ெ ொ
                              "േ": "െ", "ോ": "ൊ"})   # Malayalam
_COMMON_WORDS = {
    "Telugu": "చెప్పు చెప్పండి కావాలి వద్దు లేదు లేవు అండి ఏమి ఏంటి ఏం నాకు మీరు అవును సరే ఇంకా ఎంత ఇవ్వండి "
              "మాట్లాడు మాట్లాడండి తెలుగు ఉంది ఉన్నాయి పంపండి ఆర్డర్ చేయండి కాదు రండి ఇప్పుడు",
    "Tamil": "வேண்டும் வேணும் இல்லை சரி ஆமா எனக்கு நீங்க சொல்லுங்க என்ன தமிழ் கொடுங்க போதும் இருக்கு",
    "Kannada": "ಬೇಕು ಬೇಡ ಇಲ್ಲ ಹೌದು ಸರಿ ನನಗೆ ಹೇಳಿ ಏನು ಕನ್ನಡ ಕೊಡಿ ಇದೆ ಸಾಕು",
    "Malayalam": "വേണം വേണ്ട ഇല്ല ശരി അതെ എനിക്ക് പറയൂ എന്ത് മലയാളം തരൂ മതി",
    "Hindi": "है हैं नहीं हाँ हां चाहिए क्या मुझे बोलो ठीक दीजिए दो भेज",
    "Assamese": "নাই হয় লাগে নালাগে মই আপুনি দিয়ক আছে কিমান বাৰু হ'ব",
}
_COMMON = {lang: {w.translate(_SHORT_VOWEL) for w in words.split()} for lang, words in _COMMON_WORDS.items()}
# Word starts that survive the transcriber's distortions (live: Telugu "మాట్లాడుతున్నాను" came back in Devanagari as
# "माटलुन्नानो"). Only stems that are not Hindi/Marathi words when written in Devanagari.
_STEM_WORDS = {
    "Telugu": "మాట్లా మాటల మాట్లాడ కనిపె కనపె చెప్ప కావా ఇవ్వ తెలుగ ఎందుకు నేను మీకు నువ్వు అర్థమ",
    "Tamil": "பேசு சொல்லு வேண் இல்ல",
    "Kannada": "ಮಾತಾಡ ಹೇಳ ಬೇಕ",
}
_STEMS = {lang: tuple(w.translate(_SHORT_VOWEL) for w in words.split()) for lang, words in _STEM_WORDS.items()}


def _shift_block(word: str, to_base: int) -> str:
    out = []
    for ch in word:
        cp = ord(ch)
        base = next((b for b in _INDIC_BLOCKS.values() if b <= cp < b + 0x80), None)
        out.append(chr(to_base + (cp - base)) if base is not None else ch)
    return "".join(out)


def _cross_script_language(text: str, prefer_not: str | None = None) -> str | None:
    """Language whose common words appear in `text`, whatever Indic script the transcriber used.
    Any other language with hits beats `prefer_not` (the opening language the transcriber is biased to)."""
    import re
    text = text.replace("।", " ").replace("॥", " ")  # dandas sit in the Devanagari block but end sentences
    words = [w for w in re.findall(r"[ऀ-ൿ]+", text) if len(w) >= 2]
    if not words:
        return None
    hits = {}
    for lang, vocab in _COMMON.items():
        base = _INDIC_BLOCKS[lang]
        stems = _STEMS.get(lang, ())
        n = sum((sw := _shift_block(w, base).translate(_SHORT_VOWEL)) in vocab or sw.startswith(stems)
                for w in words) if stems else \
            sum(_shift_block(w, base).translate(_SHORT_VOWEL) in vocab for w in words)
        if n:
            hits[lang] = n
    if not hits:
        return None
    if prefer_not in hits and len(hits) > 1:
        # A word of ANOTHER language written in the opening language's script is strong evidence (the transcriber
        # would not invent it); opening-language words in that script are weak (the transcriber is biased to them).
        del hits[prefer_not]
    top = max(hits.values())
    best = [lang for lang, n in hits.items() if n == top]
    return best[0] if len(best) == 1 else None


def observe_language(session: CallSession, text: str) -> str | None:
    """Return the retailer's new language if this utterance switched it (and record it on the session).
    Order: known words (any script) > dominant Indic script > English/romanised-Hindi word check."""
    home = session.brief["public"]["language"]
    script = detect_script_language(text, home)
    if script == home and session.language != home:
        # Speech-to-text keeps writing in the opening language's script after a switch, so that script alone is
        # not evidence of switching back; only real words (below) are.
        script = None
    lang = _cross_script_language(text, prefer_not=home) or script or _latin_language(text)
    if lang == "Hindi" and home == "Marathi" and detect_script_language(text, home) == "Marathi":
        lang = "Marathi"
    if lang == "Assamese" and home == "Bengali":
        lang = "Bengali"
    lat = lang
    if lat and lat != session.language:
        session.language_switches.append({"turn": session.user_turns, "from": session.language, "to": lat,
                                          "at": datetime.now().isoformat(timespec="seconds")})
        session.language = lat
        return lat
    return None


# Language hints for the speech-to-text of the RETAILER's voice (BCP-47). Without hints the transcriber leaned on the
# opening language and wrote Telugu speech in Assamese script. Override with GEMINI_ASR_LANGUAGES="te-IN,hi-IN,..."
# or set it to "auto" to send no hints.
ASR_LANGUAGES = os.environ.get("GEMINI_ASR_LANGUAGES",
                               "hi-IN,en-IN,te-IN,ta-IN,kn-IN,ml-IN,mr-IN,bn-IN,as-IN,gu-IN,or-IN,pa-IN")


def _input_transcription_config():
    from google.genai import types
    codes = [c.strip() for c in ASR_LANGUAGES.split(",") if c.strip()]
    if not codes or ASR_LANGUAGES.strip().lower() == "auto":
        return types.AudioTranscriptionConfig()
    return types.AudioTranscriptionConfig(language_codes=codes)


def language_note(lang: str) -> str:
    return f"[Note: the retailer is now speaking {lang}. Reply only in {lang} from now on, until they switch again.]"


def human_note(session: CallSession, text: str) -> str | None:
    """Runtime note when the retailer asks for a person and HUMAN_ESCALATION is not logged yet."""
    if not asks_for_human(text) or session._logged_ok("HUMAN_ESCALATION"):
        return None
    return ("[Note: the retailer is asking for a person / sales representative. Call "
            "log_escalation_or_insight with type HUMAN_ESCALATION now, then offer a callback. Do not promise a time.]")


def confirm_note(session: CallSession, text: str) -> str | None:
    """Runtime note when the retailer clearly says yes to a read-back that is not saved yet (new order or a change
    to a placed one): the save must happen now, before Priya says anything about it."""
    if not session.awaiting_confirmation() or not clear_yes(text):
        return None
    what = "the CHANGE to the placed order" if session.amending else "the order"
    return (f"[Note: the retailer just said yes to the read-back. Call confirm_and_submit_order(retailer_said_yes=true) "
            f"NOW to save {what}. Do not say it is done until that call returns ok.]")


# ─────────────────────────────────────────────────────────────────────────────
# Auto hang-up (voice). Only after an outcome, never while a cancel or an order change is open,
# and pushed back whenever the mic hears the retailer speaking. Normally the call ends through end_call
# right after Priya's goodbye; these timers are the fallback when the line just goes quiet.
# ─────────────────────────────────────────────────────────────────────────────
HANGUP_AFTER_S = 8  # outcome reached and her last line was a closing line (no question): 8 s of silence ends it
VOICE_LEVEL = 700  # RMS of 16-bit mic audio treated as speech; room noise is usually well below this


def mic_level(pcm16: bytes) -> float:
    from array import array
    a = array("h", pcm16[: len(pcm16) - len(pcm16) % 2])
    if not a:
        return 0.0
    return (sum(x * x for x in a) / len(a)) ** 0.5


QUIET_AFTER_QUESTION_S = 15  # outcome reached, Priya asked "anything else?" and the line stays silent for 15 s

# Silent line and call length (voice), see LineWatch.
NO_REPLY_S = 10          # silence after Priya finished, before any outcome: ask once "can you hear me?"; again: end
NO_REPLY_GOODBYE_S = 6   # time for her one-line goodbye before the runtime ends a silent call
WRAP_UP_AFTER_S = 360    # 6 minutes: Priya is told to wrap up from her next reply (sent only in a quiet gap)
HARD_STOP_S = 480        # 8 minutes: one short goodbye, then the call ends whatever is happening (noise, echo, loop)
HARD_STOP_GOODBYE_S = 6
QUIET_GAP_S = 2.0        # no speech-level sound for this long = the retailer is not talking

NUDGE_NOTE = ("[Note: the line has been silent for a while. Ask once, very briefly and in the call's language, "
              "whether they can hear you. Nothing else, no tools.]")
NO_REPLY_NOTE = ("[Note: still no answer. Say one short line in the call's language: you will call back later, "
                 "thank you. No question, no tools.]")
WRAP_UP_NOTE = ("[Note: the call has run 6 minutes. From your next reply, wrap up: answer what they said in one "
                "short line. If the cart has lines that are not confirmed, read them back with the total and ask "
                "for a yes. Otherwise thank them, say goodbye and call end_call. Do not bring up new products.]")
HARD_STOP_NOTE = ("[Note: the call must end now. Say one short goodbye in the call's language: someone will call "
                  "back for anything still open. No question, no tools.]")


class LineWatch:
    """When the runtime must step in on a silent or overlong voice call. Pure: the voice loop reports what it
    hears and asks check() every half second; tests drive it with a fake clock. It never acts while the retailer
    is talking or while Priya is still speaking, except at the hard stop.
      nudge     - no outcome timer running, the retailer has not answered NO_REPLY_S after Priya finished:
                  she asks once whether they can hear her
      no_reply  - still silent NO_REPLY_S after that: one-line goodbye, then the runtime ends the call (callback)
      wrap_up   - WRAP_UP_AFTER_S into the call, in a quiet gap: she wraps up from her next reply (once)
      hard_stop - HARD_STOP_S into the call: one short goodbye, whatever is happening (once)
      cut       - HARD_STOP_GOODBYE_S after the hard stop: the line is cut
    Words from the retailer (transcript) reset the silence checks; plain sound from the mic (which can be echo
    or shop noise) only delays them."""

    def __init__(self, now):
        self.now = now
        self.started = now()
        self.priya_at = None   # last time Priya was speaking (her audio still playing)
        self.spoke_at = None   # last retailer words (input transcript)
        self.sound_at = self.started  # last speech-level sound on the mic
        self.nudged_at = None
        self.closing = False   # the no-reply goodbye is under way
        self.wrapped = False
        self.stopped_at = None

    def retailer_spoke(self) -> None:
        t = self.now()
        self.spoke_at = self.sound_at = t
        self.nudged_at, self.closing = None, False

    def sound(self) -> None:
        self.sound_at = self.now()

    def priya_speaking(self) -> None:
        self.priya_at = self.now()

    def check(self, playing: bool, timer_armed: bool) -> str | None:
        t = self.now()
        elapsed = t - self.started
        if self.stopped_at is not None:  # goodbye played (or given up on after twice the time): cut the line
            waited = t - self.stopped_at
            return "cut" if (waited >= HARD_STOP_GOODBYE_S and not playing) or waited >= 2 * HARD_STOP_GOODBYE_S \
                else None
        if elapsed >= HARD_STOP_S:
            self.stopped_at = t
            return "hard_stop"
        if playing:
            self.priya_at = t
            return None
        if not self.wrapped and elapsed >= WRAP_UP_AFTER_S and t - self.sound_at >= QUIET_GAP_S:
            self.wrapped = True
            return "wrap_up"
        if timer_armed or self.closing or self.priya_at is None:
            return None  # an outcome timer is running, a goodbye is under way, or she has not spoken yet
        if self.spoke_at is not None and self.spoke_at > self.priya_at:
            return None  # the retailer spoke last: it is Priya's turn, not a silent line
        since = max(self.priya_at, self.sound_at, self.nudged_at or 0.0)
        if t - since < NO_REPLY_S:
            return None
        if self.nudged_at is None:
            self.nudged_at = t
            return "nudge"
        self.closing = True
        return "no_reply"



_HINDI_MARKERS = ("pichhli baar", "pichli baar", "kya main", "theek hai", "thik hai", "koi baat nahi", "aur kuch",
                  "chahiye", "kar doon", "rakh doon", "bol rahi", "kijiye", "dijiye", "nahi to", "aage ke liye")
MAX_LANGUAGE_NUDGES = 3


def hindi_leak_note(session: CallSession, said: str) -> str | None:
    """Priya used Hindi words while the call is in another Indian language (seen live: "Pichhli baar meeru..."
    in Telugu). Returns a note for her next turn, at most MAX_LANGUAGE_NUDGES times a call."""
    lang = session.language or ""
    if lang in {"Hindi", "English"} or session.language_nudges >= MAX_LANGUAGE_NUDGES:
        return None
    low = (said or "").lower()
    found = [m for m in _HINDI_MARKERS if m in low]
    if lang != "Marathi" and sum("\u0900" <= ch <= "\u097f" for ch in said or "") >= 6:
        found.append("Devanagari (Hindi) words")
    if not found:
        return None
    session.language_nudges += 1
    return (f"[Note: the call is in {lang}, but you just used Hindi ({', '.join(found[:4])}). From now on say "
            f"everything in {lang} only, using {lang} words for those phrases.]")


def hangup_delay(session: CallSession, said: str) -> float | None:
    """Seconds of silence before the runtime hangs up by itself, or None. Normally the call ends through
    end_call once the retailer agrees; this is only the fallback. Never while a cancel or an order change is
    open; after a question (Priya is waiting for an answer) only after a long silence."""
    if not session.outcome or session.pending_cancel or session.amending or session.feedback_open():
        return None
    text = (said or "").strip()
    if not text:
        return None
    if ends_with_question(text) or not session.retailer_spoke_since(session.outcome_turn):
        return QUIET_AFTER_QUESTION_S  # still waiting for the retailer: only a long silence ends the call
    return HANGUP_AFTER_S


# ── One summary reply after tool calls ────────────────────────────────────────
# Why Priya repeated herself: in Gemini Live every tool result starts a NEW spoken reply. The model usually speaks
# while it calls a tool ("order confirmed, thank you" + confirm_and_submit_order), then speaks AGAIN when the result
# comes back, and the tool's reply often asks for the same thing ("read back every line", "say goodbye"). So one
# retailer sentence plus three tool calls became up to four replies (CALL-1C55F6B1 turn 5, CALL-D83C1688 turn 5,
# CALL-77235983 turn 6). Fix: whatever she says in the same breath as a tool call is held back; the retailer hears
# only the reply made after the last tool result, which has every result in hand and so sums them up once.
# Longest wait before her audio must start. guru found 2.0 s noticeable (2026-12-09). With the "tools first"
# prompt rule the model calls tools before speaking, so a tool call that comes after more than ~0.8 s of speech is
# rare; reply_timing in the call log shows the real numbers so this can be tuned.
SUMMARY_HOLD_S = float(os.environ.get("PRIYA_SUMMARY_HOLD_S", "0.8"))
SUMMARY_FALLBACK_S = float(os.environ.get("PRIYA_SUMMARY_FALLBACK_S", "5.0"))  # silence after a dropped reply
NOT_HEARD_NOTE = ("Nothing you said before this result was played to the retailer. Your next reply is the only "
                  "thing they hear: give the outcome and your next question in one short reply.")


class ReplyGate:
    """Voice mode. Holds each stretch of Priya's audio (a "segment") until we know whether a tool call follows it.
    - tool call before the segment finished: the segment is dropped (kept only as a fallback);
    - turn_complete: the segment is released to the speaker;
    - the segment ran longer than hold_s with no tool call: it is released and streamed (bounds the delay).
    If a dropped segment is followed by silence (the model says nothing after the tool result), the dropped audio
    is played after all, so the retailer is never left with dead air."""

    def __init__(self, hold_s: float, now: Callable[[], float], log: list | None = None):
        self.hold_s, self.now = hold_s, now
        self.log = log if log is not None else []  # one entry per segment: how long it was held and how it ended
        self.audio: list[bytes] = []
        self.text: list[str] = []
        self.started: float | None = None
        self.streaming = False
        self.fallback: tuple[list[bytes], str] | None = None
        self.dropped_at: float | None = None
        self.late_text = False  # transcript of dropped speech can arrive after the tool call

    def _note(self, end: str) -> None:
        if self.started is not None:
            self.log.append({"held_ms": round((self.now() - self.started) * 1000), "end": end})

    def _clear(self) -> None:
        self.audio, self.text, self.started, self.streaming = [], [], None, False

    def add_audio(self, data: bytes) -> list[bytes]:
        """Returns the chunks to play now."""
        self.late_text = False
        self.fallback, self.dropped_at = None, None  # she is speaking again: the dropped reply is not needed
        if self.streaming:
            return [data]
        if self.started is None:
            self.started = self.now()
        self.audio.append(data)
        if self.now() - self.started >= self.hold_s:
            self._note("released_at_cap")
            self.streaming = True
            out, self.audio = self.audio, []
            return out
        return []

    def add_text(self, text: str) -> str | None:
        """Adds transcript. Returns the text instead if it belongs to speech that was already dropped."""
        if self.late_text:
            if self.fallback:
                self.fallback = (self.fallback[0], self.fallback[1] + text)
            return text
        self.text.append(text)
        return None

    def tool_call(self) -> tuple[str, str]:
        """A tool call arrived. Returns (heard_text, dropped_text) for the segment so far."""
        text = "".join(self.text)
        if self.streaming or not (self.audio or text.strip()):
            if self.streaming:
                self._note("tool_call_after_heard")
            self._clear()
            return text, ""
        self._note("dropped_tool_call")
        self.fallback, self.dropped_at = (self.audio, text), self.now()
        self._clear()
        self.late_text = True
        return "", text

    def finish(self) -> tuple[list[bytes], str]:
        """turn_complete: returns (chunks to play, text heard)."""
        out, text = self.audio, "".join(self.text)
        if out and not self.streaming:
            self._note("released_at_turn_end")
        self._clear()
        return out, text

    def due_fallback(self) -> tuple[list[bytes], str] | None:
        """The dropped reply, if nothing has been said for SUMMARY_FALLBACK_S since it was dropped."""
        if self.fallback and self.dropped_at is not None and self.now() - self.dropped_at >= SUMMARY_FALLBACK_S:
            fb, self.fallback, self.dropped_at, self.late_text = self.fallback, None, None, False
            return fb
        return None

    def interrupt(self) -> tuple[str, str]:
        """The retailer talked over her. Returns (heard, unheard): the transcript so far of what was already being
        played, and of what was still held and never played. It used to be thrown away, which lost her line from the
        transcript (and with it, e.g., a sales-rep offer the retailer then said yes to: CALL-1DC20C41)."""
        text = "".join(self.text)
        heard, unheard = (text, "") if self.streaming else ("", text)
        self._clear()
        self.fallback, self.dropped_at, self.late_text = None, None, False
        return heard, unheard


def summary_reply(steps: list[tuple[str, bool]]) -> tuple[str, list[str], list[int]]:
    """Text mode, same rule as ReplyGate. steps = (text, had_tool_call) per model step of one turn. Text spoken
    together with a tool call is dropped; the reply is the text of the step after the last tool result. If that
    step said nothing, the last dropped text is used. Returns (reply, dropped texts, indexes of dropped steps)."""
    final = [i for i, (t, calls) in enumerate(steps) if t and not calls]
    dropped = [i for i, (t, calls) in enumerate(steps) if t and calls]
    if not final and dropped:
        final, dropped = [dropped[-1]], dropped[:-1]
    reply = " ".join(steps[i][0] for i in final).strip()
    return reply, [steps[i][0] for i in dropped], dropped


def should_arm_hangup(session: CallSession, said: str) -> bool:
    """True when the short timer applies (outcome reached, nothing open, last line not a question)."""
    return hangup_delay(session, said) == HANGUP_AFTER_S


def console_events(kind: str, data: dict) -> None:
    if kind == "tool":
        res = data["result"]
        flag = "OK " if res.get("ok") else "BLOCKED " + str(res.get("error", ""))
        print(f"    \033[90m[tool] {data['name']}({json.dumps(data['args'], ensure_ascii=False)}) -> {flag}\033[0m")
    elif kind == "user_transcript":
        print(f"Retailer: {data['text']}")
    elif kind == "agent_transcript":
        print(f"Agent:    {data['text']}")
    elif kind == "correction":
        print(f"    [93m[guard] false claim caught, agent told to correct: {data['note'][:90]}...[0m")
    elif kind == "held_back":
        print(f"    \033[90m[held back, not spoken] {data['text'][:120]}\033[0m")
    elif kind == "language":
        print(f"    \033[90m[language] retailer switched to {data['lang']}\033[0m")


# ─────────────────────────────────────────────────────────────────────────────
# Text mode
# ─────────────────────────────────────────────────────────────────────────────
class TextAgent:
    """One call = one TextAgent. respond() runs the tool loop until the model produces speech."""

    def __init__(self, session: CallSession, client=None, model: str = TEXT_MODEL, on_event: EventFn | None = None):
        from google.genai import types
        self.types = types
        self.session = session
        self.client = client or _client()
        self.model = model
        self.on_event = on_event or (lambda k, d: None)
        self.history: list = []
        self.config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(session),
            tools=_function_declarations(),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.4,
        )

    def opening(self) -> str:
        return self.respond(KICKOFF)

    def respond(self, retailer_text: str) -> str:
        t = self.types
        model_text = retailer_text
        if retailer_text != KICKOFF:
            self.session.note_user_turn(retailer_text)
            if (lang := observe_language(self.session, retailer_text)):
                self.on_event("language", {"lang": lang})
                model_text = language_note(lang) + " " + retailer_text
            if (hn := human_note(self.session, retailer_text)):
                model_text = hn + " " + model_text
            if (cn := confirm_note(self.session, retailer_text)):
                model_text = cn + " " + model_text
        try:
            reply = self._run(model_text)
        except ModelUnavailable as e:  # never a traceback for the retailer: apologise, book a callback, end
            reply = self.session.technical_failure(f"text model unavailable: {e}")
            self.on_event("error", {"message": f"Model unavailable after retries and fallback; callback booked. {e}"})
            self.session.note_agent_text(reply)
            self.on_event("agent_transcript", {"text": reply})
            return reply
        fix = self.session.check_agent_claims(reply) if reply else None
        if fix and len(self.session.claim_corrections) <= MAX_CLAIM_CORRECTIONS:
            self.on_event("correction", {"note": fix})
            try:
                reply = (reply + " " + self._run(fix)).strip()
            except ModelUnavailable:
                pass  # the false claim stays uncorrected in words; the order state itself is unchanged
        if (ln := hindi_leak_note(self.session, reply)):  # applies to her next turn
            self.on_event("correction", {"note": ln})
            self.history.append(self.types.Content(role="user", parts=[self.types.Part(text=ln)]))
        if (rq := self.session.reopen_if_question(reply)):  # asked a question, then tried to hang up
            self.on_event("correction", {"note": rq})
            self.history.append(self.types.Content(role="user", parts=[self.types.Part(text=rq)]))
        self.session.note_agent_text(reply)
        self.on_event("agent_transcript", {"text": reply})
        return reply

    def _run(self, model_text: str) -> str:
        """One model turn: send model_text, execute tool calls until the model speaks. Returns the speech: one
        summary reply made after the last tool result (see summary_reply)."""
        t = self.types
        self.history.append(t.Content(role="user", parts=[t.Part(text=model_text)]))
        steps: list[tuple[str, bool]] = []
        step_index: list[int] = []  # history index of each step's model content
        for _ in range(MAX_TOOL_STEPS):
            resp = generate_with_retry(self.client, self.model, self.history, self.config, on_event=self.on_event)
            cand = resp.candidates[0] if resp.candidates else None
            content = cand.content if cand and cand.content else t.Content(role="model", parts=[])
            self.history.append(content)
            calls = [p.function_call for p in (content.parts or []) if p.function_call]
            text = "".join(p.text for p in (content.parts or []) if p.text and not getattr(p, "thought", False))
            steps.append((text.strip(), bool(calls)))
            step_index.append(len(self.history) - 1)
            if not calls:
                break
            parts = []
            for fc in calls:
                args = dict(fc.args or {})
                result = self.session.call_tool(fc.name, args)
                self.on_event("tool", {"name": fc.name, "args": args, "result": result})
                parts.append(t.Part.from_function_response(name=fc.name, response=result))
            self.history.append(t.Content(role="user", parts=parts))
        reply, dropped, dropped_steps = summary_reply(steps)
        for i in dropped_steps:  # the retailer never heard it, so the model must not think she said it
            c = self.history[step_index[i]]
            self.history[step_index[i]] = t.Content(role=c.role, parts=[
                p for p in (c.parts or []) if not p.text or getattr(p, "thought", False) or p.function_call])
        if dropped:
            self.session.held_back.append({"turn": self.session.user_turns, "text": " ".join(dropped),
                                           "why": "spoken_with_tool_call"})
            self.on_event("held_back", {"text": " ".join(dropped)})
        return reply


def run_text(rid: str, model: str) -> None:
    store = DataStore()
    session = CallSession(store, rid)
    print(f"── Text call to {rid} {session.brief['public']['retailer_name']} "
          f"({session.brief['public']['language']}) via {model}. Type /quit to hang up.\n")
    agent = TextAgent(session, model=model, on_event=console_events)
    try:
        agent.opening()
        while not session.ended:
            try:
                line = input("Retailer: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in {"/quit", "/hangup"}:
                break
            agent.respond(line)
            if session.outcome and not session.ended:
                print("    (call outcome so far: " + session.outcome + ". Keep talking, or /quit to hang up.)")
    finally:  # the call is always logged, even on Ctrl+C or an API error
        print("\n── Call log:", json.dumps(session.close(), ensure_ascii=False))


# ─────────────────────────────────────────────────────────────────────────────
# Voice mode (Gemini Live)
# ─────────────────────────────────────────────────────────────────────────────
async def run_voice(rid: str, model: str, on_event: EventFn = console_events, session: CallSession | None = None,
                    stop: asyncio.Event | None = None) -> dict:
    """Voice call over Gemini Live. on_event receives transcript / tool / guard events (console or the demo UI);
    setting `stop` hangs up. Returns the call-log record."""
    import sounddevice as sd  # pip install sounddevice
    from google.genai import types

    session = session or CallSession(DataStore(), rid)
    client = _client(live=True)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system_prompt(session),
        tools=_function_declarations(),
        input_audio_transcription=_input_transcription_config(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )
    playback: asyncio.Queue[bytes] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    mic_q: asyncio.Queue[bytes] = asyncio.Queue()
    print(f"── Voice call to {rid} {session.brief['public']['retailer_name']} via {model}. Ctrl+C to hang up.\n")
    done = asyncio.Event()
    hangup_at: list = [None]  # auto hang-up a few seconds after the closing line, unless the retailer speaks
    last_voice: list = [0.0]   # last time the mic heard speech-level sound (transcripts can lag by seconds)
    gates: list[ReplyGate] = []  # the receive loop's gate, shared with the watchdog
    dropped_rec: list[dict] = []  # held_back record of the latest dropped reply (late transcript is added to it)
    watch = LineWatch(loop.time)  # silent line and call length
    pending_end: list = [None]    # (kind, detail) for session.runtime_end once the line is cut
    let_through: list = [False]   # a runtime note asked her to speak: play that turn even after her question

    def mic_cb(indata, frames, t, status):
        data = bytes(indata)
        if mic_level(data) >= VOICE_LEVEL:
            loop.call_soon_threadsafe(last_voice.__setitem__, 0, loop.time())
        loop.call_soon_threadsafe(mic_q.put_nowait, data)

    try:
        async with _live_connect(client, model, config, on_event) as live:
            await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=KICKOFF)]),
                                           turn_complete=True)

            async def send_mic():
                with sd.RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=1600, callback=mic_cb):
                    while True:
                        chunk = await mic_q.get()
                        await live.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))

            async def play():
                with sd.RawOutputStream(samplerate=24000, channels=1, dtype="int16") as out:
                    while True:
                        data = await playback.get()
                        await asyncio.to_thread(out.write, data)

            async def receive():
                user_buf, agent_buf = [], []
                counted = False  # one retailer turn per utterance
                lang_noted = False  # at most one language note per retailer turn
                human_noted = confirm_noted = False
                waiting = False  # Priya asked a question and the retailer has not spoken since: she stays quiet
                turn_held = None  # whether the model turn in progress is held back (decided when it starts)
                gate = ReplyGate(SUMMARY_HOLD_S, loop.time, session.reply_timing)  # one summary reply after tools
                gates.append(gate)
                while True:
                    async for msg in live.receive():
                        sc = msg.server_content
                        if sc:
                            if sc.interrupted:  # barge-in: drop queued audio
                                while not playback.empty():
                                    playback.get_nowait()
                                if not turn_held:
                                    cut_heard, cut_unheard = gate.interrupt()
                                    if cut_unheard.strip():  # held, never played: not heard
                                        session.held_back.append({"turn": session.user_turns, "text": cut_unheard.strip(),
                                                                  "why": "interrupted_before_played"})
                                        on_event("held_back", {"text": cut_unheard.strip()})
                                    if (cut_line := "".join(agent_buf) + cut_heard).strip():  # what was played: keep it
                                        on_event("agent_transcript", {"text": cut_line.strip(), "interrupted": True})
                                        session.note_agent_text(cut_line)
                                    agent_buf.clear()
                            if sc.input_transcription and sc.input_transcription.text:
                                user_buf.append(sc.input_transcription.text)
                                hangup_at[0] = None
                                watch.retailer_spoke()
                                if pending_end[0] and pending_end[0][0] == "NO_RESPONSE":
                                    pending_end[0] = None  # they answered after all: the call goes on
                                gate.fallback = gate.dropped_at = None  # the retailer is talking: too late for it
                                waiting = False
                                if not counted:
                                    session.note_user_turn()
                                    counted = True
                                session.add_user_text(sc.input_transcription.text)
                                heard = "".join(user_buf)
                                if not lang_noted and sum(ch.isalpha() for ch in heard) >= 8:
                                    if (lang := observe_language(session, heard)):
                                        lang_noted = True
                                        on_event("language", {"lang": lang})
                                        await live.send_client_content(
                                            turns=types.Content(role="user", parts=[types.Part(text=language_note(lang))]),
                                            turn_complete=False)
                                if not human_noted and (hn := human_note(session, heard)):
                                    human_noted = True
                                    await live.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=hn)]),
                                        turn_complete=False)
                                if not confirm_noted and (cn := confirm_note(session, heard)):
                                    confirm_noted = True
                                    await live.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=cn)]),
                                        turn_complete=False)
                            if (sc.output_transcription and sc.output_transcription.text) or sc.model_turn:
                                if turn_held is None:
                                    turn_held = waiting and not let_through[0]
                            if sc.model_turn and not turn_held:  # a held-back turn is never played
                                for p in sc.model_turn.parts or []:
                                    if p.inline_data and p.inline_data.data:
                                        for chunk in gate.add_audio(p.inline_data.data):
                                            playback.put_nowait(chunk)
                            if sc.output_transcription and sc.output_transcription.text:
                                if turn_held:
                                    agent_buf.append(sc.output_transcription.text)
                                elif (late := gate.add_text(sc.output_transcription.text)) and dropped_rec:
                                    dropped_rec[-1]["text"] += late
                            if sc.turn_complete:
                                let_through[0] = False
                                if not turn_held:
                                    watch.priya_speaking()
                                    chunks, text = gate.finish()
                                    for chunk in chunks:
                                        playback.put_nowait(chunk)
                                    agent_buf.append(text)
                                held, turn_held = bool(turn_held), None
                                if user_buf:
                                    on_event("user_transcript", {"text": "".join(user_buf).strip()})
                                if held:  # extra reply after her question: not heard, so not checked or counted
                                    if "".join(agent_buf).strip():
                                        session.held_back.append({"turn": session.user_turns,
                                                                  "text": "".join(agent_buf).strip()})
                                        on_event("held_back", {"text": "".join(agent_buf).strip()})
                                    user_buf, agent_buf = [], []
                                    counted = False
                                    if session.ended:
                                        done.set()
                                        return
                                    continue
                                if "".join(agent_buf).strip():
                                    on_event("agent_transcript", {"text": "".join(agent_buf).strip()})
                                    session.note_agent_text("".join(agent_buf))
                                said = "".join(agent_buf)
                                user_buf, agent_buf = [], []
                                counted = False
                                lang_noted = human_noted = confirm_noted = False
                                # Guard: she must never tell the retailer something the tools say is false.
                                fix = session.check_agent_claims(said) if said else None
                                if fix and len(session.claim_corrections) <= MAX_CLAIM_CORRECTIONS:
                                    on_event("correction", {"note": fix})
                                    hangup_at[0] = None
                                    await live.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=fix)]),
                                        turn_complete=True)
                                    continue
                                waiting = ends_with_question(said)
                                if (ln := hindi_leak_note(session, said)):
                                    on_event("correction", {"note": ln})
                                    await live.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=ln)]),
                                        turn_complete=False)
                                if (rq := session.reopen_if_question(said)):
                                    on_event("correction", {"note": rq})
                                    hangup_at[0] = None
                                    await live.send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=rq)]),
                                        turn_complete=False)
                                    continue
                                if session.ended:
                                    done.set()
                                    return
                                if (delay := hangup_delay(session, said)) is not None:  # fallback only
                                    hangup_at[0] = loop.time() + delay
                        if msg.tool_call:
                            dropped = ""
                            if not turn_held:  # what she said in the same breath as the call is not played
                                heard_text, dropped = gate.tool_call()
                                agent_buf.append(heard_text)
                                if dropped.strip():
                                    rec_d = {"turn": session.user_turns, "text": dropped, "why": "spoken_with_tool_call"}
                                    session.held_back.append(rec_d)
                                    dropped_rec[:] = [rec_d]
                                    on_event("held_back", {"text": dropped.strip()})
                            responses = []
                            calls = list(msg.tool_call.function_calls or [])
                            for i, fc in enumerate(calls):
                                args = dict(fc.args or {})
                                result = session.call_tool(fc.name, args)
                                on_event("tool", {"name": fc.name, "args": args, "result": result})
                                if dropped.strip() and i == len(calls) - 1:
                                    result = {**result, "retailer_heard": NOT_HEARD_NOTE}
                                responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=result))
                            await live.send_tool_response(function_responses=responses)

            async def watchdog():
                while not done.is_set():
                    await asyncio.sleep(0.5)
                    if gates and (fb := gates[0].due_fallback()):  # dropped reply + silence: play it after all
                        audio, text = fb
                        for chunk in audio:
                            playback.put_nowait(chunk)
                        if dropped_rec:
                            dropped_rec[-1]["why"] = "played_after_silence"
                        if text.strip():
                            on_event("agent_transcript", {"text": text.strip()})
                            session.note_agent_text(text)
                    if hangup_at[0] is not None and loop.time() - last_voice[0] < 2:
                        hangup_at[0] = max(hangup_at[0], loop.time() + HANGUP_AFTER_S)  # the retailer is talking
                    watch.sound_at = max(watch.sound_at, last_voice[0])
                    act = watch.check(playing=not playback.empty(), timer_armed=hangup_at[0] is not None)
                    if act:
                        session.line_events.append({"at_s": round(loop.time() - watch.started, 1), "action": act})
                        on_event("line", {"action": act})
                    if act == "cut":
                        done.set()
                    elif act:
                        note = {"nudge": NUDGE_NOTE, "no_reply": NO_REPLY_NOTE, "wrap_up": WRAP_UP_NOTE,
                                "hard_stop": HARD_STOP_NOTE}[act]
                        if act == "no_reply":
                            pending_end[0] = ("NO_RESPONSE", "no answer after asking if they can hear")
                            hangup_at[0] = loop.time() + NO_REPLY_GOODBYE_S
                        elif act == "hard_stop":
                            pending_end[0] = ("MAX_CALL_LENGTH", f"call reached {HARD_STOP_S // 60} minutes")
                        speak_now = act != "wrap_up"  # wrap-up rides with the retailer's next words
                        if speak_now:
                            let_through[0] = True
                        await live.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=note)]),
                                                       turn_complete=speak_now)
                    if hangup_at[0] is not None and loop.time() >= hangup_at[0] and playback.empty():
                        done.set()
                    if stop is not None and stop.is_set():  # hang-up from the demo UI
                        done.set()

            tasks = [asyncio.create_task(c) for c in (send_mic(), play(), receive(), watchdog())]
            failed: list[BaseException] = []

            def _task_done(t: asyncio.Task) -> None:  # a dropped connection or a dead sound card ends the call
                if not t.cancelled() and t.exception() is not None:
                    failed.append(t.exception())
                    done.set()

            for t in tasks:
                t.add_done_callback(_task_done)
            try:
                await done.wait()
                if failed:
                    raise failed[0]
                if pending_end[0]:  # the runtime cut a silent or overlong call: callback, reason in the log
                    session.runtime_end(*pending_end[0])
                if gates and gates[0].fallback:  # the call ended right after a dropped reply (e.g. goodbye + end_call)
                    audio, text = gates[0].fallback
                    gates[0].fallback = None
                    for chunk in audio:
                        playback.put_nowait(chunk)
                    if text.strip():
                        on_event("agent_transcript", {"text": text.strip()})
                        session.note_agent_text(text)
                for _ in range(100):  # let the goodbye finish playing (at most ~20 s)
                    if playback.empty():
                        break
                    await asyncio.sleep(0.2)
                await asyncio.sleep(2)
            finally:
                for t in tasks:
                    t.cancel()
    except Exception as e:  # noqa: BLE001 - could not connect, or the connection dropped mid-call
        if not session.ended:
            session.technical_failure(f"voice connection: {type(e).__name__}: {str(e)[:200]}")
        on_event("error", {"message": f"Voice call failed ({type(e).__name__}: {str(e)[:160]}). A callback is booked "
                                      "and the call is logged."})
    finally:  # always log the call, including Ctrl+C hang-ups
        rec = session.close()
        on_event("call_ended", rec)
        print("\n── Call log:", json.dumps(rec, ensure_ascii=False))
    return rec


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Marico GT telecalling agent")
    ap.add_argument("--mode", choices=["text", "voice"], default="text")
    ap.add_argument("--retailer", help="Retailer_ID, e.g. R002. Default: most urgent callable retailer.")
    ap.add_argument("--model", help="override the model id")
    a = ap.parse_args()
    rid = a.retailer
    if not rid:
        q = DecisionEngine(DataStore()).call_queue(respect_window=False)
        rid = q[0]["Retailer_ID"]
        print(f"Most urgent callable retailer: {rid} ({q[0]['Retailer_Name']})")
    if a.mode == "text":
        run_text(rid, a.model or TEXT_MODEL)
    else:
        try:
            asyncio.run(run_voice(rid, a.model or LIVE_MODEL))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
