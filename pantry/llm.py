"""Talking to the language model: reading receipt and shelf photos into structured data.

Works with any OpenAI-compatible API (set in .env):
  * Gemini (Google AI Studio key)  LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
  * OpenAI                          LLM_BASE_URL=https://api.openai.com/v1
  * Ollama on your own laptop       LLM_BASE_URL=http://localhost:11434/v1   (free, private)

The receipt reader checks its own work the way a spreading analyst would: the line prices must add
up to the receipt total. If they don't, the model is told the difference and reads it again.
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv



PLACEHOLDER = "paste-your-key-here"
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def get_client():
    """OpenAI-compatible client and model name from .env, or (None, None) if there is no real key.

    .env is re-read every time, so a key pasted in while the app is running works on the next click.
    """
    from openai import OpenAI

    load_dotenv(ENV_PATH, override=True)
    key = (os.getenv("LLM_API_KEY") or "").strip().strip("\"'")
    if not key or key == PLACEHOLDER:
        return None, None
    # A time limit, so a busy provider gives a clear error instead of a spinner that never stops.
    client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None, timeout=60, max_retries=1)
    return client, os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")


HINTS = {
    400: "The API rejected the request. Check LLM_MODEL in .env: use 'Test the connection' in the sidebar "
         "to list the model names your key can use.",
    401: "The API key was not accepted. Check LLM_API_KEY in .env (no quotes, no spaces).",
    403: "The key is not allowed to use this API or model. Check the key in Google AI Studio.",
    404: "That model name does not exist for this API. Use 'Test the connection' to see valid names.",
    429: "Rate limit or free-tier quota reached. Wait a minute and try again.",
    503: "The provider's servers are busy with this model. Try again in a minute, or set LLM_MODEL in .env to "
         "a lighter model such as gemini-3.5-flash-lite.",
}


def describe_error(exc: Exception) -> str:
    """Readable error with the provider's own message and a hint, instead of just 'Error code: 400'."""
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    detail = ""
    if isinstance(body, list) and body:          # Gemini sometimes wraps the error in a list
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        detail = err.get("message") if isinstance(err, dict) else str(err)
    elif body:
        detail = str(body)
    if not detail:
        resp = getattr(exc, "response", None)
        detail = (getattr(resp, "text", "") or str(exc))[:800]
    if status is None and "timed out" in str(exc).lower():
        detail = "No reply within 60 seconds."
        status = 503
    hint = HINTS.get(status, "")
    if "api key" in detail.lower() or "api_key" in detail.lower():
        hint = ("The key itself was rejected. In .env, LLM_API_KEY must be your real key from Google AI Studio "
                "(it starts with 'AIza'), with no quotes or spaces.")
    return f"Error {status or ''}: {detail}" + (f"\n\nHint: {hint}" if hint else "")


def test_connection(client, model: str) -> list[tuple[str, bool, str]]:
    """Three quick checks: list models, a plain reply, and a reply that uses a tool."""
    results = []
    try:
        names = sorted(m.id.replace("models/", "") for m in client.models.list())
        flash = [n for n in names if "flash" in n] or names
        results.append(("Models your key can use", True, ", ".join(flash[:15])))
    except Exception as exc:
        results.append(("Models your key can use", False, describe_error(exc)))
    try:
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say OK"}])
        results.append((f"Plain reply from {model}", True, (r.choices[0].message.content or "").strip()[:80]))
    except Exception as exc:
        results.append((f"Plain reply from {model}", False, describe_error(exc)))
    try:
        tool = {"type": "function", "function": {
            "name": "check_stock", "description": "Stock of an item",
            "parameters": {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"]}}}
        r = client.chat.completions.create(model=model, tools=[tool],
                                           messages=[{"role": "user", "content": "Do we have milk?"}])
        calls = r.choices[0].message.tool_calls or []
        results.append(("Tool calling", bool(calls),
                        f"called {calls[0].function.name}({calls[0].function.arguments})" if calls
                        else "The model answered without calling the tool."))
    except Exception as exc:
        results.append(("Tool calling", False, describe_error(exc)))
    return results


def parse_json(text: str) -> dict:
    """Pull the JSON object out of a model reply, even if it is wrapped in ``` fences or prose."""
    if not text:
        raise ValueError("Empty reply from the model")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object in reply: {text[:200]}")
    return json.loads(cleaned[start:end + 1])


def _image_part(image: bytes, mime: str) -> dict:
    b64 = base64.b64encode(image).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


RECEIPT_PROMPT = """You read Dutch supermarket receipts (Albert Heijn, Jumbo, Lidl, ...).
Return ONLY a JSON object:
{"store": str|null, "date": "YYYY-MM-DD"|null, "total_eur": number|null,
 "lines": [{"name_on_receipt": str, "item_english": str, "quantity": number, "unit": str,
            "price_eur": number, "is_food": bool}]}
Rules:
- One entry per receipt line, including discount/bonus lines (negative price, is_food false).
- item_english: a short generic English name ("onion", "milk", "chicken", "egg"), singular.
- quantity and unit describe the AMOUNT BOUGHT: "AH HALFVOLLE MELK 1L" -> 1, "l";
  "2 x KIPFILET 300G" -> 600, "g"; "UIEN 1KG" -> 1, "kg"; "EIEREN 10 ST" -> 10, "pcs".
- price_eur is the line total as printed. total_eur is the receipt TOTAL / TOTAAL."""

SHELF_PROMPT = """You look at a photo of one shelf of a shared fridge or cupboard.
Return ONLY a JSON object:
{"items": [{"item_english": str, "amount": number, "unit": "pcs"|"g"|"ml", "confidence": "high"|"low",
            "note": str}]}
Rules:
- List food you can actually see. Do not guess hidden items.
- Count loose pieces (onions, eggs, tomatoes). For cartons, bottles and packs estimate what is left:
  a half-full 1 litre milk carton -> 500 ml. A closed 500 g pack of pasta -> 500 g.
- Mark confidence "low" when the item is partly hidden or the amount is a rough guess."""


@dataclass
class ReceiptResult:
    data: dict
    attempts: int
    check_passed: bool | None          # None when the receipt has no readable total
    check_message: str
    raw_replies: list[str] = field(default_factory=list)


def receipt_check(data: dict, tolerance: float = 0.05) -> tuple[bool | None, str]:
    """Do the line prices add up to the receipt total?"""
    total = data.get("total_eur")
    lines = data.get("lines") or []
    if total is None:
        return None, "No total found on the receipt, so the lines could not be checked."
    s = round(sum(float(l.get("price_eur") or 0) for l in lines), 2)
    diff = round(s - float(total), 2)
    if abs(diff) <= tolerance:
        return True, f"Lines add up to the total (EUR {s:.2f})."
    return False, (f"The line prices add up to EUR {s:.2f} but the receipt total is EUR {float(total):.2f} "
                   f"(difference EUR {diff:+.2f}).")


def read_receipt(image: bytes, mime: str = "image/jpeg", client=None, model: str | None = None,
                 max_attempts: int = 2) -> ReceiptResult:
    if client is None:
        client, model = get_client()
    messages = [{"role": "system", "content": RECEIPT_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": "Read this receipt."},
                                             _image_part(image, mime)]}]
    replies = []
    data, ok, msg = {}, None, ""
    for attempt in range(1, max_attempts + 1):
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0)
        text = resp.choices[0].message.content or ""
        replies.append(text)
        data = parse_json(text)
        ok, msg = receipt_check(data)
        if ok is not False or attempt == max_attempts:
            return ReceiptResult(data, attempt, ok, msg, replies)
        # Self-correction: tell the model exactly what does not add up and let it look again.
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": msg + " Look at the receipt again, fix the lines you "
                      "misread or missed, and return the full corrected JSON."}]
    return ReceiptResult(data, max_attempts, ok, msg, replies)


def read_shelf(image: bytes, mime: str = "image/jpeg", client=None, model: str | None = None) -> dict:
    if client is None:
        client, model = get_client()
    resp = client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": SHELF_PROMPT},
                  {"role": "user", "content": [{"type": "text", "text": "What is on this shelf?"},
                                               _image_part(image, mime)]}])
    return parse_json(resp.choices[0].message.content or "")
