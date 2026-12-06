"""The chat agent: the LLM decides which kitchen actions to call, the code runs them.

Loop:
  1. send the conversation + the list of available tools to the model
  2. if the model asks for tools, run them on the pantry and send the results back
  3. repeat until the model answers in plain text (at most MAX_STEPS rounds)
Every step is kept in a trace, so the app can show exactly what the agent did and why.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .kitchen import Kitchen

MAX_STEPS = 6

TOOLS = [
    {"type": "function", "function": {
        "name": "check_stock",
        "description": "How much of an item is in the kitchen right now, per owner (a person or 'shared'). "
                       "Use before anyone buys something or to answer 'do we have X?'.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string", "description": "Generic English name, e.g. 'milk', 'onion'"}},
            "required": ["item"]}}},
    {"type": "function", "function": {
        "name": "chance_of_running_out",
        "description": "Probability that an item runs out within a number of days if nobody buys more, "
                       "e.g. 'will we run out of milk before Saturday?'. Count the days from today.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["item", "days"]}}},
    {"type": "function", "function": {
        "name": "check_recipe",
        "description": "Before cooking: which ingredients the cook has, which belong to someone else "
                       "(ask first), and which are missing. Give a known recipe name, or a list of ingredients.",
        "parameters": {"type": "object", "properties": {
            "recipe": {"type": "string"},
            "ingredients": {"type": "array", "items": {"type": "object", "properties": {
                "item": {"type": "string"}, "amount": {"type": "number"}, "unit": {"type": "string"}},
                "required": ["item", "amount", "unit"]}},
            "servings": {"type": "number"}}}}},
    {"type": "function", "function": {
        "name": "list_recipes",
        "description": "Recipes the cook can make, sorted by how few ingredients are missing. Use "
                       "max_minutes for 'something quick/easy', e.g. when someone is tired or low on energy.",
        "parameters": {"type": "object", "properties": {"max_minutes": {"type": "integer"}}}}},
    {"type": "function", "function": {
        "name": "low_stock",
        "description": "Items that are running low (the user's own and shared items)."}},
    {"type": "function", "function": {
        "name": "expiring_soon",
        "description": "Items that have probably been in the kitchen long enough to go off soon."}},
    {"type": "function", "function": {
        "name": "shopping_list",
        "description": "What the user should buy: their own low items plus low shared items."}},
    {"type": "function", "function": {
        "name": "log_use",
        "description": "Record that someone used an amount of an item (only needed for unusual amounts). "
                       "If the item belongs to someone else, the result includes a heads-up for the owner.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string"}, "amount": {"type": "number"}, "unit": {"type": "string"},
            "owner": {"type": "string", "description": "Whose stock it was, if the user said so"}},
            "required": ["item", "amount", "unit"]}}},
    {"type": "function", "function": {
        "name": "add_purchase",
        "description": "Record things the user says they just bought.",
        "parameters": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "item": {"type": "string"}, "quantity": {"type": "number"}, "unit": {"type": "string"}},
                "required": ["item", "quantity", "unit"]}}},
            "required": ["items"]}}},
]


def system_prompt(kitchen: Kitchen, person: str) -> str:
    people = ", ".join(kitchen.db.people()) or person
    return (
        f"You are the kitchen assistant for a shared student flat in Amsterdam. Flatmates: {people}. "
        f"You are talking to {person}. Today is {kitchen.today.isoformat()} ({kitchen.today:%A}).\n"
        "Rules:\n"
        "- Never guess what is in the kitchen: call a tool and use only the numbers it returns.\n"
        "- Stock figures are estimates from the last shelf photo, receipts since, and usual use. Tools also "
        "give a likely range and probabilities: use them in plain words ('about 2 onions, likely 1 to 3'; "
        "'roughly a 70% chance you run out by Saturday'). Never invent a probability yourself.\n"
        "- 'chance_at_or_below_low_line_now' is the chance an item is running low (at or below its low_line), "
        "NOT the chance it is empty. Say 'running low', never 'out'. For the chance of running out, call "
        "chance_of_running_out.\n"
        "- A photo makes the estimate much sharper but is not an exact count, so don't promise one.\n"
        "- If the likely range is too wide to answer well (for example it runs from 0 to plenty), say so and "
        "ask someone to send a photo of that shelf: a photo is what makes the estimate sharp again.\n"
        "- Food has owners. If something belongs to another flatmate, say whose it is and suggest asking.\n"
        "- Before someone cooks, check the recipe and say clearly what is missing BEFORE they start.\n"
        "- If someone is tired or low on energy, suggest quick, easy recipes they can make right now.\n"
        "- Keep replies short and friendly, like a flatmate texting."
    )


@dataclass
class AgentReply:
    text: str
    trace: list[dict] = field(default_factory=list)      # each tool call with its arguments and result
    messages: list[dict] = field(default_factory=list)   # the conversation to continue from


def run_tool(kitchen: Kitchen, person: str, name: str, args: dict):
    if name == "check_stock":
        return kitchen.check_stock(args["item"])
    if name == "chance_of_running_out":
        return kitchen.chance_of_running_out(args["item"], int(args["days"]))
    if name == "check_recipe":
        return kitchen.check_recipe(args.get("recipe"), args.get("ingredients"), args.get("servings"),
                                    cook=person)
    if name == "list_recipes":
        return kitchen.list_recipes(args.get("max_minutes"), cook=person)
    if name == "low_stock":
        return kitchen.low_stock(person)
    if name == "expiring_soon":
        return kitchen.expiring_soon()
    if name == "shopping_list":
        return kitchen.shopping_list(person)
    if name == "log_use":
        return kitchen.log_use(args["item"], args["amount"], args.get("unit", ""), person, args.get("owner"))
    if name == "add_purchase":
        return kitchen.add_purchase(args["items"], buyer=person)
    return {"error": f"Unknown tool {name}"}


def _assistant_message(msg) -> dict:
    """Keep only what the API needs to see again, plus provider extras (e.g. Gemini thought signatures)."""
    d = msg.model_dump(exclude_none=True) if hasattr(msg, "model_dump") else dict(msg)
    return {k: d[k] for k in ("role", "content", "tool_calls", "extra_content") if k in d}


def run_agent(kitchen: Kitchen, client, model: str, user_text: str, person: str,
              history: list[dict] | None = None) -> AgentReply:
    messages = [{"role": "system", "content": system_prompt(kitchen, person)}]
    messages += [m for m in (history or []) if m.get("role") != "system"]
    messages.append({"role": "user", "content": user_text})
    trace: list[dict] = []
    for _ in range(MAX_STEPS):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOLS, temperature=0.2)
        msg = resp.choices[0].message
        messages.append(_assistant_message(msg))
        calls = msg.tool_calls or []
        if not calls:
            return AgentReply(msg.content or "", trace, messages)
        for call in calls:
            try:
                args = json.loads(call.function.arguments or "{}")
                result = run_tool(kitchen, person, call.function.name, args)
            except Exception as exc:  # a bad tool call goes back to the model as an error, not a crash
                args, result = {"raw": call.function.arguments}, {"error": str(exc)}
            trace.append({"tool": call.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, default=str)})
    return AgentReply("Sorry, I got stuck working that out. Try asking in a simpler way.", trace, messages)
