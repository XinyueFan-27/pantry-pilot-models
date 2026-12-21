"""Deterministic guard on the intent model's output (D-027).

Two rules, both things PantryPilot would refuse anyway, so the user gets a question instead of an
action on a guess:
- output that is not a valid ChatIntent becomes `clarify`;
- `replace` with a recipe_id that is neither in the request's catalog nor in today's meals is
  snapped to the one catalog id whose name contains all its words ("medlineplus:tuna-bean-melt"
  -> "fitness:tuna-bean-melt"); with no single such id it becomes `clarify` (the test set's most
  common clarify miss: invented ids like "shrimp_tacos").
- `custom_dish` in English takes its dish name from the user's own words: a name with words the
  message does not contain (a catalog slug like "stir-fried-beef-and-potatoes" for "tomato egg
  stir-fry"), or one shorter than the dish phrase in the message ("stir fry" for "tomato and egg
  stir fry"), is replaced by that phrase. Chinese messages are left to the model.
"""

from __future__ import annotations

import json
import re

from pantry_pilot_models.harness.rewards import parse_intent
from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

def _clarify_json(intent: ChatIntent | None) -> str:
    fields = {name: None for name in ChatIntent.model_fields}
    fields["action"] = "clarify"
    if intent is not None:
        fields["date"] = str(intent.date) if intent.date else None
    return json.dumps(fields, ensure_ascii=False)


def allowed_ids(user_content: str) -> set[str] | None:
    """Recipe ids the request shows (catalog and current meals), or None if not readable."""
    try:
        context = json.loads(user_content)
    except (TypeError, ValueError):
        return None
    if not isinstance(context, dict) or "catalog" not in context:
        return None
    ids = {str(r.get("id")) for r in context.get("catalog") or [] if isinstance(r, dict)}
    ids |= {str(m.get("recipe_id")) for m in context.get("current_meals") or []
            if isinstance(m, dict) and m.get("recipe_id")}
    return ids


def _slug_words(recipe_id: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", recipe_id.lower().split(":")[-1]) if w}


def snap_recipe(recipe_id: str, ids: set[str]) -> str | None:
    """The single allowed id whose name holds every word of `recipe_id`, else None."""
    words = _slug_words(recipe_id)
    matches = [i for i in ids if words and words <= _slug_words(i)]
    return matches[0] if len(matches) == 1 else None


_CJK = re.compile(r"[\u4e00-\u9fff]")
_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so)[,\s]+)?(?:avo[,\s]+)?(?:please\s+)?"
    r"(?:(?:can|could|may)\s+i\s+(?:please\s+)?(?:have|get|eat|do)"
    r"|i(?:'d|\s+would)?\s+(?:really\s+)?(?:want|like|love)(?:\s+to\s+(?:have|eat))?"
    r"|i(?:'m|\s+am)\s+(?:craving|in\s+the\s+mood\s+for)"
    r"|(?:let'?s|lets)\s+(?:have|do)|(?:make|cook)(?:\s+me)?|add)\s+",
    re.I)
_TAIL = re.compile(
    r"\s+(?:(?:for|at|as)\s+(?:my\s+)?(?:breakfast|lunch|dinner|supper)"
    r"|tonight|today|tomorrow|this\s+(?:morning|afternoon|evening)|instead|please|now)\b.*$",
    re.I)


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def dish_phrase(message: str) -> str | None:
    """The dish named in an English request ("Can I have beef wellington for dinner?" -> "beef
    wellington"), or None when the message does not start with a known request phrase."""
    text = message.strip().rstrip("?.!")
    lead = _LEAD.match(text)
    if not lead:
        return None
    rest = re.sub(r"^(?:a|an|some|the)\s+", "", text[lead.end():].strip(), flags=re.I)
    rest = _TAIL.sub("", rest).strip(" ,")
    return rest if 0 < len(_words(rest)) <= 8 else None


def fix_dish_name(dish_name: str, message: str) -> str | None:
    """A better dish name from the message, or None to keep the model's."""
    if not message or _CJK.search(message):
        return None
    phrase = dish_phrase(message)
    said = set(_words(message))
    name = _words(dish_name.split(":")[-1])
    if phrase is None:
        return None
    if not name or not set(name) <= said or len(_words(phrase)) > len(name):
        return phrase if phrase.lower() != dish_name.lower() else None
    return None


def _message(user_content: str) -> str:
    try:
        context = json.loads(user_content)
    except (TypeError, ValueError):
        return ""
    return str(context.get("message") or "") if isinstance(context, dict) else ""


def guard_intent(text: str, user_content: str) -> tuple[str, str | None]:
    """Return (text to send, reason it was changed or None)."""
    intent = parse_intent(text)
    if intent is None:
        return _clarify_json(None), "invalid"
    if intent.action == "replace" and intent.recipe_id:
        ids = allowed_ids(user_content)
        if ids is not None and intent.recipe_id not in ids:
            snapped = snap_recipe(intent.recipe_id, ids)
            if snapped is not None:
                payload = json.loads(text)
                payload["recipe_id"] = snapped
                return json.dumps(payload, ensure_ascii=False), "snapped_recipe"
            return _clarify_json(intent), "unknown_recipe"
    if intent.action == "custom_dish" and intent.dish_name:
        better = fix_dish_name(intent.dish_name, _message(user_content))
        if better is not None:
            payload = json.loads(text)
            payload["dish_name"] = better
            return json.dumps(payload, ensure_ascii=False), "dish_from_message"
    return text, None
