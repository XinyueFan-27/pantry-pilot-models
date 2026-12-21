"""Deterministic guard on the intent model's output (D-027).

Two rules, both things PantryPilot would refuse anyway, so the user gets a question instead of an
action on a guess:
- output that is not a valid ChatIntent becomes `clarify`;
- `replace` with a recipe_id that is neither in the request's catalog nor in today's meals is
  snapped to the one catalog id whose name contains all its words ("medlineplus:tuna-bean-melt"
  -> "fitness:tuna-bean-melt"); with no single such id it becomes `clarify` (the test set's most
  common clarify miss: invented ids like "shrimp_tacos").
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
    return text, None
