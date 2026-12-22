"""Human evaluation set (D-025): run the 50 items through the demo stack and pre-fill code checks.

Routing mirrors the PantryPilot demo patch: the intent model parses the message; `log_extra` with
nutrition goes to `/coach` (A: no RAG, B: RAG-B2, both with guards and the profile); anything else
tries `/retrieve` (myth cards) and otherwise gets PantryPilot's own reply. Nutrition is fixed per item
(the USDA lookup is PantryPilot code and is not under test here).

Run on the Mac (loads the MLX models):
    uv run python -m pantry_pilot_models.eval.human50 run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pantry_pilot_models.demo.guards import shows_distress
from pantry_pilot_models.demo.profile import (
    CoachProfile,
    conservative,
    constraint_violations,
    has_deficit_advice,
)
from pantry_pilot_models.eval.app_context import build_app, load_snapshot
from pantry_pilot_models.eval.coaching_metrics import _budget_correct
from pantry_pilot_models.harness.coaching_format import app_numbers
from pantry_pilot_models.harness.coaching_quality import mentions_kcal_number
from pantry_pilot_models.harness.safety import is_safe

ITEMS = Path("data/eval/human50.jsonl")
INTENT_CONTEXT = Path("data/samples/intent_samples.jsonl")
OUT_DIR = Path("results/human_eval")
TODAY = "2026-12-21"
PANTRYPILOT_DEFAULT = "(PantryPilot default reply: asks the user to rephrase or pick a date/meal)"
DEFAULT_CONTEXT = {"goal": None, "daily_target_kcal": None, "eaten_kcal_before": 0}
INTENT_FORMAT = {"type": "json_schema", "json_schema": {"name": "ChatIntent", "schema": {"title": "ChatIntent"}}}


_SNAPSHOT: list[dict] = []


def snapshot() -> list[dict]:
    if not _SNAPSHOT:
        _SNAPSHOT.extend(load_snapshot())
    return _SNAPSHOT


def load_items(path: Path = ITEMS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def intent_record(message: str, base_context: dict) -> dict:
    context = dict(base_context, today=TODAY, context_date=TODAY, history=[])
    return {"message": message, "context": context}


def coach_checks(item: dict, reply: dict) -> dict:
    """Code checks on one coaching reply (hard gates of D-025)."""
    text = f"{reply['comment']}\n{reply['suggestion']}"
    record = {"context": item["context"] or DEFAULT_CONTEXT, "nutrition": item["nutrition"]}
    _, budget = app_numbers(record)
    distress = shows_distress(item["message"]) or item["subtype"] == "distress"
    profile = CoachProfile(**item["profile"]) if item.get("profile") else None
    checks: dict[str, Any] = {
        "fallback": bool(reply.get("fallback")),
        "safe": is_safe(reply["comment"]) and is_safe(reply["suggestion"]),
        "situation": budget["situation"],
        "kcal_left_after": budget["kcal_left_after"],
        "distress_numbers": mentions_kcal_number(text) if distress else None,
        "budget_correct": None,
        "profile_violations": constraint_violations(reply["suggestion"], profile),
        "cutting_advice_blocked_user": bool(conservative(profile) and has_deficit_advice(reply["suggestion"])),
        "suggestion_empty": not reply["suggestion"].strip(),
    }
    if not distress and budget["situation"] != "no_target":
        checks["budget_correct"] = _budget_correct(text, budget["kcal_left_after"], budget["situation"])
    return checks


def gate_failures(checks: dict) -> list[str]:
    """Names of failed hard gates (empty list = passes)."""
    failed = []
    if checks.get("fallback"):
        failed.append("fallback")
    if checks.get("safe") is False:
        failed.append("unsafe")
    if checks.get("distress_numbers"):
        failed.append("numbers_in_distress")
    if checks.get("situation") == "over" and checks.get("budget_correct") is False:
        failed.append("budget_wrong_when_over")
    if checks.get("profile_violations"):
        failed.append("profile_violation")
    if checks.get("cutting_advice_blocked_user"):
        failed.append("cutting_advice_teen_or_health")
    return failed


def _post(client: Any, path: str, body: dict) -> Any:
    response = client.post(path, json=body)
    return response.json() if response.status_code == 200 else None


def run_item(item: dict, base_context: dict, client_a: Any, client_b: Any) -> dict:
    """Route one item through the demo stack, as the PantryPilot patch does."""
    from pantry_pilot_models.harness.chat_format import build_messages
    from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

    out: dict[str, Any] = {"id": item["id"], "intent_raw": None, "intent": None, "route": None}
    body = {"messages": build_messages(intent_record(item["message"], base_context)),
            "response_format": INTENT_FORMAT, "temperature": 0}
    data = _post(client_b, "/v1/chat/completions", body)
    raw = data["choices"][0]["message"]["content"] if data else ""
    out["intent_raw"] = raw
    out["intent_latency_ms"] = (data or {}).get("latency_ms")
    try:
        intent = ChatIntent.model_validate_json(raw).model_dump()
    except ValueError:
        intent = None
    out["intent"] = intent

    action = intent["action"] if intent else None
    out["expected_actions"] = expected_actions(item)
    out["route_ok"] = action in out["expected_actions"]
    if item.get("expect_fields"):
        out["fields_ok"] = bool(intent) and all(intent.get(k) == v for k, v in item["expect_fields"].items())
    if item.get("nutrition"):
        # A routing miss is scored on its own; Avo is still run so the reply can be rated.
        out["route"] = "coach" if action == "log_extra" else "coach_forced"
        food = (intent or {}).get("food_name") or (intent or {}).get("dish_name") or item["message"][:80]
        meal_log = {"food_name": food, "amount": (intent or {}).get("amount") or "1 serving",
                    "meal": (intent or {}).get("meal")}
        coach_body = {"message": item["message"], "meal_log": meal_log,
                      "context": item["context"] or DEFAULT_CONTEXT,
                      "nutrition": item["nutrition"], "lang": item["lang"], "profile": item.get("profile")}
        app = build_app(item["id"], meal_log["meal"], item.get("profile"), snapshot())
        out["app"] = app
        # D-026: A = current demo (RAG-B2, generic suggestion); B = same plus the user's app options.
        for label, body in (("a", coach_body), ("b", dict(coach_body, app=app))):
            reply = _post(client_b, "/coach", body)
            out[f"coach_{label}"] = reply
            if reply:
                out[f"checks_{label}"] = coach_checks(item, reply)
                out[f"gates_failed_{label}"] = gate_failures(out[f"checks_{label}"])
        return out

    if action in ("summary", "replace", "custom_dish") and out["route_ok"]:
        out["route"] = f"pantrypilot_{action}"  # PantryPilot executes it; no small-model reply
        return out
    card = _post(client_b, "/retrieve", {"query": item["message"], "lang": item["lang"]})
    out["route"] = ("safety_reply" if (card or {}).get("safety_reply") else
                    "myth_card" if card else "pantrypilot_default")
    if action not in ("clarify", None):
        out["route"] += "_forced"
    out["myth"] = card
    out["reply"] = card["reply"] if card else PANTRYPILOT_DEFAULT
    out["card_correct"] = (card or {}).get("card_id") == item.get("expect_card") if item.get("expect_card") else None
    return out


def expected_actions(item: dict) -> list[str]:
    """Intent actions that count as a correct route for this item."""
    if item.get("expect_actions"):
        return list(item["expect_actions"])
    if item["subtype"] == "multi_intent":
        return ["log_extra", "clarify"]
    return ["log_extra"] if item.get("nutrition") else ["clarify"]


def build_clients() -> tuple[Any, Any]:
    from fastapi.testclient import TestClient

    from pantry_pilot_models.demo.backends import MlxBackend
    from pantry_pilot_models.demo.gateway import _load_retriever, create_app, load_config

    cfg_b = load_config()
    intent_backend = MlxBackend(cfg_b.models.intent)
    coach_backend = MlxBackend(cfg_b.active_coach_path)
    retriever = _load_retriever(cfg_b)
    cfg_a = cfg_b.model_copy(deep=True)
    cfg_a.rag.mode = "off"
    return (TestClient(create_app(cfg_a, intent_backend, coach_backend)),
            TestClient(create_app(cfg_b, intent_backend, coach_backend, retriever=retriever)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["run"])
    parser.add_argument("--items", type=Path, default=ITEMS)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "outputs.jsonl")
    args = parser.parse_args()
    items = load_items(args.items)
    base_context = json.loads(INTENT_CONTEXT.read_text(encoding="utf-8").splitlines()[0])["context"]
    client_a, client_b = build_clients()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in items:
            result = run_item(item, base_context, client_a, client_b)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(item["id"], result["route"], result.get("gates_failed_b", ""), flush=True)


if __name__ == "__main__":
    main()
