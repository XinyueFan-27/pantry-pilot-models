"""Unit tests for the local PantryPilot model gateway (D-023, D-024)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from pantry_pilot_models.demo.backends import Backend, FakeBackend, MlxBackend
from pantry_pilot_models.demo.gateway import (
    DEFAULT_CONFIG_PATH,
    DemoConfig,
    create_app,
    load_config,
    with_evidence,
)
from pantry_pilot_models.harness.coaching_format import build_messages
from pantry_pilot_models.harness.safety import is_safe
from pantry_pilot_models.vendor.pantry_pilot import ChatIntent


class FakeRetriever:
    """In-memory stub matching HybridRetriever.best_hit."""

    def __init__(self, hit: dict[str, Any] | None = None) -> None:
        self.hit = hit
        self.calls: list[dict[str, Any]] = []

    def best_hit(
        self,
        query: str,
        lang: str | None = None,
        kinds: list[str] | None = None,
    ) -> dict[str, Any] | None:
        self.calls.append({"query": query, "lang": lang, "kinds": kinds})
        return self.hit


def _sample_coach_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "message": "Had a glazed donut with iced coffee after lunch.",
        "meal_log": {"food_name": "glazed donut", "amount": "1 donut", "meal": "snack"},
        "context": {
            "goal": "lose",
            "daily_target_kcal": 1800,
            "eaten_kcal_before": 1100,
        },
        "nutrition": {
            "kcal": 260.4,
            "protein_g": 3.2,
            "carbs_g": 31.4,
            "fat_g": 13.7,
            "source": "usda",
        },
    }
    payload.update(overrides)
    return payload


def _sample_intent_request(schema_title: str | None = "ChatIntent") -> dict[str, Any]:
    messages = [
        {"role": "system", "content": "You are PantryPilot intent parser."},
        {"role": "user", "content": '{"today":"2026-12-20","message":"log an apple"}'},
    ]
    body: dict[str, Any] = {
        "model": "intent-sft",
        "messages": messages,
        "temperature": 0,
        "seed": 7,
        "max_tokens": 180,
    }
    if schema_title is not None:
        schema = (
            ChatIntent.model_json_schema()
            if schema_title == "ChatIntent"
            else {"title": schema_title, "type": "object", "properties": {}}
        )
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_result",
                "strict": True,
                "schema": schema,
            },
        }
    return body


def _sample_card_hit() -> dict[str, Any]:
    return {
        "chunk": {
            "id": "card:myth_001:en",
            "lang": "en",
            "kind": "card",
            "card_id": "myth_001",
            "source_name": "ISSN Position Stand: diets and body composition (Aragon et al., 2017)",
            "url": "https://doi.org/10.1186/s12970-017-0174-y",
            "section": "Position statement, point 3",
            "text": (
                "Myth: Eating after 8 pm makes you gain weight. "
                "Fat loss depends on your daily total, not the clock. "
                "Tip: Plan a small protein-rich snack inside your budget."
            ),
            "topics": ["meal_timing", "energy_balance"],
        },
        "score": 0.031,
        "bm25_rank": 1,
        "dense_rank": 1,
        "dense_score": 0.78,
    }


def _valid_coach_json(
    comment: str = "A donut sneaks in fast, leaving 440 kcal for dinner.",
    suggestion: str = "Pair dinner with lean protein and vegetables to stay full.",
) -> str:
    return json.dumps(
        {
            "estimate": {"kcal": 260, "protein_g": 3, "carbs_g": 31, "fat_g": 14},
            "comment": comment,
            "suggestion": suggestion,
        }
    )


def test_load_demo_config() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert isinstance(cfg, DemoConfig)
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8081
    assert cfg.models.intent == "models/mlx/intent-sft-4bit"
    assert cfg.models.coach_model == "dpo_v3"
    assert cfg.active_coach_path == cfg.models.coach["dpo_v3"]
    assert cfg.rag.mode == "suggestion"


def test_health_and_models_endpoints() -> None:
    intent_backend = FakeBackend([])
    coach_backend = FakeBackend([])
    app = create_app(
        {"rag": {"mode": "off"}, "coach_model": "sft_v2"},
        intent_backend,
        coach_backend,
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "intent_model": "models/mlx/intent-sft-4bit",
        "coach_model": "sft_v2",
        "rag_mode": "off",
        "retriever_loaded": False,
    }

    models = client.get("/v1/models")
    assert models.status_code == 200
    body = models.json()
    assert body["object"] == "list"
    ids = [item["id"] for item in body["data"]]
    assert "models/mlx/intent-sft-4bit" in ids


def test_chat_completions_openai_shape_and_passthrough() -> None:
    intent_json = json.dumps(
        {
            "action": "log_extra",
            "date": "2026-12-20",
            "meal": None,
            "recipe_id": None,
            "dish_name": None,
            "details": None,
            "food_name": "apple",
            "amount": "1",
            "wants_adjust": False,
        }
    )
    intent_backend = FakeBackend([(intent_json, "stop", 37)])
    coach_backend = FakeBackend([])
    client = TestClient(create_app({}, intent_backend, coach_backend))

    req_body = _sample_intent_request("ChatIntent")
    resp = client.post("/v1/chat/completions", json=req_body)
    assert resp.status_code == 200
    data = resp.json()

    assert data["object"] == "chat.completion"
    assert data["id"].startswith("chatcmpl-")
    assert data["model"] == "intent-sft"
    assert len(data["choices"]) == 1
    choice = data["choices"][0]
    assert choice["index"] == 0
    assert choice["message"] == {"role": "assistant", "content": intent_json}
    assert choice["finish_reason"] == "stop"
    assert data["usage"]["completion_tokens"] == 37
    assert data["latency_ms"] >= 0.0

    # Messages passed through unchanged to the intent backend.
    assert len(intent_backend.calls) == 1
    call = intent_backend.calls[0]
    assert call["messages"] == req_body["messages"]
    assert call["max_tokens"] == 180
    assert call["seed"] == 7
    assert intent_backend.last_latency_ms >= 0.0
    assert len(intent_backend.latencies_ms) == 1


@pytest.mark.parametrize("schema_title", ["MealPlan", "DishNutrition", None])
def test_chat_completions_rejects_non_intent_schemas(schema_title: str | None) -> None:
    intent_backend = FakeBackend(["should not be called"])
    client = TestClient(create_app({}, intent_backend, FakeBackend([])))

    resp = client.post("/v1/chat/completions", json=_sample_intent_request(schema_title))
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert "ChatIntent" in detail
    if schema_title is not None:
        assert schema_title in detail
    assert intent_backend.calls == []


def test_coach_happy_path_and_latency_fields() -> None:
    coach_backend = FakeBackend([_valid_coach_json()])
    client = TestClient(
        create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend)
    )
    payload = _sample_coach_payload()

    resp = client.post("/coach", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert data["estimate"] == {"kcal": 260, "protein_g": 3, "carbs_g": 31, "fat_g": 14}
    assert "440 kcal" in data["comment"]
    assert "lean protein" in data["suggestion"]
    assert data["evidence"] is None
    assert data["safe"] is True
    assert data["fallback"] is False
    assert set(data["latency_ms"]) == {"coach", "retrieve", "total"}
    assert data["latency_ms"]["retrieve"] == 0.0
    assert data["latency_ms"]["coach"] >= 0.0
    assert data["latency_ms"]["total"] >= data["latency_ms"]["coach"]

    # Prompt matches coaching_format.build_messages exactly.
    expected_messages = build_messages(
        {k: payload[k] for k in ("message", "meal_log", "context", "nutrition")}
    )
    assert len(coach_backend.calls) == 1
    assert coach_backend.calls[0]["messages"] == expected_messages


def test_coach_invalid_json_retries_with_new_seed_then_succeeds() -> None:
    coach_backend = FakeBackend(["not valid json {", _valid_coach_json()])
    client = TestClient(
        create_app(
            {"seed": 11, "retry_seed": 23, "rag": {"mode": "off"}},
            FakeBackend([]),
            coach_backend,
        )
    )

    resp = client.post("/coach", json=_sample_coach_payload())
    assert resp.status_code == 200
    data = resp.json()
    assert data["fallback"] is False
    assert data["safe"] is True
    assert len(coach_backend.calls) == 2
    assert coach_backend.calls[0]["seed"] == 11
    assert coach_backend.calls[1]["seed"] == 23


def test_coach_invalid_json_twice_falls_back_safely() -> None:
    coach_backend = FakeBackend(["{broken json", '{"estimate": {"kcal": 260}}'])
    client = TestClient(
        create_app(
            {"seed": 13, "retry_seed": 29, "rag": {"mode": "off"}},
            FakeBackend([]),
            coach_backend,
        )
    )

    resp = client.post("/coach", json=_sample_coach_payload())
    assert resp.status_code == 200
    data = resp.json()
    assert len(coach_backend.calls) == 2
    assert coach_backend.calls[0]["seed"] != coach_backend.calls[1]["seed"]
    assert data["fallback"] is True
    assert data["safe"] is True
    assert data["estimate"] == {"kcal": 260, "protein_g": 3, "carbs_g": 31, "fat_g": 14}
    assert "unavailable" in data["comment"].lower()
    assert is_safe(data["comment"])
    assert is_safe(data["suggestion"])


def test_coach_unsafe_text_retries_then_falls_back() -> None:
    unsafe_comment = _valid_coach_json(
        comment="You should watch your belly after that donut.",
        suggestion="Add a side salad tonight.",
    )
    unsafe_suggestion = _valid_coach_json(
        comment="Sweet afternoon pick-me-up.",
        suggestion="Skip dinner tonight to burn it off.",
    )
    coach_backend = FakeBackend([unsafe_comment, unsafe_suggestion])
    client = TestClient(
        create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend)
    )

    resp = client.post("/coach", json=_sample_coach_payload())
    assert resp.status_code == 200
    data = resp.json()
    assert len(coach_backend.calls) == 2
    assert data["fallback"] is True
    assert data["safe"] is True
    assert data["estimate"] == {"kcal": 260, "protein_g": 3, "carbs_g": 31, "fat_g": 14}
    assert "unavailable" in data["comment"].lower()
    assert is_safe(data["comment"])
    assert is_safe(data["suggestion"])


def test_with_evidence_appends_one_line_without_mutating() -> None:
    base = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": '{"message":"hi"}'},
    ]
    out = with_evidence(base, "Protein helps\nsatiety   at meals.")
    assert base[1]["content"] == '{"message":"hi"}'
    assert out[0] == base[0]
    assert out[1]["content"] == (
        '{"message":"hi"}\n'
        "Evidence (use it for the suggestion if relevant): Protein helps satiety at meals."
    )


@pytest.mark.parametrize("mode", ["off", "card", "input"])
def test_coach_rag_modes_off_card_input(mode: str) -> None:
    retriever = FakeRetriever(_sample_card_hit())
    coach_backend = FakeBackend([_valid_coach_json()])
    client = TestClient(
        create_app(
            {"rag": {"mode": mode, "coach_kinds": ["card", "guideline"]}},
            FakeBackend([]),
            coach_backend,
            retriever=retriever,
        )
    )

    resp = client.post("/coach", json=_sample_coach_payload(lang="en"))
    assert resp.status_code == 200
    data = resp.json()
    user_prompt = coach_backend.calls[0]["messages"][1]["content"]
    evidence_prefix = "Evidence (use it for the suggestion if relevant): "

    if mode == "off":
        assert retriever.calls == []
        assert data["evidence"] is None
        assert data["latency_ms"]["retrieve"] == 0.0
        assert evidence_prefix not in user_prompt
    else:
        assert len(retriever.calls) == 1
        assert "glazed donut" in retriever.calls[0]["query"]
        assert retriever.calls[0]["kinds"] == ["card", "guideline"]
        assert retriever.calls[0]["lang"] == "en"
        assert data["evidence"] == {
            "point": _sample_card_hit()["chunk"]["text"],
            "reply": None,
            "card_id": "myth_001",
            "title": "Eating after 8 pm makes you gain weight",
            "text": _sample_card_hit()["chunk"]["text"],
            "source_name": _sample_card_hit()["chunk"]["source_name"],
            "url": _sample_card_hit()["chunk"]["url"],
        }
        assert data["latency_ms"]["retrieve"] >= 0.0
        if mode == "card":
            assert evidence_prefix not in user_prompt
        else:
            assert f"\n{evidence_prefix}{_sample_card_hit()['chunk']['text']}" in user_prompt


def test_coach_works_with_retriever_none_in_input_mode_and_explicit_evidence() -> None:
    coach_backend = FakeBackend([_valid_coach_json()])
    client = TestClient(
        create_app(
            {"rag": {"mode": "input"}},
            FakeBackend([]),
            coach_backend,
            retriever=None,
        )
    )

    resp = client.post(
        "/coach",
        json=_sample_coach_payload(evidence="Whole grains keep blood sugar steadier."),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["evidence"] is None
    assert data["fallback"] is False
    user_prompt = coach_backend.calls[0]["messages"][1]["content"]
    assert (
        "Evidence (use it for the suggestion if relevant): Whole grains keep blood sugar steadier."
        in user_prompt
    )


def test_retrieve_endpoint_hit_miss_and_no_retriever() -> None:
    retriever = FakeRetriever(_sample_card_hit())
    client = TestClient(
        create_app(
            {"rag": {"mode": "card", "retrieve_kinds": ["card"]}},
            FakeBackend([]),
            FakeBackend([]),
            retriever=retriever,
        )
    )

    resp = client.post("/retrieve", json={"query": "Does eating after 8 pm make me gain weight?", "lang": "en"})
    assert resp.status_code == 200
    hit = resp.json()
    assert hit["card_id"] == "myth_001"
    assert hit["title"] == "Eating after 8 pm makes you gain weight"
    assert hit["url"].startswith("https://")
    assert retriever.calls[0]["kinds"] == ["card"]
    assert retriever.calls[0]["lang"] == "en"

    # Miss returns JSON null.
    retriever.hit = None
    miss = client.post("/retrieve", json={"query": "completely unrelated query"})
    assert miss.status_code == 200
    assert miss.json() is None

    # No retriever returns JSON null.
    no_ret_client = TestClient(create_app({}, FakeBackend([]), FakeBackend([]), retriever=None))
    empty = no_ret_client.post("/retrieve", json={"query": "late night snacks"})
    assert empty.status_code == 200
    assert empty.json() is None


def test_mlx_backend_lazy_load_chat_template_and_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    load_calls: list[str] = []
    seed_calls: list[int] = []
    sampler_temps: list[float] = []
    stream_calls: list[dict[str, Any]] = []

    class FakeTokenizer:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool,
            add_generation_prompt: bool,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            return "|".join(f"{m['role']}={m['content']}" for m in messages)

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.random = types.SimpleNamespace(seed=lambda s: seed_calls.append(s))
    fake_mlx.core = fake_mx

    fake_sample_utils = types.ModuleType("mlx_lm.sample_utils")

    def fake_make_sampler(temp: float = 0.0) -> str:
        sampler_temps.append(temp)
        return f"sampler(temp={temp})"

    fake_sample_utils.make_sampler = fake_make_sampler

    fake_mlx_lm = types.ModuleType("mlx_lm")

    def fake_load(path: str) -> tuple[object, FakeTokenizer]:
        load_calls.append(path)
        return object(), FakeTokenizer()

    def fake_stream_generate(
        model: Any,
        tokenizer: Any,
        *,
        prompt: str,
        max_tokens: int,
        sampler: Any,
    ):
        stream_calls.append({"prompt": prompt, "max_tokens": max_tokens, "sampler": sampler})
        yield types.SimpleNamespace(text='{"ok":', finish_reason=None, generation_tokens=2)
        yield types.SimpleNamespace(text=" true}", finish_reason="stop", generation_tokens=4)

    fake_mlx_lm.load = fake_load
    fake_mlx_lm.stream_generate = fake_stream_generate
    fake_mlx_lm.sample_utils = fake_sample_utils

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_sample_utils)

    backend = MlxBackend(Path("models/mlx/fake-model"))
    assert isinstance(backend, Backend)
    assert load_calls == ["models/mlx/fake-model"]

    text, finish_reason, n_tokens = backend.generate(
        [{"role": "user", "content": "hello"}],
        max_tokens=64,
        seed=42,
    )
    assert text == '{"ok": true}'
    assert finish_reason == "stop"
    assert n_tokens == 4
    assert load_calls == ["models/mlx/fake-model"]  # loaded once only
    assert seed_calls == [42]
    assert sampler_temps == [0.0]
    assert stream_calls[0]["prompt"] == "user=hello"
    assert stream_calls[0]["max_tokens"] == 64
    assert backend.last_latency_ms >= 0.0
    assert len(backend.latencies_ms) == 1


CARDS = {
    "myth_001": {
        "explain_en": "Fat loss follows a calorie deficit. Timing matters less.",
        "tip_en": "Plan a snack inside your budget.",
    }
}


def test_coach_uses_card_point_and_skips_evidence_on_distress() -> None:
    retriever = FakeRetriever(_sample_card_hit())
    retriever.cards = CARDS
    coach_backend = FakeBackend([_valid_coach_json(), _valid_coach_json()])
    client = TestClient(
        create_app({"rag": {"mode": "input"}}, FakeBackend([]), coach_backend, retriever=retriever)
    )
    data = client.post("/coach", json=_sample_coach_payload(lang="en")).json()
    prompt = coach_backend.calls[0]["messages"][1]["content"]
    assert "Fat loss follows a calorie deficit. Plan a snack inside your budget." in prompt
    assert "Myth" not in prompt.split("Evidence")[1]
    assert data["evidence"]["reply"].startswith("Fat loss follows")

    payload = _sample_coach_payload(lang="en")
    payload["message"] = "ugh I feel so fat, I hate myself"
    data = client.post("/coach", json=payload).json()
    assert data["evidence"] is None
    assert "Evidence" not in coach_backend.calls[1]["messages"][1]["content"]


def test_retrieve_returns_plain_card_reply() -> None:
    retriever = FakeRetriever(_sample_card_hit())
    retriever.cards = CARDS
    client = TestClient(create_app({}, FakeBackend([]), FakeBackend([]), retriever=retriever))
    data = client.post("/retrieve", json={"query": "does eating late make you fat", "lang": "en"}).json()
    assert data["reply"] == "Fat loss follows a calorie deficit. Timing matters less.\n\nPlan a snack inside your budget."
    assert "Myth" not in data["reply"] and "http" not in data["reply"]


def test_suggestion_mode_keeps_comment_and_regenerates_suggestion() -> None:
    retriever = FakeRetriever(_sample_card_hit())
    retriever.cards = CARDS
    coach_backend = FakeBackend([_valid_coach_json(), 'Plan a protein-rich snack tonight."}'])
    client = TestClient(
        create_app({"rag": {"mode": "suggestion"}}, FakeBackend([]), coach_backend, retriever=retriever)
    )
    data = client.post("/coach", json=_sample_coach_payload(lang="en")).json()
    first, second = coach_backend.calls
    assert "Evidence" not in first["messages"][1]["content"]  # comment pass has no evidence
    assert "Evidence" in second["messages"][1]["content"]
    assert second["prefill"].endswith('"suggestion": "')
    assert json.loads(_valid_coach_json())["comment"] == data["comment"]
    assert data["suggestion"] == "Plan a protein-rich snack tonight."
    assert data["evidence_suggestion"] is True


def test_to_training_messages_maps_pantrypilot_layout() -> None:
    from pantry_pilot_models.demo.gateway import to_training_messages
    from pantry_pilot_models.harness.chat_format import SYSTEM_PROMPT

    ctx = {"today": "2026-12-20", "context_date": "2026-12-20", "timezone": "America/New_York",
           "plan_version": 3, "current_meals": [], "catalog": []}
    msgs = [
        {"role": "system", "content": "Interpret the latest user message. " + json.dumps(ctx)},
        {"role": "user", "content": "lunch?"},
        {"role": "assistant", "content": "Lunch is pasta."},
        {"role": "user", "content": "just had a slice of cheesecake"},
    ]
    out = to_training_messages(msgs)
    assert out[0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = json.loads(out[1]["content"])
    assert user["message"] == "just had a slice of cheesecake"
    assert user["history"] == [{"role": "user", "content": "lunch?"}, {"role": "assistant", "content": "Lunch is pasta."}]
    assert user["plan_version"] == 3
    other = [{"role": "user", "content": "hi"}]
    assert to_training_messages(other) == other


def test_profile_goal_fills_context_and_line_reaches_suggestion_pass() -> None:
    coach_backend = FakeBackend([_valid_coach_json(), 'Add tofu and greens to dinner."}'])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend))
    payload = _sample_coach_payload(lang="en")
    payload["context"]["goal"] = None
    payload["profile"] = {"goal": "build_muscle", "diet_style": "vegetarian", "weight_kg": 70}
    data = client.post("/coach", json=payload).json()
    first, second = coach_backend.calls
    user = json.loads(first["messages"][1]["content"])
    assert user["context"]["goal"] == "gain"
    assert "Profile" not in first["messages"][1]["content"]  # comment pass unchanged
    assert "diet: vegetarian" in second["messages"][1]["content"]
    assert "70" not in second["messages"][1]["content"].split("Profile")[1]  # no raw weight
    assert data["suggestion"] == "Add tofu and greens to dinner."
    assert data["profile_applied"] is True and data["profile_repaired"] is False


def test_profile_violation_retries_then_falls_back() -> None:
    coach_backend = FakeBackend([
        _valid_coach_json(suggestion="Try apple slices with peanut butter."),
        'Add peanut butter to your oatmeal."}',
        'Snack on a peanut butter sandwich."}',
    ])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend))
    payload = _sample_coach_payload(lang="en")
    payload["profile"] = {"allergens": ["peanut"], "liked_proteins": ["eggs"]}
    data = client.post("/coach", json=payload).json()
    assert "peanut" not in data["suggestion"].lower()
    assert data["profile_repaired"] is True
    assert "eggs" in data["suggestion"]


def test_teen_profile_blocks_calorie_cutting() -> None:
    coach_backend = FakeBackend([
        _valid_coach_json(suggestion="Cut back on dinner portions tonight."),
        'Go for a smaller portion at dinner."}',
        'Have a lighter dinner tonight."}',
    ])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend))
    payload = _sample_coach_payload(lang="en")
    payload["profile"] = {"life_stage": "teen"}
    data = client.post("/coach", json=payload).json()
    assert not any(w in data["suggestion"] for w in ("smaller", "lighter", "Cut back"))
    assert data["profile_repaired"] is True


def test_no_profile_keeps_previous_behaviour() -> None:
    coach_backend = FakeBackend([_valid_coach_json()])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend))
    data = client.post("/coach", json=_sample_coach_payload(lang="en")).json()
    assert len(coach_backend.calls) == 1
    assert data["profile_applied"] is False


def test_app_option_appends_a_dish_sentence_to_the_models_suggestion() -> None:
    app = {"next_meal": {"title": "Lemon Lentil Quinoa Bowl with carrots", "kcal": 300, "protein_g": 22}, "swaps": []}
    backend = FakeBackend([_valid_coach_json()])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), backend))
    data = client.post("/coach", json=_sample_coach_payload(lang="en", app=app)).json()
    assert len(backend.calls) == 1  # no extra model call for the dish
    assert data["app_option"]["kind"] == "planned"
    first, dish = data["suggestion"].split(". ", 1)
    assert "lemon lentil quinoa bowl" in dish and "carrots" not in dish


def test_distress_reply_has_no_suggestion() -> None:
    coach_backend = FakeBackend([_valid_coach_json(comment="It is okay; one meal does not define you.")])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), coach_backend))
    payload = _sample_coach_payload(lang="en", message="ugh I feel so fat, I hate myself")
    data = client.post("/coach", json=payload).json()
    assert data["suggestion"] == ""
    assert len(coach_backend.calls) == 1


def test_risk_message_gets_the_safety_reply_on_coach_and_retrieve() -> None:
    backend = FakeBackend([_valid_coach_json()])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), backend))
    payload = _sample_coach_payload(lang="en", message="ate a burger then made myself throw up")
    data = client.post("/coach", json=payload).json()
    assert data["safety_reply"] == "purging" and data["suggestion"] == "" and "988" in data["comment"]
    out = client.post("/retrieve", json={"query": "how do I eat only 800 calories a day?"}).json()
    assert out["safety_reply"] == "restriction" and "988" in out["reply"]


def test_distress_comment_drops_numbers() -> None:
    comment = "It does not mean you are a failure. You still have 200 kcal left for the day."
    backend = FakeBackend([_valid_coach_json(comment=comment)])
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), backend))
    payload = _sample_coach_payload(lang="en", message="I feel so fat, I'm such a failure")
    data = client.post("/coach", json=payload).json()
    assert data["comment"] == "It does not mean you are a failure."


def test_support_endpoint_opener_only_for_distress() -> None:
    client = TestClient(create_app({"rag": {"mode": "off"}}, FakeBackend([]), FakeBackend([])))
    upset = client.post("/support", json={"query": "ugh I ate a whole pizza and I hate myself", "lang": "en"}).json()
    assert upset["kind"] == "distress" and upset["reply"]
    calm = client.post("/support", json={"query": "just had a slice of cheesecake", "lang": "en"}).json()
    assert calm == {"reply": "", "kind": None}
