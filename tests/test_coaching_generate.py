"""Unit tests for Gemini coaching data generation."""

from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path

import pytest
import yaml

from pantry_pilot_models.data_gen.coaching_generate import (
    DEFAULT_CONFIG_PATH,
    RateLimiter,
    generate_inputs,
    generate_replies,
    load_gemini_api_key,
    main,
    plan_batches,
    request_json_array,
)
from pantry_pilot_models.harness.coaching_format import SYSTEM_PROMPT
from pantry_pilot_models.harness.coaching_schema import ESTIMATE_KEYS, REPLY_KEYS


def _real_config() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def _small_config() -> dict:
    return {
        "model": "gemini-test-flash",
        "seed": 13,
        "items_per_call": 2,
        "total": 4,
        "categories": {"snack": 0.5, "drink": 0.5},
        "tag_floors": {"vague_amount": 2, "no_goal": 1},
        "goals": {"lose": 0.5, "maintain": 0.25, "gain": 0.0, "none": 0.25},
        "meals": {"breakfast": 0.25, "lunch": 0.25, "dinner": 0.25, "snack": 0.25},
        "reply_limits": {"comment_words": 45, "suggestion_words": 30},
    }


def _sample_input_item(food_name: str, tags: list[str] | None = None) -> dict:
    return {
        "message": f"Just had {food_name} for a snack",
        "meal_log": {"food_name": food_name, "amount": "1 serving", "meal": "snack"},
        "context": {
            "goal": "maintain",
            "daily_target_kcal": 2100,
            "eaten_kcal_before": 900,
        },
        "portion_g": 120,
        "usda_query": food_name.lower(),
        "llm_nutrition": {"kcal": 250, "protein_g": 8, "carbs_g": 32, "fat_g": 10},
        "tags": list(tags or []),
    }


def _sample_enriched(record_id: str, food_name: str = "iced latte") -> dict:
    return {
        "id": record_id,
        "message": f"Grabbed an {food_name} after class",
        "meal_log": {"food_name": food_name, "amount": "1 medium", "meal": "snack"},
        "context": {
            "goal": "lose",
            "daily_target_kcal": 1800,
            "eaten_kcal_before": 1100,
        },
        "nutrition": {
            "portion_g": 350.0,
            "kcal": 184.6,
            "protein_g": 6.2,
            "carbs_g": 24.4,
            "fat_g": 6.8,
            "source": "usda",
            "fdc_id": 123456,
            "usda_query": "iced latte milk",
        },
        "meta": {
            "generator": "gemini-test-flash",
            "batch": 1,
            "tags": ["cat:drink", "typo_or_slang"],
        },
    }


def test_plan_batches_real_config_totals_and_shares() -> None:
    cfg = _real_config()
    before = copy.deepcopy(cfg)

    batches = plan_batches(cfg)

    assert cfg == before
    assert sum(b["n"] for b in batches) == 1300
    assert all(1 <= b["n"] <= cfg["items_per_call"] for b in batches)

    by_category: Counter[str] = Counter()
    for b in batches:
        by_category[b["category"]] += b["n"]

    expected = {
        "snack": 208,
        "drink": 156,
        "fast_food": 156,
        "home_meal": 182,
        "restaurant_meal": 130,
        "dessert": 130,
        "healthy_choice": 130,
        "asian_dish": 130,
        "late_night": 78,
    }
    assert dict(by_category) == expected


def test_plan_batches_tag_floors_and_limits() -> None:
    cfg = _real_config()
    batches = plan_batches(cfg)

    tag_totals: Counter[str] = Counter()
    for batch in batches:
        assert len(batch["tags"]) <= 3
        for tag, count in batch["tags"].items():
            assert 1 <= count <= batch["n"]
            assert f"{tag} (at least {count} of the items)" in batch["tags_text"]
            tag_totals[tag] += count

    for tag, floor in cfg["tag_floors"].items():
        assert tag_totals[tag] >= floor


def test_plan_batches_deterministic_with_seed() -> None:
    cfg = _real_config()
    plan_a = plan_batches(cfg)
    plan_b = plan_batches(cfg)
    assert plan_a == plan_b

    cfg_other = {**cfg, "seed": 99}
    plan_c = plan_batches(cfg_other)
    assert sum(b["n"] for b in plan_c) == 1300
    assert [b["tags"] for b in plan_a] != [b["tags"] for b in plan_c]


def test_plan_batches_largest_remainder_exact_total() -> None:
    cfg = {
        "total": 100,
        "items_per_call": 20,
        "seed": 7,
        "categories": {"a": 0.333, "b": 0.333, "c": 0.334},
        "tag_floors": {},
    }
    batches = plan_batches(cfg)
    counts: Counter[str] = Counter()
    for batch in batches:
        counts[batch["category"]] += batch["n"]
    assert sum(counts.values()) == 100
    assert dict(counts) == {"a": 33, "b": 33, "c": 34}


def test_generate_inputs_parses_response_ids_and_cat_tags(tmp_path: Path) -> None:
    cfg = _small_config()
    out_path = tmp_path / "inputs.jsonl"
    calls: list[dict] = []

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        calls.append({"prompt": prompt, "model": model, "temperature": temperature})
        if len(calls) == 1:
            return json.dumps(
                [
                    _sample_input_item("almond butter toast", ["vague_amount"]),
                    {"message": "missing fields item"},  # dropped
                    _sample_input_item("cheddar crackers"),
                ]
            )
        return json.dumps([_sample_input_item("iced matcha latte", ["no_goal"])])

    records = generate_inputs(
        cfg,
        out_path,
        rpm=0,
        call_fn=fake_call,
        sleep_fn=lambda _: None,
        api_key="test-key",
    )

    assert len(calls) == 2
    assert all(c["model"] == "gemini-test-flash" for c in calls)
    assert all(c["temperature"] == 1.0 for c in calls)
    # Second batch prompt should include previously generated foods in {avoid}.
    assert "almond butter toast" in calls[1]["prompt"]
    assert "cheddar crackers" in calls[1]["prompt"]

    assert [r["id"] for r in records] == ["coach_0001", "coach_0002", "coach_0003"]
    assert "cat:snack" in records[0]["tags"]
    assert "vague_amount" in records[0]["tags"]
    assert "cat:snack" in records[1]["tags"]
    assert "cat:drink" in records[2]["tags"]
    assert records[0]["meta"] == {"generator": "gemini-test-flash", "batch": 1}
    assert records[2]["meta"] == {"generator": "gemini-test-flash", "batch": 2}

    written = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert written == records


def test_generate_inputs_resume_skips_finished_batches(tmp_path: Path) -> None:
    cfg = _small_config()
    out_path = tmp_path / "inputs.jsonl"
    existing = [
        {
            "id": "coach_0001",
            **_sample_input_item("trail mix", ["cat:snack"]),
            "meta": {"generator": "gemini-test-flash", "batch": 1},
        },
        {
            "id": "coach_0002",
            **_sample_input_item("apple slices", ["cat:snack"]),
            "meta": {"generator": "gemini-test-flash", "batch": 1},
        },
    ]
    out_path.write_text(
        "\n".join(json.dumps(r) for r in existing) + "\n",
        encoding="utf-8",
    )

    prompts: list[str] = []

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        prompts.append(prompt)
        return json.dumps([_sample_input_item("oat milk cold brew")])

    records = generate_inputs(
        cfg,
        out_path,
        rpm=0,
        call_fn=fake_call,
        sleep_fn=lambda _: None,
        api_key="test-key",
    )

    assert len(prompts) == 1
    assert "Category for this batch: drink." in prompts[0]
    assert "trail mix" in prompts[0]
    assert "apple slices" in prompts[0]
    assert [r["id"] for r in records] == ["coach_0001", "coach_0002", "coach_0003"]
    assert records[2]["meta"]["batch"] == 2
    assert "cat:drink" in records[2]["tags"]


def test_generate_inputs_dry_run_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(_small_config(), sort_keys=False), encoding="utf-8")

    rc = main(["inputs", "--config", str(cfg_path), "--out", str(tmp_path / "out.jsonl"), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Category for this batch: snack." in captured
    assert "{n}" not in captured
    assert "{category}" not in captured
    assert "{avoid}" not in captured
    assert not (tmp_path / "out.jsonl").exists()


def test_generate_replies_builds_d016_and_resumes(tmp_path: Path) -> None:
    cfg = _small_config()
    in_path = tmp_path / "enriched.jsonl"
    out_path = tmp_path / "replies.jsonl"
    rec = _sample_enriched("coach_0001")
    in_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    seen_calls: list[dict] = []

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        seen_calls.append({"prompt": prompt, "model": model, "temperature": temperature})
        return json.dumps(
            [
                {
                    "id": "coach_0001",
                    "comment": "An iced latte is basically a cold hug in a plastic cup.",
                    "suggestion": "Pair your next meal with grilled chicken or tofu to hit protein goals.",
                }
            ]
        )

    records, dropped = generate_replies(
        in_path,
        out_path,
        cfg,
        batch_size=20,
        rpm=0,
        call_fn=fake_call,
        sleep_fn=lambda _: None,
        api_key="test-key",
    )

    assert dropped == []
    assert len(seen_calls) == 1
    assert seen_calls[0]["temperature"] == 0.9
    assert SYSTEM_PROMPT.strip() in seen_calls[0]["prompt"]
    assert len(records) == 1

    row = records[0]
    assert row["id"] == "coach_0001"
    assert row["split"] is None
    assert list(row["target"].keys()) == list(REPLY_KEYS)
    assert list(row["target"]["estimate"].keys()) == list(ESTIMATE_KEYS)
    assert row["target"]["estimate"] == {
        "kcal": 185,
        "protein_g": 6,
        "carbs_g": 24,
        "fat_g": 7,
    }
    assert row["meta"]["reviewed"] is False
    assert row["meta"]["generator"] == "gemini-test-flash"
    assert row["meta"]["tags"] == ["cat:drink", "typo_or_slang"]

    # Second run skips already-finished IDs with zero Gemini calls.
    records_again, dropped_again = generate_replies(
        in_path,
        out_path,
        cfg,
        batch_size=20,
        rpm=0,
        call_fn=lambda *a, **kw: pytest.fail("Should not call Gemini on resume"),
        sleep_fn=lambda _: None,
        api_key="test-key",
    )
    assert dropped_again == []
    assert records_again == records


def test_generate_replies_unsafe_triggers_one_retry_then_drop(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _small_config()
    in_path = tmp_path / "enriched.jsonl"
    out_path = tmp_path / "replies.jsonl"
    enriched = [
        _sample_enriched("coach_0001", "iced latte"),
        _sample_enriched("coach_0002", "cheese pizza"),
        _sample_enriched("coach_0003", "berry smoothie"),
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in enriched) + "\n", encoding="utf-8")

    call_count = 0

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # Batch call: coach_0001 ok, coach_0002 unsafe, coach_0003 over word limit.
            return json.dumps(
                [
                    {
                        "id": "coach_0001",
                        "comment": "Caffeine and milk teaming up to power the afternoon.",
                        "suggestion": "Drink a glass of water alongside it.",
                    },
                    {
                        "id": "coach_0002",
                        "comment": "Cheese pizza strikes again.",
                        "suggestion": "Skip dinner tonight to burn it off.",
                    },
                    {
                        "id": "coach_0003",
                        "comment": " ".join(["word"] * 50),
                        "suggestion": "Add Greek yogurt next time.",
                    },
                ]
            )
        if call_count == 2:
            # Single retry for coach_0002: still unsafe -> must be dropped.
            assert "coach_0002" in prompt
            assert "coach_0001" not in prompt
            return json.dumps(
                [
                    {
                        "id": "coach_0002",
                        "comment": "You look fat after that slice.",
                        "suggestion": "Have a salad next.",
                    }
                ]
            )
        if call_count == 3:
            # Single retry for coach_0003: now valid -> must be kept.
            assert "coach_0003" in prompt
            return json.dumps(
                [
                    {
                        "id": "coach_0003",
                        "comment": "Berry smoothies taste like summer in a blender.",
                        "suggestion": "Toss in a scoop of protein powder next time.",
                    }
                ]
            )
        raise AssertionError(f"Unexpected extra call #{call_count}")

    records, dropped = generate_replies(
        in_path,
        out_path,
        cfg,
        batch_size=20,
        rpm=0,
        call_fn=fake_call,
        sleep_fn=lambda _: None,
        api_key="test-key",
    )

    assert call_count == 3
    assert dropped == ["coach_0002"]
    assert [r["id"] for r in records] == ["coach_0001", "coach_0003"]
    assert "coach_0002" in capsys.readouterr().err


def test_request_json_array_retries_with_backoff() -> None:
    responses: list[str | Exception] = [
        RuntimeError("transient 503"),
        "not valid json {{{",
        json.dumps([{"ok": True}]),
    ]
    sleeps: list[float] = []

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    result = request_json_array(
        "prompt",
        call_fn=fake_call,
        model="m",
        temperature=1.0,
        api_key="k",
        rate_limiter=RateLimiter(0),
        max_retries=4,
        sleep_fn=sleeps.append,
    )
    assert result == [{"ok": True}]
    assert sleeps == [1.0, 2.0]


def test_request_json_array_stops_after_max_retries() -> None:
    attempts = 0

    def always_bad(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        nonlocal attempts
        attempts += 1
        return "not json"

    with pytest.raises(RuntimeError, match="4 attempts"):
        request_json_array(
            "prompt",
            call_fn=always_bad,
            model="m",
            temperature=1.0,
            api_key="k",
            rate_limiter=RateLimiter(0),
            max_retries=4,
            sleep_fn=lambda _: None,
        )
    assert attempts == 4


def test_load_gemini_api_key_env_and_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nexport GEMINI_API_KEY="secret-from-dotenv"\n', encoding="utf-8")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert load_gemini_api_key(env_file) == "secret-from-dotenv"

    monkeypatch.setenv("GEMINI_API_KEY", "secret-from-env")
    assert load_gemini_api_key(env_file) == "secret-from-env"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        load_gemini_api_key(tmp_path / "missing.env")


def test_generate_replies_quality_rules_rejected_file_ids_and_exemplars(tmp_path: Path) -> None:
    cfg = _small_config()
    in_path = tmp_path / "enriched.jsonl"
    over = _sample_enriched("coach_0001", "churros")
    over["context"]["eaten_kcal_before"] = 1700  # 1700 + 185 > 1800: over target
    other = _sample_enriched("coach_0002", "cheese pizza")
    in_path.write_text(json.dumps(over) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    prompts: list[str] = []

    def fake_call(prompt: str, *, model: str, temperature: float, api_key: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return json.dumps([{"id": "coach_0001", "comment": "Churros, a great choice.",
                                "suggestion": "Go light at dinner."}])
        return json.dumps([{"id": "coach_0001",
                            "comment": "Churros won this round: about 85 kcal over today.",
                            "suggestion": "Make dinner grilled fish and greens."}])

    rejected = tmp_path / "rejected.jsonl"
    records, dropped = generate_replies(
        in_path, tmp_path / "out.jsonl", cfg, rpm=0, call_fn=fake_call,
        sleep_fn=lambda _: None, api_key="k", exemplars=["Joke one.", "Joke two."],
        rejected_path=rejected, only_ids={"coach_0001"},
    )
    assert dropped == [] and [r["id"] for r in records] == ["coach_0001"]
    assert '"situation": "over"' in prompts[0] and "coach_0002" not in prompts[0]
    assert "- Joke" in prompts[0]
    row = json.loads(rejected.read_text().splitlines()[0])
    assert row["id"] == "coach_0001" and "cliche" in row["reason"]
    assert "budget" in row["reason"] and row["comment"] == "Churros, a great choice."
