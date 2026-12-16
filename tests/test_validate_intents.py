import copy
import json

import pytest

from pantry_pilot_models.data_gen import validate_intents as vi

CATALOG = [{"id": "tofu-scramble", "title": "Tofu Scramble"},
           {"id": "beef-stew", "title": "Beef Stew"}]


def make_record(**overrides):
    record = {
        "id": "intent-b01-001",
        "split": "train",
        "message": "Swap my lunch tomorrow for tofu scramble",
        "context": {
            "today": "2026-12-10", "context_date": "2026-12-10",
            "timezone": "America/New_York", "plan_version": 3,
            "current_meals": [{"meal": "lunch", "recipe_id": "beef-stew", "title": "Beef Stew"}],
            "catalog": copy.deepcopy(CATALOG),
            "history": [],
        },
        "target": {"action": "replace", "date": "2026-12-11", "meal": "lunch",
                   "recipe_id": "tofu-scramble", "dish_name": None, "details": None,
                   "food_name": None, "amount": None, "wants_adjust": None},
        "meta": {"batch": "batch_01", "generator": "test", "lang": "en",
                 "tags": ["relative_date"], "reviewed": False},
    }
    record.update(overrides)
    return record


PLAN = {
    "actions_per_batch": {"replace": 1},
    "languages_per_batch": {"en": 1},
    "edge_cases": {"relative_date": {"min_per_batch": 1}},
}


def test_valid_record_has_no_errors():
    assert vi.validate_record(make_record()) == []


def test_non_object_record():
    assert vi.validate_record("invalid") == ["record is not an object"]


def test_missing_and_extra_top_keys():
    record = make_record(extra=1)
    del record["meta"]
    errors = vi.validate_record(record)
    assert any("missing keys" in e for e in errors)
    assert any("extra keys" in e for e in errors)


@pytest.mark.parametrize("field,value,needle", [
    ("split", "dev", "split"),
    ("message", "  ", "message is empty"),
])
def test_bad_top_level_values(field, value, needle):
    assert any(needle in e for e in vi.validate_record(make_record(**{field: value})))


def test_target_must_have_all_keys_in_order():
    record = make_record()
    record["target"] = dict(reversed(list(record["target"].items())))
    assert any("in order" in e for e in vi.validate_record(record))
    del record["target"]["amount"]
    assert any("in order" in e for e in vi.validate_record(record))


def test_target_must_pass_chatintent():
    record = make_record()
    record["target"]["action"] = "approve"
    assert any("ChatIntent" in e for e in vi.validate_record(record))


def test_target_date_not_null():
    record = make_record()
    record["target"]["date"] = None
    assert any("date is null" in e for e in vi.validate_record(record))


def test_recipe_id_must_be_in_catalog():
    record = make_record()
    record["target"]["recipe_id"] = "pizza"
    assert any("not in catalog" in e for e in vi.validate_record(record))


def test_context_checks():
    record = make_record()
    ctx = record["context"]
    ctx["today"] = "12/10/2026"
    ctx["catalog"].append({"id": "beef-stew", "title": "Dup"})
    ctx["history"] = [{"role": "system", "content": "x"}]
    ctx["current_meals"] = [{"meal": "lunch"}]
    errors = vi.validate_record(record)
    assert any("context.today" in e for e in errors)
    assert any("not unique" in e for e in errors)
    assert any("history[0]" in e for e in errors)
    assert any("current_meals[0]" in e for e in errors)


def test_history_max_eight():
    record = make_record()
    record["context"]["history"] = [{"role": "user", "content": "hi"}] * 9
    assert any("at most 8" in e for e in vi.validate_record(record))


def test_meta_checks():
    record = make_record()
    record["meta"]["lang"] = "fr"
    record["meta"]["tags"] = "relative_date"
    errors = vi.validate_record(record)
    assert any("meta.lang" in e for e in errors)
    assert any("meta.tags" in e for e in errors)


def test_normalize_message():
    assert vi.normalize_message("  Swap MY lunch!!  ") == "swap my lunch"
    assert vi.normalize_message("明天，午饭换掉。") == "明天午饭换掉"
    assert vi.normalize_message("ＡＢＣ") == "abc"


def test_check_batch_counts_and_duplicates():
    good = make_record()
    dup = make_record(id="intent-b01-002", message="swap my lunch tomorrow for TOFU scramble!")
    bad = make_record(split="dev")
    seen_dup = make_record(id="intent-b01-004", message="old message")
    report = vi.check_batch([good, dup, bad, seen_dup], PLAN, {"old message"})
    assert report["keep"] == [0]
    assert report["duplicates"] == [1, 3]
    assert list(report["errors"]) == [2]
    assert report["counts"]["action"] == {"replace": 1}
    assert report["mix_warnings"] == []


def test_check_batch_mix_warnings():
    plan = {"actions_per_batch": {"replace": 5, "clarify": 3},
            "languages_per_batch": {"en": 1},
            "edge_cases": {"relative_date": {"min_per_batch": 2}}}
    record = make_record()
    record["meta"]["tags"] = ["relative_date", "mystery"]
    warnings = vi.check_batch([record], plan, set())["mix_warnings"]
    assert "action replace: 1, plan 5" in warnings
    assert "action clarify: 0, plan 3" in warnings
    assert "tag relative_date: 1, min 2" in warnings
    assert "unknown tags: ['mystery']" in warnings


def test_check_batch_is_deterministic():
    records = [make_record(), make_record(id="x", message="another one")]
    assert vi.check_batch(records, PLAN, set()) == vi.check_batch(records, PLAN, set())


def test_load_plan_reads_repo_config():
    plan = vi.load_plan()
    assert sum(plan["actions_per_batch"].values()) == plan["batch_size"]
    assert sum(plan["languages_per_batch"].values()) == plan["batch_size"]


def test_main_writes_clean_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vi, "CLEAN_DIR", tmp_path / "clean")
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(json.dumps(PLAN))
    batch = tmp_path / "batch_01.jsonl"
    lines = [json.dumps(make_record()), json.dumps(make_record(split="dev")), "{not json"]
    batch.write_text("\n".join(lines) + "\n")
    code = vi.main([str(batch), "--plan", str(plan_path)])
    out = (tmp_path / "clean" / "batch_01.jsonl").read_text().splitlines()
    assert code == 1
    assert len(out) == 1 and json.loads(out[0])["id"] == "intent-b01-001"
    assert "kept 1, errors 2" in capsys.readouterr().out


# Semantic label rules


def test_unused_field_must_be_null():
    record = make_record()
    record["target"]["food_name"] = "apple"
    assert vi.validate_record(record) == ["target.food_name must be null for replace"]


def test_log_extra_needs_food_and_no_true_adjust():
    record = make_record()
    record["target"].update(action="log_extra", meal=None, recipe_id=None, wants_adjust=True)
    errors = vi.validate_record(record)
    assert "target.food_name is required for log_extra" in errors
    assert "target.wants_adjust is only false or null for log_extra" in errors


def test_plan_version_matches_current_meals():
    record = make_record()
    record["context"]["plan_version"] = None
    assert vi.validate_record(record) == [
        "plan_version must be null exactly when current_meals is empty"]


def test_card_prefix_checked_against_context():
    record = make_record(message="For my lunch on 2026-12-11 (now Beef Stew): swap it")
    record["meta"]["tags"] = ["card_prefix"]
    assert vi.validate_record(record) == ["card date differs from context_date"]
    record["context"]["context_date"] = "2026-12-11"
    assert vi.validate_record(record) == []
    record["meta"]["tags"] = []
    assert vi.validate_record(record) == ["card_prefix tag does not match the message"]


@pytest.mark.parametrize("lang,message,ok", [
    ("en", "swap lunch", True),
    ("en", "午饭换掉", False),
    ("zh", "午饭换掉", True),
    ("zh", "swap lunch", False),
    ("mixed", "lunch 换掉", True),
    ("mixed", "午饭换掉", False),
])
def test_language_heuristic(lang, message, ok):
    record = make_record(message=message)
    record["meta"]["lang"] = lang
    assert (vi.validate_record(record) == []) is ok


def test_split_must_match_plan_batches():
    plan = {**PLAN, "batches": {"train_val": [1], "test": [9]}}
    test_record = make_record(split="train")
    test_record["meta"]["batch"] = "batch_09"
    report = vi.check_batch([make_record(), test_record], plan, set())
    assert report["keep"] == [0]
    assert "not allowed for batch_09" in report["errors"][1][0]
