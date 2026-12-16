from datetime import date

import pytest

from pantry_pilot_models.data_gen import expand_batch as eb
from pantry_pilot_models.data_gen import validate_intents as vi

WED = date(2026, 12, 16)  # a Wednesday
CATALOG = [{"id": rid, "title": rid} for plan in eb.PLANS.values() for rid in plan]


@pytest.mark.parametrize("expr,expected", [
    ("+1", date(2026, 12, 17)),
    ("-1", date(2026, 12, 15)),
    ("2027-01-02", date(2027, 1, 2)),
    ("wd:fri", date(2026, 12, 18)),
    ("wd:wed", date(2026, 12, 23)),
    ("wd:mon", date(2026, 12, 21)),
    ("nw:tue", date(2026, 12, 22)),
    ("nw:sun", date(2026, 12, 27)),
    ("lw:sat", date(2026, 12, 12)),
])
def test_resolve_date(expr, expected):
    assert eb.resolve_date(expr, WED) == expected


def test_resolve_context_date():
    assert eb.resolve_date("c", WED, date(2026, 12, 20)) == date(2026, 12, 20)
    with pytest.raises(ValueError):
        eb.resolve_date("c", WED)


def test_expand_builds_a_valid_record():
    spec = {"m": "swap tomorrow's lunch for my mom's dumplings", "t": "2026-12-16", "p": "B",
            "u": ["user-mom-dumplings"], "a": "replace", "d": "+1", "ml": "lunch",
            "r": "user-mom-dumplings", "g": "relative_date"}
    record = eb.expand(spec, "intent-b02-001", "batch_02", "train", CATALOG, "test")
    assert vi.validate_record(record) == []
    assert record["target"]["date"] == "2026-12-17"
    assert record["context"]["context_date"] == "2026-12-16"
    assert record["context"]["current_meals"][1]["recipe_id"] == "beef-and-broccoli"
    assert len(record["context"]["catalog"]) <= len(CATALOG) + 3


def test_expand_without_plan_and_with_history():
    spec = {"m": "and lunch?", "t": "2026-12-16", "c": "+2", "p": "-",
            "h": [["user", "what's on friday"], ["assistant", "No plan yet."]],
            "a": "summary", "g": "history no_plan no_date"}
    record = eb.expand(spec, "intent-b02-002", "batch_02", "train", CATALOG, "test")
    assert record["context"]["plan_version"] is None
    assert record["target"]["date"] == "2026-12-18"
    assert record["context"]["history"][1] == {"role": "assistant", "content": "No plan yet."}


def test_user_dishes_are_stable():
    spec = {"u": []}
    assert eb._user_dishes(spec, "x") == eb._user_dishes(spec, "x")
