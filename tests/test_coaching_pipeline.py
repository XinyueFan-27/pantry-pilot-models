from collections import Counter
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from pantry_pilot_models.data_gen import (
    coaching_enrich, export_coaching_sft, make_coaching_splits, usda, validate_coaching,
)


@pytest.fixture
def sample():
    return json.loads(Path("data/samples/coaching_samples.jsonl").read_text().splitlines()[0])


@pytest.mark.parametrize("foundation", [False, True])
def test_usda_search_and_persistent_cache(tmp_path, foundation):
    calls = []

    def fetch(url, payload):
        calls.append(url)
        assert urlsplit(url).path == "/fdc/v1/foods/search"
        assert parse_qs(urlsplit(url).query) == {"api_key": ["fake"]}
        assert payload == {"query": "test food", "pageSize": 5,
                           "dataType": ["Foundation", "SR Legacy", "Survey (FNDDS)"]}
        if foundation:
            nutrients = [
                {"nutrient": {"id": key}, "amount": amount}
                for key, amount in [(2048, 111), (2047, 100), (1003, 5), (1005, 20), (1004, 2)]
            ]
        else:
            nutrients = [
                {"nutrientNumber": key, "value": amount}
                for key, amount in [("208", 100), ("203", 5), ("205", 20), ("204", 2)]
            ]
        return {"foods": [{"fdcId": 1, "description": "incomplete", "foodNutrients": []},
                          {"fdcId": 2, "description": "test food", "foodNutrients": nutrients}]}

    path = tmp_path / "cache.json"
    result = usda.FoodCache(path).search("  Test  Food ", "fake", fetch=fetch)
    assert result == {"fdc_id": 2, "description": "test food",
                      "per100g": {"kcal": 100, "protein_g": 5, "carbs_g": 20, "fat_g": 2}}
    assert usda.scale(result["per100g"], 150) == {
        "kcal": 150, "protein_g": 8, "carbs_g": 30, "fat_g": 3,
    }
    assert usda.FoodCache(path).search("test food", "fake", fetch=fetch) == result
    assert len(calls) == 1


def test_usda_miss_cache_and_secret(tmp_path):
    path = tmp_path / "cache.json"
    assert usda.FoodCache(path).search("missing", "fake", fetch=lambda _url, _payload: {"foods": []}) is None

    def broken(url, payload):
        raise ValueError(url)

    assert usda.FoodCache(path).search("MISSING", "fake", fetch=broken) is None
    with pytest.raises(RuntimeError, match="^USDA search failed$"):
        usda.search_food("other", "fake", fetch=broken)


def test_enrich_and_resume(sample, tmp_path, monkeypatch):
    estimate = sample["target"]["estimate"]
    raw = {key: sample[key] for key in ("id", "message", "meal_log", "context", "meta")}
    raw.update(portion_g=100, usda_query="banana", tags=["cat:healthy_choice"],
               llm_nutrition=estimate)
    match = {"fdc_id": 2, "per100g": {**estimate, "kcal": 211}}
    enriched = coaching_enrich.enrich_record(raw, match)
    assert enriched["nutrition"]["source"] == "llm"
    assert enriched["nutrition"]["kcal"] == 105 and enriched["nutrition"]["fdc_id"] is None
    assert enriched["nutrition"]["usda_query"] == "banana"
    assert enriched["nutrition"]["portion_g"] == 100
    assert "llm_nutrition" not in enriched and enriched["meta"]["llm_nutrition"] == estimate

    match["per100g"]["kcal"] = 210
    assert coaching_enrich.enrich_record(raw, match)["nutrition"]["source"] == "usda"
    calls = []

    def search(query, key, *, fetch=None):
        calls.append(query)
        return match

    monkeypatch.setenv("USDA_API_KEY", "synthetic")
    monkeypatch.setattr(usda, "search_food", search)
    source, out = tmp_path / "raw.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(raw) + "\n")
    args = ["--in", str(source), "--out", str(out), "--cache", str(tmp_path / "cache.json")]
    assert coaching_enrich.main(args) == 0
    source.write_text(json.dumps(raw) + "\n" + json.dumps({**raw, "id": "next"}) + "\n")
    assert coaching_enrich.main(args) == 0
    assert len(calls) == 1
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [raw["id"], "next"]


def test_splits_and_export(sample, tmp_path):
    rows = [
        {**sample, "id": str(i), "meta": {**sample["meta"], "reviewed": True,
                                        "tags": [f"cat:{'snack' if i < 120 else 'home_meal'}"]}}
        for i in range(400)
    ]
    splits = make_coaching_splits.make_splits(rows, require_reviewed=True)
    assert splits == make_coaching_splits.make_splits(rows)
    assert {name: len(items) for name, items in splits.items()} == {"test": 200, "val": 100, "train": 100}
    assert len({row["id"] for items in splits.values() for row in items}) == 400
    for name, items in splits.items():
        assert {row["split"] for row in items} == {name}
        assert Counter(map(validate_coaching.category_of, items))["snack"] == len(items) * 0.3
    rows[int(splits["test"][0]["id"])]["meta"]["reviewed"] = False
    with pytest.raises(ValueError, match="test records need review"):
        make_coaching_splits.make_splits(rows, require_reviewed=True)

    source = tmp_path / "clean.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    samples = tmp_path / "samples.jsonl"
    assert make_coaching_splits.main(
        ["--in", str(source), "--out-dir", str(tmp_path), "--samples", str(samples)]
    ) == 0
    assert len(samples.read_text().splitlines()) == 20
    export_dir = tmp_path / "sft"
    assert export_coaching_sft.main(["--in-dir", str(tmp_path), "--out-dir", str(export_dir)]) == 0
    assert len((export_dir / "test.jsonl").read_text().splitlines()) == 200


def test_validation_cli_config_and_dedup(sample, tmp_path, capsys):
    raw, out, config = (tmp_path / name for name in ("raw", "clean", "config"))
    sample["split"] = None
    duplicate = {**sample, "id": "duplicate", "message": sample["message"].upper() + "!!"}
    too_long = {**sample, "id": "long", "message": "A different message",
                "target": {**sample["target"], "comment": "one two three four five six seven eight nine ten eleven"}}
    raw.write_text("".join(json.dumps(row) + "\n" for row in (sample, duplicate, too_long)))
    config.write_text("reply_limits: {comment_words: 10}\ntag_floors: {no_goal: 2}\n")
    assert validate_coaching.main(["--in", str(raw), "--out", str(out), "--config", str(config)]) == 0
    assert [json.loads(line) for line in out.read_text().splitlines()] == [sample]
    report = capsys.readouterr().out
    for expected in ("duplicate normalized message", "word limit exceeded", "no_goal: 1/2",
                     "goal shares", "meal shares", "source shares"):
        assert expected in report


def test_enrich_falls_back_on_bad_query_and_stops_on_bad_key(sample, tmp_path, monkeypatch):
    raw = {key: sample[key] for key in ("id", "message", "meal_log", "context", "meta")}
    raw.update(portion_g=100, usda_query="odd query", tags=["cat:snack"],
               llm_nutrition=sample["target"]["estimate"])
    source, out = tmp_path / "raw.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(raw) + "\n")
    cache = tmp_path / "cache.json"
    args = ["--in", str(source), "--out", str(out), "--cache", str(cache), "--sleep", "0"]
    monkeypatch.setenv("USDA_API_KEY", "synthetic")

    def bad_request(query, key, *, fetch=None):
        raise usda.USDAError("USDA search failed (HTTP 400)", 400)

    monkeypatch.setattr(usda, "search_food", bad_request)
    assert coaching_enrich.main(args) == 0
    record = json.loads(out.read_text())
    assert record["nutrition"]["source"] == "llm"
    assert not cache.exists()  # failures are not cached

    def bad_key(query, key, *, fetch=None):
        raise usda.USDAError("USDA search failed (HTTP 403)", 403)

    monkeypatch.setattr(usda, "search_food", bad_key)
    source.write_text(json.dumps({**raw, "id": "other"}) + "\n")
    with pytest.raises(SystemExit):
        coaching_enrich.main(args)


def test_search_food_http_error_hides_key():
    from urllib.error import HTTPError
    import io

    def fetch(url, payload):
        raise HTTPError(url, 400, "Bad", {}, io.BytesIO(b"bad dataType for key SECRET123"))

    with pytest.raises(usda.USDAError) as info:
        usda.search_food("x", "SECRET123", fetch=fetch)
    assert info.value.status == 400 and "SECRET123" not in str(info.value)
