"""Add reference nutrition to coaching inputs, with resumable JSONL output."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from pantry_pilot_models.harness.coaching_schema import ESTIMATE_KEYS

from .usda import FoodCache, USDAError, scale
from .validate_intents import _read_jsonl


# Key or quota problems stop the run; anything else falls back to the LLM estimate.
FATAL_STATUSES = {401, 403, 429}


def enrich_record(record: dict, match: dict | None) -> dict:
    enriched = dict(record)
    original = enriched.pop("llm_nutrition")
    portion = enriched.pop("portion_g")
    query = enriched.pop("usda_query")
    tags = enriched.pop("tags")
    estimate = {key: original[key] for key in ESTIMATE_KEYS}
    source, fdc_id = "llm", None
    if match is not None:
        scaled = scale(match["per100g"], portion)
        kcal = match["per100g"]["kcal"] * portion / 100
        if 0.5 * estimate["kcal"] <= kcal <= 2 * estimate["kcal"]:
            estimate = scaled
            source, fdc_id = "usda", match["fdc_id"]
    enriched["nutrition"] = {
        "portion_g": portion, **estimate, "source": source,
        "fdc_id": fdc_id, "usda_query": query,
    }
    meta = enriched["meta"]
    enriched["meta"] = {
        **meta, "tags": list(dict.fromkeys([*meta.get("tags", []), *tags])),
        "llm_nutrition": original,
    }
    return enriched


def _api_key() -> str:
    if key := os.getenv("USDA_API_KEY"):
        return key
    path = Path(".env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "USDA_API_KEY":
                return value.strip().strip("'\"")
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/coaching/usda_cache.json"))
    parser.add_argument("--sleep", type=float, default=0.2)
    args = parser.parse_args(argv)
    if args.sleep < 0:
        parser.error("--sleep must be nonnegative")

    records = _read_jsonl(args.input)
    existing = _read_jsonl(args.out) if args.out.exists() else []
    seen = {record["id"] for record in existing}
    counts = Counter(record["nutrition"]["source"] for record in existing)
    cache = FoodCache(args.cache)
    key = _api_key()
    made_request = False
    errors: list[str] = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # An existing JSONL file can end in a complete line without a newline.
    needs_newline = args.out.exists() and args.out.stat().st_size > 0
    if needs_newline:
        with args.out.open("rb") as previous:
            previous.seek(-1, os.SEEK_END)
            needs_newline = previous.read(1) != b"\n"
    with args.out.open("a", encoding="utf-8") as output:
        for record in records:
            if record["id"] in seen:
                continue
            query = record["usda_query"]
            uncached = cache.normalize(query) not in cache.entries
            if uncached and not key:
                parser.error("Set USDA_API_KEY in the environment or .env for uncached queries")
            if uncached and made_request:
                time.sleep(args.sleep)
            try:
                match = cache.search(query, key)
            except USDAError as error:
                if error.status in FATAL_STATUSES:
                    parser.error(f"{error} - check USDA_API_KEY, or wait and rerun (resumes)")
                # One bad query must not stop the run: fall back to the LLM estimate and do
                # not cache the failure.
                match = None
                errors.append(f"{record['id']} ({query}): {error}")
            made_request |= uncached
            enriched = enrich_record(record, match)
            line = json.dumps(enriched, ensure_ascii=False)
            output.write(("\n" if needs_newline else "") + line + "\n")
            output.flush()
            needs_newline = False
            seen.add(record["id"])
            counts[enriched["nutrition"]["source"]] += 1
    print(f"Nutrition sources: usda={counts['usda']} llm={counts['llm']}")
    if errors:
        print(f"USDA errors (fell back to LLM): {len(errors)}; first ones:")
        for line in errors[:5]:
            print("  " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
