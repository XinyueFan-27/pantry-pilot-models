"""Validate and deduplicate generated intent batches (D-008, D-013).

Usage:
    uv run python -m pantry_pilot_models.data_gen.validate_intents \
        data/intent/raw/batch_01.jsonl [--seen data/intent/clean/*.jsonl]

Valid, non-duplicate records go to data/intent/clean/<same name>.
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from pantry_pilot_models.vendor.pantry_pilot import ChatIntent

PLAN_PATH = Path("configs/intent_generation.yaml")
CLEAN_DIR = Path("data/intent/clean")
MIX_TOLERANCE = 2

TOP_KEYS = ["id", "split", "message", "context", "target", "meta"]
CONTEXT_KEYS = {"today", "context_date", "timezone", "plan_version", "current_meals",
                "catalog", "history"}
META_KEYS = {"batch", "generator", "lang", "tags", "reviewed"}
TARGET_KEYS = list(ChatIntent.model_fields)
SPLITS = {"train", "val", "test"}
LANGS = {"en", "zh", "mixed"}
ROLES = {"user", "assistant"}
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
CARD_RE = re.compile(r"For my (breakfast|lunch|dinner) on (\d{4}-\d{2}-\d{2}) \(now (.+?)\): ")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]{2,}")

# Fields that must be null for each action (the app's rules; D-013: unused fields are null).
NULL_FIELDS = {
    "summary": ("recipe_id", "dish_name", "details", "food_name", "amount", "wants_adjust"),
    "replace": ("dish_name", "details", "food_name", "amount", "wants_adjust"),
    "clarify": ("recipe_id", "dish_name", "details", "food_name", "amount", "wants_adjust"),
    "custom_dish": ("food_name", "amount", "wants_adjust"),
    "log_extra": ("meal", "recipe_id", "dish_name", "details"),
}
REQUIRED_FIELDS = {"custom_dish": "dish_name", "log_extra": "food_name"}


def load_plan(path: Path = PLAN_PATH) -> dict:
    """Read the generation plan YAML."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _key_errors(where: str, value: Any, expected: set[str]) -> list[str]:
    if not isinstance(value, dict):
        return [f"{where} is not an object"]
    errors = []
    if missing := expected - value.keys():
        errors.append(f"{where} missing keys: {sorted(missing)}")
    if extra := value.keys() - expected:
        errors.append(f"{where} has extra keys: {sorted(extra)}")
    return errors


def _context_errors(ctx: dict) -> list[str]:
    errors = []
    for key in ("today", "context_date"):
        if not isinstance(ctx[key], str) or not DATE_RE.fullmatch(ctx[key]):
            errors.append(f"context.{key} is not YYYY-MM-DD")
    if not isinstance(ctx["current_meals"], list):
        errors.append("context.current_meals must be a list")
    for i, meal in enumerate(ctx["current_meals"] if isinstance(ctx["current_meals"], list) else []):
        errors += _key_errors(f"context.current_meals[{i}]", meal, {"meal", "recipe_id", "title"})
    catalog = ctx["catalog"]
    if not isinstance(catalog, list) or not catalog:
        return errors + ["context.catalog must be a non-empty list"]
    for i, item in enumerate(catalog):
        errors += _key_errors(f"context.catalog[{i}]", item, {"id", "title"})
    ids = [item.get("id") for item in catalog if isinstance(item, dict)]
    if len(ids) != len(set(ids)):
        errors.append("context.catalog ids are not unique")
    history = ctx["history"]
    if not isinstance(history, list) or len(history) > 8:
        errors.append("context.history must be a list of at most 8 messages")
    else:
        for i, msg in enumerate(history):
            bad = _key_errors(f"context.history[{i}]", msg, {"role", "content"})
            if not bad and (msg["role"] not in ROLES or not isinstance(msg["content"], str)):
                bad = [f"context.history[{i}] has a bad role or content"]
            errors += bad
    return errors


def _target_errors(target: Any, catalog_ids: set[str]) -> list[str]:
    if not isinstance(target, dict):
        return ["target is not an object"]
    if list(target) != TARGET_KEYS:
        return [f"target keys must be exactly {TARGET_KEYS} in order"]
    try:
        ChatIntent.model_validate(target)
    except ValidationError as exc:
        return [f"target fails ChatIntent: {exc.errors()[0]['msg']}"]
    errors = []
    if target["date"] is None:
        errors.append("target.date is null (D-013)")
    if target["recipe_id"] is not None and target["recipe_id"] not in catalog_ids:
        errors.append(f"target.recipe_id {target['recipe_id']!r} not in catalog")
    return errors


def _semantic_errors(record: dict) -> list[str]:
    """Label rules beyond the schema: unused fields null, plan and card prefix consistent."""
    ctx, target, meta = record["context"], record["target"], record["meta"]
    action = target["action"]
    errors = [f"target.{f} must be null for {action}" for f in NULL_FIELDS[action]
              if target[f] is not None]
    if (needed := REQUIRED_FIELDS.get(action)) and not target[needed]:
        errors.append(f"target.{needed} is required for {action}")
    if action == "log_extra" and target["wants_adjust"] is True:
        errors.append("target.wants_adjust is only false or null for log_extra")
    if (ctx["plan_version"] is None) != (ctx["current_meals"] == []):
        errors.append("plan_version must be null exactly when current_meals is empty")
    catalog_ids = {c["id"] for c in ctx["catalog"]}
    errors += [f"current_meals recipe {m['recipe_id']!r} not in catalog"
               for m in ctx["current_meals"] if m["recipe_id"] not in catalog_ids]
    card = CARD_RE.match(record["message"])
    if bool(card) != ("card_prefix" in meta["tags"]):
        errors.append("card_prefix tag does not match the message")
    if card:
        meal, day, title = card.groups()
        if day != ctx["context_date"]:
            errors.append("card date differs from context_date")
        if {"meal": meal, "title": title} not in [
                {"meal": m["meal"], "title": m["title"]} for m in ctx["current_meals"]]:
            errors.append("card meal/title not in current_meals")
    has_cjk, has_latin = bool(CJK_RE.search(record["message"])), bool(
        LATIN_RE.search(CARD_RE.sub("", record["message"])))
    if meta["lang"] == "en" and has_cjk:
        errors.append("lang en but message has Chinese")
    if meta["lang"] in ("zh", "mixed") and not has_cjk:
        errors.append(f"lang {meta['lang']} but message has no Chinese")
    if meta["lang"] == "mixed" and not has_latin:
        errors.append("lang mixed but message has no English")
    return errors


def _meta_errors(meta: Any) -> list[str]:
    errors = _key_errors("meta", meta, META_KEYS)
    if errors:
        return errors
    if meta["lang"] not in LANGS:
        errors.append(f"meta.lang {meta['lang']!r} not in {sorted(LANGS)}")
    tags = meta["tags"]
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        errors.append("meta.tags must be a list of strings")
    return errors


def validate_record(record: Any) -> list[str]:
    """Return format errors for one record; an empty list means valid."""
    if not isinstance(record, dict):
        return ["record is not an object"]
    errors = _key_errors("record", record, set(TOP_KEYS))
    if errors:
        return errors
    if record["split"] not in SPLITS:
        errors.append(f"split {record['split']!r} not in {sorted(SPLITS)}")
    if not isinstance(record["message"], str) or not record["message"].strip():
        errors.append("message is empty")
    ctx_errors = _key_errors("context", record["context"], CONTEXT_KEYS)
    if not ctx_errors:
        ctx_errors = _context_errors(record["context"])
    errors += ctx_errors
    catalog = record["context"].get("catalog") if isinstance(record["context"], dict) else None
    catalog_ids = {c.get("id") for c in catalog or [] if isinstance(c, dict)}
    errors += _target_errors(record["target"], catalog_ids)
    errors += _meta_errors(record["meta"])
    if not errors:
        errors = _semantic_errors(record)
    return errors


def normalize_message(text: str) -> str:
    """Dedup key: NFKC, casefold, drop punctuation and symbols, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(ch for ch in text if unicodedata.category(ch)[0] not in "PS")
    return " ".join(kept.split())


def _mix_warnings(counts: dict[str, Counter], plan: dict) -> list[str]:
    warnings = []
    for name, expected in (("action", plan["actions_per_batch"]),
                           ("lang", plan["languages_per_batch"])):
        for key, want in expected.items():
            got = counts[name][key]
            if abs(got - want) > MIX_TOLERANCE:
                warnings.append(f"{name} {key}: {got}, plan {want}")
    for tag, spec in plan["edge_cases"].items():
        if counts["tag"][tag] < spec["min_per_batch"]:
            warnings.append(f"tag {tag}: {counts['tag'][tag]}, min {spec['min_per_batch']}")
    if unknown := set(counts["tag"]) - set(plan["edge_cases"]):
        warnings.append(f"unknown tags: {sorted(unknown)}")
    return warnings


def expected_split(batch: str, plan: dict) -> set[str]:
    """Splits allowed for a batch name like 'batch_09' under the generation plan."""
    number = int(batch.rsplit("_", 1)[-1])
    if number in plan["batches"]["test"]:
        return {"test"}
    return {"train", "val"} if number in plan["batches"]["train_val"] else set(SPLITS)


def check_batch(records: list[Any], plan: dict, seen_keys: set[str]) -> dict:
    """Validate a batch, find duplicates and compare its mix with the plan."""
    errors: dict[int, list[str]] = {}
    duplicates: list[int] = []
    keep: list[int] = []
    keys = set(seen_keys)
    counts: dict[str, Counter] = {"action": Counter(), "lang": Counter(), "tag": Counter()}
    for i, record in enumerate(records):
        problems = validate_record(record)
        if not problems and "batches" in plan and (
                record["split"] not in expected_split(record["meta"]["batch"], plan)):
            problems = [f"split {record['split']!r} not allowed for {record['meta']['batch']}"]
        if problems:
            errors[i] = problems
            continue
        key = normalize_message(record["message"])
        if key in keys:
            duplicates.append(i)
            continue
        keys.add(key)
        keep.append(i)
        counts["action"][record["target"]["action"]] += 1
        counts["lang"][record["meta"]["lang"]] += 1
        counts["tag"].update(record["meta"]["tags"])
    return {"errors": errors, "duplicates": duplicates, "keep": keep,
            "counts": {k: dict(v) for k, v in counts.items()},
            "mix_warnings": _mix_warnings(counts, plan)}


def _read_jsonl(path: Path) -> list[Any]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                rows.append(f"invalid JSON: {exc}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("batch", type=Path)
    parser.add_argument("--seen", type=Path, nargs="*", default=[])
    parser.add_argument("--plan", type=Path, default=PLAN_PATH)
    args = parser.parse_args(argv)

    seen = {normalize_message(r["message"]) for p in args.seen if p != args.batch
            for r in _read_jsonl(p) if isinstance(r, dict) and "message" in r}
    records = _read_jsonl(args.batch)
    report = check_batch(records, load_plan(args.plan), seen)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = CLEAN_DIR / args.batch.name
    out.write_text("".join(json.dumps(records[i], ensure_ascii=False) + "\n"
                           for i in report["keep"]), encoding="utf-8")

    for i, problems in report["errors"].items():
        print(f"line {i + 1}: " + "; ".join(problems))
    print(f"records {len(records)}, kept {len(report['keep'])}, "
          f"errors {len(report['errors'])}, duplicates {len(report['duplicates'])} -> {out}")
    print("counts:", json.dumps(report["counts"], ensure_ascii=False))
    for warning in report["mix_warnings"]:
        print("mix warning:", warning)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
