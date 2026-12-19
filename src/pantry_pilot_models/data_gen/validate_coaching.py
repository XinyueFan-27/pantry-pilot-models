"""Validate, deduplicate, and summarize coaching records."""

import argparse
from collections import Counter
from pathlib import Path
import re
from typing import Annotated, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import yaml

from pantry_pilot_models.harness.coaching_schema import (
    ESTIMATE_KEYS, REPLY_LIMITS, CoachingReply, Estimate, word_count,
)
from pantry_pilot_models.harness.coaching_quality import (
    budget_situation, first_word, reply_quality_issues,
)
from pantry_pilot_models.harness.safety import check_safety

from .make_splits import _write_jsonl
from .validate_intents import _read_jsonl

CONFIG_PATH = Path("configs/coaching_generation.yaml")

_Nonempty = Annotated[str, Field(min_length=1)]
_Nonnegative = Annotated[int, Field(ge=0)]
_Nutrient = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


class _Meal(_Strict):
    food_name: _Nonempty
    amount: _Nonempty | None
    meal: Literal["breakfast", "lunch", "dinner", "snack"] | None


class _Context(_Strict):
    goal: Literal["lose", "maintain", "gain"] | None
    daily_target_kcal: Annotated[int, Field(gt=0)] | None
    eaten_kcal_before: _Nonnegative


class _Nutrition(_Strict):
    portion_g: float = Field(gt=0, allow_inf_nan=False)
    kcal: _Nutrient
    protein_g: _Nutrient
    carbs_g: _Nutrient
    fat_g: _Nutrient
    source: Literal["usda", "llm"]
    fdc_id: Annotated[int, Field(gt=0)] | None
    usda_query: _Nonempty


class _Meta(_Strict):
    # Generation can attach provenance such as batch and the original estimate.
    model_config = ConfigDict(extra="allow")

    generator: _Nonempty
    tags: list[_Nonempty]
    reviewed: bool
    llm_nutrition: Estimate | None = None


class _Record(_Strict):
    id: _Nonempty
    # The reply generator leaves assignment to the split CLI.
    split: Literal["train", "val", "test"] | None
    message: _Nonempty
    meal_log: _Meal
    context: _Context
    nutrition: _Nutrition
    target: CoachingReply
    meta: _Meta


def category_of(record: dict) -> str:
    categories = [tag[4:] for tag in record["meta"]["tags"] if tag.startswith("cat:")]
    if len(categories) != 1 or not categories[0].strip():
        raise ValueError("meta.tags must contain exactly one nonempty cat:<name> tag")
    return categories[0]


def _validate(record: dict, limits: dict) -> list[str]:
    try:
        row = _Record.model_validate(record)
    except ValidationError as error:
        return [
            f"{'.'.join(map(str, entry['loc']))}: {entry['msg']}"
            for entry in error.errors(include_input=False, include_url=False)
        ]

    errors = []
    if sum(char.isascii() for char in row.message) / len(row.message) < 0.9:
        errors.append("message: ASCII share below 0.9")
    if (row.nutrition.source == "usda") != (row.nutrition.fdc_id is not None):
        errors.append("nutrition.fdc_id: required for usda and null for llm")
    for key in ESTIMATE_KEYS:
        if getattr(row.target.estimate, key) != round(getattr(row.nutrition, key)):
            errors.append(f"target.estimate.{key}: differs from rounded nutrition")
    for name in ("comment", "suggestion"):
        text = getattr(row.target, name)
        if word_count(text) > limits[f"{name}_words"]:
            errors.append(f"target.{name}: word limit exceeded")
        if violations := check_safety(text):
            errors.append(f"target.{name}: {', '.join(violations)}")
    # Count terminal punctuation followed by whitespace or the end of the reply.
    if len(re.findall(r"[^.!?\s](?:.*?)(?:[.!?]+(?=\s|$)|$)", row.target.comment, re.S)) > 2:
        errors.append("target.comment: exceeds two sentences")
    errors.extend(f"target: {issue}" for issue in
                  reply_quality_issues(record, row.target.comment, row.target.suggestion))
    try:
        category_of(record)
    except ValueError as error:
        errors.append(str(error))
    return errors


def validate_record(record: dict) -> list[str]:
    return _validate(record, REPLY_LIMITS)


def normalize_message(text: str) -> str:
    clean = "".join(char for char in text.lower() if not unicodedata.category(char).startswith("P"))
    return " ".join(clean.split())


def _report(records: list[dict], plan: dict) -> None:
    total = len(records)
    print(f"Accepted: {total}")
    print(f"Categories: {dict(sorted(Counter(map(category_of, records)).items()))}")
    tags = Counter(tag for row in records for tag in set(row["meta"]["tags"]))
    for tag, floor in plan.get("tag_floors", {}).items():
        print(f"Tag {tag}: {tags[tag]}/{floor}")
    for group, key in (("context", "goal"), ("meal_log", "meal"), ("nutrition", "source")):
        counts = Counter(row[group][key] or "none" for row in records)
        print(f"{key} shares: " + ", ".join(
            f"{value}={count / total:.1%}" for value, count in sorted(counts.items())
        ))
    situations = Counter(
        budget_situation(row["context"], row["target"]["estimate"]["kcal"])[0] for row in records
    )
    print("Budget situations: " + ", ".join(f"{k}={v}" for k, v in sorted(situations.items())))
    openers = Counter(first_word(row["target"]["comment"]) for row in records)
    print("Top comment openers: " + ", ".join(
        f"{word}={count / total:.1%}" for word, count in openers.most_common(8)
    ))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    plan = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    limits = {**REPLY_LIMITS, **plan.get("reply_limits", {})}
    accepted, seen_messages, seen_ids = [], set(), set()
    for index, record in enumerate(_read_jsonl(args.input), 1):
        errors = _validate(record, limits)
        if not errors:
            message = normalize_message(record["message"])
            if message in seen_messages:
                errors.append("duplicate normalized message")
            if record["id"] in seen_ids:
                errors.append("duplicate id")
        if errors:
            print(f"Reject record {index}: {'; '.join(errors)}")
            continue
        seen_messages.add(message)
        seen_ids.add(record["id"])
        accepted.append(record)
    _write_jsonl(args.out, accepted)
    _report(accepted, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
