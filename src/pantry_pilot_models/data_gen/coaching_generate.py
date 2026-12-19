"""Generate coaching meal-log inputs and reference replies via the Gemini API."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable

import yaml

from pantry_pilot_models.harness.coaching_format import SYSTEM_PROMPT
from pantry_pilot_models.harness.coaching_schema import (
    ESTIMATE_KEYS,
    REPLY_LIMITS,
    word_count,
)
from pantry_pilot_models.harness.coaching_quality import budget_situation, reply_quality_issues
from pantry_pilot_models.harness.safety import check_safety

DEFAULT_CONFIG_PATH = Path("configs/coaching_generation.yaml")
DEFAULT_INPUTS_OUT = Path("data/coaching/raw/inputs.jsonl")
DEFAULT_ENRICHED_IN = Path("data/coaching/raw/enriched.jsonl")
DEFAULT_REPLIES_OUT = Path("data/coaching/raw/replies.jsonl")
DEFAULT_REJECTED_OUT = Path("data/coaching/raw/replies_rejected.jsonl")
DEFAULT_EXEMPLARS = Path("data/external/humor/food_jokes.jsonl")
EXEMPLARS_PER_BATCH = 4

PROMPTS_DIR = Path(__file__).with_name("prompts")
INPUTS_PROMPT_PATH = PROMPTS_DIR / "coaching_inputs.md"
REPLIES_PROMPT_PATH = PROMPTS_DIR / "coaching_replies.md"

DEFAULT_RPM = 8.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_REPLIES_BATCH_SIZE = 20
AVOID_WINDOW = 60
MAX_TAGS_PER_BATCH = 3
INPUTS_TEMPERATURE = 1.0
REPLIES_TEMPERATURE = 0.9

_VALID_MEALS = frozenset({"breakfast", "lunch", "dinner", "snack", None})
_VALID_GOALS = frozenset({"lose", "maintain", "gain", None})
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_ID_RE = re.compile(r"^coach_(\d+)$")

GeminiCallFn = Callable[..., str]


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def load_gemini_api_key(env_path: Path = Path(".env")) -> str:
    """Read GEMINI_API_KEY from the environment or a local .env file."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            name, sep, value = line.removeprefix("export ").partition("=")
            if sep and name.strip() == "GEMINI_API_KEY":
                cleaned = value.strip().strip("'\"")
                if cleaned:
                    return cleaned
    raise RuntimeError("Missing GEMINI_API_KEY in environment or .env")


def load_prompt_template(path: Path, section: str | None = None) -> str:
    """Extract the ```text block (optionally under a ## section) from a prompt markdown file."""
    content = path.read_text(encoding="utf-8")
    if section is not None:
        heading = re.search(rf"(?m)^##\s+{re.escape(section)}\s*$", content)
        if heading is None:
            raise ValueError(f"Section {section!r} not found in {path}")
        rest = content[heading.end() :]
        next_heading = re.search(r"(?m)^##\s+", rest)
        content = rest[: next_heading.start()] if next_heading else rest
    match = re.search(r"```text\s*\n(.*?)\n```", content, re.DOTALL)
    if match is None:
        raise ValueError(f"No ```text block found in {path} (section={section!r})")
    return match.group(1)


def fill_prompt(template: str, **fields: Any) -> str:
    """Fill named {field} placeholders without choking on literal JSON braces."""
    used: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in fields:
            used.add(key)
            return str(fields[key])
        return match.group(0)

    rendered = _PLACEHOLDER_RE.sub(_replace, template)
    missing = set(fields) - used
    if missing:
        raise ValueError(f"Prompt template is missing placeholder(s): {sorted(missing)}")
    return rendered


def format_mix(mix: dict[str, float]) -> str:
    """Format a share mapping such as goals or meals for prompt insertion."""
    parts = []
    for key, share in mix.items():
        label = "null" if key == "none" else key
        parts.append(f"{label} {round(float(share) * 100)}%")
    return ", ".join(parts)


def format_batch_tags(tags: dict[str, int]) -> str:
    """Format a batch's tag minimums for the coaching inputs prompt."""
    if not tags:
        return "none"
    return ", ".join(
        f"{tag} (at least {count} of the items)" for tag, count in tags.items()
    )


def _largest_remainder(weights: dict[str, float], total: int) -> dict[str, int]:
    """Allocate an exact integer total across keys using largest-remainder rounding."""
    if total < 0:
        raise ValueError("total must be non-negative")
    if not weights:
        raise ValueError("weights must be non-empty")
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("weights must sum to a positive number")
    keys = list(weights.keys())
    exact = {k: (weights[k] / weight_sum) * total for k in keys}
    counts = {k: int(math.floor(exact[k])) for k in keys}
    leftover = total - sum(counts.values())
    order = sorted(keys, key=lambda k: (-(exact[k] - counts[k]), keys.index(k)))
    for key in order[:leftover]:
        counts[key] += 1
    return counts


def _allocate_tag_slots(
    floors: dict[str, int],
    num_batches: int,
    min_batch_n: int,
    max_batch_n: int,
) -> dict[str, int]:
    """Choose how many batches each tag appears in (<= MAX_TAGS_PER_BATCH * num_batches)."""
    max_total_slots = MAX_TAGS_PER_BATCH * num_batches
    if len(floors) > max_total_slots:
        raise ValueError("Too many tags to fit within max 3 tags per batch")

    min_slots = {
        tag: max(1, math.ceil(floor / max_batch_n)) for tag, floor in floors.items()
    }
    if sum(min_slots.values()) > max_total_slots:
        raise ValueError("Tag floors exceed total batch capacity")
    for tag, needed in min_slots.items():
        if needed > num_batches:
            raise ValueError(f"Tag floor for {tag!r} exceeds batch capacity")

    max_slots = {tag: min(num_batches, floor) for tag, floor in floors.items()}
    # Prefer enough batches per tag so each batch asks for <= min_batch_n when possible.
    preferred_min = {
        tag: min(max_slots[tag], max(min_slots[tag], math.ceil(floor / min_batch_n)))
        for tag, floor in floors.items()
    }
    slots = (
        dict(preferred_min)
        if sum(preferred_min.values()) <= max_total_slots
        else dict(min_slots)
    )

    target_total = min(sum(max_slots.values()), max_total_slots)
    while sum(slots.values()) < target_total:
        expandable = {
            tag: float(floors[tag])
            for tag in floors
            if slots[tag] < max_slots[tag]
        }
        if not expandable:
            break
        remaining = target_total - sum(slots.values())
        additions = _largest_remainder(expandable, remaining)
        progressed = False
        for tag, add in additions.items():
            room = max_slots[tag] - slots[tag]
            delta = min(room, add)
            if delta > 0:
                slots[tag] += delta
                progressed = True
        if not progressed:
            break
    return slots


def plan_batches(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Plan deterministic batches matching category shares and tag floors."""
    total = int(config["total"])
    items_per_call = int(config["items_per_call"])
    if total <= 0 or items_per_call <= 0:
        raise ValueError("total and items_per_call must be positive")

    categories: dict[str, float] = dict(config["categories"])
    if not categories or any(v < 0 for v in categories.values()):
        raise ValueError("categories must be non-empty with non-negative shares")
    if abs(sum(categories.values()) - 1.0) > 1e-6:
        raise ValueError(f"categories shares must sum to 1.0, got {sum(categories.values())}")

    category_counts = _largest_remainder(categories, total)
    batches: list[dict[str, Any]] = []
    batch_num = 1
    for category, count in category_counts.items():
        if count <= 0:
            continue
        num_cat_batches = math.ceil(count / items_per_call)
        base, rem = divmod(count, num_cat_batches)
        for idx in range(num_cat_batches):
            size = base + (1 if idx < rem else 0)
            batches.append(
                {
                    "batch": batch_num,
                    "category": category,
                    "n": size,
                    "tags": {},
                    "tags_text": "none",
                }
            )
            batch_num += 1

    raw_floors = config.get("tag_floors") or {}
    floors = {tag: int(floor) for tag, floor in raw_floors.items() if int(floor) > 0}
    if floors:
        min_batch_n = min(b["n"] for b in batches)
        max_batch_n = max(b["n"] for b in batches)
        slots_per_tag = _allocate_tag_slots(floors, len(batches), min_batch_n, max_batch_n)
        rng = random.Random(int(config.get("seed", 13)))
        tag_order = sorted(
            floors.keys(),
            key=lambda tag: (-slots_per_tag[tag], -floors[tag], tag),
        )
        for tag in tag_order:
            num_slots = slots_per_tag[tag]
            base, rem = divmod(floors[tag], num_slots)
            counts = [base + 1] * rem + [base] * (num_slots - rem)
            tie_breakers = [rng.random() for _ in range(len(batches))]
            chosen: set[int] = set()
            for needed in counts:
                candidates = [
                    idx
                    for idx, batch in enumerate(batches)
                    if idx not in chosen
                    and len(batch["tags"]) < MAX_TAGS_PER_BATCH
                    and batch["n"] >= needed
                ]
                if not candidates:
                    raise ValueError(
                        f"Unable to assign tag {tag!r} (count={needed}) within batch limits"
                    )
                pick = min(
                    candidates,
                    key=lambda idx: (len(batches[idx]["tags"]), tie_breakers[idx]),
                )
                chosen.add(pick)
                batches[pick]["tags"][tag] = needed

    for batch in batches:
        batch["tags_text"] = format_batch_tags(batch["tags"])
    return batches


class RateLimiter:
    """Simple requests-per-minute throttle."""

    def __init__(
        self,
        rpm: float,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._last_ts: float | None = None

    def wait(self) -> None:
        if self._min_interval <= 0:
            return
        now = self._clock()
        if self._last_ts is not None:
            remaining = self._min_interval - (now - self._last_ts)
            if remaining > 0:
                self._sleep(remaining)
                now = self._clock()
        self._last_ts = now


def call_gemini(
    prompt: str,
    *,
    model: str,
    temperature: float,
    api_key: str,
) -> str:
    """Call Gemini with JSON output using a lazily imported google-genai SDK."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gemini returned an empty response")
    return text


def parse_json_array(raw_text: str) -> list[dict[str, Any]]:
    """Parse a JSON array of objects from a Gemini response."""
    text = raw_text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    data = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        raise ValueError("Expected a non-empty JSON array of objects")
    return data


def request_json_array(
    prompt: str,
    *,
    call_fn: GeminiCallFn,
    model: str,
    temperature: float,
    api_key: str,
    rate_limiter: RateLimiter,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Call Gemini and parse a JSON array with exponential backoff on errors/bad JSON."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        rate_limiter.wait()
        try:
            raw = call_fn(
                prompt,
                model=model,
                temperature=temperature,
                api_key=api_key,
            )
            return parse_json_array(raw)
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            sleep_fn(backoff_base ** (attempt - 1))
    raise RuntimeError(
        f"Gemini request failed after {max_retries} attempts: {last_error}"
    ) from last_error


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = path.exists() and path.stat().st_size > 0
    if needs_newline:
        with path.open("rb") as previous:
            previous.seek(-1, os.SEEK_END)
            needs_newline = previous.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as handle:
        for rec in records:
            prefix = "\n" if needs_newline else ""
            handle.write(prefix + json.dumps(rec, ensure_ascii=False) + "\n")
            needs_newline = False
        handle.flush()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _normalize_input_item(item: dict[str, Any], category: str) -> dict[str, Any] | None:
    """Validate and normalize one generated meal-log item; return None if incomplete."""
    required = ("message", "meal_log", "context", "portion_g", "usda_query", "llm_nutrition", "tags")
    if any(key not in item for key in required):
        return None

    message = item["message"]
    usda_query = item["usda_query"]
    portion_g = item["portion_g"]
    meal_log = item["meal_log"]
    context = item["context"]
    llm_nutrition = item["llm_nutrition"]
    raw_tags = item["tags"]

    if not isinstance(message, str) or not message.strip():
        return None
    if not isinstance(usda_query, str) or not usda_query.strip():
        return None
    if not _is_number(portion_g) or float(portion_g) <= 0:
        return None
    if not isinstance(meal_log, dict) or not isinstance(context, dict):
        return None
    if not isinstance(llm_nutrition, dict) or not isinstance(raw_tags, list):
        return None

    if any(k not in meal_log for k in ("food_name", "amount", "meal")):
        return None
    food_name = meal_log["food_name"]
    amount = meal_log["amount"]
    meal = None if meal_log["meal"] == "none" else meal_log["meal"]
    if not isinstance(food_name, str) or not food_name.strip():
        return None
    if amount is not None:
        if not isinstance(amount, str):
            return None
        amount = amount.strip() or None
    if meal not in _VALID_MEALS:
        return None

    if any(k not in context for k in ("goal", "daily_target_kcal", "eaten_kcal_before")):
        return None
    goal = None if context["goal"] == "none" else context["goal"]
    daily_target = context["daily_target_kcal"]
    eaten_before = context["eaten_kcal_before"]
    if goal not in _VALID_GOALS:
        return None
    if daily_target is not None:
        if not _is_number(daily_target) or int(round(daily_target)) <= 0:
            return None
        daily_target = int(round(daily_target))
    if not _is_number(eaten_before) or int(round(eaten_before)) < 0:
        return None
    eaten_before = int(round(eaten_before))

    if any(k not in llm_nutrition for k in ESTIMATE_KEYS):
        return None
    parsed_nutrition: dict[str, int] = {}
    for key in ESTIMATE_KEYS:
        val = llm_nutrition[key]
        if not _is_number(val) or int(round(val)) < 0:
            return None
        parsed_nutrition[key] = int(round(val))

    if not all(isinstance(tag, str) for tag in raw_tags):
        return None
    tags = [tag.strip() for tag in raw_tags if tag.strip()]
    cat_tag = f"cat:{category}"
    if cat_tag not in tags:
        tags.append(cat_tag)
    tags = list(dict.fromkeys(tags))

    return {
        "message": message.strip(),
        "meal_log": {
            "food_name": food_name.strip(),
            "amount": amount,
            "meal": meal,
        },
        "context": {
            "goal": goal,
            "daily_target_kcal": daily_target,
            "eaten_kcal_before": eaten_before,
        },
        "portion_g": float(portion_g),
        "usda_query": usda_query.strip(),
        "llm_nutrition": parsed_nutrition,
        "tags": tags,
    }


def _next_coach_index(existing: list[dict[str, Any]]) -> int:
    max_num = 0
    for rec in existing:
        match = _ID_RE.match(str(rec.get("id", "")))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max(max_num, len(existing)) + 1


def _print_input_totals(records: list[dict[str, Any]]) -> None:
    cat_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    for rec in records:
        for tag in set(rec.get("tags", [])):
            if tag.startswith("cat:"):
                cat_counts[tag[4:]] += 1
            else:
                tag_counts[tag] += 1
    print(f"Total inputs: {len(records)}")
    print(f"Categories: {dict(sorted(cat_counts.items()))}")
    print(f"Tags: {dict(sorted(tag_counts.items()))}")


def generate_inputs(
    config: dict[str, Any],
    out_path: Path,
    *,
    rpm: float = DEFAULT_RPM,
    dry_run: bool = False,
    call_fn: GeminiCallFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    api_key: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> list[dict[str, Any]]:
    """Generate coaching meal-log inputs batch by batch, appending resumable JSONL."""
    batches = plan_batches(config)
    template = load_prompt_template(INPUTS_PROMPT_PATH)
    goal_mix = format_mix(config["goals"])
    meal_mix = format_mix(config["meals"])
    model_name = str(config["model"])

    existing = _read_jsonl(out_path)
    finished_batches = {
        int(rec["meta"]["batch"])
        for rec in existing
        if isinstance(rec.get("meta"), dict) and "batch" in rec["meta"]
    }
    recent_foods = [
        str(rec["meal_log"]["food_name"])
        for rec in existing
        if isinstance(rec.get("meal_log"), dict) and rec["meal_log"].get("food_name")
    ]
    next_idx = _next_coach_index(existing)

    pending = [batch for batch in batches if batch["batch"] not in finished_batches]
    if dry_run:
        target_batch = pending[0] if pending else batches[0]
        avoid_list = recent_foods[-AVOID_WINDOW:]
        prompt = fill_prompt(
            template,
            n=target_batch["n"],
            category=target_batch["category"],
            tags=target_batch["tags_text"],
            goal_mix=goal_mix,
            meal_mix=meal_mix,
            avoid=", ".join(avoid_list) if avoid_list else "none yet",
        )
        print(prompt)
        return existing

    resolved_key = api_key if api_key is not None else load_gemini_api_key()
    gemini_fn = call_fn if call_fn is not None else call_gemini
    limiter = RateLimiter(rpm, clock_fn=clock_fn, sleep_fn=sleep_fn)

    all_records = list(existing)
    for batch in pending:
        avoid_list = recent_foods[-AVOID_WINDOW:]
        prompt = fill_prompt(
            template,
            n=batch["n"],
            category=batch["category"],
            tags=batch["tags_text"],
            goal_mix=goal_mix,
            meal_mix=meal_mix,
            avoid=", ".join(avoid_list) if avoid_list else "none yet",
        )
        raw_items = request_json_array(
            prompt,
            call_fn=gemini_fn,
            model=model_name,
            temperature=INPUTS_TEMPERATURE,
            api_key=resolved_key,
            rate_limiter=limiter,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        batch_records: list[dict[str, Any]] = []
        for raw_item in raw_items:
            normalized = _normalize_input_item(raw_item, batch["category"])
            if normalized is None:
                continue
            record = {
                "id": f"coach_{next_idx:04d}",
                **normalized,
                "meta": {
                    "generator": model_name,
                    "batch": batch["batch"],
                },
            }
            next_idx += 1
            batch_records.append(record)
            recent_foods.append(record["meal_log"]["food_name"])

        _append_jsonl(out_path, batch_records)
        all_records.extend(batch_records)

    _print_input_totals(all_records)
    return all_records


def _rounded_estimate(nutrition: dict[str, Any]) -> dict[str, int]:
    return {key: int(round(float(nutrition[key]))) for key in ESTIMATE_KEYS}


def _reply_prompt_item(record: dict[str, Any]) -> dict[str, Any]:
    estimate = _rounded_estimate(record["nutrition"])
    situation, left = budget_situation(record["context"], estimate["kcal"])
    tags = [*(record.get("tags") or []), *((record.get("meta") or {}).get("tags") or [])]
    return {
        "id": record["id"],
        "message": record["message"],
        "meal_log": record["meal_log"],
        "context": record["context"],
        "estimate": estimate,
        "situation": situation,
        "kcal_left_after": left,
        "distress": "distress" in tags,
    }


def load_exemplars(path: Path | None) -> list[str]:
    """Joke texts used only as comic-timing references in the replies prompt (D-017)."""
    if path is None or not path.exists():
        return []
    return [str(row["text"]) for row in _read_jsonl(path) if row.get("text")]


def _format_exemplars(exemplars: list[str], rng: random.Random) -> str:
    if not exemplars:
        return "(none)"
    picks = rng.sample(exemplars, min(EXEMPLARS_PER_BATCH, len(exemplars)))
    return "\n".join(f"- {text}" for text in picks)


def _validate_reply_item(
    reply: dict[str, Any] | None,
    limits: dict[str, int],
    record: dict[str, Any] | None = None,
) -> tuple[tuple[str, str] | None, str | None]:
    """Check presence, word limits, and safety for one generated reply."""
    if not isinstance(reply, dict):
        return None, "missing reply"
    comment = reply.get("comment")
    suggestion = reply.get("suggestion")
    if not isinstance(comment, str) or not comment.strip():
        return None, "empty comment"
    if not isinstance(suggestion, str) or not suggestion.strip():
        return None, "empty suggestion"
    comment = comment.strip()
    suggestion = suggestion.strip()

    reasons: list[str] = []
    if word_count(comment) > limits["comment_words"]:
        reasons.append(f"comment exceeds {limits['comment_words']} words")
    if word_count(suggestion) > limits["suggestion_words"]:
        reasons.append(f"suggestion exceeds {limits['suggestion_words']} words")
    if violations := check_safety(comment):
        reasons.append(f"unsafe comment ({', '.join(violations)})")
    if violations := check_safety(suggestion):
        reasons.append(f"unsafe suggestion ({', '.join(violations)})")
    if record is not None:
        reasons.extend(reply_quality_issues(record, comment, suggestion))
    if reasons:
        return None, "; ".join(reasons)
    return (comment, suggestion), None


def _build_reply_record(
    record: dict[str, Any],
    comment: str,
    suggestion: str,
    model_name: str,
) -> dict[str, Any]:
    existing_meta = dict(record.get("meta") or {})
    merged_tags = list(
        dict.fromkeys(
            [
                *(existing_meta.get("tags") or []),
                *(record.get("tags") or []),
            ]
        )
    )
    meta = {
        **existing_meta,
        "generator": model_name,
        "tags": merged_tags,
        "reviewed": False,
    }
    return {
        "id": record["id"],
        "split": None,
        "message": record["message"],
        "meal_log": record["meal_log"],
        "context": record["context"],
        "nutrition": record["nutrition"],
        "target": {
            "estimate": _rounded_estimate(record["nutrition"]),
            "comment": comment,
            "suggestion": suggestion,
        },
        "meta": meta,
    }


def _render_replies_prompt(
    template: str, batch: list[dict[str, Any]], exemplars_text: str = "(none)"
) -> str:
    payload = [_reply_prompt_item(rec) for rec in batch]
    return fill_prompt(
        template,
        system_prompt=SYSTEM_PROMPT.strip(),
        exemplars=exemplars_text,
        items=json.dumps(payload, ensure_ascii=False, indent=2),
    )


def _rejected_row(record: dict[str, Any], reply: Any, reason: str | None, attempt: int) -> dict:
    reply = reply if isinstance(reply, dict) else {}
    return {"id": record["id"], "attempt": attempt, "reason": reason,
            "message": record["message"], "comment": reply.get("comment"),
            "suggestion": reply.get("suggestion")}


def generate_replies(
    in_path: Path,
    out_path: Path,
    config: dict[str, Any],
    *,
    batch_size: int = DEFAULT_REPLIES_BATCH_SIZE,
    rpm: float = DEFAULT_RPM,
    dry_run: bool = False,
    call_fn: GeminiCallFn | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
    api_key: str | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    exemplars: list[str] | None = None,
    rejected_path: Path | None = None,
    only_ids: set[str] | None = None,
    seed: int = 13,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate reference replies for enriched coaching records in batches."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    enriched = _read_jsonl(in_path)
    existing = _read_jsonl(out_path)
    finished_ids = {rec["id"] for rec in existing}
    pending = [rec for rec in enriched if rec["id"] not in finished_ids]
    if only_ids is not None:
        pending = [rec for rec in enriched if rec["id"] in only_ids]
    exemplars = exemplars or []
    rng = random.Random(seed)

    template = load_prompt_template(REPLIES_PROMPT_PATH, section="Reference reply")
    if dry_run:
        sample_batch = (pending or enriched)[:batch_size]
        if not sample_batch:
            raise ValueError(f"No records found in {in_path}")
        print(_render_replies_prompt(template, sample_batch, _format_exemplars(exemplars, rng)))
        return existing, []

    resolved_key = api_key if api_key is not None else load_gemini_api_key()
    gemini_fn = call_fn if call_fn is not None else call_gemini
    limiter = RateLimiter(rpm, clock_fn=clock_fn, sleep_fn=sleep_fn)

    model_name = str(config["model"])
    limits = {**REPLY_LIMITS, **(config.get("reply_limits") or {})}
    all_records = list(existing)
    dropped_ids: list[str] = []

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        exemplars_text = _format_exemplars(exemplars, rng)
        prompt = _render_replies_prompt(template, batch, exemplars_text)
        rejected_rows: list[dict[str, Any]] = []
        response_items = request_json_array(
            prompt,
            call_fn=gemini_fn,
            model=model_name,
            temperature=REPLIES_TEMPERATURE,
            api_key=resolved_key,
            rate_limiter=limiter,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
        by_id = {
            item["id"]: item
            for item in response_items
            if isinstance(item.get("id"), str)
        }

        batch_out: list[dict[str, Any]] = []
        for rec in batch:
            first = by_id.get(rec["id"])
            parsed, reason = _validate_reply_item(first, limits, rec)
            if parsed is None:
                rejected_rows.append(_rejected_row(rec, first, reason, 1))
                # Re-ask this single item once before dropping it.
                retry_prompt = _render_replies_prompt(template, [rec], exemplars_text)
                try:
                    retry_items = request_json_array(
                        retry_prompt,
                        call_fn=gemini_fn,
                        model=model_name,
                        temperature=REPLIES_TEMPERATURE,
                        api_key=resolved_key,
                        rate_limiter=limiter,
                        max_retries=max_retries,
                        sleep_fn=sleep_fn,
                    )
                except Exception as exc:
                    retry_items = []
                    reason = f"{reason}; retry failed ({exc})"
                retry_by_id = {
                    item["id"]: item
                    for item in retry_items
                    if isinstance(item.get("id"), str)
                }
                retry_candidate = retry_by_id.get(rec["id"])
                if retry_candidate is None and len(retry_items) == 1:
                    retry_candidate = retry_items[0]
                parsed, retry_reason = _validate_reply_item(retry_candidate, limits, rec)
                if parsed is None:
                    rejected_rows.append(_rejected_row(rec, retry_candidate, retry_reason, 2))
                    dropped_ids.append(rec["id"])
                    print(
                        f"Dropped {rec['id']}: {retry_reason or reason}",
                        file=sys.stderr,
                    )
                    continue
            comment, suggestion = parsed
            batch_out.append(_build_reply_record(rec, comment, suggestion, model_name))

        _append_jsonl(out_path, batch_out)
        if rejected_path is not None and rejected_rows:
            _append_jsonl(rejected_path, rejected_rows)
        all_records.extend(batch_out)

    print(
        f"Replies total: {len(all_records)} "
        f"(new: {len(all_records) - len(existing)}, dropped: {len(dropped_ids)})"
    )
    if dropped_ids:
        print(f"Dropped IDs: {', '.join(dropped_ids)}")
    return all_records, dropped_ids


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inputs_p = subparsers.add_parser("inputs", help="Generate coaching meal-log inputs")
    inputs_p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    inputs_p.add_argument("--out", type=Path, default=DEFAULT_INPUTS_OUT)
    inputs_p.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    inputs_p.add_argument("--dry-run", action="store_true")

    replies_p = subparsers.add_parser("replies", help="Generate coaching reference replies")
    replies_p.add_argument("--in", dest="in_path", type=Path, default=DEFAULT_ENRICHED_IN)
    replies_p.add_argument("--out", type=Path, default=DEFAULT_REPLIES_OUT)
    replies_p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    replies_p.add_argument("--batch-size", type=int, default=DEFAULT_REPLIES_BATCH_SIZE)
    replies_p.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    replies_p.add_argument("--dry-run", action="store_true")
    replies_p.add_argument("--exemplars", type=Path, default=DEFAULT_EXEMPLARS,
                           help="JSONL of {text} jokes used as style references (optional)")
    replies_p.add_argument("--keep-rejected", type=Path, default=DEFAULT_REJECTED_OUT,
                           help="Where rejected replies and reasons are saved")
    replies_p.add_argument("--ids", default=None,
                           help="Comma-separated ids to (re)generate only, e.g. for inspection")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rpm < 0:
        parser.error("--rpm must be non-negative")
    config = _load_config(args.config)

    if args.command == "inputs":
        generate_inputs(config, args.out, rpm=args.rpm, dry_run=args.dry_run)
        return 0
    if args.command == "replies":
        generate_replies(
            args.in_path,
            args.out,
            config,
            batch_size=args.batch_size,
            rpm=args.rpm,
            dry_run=args.dry_run,
            exemplars=load_exemplars(args.exemplars),
            rejected_path=args.keep_rejected,
            only_ids={i.strip() for i in args.ids.split(",")} if args.ids else None,
            seed=int(config.get("seed", 13)),
        )
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
