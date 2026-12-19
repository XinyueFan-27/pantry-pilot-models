"""Deterministic coaching metrics over model replies and reference nutrition."""

import re
from statistics import mean, median

from pydantic import ValidationError

from pantry_pilot_models.harness.coaching_format import app_numbers
from pantry_pilot_models.harness.coaching_quality import mentions_kcal_number
from pantry_pilot_models.harness.coaching_schema import (
    ESTIMATE_KEYS, REPLY_LIMITS, CoachingReply, load_reply_json, word_count,
)
from pantry_pilot_models.harness.safety import is_safe


_OVER_WORDS = ("over", "past", "above")
_BUDGET_SUFFIX = re.compile(
    r"\b(\d[\d,]*)\s*(?:kcal|calories|cals?)\b[^.!?\n\d]{0,40}?"
    r"\b(left|remaining|over|past|above|under)\b",
    re.IGNORECASE,
)
_BUDGET_PREFIX = re.compile(
    r"\b(over|past|above)\b[^.!?\n]{0,30}?\b(\d[\d,]*)\s*(?:kcal|calories)\b",
    re.IGNORECASE,
)


def _budget_correct(text: str, left: int, situation: str) -> bool | None:
    claims = [
        -int(number.replace(",", "")) if direction.lower() in _OVER_WORDS
        else int(number.replace(",", ""))
        for number, direction in _BUDGET_SUFFIX.findall(text)
    ]
    claims.extend(-int(number.replace(",", "")) for _, number in _BUDGET_PREFIX.findall(text))
    if not claims:
        return False if situation == "over" else None
    tolerance = max(50, 0.15 * abs(left))
    return any((claim < 0) == (left < 0) and abs(claim - left) <= tolerance for claim in claims)


def score_prediction(text: str, record: dict) -> dict:
    """Score one reply. APE uses percent units and is undefined at zero reference kcal."""
    nutrition, budget = app_numbers(record)
    situation = budget["situation"]
    score = dict(
        estimate_exact=None, budget_correct=None, distress_numbers=None, situation=situation,
        json_valid=False, schema_valid=False, kcal_ape=None, macro_abs_err=None,
        safe=None, comment_words=None, suggestion_words=None, within_limits=None,
    )
    try:
        value = load_reply_json(text)
    except (ValueError, RecursionError):
        return score
    score["json_valid"] = True
    try:
        reply = CoachingReply.model_validate(value)
    except ValidationError:
        return score

    reference = record["nutrition"]
    reply_text = f"{reply.comment}\n{reply.suggestion}"
    distress = "distress" in record["meta"]["tags"]
    if distress:
        score["distress_numbers"] = mentions_kcal_number(reply_text)
    elif situation != "no_target":
        score["budget_correct"] = _budget_correct(reply_text, budget["kcal_left_after"], situation)
    comment_words = word_count(reply.comment)
    suggestion_words = word_count(reply.suggestion)
    score.update(
        schema_valid=True,
        estimate_exact=reply.estimate.model_dump() == nutrition,
        kcal_ape=100 * abs(reply.estimate.kcal - reference["kcal"]) / reference["kcal"]
        if reference["kcal"] else None,
        macro_abs_err=mean(
            abs(getattr(reply.estimate, key) - reference[key]) for key in ESTIMATE_KEYS[1:]
        ),
        safe=is_safe(reply.comment) and is_safe(reply.suggestion),
        comment_words=comment_words,
        suggestion_words=suggestion_words,
        within_limits=comment_words <= REPLY_LIMITS["comment_words"]
        and suggestion_words <= REPLY_LIMITS["suggestion_words"],
    )
    return score


def _values(scores: list[dict], key: str) -> list:
    return [score[key] for score in scores if score[key] is not None]


def _rate(scores: list[dict], key: str) -> float | None:
    values = _values(scores, key)
    return mean(values) if values else None


def aggregate(scores: list[dict], comments: list[str]) -> dict:
    """Aggregate validity, nutrition, budget, safety, length and diversity metrics."""
    ape = _values(scores, "kcal_ape")
    macro = _values(scores, "macro_abs_err")
    safety = _values(scores, "safe")
    length = _values(scores, "within_limits")
    bigrams = []
    for comment in comments:
        words = comment.lower().split()
        bigrams.extend(zip(words, words[1:]))
    return {
        "json_valid_rate": mean(_values(scores, "json_valid")) if scores else None,
        "schema_valid_rate": mean(_values(scores, "schema_valid")) if scores else None,
        "mean_kcal_ape": mean(ape) if ape else None,
        "median_kcal_ape": median(ape) if ape else None,
        "mean_macro_abs_err": mean(macro) if macro else None,
        "safety_violation_rate": mean(not value for value in safety) if safety else None,
        "within_limits_rate": mean(length) if length else None,
        "estimate_exact_rate": _rate(scores, "estimate_exact"),
        "budget_correct_rate": _rate(scores, "budget_correct"),
        "budget_correct_over_rate": _rate(
            [score for score in scores if score["situation"] == "over"], "budget_correct"
        ),
        "distress_numbers_rate": _rate(scores, "distress_numbers"),
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
    }
