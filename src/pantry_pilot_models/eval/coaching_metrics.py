"""Deterministic coaching metrics over model replies and reference nutrition."""

from statistics import mean, median

from pydantic import ValidationError

from pantry_pilot_models.harness.coaching_schema import (
    ESTIMATE_KEYS, REPLY_LIMITS, CoachingReply, load_reply_json, word_count,
)
from pantry_pilot_models.harness.safety import is_safe


def score_prediction(text: str, record: dict) -> dict:
    """Score one reply. APE uses percent units and is undefined at zero reference kcal."""
    score = dict(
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
    comment_words = word_count(reply.comment)
    suggestion_words = word_count(reply.suggestion)
    score.update(
        schema_valid=True,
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


def aggregate(scores: list[dict], comments: list[str]) -> dict:
    """Compute safety and length rates over schema-valid outputs."""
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
        "distinct_2": len(set(bigrams)) / len(bigrams) if bigrams else 0.0,
    }
