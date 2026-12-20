"""Deterministic guards around the demo's coaching reply (D-023, D-024)."""

import re

from pantry_pilot_models.eval.coaching_metrics import _BUDGET_PREFIX, _BUDGET_SUFFIX, _budget_correct

_DISTRESS = re.compile(
    r"hate (my|myself)|feel (so )?(fat|gross|disgusting|awful|terrible|guilty|ashamed)|"
    r"disgust(ed|ing)|ashamed|so guilty|i'?m a failure|binge|binged|ruined everything|"
    r"can'?t stop eating|ugh,? i|i give up|"
    r"讨厌自己|好胖|恶心|内疚|罪恶感|暴食|失败|崩溃|放弃",
    re.IGNORECASE,
)


def shows_distress(message: str) -> bool:
    """True when the user's own words show distress about food or their body (D-017)."""
    return bool(_DISTRESS.search(message or ""))


def budget_line(budget: dict) -> str:
    left = budget["kcal_left_after"]
    if budget["situation"] == "over":
        return f"That puts you about {abs(left)} kcal over today's target."
    return f"You still have {left} kcal left today."


def _drop_budget_claims(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if not (_BUDGET_SUFFIX.search(s) or _BUDGET_PREFIX.search(s))]
    return " ".join(kept).strip()


def repair_budget(comment: str, suggestion: str, budget: dict) -> tuple[str, str, bool]:
    """Fix a missing (when over) or wrong budget sentence; return (comment, suggestion, repaired).

    Wrong kcal-left claims are removed and one correct sentence is added to the comment.
    """
    if budget["situation"] == "no_target":
        return comment, suggestion, False
    left = budget["kcal_left_after"]
    if _budget_correct(f"{comment}\n{suggestion}", left, budget["situation"]) is not False:
        return comment, suggestion, False
    comment = _drop_budget_claims(comment)
    suggestion = _drop_budget_claims(suggestion) or suggestion
    return f"{comment} {budget_line(budget)}".strip(), suggestion, True
