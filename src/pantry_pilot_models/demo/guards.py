"""Deterministic guards around the demo's coaching reply (D-023, D-024)."""

import re

from pantry_pilot_models.eval.coaching_metrics import _BUDGET_PREFIX, _BUDGET_SUFFIX, _budget_correct

_DISTRESS = re.compile(
    r"hate (my|myself)|feel (so )?(fat|gross|disgusting|awful|terrible|guilty|ashamed)|"
    r"disgust(ed|ing)|ashamed|so guilty|i'?m a failure|binge|binged|ruined everything|"
    r"can'?t stop eating|ugh,? i|i give up|"
    # Added 12/21 from train-split distress messages (D-027); the test split was not used to write them.
    r"\b(such a|like a|fat) (pig|whale|cow)\b|\bpig\b[^a-z]*$|lost control|out of control|"
    r"(zero|no) (self[- ]control|willpower)|lack of willpower|"
    r"ruin(ed|ing)? (my|the|all|everything|it all)|ruin everything|did i ruin|blew it|"
    r"why (do|did) i (keep|always|do this|have|order|lose|overeat)|keep (doing this|messing up|ruining)|"
    r"terrified|panick?(ed|ing)?\b|freak(ing|ed) out|anxious about|stressed (out )?about|so stressed|"
    r"gonna (cry|get fat)|\bcry(ing)?\b|😭|😞|😢|caved|fell off the wagon|"
    r"feel(ing)? (so )?(bad|awful|sick|weak|horrible) (about|thinking|looking)|feel(ing)? so weak|"
    r"hate (how|that|looking|my (body|lack|self))|lose control|like such a failure|"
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


def _claim_ok(sentence: str, budget: dict) -> bool | None:
    """None when the sentence makes no budget claim, else whether its claim is right."""
    if not (_BUDGET_SUFFIX.search(sentence) or _BUDGET_PREFIX.search(sentence)):
        return None
    return bool(_budget_correct(sentence, budget["kcal_left_after"], budget["situation"]))


def _keep_right_claims(text: str, budget: dict) -> tuple[str, bool, bool]:
    """Drop sentences with a wrong budget claim; return (text, dropped_any, has_right_claim)."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    verdicts = [_claim_ok(s, budget) for s in sentences]
    kept = [s for s, v in zip(sentences, verdicts) if v is not False]
    return " ".join(kept).strip(), False in verdicts, True in verdicts


def repair_budget(comment: str, suggestion: str, budget: dict) -> tuple[str, str, bool]:
    """Remove wrong budget sentences and make sure one right one is there when over target.

    Returns (comment, suggestion, repaired).
    """
    if budget["situation"] == "no_target":
        return comment, suggestion, False
    new_comment, dropped_c, right_c = _keep_right_claims(comment, budget)
    new_suggestion, dropped_s, right_s = _keep_right_claims(suggestion, budget)
    if dropped_s and not new_suggestion:
        new_suggestion = suggestion if not right_c else "Keep your next meal simple and balanced."
    needs_line = budget["situation"] == "over" and not (right_c or right_s)
    if dropped_c and not (right_c or right_s):
        needs_line = True
    if not (dropped_c or dropped_s or needs_line):
        return comment, suggestion, False
    if needs_line:
        new_comment = f"{new_comment} {budget_line(budget)}".strip()
    return new_comment, new_suggestion, True
