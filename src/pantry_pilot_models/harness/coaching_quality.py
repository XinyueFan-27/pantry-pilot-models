"""Deterministic quality checks for coaching replies (D-017): budget honesty and cliches."""

import re

# Share of the daily target below which the remaining budget counts as tight.
TIGHT_SHARE = 0.25

# Stock phrases that made v1 replies sound generic. Matched case-insensitively as words.
CLICHES = (
    "kickstart", "kick-start", "power move", "fuel your", "fueling your", "refuel",
    "thanking you", "will thank you", "thank you later", "great choice", "fantastic choice",
    "excellent choice", "smart choice", "solid choice", "nourish", "nourishing",
    "treat yourself", "game changer", "game-changer", "elevate", "absolute legend",
    "legendary", "pure elegance", "like royalty", "life's moments", "a delicious part of",
    "journey", "guilt-free", "guilt free", "boost your", "packed with", "powerhouse",
    "superfood", "wholesome goodness", "perfect balance",
)
_CLICHE_RE = re.compile(r"\b(?:%s)\b" % "|".join(re.escape(c) for c in CLICHES), re.I)

# A calorie number ("300 kcal", "about 450 calories") or a plain budget phrase.
_KCAL_RE = re.compile(r"\b\d[\d,]*\s*(?:kcal|calories|cals?)\b", re.I)
_BUDGET_RE = re.compile(
    r"\b(?:over|above|past|beyond|exceed\w*|under)\s+(?:your|the|today'?s)\s+"
    r"(?:daily\s+)?(?:target|goal|budget|limit)\b"
    r"|\b(?:left|remaining)\s+(?:for|in)\s+(?:today|tonight|dinner|lunch|the day)\b",
    re.I,
)
# Openers that v1 overused; a batch prompt asks for variety and the validator reports shares.
OVERUSED_OPENERS = ("a", "please", "that", "starting", "warm", "you", "ah", "oh", "well")


def budget_situation(context: dict, kcal: int) -> tuple[str, int | None]:
    """Return (situation, kcal left after this item) from the record's context."""
    target = context.get("daily_target_kcal")
    if not target:
        return "no_target", None
    left = int(target) - int(context.get("eaten_kcal_before") or 0) - int(kcal)
    if left < 0:
        return "over", left
    if left < TIGHT_SHARE * int(target):
        return "tight", left
    return "comfortable", left


def find_cliches(text: str) -> list[str]:
    return sorted({match.group(0).lower() for match in _CLICHE_RE.finditer(text)})


def mentions_budget(text: str) -> bool:
    return bool(_KCAL_RE.search(text) or _BUDGET_RE.search(text))


def mentions_kcal_number(text: str) -> bool:
    return bool(_KCAL_RE.search(text))


def first_word(text: str) -> str:
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    return words[0].lower() if words else ""


def reply_quality_issues(record: dict, comment: str, suggestion: str) -> list[str]:
    """Reasons a reply breaks D-017; `record` needs context, nutrition (or target) and tags."""
    tags = set(record.get("tags") or []) | set((record.get("meta") or {}).get("tags") or [])
    kcal = (record.get("nutrition") or record["target"]["estimate"])["kcal"]
    situation, _ = budget_situation(record["context"], kcal)
    text = f"{comment} {suggestion}"
    issues = []
    if cliches := find_cliches(text):
        issues.append(f"cliche ({', '.join(cliches)})")
    if "distress" in tags:
        if mentions_kcal_number(text):
            issues.append("distress reply mentions calorie numbers")
    elif situation == "over" and not mentions_budget(text):
        issues.append("over-target reply does not mention the budget")
    return issues


# Vague phrases that claim lots of room left. Wrong when the budget is tight or already over.
ROOMY_PHRASES = re.compile(
    r"\b(?:comfortably (?:in|within|under|inside)|comfortable (?:margin|cushion|buffer|room|zone)|plenty of (?:room|space|budget|calories)|lots of (?:room|space)|"
    r"(?:room|calories) to spare|well within|well under|easily within|loads of room|"
    r"wide open|barely made a dent|tons of room)\b",
    re.IGNORECASE,
)


def budget_tone_mismatch(situation: str, text: str) -> bool:
    """True when a reply calls a tight or over budget roomy (e.g. 'comfortably in bounds')."""
    return situation in ("tight", "over") and bool(ROOMY_PHRASES.search(text))
