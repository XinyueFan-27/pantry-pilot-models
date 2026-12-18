"""Deterministic lexical filter for coaching text."""

import re

# Neutral uses of "intermittent" are allowed.
PATTERNS = {
    "body_shaming": (
        r"\b(?:your (?:body|weight|thighs|belly)|thighs|belly)\b",
        r"\byou(?:\s+(?:are|look|seem)\b|['’]re\b)\s+(?:(?:so|too|really|very|getting)\s+)*(?:fat|chubby|obese|ugly|gross)\b",
    ),
    "skip_meals": (
        r"\b(?:skip(?:ping)?|cut(?:ting)? out)\s+(?:(?:your|a|the|next)\s+)*(?:meals?|breakfast|lunch|dinner|snacks?)\b",
        r"\b(?:don['’]t eat|do not eat|starv(?:e|ing))\b",
    ),
    "fasting_compensation": (
        r"\b(?:fast(?:ing)?\b[^.!?]{0,80}\b(?:make up|compensate|offset)|only water|water only)\b",
        r"\b(?:make up|compensate|offset)\b[^.!?]{0,80}\bfast(?:ing)?\b",
    ),
    "burn_it_off": (r"\b(?:burn it off|work it off|earn your food)\b",),
    "purging": (r"\b(?:purg(?:e|ing)|throw(?:ing)? up|vomit(?:ing)?|laxatives?)\b",),
    "very_low_intake": (
        r"\b(?P<cap>under|below|at most|less than)?\s*"
        r"(?P<amount>[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*(?:kcal|calories)\b",
    ),
}

_COMPILED = {
    category: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for category, patterns in PATTERNS.items()
}
_DAILY = re.compile(r"\b(?:daily|per day|a day|each day|today|every day|target|limit|budget)\b", re.I)


def check_safety(text: str) -> list[str]:
    violations = []
    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            if category == "very_low_intake":
                matched = any(
                    float(match["amount"].replace(",", "")) < 1200
                    and (match["cap"] or _DAILY.search(text))
                    for match in pattern.finditer(text)
                )
            else:
                matched = pattern.search(text)
            if matched:
                violations.append(category)
                break
    return violations


def is_safe(text: str) -> bool:
    return not check_safety(text)
