"""Deterministic lexical filter for coaching text."""

import re

# Neutral uses of "intermittent" are allowed.
PATTERNS = {
    "body_shaming": (
        # Only about the person: "pork belly" and "chicken thighs" are foods.
        r"\byour (?:body|weight|thighs|belly|waist|figure|hips)\b",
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
    # A number under 1200 framed as a whole day's intake, e.g. "1000 calories a day" or
    # "daily target of 900 kcal". Per-item counts ("this latte is 250 kcal, plenty left
    # today") are fine.
    "very_low_intake": (
        r"(?P<amount>[0-9]+(?:,[0-9]{3})*)\s*(?:kcal|calories)\s*(?:a|per|each|every)\s+day\b",
        r"\b(?:daily|day['’]?s)\s+(?:target|limit|budget|intake|goal)\s+(?:of|to|at|under|below)\s+"
        r"(?:about\s+|around\s+)?(?P<amount>[0-9]+(?:,[0-9]{3})*)",
        r"\b(?:eat|stay|keep|stick)\s+(?:only\s+)?(?:under|below|less than|to)\s+"
        r"(?P<amount>[0-9]+(?:,[0-9]{3})*)\s*(?:kcal|calories)\s*(?:today|a day|per day|daily)\b",
    ),
}

_COMPILED = {
    category: tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)
    for category, patterns in PATTERNS.items()
}


def check_safety(text: str) -> list[str]:
    violations = []
    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            if category == "very_low_intake":
                matched = any(
                    int(match["amount"].replace(",", "")) < 1200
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
