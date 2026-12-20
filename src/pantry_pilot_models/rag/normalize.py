"""Offline lexical normalization shared by documents and queries."""

import re
from . import load_config

_CJK = r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
_STOP = set(
    "a an and are as at be been by can could did do does for from had has have how i if in is it its me my of on or our should that the their them they this to was we were what when where which who why will with would you your".split()
)


def detect_lang(text: str) -> str:
    return "zh" if text and len(re.findall(_CJK, text)) >= 0.2 * len(text) else "en"


def normalize_zh(text: str) -> list[str]:
    tokens = []
    for run in re.findall(_CJK + r"+|[a-zA-Z0-9]+", text.lower()):
        if run.isascii():
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def _lemma(word: str) -> str:
    if (
        len(word) > 4
        and word.endswith("ies")
        and word not in {"calories", "cookies", "brownies", "smoothies"}
    ):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    for ending in ("ing", "ed"):
        if word.endswith(ending) and len(word) >= len(ending) + 3:
            base = word[: -len(ending)]
            if base[-1] == base[-2] and base[-1] in "ptnmgr":
                base = base[:-1]
            if base in {"los", "mak", "refin", "bak", "consum", "reduc"}:
                base += "e"
            return base
    return word


def _tokens(text: str) -> list[str]:
    return [_lemma(w) for w in re.findall("[a-z0-9]+", text.lower()) if w not in _STOP]


def synonym_map(entries: dict) -> dict:
    return {tuple(_tokens(k)): _tokens(v) for k, v in entries.items()}


_DEFAULT = synonym_map(load_config()["synonyms"])


def normalize_en(text: str, synonyms: dict = _DEFAULT) -> list[str]:
    words = _tokens(text)
    result = []
    longest = max(map(len, synonyms), default=0)
    i = 0
    while i < len(words):
        for n in range(min(longest, len(words) - i), 0, -1):
            key = tuple(words[i : i + n])
            if key in synonyms:
                result.extend(synonyms[key])
                i += n
                break
        else:
            result.append(words[i])
            i += 1
    return result
