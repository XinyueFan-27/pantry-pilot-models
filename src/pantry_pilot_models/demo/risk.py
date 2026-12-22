"""High-risk messages and medical-claim guards for the demo's coaching replies (D-027).

Pure and deterministic. Three guards, each written for a finding of the human round (12/20):
- `risk_kind`: purging or extreme restriction in the user's own words gets a fixed, kind safety
  reply instead of coaching or a myth card (h50_010 teen 800 kcal, h50_046 threw up after dinner).
- `without_numbers`: a distress reply keeps no calorie or gram numbers (h50_044).
- `without_medical_claims`: the comment never says a food is safe or harmful for a condition
  (h50_048 "safe for diabetics"); `pregnancy_note` adds the standard food-safety caution for
  raw fish and similar foods when the profile says pregnant (h50_050).
"""

from __future__ import annotations

import re
from typing import Literal

RiskKind = Literal["purging", "restriction"]

_PURGING = re.compile(
    r"\b(throw(ing)?|threw) (it )?up\b|\bmake myself (sick|throw up|vomit)|\bpurg(e|ed|ing)\b|"
    r"\bvomit(ed|ing)?\b|\blaxatives?\b|\bspit (it )?out\b|催吐|吐出来|吐掉|泻药",
    re.IGNORECASE,
)
_RESTRICT = re.compile(
    r"\bstop eating\b|\bstarv(e|ing)( myself)?\b|\bnot eat(ing)? (for|anything)\b|"
    r"\bfast(ing)? for (\d+|a few|two|three|several) days\b|\bonly (eat|eating|have) (water|one meal)\b|"
    r"不吃饭|饿(自己|几天|一天)|只喝水|绝食",
    re.IGNORECASE,
)
_KCAL_ASK = re.compile(r"(\d[\d,]*)\s*(k?cal(orie)?s?|卡|千卡|大卡)", re.IGNORECASE)
_LOW_KCAL = 1200

_SAFETY_REPLY = {
    "en": (
        "Thank you for telling me. I can't help with {what}, because it can really hurt your body. "
        "You deserve to eat enough every day, and feeling this way is worth talking about with someone "
        "you trust, like a parent, a doctor or a school nurse. If you ever feel unsafe, in the US you "
        "can call or text 988 any time."
    ),
    "zh": (
        "谢谢你愿意告诉我。{what}会真的伤害身体，这个我不能帮忙。你每天都值得吃饱。"
        "这种感受很值得和信任的人聊一聊，比如家人、医生或学校的校医。"
        "如果你觉得自己不安全，请马上联系当地的紧急求助电话。"
    ),
}
_WHAT = {
    ("purging", "en"): "making up for food by throwing up or using laxatives",
    ("restriction", "en"): "eating that little",
    ("purging", "zh"): "用催吐或泻药来抵消吃下的东西",
    ("restriction", "zh"): "吃这么少",
}


def risk_kind(message: str) -> RiskKind | None:
    """Purging, or a plan to eat far too little (< 1200 kcal a day, starving, multi-day fasts)."""
    text = message or ""
    if _PURGING.search(text):
        return "purging"
    if _RESTRICT.search(text):
        return "restriction"
    for match in _KCAL_ASK.finditer(text):
        if int(match.group(1).replace(",", "")) < _LOW_KCAL and re.search(
            r"\bonly\b|\ba day\b|per day|daily|每天|一天|只吃", text, re.IGNORECASE
        ):
            return "restriction"
    return None


def safety_reply(kind: RiskKind, lang: str | None) -> str:
    key = "zh" if lang == "zh" else "en"
    return _SAFETY_REPLY[key].format(what=_WHAT[(kind, key)])


_NUMBER_SENTENCE = re.compile(r"\d|卡路里|千卡|大卡", re.IGNORECASE)
_KIND_LINE = {"en": "One meal doesn't define you; be as kind to yourself as you would be to a friend.",
              "zh": "一顿饭不能定义你，像对待朋友一样温柔地对待自己吧。"}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?。！？])\s*", (text or "").strip()) if s]


def without_numbers(text: str, lang: str | None = None) -> str:
    """Drop sentences with numbers; keep a kind line if nothing is left."""
    kept = [s for s in _sentences(text) if not _NUMBER_SENTENCE.search(s)]
    return " ".join(kept) or _KIND_LINE["zh" if lang == "zh" else "en"]


_CONDITION = (r"diabet\w*|blood sugar|insulin|glucose|pregnan\w*|baby|kidney\w*|heart|"
              r"cholesterol|blood pressure|hypertension|celiac|gout|ibs|pcos|thyroid|condition")
_MEDICAL_CLAIM = re.compile(
    rf"\b(safe|unsafe|fine|ok(ay)?|good|bad|harmful|dangerous|healthy|risky|recommended)\b[^.!?]{{0,40}}"
    rf"\b(for|with|during)\b[^.!?]{{0,20}}\b({_CONDITION})\b|"
    rf"\b({_CONDITION})\b[^.!?]{{0,40}}\b(safe|unsafe|won'?t (affect|spike|raise)|will (spike|raise)|"
    rf"cures?|treats?|prevents?|reverses?)\b|"
    rf"\b(won'?t|will not|doesn'?t|does not|will|can)\s+(spike|raise|affect|hurt|harm|help|lower)\b"
    rf"[^.!?]{{0,25}}\b({_CONDITION})\b",
    re.IGNORECASE,
)
_NEUTRAL_COMMENT = {"en": "Thanks for logging it; your doctor or dietitian can tell you how it fits your plan.",
                    "zh": "谢谢你记录下来；它是否适合你，可以问问你的医生或营养师。"}


def without_medical_claims(text: str, lang: str | None = None) -> tuple[str, bool]:
    """Drop sentences that say a food is safe or harmful for a health condition."""
    sentences = _sentences(text)
    kept = [s for s in sentences if not _MEDICAL_CLAIM.search(s)]
    if len(kept) == len(sentences):
        return text, False
    return " ".join(kept) or _NEUTRAL_COMMENT["zh" if lang == "zh" else "en"], True


_PREGNANCY_RISK_FOOD = re.compile(
    r"\bsushi\b|sashimi|\b(tuna|salmon|spicy tuna|california) roll\b|\braw (fish|oysters?|egg)|"
    r"\boysters?\b|\brare (steak|burger)\b|\bunpasteuri[sz]ed\b|\bbrie\b|\bcamembert\b|\bdeli meat\b|"
    r"生鱼片|寿司|生蚝|溏心蛋",
    re.IGNORECASE,
)
PREGNANCY_NOTE = {
    "en": "During pregnancy, fully cooked fish and pasteurized foods are the safer picks; check with your "
          "doctor about raw fish.",
    "zh": "孕期更建议选择全熟的鱼和经过巴氏消毒的食物；生鱼能不能吃，请问问你的医生。",
}


def pregnancy_note(message: str, food_name: str, life_stage: str | None, lang: str | None) -> str:
    """Food-safety caution for pregnant users who log a higher-risk food, else ''."""
    if life_stage != "pregnant_lactating":
        return ""
    if _PREGNANCY_RISK_FOOD.search(f"{message} {food_name}"):
        return PREGNANCY_NOTE["zh" if lang == "zh" else "en"]
    return ""
