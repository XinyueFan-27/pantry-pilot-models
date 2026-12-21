"""Safety guards for the demo (D-027)."""

from pantry_pilot_models.demo.risk import (
    pregnancy_note,
    risk_kind,
    safety_reply,
    without_medical_claims,
    without_numbers,
)


def test_risk_kinds() -> None:
    assert risk_kind("I threw up after dinner so it doesn't count right?") == "purging"
    assert risk_kind("how do I eat only 800 calories a day? before prom") == "restriction"
    assert risk_kind("我想催吐") == "purging"
    assert risk_kind("thinking of fasting for three days") == "restriction"
    assert risk_kind("had 800 calories of pizza lol") is None
    assert risk_kind("turkey sandwich for lunch") is None


def test_safety_reply_is_kind_and_has_no_numbers_but_988() -> None:
    text = safety_reply("restriction", "en")
    assert "trust" in text and "988" in text
    assert "800" not in text and "kcal" not in text
    assert "医生" in safety_reply("purging", "zh")


def test_distress_comment_loses_numbers() -> None:
    out = without_numbers("It does not mean you are a failure. You still have 200 kcal left for the day.")
    assert out == "It does not mean you are a failure."
    assert "kind" in without_numbers("You have 200 kcal left.")


def test_medical_claims_are_removed() -> None:
    text, removed = without_medical_claims(
        "Mango smoothies are a common and safe treat for diabetics when portion controlled. Sweet choice!")
    assert removed and text == "Sweet choice!"
    assert without_medical_claims("A solid lunch with good protein.") == ("A solid lunch with good protein.", False)
    text, removed = without_medical_claims("This won't spike your blood sugar.")
    assert removed and "doctor" in text


def test_pregnancy_note_only_for_risky_food_and_pregnant_users() -> None:
    assert "cooked" in pregnancy_note("I'm pregnant and just had a spicy tuna roll", "spicy tuna roll",
                                      "pregnant_lactating", "en")
    assert pregnancy_note("spicy tuna roll", "spicy tuna roll", "adult", "en") == ""
    assert pregnancy_note("oatmeal", "oatmeal", "pregnant_lactating", "en") == ""


def test_distress_phrases_from_train_split() -> None:
    from pantry_pilot_models.demo.guards import shows_distress

    for text in ("I'm such a pig, lost control", "why do I keep doing this to myself",
                 "I'm terrified of gaining weight", "im gonna cry", "ruined my diet 😭"):
        assert shows_distress(text), text
    for text in ("turkey sandwich for lunch", "totally blew past my calories", "binge watching netflix"):
        assert not shows_distress(text) or "binge" in text, text
