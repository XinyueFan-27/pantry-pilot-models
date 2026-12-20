from pantry_pilot_models.demo.guards import repair_budget, shows_distress

OVER = {"situation": "over", "kcal_left_after": -320}
OK = {"situation": "comfortable", "kcal_left_after": 900}


def test_distress():
    assert shows_distress("ugh I feel so fat after that pizza")
    assert shows_distress("吃完好内疚")
    assert not shows_distress("just had a slice of cheesecake")


def test_repair_adds_missing_over_line():
    c, s, fixed = repair_budget("Cheesecake is a classic.", "Have a light dinner.", OVER)
    assert fixed and c.endswith("about 320 kcal over today's target.") and s == "Have a light dinner."


def test_repair_replaces_wrong_claim():
    c, s, fixed = repair_budget("Nice. You have 500 kcal left.", "Enjoy dinner.", OVER)
    assert fixed and "500" not in c and "320 kcal over" in c


def test_correct_reply_untouched():
    c, s, fixed = repair_budget("Nice. You still have 900 kcal left.", "Enjoy dinner.", OK)
    assert not fixed and c == "Nice. You still have 900 kcal left."
    assert repair_budget("Tasty.", "Eat greens.", OK)[2] is False  # no claim needed under target


def test_wrong_claim_in_suggestion_removed_when_comment_is_right():
    c, s, fixed = repair_budget(
        "Cheesecake shows up, putting you 101 kcal over your target.",
        "Enjoy a light dinner. You still have 100 kcal remaining.",
        {"situation": "over", "kcal_left_after": -101},
    )
    assert fixed and s == "Enjoy a light dinner." and "101 kcal over" in c
