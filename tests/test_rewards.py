from pantry_pilot_models.harness.rewards import format_reward


def test_format_reward_json_object() -> None:
    assert format_reward('{"action": "log_meal"}') == 0.2


def test_format_reward_invalid_string() -> None:
    assert format_reward("not JSON") == 0.0


def test_format_reward_json_array() -> None:
    assert format_reward('[{"action": "log_meal"}]') == 0.0
