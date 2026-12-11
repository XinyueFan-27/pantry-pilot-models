import json
from typing import NoReturn


def _reject_constant(value: str) -> NoReturn:
    raise ValueError(f"Invalid JSON constant: {value}")


def format_reward(text: str) -> float:
    """Reward text that parses as a JSON object."""
    try:
        # Only the top-level type matters, so integers need no conversion.
        value = json.loads(text, parse_constant=_reject_constant, parse_int=str)
    except (ValueError, RecursionError):
        return 0.0
    return 0.2 if isinstance(value, dict) else 0.0
