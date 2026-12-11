# Vendored from the PantryPilot team project.
#   Source:  https://github.com/yc4704/pantry-pilot/blob/feature/v1/app/calendar.py
#   Commit:  d458ecc9e53210dafa529b878bd4b0525028afe8 (branch feature/v1)
#   Authors: PantryPilot team (yc4704, Melody Fan / XinyueFan-27)
# Kept: parse_date only (the one function ChatIntent needs). Code is unchanged.
"""Calendar rules for a single-user planner; the server clock decides today."""
from datetime import date
import re


def parse_date(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        raise ValueError('Use a date in YYYY-MM-DD format.')
    return date.fromisoformat(value)
