# Vendored from the PantryPilot team project.
#   Source:  https://github.com/yc4704/pantry-pilot
#   Branch:  feature/v1, commit d458ecc9e53210dafa529b878bd4b0525028afe8
#   Authors: PantryPilot team (yc4704, Melody Fan / XinyueFan-27)
# Only the parts needed by ChatIntent are kept. Edit only to fix imports (see AGENTS.md).
"""Subset of PantryPilot's chat-intent schema, used as the contract for intent parsing."""

from .calendar import parse_date
from .schemas import ChatIntent, StrictModel

__all__ = ["ChatIntent", "StrictModel", "parse_date"]
