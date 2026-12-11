# Vendored from the PantryPilot team project.
#   Source:  https://github.com/yc4704/pantry-pilot/blob/feature/v1/app/schemas.py
#   Commit:  d458ecc9e53210dafa529b878bd4b0525028afe8 (branch feature/v1)
#   Authors: PantryPilot team (yc4704, Melody Fan / XinyueFan-27)
# Kept: StrictModel and ChatIntent only. Imports trimmed to what they use; code is unchanged.
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .calendar import parse_date


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class ChatIntent(StrictModel):
    action: Literal['summary', 'replace', 'clarify', 'custom_dish', 'log_extra']
    date: str | None
    meal: Literal['breakfast', 'lunch', 'dinner'] | None
    recipe_id: str | None = Field(max_length=120)
    # custom_dish (5c): a dish the user wants to eat that isn't a plain catalog swap.
    dish_name: str | None = Field(default=None, max_length=80)
    details: str | None = Field(default=None, max_length=300)
    # log_extra (stage 6): food eaten (or about to be eaten) that isn't a planned meal.
    food_name: str | None = Field(default=None, max_length=80)
    amount: str | None = Field(default=None, max_length=40)
    wants_adjust: bool | None = None

    @field_validator('date')
    @classmethod
    def valid_date(cls, value):
        if value is not None:
            parse_date(value)
        return value
