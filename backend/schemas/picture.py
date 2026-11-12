"""Request and response shapes for the Health Picture and the health profile."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from config import DISCLAIMER


class ProfileValues(BaseModel):
    """What a person tells us for the future-risk estimates. Every field is optional.

    Limits are plausibility bounds for a typed value, not the equations' valid ranges: an
    equation checks its own range and says so on its card rather than rejecting the save.
    """

    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(None, ge=18, le=110)
    sex: Literal["female", "male"] | None = None
    systolic_bp: float | None = Field(None, ge=60, le=260, description="mm Hg")
    total_cholesterol: float | None = Field(None, ge=50, le=600, description="mg/dL")
    hdl: float | None = Field(None, ge=5, le=200, description="mg/dL")
    creatinine: float | None = Field(None, ge=0.1, le=25, description="mg/dL")
    bmi: float | None = Field(None, ge=10, le=80, description="kg/m²")
    diabetes: bool | None = None
    diabetes_medicine: Literal["none", "oral", "insulin"] | None = None
    hba1c: float | None = Field(None, ge=3, le=20, description="%")
    uacr: float | None = Field(None, ge=0.1, le=25000, description="mg/g")
    high_bp: bool | None = None
    bp_medicine: bool | None = None
    statin: bool | None = None
    heart_disease: bool | None = None
    smoking: Literal["never", "former", "current"] | None = None
    african_american: bool | None = None


class ProfileResponse(BaseModel):
    values: ProfileValues
    updated_at: datetime | None
    # Values already known from saved checks, so the form can show them instead of asking.
    known_from_checks: dict[str, dict[str, Any]]


class PictureResponse(BaseModel):
    checks: dict[str, dict[str, Any] | None]
    heads_ups: list[dict[str, Any]]
    outlook: list[dict[str, Any]]
    known: dict[str, dict[str, Any]]
    profile_updated_at: datetime | None
    disclaimer: str = DISCLAIMER
