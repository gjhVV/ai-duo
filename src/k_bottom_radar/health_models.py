"""Pydantic contracts for pipeline health reports."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


HealthStatus = Literal["OK", "WARN", "ERROR"]
_STATUS_ORDER = {"OK": 0, "WARN": 1, "ERROR": 2}


class HealthContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthFileStatus(HealthContractModel):
    name: str
    label: str
    path: str
    exists: bool
    status: HealthStatus
    size_bytes: int = Field(ge=0)
    market_date: str | None = None
    record_count: int | None = Field(default=None, ge=0)
    age_hours: float | None = Field(default=None, ge=0)
    note: str = ""


class HealthReport(HealthContractModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    checked_at: datetime
    overall_status: HealthStatus
    summary: str
    files: list[HealthFileStatus]
    alerts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def status_matches_files(self) -> HealthReport:
        expected = (
            max((item.status for item in self.files), key=lambda item: _STATUS_ORDER[item])
            if self.files else "ERROR"
        )
        if self.overall_status != expected:
            raise ValueError("overall_status must match the worst file status")
        return self
