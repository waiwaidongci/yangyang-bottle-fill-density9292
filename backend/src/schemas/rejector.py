from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.domain.rejector import table as normalize_table
from src.enums import SwitchState


class Rectangle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    volume_low: float
    foam_low: float
    volume_high: float
    foam_high: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.volume_low, self.foam_low, self.volume_high, self.foam_high)

    @classmethod
    def from_tuple(cls, rect: tuple[float, float, float, float]) -> "Rectangle":
        return cls(volume_low=rect[0], foam_low=rect[1], volume_high=rect[2], foam_high=rect[3])


class MachineRegister(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=3, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")
    slots: int = Field(ge=1, le=256)
    table: list[Rectangle] = Field(default_factory=list)

    @field_validator("table")
    @classmethod
    def valid_table(cls, value: list[Rectangle]) -> list[Rectangle]:
        try:
            normalize_table(rect.as_tuple() for rect in value)
        except ValueError as error:
            raise ValueError(str(error)) from None
        if len(value) > 256:
            raise ValueError("A rejector table cannot exceed 256 rectangles.")
        return value


class MachineItem(BaseModel):
    id: UUID
    name: str
    slots: int
    table: list[Rectangle]
    revision: int
    updated_at: datetime


class SwitchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    machine_id: UUID


class SwitchStep(BaseModel):
    index: int
    action: Literal["add", "remove"]
    rectangle: Rectangle


class SwitchItem(BaseModel):
    id: UUID
    run_id: UUID
    machine_id: UUID
    state: SwitchState
    baseline: list[Rectangle]
    target: list[Rectangle]
    table: list[Rectangle]
    next_step: int
    total_steps: int
    failure: str | None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None


class SwitchDetail(SwitchItem):
    steps: list[SwitchStep]


class RejectorStatus(BaseModel):
    id: UUID
    name: str
    slots: int
    table: list[Rectangle]
    revision: int
    verified: bool


class PlanPreview(BaseModel):
    run_id: UUID
    machine_id: UUID
    slots: int
    baseline: list[Rectangle]
    target: list[Rectangle]
    plan: list[SwitchStep] | None
    feasible: bool
    rare_cells: int
