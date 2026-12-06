from __future__ import annotations
from typing import Literal
from pydantic import Field
from .schemas import StrictModel


class StudyAnswer(StrictModel):
    question_id: str
    intent: str
    status: Literal["verified", "unavailable", "unsupported", "contradicted"]
    value: float | None = None
    target_value: float | None = None
    variable_unit: str | None = None
    lower: float | None = None
    upper: float | None = None
    unit: str | None = None
    termination: str | None = None
    classification: str | None = None
    binding: bool | None = None
    variable_count: int | None = None
    constraint_count: int | None = None
    sense: str | None = None
    model_class: str | None = None
    conflict_rows: list[str] = Field(default_factory=list)
    claim_ids: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    text: str


class StudyDocument(StrictModel):
    schema_version: Literal[1] = 1
    answers: list[StudyAnswer]
