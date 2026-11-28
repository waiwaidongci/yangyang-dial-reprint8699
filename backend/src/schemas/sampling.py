from pydantic import BaseModel, ConfigDict, Field, constr
from typing import Annotated, Literal


class SamplingOpen(BaseModel):
    model_config = ConfigDict(extra='forbid')
    target_width: float | None = Field(default=None, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)


class ReceiptCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    piece_id: Annotated[str, constr(min_length=1, max_length=64)]
    reprint: Literal[0, 1]


class ReceiptInfo(BaseModel):
    position: int
    piece_id: str
    plate_code: str
    ink_code: str
    encoding: float
    reprint: int
    residual: float
    signed_at: str
    evidence: bool


class SamplingStatus(BaseModel):
    session_id: int
    run_id: int
    status: str
    target_width: float
    confidence: float
    population_size: int
    seed: int
    created_at: str
    sealed_position: int | None
    sealed_at: str | None
    seal_reason: str | None
    receipt_count: int
    evidence_count: int
    contiguous: int
    metrics: dict | None
