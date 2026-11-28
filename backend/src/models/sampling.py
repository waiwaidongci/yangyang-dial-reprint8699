from sqlalchemy import JSON, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class SamplingSession(Base):
    """A locked first-piece sampling plan; encodings and order never change after opening."""

    __tablename__ = 'sampling_sessions'

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), unique=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    target_width: Mapped[float] = mapped_column()
    confidence: Mapped[float] = mapped_column()
    seed: Mapped[int] = mapped_column(Integer)
    population_size: Mapped[int] = mapped_column(Integer)
    mean_encoding: Mapped[float] = mapped_column()
    plan: Mapped[list] = mapped_column(JSON)
    sealed_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sealed_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    seal_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)


class SamplingReceipt(Base):
    """A confirmed reprint result for one first piece, keyed by the locked order position."""

    __tablename__ = 'sampling_receipts'
    __table_args__ = (UniqueConstraint('session_id', 'position', name='uq_sampling_receipt_position'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey('sampling_sessions.id'), index=True)
    position: Mapped[int] = mapped_column(Integer)
    piece_id: Mapped[str] = mapped_column(String(64))
    reprint: Mapped[int] = mapped_column(Integer)
    signed_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    signed_at: Mapped[str] = mapped_column(String(32))
