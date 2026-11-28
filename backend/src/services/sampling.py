"""Open a locked sampling session, accept receipts idempotently and seal the first qualifying prefix."""

from fastapi import HTTPException
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import RunStatus
from src.domain.sampling import CONFIDENCE, build_plan, evaluate, parse_sampling_settings
from src.models.sampling import SamplingReceipt, SamplingSession
from src.models.run import Run
from src.utils.time import utc_stamp


def _session(session, session_id) -> SamplingSession:
    record = session.get(SamplingSession, session_id)
    if record is None:
        raise LookupError('找不到抽检批次')
    return record


def _locked(record: SamplingSession) -> dict:
    return {"plan": record.plan, "mean_encoding": record.mean_encoding}


def _receipts(session, session_id) -> dict[str, int]:
    rows = session.scalars(
        select(SamplingReceipt).where(SamplingReceipt.session_id == session_id)
    )
    return {row.piece_id: row.reprint for row in rows}


def _view(session, record: SamplingSession, evaluation: dict | None = None) -> dict:
    state = evaluate(_locked(record), _receipts(session, record.id), record.target_width,
                     record.confidence, record.sealed_position)
    if evaluation is not None:
        state.update(evaluation)
    return {
        "session_id": record.id,
        "run_id": record.run_id,
        "status": state["status"],
        "target_width": record.target_width,
        "confidence": record.confidence,
        "population_size": record.population_size,
        "seed": record.seed,
        "created_at": record.created_at,
        "sealed_position": state["sealed_position"],
        "sealed_at": record.sealed_at,
        "seal_reason": state["seal_reason"],
        "receipt_count": state["receipt_count"],
        "evidence_count": state["evidence_count"],
        "metrics": state["metrics"],
        "contiguous": state["contiguous"],
    }


def open_session(session, run_id, payload, actor):
    run = session.get(Run, run_id)
    if run is None or run.status != RunStatus.COMPLETED or not run.result:
        raise LookupError('找不到可抽检的已完成运行')
    existing = session.scalar(select(SamplingSession).where(SamplingSession.run_id == run_id))
    if existing is not None:
        return _view(session, existing)

    queue = next(
        (table["rows"] for table in run.result["tables"] if table["key"] == "first_piece_queue"),
        None,
    )
    if queue is None:
        raise ValueError('该运行没有首件复核名单，无法开抽。')
    options = parse_sampling_settings(payload.model_dump(exclude_none=True))
    plan = build_plan(queue, options["seed"])

    record = SamplingSession(
        run_id=run_id, created_by=actor.id, created_at=utc_stamp(),
        target_width=options["target_width"], confidence=CONFIDENCE, seed=options["seed"],
        population_size=plan["population_size"], mean_encoding=plan["mean_encoding"],
        plan=plan["plan"], sealed_position=None, sealed_at=None, seal_reason=None,
    )
    session.add(record)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = session.scalar(select(SamplingSession).where(SamplingSession.run_id == run_id))
        if existing is None:
            raise
        return _view(session, existing)
    session.refresh(record)
    return _view(session, record)


def submit_receipt(session, session_id, payload, actor):
    record = _session(session, session_id)
    position_of = {piece["piece_id"]: piece["position"] for piece in record.plan}
    position = position_of.get(payload.piece_id)
    if position is None:
        raise ValueError('该首件不在本批抽检顺序中。')

    existing = _receipt_at(session, session_id, position)
    if existing is not None:
        _reject_conflict(existing, payload)
        return _view(session, record)

    receipt = SamplingReceipt(
        session_id=session_id, position=position, piece_id=payload.piece_id,
        reprint=payload.reprint, signed_by=actor.id, signed_at=utc_stamp(),
    )
    session.add(receipt)
    try:
        session.commit()
    except IntegrityError:
        # A concurrent signature won the unique seat; honour whatever it recorded.
        session.rollback()
        existing = _receipt_at(session, session_id, position)
        if existing is not None:
            _reject_conflict(existing, payload)
    return _seal_if_needed(session, record)


def _receipt_at(session, session_id, position):
    return session.scalar(
        select(SamplingReceipt).where(
            SamplingReceipt.session_id == session_id, SamplingReceipt.position == position,
        )
    )


def _reject_conflict(existing, payload):
    if existing.reprint != payload.reprint:
        raise HTTPException(409, '该首件的返印结果已签收，结论一致时请勿重复提交。')


def _seal_if_needed(session, record: SamplingSession) -> dict:
    state = evaluate(_locked(record), _receipts(session, record.id), record.target_width,
                     record.confidence, record.sealed_position)
    if state["sealed_position"] is not None:
        reason = "census" if state["status"] == "sealed_census" else "width"
        # Conditional update: the first writer to observe a qualifying prefix owns the seal,
        # so a concurrent or resumed request cannot move the sealed position.
        session.execute(
            update(SamplingSession)
            .where(SamplingSession.id == record.id, SamplingSession.sealed_position.is_(None))
            .values(sealed_position=state["sealed_position"], seal_reason=reason, sealed_at=utc_stamp())
        )
        session.commit()
        session.refresh(record)
    return _view(session, record)


def session_status(session, session_id, actor):
    return _view(session, _session(session, session_id))


def run_session(session, run_id, actor):
    record = session.scalar(select(SamplingSession).where(SamplingSession.run_id == run_id))
    if record is None:
        raise LookupError('该运行尚未开抽')
    return _view(session, record)


def receipt_table(session, session_id):
    record = _session(session, session_id)
    rows = session.scalars(
        select(SamplingReceipt).where(SamplingReceipt.session_id == session_id)
        .order_by(SamplingReceipt.position)
    )
    plan_position = {piece["piece_id"]: piece for piece in record.plan}
    result = []
    for receipt in rows:
        piece = plan_position[receipt.piece_id]
        result.append({
            "position": receipt.position,
            "piece_id": receipt.piece_id,
            "plate_code": piece["plate_code"],
            "ink_code": piece["ink_code"],
            "encoding": piece["encoding"],
            "reprint": receipt.reprint,
            "residual": round(receipt.reprint - piece["encoding"], 6),
            "signed_at": receipt.signed_at,
            "evidence": record.sealed_position is not None and receipt.position > record.sealed_position,
        })
    return result
