from fastapi import APIRouter

from src.controllers.dependencies import Actor, Db, Writer
from src.schemas.sampling import ReceiptCreate, SamplingOpen, SamplingStatus
from src.services import sampling

router = APIRouter(prefix='/sampling')


@router.post('/runs/{run_id}', response_model=SamplingStatus, status_code=201)
def open_for_run(run_id: int, payload: SamplingOpen, session: Db, actor: Writer):
    return sampling.open_session(session, run_id, payload, actor)


@router.get('/runs/{run_id}', response_model=SamplingStatus)
def by_run(run_id: int, session: Db, actor: Actor):
    return sampling.run_session(session, run_id, actor)


@router.get('/{session_id}', response_model=SamplingStatus)
def status(session_id: int, session: Db, actor: Actor):
    return sampling.session_status(session, session_id, actor)


@router.post('/{session_id}/receipts', response_model=SamplingStatus, status_code=201)
def receipt(session_id: int, payload: ReceiptCreate, session: Db, actor: Writer):
    return sampling.submit_receipt(session, session_id, payload, actor)


@router.get('/{session_id}/receipts')
def receipts(session_id: int, session: Db, actor: Actor):
    return sampling.receipt_table(session, session_id)
