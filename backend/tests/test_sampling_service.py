"""Service-level checks for locked sampling sessions against an in-memory SQLite DB."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from migrations.bootstrap import Base
from src.constants.workflow import Role
from src.domain.project import analyze, demo_rows
from src.models.account import Account
from src.services import sampling


@pytest.fixture()
def session_factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


@pytest.fixture()
def seeded(session_factory):
    from src.models.run import Run
    from src.domain.project import demo_rows, analyze

    with session_factory() as session:
        actor = Account(email="admin@demo.local", role=Role.ADMIN, password_hash="x")
        session.add(actor)
        session.flush()
        run = Run(label="demo", dataset_id=1, created_by=actor.id, created_at="2026-11-28T00:00:00+00:00",
                  status="completed", settings={}, result=analyze(demo_rows(), {}), error=None)
        session.add(run)
        session.commit()
        return {"session": session_factory, "actor_id": actor.id, "run_id": run.id}


def test_open_freezes_plan_and_is_idempotent(seeded):
    actor_id, run_id = seeded["actor_id"], seeded["run_id"]
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        view = sampling.open_session(session, run_id, type("P", (), {"model_dump": lambda self, **_: {}})(), actor)
    assert view["population_size"] == 24
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        again = sampling.open_session(session, run_id, type("P", (), {"model_dump": lambda self, **_: {}})(), actor)
    assert again["session_id"] == view["session_id"]
    assert again["seed"] == view["seed"]


def test_receipts_out_of_order_and_concurrent_keep_one_seat(seeded):
    actor_id, run_id = seeded["actor_id"], seeded["run_id"]
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        payload = type("P", (), {"model_dump": lambda self, **_: {"seed": 99, "target_width": 0.2}})()
        view = sampling.open_session(session, run_id, payload, actor)
        from src.models.sampling import SamplingSession
        record = session.get(SamplingSession, view["session_id"])
        order = record.plan

    last = order[-1]
    receipt = type("P", (), {"piece_id": last["piece_id"], "reprint": 1})()
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        first = sampling.submit_receipt(session, view["session_id"], receipt, actor)
    assert first["contiguous"] == 0
    # Duplicate concurrent signature with same conclusion is accepted, not double counted.
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        dup = sampling.submit_receipt(session, view["session_id"], receipt, actor)
    assert dup["receipt_count"] == 1
    # Conflicting duplicate is rejected.
    conflict = type("P", (), {"piece_id": last["piece_id"], "reprint": 0})()
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        from fastapi import HTTPException
        with pytest.raises(HTTPException):
            sampling.submit_receipt(session, view["session_id"], conflict, actor)


def test_unknown_piece_is_rejected(seeded):
    actor_id, run_id = seeded["actor_id"], seeded["run_id"]
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        payload = type("P", (), {"model_dump": lambda self, **_: {"seed": 99}})()
        view = sampling.open_session(session, run_id, payload, actor)
    bogus = type("P", (), {"piece_id": "NOPE-1", "reprint": 1})()
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        with pytest.raises(ValueError):
            sampling.submit_receipt(session, view["session_id"], bogus, actor)


def test_seal_persists_across_reload(seeded):
    actor_id, run_id = seeded["actor_id"], seeded["run_id"]
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        payload = type("P", (), {"model_dump": lambda self, **_: {"seed": 5, "target_width": 0.5}})()
        view = sampling.open_session(session, run_id, payload, actor)
        from src.models.sampling import SamplingSession
        order = session.get(SamplingSession, view["session_id"]).plan
    state = None
    for piece in order:
        with seeded["session"]() as session:
            actor = session.get(Account, actor_id)
            receipt = type("P", (), {"piece_id": piece["piece_id"], "reprint": piece["position"] % 2})()
            state = sampling.submit_receipt(session, view["session_id"], receipt, actor)
        if state["status"].startswith("sealed"):
            break
    assert state["status"].startswith("sealed")
    with seeded["session"]() as session:
        actor = session.get(Account, actor_id)
        reloaded = sampling.session_status(session, view["session_id"], actor)
    assert reloaded["sealed_position"] == state["sealed_position"]
    assert reloaded["sealed_at"] is not None
