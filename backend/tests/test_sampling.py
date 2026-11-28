"""Domain checks for the sequential first-piece sampling workflow.

Run with::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=backend python3 -m pytest backend/tests/test_sampling.py -v
"""

from math import fsum

import pytest

from src.domain.sampling import (
    MIN_EARLY_SAMPLE,
    build_plan,
    evaluate,
    parse_sampling_settings,
)


def pieces(count: int, encodings=None) -> list[dict]:
    encodings = encodings or [round(0.1 + 0.8 * index / max(1, count - 1), 4) for index in range(count)]
    return [
        {
            "id": f"DP-P01-{index + 1:02d}",
            "batch_id": "DP-P01",
            "plate_code": "DP-24",
            "ink_code": "INK-RED",
            "plate_code_rate": encode,
        }
        for index, encode in enumerate(encodings)
    ]


def receipt_values(plan: dict, values: list[int]) -> dict[str, int]:
    return {piece["piece_id"]: value for piece, value in zip(plan["plan"], values)}


def test_plan_locks_encodings_and_is_a_permutation_of_every_piece():
    rows = pieces(24)
    plan = build_plan(rows, seed=251126)
    assert [piece["position"] for piece in plan["plan"]] == list(range(1, 25))
    assert {piece["piece_id"] for piece in plan["plan"]} == {row["id"] for row in rows}
    frozen = {piece["piece_id"]: piece["encoding"] for piece in plan["plan"]}
    assert frozen == {row["id"]: row["plate_code_rate"] for row in rows}
    assert plan["mean_encoding"] == pytest.approx(fsum(row["plate_code_rate"] for row in rows) / 24)


def test_order_is_reproducible_for_a_seed_and_changes_with_it():
    rows = pieces(24)
    first = build_plan(rows, seed=7)
    assert build_plan(rows, seed=7) == first
    assert build_plan(rows, seed=8)["plan"] != first["plan"]


def test_missing_seed_draws_fresh_and_validation_rejects_bad_weights():
    assert 0 <= parse_sampling_settings({})["seed"] <= 2_147_483_647
    assert parse_sampling_settings({"target_width": 0.15, "seed": 3}) == {
        "target_width": 0.15,
        "seed": 3,
    }
    with pytest.raises(ValueError):
        parse_sampling_settings({"target_width": 0})
    with pytest.raises(ValueError):
        parse_sampling_settings({"seed": 1.5})
    with pytest.raises(ValueError):
        parse_sampling_settings({"unexpected": 1})


def test_empty_population_cannot_open():
    with pytest.raises(ValueError):
        build_plan([], seed=1)


def test_estimate_is_population_mean_encoding_plus_mean_residual():
    rows = pieces(24)
    plan = build_plan(rows, seed=251126)
    values = [1 if index % 3 == 0 else 0 for index in range(24)]
    receipts = receipt_values(plan, values)
    state = evaluate(plan, receipts, target_width=0.20)
    sampled = state["metrics"]["sampled"]
    residuals = [value - piece["encoding"] for value, piece in zip(values[:sampled], plan["plan"])]
    expected = plan["mean_encoding"] + fsum(residuals) / sampled
    assert state["metrics"]["mean_residual"] == pytest.approx(fsum(residuals) / sampled, abs=1e-6)
    assert state["metrics"]["estimate"] == pytest.approx(expected, abs=1e-6)


def test_out_of_order_receipts_do_not_advance_the_prefix():
    plan = build_plan(pieces(24), seed=251126)
    order = plan["plan"]
    # Sign the tail first: nothing can be counted until piece 1 arrives.
    receipts = {piece["piece_id"]: 0 for piece in order[1:]}
    state = evaluate(plan, receipts, target_width=0.20)
    assert state["contiguous"] == 0
    assert state["metrics"] is None
    # Then piece 1 arrives and the whole tail is already present: seals immediately.
    receipts[order[0]["piece_id"]] = 1
    sealed = evaluate(plan, receipts, target_width=0.20)
    assert sealed["status"] in {"sealed_early", "sealed_census"}
    assert sealed["sealed_position"] >= 2


def test_same_seal_position_regardless_of_arrival_order():
    plan = build_plan(pieces(24), seed=251126)
    values = [1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    in_order: dict[str, int] = {}
    for piece, value in zip(plan["plan"], values):
        in_order[piece["piece_id"]] = value
        state = evaluate(plan, in_order, target_width=0.20)
        if state["status"].startswith("sealed"):
            break
    shuffled = {piece["piece_id"]: value for piece, value in zip(plan["plan"], values)}
    out_of_order = evaluate(plan, dict(reversed(list(shuffled.items()))), target_width=0.20)
    assert out_of_order["sealed_position"] == state["sealed_position"]
    assert out_of_order["status"] == state["status"]


def test_early_stop_interval_is_the_first_prefix_at_or_below_target():
    plan = build_plan(pieces(24), seed=251126)
    values = [0, 1, 0, 1, 0, 0, 1, 1] + [0] * 16
    receipts = receipt_values(plan, values)
    state = evaluate(plan, receipts, target_width=0.12)
    assert state["status"] == "sealed_early"
    position = state["sealed_position"]
    assert position >= MIN_EARLY_SAMPLE
    assert state["metrics"]["sampled"] == position
    assert state["metrics"]["interval_width"] <= 0.12
    # Every earlier admissible prefix must have been wider than the target.
    mean_encoding = plan["mean_encoding"]
    for count in range(MIN_EARLY_SAMPLE, position):
        earlier = evaluate(plan, receipt_values(plan, values[:count]), target_width=0.12)
        width = earlier["metrics"]["interval_width"]
        assert width is None or width > 0.12
    assert state["metrics"]["interval_width"] == pytest.approx(
        evaluate(plan, receipt_values(plan, values[:position]), target_width=0.12)["metrics"]["interval_width"]
    )
    assert mean_encoding == pytest.approx(state["metrics"]["mean_encoding"])


def test_homogeneous_short_prefix_cannot_seal_before_minimum():
    plan = build_plan(pieces(24), seed=251126)
    # Nearly identical residuals give a tiny sample variance; without the guard the
    # interval would collapse and stop well before the minimum sample.
    values = [1, 1, 1, 1, 0, 0, 0, 0] + [1] * 16
    state = evaluate(plan, receipt_values(plan, values[:5]), target_width=0.5)
    assert state["status"] == "collecting"
    assert state["contiguous"] == 5
    # The same homogeneous prefix is still reported with an interval for inspection.
    assert state["metrics"]["interval_width"] is not None


def test_later_receipts_after_seal_are_evidence_only():
    plan = build_plan(pieces(24), seed=251126)
    values = [1, 0, 1, 0, 1, 1] + [0] * 18
    full = evaluate(plan, receipt_values(plan, values), target_width=0.12)
    assert full["status"] == "sealed_early"
    seal = full["sealed_position"]
    assert full["evidence_count"] == 24 - seal
    # Re-evaluating with a different sealed position preserves the first seal.
    frozen = evaluate(plan, receipt_values(plan, values), target_width=0.12, sealed_position=seal)
    assert frozen["sealed_position"] == seal
    assert frozen["metrics"]["sampled"] == seal


def test_no_qualifying_prefix_runs_to_census_and_reports_actual_rate():
    plan = build_plan(pieces(24), seed=251126)
    values = [1, 0, 0, 1] * 6
    state = evaluate(plan, receipt_values(plan, values), target_width=0.001)
    assert state["status"] == "sealed_census"
    assert state["seal_reason"] == "census"
    assert state["sealed_position"] == 24
    assert state["metrics"]["is_census"] is True
    assert state["metrics"]["actual_rate"] == pytest.approx(fsum(values) / 24, abs=1e-6)
    assert state["metrics"]["estimate"] == pytest.approx(fsum(values) / 24, abs=1e-6)


def test_interval_excludes_the_full_population_from_candidate_looks():
    plan = build_plan(pieces(24), seed=251126)
    values = [0, 1] * 12
    # A tight target means no prefix before the full population qualifies, but the
    # 23-piece prefix still reports a finite-population interval.
    partial = evaluate(plan, receipt_values(plan, values[:23]), target_width=0.01)
    assert partial["status"] == "collecting"
    assert partial["metrics"]["sampled"] == 23
    assert partial["metrics"]["interval_width"] is not None
    complete = evaluate(plan, receipt_values(plan, values), target_width=0.01)
    assert complete["status"] == "sealed_census"
