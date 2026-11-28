"""Sequential first-piece sampling with a locked plate encoding and drawing order.

Business rules implemented here:

* Before drawing, the plan freezes each pending piece's plate encoding and an
  equal-probability-without-replacement visiting order.  Neither is ever
  recomputed for the life of the session.
* The running estimate is the population mean encoding of all pending pieces
  plus the mean residual (measured reprint minus encoding) of the pieces drawn
  so far.
* A 95% interval is reported.  Because the operator may stop at the first
  prefix that is narrow enough, the per-look critical value is Bonferroni
  corrected over the finite set of admissible looks.  This keeps coverage at
  or above 95% under optional stopping (a naive per-look t-interval does not).
* The first prefix ``2 <= k < N`` whose corrected interval is no wider than the
  agreed target seals the result.  If no such prefix appears, inspection runs
  to census and the actual observed reprint rate is reported instead.
"""

from functools import lru_cache
from math import fsum, isfinite, sqrt
from random import Random
from secrets import randbelow

from scipy.stats import t as student_t

CONFIDENCE = 0.95
MAX_SEED = 2_147_483_647
# Early sealing needs a prefix long enough for the t-interval to be trustworthy.
# Below this size, discrete residuals can be nearly constant and a chance-homogeneous
# sample would collapse the variance and stop far too early.  The census path is unaffected.
MIN_EARLY_SAMPLE = 8

SAMPLING_SETTINGS = [
    {"key": "target_width", "label": "抽检区间封存宽度", "default": 0.20,
     "min": 0.01, "max": 1.0, "step": 0.001},
    {"key": "seed", "label": "抽检顺序随机种子", "default": None,
     "min": 0, "max": MAX_SEED, "step": 1},
]


def parse_sampling_settings(settings: dict) -> dict:
    """Validate sampling options; a missing ``seed`` draws a fresh permutation seed."""
    known = {spec["key"] for spec in SAMPLING_SETTINGS}
    if settings.keys() - known:
        raise ValueError("存在本项目未定义的抽检参数")
    parsed = {"target_width": 0.20, "seed": randbelow(MAX_SEED + 1)}
    for spec in SAMPLING_SETTINGS:
        key = spec["key"]
        if key not in settings:
            continue
        value = settings[key]
        if type(value) not in (int, float) or not isfinite(value) or not spec["min"] <= value <= spec["max"]:
            raise ValueError(f'{spec["label"]}须为 {spec["min"]} 至 {spec["max"]} 之间的数值。')
        if spec["step"] == 1 and value != int(value):
            raise ValueError(f'{spec["label"]}必须是整数')
        parsed[key] = int(value) if spec["step"] == 1 else float(value)
    parsed["seed"] = int(parsed["seed"])
    return parsed


def build_plan(rows: list[dict], seed: int) -> dict:
    """Freeze every pending piece's plate encoding and draw an SRSWOR visiting order.

    Each piece appears exactly once, so one random permutation of all pieces is
    an equal-probability draw without replacement.  The encodings come from the
    run's frozen codebook and are captured alongside the order.
    """
    if not rows:
        raise ValueError("该运行没有待检首件，无法开抽。")
    pieces = sorted(
        (
            {
                "piece_id": row["id"],
                "batch_id": row["batch_id"],
                "plate_code": row["plate_code"],
                "ink_code": row["ink_code"],
                "encoding": float(row["plate_code_rate"]),
            }
            for row in rows
        ),
        key=lambda piece: piece["piece_id"],
    )
    for piece in pieces:
        if not 0.0 <= piece["encoding"] <= 1.0:
            raise ValueError(f'首件 {piece["piece_id"]} 的印版编码不在 0 至 1 之间。')
    order = Random(seed).sample(range(len(pieces)), len(pieces))
    plan = [{"position": position, **pieces[index]} for position, index in enumerate(order, start=1)]
    mean_encoding = fsum(piece["encoding"] for piece in plan) / len(plan)
    return {"population_size": len(plan), "mean_encoding": mean_encoding, "plan": plan}


@lru_cache(maxsize=512)
def _critical(population: int, count: int, confidence: float) -> float | None:
    looks = max(1, population - MIN_EARLY_SAMPLE)
    alpha = (1.0 - confidence) / looks
    critical = student_t.ppf(1 - alpha / 2, count - 1)
    return critical if isfinite(critical) else None


def _interval(estimate: float, residuals: list[float], count: int,
              population: int, confidence: float) -> dict:
    """Finite-population t-interval with a Bonferroni correction over all looks."""
    mean = fsum(residuals) / count
    variance = fsum((residual - mean) ** 2 for residual in residuals) / (count - 1)
    standard_error = sqrt((1 - count / population) * variance / count)
    critical = _critical(population, count, confidence)
    if critical is None:
        return {"standard_error": standard_error, "interval_low": None,
                "interval_high": None, "interval_width": None}
    half_width = critical * standard_error
    return {"standard_error": standard_error, "interval_low": estimate - half_width,
            "interval_high": estimate + half_width, "interval_width": 2 * half_width}


def _metrics(pieces: list[dict], values: list[int], count: int, mean_encoding: float,
             confidence: float, census: bool) -> dict:
    residuals = [value - pieces[index]["encoding"] for index, value in enumerate(values[:count])]
    residual_mean = fsum(residuals) / count
    actual_rate = fsum(values[:count]) / count
    metrics = {
        "sampled": count,
        "mean_encoding": mean_encoding,
        "mean_residual": residual_mean,
        "actual_rate": actual_rate,
        "estimate": actual_rate if census else mean_encoding + residual_mean,
        "confidence": confidence,
        "is_census": census,
        "standard_error": None,
        "interval_low": None,
        "interval_high": None,
        "interval_width": None,
    }
    if not census and 2 <= count < len(pieces):
        metrics.update(_interval(metrics["estimate"], residuals, count, len(pieces), confidence))
    return metrics


def _scan(pieces: list[dict], values: list[int], mean_encoding: float,
          confidence: float, target_width: float) -> tuple[int | None, dict | None]:
    """Return the first prefix that is narrow enough, scanning the locked order front to back."""
    population = len(pieces)
    residuals: list[float] = []
    for count, value in enumerate(values, start=1):
        residuals.append(value - pieces[count - 1]["encoding"])
        if count < MIN_EARLY_SAMPLE or count >= population:
            continue
        estimate = mean_encoding + fsum(residuals) / count
        interval = _interval(estimate, residuals, count, population, confidence)
        width = interval["interval_width"]
        if width is not None and width <= target_width:
            return count, {**_metrics(pieces, values, count, mean_encoding, confidence, census=False),
                           **interval}
    return None, None


def evaluate(plan: dict, receipts: dict[str, int], target_width: float,
             confidence: float = CONFIDENCE, sealed_position: int | None = None) -> dict:
    """Advance the estimate along the contiguous prefix of the locked order.

    Receipts may arrive in any order.  Only the contiguous prefix of the
    visiting order can move the estimate; later arrivals wait until earlier
    pieces appear.  Once a result is sealed (early or census), later receipts
    are kept only as quality evidence and never change the sealed figures.
    """
    pieces = plan["plan"]
    population = len(pieces)
    position_of = {piece["piece_id"]: piece["position"] for piece in pieces}
    by_position: dict[int, int] = {}
    for piece_id, reprint in receipts.items():
        position = position_of.get(piece_id)
        if position is not None:
            by_position[position] = int(reprint)

    contiguous = 0
    while contiguous + 1 in by_position:
        contiguous += 1
    values = [by_position[position] for position in range(1, contiguous + 1)]

    if sealed_position is None and contiguous:
        sealed_position, _ = _scan(
            pieces, values, plan["mean_encoding"], confidence, target_width,
        )
    if sealed_position is None and contiguous == population:
        sealed_position = population

    if sealed_position is not None:
        if sealed_position >= population:
            status, seal_reason = "sealed_census", "census"
            metrics = _metrics(pieces, values, population, plan["mean_encoding"], confidence, census=True)
        else:
            status, seal_reason = "sealed_early", "width"
            metrics = _metrics(pieces, values, sealed_position, plan["mean_encoding"], confidence, census=False)
        sampled = sealed_position
        evidence = sum(position > sealed_position for position in by_position)
    else:
        status, seal_reason, sampled, evidence = "collecting", None, contiguous, 0
        metrics = (
            _metrics(pieces, values, contiguous, plan["mean_encoding"], confidence, census=False)
            if contiguous else None
        )
    return {
        "status": status,
        "seal_reason": seal_reason,
        "sealed_position": sealed_position,
        "sampled": sampled,
        "contiguous": contiguous,
        "receipt_count": len(by_position),
        "evidence_count": evidence,
        "metrics": _present(metrics),
    }


def _present(metrics: dict | None) -> dict | None:
    if metrics is None:
        return None
    shown = {}
    for key, value in metrics.items():
        if isinstance(value, bool):
            shown[key] = value
        elif isinstance(value, int):
            shown[key] = value
        elif isinstance(value, (float,)):
            shown[key] = round(float(value), 6)
        else:
            shown[key] = value
    return shown
