"""Input columns and settings shared by the domain and the application."""

from .sampling import SAMPLING_SETTINGS

COLUMNS = ("id", "batch_id", "split", "plate_code", "ink_code", "reprint")
FEATURES = ("plate_code", "ink_code")
FIELDS = {
    "id": "首件记录号",
    "batch_id": "生产批次",
    "split": "样本用途",
    "plate_code": "印版编号",
    "ink_code": "油墨编号",
    "reprint": "已确认返印",
}
SETTINGS = [
    {"key": "smoothing", "label": "平滑权重（等效历史件数）", "default": 8,
     "min": 1, "max": 50, "step": 1},
    {"key": "review_threshold", "label": "首件优先复核线", "default": 0.5,
     "min": 0, "max": 1, "step": 0.01},
]

SPEC = {
    "columns": list(COLUMNS),
    "fields": FIELDS,
    "settings": SETTINGS,
    "modules": {
        "datasets": "首件来源台账",
        "runs": "编码运行",
        "results": "返印编码册",
        "reviews": "交班复核",
    },
    "limitation": "留出对照仅反映本次已留批次。少量返印和回退样本会影响结果，新类别需由印刷班核对。",
    "dataset_name": "20261125-字盘首件交班.csv",
    "recommendation": "先核对新印版和新油墨，再按印版编码复核达到优先线的待检首件。",
    "sampling": {
        "settings": SAMPLING_SETTINGS,
        "confidence": 0.95,
        "estimator": "全班编码均值 + 抽中件平均残差（实测 − 编码）",
        "order": "开抽前锁定印版编码，按等概率不放回抽取全件顺序",
        "seal": "按抽检顺序逐件累计，区间首次不大于封存宽度即定格；全检才停则报实际返印率",
        "recovery": "乱序、并发或中断恢复均沿用原顺序与首个达标位置；封存后回执仅作凭据",
    },
}


def parse_settings(settings: dict) -> dict[str, float]:
    parsed = {}
    for spec in SETTINGS:
        value = settings.get(spec["key"], spec["default"])
        if type(value) not in (int, float) or not spec["min"] <= value <= spec["max"]:
            raise ValueError(f'{spec["label"]}须为 {spec["min"]} 至 {spec["max"]} 之间的数值。')
        parsed[spec["key"]] = float(value)
    return parsed
