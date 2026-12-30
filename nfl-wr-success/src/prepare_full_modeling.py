"""准备 2005—2023 届正式时间划分和无数据泄漏的建模输入。

运行方式：在 PyCharm 中右键本文件，选择 Run 'prepare_full_modeling'。
运行前：成功运行 finalize_full_college_sample.py。

输入：data/processed/full_model_sample.csv
      data/processed/full_college_model_sample.csv
输出：data/processed/full_base_modeling.csv
      data/processed/full_college_modeling.csv
      data/processed/full_modeling_assignments.csv
      data/processed/full_modeling_split_summary.csv

固定时间划分：
- train：2005—2015 届，用于训练、补值、标准化和交叉验证。
- validation：2016—2018 届，用于预先约定的模型方案比较。
- test：2019—2023 届，最终测试，方案锁定前不用于调参。

样本用途：
1. full_base_modeling.csv：541 人，支持选秀与 Combine 基础模型。
2. full_college_modeling.csv：378 人，支持大学增量模型。
3. 比较大学增量价值时，基础模型也必须在同一 378 人上重新训练。
4. 两张建模表不包含 NFL 后三年的逐季数据，防止把结果泄漏为特征。
5. 本步骤不补缺失值、不训练模型，也不修改任何三届试验文件。
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from add_college_features import KEYS, require_columns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASE_INPUT_PATH = PROCESSED_DIR / "full_model_sample.csv"
COLLEGE_INPUT_PATH = PROCESSED_DIR / "full_college_model_sample.csv"

TRAIN_SEASONS = list(range(2005, 2016))
VALIDATION_SEASONS = list(range(2016, 2019))
TEST_SEASONS = list(range(2019, 2024))
ALL_SEASONS = set(TRAIN_SEASONS + VALIDATION_SEASONS + TEST_SEASONS)
SPLIT_WINDOWS = {
    "train": "2005-2015",
    "validation": "2016-2018",
    "test": "2019-2023",
}

METADATA_COLUMNS = [
    "draft_season",
    "draft_round",
    "draft_pick",
    "draft_team",
    "player_name",
    "college",
    "gsis_id",
    "pfr_player_id",
    "combine_match_status",
    "combine_position",
]
COMBINE_FEATURES = [
    "combine_height_inches",
    "combine_weight",
    "forty_yard_dash",
    "bench_press",
    "vertical_jump",
    "broad_jump",
    "three_cone",
    "shuttle",
]
BASE_FEATURES = ["draft_pick", "age_at_draft"] + COMBINE_FEATURES
COLLEGE_FEATURES = [
    "college_last_receptions",
    "college_last_receiving_yards",
    "college_last_receiving_tds",
    "college_last_yards_per_reception",
    "college_last_team_receiving_yards",
    "college_last_team_yards_share",
    "college_career_seasons",
    "college_career_receptions",
    "college_career_receiving_yards",
    "college_career_receiving_tds",
    "college_career_yards_per_reception",
]
COLLEGE_METADATA = [
    "college_last_season",
    "college_cfbd_player_id",
    "college_cfbd_player_name",
    "college_cfbd_team",
    "college_features_ready",
]
EXPECTED_SPLIT_COUNTS = {
    "base": {"train": 314, "validation": 81, "test": 146},
    "college": {"train": 153, "validation": 80, "test": 145},
}


def height_to_inches(value: object) -> float:
    """把 Combine 的 6-2 身高格式转换成 74 英寸，异常格式保留缺失。"""
    if value is None or pd.isna(value):
        return float("nan")
    match = re.fullmatch(r"\s*(\d+)-(\d+)\s*", str(value))
    if not match:
        return float("nan")
    feet, inches = (int(part) for part in match.groups())
    return float(feet * 12 + inches) if inches < 12 else float("nan")


def assign_split(draft_season: int) -> str:
    """只根据选秀年份分配时间区间，不看球员是否成功。"""
    if draft_season in TRAIN_SEASONS:
        return "train"
    if draft_season in VALIDATION_SEASONS:
        return "validation"
    if draft_season in TEST_SEASONS:
        return "test"
    raise ValueError(f"选秀年份超出 2005—2023 范围：{draft_season}")


def read_boolean(series: pd.Series, label: str) -> pd.Series:
    """严格转换布尔列，避免把字符串 False 当成真值。"""
    converted = series.astype("string").str.strip().str.lower().map(
        {"true": True, "false": False}
    )
    if converted.isna().any():
        raise ValueError(f"{label}含空白或无法识别的布尔值")
    return converted.astype(bool)


def prepare_sample(path: Path, sample_kind: str) -> pd.DataFrame:
    """读取一张样本表，核对身份标签并转换选秀前数值特征。"""
    sample = pd.read_csv(
        path,
        dtype={"pfr_player_id": "string", "gsis_id": "string"},
        low_memory=False,
    )
    required = set(
        METADATA_COLUMNS
        + ["age_at_draft", "success_500", "combine_height", "combine_weight"]
        + [feature for feature in COMBINE_FEATURES if feature != "combine_height_inches"]
    )
    if sample_kind == "college":
        required.update(COLLEGE_FEATURES + COLLEGE_METADATA)
    require_columns(sample, required, f"{sample_kind} 建模输入")

    if sample.empty:
        raise ValueError(f"{sample_kind} 建模输入为空")
    if sample.duplicated(KEYS).any():
        raise ValueError(f"{sample_kind} 建模输入存在重复的年份和顺位")
    observed_seasons = set(sample["draft_season"].unique())
    expected_seasons = ALL_SEASONS if sample_kind == "base" else set(range(2010, 2024))
    if observed_seasons != expected_seasons:
        expectation = (
            "2005—2023 每一届" if sample_kind == "base" else "2010—2023 每一届"
        )
        raise ValueError(f"{sample_kind} 建模输入必须覆盖{expectation}")

    sample["draft_season"] = pd.to_numeric(
        sample["draft_season"], errors="raise"
    ).astype(int)
    sample["success_500"] = pd.to_numeric(
        sample["success_500"], errors="raise"
    ).astype(int)
    if not sample["success_500"].isin([0, 1]).all():
        raise ValueError("success_500 只能取 0 或 1")

    sample["combine_height_inches"] = sample["combine_height"].map(height_to_inches)
    numeric_features = [
        feature for feature in BASE_FEATURES if feature != "combine_height_inches"
    ]
    if sample_kind == "college":
        numeric_features += COLLEGE_FEATURES
    for feature in numeric_features:
        # 不让无法识别的文本悄悄变成缺失值； Combine 身高由上方专门解析。
        sample[feature] = pd.to_numeric(sample[feature], errors="raise")

    sample["time_split"] = sample["draft_season"].map(assign_split)
    sample = sample.sort_values(KEYS).reset_index(drop=True)

    if sample_kind == "college":
        ready = read_boolean(
            sample["college_features_ready"], "大学特征完整标记"
        )
        if not ready.all():
            raise ValueError("378 人大学建模表中混入了特征未完整的球员")
        if sample[COLLEGE_FEATURES].isna().any().any():
            raise ValueError("378 人大学建模表仍有缺失大学特征，不能填 0 代替")

    expected_total = 541 if sample_kind == "base" else 378
    if len(sample) != expected_total:
        raise ValueError(
            f"{sample_kind} 样本应为 {expected_total} 人，实际为 {len(sample)} 人"
        )
    actual_counts = sample["time_split"].value_counts().to_dict()
    if actual_counts != EXPECTED_SPLIT_COUNTS[sample_kind]:
        raise ValueError(
            f"{sample_kind} 时间划分人数异常：{actual_counts}；"
            f"预期为 {EXPECTED_SPLIT_COUNTS[sample_kind]}"
        )
    for split in SPLIT_WINDOWS:
        labels = sample.loc[sample["time_split"].eq(split), "success_500"]
        if labels.nunique() != 2:
            raise ValueError(f"{sample_kind} 的 {split} 必须同时包含两个标签类别")
    return sample


def validate_college_subset(base: pd.DataFrame, college: pd.DataFrame) -> None:
    """378 人必须全部来自 541 人基础样本，且 PFR 身份一致。"""
    checked = college[KEYS + ["pfr_player_id"]].merge(
        base[KEYS + ["pfr_player_id"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_college", "_base"),
        indicator=True,
    )
    if checked["_merge"].ne("both").any():
        keys = checked.loc[checked["_merge"].ne("both"), KEYS].to_dict("records")
        raise ValueError(f"大学样本中有球员不在基础样本内：{keys}")
    mismatch = checked["pfr_player_id_college"].fillna("").ne(
        checked["pfr_player_id_base"].fillna("")
    )
    if mismatch.any():
        keys = checked.loc[mismatch, KEYS].to_dict("records")
        raise ValueError(f"大学样本与基础样本的 PFR 编号不一致：{keys}")


def make_assignments(base: pd.DataFrame, college: pd.DataFrame) -> pd.DataFrame:
    """为 541 人记录时间划分和是否属于 378 人大学比较子样本。"""
    college_flag = college[KEYS].copy()
    college_flag["college_model_eligible"] = True
    assignments = base[
        KEYS
        + ["player_name", "pfr_player_id", "success_500", "time_split"]
    ].merge(college_flag, on=KEYS, how="left", validate="one_to_one")
    assignments["college_model_eligible"] = assignments[
        "college_model_eligible"
    ].fillna(False).astype(bool)
    if int(assignments["college_model_eligible"].sum()) != len(college):
        raise RuntimeError("大学子样本标记人数与 378 人不一致")
    return assignments


def make_split_summary(
    base: pd.DataFrame, college: pd.DataFrame
) -> pd.DataFrame:
    """汇总两套样本在每个时间区间的人数、实际年份和类别构成。"""
    rows = []
    for sample_kind, sample in [("base", base), ("college", college)]:
        for split in SPLIT_WINDOWS:
            group = sample.loc[sample["time_split"].eq(split)]
            seasons = sorted(group["draft_season"].unique())
            successes = int(group["success_500"].sum())
            rows.append(
                {
                    "sample": sample_kind,
                    "split": split,
                    "split_window": SPLIT_WINDOWS[split],
                    "observed_draft_seasons": ";".join(str(year) for year in seasons),
                    "players": len(group),
                    "success_500": successes,
                    "not_success_500": len(group) - successes,
                    "success_rate": successes / len(group),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    base = prepare_sample(BASE_INPUT_PATH, "base")
    college = prepare_sample(COLLEGE_INPUT_PATH, "college")
    validate_college_subset(base, college)
    assignments = make_assignments(base, college)
    summary = make_split_summary(base, college)

    # 只保留身份、时间划分、选秀前特征和标签，不带入 NFL 后三年逐季结果。
    base_output = base[
        METADATA_COLUMNS + ["time_split"] + BASE_FEATURES + ["success_500"]
    ].copy()
    college_output = college[
        METADATA_COLUMNS
        + COLLEGE_METADATA
        + ["time_split"]
        + BASE_FEATURES
        + COLLEGE_FEATURES
        + ["success_500"]
    ].copy()
    forbidden_prefixes = ("nfl_y1_", "nfl_y2_", "nfl_y3_")
    for output, label in [(base_output, "基础"), (college_output, "大学")]:
        leaked = [
            column for column in output.columns if column.startswith(forbidden_prefixes)
        ]
        if leaked:
            raise RuntimeError(f"{label}建模表混入 NFL 结果字段：{leaked}")

    base_path = PROCESSED_DIR / "full_base_modeling.csv"
    college_path = PROCESSED_DIR / "full_college_modeling.csv"
    assignments_path = PROCESSED_DIR / "full_modeling_assignments.csv"
    summary_path = PROCESSED_DIR / "full_modeling_split_summary.csv"
    base_output.to_csv(base_path, index=False)
    college_output.to_csv(college_path, index=False)
    assignments.to_csv(assignments_path, index=False)
    summary.to_csv(summary_path, index=False, float_format="%.6f")

    print("2005—2023 届正式建模数据与时间划分已准备好")
    print(f"基础模型输入：{len(base_output)} 人")
    print(f"大学模型及相同样本比较输入：{len(college_output)} 人")
    print("\n时间划分：")
    print(summary.round({"success_rate": 4}).to_string(index=False))
    print(f"\n基础建模表：{base_path.relative_to(PROJECT_ROOT)}")
    print(f"大学建模表：{college_path.relative_to(PROJECT_ROOT)}")
    print(f"541 人划分与大学子样本标记：{assignments_path.relative_to(PROJECT_ROOT)}")
    print(f"时间划分汇总：{summary_path.relative_to(PROJECT_ROOT)}")
    print("\n注意：尚未补值或训练模型；2019—2023 最终测试集不要用于调参。")


if __name__ == "__main__":
    main()
