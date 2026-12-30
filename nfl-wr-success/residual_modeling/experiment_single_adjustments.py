"""每次只用一个大学／体测信号修正顺位，检验最小增量并做嵌套选择。"""

from __future__ import annotations

import pandas as pd

import experiment_residual_models as experiment
from prepare_residual_modeling import COLLEGE_COMPACT, COMBINE_COMPACT, INTERACTION_FEATURES

OUTPUT_DIR = experiment.OUTPUT_DIR
SINGLE_FEATURES = ["age_at_draft"] + COLLEGE_COMPACT + COMBINE_COMPACT + INTERACTION_FEATURES


def configure_specs() -> None:
    specs = {"draft_only": experiment.spec(["draft_pick"])}
    for feature in SINGLE_FEATURES:
        specs[f"single_raw__{feature}"] = experiment.spec(["draft_pick", feature])
        specs[f"single_residual__{feature}"] = experiment.spec(
            ["draft_pick", feature], residual=True
        )
        specs[f"single_residual_c01__{feature}"] = experiment.spec(
            ["draft_pick", feature], residual=True, c=0.1
        )
    experiment.MODEL_SPECS = specs


def main() -> None:
    configure_specs()
    primary = experiment.load_primary()
    folds, predictions, summary = experiment.fixed_rolling(primary)
    nested_predictions, nested_summary, selections, inner_summary = experiment.nested_rolling(primary)
    folds.to_csv(OUTPUT_DIR / "single_fixed_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "single_fixed_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "single_fixed_oof_metrics.csv", index=False)
    nested_predictions.to_csv(OUTPUT_DIR / "single_nested_oof_predictions.csv", index=False)
    nested_summary.to_csv(OUTPUT_DIR / "single_nested_oof_metrics.csv", index=False)
    selections.to_csv(OUTPUT_DIR / "single_nested_selections.csv", index=False)
    inner_summary.to_csv(OUTPUT_DIR / "single_nested_inner_metrics.csv", index=False)
    print("单项大学／体测修正实验完成")
    print("\n固定单项候选滚动 OOF（按 AUC 排序）：")
    print(summary.sort_values("roc_auc", ascending=False)[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套年份选择 OOF：")
    print(nested_summary[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套选择记录：")
    print(selections.to_string(index=False))


if __name__ == "__main__":
    main()
