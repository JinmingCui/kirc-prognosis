"""围绕身高的少量预先限定组合；防止无限制搜索特征。"""

from __future__ import annotations

import experiment_residual_models as experiment

OUTPUT_DIR = experiment.OUTPUT_DIR


def configure_specs() -> None:
    height = "combine_height_inches"
    weight = "combine_weight"
    forty = "forty_yard_dash"
    agility = "agility_cone_plus_shuttle"
    school = "college_last_team_srs"
    ypr = "college_last_ypr_strength_adjusted"
    experiment.MODEL_SPECS = {
        "draft_only": experiment.spec(["draft_pick"]),
        "height": experiment.spec(["draft_pick", height]),
        "height_weight": experiment.spec(["draft_pick", height, weight]),
        "height_weight_forty": experiment.spec(["draft_pick", height, weight, forty]),
        "height_agility": experiment.spec(["draft_pick", height, agility]),
        "height_school_srs": experiment.spec(["draft_pick", height, school]),
        "height_college_ypr": experiment.spec(["draft_pick", height, ypr]),
    }


def main() -> None:
    configure_specs()
    primary = experiment.load_primary()
    folds, predictions, summary = experiment.fixed_rolling(primary)
    nested_predictions, nested_summary, selections, inner_summary = experiment.nested_rolling(primary)
    folds.to_csv(OUTPUT_DIR / "height_fixed_fold_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "height_fixed_oof_predictions.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "height_fixed_oof_metrics.csv", index=False)
    nested_predictions.to_csv(OUTPUT_DIR / "height_nested_oof_predictions.csv", index=False)
    nested_summary.to_csv(OUTPUT_DIR / "height_nested_oof_metrics.csv", index=False)
    selections.to_csv(OUTPUT_DIR / "height_nested_selections.csv", index=False)
    inner_summary.to_csv(OUTPUT_DIR / "height_nested_inner_metrics.csv", index=False)
    print("身高中心的小组组合实验完成")
    print("\n固定候选滚动 OOF：")
    print(summary.sort_values("roc_auc", ascending=False)[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套年份选择 OOF：")
    print(nested_summary[["model", "roc_auc", "average_precision", "brier", "recall", "f1"]].to_string(index=False))
    print("\n嵌套选择记录：")
    print(selections.to_string(index=False))


if __name__ == "__main__":
    main()
