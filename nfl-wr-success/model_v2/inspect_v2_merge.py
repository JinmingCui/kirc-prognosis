from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1] / "data" / "processed"
snap = pd.read_csv(root / "v2_snap_labels" / "v2_snap_model_sample.csv")
college = pd.read_csv(root / "v2_college_features" / "v2_college_model_features.csv")
keys = ["draft_season", "draft_pick"]
assert not snap.duplicated(keys).any()
assert not college.duplicated(keys).any()
merged = snap.merge(college, on=keys, how="inner", suffixes=("", "_college_feature"), validate="one_to_one")
print("新标签：", len(snap))
print("大学特征：", len(college))
print("交集：", len(merged))
print("年份：", merged["draft_season"].min(), "-", merged["draft_season"].max())
print("年龄缺失：", merged["age_at_draft"].isna().sum())
print("标签：", merged["success_500_snap_adjusted"].value_counts().sort_index().to_dict())
print("姓名不一致：", (merged["player_name"] != merged["player_name_college_feature"]).sum())
print("大学特征未就绪：", (~merged["college_features_ready_v2"]).sum())
print("\n分届：")
print(merged.groupby("draft_season")["success_500_snap_adjusted"].agg(["count", "sum", "mean"]).to_string())
print("\n有标签但无大学特征的届别：")
missing = snap.merge(college[keys], on=keys, how="left", indicator=True)
print(missing.loc[missing["_merge"].eq("left_only")].groupby("draft_season").size().to_string())
print("\n新标签改动者在交集中的数量：", merged["label_changed"].sum())
print(merged.loc[merged["label_changed"], ["draft_season", "player_name", "success_500_original", "success_500_snap_adjusted"]].to_string(index=False))
