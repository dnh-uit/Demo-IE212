"""Baseline Random Forest theo bài [1]

Chạy nhanh 1 cấu hình: python src/train_rf.py --quick
Chạy đủ lưới của bài [1]: python src/train_rf.py
"""

import argparse
import itertools
import json
import os
import sys
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, "src")
from evaluate import metrics, save_preds  # noqa: E402
from features import CAT, NUM, build_features, employer_counts, load_splits, target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

train, val, test = load_splits("data")

# lưới siêu tham số Random Forest của bài [1]
if args.quick:
    grid = [{"n_estimators": 100, "max_features": "sqrt", "max_depth": 20}]
else:
    grid = [
        {"n_estimators": n, "max_features": mf, "max_depth": d}
        for n, mf, d in itertools.product([50, 100, 150], ["sqrt", 0.3], [20, 30, None])
    ]


def make_model(params):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT),
        ("num", StandardScaler(), NUM),
    ])
    rf = RandomForestRegressor(**params, random_state=42, n_jobs=8)
    return Pipeline([("pre", pre), ("rf", rf)])


# chọn siêu tham số: học trên 2020-2024, chấm trên 2025
counts = employer_counts(train)
X_tr, y_tr = build_features(train, counts), target(train)
X_va, y_va = build_features(val, counts), target(val)

best, best_mae = None, float("inf")
for params in grid:
    t0 = time.time()
    m = make_model(params)
    m.fit(X_tr, y_tr)
    mae = metrics(y_va, m.predict(X_va))["MAE"]
    print(f"{params} val MAE={mae:,.0f} ({time.time() - t0:.0f}s)")
    if mae < best_mae:
        best, best_mae, best_model = params, mae, m

print("\ncấu hình tốt nhất:", best)
save_preds("rf", "val", val["CASE_NUMBER"], y_va, best_model.predict(X_va))

# học lại trên 2020-2025 với cấu hình tốt nhất rồi chấm trên 2026
full = pd.concat([train, val], ignore_index=True)
counts_full = employer_counts(full)
final = make_model(best)
final.fit(build_features(full, counts_full), target(full))
save_preds(
    "rf",
    "test",
    test["CASE_NUMBER"],
    target(test),
    final.predict(build_features(test, counts_full)),
)

# lưu lại để bước 5e đưa lên HDFS
os.makedirs("models/rf", exist_ok=True)
joblib.dump(final, "models/rf/model.joblib", compress=3)
with open("models/rf/employer_counts.json", "w") as f:
    json.dump(counts_full, f)
with open("models/rf/params.json", "w") as f:
    json.dump(best, f)