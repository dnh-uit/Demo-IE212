"""Baseline CatBoost theo bài [1]

Chạy nhanh 1 cấu hình:   python src/train_catboost.py --quick
Chạy đủ lưới của bài [1]: python src/train_catboost.py
"""

import argparse
import itertools
import json
import os
import sys
import time

import pandas as pd
from catboost import CatBoostRegressor

sys.path.insert(0, "src")
from evaluate import metrics, save_preds  # noqa: E402
from features import CAT, build_features, employer_counts, load_splits, target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

train, val, test = load_splits("data")

# lưới siêu tham số của bài [1]
if args.quick:
    grid = [{"iterations": 500, "depth": 8, "learning_rate": 0.1}]
else:
    grid = [{"iterations": it, "depth": d, "learning_rate": lr}
            for it, d, lr in itertools.product([500, 1000], [6, 8, 10], [0.01, 0.03, 0.1])]

# chọn siêu tham số: học trên 2020-2024, chấm trên 2025
counts = employer_counts(train)
X_tr, y_tr = build_features(train, counts), target(train)
X_va, y_va = build_features(val, counts), target(val)

best, best_mae = None, float("inf")
for params in grid:
    t0 = time.time()
    m = CatBoostRegressor(**params, loss_function="RMSE", random_seed=42, verbose=0,
                          thread_count=-1)
    m.fit(X_tr, y_tr, cat_features=CAT)
    mae = metrics(y_va, m.predict(X_va))["MAE"]
    print(f"{params}  val MAE={mae:,.0f}  ({time.time() - t0:.0f}s)")
    if mae < best_mae:
        best, best_mae, best_model = params, mae, m

print("\ncấu hình tốt nhất:", best)
save_preds("catboost", "val", val["CASE_NUMBER"], y_va, best_model.predict(X_va))

# học lại trên 2020-2025 với cấu hình tốt nhất rồi chấm trên 2026
full = pd.concat([train, val], ignore_index=True)
counts_full = employer_counts(full)
final = CatBoostRegressor(**best, loss_function="RMSE", random_seed=42, verbose=0,
                          thread_count=-1)
final.fit(build_features(full, counts_full), target(full), cat_features=CAT)
save_preds("catboost", "test", test["CASE_NUMBER"], target(test),
           final.predict(build_features(test, counts_full)))

# lưu lại để bước 5e đưa lên HDFS
os.makedirs("models/catboost", exist_ok=True)
final.save_model("models/catboost/model.cbm")
with open("models/catboost/employer_counts.json", "w") as f:
    json.dump(counts_full, f)
with open("models/catboost/params.json", "w") as f:
    json.dump(best, f)
