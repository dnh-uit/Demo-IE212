"""Baseline Linear Regression và Lasso theo bài [1]

Chạy từ thư mục gốc đồ án:  python src/train_lr.py
Chạy nhanh (Lasso chỉ thử 1 alpha): python src/train_lr.py --quick
"""

import argparse
import json
import os
import sys
import time
import warnings

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, "src")
from evaluate import metrics, save_preds  # noqa: E402
from features import CAT, NUM, build_features, employer_counts, load_splits, target  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

# Lasso với alpha nhỏ hội tụ chậm trên ~1.100 cột one-hot; kết quả vẫn dùng được nên tắt cảnh báo
warnings.filterwarnings("ignore", category=ConvergenceWarning)

train, val, test = load_splits("data")


def make_model(est):
    """One-hot cho cột chữ (giá trị gặp < 20 lần gộp thành nhóm 'hiếm', giá trị mới ở năm sau
    cũng xếp vào nhóm này thay vì báo lỗi) + chuẩn hóa cột số, rồi tới mô hình tuyến tính."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT),
        ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("model", est)])


# chọn siêu tham số: học trên 2020-2024, chấm trên 2025
counts = employer_counts(train)
X_tr, y_tr = build_features(train, counts), target(train)
X_va, y_va = build_features(val, counts), target(val)

# Linear Regression không có siêu tham số
lr = make_model(LinearRegression()).fit(X_tr, y_tr)
save_preds("lr", "val", val["CASE_NUMBER"], y_va, lr.predict(X_va))

# Lasso: chọn alpha có MAE nhỏ nhất trên 2025
alphas = [1.0] if args.quick else [1, 3, 10, 30, 100]
best_alpha, best_mae = None, float("inf")
for a in alphas:
    t0 = time.time()
    m = make_model(Lasso(alpha=a, max_iter=5000)).fit(X_tr, y_tr)
    mae = metrics(y_va, m.predict(X_va))["MAE"]
    n_coef = int((m.named_steps["model"].coef_ != 0).sum())
    print(f"alpha={a:<6} val MAE={mae:,.0f}  hệ số khác 0={n_coef}  ({time.time() - t0:.0f}s)")
    if mae < best_mae:
        best_alpha, best_mae, best_lasso = a, mae, m

print("\nalpha tốt nhất:", best_alpha)
save_preds("lasso", "val", val["CASE_NUMBER"], y_va, best_lasso.predict(X_va))

# học lại trên 2020-2025 rồi chấm trên 2026
full = pd.concat([train, val], ignore_index=True)
counts_full = employer_counts(full)
X_full, y_full = build_features(full, counts_full), target(full)
X_te, y_te = build_features(test, counts_full), target(test)

os.makedirs("models/lr", exist_ok=True)
for name, est in [("lr", LinearRegression()), ("lasso", Lasso(alpha=best_alpha, max_iter=5000))]:
    final = make_model(est).fit(X_full, y_full)
    save_preds(name, "test", test["CASE_NUMBER"], y_te, final.predict(X_te))
    joblib.dump(final, f"models/lr/{name}.joblib")

with open("models/lr/employer_counts.json", "w") as f:
    json.dump(counts_full, f)
with open("models/lr/params.json", "w") as f:
    json.dump({"lasso_alpha": best_alpha}, f)
