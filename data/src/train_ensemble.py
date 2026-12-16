"""Ensemble (Linear Regression + Random Forest + CatBoost) theo bài [1]

Kết hợp dự đoán bằng trung bình có trọng số:
    y_ens = w1 * y_lr + w2 * y_rf + w3 * y_cb
với w1, w2, w3 >= 0 và w1 + w2 + w3 = 1, tối ưu theo MAE trên tập val (FY2025).

Chạy nhanh (lưới thô): python src/train_ensemble.py --quick
Chạy đầy đủ: python src/train_ensemble.py
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import VotingRegressor

sys.path.insert(0, "src")
from evaluate import PREDS_DIR, metrics, save_preds  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

BASE_MODELS = ["lr", "rf", "catboost"]


def load_base_preds(split: str, preds_dir: Path = PREDS_DIR):
    """Đọc và căn chỉnh dự đoán của 3 mô hình thành phần theo CASE_NUMBER."""
    dfs = {}
    for name in BASE_MODELS:
        path = preds_dir / f"{name}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {path}. Hãy chạy train_{name}.py trước."
            )
        dfs[name] = pd.read_csv(path)

    ref_cases = dfs["lr"]["CASE_NUMBER"].to_numpy()
    same_order = all(
        len(dfs[m]) == len(ref_cases)
        and np.array_equal(dfs[m]["CASE_NUMBER"].to_numpy(), ref_cases)
        for m in BASE_MODELS[1:]
    )

    if same_order:
        case_numbers = dfs["lr"]["CASE_NUMBER"]
        y_true = dfs["lr"]["y_true"].to_numpy(dtype=float)
        P = np.column_stack(
            [dfs[m]["y_pred"].to_numpy(dtype=float) for m in BASE_MODELS]
        )
    else:
        merged = dfs["lr"][["CASE_NUMBER", "y_true", "y_pred"]].rename(
            columns={"y_pred": "pred_lr"}
        )
        for m in BASE_MODELS[1:]:
            merged = merged.merge(
                dfs[m][["CASE_NUMBER", "y_pred"]].rename(
                    columns={"y_pred": f"pred_{m}"}
                ),
                on="CASE_NUMBER",
                how="inner",
            )
        case_numbers = merged["CASE_NUMBER"]
        y_true = merged["y_true"].to_numpy(dtype=float)
        P = merged[[f"pred_{m}" for m in BASE_MODELS]].to_numpy(dtype=float)

    return case_numbers, y_true, P


def optimize_weights(P_val: np.ndarray, y_val: np.ndarray, quick: bool = False):
    """Tìm bộ trọng số (w1, w2, w3) >= 0, tổng = 1 sao cho MAE trên val nhỏ nhất."""
    step = 0.05 if quick else 0.01
    grid_vals = np.round(np.arange(0.0, 1.0 + 1e-9, step), 6)

    best_w = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
    best_mae = float("inf")

    # Bước 1: Quét lưới trên miền w1 + w2 + w3 = 1
    for w1 in grid_vals:
        for w2 in grid_vals:
            w3 = round(1.0 - w1 - w2, 6)
            if w3 < -1e-9:
                continue
            w = np.array([w1, w2, max(0.0, w3)], dtype=float)
            mae = float(np.mean(np.abs(y_val - P_val @ w)))
            if mae < best_mae:
                best_mae = mae
                best_w = w

    if quick:
        return best_w, best_mae

    # Bước 2: Tinh chỉnh liên tục bằng Nelder-Mead
    def loss_fn(raw_w):
        w = np.maximum(raw_w, 0.0)
        s = w.sum()
        if s <= 0:
            return 1e18
        w = w / s
        return float(np.mean(np.abs(y_val - P_val @ w)))

    res = minimize(
        loss_fn,
        best_w,
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-4, "maxiter": 2000},
    )
    cand_w = np.maximum(res.x, 0.0)
    if cand_w.sum() > 0:
        cand_w = cand_w / cand_w.sum()
        cand_mae = float(np.mean(np.abs(y_val - P_val @ cand_w)))
        if cand_mae < best_mae:
            best_w, best_mae = cand_w, cand_mae

    return best_w, best_mae


def build_and_save_ensemble(weights: np.ndarray, out_dir: str = "models/ensemble"):
    lr_path = Path("models/lr/lr.joblib")
    rf_path = Path("models/rf/model.joblib")
    cb_path = Path("models/catboost/model.cbm")

    for p in (lr_path, rf_path, cb_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Không tìm thấy {p}. Hãy chạy đủ train_lr.py, train_rf.py, train_catboost.py trước."
            )

    lr_model = joblib.load(lr_path)
    rf_model = joblib.load(rf_path)
    cb_model = CatBoostRegressor()
    cb_model.load_model(str(cb_path))

    # Gói vào VotingRegressor đã gắn sẵn mô hình đã fit + trọng số tối ưu
    ens = VotingRegressor(
        estimators=[("lr", lr_model), ("rf", rf_model), ("catboost", cb_model)],
        weights=weights.tolist(),
    )
    ens.estimators_ = [lr_model, rf_model, cb_model]

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(ens, f"{out_dir}/model.joblib", compress=3)

    # Copy employer_counts.json từ mô hình gốc để đồng bộ cấu trúc thư mục
    counts_src = Path("models/rf/employer_counts.json")
    if counts_src.exists():
        shutil.copy2(counts_src, f"{out_dir}/employer_counts.json")


# 1. Tối ưu trọng số trên tập val (FY2025)
t0 = time.time()
val_cases, y_val, P_val = load_base_preds("val")

for i, name in enumerate(BASE_MODELS):
    m = metrics(y_val, P_val[:, i])
    print(f"base {name:10s} val MAE={m['MAE']:,.2f} RMSE={m['RMSE']:,.2f} R2={m['R2']:.4f}")

weights, best_mae = optimize_weights(P_val, y_val, quick=args.quick)
w_dict = {
    "w1_lr": float(weights[0]),
    "w2_rf": float(weights[1]),
    "w3_catboost": float(weights[2]),
}
print(
    f"\ntrọng số tối ưu ({time.time() - t0:.1f}s): "
    f"w1(LR)={weights[0]:.4f}, w2(RF)={weights[1]:.4f}, w3(CatBoost)={weights[2]:.4f} "
    f"| val MAE={best_mae:,.2f}"
)

y_val_ens = P_val @ weights
save_preds("ensemble", "val", val_cases, y_val, y_val_ens)

# 2. Áp dụng bộ trọng số tối ưu lên tập test (FY2026)
test_cases, y_test, P_test = load_base_preds("test")
y_test_ens = P_test @ weights
save_preds("ensemble", "test", test_cases, y_test, y_test_ens)

# 3. Đóng gói và lưu vào models/ensemble/ để đẩy lên HDFS
build_and_save_ensemble(weights, out_dir="models/ensemble")
with open("models/ensemble/params.json", "w") as f:
    json.dump(
        {
            "models": BASE_MODELS,
            "weights": w_dict,
            "val_MAE": float(best_mae),
        },
        f,
        indent=2,
    )