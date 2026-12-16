"""Đánh giá chung cho mọi mô hình

Quy ước file dự đoán: preds/<model>_<split>.csv, 4 cột
    CASE_NUMBER, split, y_true, y_pred
- model: lr, lasso, rf, catboost, ensemble, xgb (chữ thường, không dấu cách)
- split: val (FY2025) hoặc test (FY2026)
- y_true, y_pred: USD/năm. Mô hình học trên log(lương) phải exp trước khi lưu

Xem bảng tổng hợp:  python src/evaluate.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PREDS_DIR = Path("preds")
MODELS = ["lr", "lasso", "rf", "catboost", "ensemble", "xgb"]
SPLITS = ["val", "test"]


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    ss_res = np.sum(err ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - ss_res / ss_tot),
        "MAPE": float(np.mean(np.abs(err / y_true)) * 100),
    }


def save_preds(model: str, split: str, case_numbers, y_true, y_pred,
               out_dir=PREDS_DIR) -> dict:
    """Kiểm tra định dạng, lưu file dự đoán và trả về các chỉ số"""
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}, nhận được '{split}'")
    if model not in MODELS and not model.startswith("xgb"):
        print(f"[!] tên mô hình '{model}' không nằm trong danh sách chung {MODELS}")

    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_pred) != len(y_true):
        raise ValueError("y_pred và y_true không cùng số dòng")
    if np.isnan(y_pred).any():
        raise ValueError("y_pred có giá trị NaN")
    if np.median(y_pred) < 1000:
        raise ValueError("y_pred quá nhỏ, có thể đang là log(lương), cần np.exp trước khi lưu")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "CASE_NUMBER": list(case_numbers),
        "split": split,
        "y_true": np.asarray(y_true, dtype=float),
        "y_pred": y_pred,
    }).to_csv(out / f"{model}_{split}.csv", index=False)

    m = metrics(y_true, y_pred)
    print(f"{model:10s} {split:5s}  " + "  ".join(f"{k}={v:,.3f}" for k, v in m.items()))
    return m


def summary(preds_dir=PREDS_DIR) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(preds_dir).glob("*_*.csv")):
        model, split = f.stem.rsplit("_", 1)
        p = pd.read_csv(f)
        rows.append({"model": model, "split": split, "n": len(p),
                     **metrics(p["y_true"], p["y_pred"])})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["split", "MAE"]).reset_index(drop=True)


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else PREDS_DIR
    table = summary(d)
    if table.empty:
        print(f"chưa có file dự đoán nào trong {d}/")
    else:
        pd.set_option("display.float_format", "{:,.3f}".format)
        print(table.to_string(index=False))
