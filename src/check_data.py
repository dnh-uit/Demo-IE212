"""Kiểm tra dữ liệu và hàm đặc trưng trước khi huấn luyện: python src/check_data.py"""

import sys

import numpy as np

sys.path.insert(0, "src")
from features import build_features, employer_counts, load_splits, target  # noqa: E402

train, val, test = load_splits("data")
print(f"train FY2020-2024: {len(train):,} dòng")
print(f"val   FY2025     : {len(val):,} dòng")
print(f"test  FY2026     : {len(test):,} dòng")

counts = employer_counts(train)
X = build_features(train, counts)
print("\nđặc trưng:", list(X.columns))
print(X.head(3).to_string())
print("\nsố giá trị khác nhau:", X.nunique().to_dict())
print(f"lương trung vị train: {np.median(target(train)):,.0f} USD/năm")
