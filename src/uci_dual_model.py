"""Leakage-aware B2C/B2B routing and dual-model training for UCI Online Retail."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.basket_predictor import RANDOM_STATE, feature_engineering, make_preprocessor


@dataclass
class DualModelResult:
    rows: int
    train_rows: int
    test_rows: int
    b2c_rows: int
    b2b_rows: int
    b2c_metrics: dict[str, float]
    b2b_metrics: dict[str, float]
    overall_metrics: dict[str, float]
    baseline_metrics: dict[str, float]


def _metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** .5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _xgb_pipeline(X: pd.DataFrame) -> TransformedTargetRegressor:
    """Return a robust, log-target model; preprocessing is fit inside each CV fold."""
    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(X)),
        ("model", XGBRegressor(
            objective="reg:absoluteerror", n_estimators=450, learning_rate=.04,
            subsample=.8, colsample_bytree=.85, min_child_weight=5,
            reg_lambda=5., random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def _fit_segment_model(X: pd.DataFrame, y: pd.Series) -> Any:
    """Tune only on the segment's chronological training history."""
    if len(X) < 30:
        raise ValueError("Segment modeli için yeterli eğitim kaydı yok.")
    cv = TimeSeriesSplit(n_splits=min(5, max(2, len(X) // 30)))
    search = GridSearchCV(
        _xgb_pipeline(X),
        {"regressor__model__max_depth": [3, 5], "regressor__model__reg_alpha": [0., .2]},
        scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1,
    )
    search.fit(X, y)
    return search


def train_dual_models(
    data_path: str | Path = "data/processed/uci_online_retail_invoices.csv",
    reports_dir: str | Path = "reports",
    models_dir: str | Path = "models",
) -> DualModelResult:
    """Train B2C and B2B models, then route the chronological test period."""
    df = pd.read_csv(data_path, parse_dates=["invoice_date"])
    required = {"basket_amount", "customer_id", "customer_segment", "invoice_date"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Hazırlanmış UCI tablosunda eksik kolonlar: {sorted(missing)}")
    df = df.sort_values("invoice_date", kind="stable").reset_index(drop=True)
    split_at = int(.8 * len(df))
    train_raw, test_raw = df.iloc[:split_at].copy(), df.iloc[split_at:].copy()
    engineered = feature_engineering(df, "basket_amount")
    train, test = engineered.iloc[:split_at].copy(), engineered.iloc[split_at:].copy()
    excluded = ["basket_amount", "customer_id", "customer_segment"]
    feature_columns = [col for col in engineered.columns if col not in excluded]
    models: dict[str, Any] = {}
    for segment in ("B2C", "B2B"):
        subset = train.loc[train["customer_segment"] == segment]
        models[segment] = _fit_segment_model(subset[feature_columns], subset["basket_amount"])
    prediction = np.zeros(len(test))
    for segment in ("B2C", "B2B"):
        mask = test["customer_segment"].eq(segment)
        if mask.any():
            prediction[mask.to_numpy()] = np.clip(models[segment].predict(test.loc[mask, feature_columns]), 0, None)
    # The prepared segment is B2C for first orders; unknown values also route to B2C.
    unknown = ~test["customer_segment"].isin(["B2C", "B2B"])
    if unknown.any():
        prediction[unknown.to_numpy()] = np.clip(models["B2C"].predict(test.loc[unknown, feature_columns]), 0, None)
    segment_metrics = {}
    for segment in ("B2C", "B2B"):
        mask = test["customer_segment"].eq(segment)
        segment_metrics[segment] = _metrics(test.loc[mask, "basket_amount"], prediction[mask.to_numpy()]) if mask.any() else {}
    baseline = np.full(len(test), train["basket_amount"].median())
    result = DualModelResult(
        rows=len(df), train_rows=len(train), test_rows=len(test),
        b2c_rows=int(test["customer_segment"].eq("B2C").sum()), b2b_rows=int(test["customer_segment"].eq("B2B").sum()),
        b2c_metrics=segment_metrics["B2C"], b2b_metrics=segment_metrics["B2B"],
        overall_metrics=_metrics(test["basket_amount"], prediction), baseline_metrics=_metrics(test["basket_amount"], baseline),
    )
    reports = Path(reports_dir); reports.mkdir(parents=True, exist_ok=True)
    model_root = Path(models_dir); model_root.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["B2C"], model_root / "b2c_model.joblib")
    joblib.dump(models["B2B"], model_root / "b2b_model.joblib")
    joblib.dump({"feature_columns": feature_columns, "cold_start_segment": "B2C"}, model_root / "dual_model_metadata.joblib")
    (reports / "dual_model_metrics.json").write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def predict_basket_amount_dual(new_data: pd.DataFrame, models_dir: str | Path = "models") -> np.ndarray:
    """Route engineered invoice data; missing/unknown segments default safely to B2C."""
    root = Path(models_dir); metadata = joblib.load(root / "dual_model_metadata.joblib")
    engineered = feature_engineering(new_data.copy(), "basket_amount")
    features = engineered.reindex(columns=metadata["feature_columns"])
    segment = engineered.get("customer_segment", pd.Series("B2C", index=engineered.index)).fillna("B2C")
    b2c, b2b = joblib.load(root / "b2c_model.joblib"), joblib.load(root / "b2b_model.joblib")
    return np.where(segment.eq("B2B"), np.clip(b2b.predict(features), 0, None), np.clip(b2c.predict(features), 0, None))
