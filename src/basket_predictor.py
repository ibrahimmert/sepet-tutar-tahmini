"""Leakage-aware, two-stage basket amount training pipeline."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")  # CLI/CI environments must not require a Tk desktop backend.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor

RANDOM_STATE = 42
LEAKAGE_PATTERN = re.compile(r"(payment|checkout|transaction|order[_ ]?(total|amount)|final[_ ]?(amount|price)|paid|refund)", re.I)


@dataclass
class RunResult:
    target: str
    rows: int
    features_used: list[str]
    excluded_features: list[str]
    zero_rate: float
    classifier: dict[str, float]
    positive_regression: dict[str, float]
    final_system: dict[str, float]
    baseline: dict[str, float]
    best_classifier: str
    best_regressor: str
    threshold: float
    final_strategy: str


def load_data(path: str | Path) -> pd.DataFrame:
    """Load a CSV and fail early for an empty file."""
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("CSV boş; eğitim için en az bir satır gereklidir.")
    return df


def validate_data(df: pd.DataFrame, target: str) -> dict[str, Any]:
    """Return schema-quality facts without changing the input data."""
    if target not in df:
        raise ValueError(f"Hedef kolon bulunamadı: {target}. Mevcut kolonlar: {list(df.columns)}")
    y = pd.to_numeric(df[target], errors="coerce")
    if y.isna().any():
        raise ValueError("Hedef kolon sayısal olmalı ve eksik/değersiz değer içermemeli.")
    if (y < 0).any():
        raise ValueError("Hedef kolonda negatif değer var; iş kuralını doğrulayıp veriyi düzeltin.")
    return {
        "shape": list(df.shape), "duplicates": int(df.duplicated().sum()),
        "missing_ratio": df.isna().mean().round(4).to_dict(),
        "constant_columns": df.columns[df.nunique(dropna=False).le(1)].tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(), "target_zero_rate": float((y == 0).mean()),
    }


def suspected_leakage_columns(columns: list[str], target: str) -> list[str]:
    """Conservative name-based candidates requiring business review before training."""
    return [c for c in columns if c != target and LEAKAGE_PATTERN.search(c)]


def feature_engineering(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Derive calendar fields only from columns that parse reliably as datetimes."""
    result = df.copy()
    for col in df.columns:
        date_named = bool(re.search(r"(date|time|timestamp)", col, re.I))
        if col == target or pd.api.types.is_numeric_dtype(df[col]) or not (pd.api.types.is_datetime64_any_dtype(df[col]) or date_named):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True, dayfirst=True, format="mixed")
        if parsed.notna().mean() >= 0.9:
            result[f"{col}__hour"] = parsed.dt.hour
            result[f"{col}__day_of_week"] = parsed.dt.dayofweek
            result[f"{col}__is_weekend"] = (parsed.dt.dayofweek >= 5).astype("int8")
            result[f"{col}__is_month_start"] = parsed.dt.is_month_start.astype("int8")
            result[f"{col}__is_month_end"] = parsed.dt.is_month_end.astype("int8")
            result[f"{col}__season"] = pd.Categorical(
                np.select(
                    [parsed.dt.month.isin([12, 1, 2]), parsed.dt.month.isin([3, 4, 5]), parsed.dt.month.isin([6, 7, 8])],
                    ["winter", "spring", "summer"], default="autumn"
                )
            )
            result = result.drop(columns=col)
    # These interactions are based solely on observable in-session behavior.
    if {"added_to_cart", "pages_viewed"}.issubset(result.columns):
        result["cart_per_page"] = result["added_to_cart"] / result["pages_viewed"].clip(lower=1)
    if {"pages_viewed", "time_on_site_minutes"}.issubset(result.columns):
        result["pages_per_minute"] = result["pages_viewed"] / result["time_on_site_minutes"].clip(lower=.1)
        result["engagement_score"] = result["pages_viewed"] * result["time_on_site_minutes"]
    return result


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ], remainder="drop")


def _metrics(y_true: pd.Series | np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {"mae": float(mean_absolute_error(y_true, predicted)), "rmse": float(mean_squared_error(y_true, predicted) ** .5), "r2": float(r2_score(y_true, predicted))}


def _save_eda(df: pd.DataFrame, target: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    y = df[target]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(y, kde=True, ax=axes[0]); axes[0].set_title(f"{target} dağılımı")
    sns.boxplot(x=y, ax=axes[1]); axes[1].set_title(f"{target} boxplot")
    fig.tight_layout(); fig.savefig(output_dir / "target_distribution.png", dpi=160); plt.close(fig)
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(10, 8)); sns.heatmap(numeric.corr(), cmap="vlag", center=0, ax=ax)
        fig.tight_layout(); fig.savefig(output_dir / "numeric_correlation.png", dpi=160); plt.close(fig)


def train_models(df: pd.DataFrame, target: str, excluded: list[str], reports_dir: Path, models_dir: Path, time_column: str | None = None, log_target: bool = False) -> RunResult:
    """Train CV-selected positive regressor and classifier; touch test only at the end."""
    if time_column is not None:
        if time_column not in df.columns:
            raise ValueError(f"Zaman kolonu bulunamadı: {time_column}")
        parsed_time = pd.to_datetime(df[time_column], errors="coerce", utc=True, dayfirst=True, format="mixed")
        if parsed_time.isna().any():
            raise ValueError("Kronolojik bölme için zaman kolonunda geçersiz/eksik değer bulunmamalı.")
        df = df.assign(__split_time=parsed_time).sort_values("__split_time").drop(columns="__split_time")
    engineered = feature_engineering(df, target)
    excluded = sorted(set(excluded + [target]))
    X = engineered.drop(columns=[c for c in excluded if c in engineered], errors="ignore")
    y = pd.to_numeric(engineered[target])
    if X.shape[1] == 0:
        raise ValueError("Kullanılabilir feature kalmadı.")
    if time_column is None:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=RANDOM_STATE)
    else:
        split_at = int(len(X) * .8)
        X_train, X_test, y_train, y_test = X.iloc[:split_at], X.iloc[split_at:], y.iloc[:split_at], y.iloc[split_at:]
    purchase_train, purchase_test = (y_train > 0).astype(int), (y_test > 0).astype(int)
    classifier: Pipeline | None = None
    best_classifier = "not_applicable"
    threshold = 0.5
    final_strategy = "direct_regression"
    classifier_metrics: dict[str, float] = {}
    if purchase_train.nunique() == 2 and purchase_train.value_counts().min() >= 2:
        classifier_candidates = {
            "logistic_regression": Pipeline([("preprocessor", make_preprocessor(X_train)), ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
            "random_forest": Pipeline([("preprocessor", make_preprocessor(X_train)), ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1))]),
        }
        # Out-of-fold probabilities are retained for business-metric threshold tuning below.
        class_cv = StratifiedKFold(n_splits=min(5, int(purchase_train.value_counts().min())), shuffle=True, random_state=RANDOM_STATE)
        candidate_scores = {
            name: average_precision_score(purchase_train, cross_val_predict(candidate, X_train, purchase_train, cv=class_cv, method="predict_proba", n_jobs=-1)[:, 1])
            for name, candidate in classifier_candidates.items()
        }
        best_classifier = max(candidate_scores, key=candidate_scores.get)
        classifier = classifier_candidates[best_classifier]
        oof_probability = cross_val_predict(classifier, X_train, purchase_train, cv=class_cv, method="predict_proba")[:, 1]
    positive_mask = y_train > 0
    if positive_mask.sum() < 10:
        raise ValueError("Pozitif eğitim örneği 10'dan az; two-stage regresyon kurulamaz.")
    cv = (TimeSeriesSplit(n_splits=5) if time_column is not None
          else KFold(n_splits=min(5, int(positive_mask.sum())), shuffle=True, random_state=RANDOM_STATE))
    best_name, best_pipe, best_score = "", None, np.inf
    if log_target:
        # log1p suppresses wholesale-scale tails; MAE objective stays robust to outliers.
        base_pipe = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("model", XGBRegressor(
                objective="reg:absoluteerror", n_estimators=500, learning_rate=.04,
                subsample=.8, colsample_bytree=.8, min_child_weight=5,
                reg_lambda=5., random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ])
        transformed = TransformedTargetRegressor(regressor=base_pipe, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
        estimator = GridSearchCV(
            transformed,
            {"regressor__model__max_depth": [3, 5], "regressor__model__reg_alpha": [0., .2]},
            scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1,
        )
        estimator.fit(X_train.loc[positive_mask], y_train.loc[positive_mask])
        best_name, best_pipe, best_score = "xgboost_log1p_l1", estimator, -estimator.best_score_
    else:
        candidates = {
            "linear": LinearRegression(), "ridge": Ridge(), "lasso": Lasso(max_iter=5000),
            "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
        }
        for name, model in candidates.items():
            pipe = Pipeline([("preprocessor", make_preprocessor(X_train)), ("model", model)])
            params = {"model__alpha": [0.01, .1, 1., 10., 100.]} if name in {"ridge", "lasso"} else {}
            estimator = GridSearchCV(pipe, params, scoring="neg_mean_absolute_error", cv=cv) if params else pipe
            estimator.fit(X_train.loc[positive_mask], y_train.loc[positive_mask])
            score = -estimator.best_score_ if params else -np.mean(__import__('sklearn').model_selection.cross_val_score(estimator, X_train.loc[positive_mask], y_train.loc[positive_mask], scoring="neg_mean_absolute_error", cv=cv))
            if score < best_score: best_name, best_pipe, best_score = name, estimator, score
    assert best_pipe is not None
    if classifier is not None:
        # Tune the operating threshold against the actual end-to-end objective (MAE),
        # using only out-of-fold training predictions from both stages.
        oof_amount = np.zeros(len(X_train))
        for fit_idx, valid_idx in class_cv.split(X_train, purchase_train):
            fold_positive = y_train.iloc[fit_idx] > 0
            fold_regressor = clone(best_pipe)
            fold_regressor.fit(X_train.iloc[fit_idx].loc[fold_positive], y_train.iloc[fit_idx].loc[fold_positive])
            oof_amount[valid_idx] = np.clip(fold_regressor.predict(X_train.iloc[valid_idx]), 0, None)
        thresholds = np.linspace(.05, .95, 91)
        threshold = float(min(thresholds, key=lambda t: mean_absolute_error(y_train, np.where(oof_probability >= t, oof_amount, 0.))))
        hard_oof = np.where(oof_probability >= threshold, oof_amount, 0.)
        soft_oof = oof_probability * oof_amount
        final_strategy = "probability_weighted" if mean_absolute_error(y_train, soft_oof) < mean_absolute_error(y_train, hard_oof) else "thresholded"
        classifier.fit(X_train, purchase_train)
        probability = classifier.predict_proba(X_test)[:, 1]
        class_pred = (probability >= threshold).astype(int)
        classifier_metrics = {"precision": float(precision_score(purchase_test, class_pred, zero_division=0)), "recall": float(recall_score(purchase_test, class_pred, zero_division=0)), "f1": float(f1_score(purchase_test, class_pred, zero_division=0)), "roc_auc": float(roc_auc_score(purchase_test, probability)) if purchase_test.nunique() == 2 else float("nan"), "pr_auc": float(average_precision_score(purchase_test, probability)) if purchase_test.nunique() == 2 else float("nan")}
    pos_test = y_test > 0
    pos_pred = np.clip(best_pipe.predict(X_test.loc[pos_test]), 0, None)
    positive_metrics = _metrics(y_test.loc[pos_test], pos_pred) if pos_test.any() else {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    amount_pred = np.clip(best_pipe.predict(X_test), 0, None)
    if classifier is None:
        final_pred = amount_pred
    elif final_strategy == "probability_weighted":
        final_pred = probability * amount_pred
    else:
        final_pred = np.where(class_pred == 1, amount_pred, 0.)
    baseline_pred = np.full(len(y_test), y_train.median())
    result = RunResult(target, len(df), X.columns.tolist(), [c for c in excluded if c != target], float((y == 0).mean()), classifier_metrics, positive_metrics, _metrics(y_test, final_pred), _metrics(y_test, baseline_pred), best_classifier, best_name, threshold, final_strategy)
    models_dir.mkdir(parents=True, exist_ok=True); reports_dir.mkdir(parents=True, exist_ok=True)
    if classifier is not None:
        joblib.dump(classifier, models_dir / "classifier.joblib")
    joblib.dump(best_pipe, models_dir / "regressor.joblib")
    joblib.dump({"threshold": threshold, "features": X.columns.tolist(), "target": target, "two_stage": classifier is not None, "final_strategy": final_strategy}, models_dir / "metadata.joblib")
    with (reports_dir / "metrics.json").open("w", encoding="utf-8") as f: json.dump(asdict(result), f, ensure_ascii=False, indent=2)
    fig, ax = plt.subplots(figsize=(6, 5)); sns.scatterplot(x=y_test, y=final_pred, ax=ax, alpha=.65); ax.set(xlabel="Gerçek", ylabel="Tahmin", title="Two-stage: gerçek ve tahmin"); fig.tight_layout(); fig.savefig(reports_dir / "figures" / "actual_vs_predicted.png", dpi=160); plt.close(fig)
    return result


def predict_basket_amount(new_data: pd.DataFrame, models_dir: str | Path = "models") -> np.ndarray:
    """Predict basket amounts from raw, schema-compatible new data."""
    root = Path(models_dir); metadata = joblib.load(root / "metadata.joblib")
    x = feature_engineering(new_data.copy(), metadata["target"]).reindex(columns=metadata["features"])
    regressor = joblib.load(root / "regressor.joblib")
    if not metadata.get("two_stage", True):
        return np.clip(regressor.predict(x), 0, None)
    classifier = joblib.load(root / "classifier.joblib")
    probability = classifier.predict_proba(x)[:, 1]
    amount = np.clip(regressor.predict(x), 0, None)
    if metadata.get("final_strategy") == "probability_weighted":
        return probability * amount
    return np.where(probability >= metadata["threshold"], amount, 0.)
