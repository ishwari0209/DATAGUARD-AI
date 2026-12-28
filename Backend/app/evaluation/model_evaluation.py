from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.evaluation.benchmark_manager import build_row_alignment, is_missing_cell


def _infer_task_type(y_series: pd.Series, requested_task: str) -> Tuple[Optional[str], Optional[str]]:
    if requested_task in ("classification", "regression"):
        if requested_task == "regression":
            num_y = pd.to_numeric(y_series, errors="coerce")
            if num_y.isna().any():
                return None, f"Target column contains non-numeric values incompatible with regression."
        return requested_task, None

    num_y = pd.to_numeric(y_series, errors="coerce")
    is_numeric = bool(num_y.notna().all())
    n_unique = int(y_series.nunique(dropna=True))
    n_total = max(1, len(y_series))

    if not is_numeric or pd.api.types.is_bool_dtype(y_series):
        return "classification", None

    # Numeric target: integer-valued with few distinct classes -> classification; otherwise regression
    all_int = bool((num_y % 1 == 0).all())
    if all_int and n_unique <= 15 and (n_unique / n_total) <= 0.35:
        return "classification", None
    return "regression", None


def _split_and_coerce_features(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Infer numeric vs categorical feature columns strictly from X_train_raw (zero test leakage)
    and coerce numeric columns deterministically without peeking at X_test values.
    """
    X_tr = X_train_raw.copy()
    X_te = X_test_raw.copy()
    num_cols: List[str] = []
    cat_cols: List[str] = []

    for col in X_tr.columns:
        col_str = str(col)
        tr_series = X_tr[col]
        non_null = tr_series[~tr_series.apply(is_missing_cell)]
        if len(non_null) == 0:
            cat_cols.append(col_str)
            X_tr[col] = X_tr[col].astype(object).where(~X_tr[col].apply(is_missing_cell), np.nan)
            X_te[col] = X_te[col].astype(object).where(~X_te[col].apply(is_missing_cell), np.nan)
            continue

        coerced_tr = pd.to_numeric(non_null, errors="coerce")
        numeric_ratio = float(coerced_tr.notna().mean())
        if numeric_ratio >= 0.6:
            num_cols.append(col_str)
            X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce")
            X_te[col] = pd.to_numeric(X_te[col], errors="coerce")
        else:
            cat_cols.append(col_str)
            X_tr[col] = X_tr[col].apply(lambda v: None if is_missing_cell(v) else str(v).strip())
            X_te[col] = X_te[col].apply(lambda v: None if is_missing_cell(v) else str(v).strip())

    return X_tr, X_te, num_cols, cat_cols


def _fit_and_score_pipeline(
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    task_type: str,
    class_labels: Optional[List[Any]] = None,
) -> Tuple[Dict[str, float], str, Optional[List[List[int]]]]:
    X_tr, X_te, num_cols, cat_cols = _split_and_coerce_features(X_train_raw, X_test_raw)

    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    if task_type == "classification":
        estimator = RandomForestClassifier(n_estimators=100, random_state=42)
        model_name = "RandomForestClassifier (n_estimators=100, random_state=42)"
    else:
        estimator = RandomForestRegressor(n_estimators=100, random_state=42)
        model_name = "RandomForestRegressor (n_estimators=100, random_state=42)"

    pipe = Pipeline(steps=[("prep", preprocessor), ("model", estimator)])
    pipe.fit(X_tr, y_train)
    preds = pipe.predict(X_te)

    cm_list: Optional[List[List[int]]] = None
    if task_type == "classification":
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
        }
        labels = class_labels if class_labels else sorted(set(y_test.tolist()) | set(preds.tolist()), key=str)
        cm = confusion_matrix(y_test, preds, labels=labels)
        cm_list = [[int(v) for v in row] for row in cm.tolist()]
    else:
        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = math.sqrt(mse)
        r2 = float(r2_score(y_test, preds))
        metrics = {
            "mae": round(mae, 4),
            "mse": round(mse, 4),
            "rmse": round(rmse, 4),
            "r2_score": round(r2, 4),
        }

    return metrics, model_name, cm_list


def evaluate_downstream_ml(
    original_df: Optional[pd.DataFrame],
    cleaned_df: Optional[pd.DataFrame],
    target_column: Optional[str],
    task_type: str = "auto",
    dropped_indices_0based: Optional[Set[int]] = None,
    dataset_type: str = "tabular",
) -> Dict[str, Any]:
    """
    Train and evaluate identical baseline ML pipelines on original vs cleaned datasets
    using identical train/test splits and strict zero-leakage preprocessing.
    Only runs on compatible structured tabular tables with a valid target column.
    """
    dtype_norm = str(dataset_type or "tabular").strip().lower()
    if dtype_norm in {"image", "audio"}:
        return {
            "available": False,
            "reason": (
                f"Downstream tabular ML evaluation is not applicable to raw '{dtype_norm}' datasets "
                "without structured tabular features and a compatible target representation."
            ),
        }
    if dtype_norm in {"text", "conversational", "multimodal"} and (original_df is None or original_df.empty):
        return {
            "available": False,
            "reason": (
                f"Downstream structured ML evaluation requires valid structured feature columns "
                f"and a target column (unavailable for '{dtype_norm}' input)."
            ),
        }
    if not target_column:
        return {
            "available": False,
            "reason": "No target column was selected for downstream ML evaluation.",
        }
    if original_df is None or original_df.empty or cleaned_df is None:
        return {
            "available": False,
            "reason": "No cleaned structured dataset is available to compare against the original dataset.",
            "target_column": target_column,
        }

    orig_work = original_df.reset_index(drop=True)
    clean_work = cleaned_df.reset_index(drop=True)
    orig_work.columns = [str(c) for c in orig_work.columns]
    clean_work.columns = [str(c) for c in clean_work.columns]

    if target_column not in orig_work.columns or target_column not in clean_work.columns:
        return {
            "available": False,
            "reason": f"Target column '{target_column}' was not found in both original and cleaned datasets.",
            "target_column": target_column,
        }

    feature_cols = [
        c for c in orig_work.columns if c != target_column and c in clean_work.columns
    ]
    if not feature_cols:
        return {
            "available": False,
            "reason": "No shared feature columns remain after excluding the target column.",
            "target_column": target_column,
        }

    row_align = build_row_alignment(orig_work, clean_work, dropped_indices_0based)
    valid_pairs: List[Tuple[int, int]] = []
    for o_idx, c_idx in row_align.items():
        if c_idx is None or not (0 <= c_idx < len(clean_work)):
            continue
        if is_missing_cell(orig_work.iloc[o_idx][target_column]) or is_missing_cell(
            clean_work.iloc[c_idx][target_column]
        ):
            continue
        valid_pairs.append((o_idx, c_idx))

    if len(valid_pairs) < 10:
        return {
            "available": False,
            "reason": (
                f"At least 10 aligned non-missing target rows are required for a reliable "
                f"train/test ML comparison (found {len(valid_pairs)})."
            ),
            "target_column": target_column,
        }

    orig_idx_list = [p[0] for p in valid_pairs]
    clean_idx_list = [p[1] for p in valid_pairs]

    y_orig_all = orig_work.iloc[orig_idx_list][target_column]
    y_clean_all = clean_work.iloc[clean_idx_list][target_column]

    resolved_task, task_err = _infer_task_type(y_clean_all, task_type)
    if resolved_task is None:
        return {
            "available": False,
            "reason": task_err or "Target column is incompatible with the requested ML task.",
            "target_column": target_column,
        }

    class_labels: List[str] = []
    shared_label_vals: Optional[List[str]] = None
    if resolved_task == "classification":
        y_orig_vals = y_orig_all.astype(str).str.strip().to_numpy()
        y_clean_vals = y_clean_all.astype(str).str.strip().to_numpy()
        unique_classes, class_counts = np.unique(y_clean_vals, return_counts=True)
        if len(unique_classes) < 2:
            return {
                "available": False,
                "reason": "Classification requires at least 2 distinct target classes.",
                "target_column": target_column,
            }
        class_labels = [str(c) for c in sorted(set(y_orig_vals.tolist()) | set(y_clean_vals.tolist()))]
        shared_label_vals = class_labels
        stratify_arr = y_clean_vals if int(class_counts.min()) >= 2 and len(valid_pairs) >= 15 else None
    else:
        y_orig_num = pd.to_numeric(y_orig_all, errors="coerce")
        y_clean_num = pd.to_numeric(y_clean_all, errors="coerce")
        keep_mask = y_orig_num.notna().to_numpy() & y_clean_num.notna().to_numpy()
        if int(keep_mask.sum()) < 10:
            return {
                "available": False,
                "reason": "Insufficient finite numeric target values for regression evaluation.",
                "target_column": target_column,
            }
        valid_pairs = [p for p, ok in zip(valid_pairs, keep_mask) if ok]
        orig_idx_list = [p[0] for p in valid_pairs]
        clean_idx_list = [p[1] for p in valid_pairs]
        y_orig_vals = pd.to_numeric(orig_work.iloc[orig_idx_list][target_column]).to_numpy(dtype=float)
        y_clean_vals = pd.to_numeric(clean_work.iloc[clean_idx_list][target_column]).to_numpy(dtype=float)
        stratify_arr = None

    positions = np.arange(len(valid_pairs))
    train_pos, test_pos = train_test_split(
        positions,
        test_size=0.2,
        random_state=42,
        stratify=stratify_arr,
    )

    if resolved_task == "classification" and len(np.unique(y_clean_vals[train_pos])) < 2:
        return {
            "available": False,
            "reason": "Training split contains fewer than 2 target classes.",
            "target_column": target_column,
        }

    X_orig_train = orig_work.iloc[[orig_idx_list[i] for i in train_pos]][feature_cols].reset_index(drop=True)
    X_orig_test = orig_work.iloc[[orig_idx_list[i] for i in test_pos]][feature_cols].reset_index(drop=True)
    y_orig_train = y_orig_vals[train_pos]
    y_orig_test = y_orig_vals[test_pos]

    X_clean_train = clean_work.iloc[[clean_idx_list[i] for i in train_pos]][feature_cols].reset_index(drop=True)
    X_clean_test = clean_work.iloc[[clean_idx_list[i] for i in test_pos]][feature_cols].reset_index(drop=True)
    y_clean_train = y_clean_vals[train_pos]
    y_clean_test = y_clean_vals[test_pos]

    before_metrics, model_name, before_cm = _fit_and_score_pipeline(
        X_orig_train, y_orig_train, X_orig_test, y_orig_test, resolved_task, shared_label_vals
    )
    after_metrics, _, after_cm = _fit_and_score_pipeline(
        X_clean_train, y_clean_train, X_clean_test, y_clean_test, resolved_task, shared_label_vals
    )

    lower_is_better = {"mae", "mse", "rmse"}
    comparison: Dict[str, Any] = {}
    for metric_key, before_val in before_metrics.items():
        after_val = after_metrics[metric_key]
        delta = round(after_val - before_val, 4)
        pct_change = (
            round((delta / abs(before_val)) * 100.0, 2)
            if abs(before_val) > 1e-9
            else None
        )
        if metric_key in lower_is_better:
            improved = after_val < before_val
        else:
            improved = after_val > before_val
        comparison[metric_key] = {
            "before": before_val,
            "after": after_val,
            "delta": delta,
            "pct_change": pct_change,
            "improved": improved,
            "higher_is_better": metric_key not in lower_is_better,
        }

    primary_key = "f1_score" if resolved_task == "classification" else "r2_score"
    primary_comp = comparison[primary_key]
    if abs(primary_comp["delta"]) < 1e-6:
        overall_improved: Optional[bool] = None
        summary = f"No change in primary {primary_key} ({primary_comp['before']} -> {primary_comp['after']}) on identical train/test split."
    elif primary_comp["improved"]:
        overall_improved = True
        summary = f"Cleaning improved {primary_key} from {primary_comp['before']} to {primary_comp['after']} (delta {primary_comp['delta']:+.4f})."
    else:
        overall_improved = False
        summary = f"Cleaning decreased {primary_key} from {primary_comp['before']} to {primary_comp['after']} (delta {primary_comp['delta']:+.4f})."

    return {
        "available": True,
        "reason": None,
        "task_type": resolved_task,
        "target_column": target_column,
        "model_name": model_name,
        "train_samples": int(len(train_pos)),
        "test_samples": int(len(test_pos)),
        "features_used": feature_cols,
        "class_labels": class_labels,
        "before_cleaning": before_metrics,
        "after_cleaning": after_metrics,
        "before_confusion_matrix": before_cm,
        "after_confusion_matrix": after_cm,
        "confusion_matrix": after_cm,
        "comparison": comparison,
        "overall_improved": overall_improved,
        "summary": summary,
    }
