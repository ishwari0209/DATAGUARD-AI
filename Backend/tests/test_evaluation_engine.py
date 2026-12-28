import io
import json
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.evaluation.correction_metrics import evaluate_corrections
from app.evaluation.detection_metrics import evaluate_detection
from app.evaluation.model_evaluation import evaluate_downstream_ml
from app.evaluation.preservation_metrics import evaluate_preservation
from app.main import app


@pytest.fixture()
def eval_client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    cleaned_dir = tmp_path / "cleaned"
    eval_dir = tmp_path / "evaluation"
    upload_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CLEANED_DIR", str(cleaned_dir))
    monkeypatch.setenv("EVALUATION_DIR", str(eval_dir))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    claims = {"uid": "uid-eval-alice", "email": "alice@dataguard.ai", "name": "Eval Alice"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, claims, upload_dir, cleaned_dir, eval_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_detection_precision_recall_f1_and_fp_fn():
    """Verify exact TP, FP, FN, Precision, Recall, and F1-score math across agents."""
    annotations = [
        {"error_type": "missing_value", "row_number": 2, "column_name": "age", "expected_value": "30"},
        {"error_type": "missing_value", "row_number": 5, "column_name": "age", "expected_value": "28"},
        {"error_type": "duplicate", "row_number": 11, "duplicate_group_rows": [1, 11], "primary_row": 1},
        {"error_type": "anomaly", "row_number": 9, "column_name": "salary", "expected_value": "50000"},
    ]
    missing_report = {
        "column_stats": [
            {"column": "age", "per_row_proposals": {2: {}, 7: {}}},  # row 2=TP, row 7=FP, row 5=FN
        ],
        "findings": [],
    }
    duplicate_report = {
        "duplicate_groups": [
            {"group_id": "D1", "row_numbers": [1, 11], "redundant_rows": [11]},  # TP
            {"group_id": "D2", "row_numbers": [3, 4], "redundant_rows": [4]},    # FP
        ]
    }
    anomaly_report = {
        "anomalies": [
            {"row_number": 9, "column_name": "salary"},   # TP
        ]
    }

    res = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=anomaly_report,
    )
    assert res["available"] is True

    m_eval = res["agents"]["missing_value"]
    assert (m_eval["tp"], m_eval["fp"], m_eval["fn"]) == (1, 1, 1)
    assert m_eval["precision"] == 0.5
    assert m_eval["recall"] == 0.5
    assert m_eval["f1_score"] == 0.5

    d_eval = res["agents"]["duplicate"]
    assert (d_eval["tp"], d_eval["fp"], d_eval["fn"]) == (1, 1, 0)
    assert d_eval["precision"] == 0.5
    assert d_eval["recall"] == 1.0

    a_eval = res["agents"]["anomaly"]
    assert (a_eval["tp"], a_eval["fp"], a_eval["fn"]) == (1, 0, 0)
    assert a_eval["f1_score"] == 1.0

    # Overall: TP=3, FP=2, FN=1 -> P=0.6, R=0.75, F1=0.6667
    ov = res["overall"]
    assert (ov["tp"], ov["fp"], ov["fn"]) == (3, 2, 1)
    assert ov["precision"] == 0.6
    assert ov["recall"] == 0.75
    assert ov["f1_score"] == 0.6667


def test_correction_accuracy_distinguishes_suggested_applied_incorrect_and_unresolved():
    """Verify Correction Accuracy formula and unevaluated/incorrect/unresolved handling."""
    corrupted_df = pd.DataFrame(
        {
            "age": [25.0, None, 30.0, None],
            "city": ["Pune", "Pune", "pune", "Delhi"],
        }
    )
    cleaned_df = pd.DataFrame(
        {
            "age": [25.0, 28.0, 30.0, None],  # row 2 corrected right (28), row 4 unresolved
            "city": ["Pune", "Pune", "Mumbai", "Delhi"],  # row 3 corrected WRONG (Mumbai != Pune)
        }
    )
    annotations = [
        {"error_type": "missing_value", "row_number": 2, "column_name": "age", "expected_value": "28"},
        {"error_type": "missing_value", "row_number": 4, "column_name": "age", "expected_value": "31"},
        {"error_type": "formatting_inconsistency", "row_number": 3, "column_name": "city", "expected_value": "Pune"},
    ]
    suggestions = [
        {
            "agent_source": "missing_value",
            "action_type": "impute_value",
            "row_number": 2,
            "target_column": "age",
            "original_value": "null",
            "proposed_value": "28",
            "status": "applied",
        },
        {
            "agent_source": "missing_value",
            "action_type": "impute_value",
            "row_number": 4,
            "target_column": "age",
            "original_value": "null",
            "proposed_value": "31",
            "status": "pending",  # Not applied!
        },
        {
            "agent_source": "data_correction",
            "action_type": "standardize_text",
            "row_number": 3,
            "target_column": "city",
            "original_value": "pune",
            "proposed_value": "Mumbai",
            "status": "applied",
        },
    ]

    res = evaluate_corrections(
        has_ground_truth=True,
        annotations=annotations,
        suggestions=suggestions,
        corrupted_df=corrupted_df,
        cleaned_df=cleaned_df,
    )
    assert res["available"] is True
    assert res["total_suggested_corrections"] == 3
    assert res["total_applied_corrections"] == 2
    assert res["total_evaluated_corrections"] == 2
    assert res["correct_corrections"] == 1
    assert res["correction_accuracy"] == 50.0  # 1/2 * 100
    assert res["incorrect_corrections_count"] == 1
    assert res["unresolved_errors_count"] == 2  # row 4 age + row 3 city (wrongly corrected)


def test_preservation_detects_modified_valid_cells_and_unintended_deletions():
    """Verify valid data preservation rate with row-drop alignment, accidental edits, and deletions."""
    original_df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "city": ["Pune", "Mumbai", "Delhi", "Pune"],
            "score": [10, 20, 30, 10],
        }
    )
    # Row 4 is GT duplicate of Row 1 and legitimately dropped; Row 3 was accidentally deleted;
    # Row 2 'Mumbai' was accidentally changed to 'Mumbay'.
    cleaned_df = pd.DataFrame(
        {
            "id": [1, 2],
            "city": ["Pune", "Mumbay"],
            "score": [10, 20],
        }
    )
    annotations = [
        {"error_type": "duplicate", "row_number": 4, "duplicate_group_rows": [1, 4], "primary_row": 1},
    ]
    suggestions = [
        {
            "action_type": "keep_one_remove_duplicates",
            "status": "applied",
            "evidence": {"row_numbers": [1, 4], "primary_row": 1},
        }
    ]

    res = evaluate_preservation(
        original_df=original_df,
        cleaned_df=cleaned_df,
        has_ground_truth=True,
        annotations=annotations,
        suggestions=suggestions,
    )
    assert res["available"] is True
    assert res["total_original_valid_rows"] == 3  # rows 1, 2, 3
    assert res["unintended_deleted_rows_count"] == 1
    assert res["unintended_deleted_rows"] == [3]
    assert res["modified_valid_cells_count"] == 1
    assert res["modified_valid_cells"][0]["column_name"] == "city"
    # 9 total valid cells (3 rows * 3 cols): row 1 all 3 preserved, row 2 has 2/3 preserved, row 3 has 0/3 -> 5/9
    assert res["total_original_valid_cells"] == 9
    assert res["preserved_valid_cells"] == 5
    assert res["preservation_rate"] == 55.56


def test_downstream_ml_classification_and_regression_comparisons():
    """Verify leakage-free ML comparison on identical train/test splits for both classification and regression."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(50, 10, n)
    x2 = rng.normal(20, 5, n)
    # Classification dataset
    y_cls = ((x1 + x2) > 70).astype(int)
    clean_cls_df = pd.DataFrame({"f1": x1, "f2": x2, "target": y_cls})
    dirty_cls_df = clean_cls_df.copy()
    dirty_cls_df.loc[0:10, "f1"] = np.nan

    cls_res = evaluate_downstream_ml(
        original_df=dirty_cls_df,
        cleaned_df=clean_cls_df,
        target_column="target",
        task_type="classification",
    )
    assert cls_res["available"] is True
    assert cls_res["task_type"] == "classification"
    assert {"accuracy", "precision", "recall", "f1_score"} == set(cls_res["before_cleaning"].keys())
    assert {"accuracy", "precision", "recall", "f1_score"} == set(cls_res["after_cleaning"].keys())
    assert cls_res["train_samples"] + cls_res["test_samples"] == n

    # Regression dataset
    y_reg = 2.5 * x1 - 1.5 * x2 + rng.normal(0, 1.0, n)
    clean_reg_df = pd.DataFrame({"f1": x1, "f2": x2, "price": y_reg})
    dirty_reg_df = clean_reg_df.copy()
    dirty_reg_df.loc[0:15, "f1"] = np.nan

    reg_res = evaluate_downstream_ml(
        original_df=dirty_reg_df,
        cleaned_df=clean_reg_df,
        target_column="price",
        task_type="regression",
    )
    assert reg_res["available"] is True
    assert reg_res["task_type"] == "regression"
    assert {"mae", "mse", "rmse", "r2_score"} == set(reg_res["before_cleaning"].keys())
    assert {"mae", "mse", "rmse", "r2_score"} == set(reg_res["after_cleaning"].keys())


def test_missing_ground_truth_and_edge_cases(eval_client):
    """Verify missing ground truth never fabricates detection/correction metrics and edge cases are handled safely."""
    client, _, upload_dir, _, _ = eval_client

    # Upload an ordinary dataset (no clean reference, no annotations)
    raw_csv = (
        "age,city,salary\n"
        "28,Pune,50000\n"
        ",pune,52000\n"
        "30,Pune,51000\n"
        "29,Pune,51500\n"
        "31,Pune,53000\n"
    ).encode("utf-8")
    up = client.post("/api/datasets/upload", files={"file": ("no_gt.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    eval_res = client.post(
        "/api/evaluation/run",
        json={"dataset_id": dataset_id, "auto_apply_mode": "safe_auto", "target_column": "salary"},
    )
    assert eval_res.status_code == 201, eval_res.text
    data = eval_res.json()
    assert data["has_ground_truth"] is False
    assert data["detection_metrics"]["available"] is False
    assert data["correction_metrics"]["available"] is False
    assert data["efficiency_metrics"]["available"] is True
    assert data["efficiency_metrics"]["total_processing_time_ms"] > 0
    # Fewer than 10 rows -> ML evaluation honestly unavailable
    assert data["model_performance_metrics"]["available"] is False
    assert len(data["limitations"]) >= 2

    # Empty DataFrame edge cases
    empty_df = pd.DataFrame()
    pres_empty = evaluate_preservation(empty_df, empty_df, False, [], [])
    assert pres_empty["available"] is False
    ml_missing_target = evaluate_downstream_ml(pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": [1, 2]}), "missing_col")
    assert ml_missing_target["available"] is False


def test_end_to_end_benchmark_upload_evaluation_endpoints_and_report(eval_client):
    """
    Full API integration test:
    - Upload clean + corrupted benchmark dataset (with missing values, duplicates, anomalies, formatting)
    - Run 5-parameter evaluation with ML target
    - Verify all evaluation sub-endpoints, reports, size comparison history, and original immutability
    """
    client, claims, _, _, eval_dir = eval_client

    rng = np.random.default_rng(7)
    n = 30
    ages = [25 + (i % 10) for i in range(n)]
    salaries = [45000 + (i % 10) * 1500 for i in range(n)]
    labels = [1 if s >= 51000 else 0 for s in salaries]

    clean_df = pd.DataFrame(
        {
            "emp_id": [100 + i for i in range(n)],
            "age": ages,
            "city": ["Pune" if i % 2 == 0 else "Mumbai" for i in range(n)],
            "salary": salaries,
            "joined_date": [f"2025-01-{(i % 28) + 1:02d}" for i in range(n)],
            "high_earner": labels,
        }
    )

    corr_df = clean_df.copy()
    corr_df.loc[2, "age"] = np.nan
    corr_df.loc[5, "age"] = np.nan
    corr_df.loc[8, "city"] = "pune"
    corr_df.loc[12, "salary"] = 950000  # injected anomaly
    # Append 1 exact duplicate of row 0
    corr_df = pd.concat([corr_df, corr_df.iloc[[0]]], ignore_index=True)

    clean_bytes = clean_df.to_csv(index=False).encode("utf-8")
    corr_bytes = corr_df.to_csv(index=False).encode("utf-8")

    bench_res = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("hr_corrupted.csv", io.BytesIO(corr_bytes), "text/csv"),
            "clean_file": ("hr_clean.csv", io.BytesIO(clean_bytes), "text/csv"),
        },
        data={"name": "HR Benchmark", "description": "Missing, duplicate, format, anomaly"},
    )
    assert bench_res.status_code == 201, bench_res.text
    bench_payload = bench_res.json()
    bench_id = bench_payload["benchmark"]["id"]
    assert bench_payload["benchmark"]["has_ground_truth"] is True
    assert bench_payload["annotations_count"] >= 5

    run_res = client.post(
        "/api/evaluation/run",
        json={
            "benchmark_id": bench_id,
            "auto_apply_mode": "safe_auto",
            "target_column": "high_earner",
            "task_type": "classification",
        },
    )
    assert run_res.status_code == 201, run_res.text
    eval_data = run_res.json()
    eval_id = eval_data["id"]

    assert eval_data["has_ground_truth"] is True
    assert eval_data["detection_metrics"]["available"] is True
    assert eval_data["detection_metrics"]["overall"]["tp"] >= 4
    assert eval_data["correction_metrics"]["available"] is True
    assert eval_data["correction_metrics"]["total_applied_corrections"] >= 2
    assert eval_data["preservation_metrics"]["available"] is True
    assert eval_data["preservation_metrics"]["preservation_rate"] >= 95.0
    assert eval_data["efficiency_metrics"]["available"] is True
    assert len(eval_data["efficiency_metrics"]["agent_timings"]) >= 6
    assert eval_data["model_performance_metrics"]["available"] is True
    assert eval_data["model_performance_metrics"]["task_type"] == "classification"

    # Sub-endpoints
    assert client.get(f"/api/evaluation/{eval_id}").status_code == 200
    assert client.get(f"/api/evaluation/{eval_id}/detection").json()["available"] is True
    assert client.get(f"/api/evaluation/{eval_id}/corrections").json()["available"] is True
    assert client.get(f"/api/evaluation/{eval_id}/preservation").json()["available"] is True
    assert client.get(f"/api/evaluation/{eval_id}/efficiency").json()["available"] is True
    assert client.get(f"/api/evaluation/{eval_id}/model-performance").json()["available"] is True

    # Download reports (Markdown & JSON)
    md_rep = client.get(f"/api/evaluation/{eval_id}/report", params={"format": "markdown"})
    assert md_rep.status_code == 200
    assert "DataGuard AI Evaluation Report" in md_rep.text
    assert "Error Detection Evaluation" in md_rep.text

    json_rep = client.get(f"/api/evaluation/{eval_id}/report", params={"format": "json"})
    assert json_rep.status_code == 200
    assert json.loads(json_rep.text)["id"] == eval_id

    # Ownership isolation: another user cannot access Alice's evaluation
    claims["uid"] = "uid-eval-bob"
    claims["email"] = "bob@dataguard.ai"
    assert client.get(f"/api/evaluation/{eval_id}").status_code == 404
    assert client.get("/api/evaluation/history").json() == []

    # Stored benchmark files remain immutable
    corrupted_stored = [p for p in eval_dir.glob("corrupted_*.csv")]
    clean_stored = [p for p in eval_dir.glob("clean_*.csv")]
    assert len(corrupted_stored) == 1 and corrupted_stored[0].read_bytes() == corr_bytes
    assert len(clean_stored) == 1 and clean_stored[0].read_bytes() == clean_bytes
