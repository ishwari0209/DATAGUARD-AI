"""Regression tests for Tabular ground-truth matching, TP/FP/FN, Correction Accuracy, and Preservation."""

from __future__ import annotations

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
from app.evaluation.preservation_metrics import evaluate_preservation
from app.main import app


@pytest.fixture()
def gt_reg_client(tmp_path, monkeypatch):
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_name, str(d))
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

    claims = {"uid": "uid-gt-reg", "email": "gtreg@dataguard.ai", "name": "GT Reg"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_detection_never_drops_invalid_formatting_or_record_id_annotations():
    """
    Reproduce the 5-annotation tabular scenario (missing_value, duplicate, invalid_value,
    formatting_inconsistency, plus 1 missed annotation using record_id & field_name casing).
    Verify TP + FN == 5, FN accounts for unmatched GT, and zero denominators are safe.
    """
    df = pd.DataFrame(
        {
            "record_id": ["101", "102", "103", "104", "105", "101"],
            "Age": [28, 30, None, 34, 40, 28],
            "City": ["Pune", "Pune", "Pune", "pune", "Pune", "Pune"],
            "Salary": [50000, 52000, 51000, -5000, 55000, 50000],
        }
    )
    annotations = [
        # Using record_id + lowercase field_name (no row_number)
        {"error_type": "missing_value", "record_id": 103, "field_name": "age", "expected_value": "32"},
        # Duplicate specified only via record_id
        {"error_type": "duplicate", "record_id": "101"},
        # Invalid value (previously completely ignored in evaluate_detection)
        {"error_type": "invalid_value", "row_number": 4, "column_name": "Salary", "expected_value": "54000"},
        # Formatting inconsistency with uppercase field_name mismatch
        {"error_type": "formatting_inconsistency", "row_number": 4, "field_name": "city", "expected_value": "Pune"},
        # Unmatched anomaly -> MUST count as FN=1 (never FN=0!)
        {"error_type": "anomaly", "row_number": 5, "column_name": "salary", "expected_value": "55000"},
    ]
    missing_report = {"column_stats": [{"column": "Age", "per_row_proposals": {3: {}}}], "findings": []}
    duplicate_report = {"duplicate_groups": [{"group_id": "EXACT-001", "row_numbers": [1, 6], "redundant_rows": [6]}]}
    anomaly_report = {"anomalies": []}
    invalid_report = {"invalid_findings": [{"row_number": 4, "column_name": "Salary", "validation_category": "business_rule"}]}
    fmt_suggestions = [{"issue_category": "formatting_inconsistency", "action_type": "standardize_text", "row_number": 4, "target_column": "City"}]

    res = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report=missing_report,
        duplicate_report=duplicate_report,
        anomaly_report=anomaly_report,
        invalid_report=invalid_report,
        formatting_suggestions=fmt_suggestions,
        corrupted_df=df,
    )
    assert res["available"] is True
    ov = res["overall"]
    assert ov["ground_truth_count"] == 5
    assert ov["tp"] == 4
    assert ov["fp"] == 0
    assert ov["fn"] == 1
    assert ov["tp"] + ov["fn"] == 5
    assert ov["precision"] == 1.0
    assert ov["recall"] == 0.8
    assert ov["f1_score"] == round(2 * 1.0 * 0.8 / (1.0 + 0.8), 4)

    # Zero-denominator check when TP=0, FP=3, FN=5
    zero_tp = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report={"column_stats": [{"column": "Age", "per_row_proposals": {1: {}, 2: {}, 5: {}}}], "findings": []},
        duplicate_report={"duplicate_groups": []},
        anomaly_report={"anomalies": []},
        invalid_report={"invalid_findings": []},
        formatting_suggestions=[],
        corrupted_df=df,
    )
    zov = zero_tp["overall"]
    assert (zov["tp"], zov["fp"], zov["fn"]) == (0, 3, 5)
    assert zov["precision"] == 0.0
    assert zov["recall"] == 0.0
    assert zov["f1_score"] == 0.0


def test_11x6_benchmark_preservation_and_correction_accuracy_reproduction(gt_reg_client: TestClient):
    """
    Reproduce the exact 11-valid-row x 6-column benchmark (+1 duplicate copy = 12 rows total)
    with 5 known injected errors using record_id & field_name, verify:
    - Corrupted cells and duplicate copy are excluded cleanly from valid cells
      (no spurious 8-cell loss -> 58/66 = 87.88% false penalty),
    - Valid cells remain 100% preserved,
    - Applied corrections evaluate accurately against actual AI-cleaned output & clean reference.
    """
    clean_df = pd.DataFrame(
        {
            "record_id": [str(101 + i) for i in range(11)],
            "age": [25, 27, 29, 31, 33, 35, 27, 29, 31, 33, 35],
            "city": ["Pune", "Mumbai", "Pune", "Delhi", "Pune", "Mumbai", "Delhi", "Pune", "Mumbai", "Delhi", "Pune"],
            "department": ["Sales", "Eng", "Sales", "HR", "Eng", "Sales", "HR", "Eng", "Sales", "HR", "Eng"],
            "salary": [50000, 52000, 54000, 56000, 58000, 60000, 52000, 54000, 56000, 58000, 60000],
            "joined_date": [f"2025-01-{10 + i:02d}" for i in range(11)],
        }
    )

    corr_df = clean_df.copy()
    # Inject 4 cell corruptions + 1 duplicate copy (row 12 = exact copy of row 1)
    corr_df.loc[2, "age"] = np.nan              # Error 1: missing_value (record_id="103")
    corr_df.loc[4, "city"] = "pune"               # Error 2: formatting_inconsistency (record_id="105")
    corr_df.loc[6, "salary"] = -4500              # Error 3: invalid_value (record_id="107")
    corr_df.loc[8, "salary"] = 990000             # Error 4: anomaly (record_id="109")
    corr_df = pd.concat([corr_df, corr_df.iloc[[0]]], ignore_index=True)  # Error 5: duplicate of record_id="101"

    # Supply explicit JSON annotations mixing record_id-only & field_name case differences
    explicit_anns = [
        {"error_type": "missing_value", "record_id": "103", "field_name": "Age", "expected_value": "29"},
        {"error_type": "formatting_inconsistency", "record_id": "105", "field_name": "CITY", "expected_value": "Pune"},
        {"error_type": "invalid_value", "record_id": "107", "field_name": "salary", "expected_value": "52000"},
        {"error_type": "anomaly", "record_id": "109", "field_name": "Salary", "expected_value": "56000"},
        {"error_type": "duplicate", "record_id": "101"},
    ]

    b_res = gt_reg_client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Bench11x6", "annotations_json": json.dumps(explicit_anns)},
        files={
            "clean_file": ("clean_11x6.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "corrupted_file": ("corr_11x6.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert b_res.status_code == 201, b_res.text
    bench_id = b_res.json()["benchmark"]["id"]

    r_res = gt_reg_client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "auto_apply_mode": "safe_auto"},
    )
    assert r_res.status_code == 201, r_res.text
    data = r_res.json()

    det = data["detection_metrics"]
    assert det["available"] is True
    assert det["overall"]["ground_truth_count"] == 5
    assert det["overall"]["tp"] + det["overall"]["fn"] == 5
    assert det["overall"]["tp"] >= 4

    corr = data["correction_metrics"]
    assert corr["available"] is True
    assert corr["total_ground_truth_errors"] == 5
    # Applied fixes (formatting "pune"->"Pune" and duplicate removal) must match GT & clean ref,
    # NOT fail as "modified cell had no ground-truth error"!
    assert corr["correct_corrections"] >= 2
    assert corr["correction_accuracy"] > 0.0

    pres = data["preservation_metrics"]
    assert pres["available"] is True
    assert pres["total_original_valid_rows"] == 11
    assert pres["unintended_deleted_rows_count"] == 0
    assert pres["modified_valid_cells_count"] == 0
    assert pres["preservation_rate"] == 100.0


def test_correction_metrics_and_preservation_record_id_unit_checks():
    """Verify correction_metrics resolves record_id, field_name, and clean_ref_df without user-approval confusion."""
    clean_ref = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3"],
            "age": [25, 30, 35],
            "city": ["Pune", "Mumbai", "Delhi"],
        }
    )
    corrupted = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R1"],
            "age": [25, None, 35, 25],
            "city": ["Pune", "Mumbai", "delhi", "Pune"],
        }
    )
    # Cleaned dataset: R2 age set right (30), R3 city wrongly changed to "Goa" (!= "Delhi"), duplicate R1 dropped
    cleaned = pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3"],
            "age": [25, 30, 35],
            "city": ["Pune", "Mumbai", "Goa"],
        }
    )
    annotations = [
        {"error_type": "missing_value", "record_id": "R2", "field_name": "Age"},  # no expected_value; resolved via clean_ref_df!
        {"error_type": "formatting_inconsistency", "record_id": "R3", "field_name": "city", "expected_value": "Delhi"},
        {"error_type": "duplicate", "record_id": "R1"},
    ]
    suggestions = [
        {"agent_source": "missing_value", "action_type": "impute_value", "target_column": "age", "row_number": 2, "proposed_value": "30", "status": "applied"},
        {"agent_source": "data_correction", "action_type": "standardize_text", "target_column": "city", "row_number": 3, "proposed_value": "Goa", "status": "applied"},
        {"agent_source": "duplicate", "action_type": "keep_one_remove_duplicates", "row_number": 4, "evidence": {"row_numbers": [1, 4], "primary_row": 1}, "status": "applied"},
    ]

    corr = evaluate_corrections(
        has_ground_truth=True,
        annotations=annotations,
        suggestions=suggestions,
        corrupted_df=corrupted,
        cleaned_df=cleaned,
        clean_ref_df=clean_ref,
    )
    assert corr["approval_rate_pct"] == 100.0
    assert corr["total_evaluated_corrections"] == 3
    assert corr["correct_corrections"] == 2  # age=30 & duplicate drop right; city="Goa" wrong!
    assert corr["incorrect_corrections_count"] == 1
    assert corr["correction_accuracy"] == round(2 / 3 * 100.0, 2)

    pres = evaluate_preservation(
        original_df=corrupted,
        cleaned_df=cleaned,
        has_ground_truth=True,
        annotations=annotations,
        suggestions=suggestions,
    )
    assert pres["total_original_valid_rows"] == 3
    assert pres["unintended_deleted_rows_count"] == 0
    assert pres["modified_valid_cells_count"] == 0
    assert pres["preservation_rate"] == 100.0
