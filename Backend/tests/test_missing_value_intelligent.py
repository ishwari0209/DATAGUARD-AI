import io
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.agents.column_classifier import classify_all_columns
from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def mv_client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    cleaned_dir = tmp_path / "cleaned"
    upload_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CLEANED_DIR", str(cleaned_dir))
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

    claims = {"uid": "uid-mv-test", "email": "mv@dataguard.ai", "name": "MV Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_semantic_classification_all_seven_types_and_id_not_numerical():
    df = pd.DataFrame(
        {
            "customer_id": [1001, 1002, 1003, np.nan, 1005],
            "salary": [45000, 50000, 55000, 60000, np.nan],
            "city": ["Pune", "Mumbai", "Pune", "Delhi", None],
            "signup_date": ["2025-01-01", "2025-01-03", None, "2025-01-10", "2025-01-15"],
            "email": ["a@example.com", "b@example.com", None, "d@example.com", "e@example.com"],
            "is_active": ["True", "True", "False", "True", None],
            "customer_notes": [
                "Prefers morning delivery with invoice attached.",
                "Requested priority support escalation last quarter.",
                None,
                "Updated shipping address on customer portal.",
                "Satisfied with onboarding workflow and speed.",
            ],
        }
    )

    cls = classify_all_columns(df)
    assert cls["customer_id"]["semantic_type"] == "Identifier (ID)"
    assert cls["salary"]["semantic_type"] == "Numerical"
    assert cls["city"]["semantic_type"] == "Categorical"
    assert cls["signup_date"]["semantic_type"] == "Date / DateTime"
    assert cls["email"]["semantic_type"] == "Email / Phone"
    assert cls["is_active"]["semantic_type"] == "Boolean"
    assert cls["customer_notes"]["semantic_type"] == "Free-text"

    mv = run_missing_value_agent(df)
    stats_map = {c["column"]: c for c in mv["column_stats"]}

    # Identifier never uses mean/median/mode
    assert stats_map["customer_id"]["recommended_method"] == "preserve_missing"
    assert stats_map["customer_id"]["proposed_value"] == "[Preserve Missing]"

    # Unrecoverable contact email is preserved (not fabricated)
    assert stats_map["email"]["recommended_method"] == "preserve_missing"

    # Symmetric salary selects mean
    assert stats_map["salary"]["recommended_method"] == "mean"
    assert stats_map["salary"]["proposed_value"] == "52500"

    # Chronological date with non-decreasing timestamps selects ffill -> 2025-01-03
    assert stats_map["signup_date"]["recommended_method"] == "ffill"
    assert stats_map["signup_date"]["per_row_proposals"][3]["proposed_value"] == "2025-01-03"

    # Dominant boolean selects mode ('True')
    assert stats_map["is_active"]["recommended_method"] == "mode"
    assert stats_map["is_active"]["proposed_value"] == "True"

    # Optional descriptive free-text selects 'Not Provided'
    assert stats_map["customer_notes"]["recommended_method"] == "not_provided"
    assert stats_map["customer_notes"]["proposed_value"] == "Not Provided"


def test_numerical_mean_vs_median_outliers_and_mixed_type():
    df = pd.DataFrame(
        {
            "symmetric_score": [10, 20, 30, 40, 50, 30, np.nan],
            "skewed_amount": [10, 12, 11, 13, 12, 950, np.nan],
            "mixed_age": [20, "30", "invalid", 40, None, 30, 30],
        }
    )
    mv = run_missing_value_agent(df)
    stats_map = {c["column"]: c for c in mv["column_stats"]}

    assert stats_map["symmetric_score"]["semantic_type"] == "Numerical"
    assert stats_map["symmetric_score"]["recommended_method"] == "mean"
    assert stats_map["symmetric_score"]["proposed_value"] == "30"

    assert stats_map["skewed_amount"]["semantic_type"] == "Numerical"
    assert stats_map["skewed_amount"]["recommended_method"] == "median"
    assert stats_map["skewed_amount"]["proposed_value"] == "12"

    assert stats_map["mixed_age"]["semantic_type"] == "Numerical"
    assert stats_map["mixed_age"]["is_mixed_type"] is True
    # Valid numbers in mixed_age are [20, 30, 40, 30] -> mean=30, median=30
    assert stats_map["mixed_age"]["proposed_value"] == "30"


def test_group_wise_numerical_and_categorical_imputation():
    df = pd.DataFrame(
        {
            "department": [
                "Engineering",
                "Engineering",
                "Engineering",
                "Engineering",
                "Support",
                "Support",
                "Support",
                "Support",
            ],
            "base_pay": [120000, 125000, 130000, np.nan, 45000, 47000, 49000, np.nan],
            "office": ["SF", "SF", "SF", None, "Austin", "Austin", "Austin", None],
        }
    )
    mv = run_missing_value_agent(df)
    stats_map = {c["column"]: c for c in mv["column_stats"]}

    assert stats_map["base_pay"]["recommended_method"] in ("group_mean", "group_median")
    assert stats_map["base_pay"]["per_row_proposals"][4]["proposed_value"] == "125000"
    assert stats_map["base_pay"]["per_row_proposals"][8]["proposed_value"] == "47000"

    assert stats_map["office"]["recommended_method"] == "group_mode"
    assert stats_map["office"]["per_row_proposals"][4]["proposed_value"] == "SF"
    assert stats_map["office"]["per_row_proposals"][8]["proposed_value"] == "Austin"


def test_all_missing_unordered_dates_balanced_boolean_and_source_recovery():
    df = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", "C2", "C2", "C3"],
            "phone": ["+1-555-0100", None, "+1-555-0200", "+1-555-0200", None],
            "order_date": ["2025-05-10", "2024-01-01", None, "2025-03-02", "2023-11-11"],
            "all_null_col": [np.nan, np.nan, np.nan, np.nan, np.nan],
            "verified_flag": [True, False, True, False, np.nan],
        }
    )
    mv = run_missing_value_agent(df)
    stats_map = {c["column"]: c for c in mv["column_stats"]}

    # Row 2 can be deterministically recovered from C1; Row 5 (C3) cannot
    assert stats_map["phone"]["recommended_method"] == "source_recovery"
    assert stats_map["phone"]["per_row_proposals"][2]["proposed_value"] == "+1-555-0100"
    assert stats_map["phone"]["per_row_proposals"][5]["action_type"] == "preserve_missing"

    # Unordered dates must NEVER invent dates
    assert stats_map["order_date"]["recommended_method"] == "preserve_missing"

    # 100% missing column must NEVER invent replacement values
    assert stats_map["all_null_col"]["missing_percentage"] == 100.0
    assert stats_map["all_null_col"]["recommended_method"] == "preserve_missing"
    assert stats_map["all_null_col"]["proposed_value"] == "[Preserve Missing]"

    # 50/50 split boolean must preserve missing
    assert stats_map["verified_flag"]["recommended_method"] == "preserve_missing"

    corr = run_data_correction_agent(df, "edge_cases.csv", mv, {"exact_duplicate_rows": []}, {"anomalies": []})
    for sugg in corr["suggestions"]:
        assert sugg["evidence"]["semantic_type"] is not None
        assert sugg["evidence"]["method_key"] is not None


def test_change_method_api_and_preserve_missing_apply_flow(mv_client):
    client, upload_dir, cleaned_dir = mv_client
    csv_text = (
        "customer_id,age,region,notes\n"
        "101,20,North,Fast buyer\n"
        "102,30,North,Repeat order\n"
        "103,40,North,Standard\n"
        "104,200,North,Wholesale bulk\n"
        "105,,North,\n"
        ",25,South,New account\n"
    )
    upload_res = client.post(
        "/api/datasets/upload",
        files={"file": ("customers.csv", io.BytesIO(csv_text.encode("utf-8")), "text/csv")},
    )
    assert upload_res.status_code == 201
    dataset_id = upload_res.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    start_res = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start_res.status_code == 202
    run_id = start_res.json()["run"]["id"]

    results_res = client.get(f"/api/analysis/{run_id}/results")
    assert results_res.status_code == 200
    suggestions = results_res.json()["suggestions"]

    age_suggs = [s for s in suggestions if s["issue_category"] == "missing_value" and s["target_column"] == "age"]
    assert len(age_suggs) == 1
    # Because 200 is an outlier in age, default method is median (30)
    assert age_suggs[0]["evidence"]["method_key"] == "median"
    assert age_suggs[0]["proposed_value"] == "30"
    assert age_suggs[0]["evidence"]["semantic_type"] == "Numerical"

    id_suggs = [s for s in suggestions if s["issue_category"] == "missing_value" and s["target_column"] == "customer_id"]
    assert len(id_suggs) == 1
    assert id_suggs[0]["action_type"] == "preserve_missing"
    assert id_suggs[0]["evidence"]["semantic_type"] == "Identifier (ID)"

    # Invalid method change for Identifier (ID) must be rejected cleanly
    bad_switch = client.post(
        f"/api/analysis/{run_id}/missing-values/change-method",
        json={"column_name": "customer_id", "method_key": "mean"},
    )
    assert bad_switch.status_code == 400

    # Valid method change for age: switch from median to mean
    switch_res = client.post(
        f"/api/analysis/{run_id}/missing-values/change-method",
        json={"column_name": "age", "method_key": "mean"},
    )
    assert switch_res.status_code == 200
    body = switch_res.json()
    assert body["method_key"] == "mean"
    assert body["strategy"] == "Mean imputation"
    assert body["suggestions"][0]["proposed_value"] == "63"  # mean([20,30,40,200,25]) = 63.0

    # Approve age (mean=63), notes (Not Provided), and customer_id (preserve_missing)
    for s in suggestions:
        if s["issue_category"] == "missing_value":
            dec = client.post(f"/api/suggestions/{s['id']}/decision", json={"decision": "approved"})
            assert dec.status_code == 200

    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200

    # Verify cleaned export has age=63, notes="Not Provided", and customer_id row 6 stays NaN
    cleaned_path = next(cleaned_dir.glob("*.csv"))
    df_clean = pd.read_csv(cleaned_path)
    assert float(df_clean.loc[4, "age"]) == 63.0
    assert df_clean.loc[4, "notes"] == "Not Provided"
    assert pd.isna(df_clean.loc[5, "customer_id"])

    # Verify original file remains strictly immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes
