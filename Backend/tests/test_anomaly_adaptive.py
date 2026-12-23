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

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.data_correction_agent import run_data_correction_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def anom_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-anom-test", "email": "anom@dataguard.ai", "name": "Anomaly Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_symmetric_distribution_selects_standard_z_score_and_profiles_stats():
    # Near-normal symmetric data (n=20) with low skew & low kurtosis -> Standard Z-Score
    vals = [48, 49, 50, 50, 51, 52, 47, 53, 50, 49, 51, 50, 48, 52, 50, 49, 51, 50, 49, 51]
    df = pd.DataFrame({"metric": vals})
    res = run_anomaly_agent(df)

    assert res["model_config"]["multivariate_enabled"] is False
    prof = res["column_profiles"]["metric"]
    for key in (
        "mean", "median", "std", "variance", "skewness", "kurtosis",
        "q1", "q3", "iqr", "mad", "min", "max", "valid_count",
        "missing_percentage", "unique_count",
    ):
        assert key in prof and prof[key] is not None

    assert prof["distribution_type"] == "Approximately Symmetric"
    assert prof["selected_method"] == "Standard Z-Score"
    assert prof["low_statistical_confidence"] is False


def test_right_skewed_left_skewed_and_heavy_tailed_selection():
    # Strongly right-skewed distribution -> Modified Z-Score
    right_vals = [10, 11, 12, 10, 11, 12, 11, 10, 12, 11, 10, 12, 15, 18, 220]
    # Strongly left-skewed distribution -> Modified Z-Score
    left_vals = [100, 99, 98, 100, 99, 98, 99, 100, 98, 99, 100, 98, 95, 90, -120]
    # Heavy-tailed symmetric distribution (kurtosis > 2.0, near-zero skew, n=15)
    heavy_vals = [50] * 9 + [49, 51, 49, 51, 5, 95]

    res = run_anomaly_agent(
        pd.DataFrame({
            "right_col": right_vals,
            "left_col": left_vals,
            "heavy_col": heavy_vals,
        })
    )
    assert res["column_profiles"]["right_col"]["distribution_type"] == "Right-Skewed"
    assert res["column_profiles"]["right_col"]["selected_method"] in ("Modified Z-Score", "IQR")

    assert res["column_profiles"]["left_col"]["distribution_type"] == "Left-Skewed"
    assert res["column_profiles"]["left_col"]["selected_method"] in ("Modified Z-Score", "IQR")

    assert res["column_profiles"]["heavy_col"]["distribution_type"] == "Heavy-Tailed"
    assert res["column_profiles"]["heavy_col"]["selected_method"] in ("Modified Z-Score", "IQR")

    # Flagged extreme 220 and -120 must appear only once per (row, col) with other_methods_flagged
    flagged = {(a["row_number"], a["column_name"]): a for a in res["anomalies"]}
    assert (15, "right_col") in flagged
    assert (15, "left_col") in flagged


def test_multimodal_and_small_sample_selection():
    # Two distinct well-separated clusters (around 10 and around 90)
    bimodal = [9, 10, 11, 10, 9, 10, 11, 10, 89, 90, 91, 90, 89, 90, 91, 90]
    res_bi = run_anomaly_agent(pd.DataFrame({"bimodal_val": bimodal}))
    assert res_bi["column_profiles"]["bimodal_val"]["is_multimodal"] is True
    assert res_bi["column_profiles"]["bimodal_val"]["distribution_type"] == "Multimodal"
    assert res_bi["column_profiles"]["bimodal_val"]["selected_method"] in ("IQR", "Modified Z-Score")

    # Small sample (n=8) -> robust method + low confidence warning
    small_vals = [20, 21, 22, 21, 20, 22, 21, 95]
    res_sm = run_anomaly_agent(pd.DataFrame({"small_metric": small_vals}))
    prof_sm = res_sm["column_profiles"]["small_metric"]
    assert prof_sm["low_statistical_confidence"] is True
    assert prof_sm["selected_method"] in ("Modified Z-Score", "IQR")
    assert any(a["row_number"] == 8 and a["low_statistical_confidence"] is True for a in res_sm["anomalies"])


def test_eligibility_exclusions_constant_id_mixed_missing_and_imputed():
    df = pd.DataFrame(
        {
            "customer_id": [101, 102, 103, 104, 105, 106, 107, 108],
            "email": [f"u{i}@x.com" for i in range(8)],
            "constant_val": [5, 5, 5, 5, 5, 5, 5, 5],
            "sparse_val": [1, 2, 3, np.nan, np.nan, np.nan, np.nan, np.nan],
            "mixed_score": [10, "12", "11", "bad_txt", 13, 10, 12, 500],
        }
    )
    # Mark row 2 in mixed_score as previously imputed so it is excluded from genuine reference data
    history = [{"row_number": 2, "column": "mixed_score", "action_type": "impute_value"}]
    res = run_anomaly_agent(df, corrected_cells_history=history)

    excl_map = {e["column"]: e for e in res["excluded_columns"]}
    assert "customer_id" in excl_map
    assert "Identifier" in excl_map["customer_id"]["semantic_type"]
    assert "email" in excl_map
    assert "constant_val" in excl_map
    assert "sparse_val" in excl_map

    # mixed_score stays eligible, ignoring "bad_txt" and excluding the imputed cell at row 2
    assert res["analyzed_columns"] == ["mixed_score"]
    ms_prof = res["column_profiles"]["mixed_score"]
    assert ms_prof["is_mixed_type"] is True
    assert ms_prof["non_numeric_excluded_count"] == 1
    assert ms_prof["excluded_imputed_count"] == 1
    assert ms_prof["valid_count"] == 6  # 8 rows minus 1 bad_txt minus 1 imputed


def test_multivariate_isolation_forest_and_no_duplicate_suggestions():
    # Two positively correlated features where Row 15 has valid-looking individual values
    # OR strong extremes flagged by multiple detectors must NOT duplicate CorrectionSuggestion rows
    df = pd.DataFrame(
        {
            "hours": [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 95],
            "pay": [200, 240, 280, 320, 360, 400, 440, 480, 520, 560, 600, 640, 680, 720, 1900],
        }
    )
    anom_report = run_anomaly_agent(df)
    assert anom_report["model_config"]["multivariate_enabled"] is True

    # Verify zero duplicate (row_number, column_name) entries in aggregated anomalies
    keys = [(a["row_number"], a["column_name"]) for a in anom_report["anomalies"]]
    assert len(keys) == len(set(keys))

    corr = run_data_correction_agent(
        df,
        "pay.csv",
        {"column_stats": [], "summary": ""},
        {"exact_duplicate_rows": [], "duplicate_groups": [], "summary": ""},
        anom_report,
    )
    anom_suggs = [s for s in corr["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    sugg_keys = [(s["row_number"], s["target_column"]) for s in anom_suggs]
    assert len(sugg_keys) == len(set(sugg_keys))
    assert all(s["action_type"] == "manual_review" for s in anom_suggs)


def test_api_rescan_anomalies_and_safety_preservation(anom_client):
    client, upload_dir, _ = anom_client
    raw_csv = (
        "customer_id,age,spend\n"
        "1,28,500\n"
        "2,29,510\n"
        "3,30,520\n"
        "4,27,490\n"
        "5,31,515\n"
        "6,29,505\n"
        "7,28,495\n"
        "8,30,525\n"
        "9,29,500\n"
        "10,28,510\n"
        "11,30,520\n"
        "12,29,505\n"
        "13,27,495\n"
        "14,31,515\n"
        "15,130,3500\n"
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("anom.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res = client.get(f"/api/analysis/{run_id}/results").json()
    anom_overview = res["summary_report"]["anomaly_overview"]
    assert "customer_id" in [e["column"] for e in anom_overview["excluded_columns"]]
    assert "age" in anom_overview["column_profiles"]
    assert "spend" in anom_overview["column_profiles"]

    # Rescan with stricter thresholds
    rescan = client.post(
        f"/api/analysis/{run_id}/anomalies/rescan",
        json={
            "symmetric_skew_max": 0.4,
            "strong_skew_min": 0.9,
            "z_score_threshold": 2.5,
            "modified_z_threshold": 3.0,
            "iqr_multiplier": 1.2,
        },
    )
    assert rescan.status_code == 200
    body = rescan.json()
    assert body["anomaly_model_config"]["thresholds"]["z_score_threshold"] == 2.5
    assert all(s["action_type"] == "manual_review" for s in body["suggestions"])
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes
