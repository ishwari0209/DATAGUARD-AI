import json
import os
import sys
import types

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
from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


def _run_pipeline_on_df(df: pd.DataFrame, filename: str = "test.csv"):
    missing = run_missing_value_agent(df)
    dup = run_duplicate_agent(df)
    anom = run_anomaly_agent(df)
    return run_data_correction_agent(df, filename, missing, dup, anom)


def test_missing_numeric_median_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    # Symmetric outlier-free data -> Mean imputation; skewed/outlier data -> Median imputation
    df_sym = pd.DataFrame({"age": [20.0, 29.0, 30.0, 40.0, np.nan]})
    out_sym = _run_pipeline_on_df(df_sym)
    sugg_sym = next(s for s in out_sym["suggestions"] if s["target_column"] == "age")

    assert sugg_sym["original_value"] == "null / empty"
    assert sugg_sym["proposed_value"] == "29.75"
    ev_sym = sugg_sym["evidence"]
    assert ev_sym["rule_applied"] == "Numeric Mean Imputation Policy"
    assert ev_sym["reference_values"]["valid_values_count"] == 4
    assert ev_sym["reference_values"]["calculated_mean"] == 29.75
    assert ev_sym["reference_values"]["calculated_median"] == 29.5
    assert "Mean of 4 valid 'age' values = 29.75" in ev_sym["calculation"]
    assert ev_sym["explanation_source"] == "Python Rules"
    assert ev_sym["requires_manual_review"] is True

    # Skewed distribution with extreme outlier -> Median imputation
    df_skew = pd.DataFrame({"age": [15.0, 28.0, 29.0, 30.0, 180.0, np.nan]})
    out_skew = _run_pipeline_on_df(df_skew)
    sugg_skew = next(s for s in out_skew["suggestions"] if s["target_column"] == "age" and s["issue_category"] == "missing_value")
    assert sugg_skew["proposed_value"] == "29"
    assert sugg_skew["evidence"]["rule_applied"] == "Numeric Median Imputation Policy"
    assert sugg_skew["evidence"]["reference_values"]["calculated_median"] == 29.0
    assert "Median of 5 valid 'age' values = 29" in sugg_skew["evidence"]["calculation"]


def test_missing_categorical_mode_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    df = pd.DataFrame({"city": ["Pune", "Pune", "Pune", "Mumbai", None]})
    out = _run_pipeline_on_df(df)
    sugg = next(s for s in out["suggestions"] if s["target_column"] == "city")

    assert sugg["proposed_value"] == "Pune"
    ev = sugg["evidence"]
    assert ev["rule_applied"] == "Categorical Mode Imputation Policy"
    assert ev["reference_values"]["most_frequent_value"] == "Pune"
    assert ev["reference_values"]["mode_frequency"] == 3
    assert "3 time(s)" in ev["calculation"]
    assert ev["explanation_source"] == "Python Rules"


def test_isolation_forest_anomaly_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    ages = [26, 28, 29, 27, 30, 31, 28, 29, 25, 30, 29, 27, 150]
    salaries = [50000, 52000, 54000, 51000, 55000, 56000, 53000, 54000, 49000, 55000, 54000, 51500, 53000]
    df = pd.DataFrame({"age": ages, "salary": salaries})
    out = _run_pipeline_on_df(df)
    sugg = next(
        s for s in out["suggestions"]
        if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "age"
    )

    assert sugg["original_value"] == "150"
    assert sugg["action_type"] == "manual_review"
    ev = sugg["evidence"]
    # Skewed/outlier-heavy age selects robust Modified Z-Score with Isolation Forest corroboration (>= 2 features)
    assert ev["detection_method"] in ("Modified Z-Score", "IQR", "Isolation Forest")
    assert "Isolation Forest" in ev["other_methods_flagged"] or ev["detection_method"] == "Isolation Forest"
    assert ev["requires_manual_review"] is True
    assert ev["reference_values"]["reference_median"] == 29
    assert "anomaly_score" in ev["reference_values"]
    assert "model_config" in ev["reference_values"]
    assert "manual verification" in ev["explanation"].lower()


def test_negative_value_business_rule_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    df = pd.DataFrame({"purchase_amount": [500.0, 882.5, 1200.0, -250.0]})
    out = _run_pipeline_on_df(df)
    sugg = next(
        s for s in out["suggestions"]
        if s["issue_category"] == "confirmed_rule_violation" and s["target_column"] == "purchase_amount"
    )

    assert sugg["original_value"] == "-250"
    assert sugg["proposed_value"] == "882.5"
    ev = sugg["evidence"]
    assert "Non-Negative Business Rule" in ev["rule_applied"]
    assert ev["reference_values"]["valid_non_negative_count"] == 3
    assert ev["reference_values"]["non_negative_median"] == 882.5
    assert ev["requires_manual_review"] is True


def test_date_normalization_and_ambiguous_date_safety(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    # Row 1 unambiguous MM/DD/YYYY; separate column 'ambig_date' has only ambiguous dates
    df = pd.DataFrame(
        {
            "order_date": ["03/15/2025", "2025-03-20"],
            "ambig_date": ["03/04/2025", "05/06/2025"],
        }
    )
    out = _run_pipeline_on_df(df)

    order_suggs = [s for s in out["suggestions"] if s["target_column"] == "order_date"]
    assert len(order_suggs) == 1
    assert order_suggs[0]["original_value"] == "03/15/2025"
    assert order_suggs[0]["proposed_value"] == "2025-03-15"
    assert order_suggs[0]["evidence"]["reference_values"]["target_format"] == "YYYY-MM-DD"

    # Ambiguous dates must NOT generate automated normalization suggestions
    ambig_suggs = [s for s in out["suggestions"] if s["target_column"] == "ambig_date"]
    assert len(ambig_suggs) == 0
    ambig_findings = [f for f in out["findings"] if f["issue_type"] == "ambiguous_date"]
    assert len(ambig_findings) == 1


def test_text_standardization_evidence(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    df = pd.DataFrame({"city": ["Pune", "Pune", "pune", "Mumbai"]})
    out = _run_pipeline_on_df(df)
    sugg = next(
        s for s in out["suggestions"]
        if s["issue_category"] == "formatting_inconsistency" and s["target_column"] == "city"
    )

    assert sugg["original_value"] == "pune"
    assert sugg["proposed_value"] == "Pune"
    ev = sugg["evidence"]
    assert ev["detection_method"] == "Case & Whitespace Normalization"
    assert ev["requires_manual_review"] is False
    assert "Formatting standardization only" in ev["explanation"]


def test_gemini_enabled_structured_validation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    get_settings.cache_clear()

    class FakeResponse:
        text = json.dumps(
            {
                "executive_summary": "Dataset has minor missingness and formatting variance.",
                "explanations": [
                    {
                        "index": 0,
                        "explanation": "Gemini contextual note: median 29.5 is computed from 4 valid records and requires review.",
                    }
                ],
                "potential_improvements": ["Add schema constraint on age"],
                "semantic_inconsistencies": [],
            }
        )

    class FakeModels:
        def generate_content(self, model, contents):
            return FakeResponse()

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeClient
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    df = pd.DataFrame({"age": [20.0, 29.0, 30.0, 40.0, np.nan]})
    out = _run_pipeline_on_df(df)

    assert out["gemini_used"] is True
    assert out["gemini_status"] == "active"
    assert out["suggestions"][0]["explanation_source"] == "Gemini AI"
    assert out["suggestions"][0]["ai_generated"] is True
    assert out["suggestions"][0]["evidence"]["explanation_source"] == "Gemini AI"
    # Python-calculated reference statistics must remain intact
    assert out["suggestions"][0]["evidence"]["reference_values"]["calculated_median"] == 29.5


def test_gemini_failure_graceful_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-failing-key")
    get_settings.cache_clear()

    class FailingModels:
        def generate_content(self, model, contents):
            raise RuntimeError("429 Quota exhausted")

    class FailingClient:
        def __init__(self, api_key):
            self.models = FailingModels()

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FailingClient
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    df = pd.DataFrame({"age": [20.0, 29.0, 30.0, 40.0, np.nan]})
    out = _run_pipeline_on_df(df)

    assert out["gemini_used"] is False
    assert out["gemini_status"] == "fallback_on_error"
    assert out["suggestions"][0]["explanation_source"] == "Python Rules"
    assert out["suggestions"][0]["ai_generated"] is False
    assert out["suggestions"][0]["evidence"]["reference_values"]["calculated_median"] == 29.5


def test_evidence_persistence_api_and_immutability(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-explain", "email": "explain@dataguard.ai", "name": "Eva"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    try:
        with TestClient(app) as client:
            raw_csv = (
                "age,city,purchase_amount,order_date\n"
                "25,Pune,500,03/15/2025\n"
                "29,Pune,882.5,2025-03-16\n"
                "31,pune,-250,2025-03-17\n"
                "28,Mumbai,750,2025-03-18\n"
                "30,Pune,900,2025-03-19\n"
                ",Pune,650,2025-03-20\n"
            ).encode("utf-8")

            up = client.post(
                "/api/datasets/upload",
                files={"file": ("orders.csv", raw_csv, "text/csv")},
            )
            assert up.status_code == 201
            ds_id = up.json()["dataset"]["id"]

            start = client.post(f"/api/datasets/{ds_id}/analyze")
            assert start.status_code == 202
            run_id = start.json()["run"]["id"]

            suggs_res = client.get(f"/api/analysis/{run_id}/suggestions")
            assert suggs_res.status_code == 200
            suggs = suggs_res.json()
            assert len(suggs) >= 3
            for s in suggs:
                assert s["explanation_source"] == "Python Rules"
                assert s["evidence"] is not None
                assert s["evidence"]["detection_method"]
                assert s["evidence"]["rule_applied"]
                assert isinstance(s["evidence"]["reference_values"], dict)

            # Approve first suggestion and verify original upload bytes remain untouched
            s_id = suggs[0]["id"]
            dec = client.post(
                f"/api/suggestions/{s_id}/decision",
                json={"decision": "approved"},
            )
            assert dec.status_code == 200
            assert dec.json()["suggestion"]["status"] == "approved"

            apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
            assert apply_res.status_code == 200

            uploaded_files = list(upload_dir.glob("*.csv"))
            assert len(uploaded_files) == 1
            assert uploaded_files[0].read_bytes() == raw_csv
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        get_settings.cache_clear()
