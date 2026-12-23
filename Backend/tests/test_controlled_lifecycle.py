import io
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.agents.data_correction_agent import run_data_correction_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def lifecycle_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-lifecycle", "email": "lc@dataguard.ai", "name": "LC User"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_controlled_correction_lifecycle_no_cascades(lifecycle_client):
    """
    Tests all 9 controlled-lifecycle requirements:
    1. Run initial analysis
    2. Approve all suggestions
    3. Generate cleaned dataset
    4. Validate cleaned dataset
    5. Verify validation does NOT automatically create new correction suggestions
    6. Explicitly re-analyze the cleaned dataset
    7. Verify newly exposed anomalies are reported separately as manual_review only
    8. Verify no endless correction replacement cycle occurs
    9. Verify original uploaded file remains immutable
    """
    client, upload_dir, cleaned_dir = lifecycle_client

    # Dataset crafted with:
    # - Missing value in age (row 10)
    # - Negative purchase_amount (row 9 -> confirmed rule violation)
    # - Formatting inconsistency in city ('pune' vs 'Pune')
    # - Exact duplicate row (row 11)
    # - Legitimate large purchase_amount 2500 masked initially by negative -5000 / missingness,
    #   or extreme 18000 that remains preserved when reviewed
    raw_csv = (
        "age,city,purchase_amount,order_date\n"
        "28,Pune,500,2025-01-01\n"
        "29,Pune,520,2025-01-02\n"
        "30,Pune,510,2025-01-03\n"
        "27,Pune,490,2025-01-04\n"
        "31,Pune,530,2025-01-05\n"
        "29,Pune,505,2025-01-06\n"
        "28,Pune,515,2025-01-07\n"
        "30,pune,500,01/15/2025\n"
        "29,Pune,-5000,2025-01-09\n"
        ",Pune,510,2025-01-10\n"
        "28,Pune,500,2025-01-01\n"
        "32,Pune,2400,2025-01-12\n"
    ).encode("utf-8")

    # 1. Upload & Run Initial Analysis
    up = client.post("/api/datasets/upload", files={"file": ("sales.csv", raw_csv, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    assert res1["run"]["dataset_version"] == "v1 (Original)"
    assert res1["run"]["run_mode"] == "initial_analysis"
    initial_suggs = res1["suggestions"]
    assert len(initial_suggs) >= 4

    # Ensure no statistical anomaly automatically suggests replacing values
    for s in initial_suggs:
        if s["issue_category"] == "statistical_anomaly":
            assert s["action_type"] == "manual_review"

    # 2. Approve all suggestions
    sugg_ids = [s["id"] for s in initial_suggs]
    bulk = client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": sugg_ids, "decision": "approved"},
    )
    assert bulk.status_code == 200
    assert bulk.json()["updated_count"] == len(sugg_ids)

    # 3. Generate cleaned dataset & 4. Validate cleaned dataset
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    cleaned_export = apply_res.json()["cleaned_export"]
    v_report = cleaned_export["validation_report"]

    assert v_report["dataset_version"] == "v2 (Cleaned)"
    assert v_report["corrections_approved"] == len(sugg_ids)
    assert v_report["corrections_applied"] == len(sugg_ids)
    assert v_report["issues_resolved_count"] >= 3
    assert v_report["updated_score"]["completeness_score"] == 100.0
    assert v_report["updated_score"]["uniqueness_score"] == 100.0
    assert v_report["auto_correction_cycle_triggered"] is False

    # 5. Verify validation did NOT automatically create any new AnalysisRun or CorrectionSuggestion
    runs_after_apply = client.get(f"/api/datasets/{dataset_id}/analyses").json()
    assert len(runs_after_apply) == 1
    suggs_after_apply = client.get(f"/api/analysis/{run_id}/suggestions").json()
    assert len(suggs_after_apply) == len(initial_suggs)
    assert all(s["status"] == "applied" for s in suggs_after_apply)

    # 6. Explicitly re-analyze the cleaned dataset
    re_res = client.post(
        f"/api/analysis/{run_id}/reanalyze-cleaned",
        params={"export_id": cleaned_export["id"]},
    )
    assert re_res.status_code == 202, re_res.text
    run2_id = re_res.json()["run"]["id"]
    assert run2_id != run_id

    res2 = client.get(f"/api/analysis/{run2_id}/results").json()
    assert res2["run"]["dataset_version"] == "v2 (Cleaned)"
    assert res2["run"]["run_mode"] == "explicit_reanalysis"
    assert res2["run"]["parent_run_id"] == run_id

    # 7 & 8. Verify no endless replacement cascade occurs:
    # Any suggestions on v2 (Cleaned) must NOT be replace_value/impute_value/standardize_text
    # on already-corrected cells, and any newly exposed statistical anomalies are manual_review only!
    for s2 in res2["suggestions"]:
        assert s2["action_type"] == "manual_review"
        assert s2["issue_category"] == "statistical_anomaly"

    # Verify legitimate extreme 2400 was preserved in cleaned dataset
    dl = client.get(f"/api/analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    cleaned_df = pd.read_csv(io.BytesIO(dl.content))
    assert 2400 in cleaned_df["purchase_amount"].values or 2400.0 in cleaned_df["purchase_amount"].values

    # 9. Verify original uploaded file remains 100% immutable
    uploaded_files = list(upload_dir.glob("*.csv"))
    assert len(uploaded_files) == 1
    assert uploaded_files[0].read_bytes() == raw_csv


def test_previously_imputed_rows_excluded_from_reference_median():
    """Verify previously imputed rows are excluded when computing reference median."""
    df = pd.DataFrame({"age": [10.0, 20.0, 30.0, 99.0, None]})
    missing_report = {
        "column_stats": [
            {
                "column": "age",
                "missing_count": 1,
                "missing_percentage": 20.0,
                "sample_row_numbers": [5],
            }
        ]
    }
    # Pretend row 4 (value 99.0) was previously imputed in an earlier run
    history = [{"row_number": 4, "column": "age", "action_type": "impute_value"}]

    out = run_data_correction_agent(
        df=df,
        filename="hist.csv",
        missing_report=missing_report,
        duplicate_report={"exact_duplicate_rows": []},
        anomaly_report={"anomalies": [], "column_distributions": {}, "analyzed_columns": []},
        corrected_cells_history=history,
    )
    age_sugg = next(s for s in out["suggestions"] if s["target_column"] == "age")
    # Median of [10, 20, 30] excluding imputed row 4 (99.0) is 20! (Including 99 would give 25)
    assert age_sugg["proposed_value"] == "20"
