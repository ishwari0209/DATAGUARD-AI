import os
from pathlib import Path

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
from app.agents.quality_scorer import compute_quality_scores
from app.agents.supervisor_agent import run_analysis_workflow
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


def test_missing_value_agent():
    df = pd.DataFrame(
        {
            "email": ["a@b.com", None, "c@d.com", "d@e.com"],
            "age": [25, 30, np.nan, 40],
            "city": ["NYC", "LA", "   ", "Boston"],
        }
    )
    res = run_missing_value_agent(df)
    assert res["total_missing_cells"] == 3
    assert res["columns_with_missing"] == 3
    assert res["affected_row_count"] == 2
    col_map = {c["column"]: c for c in res["column_stats"]}
    assert col_map["email"]["missing_count"] == 1
    assert col_map["email"]["missing_percentage"] == 25.0
    assert col_map["city"]["missing_count"] == 1


def test_duplicate_agent():
    df = pd.DataFrame(
        {
            "email": ["a@b.com", "b@c.com", "a@b.com", "b@c.com"],
            "name": ["Alice", "Bob", "Alice", "Robert"],
            "score": [10, 20, 10, 30],
        }
    )
    res = run_duplicate_agent(df)
    assert res["exact_duplicate_count"] == 1
    assert res["exact_duplicate_rows"] == [3]
    assert res["partial_duplicate_count"] == 1
    assert len(res["findings"]) == 2


def test_anomaly_agent_isolation_forest():
    ages = [25, 27, 29, 31, 28, 26, 30, 32, 24, 29, 26, 28, 30, 27, 999]
    salaries = [55000, 58000, 60000, 62000, 59000, 56000, 61000, 63000, 54000, 59500, 57000, 58500, 60500, 57500, 60000]
    df = pd.DataFrame({"age": ages, "salary": salaries})
    res = run_anomaly_agent(df)
    assert res["anomaly_count"] >= 1
    flagged_rows = [a["row_number"] for a in res["anomalies"]]
    assert 15 in flagged_rows
    top_item = next(a for a in res["anomalies"] if a["row_number"] == 15)
    assert top_item["column_name"] == "age"
    assert top_item["suspicious_value"] == 999


def test_correction_agent_and_quality_scorer_non_mutating():
    df = pd.DataFrame(
        {
            "email": ["alice@x.com", "bob@x.com", "alice@x.com", None],
            "city": ["New York", "new york ", "New York", "Chicago"],
            "joined_date": ["2024-01-10", "01/15/2024", "2024-01-10", "2024-02-01"],
            "age": [30, 28, 30, -5],
        }
    )
    df_copy = df.copy(deep=True)
    missing = run_missing_value_agent(df)
    dup = run_duplicate_agent(df)
    anom = run_anomaly_agent(df)
    corr = run_data_correction_agent(df, "sample.csv", missing, dup, anom)

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(df, df_copy)

    categories = {s["issue_category"] for s in corr["suggestions"]}
    assert "missing_value" in categories
    assert "duplicate" in categories
    assert "formatting_inconsistency" in categories
    assert "confirmed_rule_violation" in categories

    all_findings = missing["findings"] + dup["findings"] + anom["findings"] + corr["findings"]
    scored = compute_quality_scores(
        df=df,
        missing_report=missing,
        duplicate_report=dup,
        anomaly_report=anom,
        consistency_metrics=corr["consistency_metrics"],
        all_findings=all_findings,
    )
    qs = scored["quality_score"]
    assert 0.0 <= qs["overall_score"] <= 100.0
    assert 0.0 <= qs["completeness_score"] <= 100.0
    assert 0.0 <= qs["uniqueness_score"] <= 100.0
    assert 0.0 <= qs["validity_score"] <= 100.0
    assert 0.0 <= qs["consistency_score"] <= 100.0


def test_langgraph_supervisor_workflow():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8],
            "city": ["London", "london", "London", "Paris", "Paris", "Berlin", "Berlin", None],
            "amount": [100, 105, 102, 98, 101, 99, 103, 50000],
        }
    )
    stages = []
    res = run_analysis_workflow(
        df=df,
        run_id=1,
        dataset_id=1,
        filename="orders.csv",
        file_type="csv",
        progress_callback=lambda stage, _states: stages.append(stage),
    )
    assert "completed" in stages
    assert res["quality_score"]["overall_score"] < 100.0
    assert len(res["findings"]) > 0
    assert len(res["correction_suggestions"]) > 0
    assert res["agent_states"]["supervisor"]["status"] == "completed"


@pytest.fixture()
def phase2_client(tmp_path, monkeypatch):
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

    current_claims = {
        "uid": "firebase-uid-alice",
        "email": "alice@dataguard.ai",
        "name": "Alice Mercer",
    }

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: current_claims

    with TestClient(app) as client:
        yield client, current_claims, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_end_to_end_analysis_approval_and_cleaned_export(phase2_client):
    client, claims, upload_dir, cleaned_dir = phase2_client

    csv_content = (
        "id,email,city,joined_date,age,salary\n"
        "1,a@x.com,New York,2024-01-01,30,60000\n"
        "2,b@x.com,new york ,01/05/2024,28,58000\n"
        "3,c@x.com,Chicago,2024-01-08,32,62000\n"
        "4,d@x.com,Austin,2024-01-12,29,59000\n"
        "5,e@x.com,Boston,2024-01-15,31,61000\n"
        "6,f@x.com,Seattle,2024-01-18,27,57000\n"
        "7,g@x.com,Denver,2024-01-20,33,63000\n"
        "8,a@x.com,New York,2024-01-01,30,60000\n"
        "1,a@x.com,New York,2024-01-01,30,60000\n"
        "9,,Miami,2024-01-25,950,61500\n"
    ).encode("utf-8")

    up_res = client.post(
        "/api/datasets/upload",
        files={"file": ("employees.csv", csv_content, "text/csv")},
    )
    assert up_res.status_code == 201, up_res.text
    dataset_id = up_res.json()["dataset"]["id"]

    # 1. Start multi-agent analysis
    start_res = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start_res.status_code == 202, start_res.text
    run_id = start_res.json()["run"]["id"]

    # 2. Check status (FastAPI TestClient executes BackgroundTasks before returning)
    status_res = client.get(f"/api/analysis/{run_id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["status"] == "completed"
    assert status_res.json()["agent_states"]["supervisor"]["status"] == "completed"

    # 3. Fetch unified results & agent findings
    results_res = client.get(f"/api/analysis/{run_id}/results")
    assert results_res.status_code == 200
    results = results_res.json()
    assert results["quality_score"]["overall_score"] < 100.0
    assert len(results["findings"]) >= 3
    assert len(results["suggestions"]) >= 3

    anom_findings = client.get(
        f"/api/analysis/{run_id}/findings", params={"agent_name": "anomaly"}
    )
    assert anom_findings.status_code == 200

    # 4. Ownership isolation check for another user
    claims["uid"] = "firebase-uid-bob"
    claims["email"] = "bob@dataguard.ai"
    assert client.get(f"/api/analysis/{run_id}/status").status_code == 404
    assert client.get(f"/api/analysis/{run_id}/results").status_code == 404
    assert client.post(f"/api/datasets/{dataset_id}/analyze").status_code == 404

    # Switch back to Alice
    claims["uid"] = "firebase-uid-alice"
    claims["email"] = "alice@dataguard.ai"

    # 5. Approve one suggestion and reject another
    suggestions = results["suggestions"]
    first_id = suggestions[0]["id"]
    second_id = suggestions[1]["id"]

    dec1 = client.post(
        f"/api/suggestions/{first_id}/decision",
        json={"decision": "approved", "notes": "Looks good"},
    )
    assert dec1.status_code == 200
    assert dec1.json()["suggestion"]["status"] == "approved"

    dec2 = client.post(
        f"/api/suggestions/{second_id}/decision",
        json={"decision": "rejected", "notes": "Keep original"},
    )
    assert dec2.status_code == 200
    assert dec2.json()["suggestion"]["status"] == "rejected"

    # Dashboard stats should now reflect real analyzed count, issues, and approved count
    ds_list = client.get("/api/datasets").json()
    assert ds_list["stats"]["datasets_analyzed"] == 1
    assert ds_list["stats"]["issues_detected"] == results["run"]["total_issues"]
    assert ds_list["stats"]["corrections_approved"] == 1

    # 6. Apply approved corrections to a separate cleaned dataset
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    cleaned_info = apply_res.json()["cleaned_export"]
    assert cleaned_info["filename"] == "cleaned_v2_employees.csv"
    assert cleaned_info["applied_corrections_count"] == 1

    # Verify original uploaded file is completely untouched
    stored_uploads = list(upload_dir.glob("*.csv"))
    assert len(stored_uploads) == 1
    assert stored_uploads[0].read_bytes() == csv_content

    # Verify cleaned export is stored separately and downloadable
    stored_cleaned = list(cleaned_dir.glob("*.csv"))
    assert len(stored_cleaned) == 1

    dl_res = client.get(f"/api/analysis/{run_id}/cleaned/download")
    assert dl_res.status_code == 200
    assert "text/csv" in dl_res.headers["content-type"]
