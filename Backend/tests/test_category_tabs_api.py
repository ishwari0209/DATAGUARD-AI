import io
import os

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
from app.main import app


@pytest.fixture()
def tabs_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-tabs", "email": "tabs@dataguard.ai", "name": "Tab Reviewer"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_category_filters_domain_rules_counts_and_shared_approval_state(tabs_client):
    client, upload_dir, cleaned_dir = tabs_client

    raw_csv = (
        "age,email,phone,city,quantity,joined_date\n"
        "28,a@x.com,9876543210,Pune,10,2025-01-01\n"
        "28,a@x.com,9876543210,Pune,10,2025-01-01\n"  # exact duplicate
        "30,b@x.com,9876543211,pune,12,01/20/2025\n"  # formatting inconsistencies
        "29,not-an-email,9876543212,Pune,15,2025-01-04\n"  # invalid email
        "31,d@x.com,123,Pune,-4,2025-01-05\n"  # invalid phone + negative quantity
        ",f@x.com,9876543214,Pune,14,2025-01-06\n"  # missing age
        "27,g@x.com,9876543215,Pune,11,2025-01-07\n"
        "29,h@x.com,9876543216,Pune,13,2025-01-08\n"
        "30,i@x.com,9876543217,Pune,11,2025-01-09\n"
        "28,j@x.com,9876543218,Pune,12,2025-01-10\n"
        "29,k@x.com,9876543219,Pune,13,2025-01-11\n"
        "145,m@x.com,9876543220,Pune,12,2025-01-12\n"  # statistical anomaly (not > 150)
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("multi.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    results = client.get(f"/api/analysis/{run_id}/results").json()
    all_suggs = results["suggestions"]
    assert len(all_suggs) > 0
    # Unique IDs check — zero duplicate records created
    assert len({s["id"] for s in all_suggs}) == len(all_suggs)

    # Verify category breakdown and filter endpoint parity
    categories = [
        "duplicate",
        "missing_value",
        "confirmed_rule_violation",
        "formatting_inconsistency",
        "statistical_anomaly",
    ]
    cat_sum = 0
    for cat in categories:
        filtered = client.get(f"/api/analysis/{run_id}/suggestions", params={"category": cat}).json()
        expected = [s for s in all_suggs if s["issue_category"] == cat]
        assert len(filtered) == len(expected)
        assert len(filtered) >= 1, f"Expected suggestions in category {cat}"
        cat_sum += len(filtered)
    assert cat_sum == len(all_suggs)

    # Invalid values include malformed email, malformed phone (<7 digits), and negative quantity
    invalid_cols = {s["target_column"] for s in all_suggs if s["issue_category"] == "confirmed_rule_violation"}
    assert {"email", "phone", "quantity"}.issubset(invalid_cols)

    # Anomalies remain strictly manual_review (never auto-replace)
    anomalies = [s for s in all_suggs if s["issue_category"] == "statistical_anomaly"]
    assert all(s["action_type"] == "manual_review" for s in anomalies)

    # Multi-dimension backend filters: severity + column_name + agent_source
    high_qty = client.get(
        f"/api/analysis/{run_id}/suggestions",
        params={"severity": "High", "column_name": "quantity", "agent_source": "data_correction"},
    ).json()
    assert len(high_qty) == 1
    assert high_qty[0]["original_value"] == "-4"

    # Shared approval state across category filter & unified results endpoint
    target_id = high_qty[0]["id"]
    dec = client.post(f"/api/suggestions/{target_id}/decision", json={"decision": "approved"})
    assert dec.status_code == 200

    approved_only = client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "approved"}).json()
    assert [s["id"] for s in approved_only] == [target_id]

    fresh_results = client.get(f"/api/analysis/{run_id}/results").json()
    matching = next(s for s in fresh_results["suggestions"] if s["id"] == target_id)
    assert matching["status"] == "approved"

    # Apply approved correction and confirm applied status + immutable original file
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200
    applied_list = client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "applied"}).json()
    assert [s["id"] for s in applied_list] == [target_id]
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes


def test_clean_dataset_empty_category_states(tabs_client):
    client, _, _ = tabs_client
    clean_csv = (
        "customer_id,email,city,amount,joined_date\n"
        "101,alice@x.com,Pune,500,2025-01-01\n"
        "102,bob@x.com,Mumbai,620,2025-01-02\n"
        "103,carl@x.com,Delhi,580,2025-01-03\n"
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("clean.csv", io.BytesIO(clean_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    results = client.get(f"/api/analysis/{run_id}/results").json()
    assert results["suggestions"] == []

    for cat in ("duplicate", "missing_value", "confirmed_rule_violation", "formatting_inconsistency", "statistical_anomaly"):
        res = client.get(f"/api/analysis/{run_id}/suggestions", params={"category": cat}).json()
        assert res == []
