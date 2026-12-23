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
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def inv_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-inv-test", "email": "inv@dataguard.ai", "name": "Invalid Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_negative_age_salary_type_format_and_dates():
    df = pd.DataFrame(
        {
            "age": [-5, 28, "twenty", 135],
            "salary": [50000, -12000, 62000, 950000],  # 950000 is unusual but valid positive salary!
            "email": ["alice@x.com", "bad-email", "carl@x.com", "dana@x.com"],
            "phone": ["9876543210", "123", "9876543212", "9876543213"],
            "postal_code": ["411001", "ABC", "10001", "94105"],
            "order_date": ["2025-01-01", "not-a-date", "2025-01-03", "2025-01-04"],
        }
    )
    res = run_invalid_value_agent(df, validation_rules={"ranges": {"age": {"min": 0, "max": 120}}})
    findings = res["invalid_findings"]

    # Range: age -5 and 135 (not replaced blindly with mean/median!)
    age_bad = [f for f in findings if f["column_name"] == "age"]
    assert {f["original_value"] for f in age_bad} == {"-5", "twenty", "135"}
    age_neg = next(f for f in age_bad if f["original_value"] == "-5")
    assert age_neg["suggested_strategy"] == "manual_review"
    age_str = next(f for f in age_bad if f["original_value"] == "twenty")
    assert age_str["validation_category"] == "data_type"
    assert age_str["suggested_strategy"] == "set_missing"

    # Business rule: negative salary flagged; unusual valid salary 950000 is NOT invalid!
    sal_bad = [f for f in findings if f["column_name"] == "salary"]
    assert len(sal_bad) == 1
    assert sal_bad[0]["original_value"] == "-12000"

    # Format: email, phone, postal_code
    assert any(f["column_name"] == "email" and f["original_value"] == "bad-email" for f in findings)
    assert any(f["column_name"] == "phone" and f["original_value"] == "123" for f in findings)
    assert any(f["column_name"] == "postal_code" and f["original_value"] == "ABC" for f in findings)

    # Data type: unparseable date
    assert any(f["column_name"] == "order_date" and f["original_value"] == "not-a-date" for f in findings)


def test_domain_cross_column_reference_and_business_rules():
    df = pd.DataFrame(
        {
            "customer_id": ["C001", "C999", "C002"],
            "employment_status": ["Active", "active", "Freelance"],
            "age": [30, 16, 28],
            "start_date": ["2025-05-01", "2025-03-10", "2025-01-01"],
            "end_date": ["2025-04-01", "2025-03-20", "2025-02-01"],
            "quantity": [2, 3, 0],
            "unit_price": [100, 50, 200],
            "total_amount": [200, 999, 0],
            "discount_pct": [10, 60, 5],
        }
    )
    rules = {
        "domain_rules": {"employment_status": ["Active", "Inactive", "On Leave", "Terminated"]},
        "reference_lists": {"customer_id": ["C001", "C002", "C003"]},
        "business_rules": {
            "require_positive_quantity": True,
            "max_discount_pct": 50,
            "min_employment_age": 18,
        },
    }
    inv = run_invalid_value_agent(df, validation_rules=rules)
    by_col_cat = {(f["column_name"], f["validation_category"], f["row_number"]): f for f in inv["invalid_findings"]}

    # Reference failure: C999 missing from customer_id reference
    assert ("customer_id", "reference", 2) in by_col_cat
    # Domain case mismatch & unknown category
    assert by_col_cat[("employment_status", "domain", 2)]["suggested_value"] == "Active"
    assert by_col_cat[("employment_status", "domain", 3)]["suggested_strategy"] == "manual_review"
    # Cross-column date order violation: row 1 end_date < start_date
    assert ("end_date", "cross_column", 1) in by_col_cat
    # Cross-column equation total_amount != quantity * unit_price -> verified calculation 150
    assert by_col_cat[("total_amount", "cross_column", 2)]["suggested_value"] == "150"
    # Cross-column employment age < 18
    assert ("age", "cross_column", 2) in by_col_cat
    # Business rules: discount_pct 60 > max 50, quantity 0 <= 0
    assert ("discount_pct", "business_rule", 2) in by_col_cat
    assert ("quantity", "business_rule", 3) in by_col_cat

    # Data Correction Agent builds explainable CorrectionEvidence for every finding
    corr = run_data_correction_agent(
        df,
        "rules.csv",
        {"column_stats": [], "summary": ""},
        {"exact_duplicate_rows": [], "duplicate_groups": [], "summary": ""},
        {"anomalies": [], "summary": ""},
        invalid_report=inv,
    )
    inv_suggs = [s for s in corr["suggestions"] if s["issue_category"] == "confirmed_rule_violation"]
    assert len(inv_suggs) == len(inv["invalid_findings"])
    for s in inv_suggs:
        assert s["evidence"]["validation_category"] is not None
        assert s["evidence"]["expected_constraint"] is not None


def test_api_rescan_rules_edit_set_missing_reject_and_immutability(inv_client):
    client, upload_dir, cleaned_dir = inv_client
    raw_csv = (
        "age,employment_status,quantity,unit_price,total_amount\n"
        "29,Active,2,100,200\n"
        "35,Contractor,3,50,999\n"
        "135,Active,4,25,100\n"
        "twenty,Active,1,80,80\n"
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("hr.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    # Configure domain + range rules via rescan endpoint
    rescan = client.post(
        f"/api/analysis/{run_id}/invalid-values/rescan",
        json={
            "validation_rules": {
                "ranges": {"age": {"min": 0, "max": 120}},
                "domain_rules": {"employment_status": ["Active", "Inactive", "On Leave"]},
            }
        },
    )
    assert rescan.status_code == 200
    body = rescan.json()
    suggs = body["suggestions"]

    # Expected findings:
    # - employment_status='Contractor' (Row 2)
    # - total_amount=999 (Row 2 -> verified 150)
    # - age=135 (Row 3 -> out of range)
    # - age='twenty' (Row 4 -> data_type -> set_missing)
    s_contractor = next(s for s in suggs if s["target_column"] == "employment_status" and s["row_number"] == 2)
    s_total = next(s for s in suggs if s["target_column"] == "total_amount" and s["row_number"] == 2)
    s_age_range = next(s for s in suggs if s["target_column"] == "age" and s["row_number"] == 3)
    s_age_type = next(s for s in suggs if s["target_column"] == "age" and s["row_number"] == 4)

    # 1. Edit Contractor -> "Active"
    r1 = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_contractor['id']}/action",
        json={"action": "replace_value", "custom_value": "Active"},
    )
    assert r1.status_code == 200
    assert r1.json()["suggestion"]["proposed_value"] == "Active"
    assert r1.json()["suggestion"]["status"] == "approved"

    # 2. Approve verified total_amount=150
    assert client.post(f"/api/suggestions/{s_total['id']}/decision", json={"decision": "approved"}).status_code == 200

    # 3. Reject age=135 (keep original untouched)
    r3 = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_age_range['id']}/action",
        json={"action": "reject", "notes": "Verified centenarian"},
    )
    assert r3.status_code == 200
    assert r3.json()["suggestion"]["status"] == "rejected"

    # 4. Approve set_missing on age='twenty'
    r4 = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_age_type['id']}/action",
        json={"action": "set_missing"},
    )
    assert r4.status_code == 200
    assert r4.json()["suggestion"]["action_type"] == "set_missing"

    # Apply approved corrections to cleaned export
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    v_report = apply_res.json()["cleaned_export"]["validation_report"]
    assert v_report["auto_correction_cycle_triggered"] is False

    cleaned_path = next(cleaned_dir.glob("*.csv"))
    df_clean = pd.read_csv(cleaned_path)
    assert df_clean.loc[1, "employment_status"] == "Active"
    assert float(df_clean.loc[1, "total_amount"]) == 150.0
    assert str(df_clean.loc[2, "age"]).rstrip(".0") == "135"  # Rejected suggestion stayed untouched
    assert pd.isna(df_clean.loc[3, "age"])  # 'twenty' was cleanly set to null/missing

    # Original file remains immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes
