import io
import json
import os
import sys
import types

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
from app.main import app


@pytest.fixture()
def rule_client(tmp_path, monkeypatch):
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

    active_claims = {"uid": "uid-rule-owner", "email": "owner@dataguard.ai", "name": "Rule Owner"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: active_claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir, active_claims

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def _upload_csv(client: TestClient, filename: str, df: pd.DataFrame) -> tuple[int, bytes]:
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    res = client.post(
        "/api/datasets/upload",
        files={"file": (filename, io.BytesIO(raw_bytes), "text/csv")},
    )
    assert res.status_code == 201, res.text
    return res.json()["dataset"]["id"], raw_bytes


def test_dynamic_columns_dropdown_multiple_schemas_and_ownership(rule_client):
    client, _, _, active_claims = rule_client

    # Schema 1: HR
    hr_df = pd.DataFrame(
        {
            "employee_id": ["E001", "E002", "E003"],
            "age": [25, 34, 42],
            "salary": [50000, 62000, 75000],
            "employment_status": ["Active", "Inactive", "Active"],
            "joining_date": ["2024-01-10", "2024-03-15", "2024-05-01"],
        }
    )
    hr_id, _ = _upload_csv(client, "hr_staff.csv", hr_df)

    # Schema 2: E-Commerce
    ecom_df = pd.DataFrame(
        {
            "order_id": ["ORD-10", "ORD-11", "ORD-12"],
            "quantity": [2, 5, 1],
            "unit_price": [19.99, 10.0, 45.0],
            "total_amount": [39.98, 50.0, 45.0],
            "customer_email": ["a@shop.io", "b@shop.io", "c@shop.io"],
        }
    )
    ecom_id, _ = _upload_csv(client, "orders.csv", ecom_df)

    hr_cols_res = client.get(f"/api/datasets/{hr_id}/columns")
    assert hr_cols_res.status_code == 200
    hr_payload = hr_cols_res.json()
    assert [c["name"] for c in hr_payload["columns"]] == [
        "employee_id",
        "age",
        "salary",
        "employment_status",
        "joining_date",
    ]
    age_meta = next(c for c in hr_payload["columns"] if c["name"] == "age")
    assert age_meta["semantic_type"] == "Numerical"
    assert len(age_meta["sample_values"]) >= 1

    ecom_cols_res = client.get(f"/api/datasets/{ecom_id}/columns")
    assert ecom_cols_res.status_code == 200
    assert [c["name"] for c in ecom_cols_res.json()["columns"]] == [
        "order_id",
        "quantity",
        "unit_price",
        "total_amount",
        "customer_email",
    ]

    # User ownership enforcement
    active_claims["uid"] = "uid-other-user"
    active_claims["email"] = "other@dataguard.ai"
    forbidden_cols = client.get(f"/api/datasets/{hr_id}/columns")
    assert forbidden_cols.status_code == 404


def test_deterministic_fallback_rule_suggestions_without_gemini(rule_client):
    client, _, _, _ = rule_client
    df = pd.DataFrame(
        {
            "age": [22, 29, 35, 41, 52],
            "salary": [42000, 51000, 68000, 74000, 89000],
            "email": ["a@co.com", "b@co.com", "c@co.com", "d@co.com", "e@co.com"],
            "department": ["Sales", "Engineering", "Sales", "HR", "Engineering"],
            "quantity": [1, 2, 3, 2, 4],
            "unit_price": [10.0, 20.0, 15.0, 30.0, 5.0],
            "total_amount": [10.0, 40.0, 45.0, 60.0, 20.0],
            "start_date": ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01", "2025-05-01"],
            "end_date": ["2025-01-10", "2025-02-10", "2025-03-10", "2025-04-10", "2025-05-10"],
        }
    )
    ds_id, _ = _upload_csv(client, "company_records.csv", df)

    res = client.post(f"/api/datasets/{ds_id}/rules/suggest")
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["ai_status"] == "not_configured"
    rules = data["rules"]
    assert len(rules) >= 6
    assert all(r["status"] == "pending" for r in rules)
    assert all(r["suggestion_source"] == "Python Heuristics" for r in rules)
    assert data["compiled_validation_rules"] == {
        "ranges": {},
        "domain_rules": {},
        "format_rules": {},
        "reference_lists": {},
        "business_rules": {},
        "cross_column_rules": {},
    }

    # Check specific evidence-based suggestions and absence of fabricated reference lists
    age_rule = next(r for r in rules if r["column_name"] == "age" and r["rule_type"] == "range")
    assert age_rule["rule_definition"]["min"] == 0
    assert age_rule["rule_definition"]["max"] == 120

    email_rule = next(r for r in rules if r["column_name"] == "email" and r["rule_type"] == "format")
    assert email_rule["rule_definition"]["format_kind"] == "email"

    dept_rule = next(r for r in rules if r["column_name"] == "department" and r["rule_type"] == "domain")
    assert "human confirmation" in dept_rule["explanation"].lower()
    assert set(dept_rule["rule_definition"]["allowed_values"]) == {"Engineering", "HR", "Sales"}

    assert any(r["rule_type"] == "cross_column" and r["column_name"] == "end_date" for r in rules)
    assert any(r["rule_type"] == "cross_column" and r["column_name"] == "total_amount" for r in rules)
    assert not any(r["rule_type"] == "reference" for r in rules)


def test_gemini_enabled_suggestions_and_graceful_failure_fallback(rule_client, monkeypatch):
    client, _, _, _ = rule_client
    df = pd.DataFrame(
        {
            "age": [24, 31, 45, 52],
            "salary": [40000, 55000, 72000, 88000],
            "email": ["u1@test.org", "u2@test.org", "u3@test.org", "u4@test.org"],
        }
    )
    ds_id, _ = _upload_csv(client, "gemini_test.csv", df)

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    get_settings.cache_clear()

    class _FakeModels:
        def __init__(self, should_fail=False):
            self.should_fail = should_fail

        def generate_content(self, model, contents):
            if self.should_fail:
                raise RuntimeError("Quota exhausted")
            payload = {
                "refinements": [
                    {
                        "index": 0,
                        "explanation": "AI-reviewed age bounds [0, 120] verified against observed samples [24..52].",
                        "confidence": 0.94,
                    }
                ],
                "additional_rules": [],
            }
            return types.SimpleNamespace(text=json.dumps(payload))

    def _install_fake_genai(should_fail=False):
        class _FakeClient:
            def __init__(self, api_key):
                self.models = _FakeModels(should_fail=should_fail)

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = _FakeClient
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai
        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    # Active Gemini success
    _install_fake_genai(should_fail=False)
    ok_res = client.post(f"/api/datasets/{ds_id}/rules/suggest")
    assert ok_res.status_code == 200, ok_res.text
    ok_data = ok_res.json()
    assert ok_data["ai_status"] == "active"
    age_rule = next(r for r in ok_data["rules"] if r["column_name"] == "age")
    assert age_rule["suggestion_source"] == "AI Suggested (Gemini)"
    assert "AI-reviewed age bounds" in age_rule["explanation"]
    assert age_rule["confidence"] == 0.94

    # Gemini failure fallback on a second dataset
    ds2_id, _ = _upload_csv(client, "gemini_fallback.csv", df)
    _install_fake_genai(should_fail=True)
    fb_res = client.post(f"/api/datasets/{ds2_id}/rules/suggest")
    assert fb_res.status_code == 200, fb_res.text
    fb_data = fb_res.json()
    assert fb_data["ai_status"] == "fallback_on_error"
    assert len(fb_data["rules"]) >= 2
    assert all(r["suggestion_source"] == "Python Heuristics" for r in fb_data["rules"])


def test_human_in_the_loop_edit_preserves_changes_custom_rules_and_rescan_lifecycle(rule_client):
    client, upload_dir, _, _ = rule_client
    df = pd.DataFrame(
        {
            "age": [25, 30, 72, 40],  # 72 passes [0, 120] until edited to [18, 65]
            "salary": [50000, 60000, 65000, 70000],
            "status": ["Active", "Active", "InvalidTag", "Inactive"],
            "department": ["Sales", "Sales", "Eng", "Eng"],
        }
    )
    ds_id, original_bytes = _upload_csv(client, "workforce.csv", df)

    # 1. Generate pending suggestions
    sug_res = client.post(f"/api/datasets/{ds_id}/rules/suggest")
    assert sug_res.status_code == 200
    rules = sug_res.json()["rules"]

    # 2. Start initial analysis BEFORE approving suggestions -> pending rules must NOT execute
    start_res = client.post(f"/api/datasets/{ds_id}/analyze")
    assert start_res.status_code == 202, start_res.text
    run_id = start_res.json()["run"]["id"]

    init_results = client.get(f"/api/analysis/{run_id}/results").json()
    init_invalid_cols = {
        s["target_column"] for s in init_results["suggestions"] if s["issue_category"] == "invalid_value"
    }
    # Age 72 should not be flagged by default unedited rules or pending rules
    assert "age" not in init_invalid_cols
    assert "status" not in init_invalid_cols

    # 3. Edit age range -> [18, 65] and approve it
    age_rule = next(r for r in rules if r["column_name"] == "age" and r["rule_type"] == "range")
    edit_res = client.put(
        f"/api/datasets/{ds_id}/rules/{age_rule['id']}",
        json={
            "status": "approved",
            "rule_definition": {"min": 18, "max": 65, "greater_than_zero": False},
            "explanation": "Company retirement policy upper bound 65.",
        },
    )
    assert edit_res.status_code == 200
    edited_age = edit_res.json()
    assert edited_age["status"] == "approved"
    assert edited_age["is_edited"] is True
    assert edited_age["rule_definition"]["max"] == 65

    # Reject salary rule and edit+approve status domain rule to exclude InvalidTag
    sal_rule = next(r for r in rules if r["column_name"] == "salary" and r["rule_type"] == "range")
    rej_res = client.put(f"/api/datasets/{ds_id}/rules/{sal_rule['id']}", json={"status": "rejected"})
    assert rej_res.status_code == 200
    assert rej_res.json()["status"] == "rejected"

    status_rule = next(r for r in rules if r["column_name"] == "status" and r["rule_type"] == "domain")
    status_edit = client.put(
        f"/api/datasets/{ds_id}/rules/{status_rule['id']}",
        json={
            "status": "approved",
            "rule_definition": {"allowed_values": ["Active", "Inactive"]},
        },
    )
    assert status_edit.status_code == 200

    # 4. Re-running suggest must NOT overwrite edited/approved/rejected rules or create duplicates
    resug_res = client.post(f"/api/datasets/{ds_id}/rules/suggest")
    assert resug_res.status_code == 200
    rules_after = resug_res.json()["rules"]
    age_matches = [r for r in rules_after if r["column_name"] == "age" and r["rule_type"] == "range"]
    assert len(age_matches) == 1
    assert age_matches[0]["is_edited"] is True
    assert age_matches[0]["rule_definition"]["max"] == 65
    assert age_matches[0]["status"] == "approved"
    sal_matches = [r for r in rules_after if r["column_name"] == "salary" and r["rule_type"] == "range"]
    assert len(sal_matches) == 1
    assert sal_matches[0]["status"] == "rejected"

    # 5. Custom rule validation: invalid column -> 400; valid column -> 201; duplicate -> 409
    bad_col_res = client.post(
        f"/api/datasets/{ds_id}/rules",
        json={
            "column_name": "nonexistent_col",
            "rule_type": "range",
            "rule_definition": {"min": 0, "max": 10},
        },
    )
    assert bad_col_res.status_code == 400

    custom_res = client.post(
        f"/api/datasets/{ds_id}/rules",
        json={
            "column_name": "department",
            "rule_type": "reference",
            "rule_name": "Approved Org Departments",
            "rule_definition": {"reference_values": ["Sales", "Engineering"]},
            "explanation": "Confirmed org directory.",
            "status": "approved",
        },
    )
    assert custom_res.status_code == 201
    custom_rule = custom_res.json()
    assert custom_rule["suggestion_source"] == "User Custom"
    assert custom_rule["is_edited"] is True

    dup_res = client.post(
        f"/api/datasets/{ds_id}/rules",
        json={
            "column_name": "department",
            "rule_type": "reference",
            "rule_definition": {"reference_values": ["Sales"]},
        },
    )
    assert dup_res.status_code == 409

    # 6. Rescan with approved rules (empty body merges persisted approved rules!)
    rescan_res = client.post(
        f"/api/analysis/{run_id}/invalid-values/rescan",
        json={"validation_rules": {}},
    )
    assert rescan_res.status_code == 200, rescan_res.text
    rescan_data = rescan_res.json()
    rescan_sugs = rescan_data["suggestions"]

    # age=72 violates edited max 65; status="InvalidTag" violates approved domain; department="Eng" violates reference!
    assert any(s["target_column"] == "age" and s["original_value"] == "72" for s in rescan_sugs)
    assert any(s["target_column"] == "status" and s["original_value"] == "InvalidTag" for s in rescan_sugs)
    assert any(s["target_column"] == "department" and s["original_value"] == "Eng" for s in rescan_sugs)

    # 7. Approve status InvalidTag -> set_missing, apply corrections, verify post-correction validation uses approved rules & original stays immutable
    status_sug = next(s for s in rescan_sugs if s["target_column"] == "status" and s["original_value"] == "InvalidTag")
    act_res = client.post(
        f"/api/analysis/{run_id}/invalid-values/{status_sug['id']}/action",
        json={"action": "set_missing", "notes": "Verified invalid status"},
    )
    assert act_res.status_code == 200

    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    val_report = apply_res.json()["cleaned_export"]["validation_report"]
    # age=72 and department=Eng remain unapproved violations detected by approved rules during post-correction validation
    assert (val_report["issues_remaining_count"] + val_report["newly_discovered_count"]) >= 2

    # 8. Disable a rule and delete custom rule cleanly
    dis_res = client.put(f"/api/datasets/{ds_id}/rules/{edited_age['id']}", json={"status": "disabled"})
    assert dis_res.status_code == 200
    assert dis_res.json()["status"] == "disabled"

    del_res = client.delete(f"/api/datasets/{ds_id}/rules/{custom_rule['id']}")
    assert del_res.status_code == 200

    # Original uploaded file on disk must remain 100% immutable
    stored_files = list(upload_dir.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == original_bytes
