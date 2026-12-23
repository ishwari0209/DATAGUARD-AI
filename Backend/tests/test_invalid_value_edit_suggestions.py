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
def edit_sug_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-inv-edit", "email": "edit@dataguard.ai", "name": "Edit Advisor Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_edit_suggestions_for_age_dates_email_phone_domain_and_calculated_totals(edit_sug_client, monkeypatch):
    client, upload_dir, cleaned_dir = edit_sug_client

    # Craft rich realistic rows covering every validation category:
    # Row 1: E101 legitimate linked baseline (age=32, joining_date=2024-01-15)
    # Row 2: E101 negative age=-4 (linked record E101 has valid age=32 -> Dataset Evidence!), domain='Working' -> Inferred 'Active'
    # Row 3: E102 negative age=-9 with NO linked record (must NOT suggest mean/median!), invalid email="bad-email" (no link -> no invent), short phone="123"
    # Row 4: E103 whitespace email="jay @example.com" (safe unambiguous trim -> jay@example.com), total_amount=999 vs 3 * 50 = 150
    # Row 5: E104 cross-column date joining_date=2024-04-01 > termination_date=2024-03-01 (no linked date -> no arbitrary +1 yr!)
    # Row 6: E101 duplicate employee with valid joining_date=2024-01-15 so let's also add E105 conflict row below
    df = pd.DataFrame(
        {
            "employee_id": ["E101", "E101", "E102", "E103", "E104"],
            "age": [32, -4, -9, 28, 35],
            "email": ["a@co.com", "a@co.com", "bad-email", "jay @example.com", "e@co.com"],
            "phone": ["9876543210", "9876543210", "123", "9876543213", "9876543214"],
            "employment_status": ["Active", "Working", "Active", "Inactive", "Terminated"],
            "quantity": [1, 2, 1, 3, 2],
            "unit_price": [100, 50, 200, 50, 75],
            "total_amount": [100, 100, 200, 999, 150],
            "joining_date": ["2024-01-15", "2024-01-15", "2024-02-01", "2024-03-01", "2024-04-01"],
            "termination_date": ["", "", "", "", "2024-03-01"],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("hr_orders.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    # Configure approved domain rule on employment_status
    r_dom = client.post(
        f"/api/datasets/{dataset_id}/rules",
        json={
            "column_name": "employment_status",
            "rule_type": "domain",
            "rule_definition": {"allowed_values": ["Active", "Inactive", "On Leave", "Terminated"]},
            "status": "approved",
        },
    )
    assert r_dom.status_code == 201

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    inv_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "confirmed_rule_violation"]

    # 1. Row 2 age=-4 (has linked E101 age=32 -> Dataset Evidence, NOT dataset median!)
    s_age_linked = next(s for s in inv_suggs if s["target_column"] == "age" and s["row_number"] == 2)
    ed_age_linked = client.get(f"/api/analysis/{run_id}/invalid-values/{s_age_linked['id']}/edit-suggestions")
    assert ed_age_linked.status_code == 200
    d_linked = ed_age_linked.json()
    assert d_linked["has_verified_suggestion"] is True
    assert d_linked["suggestions"][0]["proposed_value"] == "32"
    assert d_linked["suggestions"][0]["source_type"] == "Dataset Evidence"
    assert d_linked["suggestions"][0]["trust_tier"] == "evidence_supported"

    # 2. Row 3 age=-9 (NO linked E102 record -> must NOT invent dataset mean/median!)
    s_age_unlinked = next(s for s in inv_suggs if s["target_column"] == "age" and s["row_number"] == 3)
    ed_age_unlinked = client.get(f"/api/analysis/{run_id}/invalid-values/{s_age_unlinked['id']}/edit-suggestions").json()
    assert ed_age_unlinked["has_verified_suggestion"] is False
    assert ed_age_unlinked["suggestions"] == []
    assert "No verified correction available" in ed_age_unlinked["fallback_message"]

    # 3. Row 3 invalid email="bad-email" & phone="123" (must NOT invent email/digits!)
    s_email_bad = next(s for s in inv_suggs if s["target_column"] == "email" and s["row_number"] == 3)
    ed_email_bad = client.get(f"/api/analysis/{run_id}/invalid-values/{s_email_bad['id']}/edit-suggestions").json()
    assert ed_email_bad["suggestions"] == []
    assert "No verified correction available" in ed_email_bad["fallback_message"]

    s_phone_bad = next(s for s in inv_suggs if s["target_column"] == "phone" and s["row_number"] == 3)
    ed_phone_bad = client.get(f"/api/analysis/{run_id}/invalid-values/{s_phone_bad['id']}/edit-suggestions").json()
    assert ed_phone_bad["suggestions"] == []

    # 4. Row 4 email="jay @example.com" -> safe unambiguous whitespace trim "jay@example.com"
    s_email_ws = next(s for s in inv_suggs if s["target_column"] == "email" and s["row_number"] == 4)
    ed_email_ws = client.get(f"/api/analysis/{run_id}/invalid-values/{s_email_ws['id']}/edit-suggestions").json()
    assert ed_email_ws["suggestions"][0]["proposed_value"] == "jay@example.com"
    assert ed_email_ws["suggestions"][0]["source_type"] == "Dataset Evidence"

    # 5. Row 4 total_amount=999 vs 3 * 50 = 150 -> arithmetic calculation evidence
    s_tot = next(s for s in inv_suggs if s["target_column"] == "total_amount" and s["row_number"] == 4)
    ed_tot = client.get(f"/api/analysis/{run_id}/invalid-values/{s_tot['id']}/edit-suggestions").json()
    assert ed_tot["suggestions"][0]["proposed_value"] == "150"
    assert "3" in ed_tot["suggestions"][0]["calculation"] and "50" in ed_tot["suggestions"][0]["calculation"]

    # 6. Row 2 domain='Working' -> suggests 'Active' tagged strictly 'inferred' (NEVER 'verified'!)
    s_dom = next(s for s in inv_suggs if s["target_column"] == "employment_status" and s["row_number"] == 2)
    ed_dom = client.get(f"/api/analysis/{run_id}/invalid-values/{s_dom['id']}/edit-suggestions").json()
    assert ed_dom["allowed_categories"] == ["Active", "Inactive", "On Leave", "Terminated"]
    active_opt = next(o for o in ed_dom["suggestions"] if o["proposed_value"] == "Active")
    assert active_opt["trust_tier"] == "inferred"
    assert active_opt["is_verified"] is False

    # Also verify Gemini LLM suggestion stays strictly marked 'inferred' / 'LLM Suggestion', never 'verified'
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    get_settings.cache_clear()

    class _FakeClient:
        def __init__(self, api_key):
            self.models = types.SimpleNamespace(
                generate_content=lambda model, contents: types.SimpleNamespace(
                    text=json.dumps(
                        {
                            "suggestions": [
                                {
                                    "proposed_value": "On Leave",
                                    "reason": "Alternative employee state hypothesis.",
                                    "confidence": 0.99,
                                }
                            ]
                        }
                    )
                )
            )

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = _FakeClient
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    ed_dom_llm = client.get(f"/api/analysis/{run_id}/invalid-values/{s_dom['id']}/edit-suggestions").json()
    assert ed_dom_llm["ai_status"] == "active"
    # Note: Deterministic synonym already exists ("Active"), or if unlinked rule has Gemini, trust_tier is never verified!
    for opt in ed_dom_llm["suggestions"]:
        assert opt["is_verified"] is False
        assert opt["trust_tier"] == "inferred"

    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    # 7. Row 5 cross-column dates: joining_date=2024-04-01 > termination_date=2024-03-01 (no arbitrary +1yr!)
    s_date = next(s for s in inv_suggs if s["target_column"] == "termination_date" and s["row_number"] == 5)
    ed_date = client.get(f"/api/analysis/{run_id}/invalid-values/{s_date['id']}/edit-suggestions").json()
    assert ed_date["suggestions"] == []  # Never arbitrarily adds 1 year!
    assert ed_date["row_context"]["_cross_column_date_pair"]["early_col"] == "joining_date"
    assert ed_date["row_context"]["_cross_column_date_pair"]["late_col"] == "termination_date"

    # 8. Reject invalid replacement values via backend validation (HTTP 400)!
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_age_unlinked['id']}/action",
        json={"action": "propose_correction", "custom_value": "-10"},
    ).status_code == 400
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_email_bad['id']}/action",
        json={"action": "propose_correction", "custom_value": "still-invalid"},
    ).status_code == 400
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_dom['id']}/action",
        json={"action": "propose_correction", "custom_value": "UnknownCategory"},
    ).status_code == 400
    # Cross-column date still violating joining_date <= termination_date rejected!
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_date['id']}/action",
        json={
            "action": "propose_correction",
            "custom_value": "2024-01-01",
            "target_column_override": "termination_date",
        },
    ).status_code == 400

    # 9. Human edits/selects valid values -> propose -> explicit approve -> apply -> post-correction validation!
    # Modify age linked suggestion 32 -> 33 manually before saving
    p1 = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_age_linked['id']}/action",
        json={
            "action": "propose_correction",
            "custom_value": "33",
            "suggestion_source": "Manual Entry",
            "trust_tier": "manual",
        },
    )
    assert p1.status_code == 200
    assert p1.json()["suggestion"]["status"] == "correction_proposed"
    assert p1.json()["suggestion"]["proposed_value"] == "33"

    # Explicit approval transitions correction_proposed -> approved
    a1 = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_age_linked['id']}/action",
        json={"action": "approve_correction"},
    )
    assert a1.status_code == 200
    assert a1.json()["suggestion"]["status"] == "approved"

    # Accept trimmed email suggestion + approve
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_email_ws['id']}/action",
        json={
            "action": "propose_correction",
            "custom_value": "jay@example.com",
            "suggestion_source": "Dataset Evidence",
            "trust_tier": "evidence_supported",
        },
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_email_ws['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200

    # Set unverified cross-column termination_date to null
    assert client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_date['id']}/action",
        json={"action": "set_missing", "target_column_override": "termination_date"},
    ).status_code == 200

    # Apply approved corrections to cleaned dataset export
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    df_clean = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert int(df_clean.loc[1, "age"]) == 33
    assert df_clean.loc[3, "email"] == "jay@example.com"
    assert pd.isna(df_clean.loc[4, "termination_date"])

    # Original uploaded file on disk stays 100% immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes
