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
def counts_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-tab-counts", "email": "counts@dataguard.ai", "name": "Count Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_25_date_inconsistencies_tab_counts_preserve_history_and_drop_to_zero_when_applied(counts_client):
    """
    Regression test for Inconsistencies tab count:
    - 25 date standardization suggestions start as pending (actionable=25, total=25).
    - Approved-but-not-applied remain actionable.
    - After applying all 25, actionable=0 while total=25, applied=25, pending=0 are preserved.
    """
    client, _, _ = counts_client

    # Build 25 unambiguous YYYY/MM/DD date inconsistencies + 5 already-ISO baseline rows
    lines = ["id,order_date"]
    for i in range(1, 26):
        lines.append(f"{i},2025/01/{i:02d}")
    for i in range(26, 31):
        lines.append(f"{i},2025-02-{i - 25:02d}")
    raw_csv = ("\n".join(lines) + "\n").encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("dates25.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    inc_counts = res1["suggestion_counts"]["formatting_inconsistency"]
    assert inc_counts["total"] == 25
    assert inc_counts["actionable"] == 25
    assert inc_counts["pending"] == 25
    assert inc_counts["approved"] == 0
    assert inc_counts["applied"] == 0
    assert res1["suggestion_counts"]["all"]["actionable"] == 25

    inc_ids = [
        s["id"]
        for s in res1["suggestions"]
        if s["issue_category"] == "formatting_inconsistency"
    ]
    assert len(inc_ids) == 25

    # Approve first 10 -> approved-but-not-applied must still count as actionable
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": inc_ids[:10], "decision": "approved"},
    ).status_code == 200

    res_partial = client.get(f"/api/analysis/{run_id}/results").json()
    inc_partial = res_partial["suggestion_counts"]["formatting_inconsistency"]
    assert inc_partial["total"] == 25
    assert inc_partial["pending"] == 15
    assert inc_partial["approved"] == 10
    assert inc_partial["applied"] == 0
    assert inc_partial["actionable"] == 25

    # Approve remaining 15 and apply all 25
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": inc_ids[10:], "decision": "approved"},
    ).status_code == 200

    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text

    res_after = client.get(f"/api/analysis/{run_id}/results").json()
    inc_after = res_after["suggestion_counts"]["formatting_inconsistency"]
    assert inc_after["total"] == 25
    assert inc_after["actionable"] == 0
    assert inc_after["pending"] == 0
    assert inc_after["approved"] == 0
    assert inc_after["applied"] == 25
    assert res_after["suggestion_counts"]["all"]["actionable"] == 0

    # Historical rows must NOT be deleted
    persisted_inc = [
        s for s in res_after["suggestions"] if s["issue_category"] == "formatting_inconsistency"
    ]
    assert len(persisted_inc) == 25
    assert all(s["status"] == "applied" for s in persisted_inc)

    # /api/analysis summary reflects 0 actionable/pending/approved and 25 applied
    hub = client.get("/api/analysis").json()
    run_summary = next(r for r in hub if r["run_id"] == run_id)
    assert run_summary["actionable_suggestions"] == 0
    assert run_summary["pending_suggestions"] == 0
    assert run_summary["approved_suggestions"] == 0
    assert run_summary["applied_suggestions"] == 25


def test_consistent_tab_counts_across_all_categories_and_terminal_statuses(counts_client):
    """
    Verify Missing Values, Inconsistencies, Invalid Values, Anomalies, Duplicate Review,
    and All Corrections all exclude applied, dismissed, rejected, and verified statuses
    while keeping pending, correction_proposed, and approved in actionable counts.
    """
    client, _, _ = counts_client

    raw_csv = (
        "age,email,phone,city,quantity,joined_date\n"
        "28,a@x.com,9876543210,Pune,10,2025-01-01\n"
        "28,a@x.com,9876543210,Pune,10,2025-01-01\n"  # exact duplicate
        "30,b@x.com,9876543211,pune,12,2025/01/20\n"  # text + date formatting inconsistencies
        "29,not-an-email,9876543212,Pune,15,2025-01-04\n"  # invalid email
        "31,d@x.com,123,Pune,-4,2025-01-05\n"  # invalid phone + negative quantity
        ",f@x.com,9876543214,Pune,14,2025-01-06\n"  # missing age
        "27,g@x.com,9876543215,Pune,11,2025-01-07\n"
        "29,h@x.com,9876543216,Pune,13,2025-01-08\n"
        "30,i@x.com,9876543217,Pune,11,2025-01-09\n"
        "28,j@x.com,9876543218,Pune,12,2025-01-10\n"
        "29,k@x.com,9876543219,Pune,13,2025-01-11\n"
        "145,m@x.com,9876543220,Pune,12,2025-01-12\n"  # statistical anomaly
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("all_cats.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    sc1 = res1["suggestion_counts"]

    for cat in (
        "duplicate",
        "missing_value",
        "confirmed_rule_violation",
        "formatting_inconsistency",
        "statistical_anomaly",
    ):
        assert sc1[cat]["total"] >= 1
        assert sc1[cat]["actionable"] == sc1[cat]["total"]

    # 1. Reject one invalid-value suggestion -> excluded from actionable
    inv_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "confirmed_rule_violation"]
    assert client.post(
        f"/api/suggestions/{inv_suggs[0]['id']}/decision",
        json={"decision": "rejected"},
    ).status_code == 200

    # 2. Verify anomaly -> excluded from actionable; if there's a second anomaly or test dismiss separately
    anom_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{anom_suggs[0]['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200
    if len(anom_suggs) > 1:
        assert client.post(
            f"/api/analysis/{run_id}/anomalies/{anom_suggs[1]['id']}/action",
            json={"action": "dismiss"},
        ).status_code == 200

    # 3. Approve & apply missing_value, formatting_inconsistency, duplicate
    to_approve = [
        s["id"]
        for s in res1["suggestions"]
        if s["issue_category"] in ("missing_value", "formatting_inconsistency", "duplicate")
    ]
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": to_approve, "decision": "approved"},
    ).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/apply-corrections").status_code == 200

    res2 = client.get(f"/api/analysis/{run_id}/results").json()
    sc2 = res2["suggestion_counts"]

    # Applied categories drop to 0 actionable while preserving historical totals
    assert sc2["missing_value"]["actionable"] == 0
    assert sc2["missing_value"]["applied"] == sc2["missing_value"]["total"]
    assert sc2["formatting_inconsistency"]["actionable"] == 0
    assert sc2["formatting_inconsistency"]["applied"] == sc2["formatting_inconsistency"]["total"]
    assert sc2["duplicate"]["actionable"] == 0
    assert sc2["duplicate"]["applied"] == sc2["duplicate"]["total"]

    # Rejected invalid value excluded from actionable
    assert sc2["confirmed_rule_violation"]["rejected"] == 1
    assert sc2["confirmed_rule_violation"]["actionable"] == sc2["confirmed_rule_violation"]["total"] - 1

    # Verified/dismissed anomalies excluded from actionable
    assert sc2["statistical_anomaly"]["verified"] == 1
    expected_anom_actionable = max(0, len(anom_suggs) - min(len(anom_suggs), 2))
    assert sc2["statistical_anomaly"]["actionable"] == expected_anom_actionable

    # All Corrections actionable count equals sum of category actionable counts
    expected_all_actionable = sum(
        sc2[cat]["actionable"]
        for cat in (
            "duplicate",
            "missing_value",
            "confirmed_rule_violation",
            "formatting_inconsistency",
            "statistical_anomaly",
        )
    )
    assert sc2["all"]["actionable"] == expected_all_actionable
    assert sc2["all"]["total"] == len(res2["suggestions"])
