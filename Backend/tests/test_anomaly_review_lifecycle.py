import io
import os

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
def anomaly_review_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-anom-review", "email": "anomrev@dataguard.ai", "name": "Anomaly Reviewer"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_complete_anomaly_review_apply_persistence_and_reevaluation(anomaly_review_client):
    client, upload_dir, cleaned_dir = anomaly_review_client

    # Craft dataset with 3 distinct extreme outliers across normal values
    # age: row 11 = 140 (legitimate extreme -> Verify & Keep)
    # salary: row 12 = 420000 (false positive -> Dismiss)
    # bonus: row 13 = 95000 (typo error -> Propose 2100 -> Approve -> Apply)
    df = pd.DataFrame(
        {
            "age": [28, 29, 30, 31, 27, 29, 30, 28, 31, 30, 140, 29, 30],
            "salary": [50000, 52000, 51000, 49000, 53000, 50500, 51500, 50000, 52500, 51000, 52000, 420000, 51000],
            "bonus": [2000, 2100, 2050, 1950, 2200, 2000, 2150, 2050, 2100, 2000, 2100, 2050, 95000],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up_res = client.post(
        "/api/datasets/upload",
        files={"file": ("comp_anomalies.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up_res.status_code == 201, up_res.text
    dataset_id = up_res.json()["dataset"]["id"]

    # Configure an approved validation rule on age (max=145) to verify proposal rule checking
    rule_res = client.post(
        f"/api/datasets/{dataset_id}/rules",
        json={
            "column_name": "age",
            "rule_type": "range",
            "rule_definition": {"min": 18, "max": 145, "greater_than_zero": False},
            "status": "approved",
        },
    )
    assert rule_res.status_code == 201

    # 1. Start initial analysis
    start_res = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start_res.status_code == 202
    run_id = start_res.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    anom_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert len(anom_suggs) >= 3
    # Initial state must strictly be pending & manual_review (never auto-approved or median-replaced)
    assert all(s["status"] == "pending" for s in anom_suggs)
    assert all(s["action_type"] == "manual_review" for s in anom_suggs)

    age_anom = next(s for s in anom_suggs if s["target_column"] == "age" and s["original_value"] == "140")
    sal_anom = next(s for s in anom_suggs if s["target_column"] == "salary" and s["original_value"] == "420000")
    bonus_anom = next(s for s in anom_suggs if s["target_column"] == "bonus" and s["original_value"] == "95000")

    # 2. Verify & Keep Value on age=140 -> status becomes 'verified', value untouched
    v_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{age_anom['id']}/action",
        json={"action": "verify_keep", "notes": "Confirmed centenarian record"},
    )
    assert v_res.status_code == 200, v_res.text
    assert v_res.json()["suggestion"]["status"] == "verified"
    assert v_res.json()["suggestion"]["action_type"] == "manual_review"

    # 3. Dismiss Alert on salary=420000 -> status becomes 'dismissed', value untouched
    d_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{sal_anom['id']}/action",
        json={"action": "dismiss", "notes": "Executive bonus year"},
    )
    assert d_res.status_code == 200, d_res.text
    assert d_res.json()["suggestion"]["status"] == "dismissed"

    # 4. Propose Correction validation checks
    # Empty replacement -> 400
    bad_empty = client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "   "},
    )
    assert bad_empty.status_code == 400

    # Non-numeric text -> 400
    bad_text = client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "not-a-number"},
    )
    assert bad_text.status_code == 400

    # Rule violation check (propose invalid age 10 < min 18 on age_anom? Test on another temporary proposal check via rule on bonus)
    bonus_rule = client.post(
        f"/api/datasets/{dataset_id}/rules",
        json={
            "column_name": "bonus",
            "rule_type": "range",
            "rule_definition": {"min": 0, "max": 50000, "greater_than_zero": False},
            "status": "approved",
        },
    )
    assert bonus_rule.status_code == 201
    bad_rule_prop = client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "75000"},
    )
    assert bad_rule_prop.status_code == 400

    # Cannot apply before proposing & approving
    premature_apply = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/apply")
    assert premature_apply.status_code == 400

    # Valid human-entered replacement 2100 (normal within [1950..2200]) -> 'correction_proposed'
    prop_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "2100"},
    )
    assert prop_res.status_code == 200, prop_res.text
    prop_sugg = prop_res.json()["suggestion"]
    assert prop_sugg["status"] == "correction_proposed"
    assert prop_sugg["action_type"] == "replace_value"
    assert prop_sugg["proposed_value"] == "2100"

    # Still cannot apply while only 'correction_proposed' (explicit approval required!)
    unapproved_apply = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/apply")
    assert unapproved_apply.status_code == 400

    # Threshold rescan preserves verified, dismissed, and correction_proposed states!
    rescan_res = client.post(
        f"/api/analysis/{run_id}/anomalies/rescan",
        json={"z_score_threshold": 2.8, "modified_z_threshold": 3.5, "iqr_multiplier": 1.5},
    )
    assert rescan_res.status_code == 200
    after_rescan = client.get(f"/api/analysis/{run_id}/results").json()["suggestions"]
    assert next(s for s in after_rescan if s["id"] == age_anom["id"])["status"] == "verified"
    assert next(s for s in after_rescan if s["id"] == sal_anom["id"])["status"] == "dismissed"
    assert next(s for s in after_rescan if s["id"] == bonus_anom["id"])["status"] == "correction_proposed"

    # 5. Approve proposed correction -> 'approved'
    appr_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "approve_correction"},
    )
    assert appr_res.status_code == 200
    assert appr_res.json()["suggestion"]["status"] == "approved"

    # 6. Apply approved correction -> cleaned export updated, status -> 'applied'
    apply_res = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/apply")
    assert apply_res.status_code == 200, apply_res.text
    apply_body = apply_res.json()
    assert apply_body["suggestion"]["status"] == "applied"
    export_id = apply_body["cleaned_export"]["id"]

    # Duplicate apply blocked cleanly
    dup_apply = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/apply")
    assert dup_apply.status_code == 400

    # Verify status persistence across simulated page refresh & status filters
    assert len(client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "verified"}).json()) == 1
    assert len(client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "dismissed"}).json()) == 1
    assert len(client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "applied"}).json()) == 1

    # Verify cleaned CSV has 2100 for bonus while keeping age=140 and salary=420000 intact!
    cleaned_files = list(cleaned_dir.glob("*.csv"))
    assert len(cleaned_files) == 1
    df_clean = pd.read_csv(cleaned_files[0])
    assert int(df_clean.loc[10, "age"]) == 140
    assert int(df_clean.loc[11, "salary"]) == 420000
    assert int(df_clean.loc[12, "bonus"]) == 2100

    # Original uploaded file on disk remains 100% immutable
    uploaded_files = list(upload_dir.glob("*.csv"))
    assert len(uploaded_files) == 1
    assert uploaded_files[0].read_bytes() == raw_bytes

    # 7. Explicit Re-evaluation on cleaned dataset -> run2
    re_res = client.post(
        f"/api/analysis/{run_id}/reanalyze-cleaned",
        params={"export_id": export_id},
    )
    assert re_res.status_code == 202, re_res.text
    run2_id = re_res.json()["run"]["id"]
    runs = client.get(f"/api/datasets/{dataset_id}/analyses").json()
    assert len(runs) == 2  # Only explicit re-evaluation, no automatic loop

    res2 = client.get(f"/api/analysis/{run2_id}/results").json()
    anom2 = [s for s in res2["suggestions"] if s["issue_category"] == "statistical_anomaly"]

    # Corrected bonus=2100 is normal now -> NOT flagged at all!
    assert not any(s["target_column"] == "bonus" for s in anom2)

    # Verified age=140 & dismissed salary=420000 retain their resolved statuses and do NOT return as pending!
    assert not any(s["status"] == "pending" for s in anom2)
    verified_2 = [s for s in anom2 if s["target_column"] == "age"]
    dismissed_2 = [s for s in anom2 if s["target_column"] == "salary"]
    if verified_2:
        assert verified_2[0]["status"] == "verified"
    if dismissed_2:
        assert dismissed_2[0]["status"] == "dismissed"


def test_corrected_value_still_anomalous_triggers_genuine_new_pending_on_reevaluation(anomaly_review_client):
    client, _, _ = anomaly_review_client

    # Row 11 metric=9000 -> user corrects to 800 (which passes rule <= 10000, yet 800 is still an extreme outlier vs ~10)
    df = pd.DataFrame(
        {
            "metric": [10, 11, 9, 10, 12, 10, 9, 11, 10, 10, 9000],
            "other": [50, 51, 49, 50, 52, 50, 49, 51, 50, 50, 50],
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("recheck.csv", io.BytesIO(df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    m_anom = next(s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric")

    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{m_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "800"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{m_anom['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200
    apply_res = client.post(f"/api/analysis/{run_id}/anomalies/{m_anom['id']}/apply")
    assert apply_res.status_code == 200
    export_id = apply_res.json()["cleaned_export"]["id"]

    re_res = client.post(f"/api/analysis/{run_id}/reanalyze-cleaned", params={"export_id": export_id})
    assert re_res.status_code == 202
    run2_id = re_res.json()["run"]["id"]

    res2 = client.get(f"/api/analysis/{run2_id}/results").json()
    # Corrected value 800 WAS checked against updated dataset and flagged cleanly as a new pending anomaly!
    new_m = [
        s
        for s in res2["suggestions"]
        if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric"
    ]
    assert len(new_m) == 1
    assert new_m[0]["original_value"] == "800"
    assert new_m[0]["status"] == "pending"
