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


def test_verified_legitimate_metadata_audit_and_post_correction_validation_distinction(anomaly_review_client):
    client, upload_dir, cleaned_dir = anomaly_review_client
    from app.database.connection import get_db
    from app.models.analysis import AgentFinding, AnalysisRun, CorrectionDecision

    df = pd.DataFrame(
        {
            "age": [28, 29, 30, 31, 27, 29, 30, 28, 31, 30, 140, 29, 30],
            "salary": [50000, 52000, 51000, 49000, 53000, 50500, 51500, 50000, 52500, 51000, 52000, 420000, 51000],
            "bonus": [2000, 2100, 2050, 1950, 2200, 2000, 2150, 2050, 2100, 2000, 2100, 2050, 95000],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up_res = client.post("/api/datasets/upload", files={"file": ("post_val_anom.csv", io.BytesIO(raw_bytes), "text/csv")})
    assert up_res.status_code == 201
    dataset_id = up_res.json()["dataset"]["id"]

    start_res = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start_res.status_code == 202
    run_id = start_res.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    orig_total_issues = res1["run"]["total_issues"]
    anom_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    age_anom = next(s for s in anom_suggs if s["target_column"] == "age")
    sal_anom = next(s for s in anom_suggs if s["target_column"] == "salary")
    bonus_anom = next(s for s in anom_suggs if s["target_column"] == "bonus")

    # 1. Verify & Keep Value on age=140
    v_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{age_anom['id']}/action",
        json={"action": "verify_keep", "notes": "Valid HR centenarian"},
    )
    assert v_res.status_code == 200
    v_sugg = v_res.json()["suggestion"]
    assert v_sugg["status"] == "verified"
    assert v_sugg["review_status"] == "verified_legitimate"
    v_meta = v_sugg["evidence"]["verification_metadata"]
    assert v_meta["dataset_id"] == dataset_id
    assert v_meta["analysis_run_id"] == run_id
    assert v_meta["row_number"] == age_anom["row_number"]
    assert v_meta["column_name"] == "age"
    assert v_meta["decision"] == "verified_legitimate"
    assert v_meta["finding_id"] is not None

    # 2. Dismiss Alert on salary=420000
    d_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{sal_anom['id']}/action",
        json={"action": "dismiss", "notes": "Suppress alert only"},
    )
    assert d_res.status_code == 200
    d_sugg = d_res.json()["suggestion"]
    assert d_sugg["status"] == "dismissed"
    assert d_sugg["review_status"] == "dismissed"

    # Unresolved issue count dropped after verification + dismissal; persistence survives refresh
    refreshed = client.get(f"/api/analysis/{run_id}/results").json()
    assert refreshed["run"]["total_issues"] == orig_total_issues - 2
    assert len(client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "verified_legitimate"}).json()) == 1

    # Verify DB audit records & AgentFinding details persistence
    db_gen = anomaly_review_client[0].app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        age_finding = (
            db.query(AgentFinding)
            .filter(
                AgentFinding.analysis_run_id == run_id,
                AgentFinding.agent_name == "anomaly",
                AgentFinding.column_name == "age",
            )
            .first()
        )
        assert age_finding.details["review_status"] == "verified_legitimate"
        assert age_finding.details["verified_legitimate"] is True
        assert age_finding.details["dataset_id"] == dataset_id
        assert age_finding.details["analysis_run_id"] == run_id

        sal_finding = (
            db.query(AgentFinding)
            .filter(
                AgentFinding.analysis_run_id == run_id,
                AgentFinding.agent_name == "anomaly",
                AgentFinding.column_name == "salary",
            )
            .first()
        )
        assert sal_finding.details["review_status"] == "dismissed"
        assert sal_finding.details["verified_legitimate"] is False

        audit_decs = db.query(CorrectionDecision).filter(CorrectionDecision.analysis_run_id == run_id).all()
        dec_labels = {d.decision for d in audit_decs}
        assert "verified_legitimate" in dec_labels
        assert "dismissed" in dec_labels
    finally:
        db.close()

    # 3. Propose -> Approve -> Apply bonus=95000 -> 2050
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "propose_correction", "replacement_value": "2050"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200
    app_res = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_anom['id']}/apply")
    assert app_res.status_code == 200
    val_rep = app_res.json()["cleaned_export"]["validation_report"]

    # Post-Correction Validation must clearly distinguish every bucket:
    # - 1 verified legitimate (age=140)
    # - 1 dismissed alert (salary=420000 -> NOT in verified_legitimate, NOT in issues_resolved)
    # - 0 confirmed issues remaining
    # - 1 applied correction
    assert val_rep["verified_legitimate_count"] == 1
    assert val_rep["dismissed_alerts_count"] == 1
    assert val_rep["confirmed_issues_remaining_count"] == 0
    assert val_rep["issues_remaining_count"] == 0
    assert val_rep["corrections_applied"] == 1
    assert val_rep["verified_legitimate"][0]["column_name"] == "age"
    assert val_rep["dismissed_alerts"][0]["column_name"] == "salary"
    # Only genuinely fixed bonus error counts as issues_resolved; verified/dismissed stay in their own buckets!
    assert all(r.get("column_name") == "bonus" for r in val_rep["issues_resolved"])
    # Dismissed alert is NOT counted as a confirmed valid value in validity_score!
    assert val_rep["updated_score"]["validity_score"] < 100.0

    # Cleaned CSV preserved age=140 and salary=420000 while replacing bonus=2050; original remains immutable
    df_clean = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert int(df_clean.loc[10, "age"]) == 140
    assert int(df_clean.loc[11, "salary"]) == 420000
    assert int(df_clean.loc[12, "bonus"]) == 2050
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes


def test_reanalysis_context_change_and_dataset_run_isolation(anomaly_review_client):
    client, _, _ = anomaly_review_client

    # Dataset A has TWO identical outliers (row 11 = 500000 and row 12 = 500000) plus normal correction target
    df_a = pd.DataFrame(
        {
            "record_id": list(range(1, 13)),
            "metric": [100, 102, 98, 101, 99, 100, 103, 97, 100, 101, 500000, 500000],
            "fee": [10, 11, 10, 12, 11, 10, 12, 11, 10, 11, 10, 9999],
        }
    )
    up_a = client.post(
        "/api/datasets/upload",
        files={"file": ("iso_a.csv", io.BytesIO(df_a.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up_a.status_code == 201
    ds_a = up_a.json()["dataset"]["id"]

    # Dataset B (independent dataset with identical outlier schema)
    up_b = client.post(
        "/api/datasets/upload",
        files={"file": ("iso_b.csv", io.BytesIO(df_a.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up_b.status_code == 201
    ds_b = up_b.json()["dataset"]["id"]

    run_a1 = client.post(f"/api/datasets/{ds_a}/analyze").json()["run"]["id"]
    res_a1 = client.get(f"/api/analysis/{run_a1}/results").json()
    metric_suggs = sorted(
        [s for s in res_a1["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric"],
        key=lambda x: x["row_number"],
    )
    fee_sugg = next(s for s in res_a1["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "fee")
    assert len(metric_suggs) == 2

    # Verify ONLY row 11 metric=500000 (leave row 12 unverified/pending!), and fix fee=9999 -> 11
    assert client.post(
        f"/api/analysis/{run_a1}/anomalies/{metric_suggs[0]['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_a1}/anomalies/{fee_sugg['id']}/action",
        json={"action": "propose_correction", "replacement_value": "11"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_a1}/anomalies/{fee_sugg['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200
    exp_a = client.post(f"/api/analysis/{run_a1}/anomalies/{fee_sugg['id']}/apply").json()["cleaned_export"]
    val_a = exp_a["validation_report"]

    # Row 11 is verified_legitimate; Row 12 (same value 500000!) MUST remain an unresolved issue!
    assert val_a["verified_legitimate_count"] == 1
    assert val_a["verified_legitimate"][0]["row_number"] == 11
    assert val_a["issues_remaining_count"] == 1
    assert val_a["issues_remaining"][0]["row_number"] == 12

    # Run isolation: a fresh independent run on Dataset A and Dataset B MUST keep both row 11 and row 12 pending!
    run_a_indep = client.post(f"/api/datasets/{ds_a}/analyze").json()["run"]["id"]
    indep_suggs = [s for s in client.get(f"/api/analysis/{run_a_indep}/results").json()["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric"]
    assert all(s["status"] == "pending" for s in indep_suggs)

    run_b1 = client.post(f"/api/datasets/{ds_b}/analyze").json()["run"]["id"]
    b_suggs = [s for s in client.get(f"/api/analysis/{run_b1}/results").json()["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric"]
    assert all(s["status"] == "pending" for s in b_suggs)

    # Explicit re-analysis of cleaned Dataset A keeps row 11 excluded from unresolved findings & retains verified_legitimate,
    # while row 12 remains pending!
    re_id_1 = client.post(f"/api/analysis/{run_a1}/reanalyze-cleaned", params={"export_id": exp_a["id"]}).json()["run"]["id"]
    re_res_1 = client.get(f"/api/analysis/{re_id_1}/results").json()
    re_metric_suggs = {s["row_number"]: s for s in re_res_1["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["target_column"] == "metric"}
    assert re_metric_suggs[11]["status"] == "verified"
    assert re_metric_suggs[11]["review_status"] == "verified_legitimate"
    assert re_metric_suggs[12]["status"] == "pending"
    assert re_res_1["summary_report"]["post_validation_breakdown"]["verified_legitimate_count"] == 1
    assert re_res_1["summary_report"]["post_validation_breakdown"]["confirmed_issues_remaining_count"] == 1

    # Now change validation context on Dataset A (approve rule: metric <= 100000) ->
    # Re-analysis must detect context change and flag row 11 as an unresolved rule violation!
    assert client.post(
        f"/api/datasets/{ds_a}/rules",
        json={
            "column_name": "metric",
            "rule_type": "range",
            "rule_definition": {"min": 0, "max": 100000, "greater_than_zero": False},
            "status": "approved",
        },
    ).status_code == 201
    re_id_2 = client.post(f"/api/analysis/{run_a1}/reanalyze-cleaned", params={"export_id": exp_a["id"]}).json()["run"]["id"]
    re_res_2 = client.get(f"/api/analysis/{re_id_2}/results").json()
    assert re_res_2["run"]["total_issues"] >= 1
    assert any(
        f["agent_name"] == "invalid_value" and f["column_name"] == "metric"
        for f in re_res_2["findings"]
    )


def test_anomalies_tab_apply_changes_lifecycle_and_no_duplicate_exports(anomaly_review_client):
    client, upload_dir, cleaned_dir = anomaly_review_client

    df = pd.DataFrame(
        {
            "age": [28, 29, 30, 31, 27, 29, 30, 28, 31, 30, 140, 29, 30],
            "salary": [50000, 52000, 51000, 49000, 53000, 50500, 51500, 50000, 52500, 51000, 52000, 420000, 51000],
            "bonus": [2000, 2100, 2050, 1950, 2200, 2000, 2150, 2050, 2100, 2000, 2100, 2050, 95000],
            "fee": [50, 52, 48, 51, 49, 50, 53, 47, 50, 51, 50, 52, 8888],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("apply_changes_anom.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    before_overall = res1["quality_score"]["overall_score"]
    anoms = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]

    age_a = next(s for s in anoms if s["target_column"] == "age")
    sal_a = next(s for s in anoms if s["target_column"] == "salary")
    bonus_a = next(s for s in anoms if s["target_column"] == "bonus")
    fee_a = next(s for s in anoms if s["target_column"] == "fee")

    # Verify age=140, Dismiss salary=420000, Propose+Approve bonus=2050, Propose ONLY (unapproved) fee=50
    assert client.post(f"/api/analysis/{run_id}/anomalies/{age_a['id']}/action", json={"action": "verify_keep"}).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/anomalies/{sal_a['id']}/action", json={"action": "dismiss"}).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/anomalies/{bonus_a['id']}/action", json={"action": "propose_correction", "replacement_value": "2050"}).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/anomalies/{bonus_a['id']}/action", json={"action": "approve_correction"}).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/anomalies/{fee_a['id']}/action", json={"action": "propose_correction", "replacement_value": "50"}).status_code == 200

    # Batch 1: Apply Changes applies ONLY approved bonus=2050, preserves verified/dismissed/unapproved fee
    ap1 = client.post(f"/api/analysis/{run_id}/apply-corrections", json={"include_anomaly_reviews": True})
    assert ap1.status_code == 200, ap1.text
    exp1 = ap1.json()["cleaned_export"]
    val1 = exp1["validation_report"]
    assert exp1["applied_corrections_count"] == 1
    assert val1["corrections_applied"] == 1
    assert val1["verified_legitimate_count"] == 1
    assert val1["dismissed_alerts_count"] == 1
    assert val1["confirmed_issues_remaining_count"] >= 1
    assert val1["before_score"]["overall_score"] == before_overall

    # Check cleaned CSV and refreshed persisted quality score
    df_clean1 = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert int(df_clean1.loc[10, "age"]) == 140
    assert int(df_clean1.loc[11, "salary"]) == 420000
    assert int(df_clean1.loc[12, "bonus"]) == 2050
    assert int(df_clean1.loc[12, "fee"]) == 8888  # Unapproved proposal must NOT auto-apply

    refreshed1 = client.get(f"/api/analysis/{run_id}/results").json()
    assert len(refreshed1["cleaned_exports"]) == 1
    assert len(list(cleaned_dir.glob("*.csv"))) == 1
    assert refreshed1["quality_score"]["overall_score"] == val1["updated_score"]["overall_score"]
    assert refreshed1["run"]["total_issues"] == val1["confirmed_issues_remaining_count"]

    # Batch 2: Now approve fee=50 and Apply Changes again -> updates active export in-place without duplicates!
    assert client.post(f"/api/analysis/{run_id}/anomalies/{fee_a['id']}/action", json={"action": "approve_correction"}).status_code == 200
    ap2 = client.post(f"/api/analysis/{run_id}/apply-corrections", json={"include_anomaly_reviews": True})
    assert ap2.status_code == 200, ap2.text
    exp2 = ap2.json()["cleaned_export"]
    val2 = exp2["validation_report"]
    assert exp2["id"] == exp1["id"]
    assert exp2["applied_corrections_count"] == 2
    assert val2["corrections_applied"] == 2
    assert val2["verified_legitimate_count"] == 1
    assert val2["dismissed_alerts_count"] == 1
    assert val2["confirmed_issues_remaining_count"] == 0
    assert val2["before_score"]["overall_score"] == before_overall

    refreshed2 = client.get(f"/api/analysis/{run_id}/results").json()
    assert len(refreshed2["cleaned_exports"]) == 1
    assert len(list(cleaned_dir.glob("*.csv"))) == 1
    df_clean2 = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert int(df_clean2.loc[12, "fee"]) == 50
    assert int(df_clean2.loc[10, "age"]) == 140
    assert int(df_clean2.loc[11, "salary"]) == 420000
    assert refreshed2["quality_score"]["overall_score"] == val2["updated_score"]["overall_score"]
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes


def test_anomalies_apply_changes_with_only_reviews_never_counts_as_applied_correction(anomaly_review_client):
    client, upload_dir, cleaned_dir = anomaly_review_client

    df = pd.DataFrame(
        {
            "age": [28, 29, 30, 31, 27, 29, 30, 28, 31, 30, 140, 29, 30],
            "salary": [50100, 52100, 51100, 49100, 53100, 50500, 51500, 50200, 52500, 51200, 52200, 420000, 51300],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("review_only_anom.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]

    # Without any reviews or approved items, apply-corrections returns 400
    assert client.post(f"/api/analysis/{run_id}/apply-corrections", json={"include_anomaly_reviews": True}).status_code == 400

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    anoms = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    age_a = next(s for s in anoms if s["target_column"] == "age")
    sal_a = next(s for s in anoms if s["target_column"] == "salary")

    assert client.post(f"/api/analysis/{run_id}/anomalies/{age_a['id']}/action", json={"action": "verify_keep"}).status_code == 200
    assert client.post(f"/api/analysis/{run_id}/anomalies/{sal_a['id']}/action", json={"action": "dismiss"}).status_code == 200

    # Standard apply-corrections (without include_anomaly_reviews) remains strict -> 400
    assert client.post(f"/api/analysis/{run_id}/apply-corrections").status_code == 400

    # Anomalies tab Apply Changes (include_anomaly_reviews=True) updates validation & score cleanly with 0 applied corrections
    ap_res = client.post(f"/api/analysis/{run_id}/apply-corrections", json={"include_anomaly_reviews": True})
    assert ap_res.status_code == 200, ap_res.text
    exp = ap_res.json()["cleaned_export"]
    val = exp["validation_report"]
    assert exp["applied_corrections_count"] == 0
    assert val["corrections_applied"] == 0
    assert val["verified_legitimate_count"] == 1
    assert val["dismissed_alerts_count"] == 1
    assert val["confirmed_issues_remaining_count"] == 0
    assert val["updated_score"]["validity_score"] < 100.0  # dismissed alert never treated as valid!

    # Second click updates in-place with zero duplicate exports
    ap_res_2 = client.post(f"/api/analysis/{run_id}/apply-corrections", json={"include_anomaly_reviews": True})
    assert ap_res_2.status_code == 200
    assert ap_res_2.json()["cleaned_export"]["id"] == exp["id"]
    assert len(list(cleaned_dir.glob("*.csv"))) == 1
    df_clean = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert int(df_clean.loc[10, "age"]) == 140
    assert int(df_clean.loc[11, "salary"]) == 420000
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes


def test_all_confirmed_remaining_statistical_outliers_appear_in_anomalies_tab(anomaly_review_client):
    """
    Reproduces a dataset with >= 32 missing values and > 25 statistical outliers across
    early and late rows (e.g., rows 86, 87, 89) using IQR and Isolation Forest.
    After applying Missing Values, every statistical outlier listed under Confirmed Issues
    Remaining must also exist in the Anomalies tab with matching metadata and no duplicates.
    """
    client, _, _ = anomaly_review_client

    n_rows = 300
    # Ensure zero exact duplicate rows by giving PassengerCode unique values,
    # missing Age values (>= 35 nulls), and outliers at early rows (2..71) plus rows 86, 87, 89
    rows = []
    for idx in range(1, n_rows + 1):
        age = None if idx <= 35 else float(24 + (idx % 12))
        sibsp = 0 if idx % 3 != 0 else 1
        parch = 0 if idx % 4 != 0 else 1
        fare = round(10.0 + (idx % 7) * 2.5, 2)

        # Inject 24 early outliers (< 10% of 300 so IQR stays sharp) + late rows 86, 87, 89
        if idx in range(2, 74, 3):
            sibsp = 5
        if idx == 86:
            sibsp = 6
        if idx == 87:
            parch = 5
        if idx == 89:
            sibsp = 7
            fare = 512.33

        rows.append(
            {
                "PassengerCode": f"P-{idx:04d}",
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
            }
        )

    df = pd.DataFrame(rows)
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("titanic_like.csv", io.BytesIO(df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    res1 = client.get(f"/api/analysis/{run_id}/results").json()

    # Apply ONLY Missing Values (just like clicking 'Apply N Approved' from Missing Values tab)
    missing_ids = [s["id"] for s in res1["suggestions"] if s["issue_category"] == "missing_value"]
    assert len(missing_ids) >= 10
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": missing_ids, "decision": "approved"},
    ).status_code == 200
    app_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert app_res.status_code == 200, app_res.text

    val_rep = app_res.json()["cleaned_export"]["validation_report"]
    remaining_anoms = [
        item for item in val_rep["issues_remaining"] if item.get("issue_type") == "statistical_anomaly"
    ]
    assert len(remaining_anoms) > 20

    # Fetch Anomalies tab suggestions via both /results and /suggestions
    after_res = client.get(f"/api/analysis/{run_id}/results").json()
    tab_anoms = [s for s in after_res["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    api_anoms = client.get(
        f"/api/analysis/{run_id}/suggestions",
        params={"category": "statistical_anomaly"},
    ).json()
    assert len(tab_anoms) == len(api_anoms)

    # Zero duplicate (row_number, target_column) items in Anomalies tab
    tab_keys = [(s["row_number"], s["target_column"]) for s in tab_anoms]
    assert len(tab_keys) == len(set(tab_keys))

    by_key = {(s["row_number"], s["target_column"]): s for s in tab_anoms}
    # Every single Confirmed Issue Remaining statistical outlier must exist in Anomalies tab
    for rem in remaining_anoms:
        k = (rem["row_number"], rem["column_name"])
        assert k in by_key, f"Confirmed remaining outlier {k} missing from Anomalies tab!"
        card = by_key[k]
        assert card["status"] == "pending"
        assert card["original_value"] is not None
        assert card["severity"] in ("Low", "Medium", "High", "Critical")
        assert card["explanation"]
        assert card["evidence"]["selected_method"]
        assert card["evidence"]["calculation"]

    # Specifically verify late-row outliers (86, 87, 89) are actionable and lifecycle exclusions still work
    late_keys = [k for k in by_key if k[0] in (86, 87, 89)]
    assert len(late_keys) >= 2
    target_verify = by_key[late_keys[0]]
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{target_verify['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200

    # Refresh Apply Changes -> verified late-row outlier moves out of Confirmed Issues Remaining
    re_val = client.post(
        f"/api/analysis/{run_id}/apply-corrections",
        json={"include_anomaly_reviews": True},
    ).json()["cleaned_export"]["validation_report"]
    rem_keys_after = {
        (item["row_number"], item["column_name"])
        for item in re_val["issues_remaining"]
        if item.get("issue_type") == "statistical_anomaly"
    }
    assert late_keys[0] not in rem_keys_after
    assert re_val["verified_legitimate_count"] == 1


def test_historical_truncated_run_backfills_missing_anomaly_suggestions_without_duplication(anomaly_review_client):
    """
    Simulates an existing completed AnalysisRun where AgentFinding rows > 20 were persisted
    for late-row outliers (e.g. rows 86, 87, 89) while CorrectionSuggestion only stored <= 20.
    Fetching results or suggestions backfills missing unresolved items cleanly without duplicating
    existing ones or resetting verified/dismissed statuses.
    """
    client, _, _ = anomaly_review_client
    from app.database.connection import get_db
    from app.models.analysis import AgentFinding, CorrectionSuggestion

    df = pd.DataFrame(
        {
            "PassengerCode": [f"R-{i:03d}" for i in range(1, 96)],
            "SibSp": [0 if i not in (10, 86, 89) else (5 if i == 10 else 4) for i in range(1, 96)],
            "Parch": [0 if i != 87 else 5 for i in range(1, 96)],
            "Fare": [round(12.0 + (i % 5), 2) if i != 89 else 512.33 for i in range(1, 96)],
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("legacy_trunc.csv", io.BytesIO(df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]

    # Simulate legacy truncation by deleting CorrectionSuggestion rows for rows >= 86
    # while leaving their AgentFinding records intact (and marking row 10 verified first)
    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    row10 = next(s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly" and s["row_number"] == 10)
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{row10['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200

    db = next(client.app.dependency_overrides[get_db]())
    try:
        late_finding_keys = {
            (f.row_number, f.column_name)
            for f in db.query(AgentFinding)
            .filter(
                AgentFinding.analysis_run_id == run_id,
                AgentFinding.agent_name == "anomaly",
                AgentFinding.row_number >= 86,
            )
            .all()
        }
        assert len(late_finding_keys) >= 2
        db.query(CorrectionSuggestion).filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.row_number >= 86,
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()

    # Fetching /results automatically backfills missing late-row suggestions from AgentFinding!
    backfilled_res = client.get(f"/api/analysis/{run_id}/results").json()
    anom_suggs = [s for s in backfilled_res["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    keys = [(s["row_number"], s["target_column"]) for s in anom_suggs]
    assert len(keys) == len(set(keys))  # No duplicates!
    for fk in late_finding_keys:
        assert fk in keys

    # Previously verified row 10 remained verified!
    ref_row10 = next(s for s in anom_suggs if s["row_number"] == 10 and s["target_column"] == row10["target_column"])
    assert ref_row10["status"] == "verified"
    assert ref_row10["review_status"] == "verified_legitimate"

    # Second GET does not create duplicate rows
    res_again = client.get(f"/api/analysis/{run_id}/suggestions", params={"category": "statistical_anomaly"}).json()
    assert len(res_again) == len(anom_suggs)


def test_parch_row_14_in_confirmed_issues_remaining_appears_in_anomalies_tab(anomaly_review_client):
    """
    Regression test for missing Parch row 14 anomaly card:
    Reproduces a run where Parch row 14 (Parch=5, Isolation Forest) has no initial
    AgentFinding/CorrectionSuggestion (while Parch row 26=5 was present and verified),
    surfaces under Post-Correction Validation 'Confirmed Issues Remaining' after
    Missing Values are applied, and must automatically appear as an actionable card in
    the Anomalies tab preserving Isolation Forest, original value, score, severity,
    and evidence without creating duplicates or reopening resolved findings.
    """
    client, _, _ = anomaly_review_client
    from app.database.connection import get_db
    from app.models.analysis import AgentFinding, CleanedDatasetExport, CorrectionSuggestion

    rows = []
    for i in range(1, 121):
        age = None if (1 <= i <= 15 and i != 14) else float(24 + (i % 14))
        sibsp = 0 if i % 4 != 0 else 1
        parch = 0
        fare = round(10.0 + (i % 6) * 2.5, 2)
        if i == 14:
            parch = 5
            age = 39.0
            sibsp = 1
            fare = 31.275
        elif i == 26:
            parch = 5
            age = 38.0
            sibsp = 1
            fare = 31.3875
        elif i == 35:
            sibsp = 6
            fare = 263.0
        elif i == 45:
            fare = 512.33
        rows.append(
            {
                "PassengerCode": f"P-{i:04d}",
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
            }
        )

    df = pd.DataFrame(rows)
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("titanic_parch14.csv", io.BytesIO(df.to_csv(index=False).encode("utf-8")), "text/csv")},
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    anom1 = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]

    parch26 = next(s for s in anom1 if s["target_column"] == "Parch" and s["row_number"] == 26)
    parch14_init = next(s for s in anom1 if s["target_column"] == "Parch" and s["row_number"] == 14)
    assert parch14_init["evidence"]["selected_method"] == "Isolation Forest"

    # Mark Parch row 26 as verified, and dismiss row 35 SibSp (if present) to ensure neither reopens
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{parch26['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200
    other_sugg = next((s for s in anom1 if s["row_number"] not in (14, 26)), None)
    if other_sugg:
        assert client.post(
            f"/api/analysis/{run_id}/anomalies/{other_sugg['id']}/action",
            json={"action": "dismiss"},
        ).status_code == 200

    # Simulate Parch row 14 having been absent from initial AgentFinding & CorrectionSuggestion
    # (e.g. excluded by initial top-100 cap before imputation shifted Isolation Forest ranking)
    db = next(client.app.dependency_overrides[get_db]())
    try:
        db.query(CorrectionSuggestion).filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.target_column == "Parch",
            CorrectionSuggestion.row_number == 14,
        ).delete(synchronize_session=False)
        db.query(AgentFinding).filter(
            AgentFinding.analysis_run_id == run_id,
            AgentFinding.agent_name == "anomaly",
            AgentFinding.column_name == "Parch",
            AgentFinding.row_number == 14,
        ).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()

    # Apply ONLY Missing Values (keep Missing Values behavior unchanged)
    missing_ids = [s["id"] for s in res1["suggestions"] if s["issue_category"] == "missing_value"]
    assert len(missing_ids) >= 10
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": missing_ids, "decision": "approved"},
    ).status_code == 200
    app_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert app_res.status_code == 200, app_res.text

    val_rep = app_res.json()["cleaned_export"]["validation_report"]
    parch14_rem = [
        item
        for item in val_rep["issues_remaining"]
        if item.get("issue_type") == "statistical_anomaly"
        and item.get("column_name") == "Parch"
        and item.get("row_number") == 14
    ]
    assert len(parch14_rem) == 1, f"Expected Parch row 14 in issues_remaining, got {val_rep['issues_remaining']}"
    rem_item = parch14_rem[0]
    assert "(Isolation Forest)" in rem_item["title"]
    assert rem_item["details"]["selected_method"] == "Isolation Forest"
    expected_score = rem_item["details"]["anomaly_score"]

    # Fetch Anomalies tab via /results and /suggestions -> Parch row 14 must be visible & actionable!
    after_res = client.get(f"/api/analysis/{run_id}/results").json()
    tab_anoms = [s for s in after_res["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    api_anoms = client.get(
        f"/api/analysis/{run_id}/suggestions",
        params={"category": "statistical_anomaly"},
    ).json()
    assert len(tab_anoms) == len(api_anoms)

    # Zero duplicate (row_number, target_column) keys
    tab_keys = [(s["row_number"], s["target_column"]) for s in tab_anoms]
    assert len(tab_keys) == len(set(tab_keys))

    parch14_card = next(
        (s for s in tab_anoms if s["target_column"] == "Parch" and s["row_number"] == 14),
        None,
    )
    assert parch14_card is not None, "Parch row 14 missing from Anomalies tab!"
    assert parch14_card["status"] == "pending"
    assert parch14_card["original_value"] == "5"
    assert parch14_card["severity"] == rem_item["severity"]
    assert parch14_card["evidence"]["selected_method"] == "Isolation Forest"
    assert parch14_card["evidence"]["detection_method"] == "Isolation Forest"
    assert parch14_card["evidence"]["reference_values"]["anomaly_score"] == expected_score
    assert parch14_card["evidence"]["reference_values"]["robust_z_score"] > 0
    assert parch14_card["evidence"]["calculation"]
    assert parch14_card["explanation"]

    # Corresponding AgentFinding also exists so findings & actions stay consistent
    assert any(
        f["agent_name"] == "anomaly" and f["column_name"] == "Parch" and f["row_number"] == 14
        for f in after_res["findings"]
    )

    # Previously verified/dismissed findings must NOT be reopened; Missing Values remain applied
    parch26_after = next(s for s in tab_anoms if s["target_column"] == "Parch" and s["row_number"] == 26)
    assert parch26_after["status"] == "verified"
    if other_sugg:
        other_after = next(s for s in tab_anoms if s["id"] == other_sugg["id"])
        assert other_after["status"] == "dismissed"
    missing_after = [s for s in after_res["suggestions"] if s["issue_category"] == "missing_value"]
    assert all(s["status"] == "applied" for s in missing_after)

    # Repeated GET does not create duplicate suggestions
    res_again = client.get(f"/api/analysis/{run_id}/results").json()
    tab_anoms_again = [s for s in res_again["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert len(tab_anoms_again) == len(tab_anoms)

    # Parch row 14 card is fully actionable (verify_keep + Apply Changes moves it out of Confirmed Issues Remaining)
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{parch14_card['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200
    re_val = client.post(
        f"/api/analysis/{run_id}/apply-corrections",
        json={"include_anomaly_reviews": True},
    ).json()["cleaned_export"]["validation_report"]
    assert not any(
        x.get("column_name") == "Parch" and x.get("row_number") == 14
        for x in re_val["issues_remaining"]
    )

    # Legacy validation_report without `details` also backfills cleanly without duplicates
    db = next(client.app.dependency_overrides[get_db]())
    try:
        db.query(CorrectionSuggestion).filter(
            CorrectionSuggestion.analysis_run_id == run_id,
            CorrectionSuggestion.issue_category == "statistical_anomaly",
            CorrectionSuggestion.target_column == "Parch",
            CorrectionSuggestion.row_number == 14,
        ).delete(synchronize_session=False)
        db.query(AgentFinding).filter(
            AgentFinding.analysis_run_id == run_id,
            AgentFinding.agent_name == "anomaly",
            AgentFinding.column_name == "Parch",
            AgentFinding.row_number == 14,
        ).delete(synchronize_session=False)
        exp = (
            db.query(CleanedDatasetExport)
            .filter(CleanedDatasetExport.analysis_run_id == run_id)
            .first()
        )
        vr_copy = dict(exp.validation_report or {})
        vr_copy["issues_remaining"] = [
            {
                "title": "Statistical outlier in 'Parch' at row 14 (Isolation Forest)",
                "issue_type": "statistical_anomaly",
                "column_name": "Parch",
                "row_number": 14,
                "observed_value": "5",
                "severity": "Medium",
                "affected_count": 1,
            }
        ]
        exp.validation_report = vr_copy
        # Also clear row 14 from history to simulate unreviewed legacy export
        from app.models.analysis import AnalysisRun
        run_obj = db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()
        run_obj.corrected_cells_history = [
            h for h in (run_obj.corrected_cells_history or [])
            if not (h.get("column") == "Parch" and h.get("row_number") == 14)
        ]
        db.commit()
    finally:
        db.close()

    legacy_res = client.get(f"/api/analysis/{run_id}/suggestions", params={"category": "statistical_anomaly"}).json()
    legacy_p14 = [s for s in legacy_res if s["target_column"] == "Parch" and s["row_number"] == 14]
    assert len(legacy_p14) == 1
    assert legacy_p14[0]["status"] == "pending"
    assert legacy_p14[0]["evidence"]["selected_method"] == "Isolation Forest"
    assert legacy_p14[0]["original_value"] == "5"
