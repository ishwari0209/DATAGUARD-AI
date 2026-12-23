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
def bulk_anom_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-bulk-anom", "email": "bulkanom@dataguard.ai", "name": "Bulk Anomaly User"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def _create_multi_anomaly_run(client: TestClient) -> tuple[int, int, bytes, list[dict]]:
    # 4 clear numerical anomalies across separate rows/columns:
    # row 11 age=140, row 12 salary=450000, row 13 bonus=95000, row 14 commission=88000
    df = pd.DataFrame(
        {
            "age": [28, 29, 30, 31, 27, 29, 30, 28, 31, 30, 140, 29, 30, 28],
            "salary": [50000, 52000, 51000, 49000, 53000, 50500, 51500, 50000, 52500, 51000, 52000, 450000, 51000, 50500],
            "bonus": [2000, 2100, 2050, 1950, 2200, 2000, 2150, 2050, 2100, 2000, 2100, 2050, 95000, 2050],
            "commission": [500, 520, 510, 490, 530, 505, 515, 500, 525, 510, 510, 520, 505, 88000],
        }
    )
    raw_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("bulk_anomalies.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    results = client.get(f"/api/analysis/{run_id}/results").json()
    anoms = [s for s in results["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert len(anoms) >= 4
    return dataset_id, run_id, raw_bytes, anoms


def test_bulk_verify_keep_dismiss_duplicate_guard_and_reevaluation(bulk_anom_client):
    client, upload_dir, cleaned_dir = bulk_anom_client
    dataset_id, run_id, raw_bytes, anoms = _create_multi_anomaly_run(client)

    age_a = next(s for s in anoms if s["target_column"] == "age" and s["original_value"] == "140")
    sal_a = next(s for s in anoms if s["target_column"] == "salary" and s["original_value"] == "450000")
    bonus_a = next(s for s in anoms if s["target_column"] == "bonus" and s["original_value"] == "95000")
    comm_a = next(s for s in anoms if s["target_column"] == "commission" and s["original_value"] == "88000")

    # Unsupported bulk actions like approve_correction are strictly forbidden (no bulk approve/apply!)
    bad_bulk_type = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={"suggestion_ids": [age_a["id"]], "action": "approve_correction"},
    )
    assert bad_bulk_type.status_code == 422

    # 1. Bulk Verify & Keep Value on age=140 and salary=450000
    vk_res = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={"suggestion_ids": [age_a["id"], sal_a["id"]], "action": "verify_keep"},
    )
    assert vk_res.status_code == 200, vk_res.text
    vk_body = vk_res.json()
    assert vk_body["succeeded_count"] == 2
    assert vk_body["failed_count"] == 0
    assert all(s["status"] == "verified" for s in vk_body["suggestions"])
    assert all(s["action_type"] == "manual_review" for s in vk_body["suggestions"])

    # Duplicate bulk Keep Value on already-verified IDs must not transition or duplicate
    dup_vk = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={"suggestion_ids": [age_a["id"], sal_a["id"]], "action": "verify_keep"},
    )
    assert dup_vk.status_code == 200
    assert dup_vk.json()["succeeded_count"] == 0
    assert dup_vk.json()["failed_count"] == 2

    # 2. Bulk Dismiss Alert on commission=88000 (single/multi bulk)
    dis_res = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={"suggestion_ids": [comm_a["id"]], "action": "dismiss"},
    )
    assert dis_res.status_code == 200, dis_res.text
    assert dis_res.json()["succeeded_count"] == 1
    assert dis_res.json()["suggestions"][0]["status"] == "dismissed"

    # Verify status persistence & pending exclusion on fresh GET
    pending_anoms = client.get(
        f"/api/analysis/{run_id}/suggestions",
        params={"status": "pending", "category": "statistical_anomaly"},
    ).json()
    pending_ids = {s["id"] for s in pending_anoms}
    assert age_a["id"] not in pending_ids
    assert sal_a["id"] not in pending_ids
    assert comm_a["id"] not in pending_ids
    assert bonus_a["id"] in pending_ids

    # 3. Existing individual propose -> approve -> apply remains intact alongside bulk actions!
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_a['id']}/action",
        json={"action": "propose_correction", "replacement_value": "2050"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{bonus_a['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200
    apply_res = client.post(f"/api/analysis/{run_id}/anomalies/{bonus_a['id']}/apply")
    assert apply_res.status_code == 200
    export_id = apply_res.json()["cleaned_export"]["id"]

    # Verify cleaned export preserved all verified/dismissed original rows (zero row deletions!) & fixed bonus
    df_clean = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert len(df_clean) == 14
    assert int(df_clean.loc[10, "age"]) == 140
    assert int(df_clean.loc[11, "salary"]) == 450000
    assert int(df_clean.loc[13, "commission"]) == 88000
    assert int(df_clean.loc[12, "bonus"]) == 2050

    # Original uploaded file stays 100% immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes

    # 4. Re-evaluation on cleaned dataset preserves bulk verified & dismissed statuses!
    re_res = client.post(f"/api/analysis/{run_id}/reanalyze-cleaned", params={"export_id": export_id})
    assert re_res.status_code == 202
    run2_id = re_res.json()["run"]["id"]

    res2 = client.get(f"/api/analysis/{run2_id}/results").json()
    anom2 = [s for s in res2["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert not any(s["status"] == "pending" for s in anom2)
    assert not any(s["target_column"] == "bonus" for s in anom2)


def test_bulk_mixed_success_and_failure_partial_results(bulk_anom_client):
    client, upload_dir, _ = bulk_anom_client
    _, run_id, raw_bytes, anoms = _create_multi_anomaly_run(client)

    age_a = next(s for s in anoms if s["target_column"] == "age" and s["original_value"] == "140")
    sal_a = next(s for s in anoms if s["target_column"] == "salary" and s["original_value"] == "450000")
    bonus_a = next(s for s in anoms if s["target_column"] == "bonus" and s["original_value"] == "95000")
    comm_a = next(s for s in anoms if s["target_column"] == "commission" and s["original_value"] == "88000")

    # Mark sal_a as applied individually, and age_a as verified individually
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{age_a['id']}/action",
        json={"action": "verify_keep"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{sal_a['id']}/action",
        json={"action": "propose_correction", "replacement_value": "51000"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{sal_a['id']}/action",
        json={"action": "approve_correction"},
    ).status_code == 200
    assert client.post(
        f"/api/analysis/{run_id}/anomalies/{sal_a['id']}/apply",
    ).status_code == 200

    # Mixed bulk request:
    # - comm_a (pending -> succeeds with dismissed)
    # - age_a (already verified -> fails)
    # - sal_a (already applied -> fails)
    # - 999999 (nonexistent in run -> fails)
    mixed_res = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={
            "suggestion_ids": [comm_a["id"], age_a["id"], sal_a["id"], 999999],
            "action": "dismiss",
        },
    )
    assert mixed_res.status_code == 200, mixed_res.text
    data = mixed_res.json()
    assert data["succeeded_count"] == 1
    assert data["failed_count"] == 3
    by_id = {r["suggestion_id"]: r for r in data["results"]}
    assert by_id[comm_a["id"]]["success"] is True
    assert by_id[comm_a["id"]]["status"] == "dismissed"
    assert by_id[age_a["id"]]["success"] is False
    assert by_id[sal_a["id"]]["success"] is False
    assert by_id[999999]["success"] is False

    # Unselected bonus_a remains untouched as pending
    fresh_bonus = next(
        s
        for s in client.get(f"/api/analysis/{run_id}/results").json()["suggestions"]
        if s["id"] == bonus_a["id"]
    )
    assert fresh_bonus["status"] == "pending"
    assert next(upload_dir.glob("*.csv")).read_bytes() == raw_bytes
