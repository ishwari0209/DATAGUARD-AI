import io
import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.agents.data_correction_agent import run_data_correction_agent
from app.agents.duplicate_agent import run_duplicate_agent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def dup_client(tmp_path, monkeypatch):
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

    claims = {"uid": "uid-dup-test", "email": "dup@dataguard.ai", "name": "Dup Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_exact_and_repeated_id_conflicting_values():
    df = pd.DataFrame(
        {
            "customer_id": [101, 102, 101, 103],
            "name": ["Alice", "Bob", "Alice", "Charlie"],
            "city": ["Pune", "Mumbai", "Pune", "Delhi"],
        }
    )
    # Exact duplicate: Row 1 and Row 3
    res = run_duplicate_agent(df)
    assert res["exact_duplicate_count"] == 1
    exact_groups = [g for g in res["duplicate_groups"] if g["duplicate_type"] == "exact_duplicate"]
    assert len(exact_groups) == 1
    assert exact_groups[0]["row_numbers"] == [1, 3]
    assert exact_groups[0]["recommended_action"] == "keep_one_remove_duplicates"
    assert exact_groups[0]["requires_manual_review"] is False

    # Repeated customer_id with conflicting city/amount must trigger manual_review
    df_conflict = pd.DataFrame(
        {
            "customer_id": [201, 202, 201],
            "name": ["Alice", "Bob", "Alice"],
            "city": ["Pune", "Delhi", "Mumbai"],
            "spend": [500, 900, 1200],
        }
    )
    res_conf = run_duplicate_agent(df_conflict)
    key_groups = [g for g in res_conf["duplicate_groups"] if g["duplicate_type"] == "key_based_duplicate"]
    assert len(key_groups) == 1
    grp = key_groups[0]
    assert grp["matching_columns"] == ["customer_id"]
    assert sorted(grp["conflicting_columns"]) == ["city", "spend"]
    assert grp["recommended_action"] == "manual_review"
    assert grp["can_safe_merge"] is False
    assert grp["requires_manual_review"] is True


def test_duplicate_emails_and_phone_normalization():
    df = pd.DataFrame(
        {
            "email": ["  Rahul@Gmail.com ", "other@x.com", "rahul@gmail.com"],
            "phone": ["+91 98765 43210", "8888811111", "98765-43210"],
            "city": ["Pune", "Mumbai", "Pune"],
        }
    )
    res = run_duplicate_agent(df)
    key_groups = [g for g in res["duplicate_groups"] if g["duplicate_type"] == "key_based_duplicate"]
    assert len(key_groups) == 1
    grp = key_groups[0]
    assert grp["row_numbers"] == [1, 3]
    assert grp["conflicting_columns"] == []


def test_fuzzy_name_case_whitespace_and_distinct_people_guard():
    # Corroborated near-duplicates: "Rahul Sharma" vs "Rahul S.", "Mumb ai" vs "Mumbai", whitespace email
    df_near = pd.DataFrame(
        {
            "customer_name": ["Rahul Sharma", "Rahul S.", "Anita Rao"],
            "email": [" rahul@gmail.com ", "rahul@gmail.com", "anita@corp.com"],
            "city": ["Mumb ai", "Mumbai", "Pune"],
        }
    )
    # Without auto email key taking precedence, test fuzzy explicitly by removing key or running explicit composite/fuzzy
    # When key_columns is restricted to ['city'] (no key collision on unique city values after typo split),
    # RapidFuzz matches customer_name + email + city!
    res_near = run_duplicate_agent(df_near, duplicate_columns=["city"], similarity_threshold=0.80)
    near_groups = [g for g in res_near["duplicate_groups"] if g["duplicate_type"] == "near_duplicate"]
    assert len(near_groups) == 1
    ng = near_groups[0]
    assert ng["row_numbers"] == [1, 2]
    assert ng["similarity_score"] >= 0.80
    assert ng["requires_manual_review"] is True
    assert ng["recommended_action"] == "manual_review"

    # Case + whitespace typo ("Pune" vs "pune", "Mumb ai" vs "Mumbai") in location/text fields
    df_city = pd.DataFrame(
        {
            "name": ["Meera Nair", "Meera Nair"],
            "city": ["Mumb ai", "Mumbai"],
            "address": ["12 MG Road", "12 mg road "],
        }
    )
    res_city = run_duplicate_agent(df_city, similarity_threshold=0.85)
    assert res_city["total_duplicate_groups"] >= 1

    # Similar/identical names belonging to DIFFERENT people must NOT be grouped or merged!
    df_distinct = pd.DataFrame(
        {
            "customer_name": ["Rahul Sharma", "Rahul Sharma"],
            "email": ["rahul.sales@acme.com", "rahul.dev@beta.org"],
            "phone": ["9811100001", "9822200002"],
            "address": ["10 Park St, Pune", "99 Brigade Rd, Bengaluru"],
        }
    )
    res_distinct = run_duplicate_agent(df_distinct, similarity_threshold=0.75)
    assert res_distinct["total_duplicate_groups"] == 0


def test_composite_key_matching_product_and_employee():
    df = pd.DataFrame(
        {
            "product_name": ["Wireless Mouse", "Mechanical Keyboard", "wireless mouse "],
            "category": ["Accessories", "Peripherals", "accessories"],
            "sku": ["WM-100", "MK-200", "wm-100"],
            "price": [999, 2999, np.nan],
        }
    )
    res = run_duplicate_agent(df, composite_columns=["product_name", "category", "sku"])
    comp_groups = [g for g in res["duplicate_groups"] if g["duplicate_type"] == "composite_key_duplicate"]
    assert len(comp_groups) == 1
    cg = comp_groups[0]
    assert cg["row_numbers"] == [1, 3]
    assert cg["matching_columns"] == ["product_name", "category", "sku"]
    assert cg["conflicting_columns"] == []
    assert cg["can_safe_merge"] is True
    assert cg["merged_preview"]["price"] == 999


def test_api_merge_conflicts_rejected_duplicates_immutability_and_validation(dup_client):
    client, upload_dir, cleaned_dir = dup_client
    raw_csv = (
        "customer_id,customer_name,email,phone,city\n"
        "101,Alice Ray,alice@x.com,+91 98765 00001,Pune\n"
        "101,Alice Ray,alice@x.com,+91 98765 00001,Pune\n"
        "102,Bob Stone,bob@x.com,,Mumbai\n"
        "102,Bob Stone,,9876500002,Mumbai\n"
        "103,Carl Vance,carl@x.com,9876500003,Delhi\n"
        "103,Carl Vance,carl@x.com,9876500003,Chennai\n"
        "104,Rahul Sharma,rahul1@a.com,9811111111,Pune\n"
        "105,Rahul Sharma,rahul2@b.com,9822222222,Kolkata\n"
    ).encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("clients.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res = client.get(f"/api/analysis/{run_id}/results").json()
    dup_suggs = [s for s in res["suggestions"] if s["issue_category"] == "duplicate"]
    groups_by_id = {s["evidence"]["group_id"]: s for s in dup_suggs}

    # Group check:
    # - Exact dup rows [1, 2]
    # - Complementary key dup rows [3, 4] (102: row 3 has email, row 4 has phone -> safe merge!)
    # - Conflicting key dup rows [5, 6] (103: Delhi vs Chennai -> conflict!)
    # - Rahul Sharma rows [7, 8] -> distinct people, zero false grouping!
    exact_sugg = next(s for s in dup_suggs if s["evidence"]["duplicate_type"] == "exact_duplicate")
    assert exact_sugg["evidence"]["row_numbers"] == [1, 2]

    comp_merge_sugg = next(
        s for s in dup_suggs
        if s["evidence"]["duplicate_type"] == "key_based_duplicate" and s["evidence"]["can_safe_merge"] is True
    )
    assert sorted(comp_merge_sugg["evidence"]["row_numbers"]) == [3, 4]

    conflict_sugg = next(
        s for s in dup_suggs
        if s["evidence"]["duplicate_type"] == "key_based_duplicate" and "city" in s["evidence"]["conflicting_columns"]
    )
    assert sorted(conflict_sugg["evidence"]["row_numbers"]) == [5, 6]
    assert conflict_sugg["action_type"] == "manual_review"

    # Attempt unsafe auto-merge on conflicting group -> must fail with 400
    bad_merge = client.post(
        f"/api/analysis/{run_id}/duplicates/{conflict_sugg['evidence']['group_id']}/action",
        json={"action": "merge_records"},
    )
    assert bad_merge.status_code == 400

    # Mark conflicting group as not duplicate (rejected) -> keeps both rows [5, 6] untouched
    reject_res = client.post(
        f"/api/analysis/{run_id}/duplicates/{conflict_sugg['evidence']['group_id']}/action",
        json={"action": "mark_not_duplicate", "notes": "Two distinct branch offices"},
    )
    assert reject_res.status_code == 200
    assert reject_res.json()["suggestion"]["status"] == "rejected"

    # Approve exact duplicate removal + complementary safe merge
    assert client.post(f"/api/suggestions/{exact_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200
    merge_act = client.post(
        f"/api/analysis/{run_id}/duplicates/{comp_merge_sugg['evidence']['group_id']}/action",
        json={"action": "merge_records", "primary_row": 3},
    )
    assert merge_act.status_code == 200

    # Apply approved duplicate actions onto separate cleaned export
    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    cleaned_export = apply_res.json()["cleaned_export"]
    v_report = cleaned_export["validation_report"]
    assert v_report["auto_correction_cycle_triggered"] is False

    cleaned_path = next(cleaned_dir.glob("*.csv"))
    df_clean = pd.read_csv(cleaned_path)
    # 8 rows minus 1 exact copy (Row 2) minus 1 merged row (Row 4) = 6 rows
    assert len(df_clean) == 6
    # Merged row 102 retains BOTH email (from Row 3) AND phone (recovered from Row 4)!
    bob_row = df_clean[df_clean["customer_id"] == 102].iloc[0]
    assert bob_row["email"] == "bob@x.com"
    assert str(int(bob_row["phone"])) == "9876500002"
    # Rejected group 103 keeps BOTH Delhi and Chennai rows intact!
    assert len(df_clean[df_clean["customer_id"] == 103]) == 2
    # Distinct Rahul Sharma rows remain intact!
    assert len(df_clean[df_clean["customer_name"] == "Rahul Sharma"]) == 2

    # Interactive rescan endpoint on composite keys
    rescan = client.post(
        f"/api/analysis/{run_id}/duplicates/rescan",
        json={
            "key_columns": ["email"],
            "composite_key_columns": ["customer_name", "city"],
            "similarity_threshold": 0.88,
        },
    )
    assert rescan.status_code == 200
    assert rescan.json()["duplicate_overview"]["similarity_threshold"] == 0.88

    # Original uploaded file strictly immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes


def test_grouping_columns_not_classified_as_unique_duplicates_and_potential_conflict() -> None:
    """Grouping columns like speaker_id, category, and group_id must not trigger key_based_duplicate."""
    df_audio_meta = pd.DataFrame(
        [
            {
                "record_id": "rec_001",
                "speaker_id": "spk_42",
                "category": "greeting",
                "group_id": "grp_a",
                "audio_path": "clips/spk42_01.wav",
                "language": "en",
            },
            {
                "record_id": "rec_002",
                "speaker_id": "spk_42",
                "category": "greeting",
                "group_id": "grp_a",
                "audio_path": "clips/spk42_02.wav",
                "language": "en",
            },
            {
                "record_id": "rec_003",
                "speaker_id": "spk_42",
                "category": "question",
                "group_id": "grp_a",
                "audio_path": "clips/spk42_03.wav",
                "language": "fr",
            },
        ]
    )
    res_default = run_duplicate_agent(df_audio_meta)
    assert res_default["duplicate_groups"] == []
    assert res_default["exact_duplicate_count"] == 0
    assert res_default["key_duplicate_count"] == 0

    # If explicitly asked to inspect a grouping column, collisions across distinct records become potential_key_conflict
    res_explicit = run_duplicate_agent(df_audio_meta, duplicate_columns=["speaker_id"])
    groups = res_explicit["duplicate_groups"]
    assert len(groups) == 1
    assert groups[0]["duplicate_type"] == "potential_key_conflict"
    assert groups[0]["recommended_action"] == "manual_review"
    action_keys = [a["key"] for a in groups[0]["available_actions"]]
    assert "keep_one_remove_duplicates" not in action_keys
    assert "dismiss_issue" in action_keys


def test_duplicate_removal_followed_by_anomaly_review_apply_keeps_zero_duplicates(dup_client):
    """
    Exact reproduction of Run #55 bug:
    - Dataset has 3 exact duplicate rows across 2 groups + an extreme numerical outlier.
    - Batch 1 applies both duplicate removals (dropping 3 rows).
    - Batch 2 verifies the anomaly and refreshes cleaned validation (`include_anomaly_reviews=True`).
    Post-Correction Validation MUST validate the deduplicated export (not fall back to original rows),
    keeping remaining duplicates = 0, uniqueness = 100.0, and total_rows aligned with disk CSV.
    """
    client, upload_dir, cleaned_dir = dup_client

    rows = [
        "sepal_length,sepal_width,petal_length,petal_width,species",
        "5.1,3.5,1.4,0.2,setosa",
        "4.9,3.1,1.5,0.1,setosa",  # row 2 -> canonical for group 1
        "4.7,3.2,1.3,0.2,setosa",
        "4.9,3.1,1.5,0.1,setosa",  # row 4 -> exact dup of row 2
        "4.9,3.1,1.5,0.1,setosa",  # row 5 -> exact dup of row 2
        "5.0,3.6,1.4,0.2,setosa",
        "5.4,3.9,1.7,0.4,setosa",
        "5.8,2.7,5.1,1.9,virginica",  # row 8 -> canonical for group 2
        "5.8,2.7,5.1,1.9,virginica",  # row 9 -> exact dup of row 8
        "5.2,3.4,1.4,0.2,setosa",
        "5.5,3.5,1.3,0.2,setosa",
        "6.0,4.8,1.6,0.2,setosa",     # row 12 -> extreme sepal_width anomaly
    ]
    raw_csv = ("\n".join(rows) + "\n").encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("iris_dups.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    dup_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "duplicate"]
    anom_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert len(dup_suggs) == 2
    assert len(anom_suggs) >= 1

    # Batch 1: Approve & apply both duplicate groups (drops 3 redundant rows: 12 -> 9 rows)
    for ds in dup_suggs:
        assert client.post(f"/api/suggestions/{ds['id']}/decision", json={"decision": "approved"}).status_code == 200

    apply1 = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply1.status_code == 200, apply1.text
    exp1 = apply1.json()["cleaned_export"]
    assert exp1["total_rows"] == 9
    v1 = exp1["validation_report"]
    assert v1["duplicate_validation"]["resolved_duplicate_groups"] == 2
    assert v1["duplicate_validation"]["resolved_duplicate_rows"] == 3
    assert v1["duplicate_validation"]["remaining_exact_duplicate_groups"] == 0
    assert v1["duplicate_validation"]["remaining_exact_duplicate_rows"] == 0
    assert v1["updated_score"]["uniqueness_score"] == 100.0

    # Batch 2: Verify anomalies and apply review refresh (`include_anomaly_reviews=True`)
    bulk = client.post(
        f"/api/analysis/{run_id}/anomalies/bulk-action",
        json={"suggestion_ids": [a["id"] for a in anom_suggs], "action": "verify_keep"},
    )
    assert bulk.status_code == 200, bulk.text

    apply2 = client.post(
        f"/api/analysis/{run_id}/apply-corrections",
        json={"include_anomaly_reviews": True},
    )
    assert apply2.status_code == 200, apply2.text
    exp2 = apply2.json()["cleaned_export"]
    v2 = exp2["validation_report"]

    # Must stay 9 rows with 0 duplicate findings remaining!
    assert exp2["total_rows"] == 9
    assert v2["confirmed_issues_remaining_count"] == 0
    assert v2["duplicate_validation"]["remaining_exact_duplicate_groups"] == 0
    assert v2["duplicate_validation"]["remaining_exact_duplicate_rows"] == 0
    assert v2["duplicate_validation"]["remaining_unresolved_groups"] == 0
    assert v2["updated_score"]["uniqueness_score"] == 100.0

    # Duplicate Overview in active run results must reflect 0 remaining duplicates
    res_after = client.get(f"/api/analysis/{run_id}/results").json()
    dup_ov = res_after["summary_report"]["duplicate_overview"]
    assert dup_ov["exact_duplicate_count"] == 0
    assert dup_ov["exact_duplicate_groups"] == 0
    assert dup_ov["resolved_duplicate_groups"] == 2
    assert dup_ov["resolved_duplicate_rows"] == 3

    # Duplicate rescan on run must also see the cleaned export (0 duplicates)
    rescan = client.post(f"/api/analysis/{run_id}/duplicates/rescan", json={})
    assert rescan.status_code == 200
    assert rescan.json()["duplicate_overview"]["total_duplicate_groups"] == 0


def test_partial_duplicate_removal_row_shift_and_reanalysis_consistency(dup_client):
    """
    Verify:
    - Applying 1 of 2 duplicate groups resolves 1 group / 2 rows and leaves 1 group / 1 row remaining.
    - Subsequent missing-value correction at a post-drop row applies cleanly at the shifted row index.
    - Re-analyzing the cleaned dataset surfaces the remaining duplicate group in Duplicate Review
      even when its sequential group ID becomes EXACT-001.
    """
    client, _upload_dir, cleaned_dir = dup_client

    rows = [
        "id,item,price",
        "1,Alpha,100",
        "2,Beta,200",
        "1,Alpha,100",  # row 3 -> dup of row 1 (EXACT-001)
        "1,Alpha,100",  # row 4 -> dup of row 1 (EXACT-001)
        "3,Gamma,300",
        "3,Gamma,300",  # row 6 -> dup of row 5 (EXACT-002)
        "4,Delta,400",
        "5,Epsilon,",   # row 8 -> missing price after dropped rows!
    ]
    raw_csv = ("\n".join(rows) + "\n").encode("utf-8")

    up = client.post("/api/datasets/upload", files={"file": ("orders.csv", io.BytesIO(raw_csv), "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]

    res1 = client.get(f"/api/analysis/{run_id}/results").json()
    dup_suggs = sorted(
        [s for s in res1["suggestions"] if s["issue_category"] == "duplicate"],
        key=lambda x: x["evidence"]["group_id"],
    )
    missing_suggs = [s for s in res1["suggestions"] if s["issue_category"] == "missing_value"]
    assert len(dup_suggs) == 2
    assert len(missing_suggs) == 1

    # Batch 1: Approve & apply ONLY EXACT-001 (drops rows 3 & 4 -> 8 rows become 6 rows)
    assert client.post(f"/api/suggestions/{dup_suggs[0]['id']}/decision", json={"decision": "approved"}).status_code == 200
    apply1 = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply1.status_code == 200
    exp1 = apply1.json()["cleaned_export"]
    assert exp1["total_rows"] == 6
    dv1 = exp1["validation_report"]["duplicate_validation"]
    assert dv1["resolved_duplicate_groups"] == 1
    assert dv1["resolved_duplicate_rows"] == 2
    assert dv1["remaining_exact_duplicate_groups"] == 1
    assert dv1["remaining_exact_duplicate_rows"] == 1

    # Batch 2: Approve & apply missing price at original row 8 (now shifted to row 6!)
    assert client.post(f"/api/suggestions/{missing_suggs[0]['id']}/decision", json={"decision": "approved"}).status_code == 200
    apply2 = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply2.status_code == 200
    exp2 = apply2.json()["cleaned_export"]
    assert exp2["total_rows"] == 6
    df_clean = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert not df_clean["price"].isna().any()

    # Re-analyze cleaned dataset -> must detect the 1 remaining duplicate group (even though sequential ID is EXACT-001!)
    re_res = client.post(f"/api/analysis/{run_id}/reanalyze-cleaned", params={"export_id": exp2["id"]})
    assert re_res.status_code == 202
    run2_id = re_res.json()["run"]["id"]
    res2 = client.get(f"/api/analysis/{run2_id}/results").json()
    dup_suggs_2 = [s for s in res2["suggestions"] if s["issue_category"] == "duplicate"]
    assert len(dup_suggs_2) == 1
    assert dup_suggs_2[0]["evidence"]["group_id"] == "EXACT-001"
    assert sorted(dup_suggs_2[0]["evidence"]["row_numbers"]) == [3, 4]
