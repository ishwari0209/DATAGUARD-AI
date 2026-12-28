"""Phase 2 & Phase 3 regression tests: Correction Safety, Duplicate-Aware Stats, and Completed-Run Evaluation Architecture."""

from __future__ import annotations

import io
import json
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.agents.duplicate_agent import run_duplicate_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.missing_value_agent import run_missing_value_agent
from app.agents.supervisor_agent import run_analysis_workflow
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.models.analysis import AnalysisRun, CleanedDatasetExport, CorrectionSuggestion
from app.models.evaluation import EvaluationRun


@pytest.fixture()
def p23_env(tmp_path, monkeypatch):
    dirs = {}
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
        ("text", "TEXT_UPLOAD_DIR"),
        ("conv", "CONVERSATION_UPLOAD_DIR"),
        ("image", "IMAGE_UPLOAD_DIR"),
        ("thumb", "IMAGE_THUMBNAIL_DIR"),
        ("audio", "AUDIO_UPLOAD_DIR"),
        ("pending", "PENDING_UPLOAD_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_name, str(d))
        dirs[key] = d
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

    claims = {"uid": "uid-p23-alice", "email": "alice.p23@dataguard.ai", "name": "Alice P23"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client, TestingSessionLocal, claims, dirs

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


# =============================================================================
# PHASE 2 TESTS: Correction Safety, Duplicate-Aware Stats, Negative Salary, Categorical Approval
# =============================================================================


def test_p2_manual_review_not_blindly_applied_and_negative_salary_safe(p23_env):
    client, SessionLocal, _, _ = p23_env

    # Employee dataset:
    # - Missing age (estimated mean/median -> must NOT auto-apply!)
    # - Negative salary (-55000 -> must NOT convert to 55000 or median under safe_auto!)
    # - Uncertain categorical typo "Nashikk" & variant "Human Res" -> must NOT auto-replace!
    # - Deterministic formatting " pUne " -> "Pune" and exact duplicate Row 6 -> safe_auto eligible!
    clean_csv = (
        "record_id,name,age,city,department,salary\n"
        "1,Aarav,22,Nashik,IT,45000\n"
        "2,Diya,24,Mumbai,HR,52000\n"
        "3,Kabir,29,Delhi,Finance,61000\n"
        "4,Meera,26,Nashik,IT,48000\n"
        "5,Anaya,27,Pune,HR,55000\n"
        "6,Tara,30,Pune,Sales,56000\n"
    ).encode("utf-8")
    corr_csv = (
        "record_id,name,age,city,department,salary\n"
        "1,Aarav,22,Nashik,IT,45000\n"
        "2,Diya,,Mumbai,HR,52000\n"
        "3,Kabir,29,Delhi,Finance,-55000\n"
        "4,Meera,26,Nashikk,IT,48000\n"
        "5,Anaya,27, pUne ,Human Res,55000\n"
        "6,Tara,30,Pune,Sales,56000\n"
        "1,Aarav,22,Nashik,IT,45000\n"
    ).encode("utf-8")

    # Direct agent check: negative salary must be manual_review, never auto replace_value with abs() or median
    corr_df = pd.read_csv(io.BytesIO(corr_csv))
    inv = run_invalid_value_agent(corr_df)
    sal_finding = next(f for f in inv["invalid_findings"] if f["column_name"] == "salary")
    assert sal_finding["original_value"] == "-55000"
    assert sal_finding["suggested_strategy"] == "manual_review"
    assert sal_finding["requires_manual_review"] is True
    assert sal_finding["suggested_value"] != "55000"

    b_res = client.post(
        "/api/evaluation/benchmark/upload",
        data={
            "name": "Phase2 Safety Bench",
            "annotations_json": json.dumps(
                [
                    {"error_type": "missing_value", "row_number": 2, "field_name": "age", "expected_value": "24"},
                    {"error_type": "invalid_value", "row_number": 3, "field_name": "salary", "expected_value": "61000"},
                    {"error_type": "invalid_value", "row_number": 4, "field_name": "city", "expected_value": "Nashik"},
                    {"error_type": "formatting_inconsistency", "row_number": 5, "field_name": "city", "expected_value": "Pune"},
                    {"error_type": "invalid_value", "row_number": 5, "field_name": "department", "expected_value": "HR"},
                    {"error_type": "duplicate", "row_number": 7, "duplicate_group_rows": [1, 7], "primary_row": 1},
                ]
            ),
        },
        files={
            "clean_file": ("clean.csv", io.BytesIO(clean_csv), "text/csv"),
            "corrupted_file": ("corr.csv", io.BytesIO(corr_csv), "text/csv"),
        },
    )
    assert b_res.status_code == 201, b_res.text
    bench_id = b_res.json()["benchmark"]["id"]

    ev = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "auto_apply_mode": "safe_auto"},
    )
    assert ev.status_code == 201, ev.text
    data = ev.json()

    # Under safe_auto: ONLY deterministic safe fixes (row 5 whitespace formatting + row 6 duplicate) apply!
    # Uncertain suggestions (age, salary=-55000, Nashikk, Human Res) MUST stay pending & unresolved with populated corrupted_value!
    corr_m = data["correction_metrics"]
    assert corr_m["total_applied_corrections"] == 2
    assert corr_m["correct_corrections"] == 2
    assert corr_m["correction_accuracy"] == 100.0
    assert data["preservation_metrics"]["preservation_rate"] == 100.0

    with SessionLocal() as db:
        suggs = db.query(CorrectionSuggestion).filter(CorrectionSuggestion.analysis_run_id == data["analysis_run_id"]).all()
        by_cat = {(s.issue_category, s.target_column): s for s in suggs}
        assert by_cat[("missing_value", "age")].status == "pending"
        assert by_cat[("confirmed_rule_violation", "salary")].status == "pending"
        assert by_cat[("confirmed_rule_violation", "city")].status == "pending"
        assert by_cat[("duplicate", None)].status == "applied"
        assert by_cat[("formatting_inconsistency", "city")].status == "applied"

    unresolved_map = {(u.get("row_number"), u.get("column_name")): u for u in corr_m["unresolved_errors"]}
    assert unresolved_map[(3, "salary")]["corrupted_value"] == "-55000"
    assert unresolved_map[(2, "age")]["corrupted_value"] == "[null]"


def test_p2_duplicate_aware_statistics_and_deterministic_source_recovery():
    # Exact duplicate copy (row 5 copies row 1 score=100) must NOT bias missing-value mean/median!
    # Genuine unique rows: [10, 20, 30, 100] -> without dup mean=40, median=25. With dup [100,10,20,30,100] mean=52, median=30!
    df = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4", "C1", "C2"],
            "score": [100, 10, 20, 30, 100, None],
            "email": ["c1@x.com", "c2@x.com", "c3@x.com", "c4@x.com", "c1@x.com", None],
        }
    )
    dup_rep = run_duplicate_agent(df)
    mv_rep = run_missing_value_agent(df, duplicate_report=dup_rep)
    stats = {c["column"]: c for c in mv_rep["column_stats"]}

    # Redundant duplicate row 5 excluded from score reference stats -> mean([100,10,20,30]) = 40, not 52!
    assert stats["score"]["supporting_stats"]["mean"] == 40.0
    assert stats["score"]["supporting_stats"]["median"] == 25.0
    assert stats["score"]["supporting_stats"]["excluded_duplicate_rows_count"] == 1
    assert stats["score"]["supporting_stats"]["strategy_kind"] == "statistical_estimation"
    assert stats["score"]["supporting_stats"]["expected_dtype"] == "integer"
    assert stats["score"]["requires_manual_review"] is True

    # Deterministic 1-to-1 source recovery on email from matching customer_id="C2"
    assert stats["email"]["recommended_method"] == "source_recovery"
    assert stats["email"]["proposed_value"] == "c2@x.com"
    assert stats["email"]["supporting_stats"]["strategy_kind"] == "deterministic_recovery"
    assert stats["email"]["requires_manual_review"] is False


# =============================================================================
# PHASE 3 TESTS: Completed-Run Read-Only Evaluation Architecture
# =============================================================================


def test_p3_completed_run_evaluation_no_rerun_no_mutation_across_full_workflow(p23_env, monkeypatch):
    client, SessionLocal, claims, dirs = p23_env

    clean_csv = (
        "record_id,name,age,city,department,salary\n"
        "1,Aarav,22,Pune,IT,45000\n"
        "2,Diya,24,Mumbai,HR,52000\n"
        "3,Kabir,29,Delhi,Finance,61000\n"
        "4,Meera,26,Nashik,IT,48000\n"
        "5,Ishaan,31,Kolhapur,Sales,57000\n"
        "6,Anaya,27,Nagpur,HR,50000\n"
        "7,Rohan,35,Pune,Finance,72000\n"
        "8,Sara,23,Mumbai,Sales,46000\n"
        "9,Vivaan,28,Delhi,IT,55000\n"
        "10,Tara,30,Nashik,Finance,64000\n"
    ).encode("utf-8")

    corrupted_csv = (
        "record_id,name,age,city,department,salary\n"
        "1,Aarav,22.0,Pune,IT,45000\n"
        "2,Diya,,Mumbai,HR,52000\n"
        "3,Kabir,29.0,Delhi,Finance,61000\n"
        "4,Meera,26.0,Nashikk,IT,48000\n"
        "5,Ishaan,31.0,Kolhapur,Sales,57000\n"
        "6,Anaya,27.0,Nagpur,Human Res,50000\n"
        "7,Rohan,35.0,Pune,Finance,72000\n"
        "8,Sara,23.0,Mumbai,Sales,46000\n"
        "9,Vivaan,28.0,Delhi,IT,-55000\n"
        "10,Tara,30.0,Nashik,Finance,64000\n"
        "7,Rohan,35.0,Pune,Finance,72000\n"
    ).encode("utf-8")

    annotations = [
        {"error_type": "missing_value", "record_id": "2", "row_number": 2, "field_name": "age", "expected_value": "24"},
        {"error_type": "invalid_value", "record_id": "4", "row_number": 4, "field_name": "city", "expected_value": "Nashik"},
        {"error_type": "invalid_value", "record_id": "6", "row_number": 6, "field_name": "department", "expected_value": "HR"},
        {"error_type": "invalid_value", "record_id": "9", "row_number": 9, "field_name": "salary", "expected_value": "55000"},
        {"error_type": "duplicate", "record_id": "7", "row_number": 11},
    ]

    # STEP 1: Upload dataset
    up = client.post("/api/datasets/upload", files={"file": ("emp_corrupted.csv", io.BytesIO(corrupted_csv), "text/csv")})
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    # STEP 2: Normal pipeline execution
    an = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert an.status_code == 202, an.text
    run_id = an.json()["run"]["id"]

    res_resp = client.get(f"/api/analysis/{run_id}/results")
    assert res_resp.status_code == 200
    suggestions = res_resp.json()["suggestions"]

    # STEP 3 & 4: User rejects uncertain age median guess (28 != 24), provides human fixes for city/dept/salary,
    # and approves duplicate removal -> proves approval_rate (80%) stays distinct from correction_accuracy (100%)!
    invalid_edits = {
        ("confirmed_rule_violation", "city"): "Nashik",
        ("confirmed_rule_violation", "department"): "HR",
        ("confirmed_rule_violation", "salary"): "55000",
    }
    for s in suggestions:
        key = (s["issue_category"], s.get("target_column"))
        if key in invalid_edits:
            act_r = client.post(
                f"/api/analysis/{run_id}/invalid-values/{s['id']}/action",
                json={"action": "replace_value", "custom_value": invalid_edits[key]},
            )
            assert act_r.status_code == 200, act_r.text
        elif key == ("missing_value", "age"):
            dec = client.post(f"/api/suggestions/{s['id']}/decision", json={"decision": "rejected"})
            assert dec.status_code == 200, dec.text
        else:
            dec = client.post(f"/api/suggestions/{s['id']}/decision", json={"decision": "approved"})
            assert dec.status_code == 200, dec.text

    app_r = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert app_r.status_code == 200, app_r.text
    export_id = app_r.json()["cleaned_export"]["id"]

    # Upload clean reference benchmark
    bench_r = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Employee Clean Ref", "annotations_json": json.dumps(annotations)},
        files={
            "clean_file": ("clean.csv", io.BytesIO(clean_csv), "text/csv"),
            "corrupted_file": ("corr.csv", io.BytesIO(corrupted_csv), "text/csv"),
        },
    )
    assert bench_r.status_code == 201
    bench_id = bench_r.json()["benchmark"]["id"]

    # Verify /completed-runs endpoint lists this run & its actual CleanedExport
    cr_list = client.get("/api/evaluation/completed-runs")
    assert cr_list.status_code == 200
    cr_items = cr_list.json()
    assert len(cr_items) == 1
    assert cr_items[0]["analysis_run_id"] == run_id
    assert cr_items[0]["cleaned_exports"][0]["id"] == export_id
    assert cr_items[0]["has_execution_metrics"] is True

    # STEP 5: Strictly forbid any agent rerun or suggestion generation or apply during Evaluation!
    monkeypatch.setattr(
        "app.agents.supervisor_agent.run_analysis_workflow",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must NOT rerun workflow in Phase 3 evaluation!")),
    )
    monkeypatch.setattr(
        "app.evaluation.adapters.TabularEvaluationAdapter.execute",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must NOT run adapter in completed_run evaluation!")),
    )
    monkeypatch.setattr(
        "app.evaluation.evaluation_engine._apply_suggestions_core",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Must NOT apply corrections during evaluation!")),
    )

    with SessionLocal() as db:
        sugg_cnt_before = db.query(CorrectionSuggestion).count()
        exp_cnt_before = db.query(CleanedDatasetExport).count()

    ev = client.post(
        "/api/evaluation/run",
        json={
            "analysis_run_id": run_id,
            "cleaned_export_id": export_id,
            "benchmark_id": bench_id,
            "dataset_id": dataset_id,
            "source_dataset_type": "tabular",
        },
    )
    assert ev.status_code == 201, ev.text
    rep = ev.json()

    # Confirm DB suggestions and cleaned exports did NOT grow (no new suggestions or exports created!)
    with SessionLocal() as db:
        assert db.query(CorrectionSuggestion).count() == sugg_cnt_before
        assert db.query(CleanedDatasetExport).count() == exp_cnt_before

    assert rep["evaluation_mode"] == "completed_run"
    assert rep["source_analysis_run_id"] == run_id
    assert rep["source_cleaned_export_id"] == export_id

    # Stored detections yield P=1.0, R=1.0, F1=1.0; 4/4 applied fixes are 100% accurate while 1/5 (age) stays rejected/unresolved!
    det = rep["detection_metrics"]
    assert det["overall"]["tp"] == 5 and det["overall"]["fp"] == 0 and det["overall"]["fn"] == 0
    assert det["overall"]["precision"] == 1.0 and det["overall"]["recall"] == 1.0

    corr = rep["correction_metrics"]
    assert corr["available"] is True
    assert corr["correction_accuracy"] == 100.0
    assert corr["correct_corrections"] == 4
    assert corr["unresolved_errors_count"] == 1
    assert corr["approval_rate_pct"] == 80.0
    assert rep["preservation_metrics"]["preservation_rate"] == 100.0

    # Real persisted efficiency telemetry (measured_live=False, telemetry_source="persisted_run")
    eff = rep["efficiency_metrics"]
    assert eff["available"] is True
    assert eff["measured_live"] is False
    assert eff["telemetry_source"] == "persisted_run"
    assert eff["total_processing_time_ms"] > 0
    assert len(eff["agent_timings"]) >= 5


def test_p3_validation_guards_ownership_status_missing_outputs_and_text_completed_run(p23_env):
    client, SessionLocal, claims, _ = p23_env

    # Create tabular dataset + incomplete (pending) run
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("small.csv", io.BytesIO(b"a,b\n1,2\n3,4\n"), "text/csv")},
    )
    ds_id = up.json()["dataset"]["id"]

    with SessionLocal() as db:
        from app.models.dataset import Dataset
        ds = db.query(Dataset).filter(Dataset.id == ds_id).first()
        pending_run = AnalysisRun(
            dataset_id=ds.id,
            user_id=ds.user_id,
            status="running",
            current_stage="missing_value_agent",
        )
        empty_completed = AnalysisRun(
            dataset_id=ds.id,
            user_id=ds.user_id,
            status="completed",
            current_stage="completed",
            agent_states={},
            summary_report={},
        )
        db.add_all([pending_run, empty_completed])
        db.commit()
        db.refresh(pending_run)
        db.refresh(empty_completed)
        pending_id = pending_run.id
        empty_comp_id = empty_completed.id

    # Non-completed run rejected clearly
    r_pend = client.post("/api/evaluation/run", json={"analysis_run_id": pending_id, "source_dataset_type": "tabular"})
    assert r_pend.status_code == 400
    assert "Only completed" in r_pend.json()["detail"]

    # Completed run with missing outputs rejected clearly
    r_empty = client.post("/api/evaluation/run", json={"analysis_run_id": empty_comp_id, "source_dataset_type": "tabular"})
    assert r_empty.status_code == 400
    assert "detection outputs are missing" in r_empty.json()["detail"]

    # Also test completed Text pipeline run evaluation without rerunning text agents
    txt_csv = b"doc_id,text,label\nd1,<b>Good quality product</b>,pos\nd2,Regular review here,pos\n"
    t_up = client.post("/api/text-datasets/upload", files={"file": ("txt.csv", io.BytesIO(txt_csv), "text/csv")})
    assert t_up.status_code == 201
    tds_id = t_up.json()["id"]
    t_an = client.post(f"/api/text-datasets/{tds_id}/analyze", json={})
    assert t_an.status_code == 202
    trun_id = t_an.json()["id"]

    # Evaluate Text run prior to applying any export -> accurate no-export handling
    ev_txt = client.post(
        "/api/evaluation/run",
        json={"analysis_run_id": trun_id, "dataset_id": tds_id, "source_dataset_type": "text"},
    )
    assert ev_txt.status_code == 201, ev_txt.text
    txt_rep = ev_txt.json()
    assert txt_rep["evaluation_mode"] == "completed_run"
    assert txt_rep["source_analysis_run_id"] == trun_id
    assert txt_rep["preservation_metrics"]["available"] is False  # No export created yet

    # Cross-user ownership enforcement
    claims["uid"] = "uid-p23-bob"
    claims["email"] = "bob.p23@dataguard.ai"
    r_unauth = client.post(
        "/api/evaluation/run",
        json={"analysis_run_id": trun_id, "source_dataset_type": "text"},
    )
    assert r_unauth.status_code == 404
    assert client.get("/api/evaluation/completed-runs").json() == []
