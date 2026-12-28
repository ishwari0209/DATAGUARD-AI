"""Phase 1 regression tests: Cross-agent anomaly dedup, categorical typo detection, and validation-rule forwarding."""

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

from app.agents.anomaly_agent import run_anomaly_agent
from app.agents.invalid_value_agent import run_invalid_value_agent
from app.agents.supervisor_agent import run_analysis_workflow
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.evaluation.adapters import _run_tabular_detection_pipeline
from app.main import app
from app.models.analysis import DatasetValidationRule
from app.models.dataset import Dataset
from app.models.user import User


@pytest.fixture()
def phase1_client(tmp_path, monkeypatch):
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(env_name, str(d))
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

    claims = {"uid": "uid-phase1", "email": "phase1@dataguard.ai", "name": "Phase1 Tester"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client, TestingSessionLocal

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


# =============================================================================
# Test A: Cross-agent anomaly deduplication
# =============================================================================


def test_a_cross_agent_deduplication_negative_salary_and_legitimate_outlier():
    df = pd.DataFrame(
        {
            "record_id": list(range(1, 13)),
            "age": [24, 26, 28, 30, 27, 29, 31, 33, 28, 32, 25, 34],
            # Row 9 has invalid negative salary (-55000); Row 12 has legitimate extreme outlier (950000)
            "salary": [45000, 48000, 50000, 52000, 47000, 51000, 53000, 49000, -55000, 54000, 46000, 950000],
        }
    )

    # 1. Direct agent coordination
    invalid_rep = run_invalid_value_agent(df)
    inv_cells = {(f["row_number"], f["column_name"]) for f in invalid_rep["invalid_findings"]}
    assert (9, "salary") in inv_cells
    assert (12, "salary") not in inv_cells

    anomaly_rep = run_anomaly_agent(df, invalid_report=invalid_rep)
    anom_cells = {(a["row_number"], a["column_name"]) for a in anomaly_rep["anomalies"]}
    assert (9, "salary") not in anom_cells
    assert (9, "age") not in anom_cells
    assert (12, "salary") in anom_cells

    # 2. Evaluation tabular helper pipeline
    pipeline_out, _, _, _, _ = _run_tabular_detection_pipeline(df=df, filename="emp.csv")
    pipe_anom_cells = {(a["row_number"], a["column_name"]) for a in pipeline_out["anomaly_report"]["anomalies"]}
    assert (9, "salary") not in pipe_anom_cells
    assert (12, "salary") in pipe_anom_cells

    # 3. Full LangGraph workflow
    wf = run_analysis_workflow(
        df=df,
        run_id=1,
        dataset_id=1,
        filename="emp.csv",
        file_type="csv",
    )
    wf_anom_cells = {(a["row_number"], a["column_name"]) for a in wf["anomaly_report"]["anomalies"]}
    wf_combined_anom = {
        (f.get("row_number"), f.get("column_name"))
        for f in wf["findings"]
        if f.get("agent_name") == "anomaly"
    }
    assert (9, "salary") not in wf_anom_cells
    assert (9, "salary") not in wf_combined_anom
    assert (12, "salary") in wf_anom_cells


# =============================================================================
# Test B: Categorical typo and domain variant detection
# =============================================================================


def test_b_categorical_typo_and_domain_detection_without_false_positives():
    df = pd.DataFrame(
        {
            "record_id": list(range(1, 12)),
            "name": ["Aarav", "Diya", "Kabir", "Meera", "Ishaan", "Anaya", "Rohan", "Sara", "Vivaan", "Tara", "Neha"],
            "city": ["Pune", "Mumbai", "Delhi", "Nashikk", "Kolhapur", "Nagpur", "Pune", "Mumbai", "Delhi", "Nashik", "Pune"],
            "department": ["IT", "HR", "Finance", "IT", "Sales", "Human Res", "Finance", "Sales", "IT", "Finance", "Finance"],
            "grade": ["Grade A", "Grade B", "Grade A", "Grade B", "Grade A", "Grade B", "Grade A", "Grade B", "Grade A", "Grade B", "Grade A"],
        }
    )

    rep = run_invalid_value_agent(df)
    findings = rep["invalid_findings"]
    flagged_cells = {(f["row_number"], f["column_name"], f["original_value"]): f for f in findings}

    # Nashikk detected against Nashik without auto-replacing or flagging valid cities
    assert (4, "city", "Nashikk") in flagged_cells
    nashik_f = flagged_cells[(4, "city", "Nashikk")]
    assert nashik_f["validation_category"] == "domain"
    assert nashik_f["suggested_strategy"] == "manual_review"
    assert nashik_f["requires_manual_review"] is True
    assert nashik_f["reference_stats"]["candidate_canonical"] == "Nashik"

    # Human Res detected against HR using domain abbreviation evidence
    assert (6, "department", "Human Res") in flagged_cells
    hr_f = flagged_cells[(6, "department", "Human Res")]
    assert hr_f["validation_category"] == "domain"
    assert hr_f["suggested_strategy"] == "manual_review"
    assert hr_f["requires_manual_review"] is True
    assert hr_f["reference_stats"]["candidate_canonical"] == "HR"

    # Valid distinct cities, clean canonicals, ordinal grades, and personal names must NOT be flagged
    assert len(findings) == 2


# =============================================================================
# Test C: Dataset validation-rule forwarding (approved only vs pending/rejected/empty)
# =============================================================================


def test_c_validation_rule_forwarding_approved_vs_unapproved(phase1_client):
    client, SessionLocal = phase1_client

    # Register user + dataset cleanly via /api/datasets/upload
    csv_bytes = (
        "record_id,city,department,salary\n"
        "1,Pune,IT,50000\n"
        "2,Mumbai,HR,52000\n"
        "3,Jaipur,Finance,55000\n"
        "4,Pune,Legal,58000\n"
        "5,Mumbai,Sales,60000\n"
        "6,Pune,IT,51000\n"
    ).encode("utf-8")

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("rules_test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]

    # Insert 1 approved rule (city in {Pune, Mumbai}) and 2 non-approved rules (pending, rejected)
    with SessionLocal() as db:
        ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        user = db.query(User).filter(User.id == ds.user_id).first()
        assert user is not None
        db.add(
            DatasetValidationRule(
                dataset_id=dataset_id,
                user_id=user.id,
                column_name="city",
                rule_type="domain",
                rule_name="Approved City Domain",
                rule_definition={"allowed_values": ["Pune", "Mumbai"]},
                explanation="Approved cities only",
                status="approved",
            )
        )
        db.add(
            DatasetValidationRule(
                dataset_id=dataset_id,
                user_id=user.id,
                column_name="department",
                rule_type="domain",
                rule_name="Pending Dept Domain",
                rule_definition={"allowed_values": ["IT", "HR"]},
                explanation="Pending dept rule",
                status="pending",
            )
        )
        db.add(
            DatasetValidationRule(
                dataset_id=dataset_id,
                user_id=user.id,
                column_name="salary",
                rule_type="range",
                rule_name="Rejected Salary Range",
                rule_definition={"min": 56000, "max": 70000},
                explanation="Rejected range rule",
                status="rejected",
            )
        )
        db.commit()

    # Create benchmark and run evaluation pairing dataset_id
    bench_resp = client.post(
        "/api/evaluation/benchmark/upload",
        data={
            "name": "Rule Forwarding Benchmark",
            "annotations_json": json.dumps(
                [
                    {"error_type": "invalid_value", "row_number": 3, "field_name": "city", "expected_value": "Pune"}
                ]
            ),
        },
        files={
            "corrupted_file": ("rules_test.csv", io.BytesIO(csv_bytes), "text/csv"),
        },
    )
    assert bench_resp.status_code == 201, bench_resp.text
    bench_id = bench_resp.json()["benchmark"]["id"]

    eval_resp = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "dataset_id": dataset_id, "auto_apply_mode": "safe_auto"},
    )
    assert eval_resp.status_code == 201, eval_resp.text
    report = eval_resp.json()

    det = report["detection_metrics"]
    # Approved rule on city caught Jaipur (row 3) as TP=1, FP=0, FN=0; pending/rejected rules on department/salary ignored!
    assert det["overall"]["tp"] == 1
    assert det["overall"]["fp"] == 0
    assert det["overall"]["fn"] == 0

    # Also verify empty/no-rules baseline on a clean dataset without rules attached
    up_empty = client.post(
        "/api/datasets/upload",
        files={"file": ("no_rules.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up_empty.status_code == 201, up_empty.text
    empty_ds_id = up_empty.json()["dataset"]["id"]
    eval_empty = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "dataset_id": empty_ds_id, "auto_apply_mode": "safe_auto"},
    )
    assert eval_empty.status_code == 201, eval_empty.text
    empty_det = eval_empty.json()["detection_metrics"]["overall"]
    assert empty_det["tp"] == 0
    assert empty_det["fn"] == 1


# =============================================================================
# Test D: Existing 11x6 employee benchmark full detection regression
# =============================================================================


def test_d_employee_11x6_benchmark_detection_improvement(phase1_client):
    client, _ = phase1_client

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

    bench_resp = client.post(
        "/api/evaluation/benchmark/upload",
        data={
            "name": "Employee 11x6 Phase1 Regression",
            "annotations_json": json.dumps(annotations),
        },
        files={
            "corrupted_file": ("employee_corrupted.csv", io.BytesIO(corrupted_csv), "text/csv"),
            "clean_file": ("employee_clean.csv", io.BytesIO(clean_csv), "text/csv"),
        },
    )
    assert bench_resp.status_code == 201, bench_resp.text
    bench_id = bench_resp.json()["benchmark"]["id"]

    eval_resp = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "auto_apply_mode": "safe_auto"},
    )
    assert eval_resp.status_code == 201, eval_resp.text
    report = eval_resp.json()

    det = report["detection_metrics"]
    ov = det["overall"]
    assert ov["tp"] == 5
    assert ov["fp"] == 0
    assert ov["fn"] == 0
    assert ov["precision"] == 1.0
    assert ov["recall"] == 1.0
    assert ov["f1_score"] == 1.0

    agents = det["agents"]
    assert agents["missing_value"]["tp"] == 1 and agents["missing_value"]["fn"] == 0
    assert agents["duplicate"]["tp"] == 1 and agents["duplicate"]["fn"] == 0
    assert agents["invalid_value"]["tp"] == 3 and agents["invalid_value"]["fn"] == 0
    assert agents["anomaly"]["fp"] == 0
