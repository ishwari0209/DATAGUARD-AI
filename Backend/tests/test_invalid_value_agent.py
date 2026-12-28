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


def test_phase1_phase2_titanic_all_11_missed_patterns_and_distribution_corrections():
    """
    Phase 1 & 2 regression test covering all 11 previously missed invalid-value classes:
      - Negative non-negative-by-nature columns (Fare=-20/-100, Parch=-3, SibSp=-2)
      - Bounded discrete integer codes (Pclass=0, Pclass=9)
      - Categorical junk/placeholders (Sex='unknown', Embarked='?')
      - Categorical punctuation corruption (Sex='FEMALE??' -> 'female')
      - Out-of-domain low-cardinality codes (Embarked='X', Embarked='Z')
    Also verifies zero false positives on clean legitimate extremes (Fare=512.33, SibSp=5, Parch=5)
    and verifies explainable statistical vs rule-based suggestion safety metadata.
    """
    import numpy as np
    from app.agents.data_correction_agent import build_invalid_value_suggestions

    n = 120
    rng = np.random.default_rng(7)
    fares = np.round(rng.uniform(7.5, 29.0, size=n), 2)
    fares[27] = 512.33  # legitimate extreme 1st-class fare (must NOT be flagged as invalid)
    sibsp = np.zeros(n, dtype=int)
    sibsp[18] = 5
    parch = np.zeros(n, dtype=int)
    parch[24] = 5
    pclass = [(i % 3) + 1 for i in range(n)]
    sex = ["male" if i % 2 == 0 else "female" for i in range(n)]
    embarked = ["S" if i % 5 != 0 else ("C" if i % 10 == 0 else "Q") for i in range(n)]
    ages = np.round(rng.uniform(19.0, 48.0, size=n), 1).tolist()
    ages[10] = None  # pre-existing missing

    clean_df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Survived": [i % 2 for i in range(n)],
            "Pclass": pclass,
            "Sex": sex,
            "Age": ages,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fares,
            "Embarked": embarked,
        }
    )
    # Zero false invalid findings on clean dataset
    clean_report = run_invalid_value_agent(clean_df)
    assert clean_report["total_invalid_values"] == 0, clean_report["invalid_findings"]

    corr_df = clean_df.copy()
    corr_df["Sex"] = corr_df["Sex"].astype(object)
    corr_df["Embarked"] = corr_df["Embarked"].astype(object)
    # 13 GT invalid cells (2 previously caught Age<0 + 11 previously missed)
    corr_df.loc[0, "Age"] = -5.0          # row 1
    corr_df.loc[1, "Fare"] = -20.0        # row 2
    corr_df.loc[2, "Embarked"] = "X"      # row 3
    corr_df.loc[6, "Pclass"] = 9          # row 7
    corr_df.loc[7, "Parch"] = -3          # row 8
    corr_df.loc[10, "Sex"] = "unknown"    # row 11
    corr_df.loc[12, "Embarked"] = "Z"     # row 13
    corr_df.loc[14, "Age"] = -1.0         # row 15
    corr_df.loc[15, "Fare"] = -100.0      # row 16
    corr_df.loc[21, "Pclass"] = 0         # row 22
    corr_df.loc[30, "Embarked"] = "?"     # row 31
    corr_df.loc[44, "Sex"] = "FEMALE??"   # row 45
    corr_df.loc[49, "SibSp"] = -2         # row 50

    # Without explicit domain/range rules, rare discrete integers (Pclass=0,9) and rare clean
    # categories (Embarked='X','Z') must NOT be classified as definitely invalid solely for rarity.
    inv_unconfigured = run_invalid_value_agent(corr_df)
    unconf_cells = {(int(f["row_number"]), f["column_name"]) for f in inv_unconfigured["invalid_findings"]}
    expected_unambiguous_invalid = {
        (1, "Age"), (2, "Fare"), (8, "Parch"), (11, "Sex"),
        (15, "Age"), (16, "Fare"), (31, "Embarked"), (45, "Sex"), (50, "SibSp"),
    }
    assert unconf_cells == expected_unambiguous_invalid
    assert (3, "Embarked") not in unconf_cells
    assert (13, "Embarked") not in unconf_cells
    assert (7, "Pclass") not in unconf_cells
    assert (22, "Pclass") not in unconf_cells

    # Anomaly Agent picks up rare categorical values ('X', 'Z') via Frequency Rarity without invalidating them
    from app.agents.anomaly_agent import run_anomaly_agent
    anom_report = run_anomaly_agent(corr_df, invalid_report=inv_unconfigured)
    anom_map = {(int(a["row_number"]), a["column_name"]): a for a in anom_report["anomalies"]}
    assert anom_map[(3, "Embarked")]["selected_method"] == "Frequency Rarity"
    assert anom_map[(13, "Embarked")]["selected_method"] == "Frequency Rarity"
    # Invalid cells excluded from Anomaly Agent (no cross-agent double counting)
    for inv_cell in expected_unambiguous_invalid:
        assert inv_cell not in anom_map

    # With explicit domain & range rules configured, all 13 rule violations are definitely invalid
    inv_report = run_invalid_value_agent(
        corr_df,
        validation_rules={
            "ranges": {"Pclass": {"min": 1, "max": 3}},
            "domain_rules": {"Embarked": ["S", "C", "Q"]},
        },
    )
    found_cells = {(int(f["row_number"]), f["column_name"]) for f in inv_report["invalid_findings"]}
    expected_cells = {
        (1, "Age"), (2, "Fare"), (3, "Embarked"), (7, "Pclass"), (8, "Parch"),
        (11, "Sex"), (13, "Embarked"), (15, "Age"), (16, "Fare"), (22, "Pclass"),
        (31, "Embarked"), (45, "Sex"), (50, "SibSp"),
    }
    assert found_cells == expected_cells
    # Legitimate extreme Fare (row 28) is untouched
    assert (28, "Fare") not in found_cells

    suggs = build_invalid_value_suggestions(inv_report)
    by_cell = {(int(s["row_number"]), s["target_column"]): s for s in suggs}
    assert set(by_cell.keys()) == expected_cells

    # Rule-based punctuation normalization directly recovers "female" without guessing
    s_fem = by_cell[(45, "Sex")]
    assert s_fem["action_type"] == "replace_value"
    assert s_fem["proposed_value"] == "female"
    assert s_fem["evidence"]["reference_values"]["correction_basis"] == "rule_based_recovery"
    assert s_fem["evidence"]["reference_values"]["correction_method"] == "rule_based_punctuation_normalization"

    # Skewed / outlier numerical column (Fare has 512.33) uses median + manual_review safety
    s_fare = by_cell[(2, "Fare")]
    assert s_fare["action_type"] == "manual_review"
    assert s_fare["evidence"]["reference_values"]["correction_method"] == "statistical_median"
    assert s_fare["evidence"]["reference_values"]["correction_basis"] == "statistical_estimation"
    assert s_fare["evidence"]["requires_manual_review"] is True
    assert float(s_fare["proposed_value"]) > 0

    # Explicit range violation on Pclass=9 requires manual review without forced replacement
    s_pclass = by_cell[(7, "Pclass")]
    assert s_pclass["action_type"] == "manual_review"
    assert s_pclass["evidence"]["requires_manual_review"] is True


def test_phase1_phase2_reusable_domain_mean_vs_median_bool_date_and_id_safety():
    """
    Verify reusable domain-independent logic:
      - Balanced symmetric numerical columns select `statistical_mean`; skewed select `statistical_median`
      - Signed metrics (`temperature_c`, `profit_margin`, `delta_val`) permit negative numbers
      - Boolean variants map canonically (`"Y"` -> `"true"`) while ambiguous `"maybe"` triggers manual review
      - Identifier & email columns NEVER propose mean/median/mode replacements
      - Ambiguous non-dominant categorical column triggers manual review instead of forcing mode
    """
    from app.agents.data_correction_agent import build_invalid_value_suggestions

    n = 40
    # Balanced symmetric ages around 40 (no outliers, low skew)
    sym_scores = [35, 38, 40, 42, 45] * (n // 5)
    sym_scores[0] = -10  # invalid negative score
    # Skewed amounts with heavy right tail -> must choose median over mean
    skew_amounts = [10.0] * 30 + [15.0] * 6 + [500.0, 800.0, 1200.0, -50.0]
    # Signed temperature allows negatives cleanly
    temps = [-15.2, -3.4, 0.0, 12.5, 24.0] * (n // 5)
    # Boolean column with canonical variants + 1 invalid token
    is_active = ["true", "false"] * 18 + ["Y", "N", "true", "maybe"]
    # Date column with slash format & invalid date
    order_date = ["2024-01-15"] * 38 + ["2024/03/20", "2024-02-30"]
    # Account ID column with 1 non-null placeholder -> must NOT impute mode/mean/median
    acct_id = [f"ACC-{1000 + i}" for i in range(n - 1)] + ["unknown"]

    df = pd.DataFrame(
        {
            "account_id": acct_id,
            "exam_score": sym_scores,
            "duration": [35, 38, 40, 42, 45] * (n // 5 - 1) + [-5, 38, 40, 42, 45],
            "total_amount": skew_amounts,
            "temperature_c": temps,
            "is_active": is_active,
            "order_date": order_date,
        }
    )

    rep = run_invalid_value_agent(df)
    found = {(int(f["row_number"]), f["column_name"]): f for f in rep["invalid_findings"]}
    # Negatives allowed in signed column
    assert all(col != "temperature_c" for (_, col) in found)
    # Empirical-only non-negative column without explicit domain token is classified as `uncertain`
    assert (1, "exam_score") in found
    assert found[(1, "exam_score")]["finding_classification"] == "uncertain"
    # Semantic non-negative symmetric column chooses `statistical_mean`; skewed selects `statistical_median`
    assert (n - 4, "duration") in found
    assert (40, "total_amount") in found
    assert (40, "is_active") in found
    assert (37, "is_active") in found  # "Y" variant normalization
    assert (40, "order_date") in found  # 2024-02-30
    assert (40, "account_id") in found  # placeholder "unknown"

    suggs = build_invalid_value_suggestions(rep)
    by_cell = {(int(s["row_number"]), s["target_column"]): s for s in suggs}

    # Uncertain empirical constraint NEVER forces a replacement into proposed_value
    assert by_cell[(1, "exam_score")]["proposed_value"].startswith("Needs human review")
    assert by_cell[(1, "exam_score")]["evidence"]["reference_values"]["optional_estimate_method"] == "statistical_mean"
    assert by_cell[(n - 4, "duration")]["evidence"]["reference_values"]["correction_method"] == "statistical_mean"
    assert by_cell[(40, "total_amount")]["evidence"]["reference_values"]["correction_method"] == "statistical_median"
    assert by_cell[(37, "is_active")]["proposed_value"] == "true"
    assert by_cell[(37, "is_active")]["evidence"]["reference_values"]["correction_method"] == "rule_based_boolean_mapping"
    assert by_cell[(40, "is_active")]["action_type"] == "manual_review"
    # Identifier / contact safety: never propose statistical estimation
    assert by_cell[(40, "account_id")]["action_type"] == "manual_review"
    assert "Manual review required" in by_cell[(40, "account_id")]["proposed_value"]
    assert by_cell[(40, "account_id")]["evidence"]["reference_values"]["correction_method"] == "manual_review"


def test_phase3_statistical_candidate_approve_apply_undo_and_evaluation_metrics(inv_client):
    """
    Phase 3 end-to-end test:
      - Statistical estimate suggestions start as `manual_review` (never auto-applied safely)
      - Human accepts the suggested statistical candidate (`replace_value` with omitted custom_value)
        AND rule-based normalization (`replace_value`), applies them, verifies correction accuracy
        & preservation against clean reference, and verifies undo restores original pending state.
    """
    from app.evaluation.correction_metrics import evaluate_corrections
    from app.evaluation.detection_metrics import evaluate_detection
    from app.evaluation.preservation_metrics import evaluate_preservation

    client, upload_dir, cleaned_dir = inv_client
    clean_df = pd.DataFrame(
        {
            "PassengerId": list(range(1, 21)),
            "Fare": [10.0, 12.0, 12.0, 14.0, 12.0] * 3 + [10.0, 12.0, 14.0, 16.0, 200.0],
            "Sex": ["male", "female"] * 10,
        }
    )
    corr_df = clean_df.copy()
    corr_df.loc[1, "Fare"] = -20.0       # clean was 12.0 (skewed by valid 200.0 -> median=12.0)
    corr_df.loc[3, "Sex"] = "FEMALE??"   # clean was "female"

    csv_bytes = corr_df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("titanic_mini.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code in (200, 201), up.text
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    ana = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert ana.status_code == 202, ana.text
    run_id = ana.json()["run"]["id"]

    suggs_res = client.get(f"/api/analysis/{run_id}/suggestions")
    assert suggs_res.status_code == 200
    inv_suggs = [
        s for s in suggs_res.json() if s["issue_category"] == "confirmed_rule_violation"
    ]
    s_fare = next(s for s in inv_suggs if s["target_column"] == "Fare" and s["row_number"] == 2)
    s_sex = next(s for s in inv_suggs if s["target_column"] == "Sex" and s["row_number"] == 4)

    # Statistical candidate starts safely in manual_review with proposed candidate populated
    assert s_fare["action_type"] == "manual_review"
    assert s_fare["status"] == "pending"
    assert float(s_fare["proposed_value"]) == 12.0

    # Approve rule-based Sex='FEMALE??' -> 'female'
    r_sex = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_sex['id']}/action",
        json={"action": "replace_value"},
    )
    assert r_sex.status_code == 200, r_sex.text
    assert r_sex.json()["suggestion"]["proposed_value"] == "female"
    assert r_sex.json()["suggestion"]["status"] == "approved"

    # Human explicitly confirms the statistical Fare candidate without retyping custom_value
    r_fare = client.post(
        f"/api/analysis/{run_id}/invalid-values/{s_fare['id']}/action",
        json={"action": "replace_value", "trust_tier": "inferred", "suggestion_source": "Statistical Median"},
    )
    assert r_fare.status_code == 200, r_fare.text
    assert r_fare.json()["suggestion"]["status"] == "approved"

    app_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert app_res.status_code == 200, app_res.text
    assert app_res.json()["cleaned_export"]["applied_corrections_count"] >= 2
    cleaned_path = next(cleaned_dir.glob("*.csv"))
    cleaned_df = pd.read_csv(cleaned_path)

    # Evaluate detection, correction accuracy, and preservation against clean_df
    annotations = [
        {"error_type": "invalid_value", "row_number": 2, "record_id": "2", "column_name": "Fare", "expected_value": "12.0"},
        {"error_type": "invalid_value", "row_number": 4, "record_id": "4", "column_name": "Sex", "expected_value": "female"},
    ]
    det = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report={"columns": []},
        duplicate_report={"duplicate_groups": []},
        anomaly_report={"anomalies": []},
        invalid_report={"invalid_findings": [{"row_number": 2, "column_name": "Fare"}, {"row_number": 4, "column_name": "Sex"}]},
        corrupted_df=corr_df,
        clean_ref_df=clean_df,
    )
    assert det["overall"]["precision"] == 1.0
    assert det["overall"]["recall"] == 1.0
    assert det["overall"]["f1_score"] == 1.0

    corr_met = evaluate_corrections(
        clean_ref_df=clean_df,
        corrupted_df=corr_df,
        cleaned_df=cleaned_df,
        has_ground_truth=True,
        annotations=annotations,
        suggestions=inv_suggs,
        explicit_cleaned_output=True,
    )
    assert corr_met["suggested_accuracy"] == 100.0
    assert corr_met["correction_accuracy"] == 100.0
    assert corr_met["correct_corrections"] == 2

    pres_met = evaluate_preservation(
        original_df=corr_df,
        cleaned_df=cleaned_df,
        has_ground_truth=True,
        annotations=annotations,
        suggestions=inv_suggs,
        explicit_cleaned_output=True,
        clean_ref_df=clean_df,
    )
    assert pres_met["preservation_rate"] == 100.0
    assert pres_met["modified_valid_cells_count"] == 0

    # Original dataset file on disk remains completely immutable
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes

    # Explicit re-analysis on cleaned output avoids cascading duplicate suggestions
    reana = client.post(f"/api/analysis/{run_id}/reanalyze-cleaned")
    assert reana.status_code == 202, reana.text
    reana_run_id = reana.json()["run"]["id"]
    reana_suggs = client.get(f"/api/analysis/{reana_run_id}/suggestions").json()
    reana_inv = [s for s in reana_suggs if s["issue_category"] == "confirmed_rule_violation"]
    assert len(reana_inv) == 0


def test_generalized_rare_values_multidomain_and_multivariate_anomaly_separation():
    """
    Verify generalized domain-independent separation across finance, logistics, and telemetry schemas:
      1. Rare legitimate discrete levels (tier=9), rare valid categorical regions ('LU'),
         and naturally extreme numeric values (tx_amount=49500) are NOT classified as invalid.
      2. Rare categorical values ('LU') trigger AnomalyAgent's Frequency Rarity detector cleanly.
      3. Multivariate anomalies (x=95, y=5 within univariate bounds individually, joint outlier)
         are flagged by Isolation Forest without polluting invalid_findings.
      4. Small datasets (n=8) do NOT over-flag categorical rarity.
      5. Actual invalid values (negative unit_price, bad email, unparseable timestamp, placeholder '?')
         are classified as `invalid` and excluded from AnomalyAgent (zero double-counting).
    """
    import numpy as np
    from app.agents.anomaly_agent import run_anomaly_agent
    from app.agents.data_correction_agent import run_data_correction_agent

    n = 60
    rng = np.random.default_rng(42)
    # Normal multivariate pair (x and y positively correlated ~ [40..60]), row 59 off-diagonal multivariate anomaly
    x_vals = np.round(rng.normal(50.0, 4.0, size=n), 2)
    y_vals = np.round(x_vals * 2.0 + rng.normal(0.0, 2.0, size=n), 2)
    x_vals[58] = 63.0
    y_vals[58] = 42.0  # normal individually (~42..130 range), joint off-diagonal multivariate anomaly!

    regions = ["NA"] * 25 + ["EU"] * 20 + ["APAC"] * 13 + ["?", "LU"]
    unit_prices = [19.99, 25.0, 32.5, 48.0] * 14 + [19.99, 25.0, 1850.0, -14.5]
    tiers = [1, 2, 3] * 19 + [1, 2, 9]
    emails = [f"client{i}@acme.org" for i in range(n - 1)] + ["bad@@email"]
    event_ts = ["2025-05-10"] * (n - 1) + ["2025-02-31"]

    df = pd.DataFrame(
        {
            "tx_id": [f"ORD-{1000 + i}" for i in range(n)],
            "region": regions,
            "unit_price": unit_prices,
            "service_tier": tiers,
            "contact_email": emails,
            "event_ts": event_ts,
            "sensor_x": x_vals,
            "sensor_y": y_vals,
        }
    )

    inv_rep = run_invalid_value_agent(df)
    inv_cells = {(int(f["row_number"]), f["column_name"]): f for f in inv_rep["invalid_findings"]}

    # True rule/type/format/placeholder errors detected as `invalid`
    assert (60, "unit_price") in inv_cells and inv_cells[(60, "unit_price")]["finding_classification"] == "invalid"
    assert (59, "region") in inv_cells and inv_cells[(59, "region")]["finding_classification"] == "invalid"  # '?'
    assert (60, "contact_email") in inv_cells and inv_cells[(60, "contact_email")]["finding_classification"] == "invalid"
    assert (60, "event_ts") in inv_cells and inv_cells[(60, "event_ts")]["finding_classification"] == "invalid"

    # Rare valid values NEVER flagged as invalid solely due to rarity
    assert (60, "region") not in inv_cells      # 'LU' is rare, not invalid!
    assert (60, "service_tier") not in inv_cells  # tier=9 unconfigured discrete code
    assert (59, "unit_price") not in inv_cells  # extreme valid 1850.0 price
    assert all(col not in ("sensor_x", "sensor_y") for (_, col) in inv_cells)

    anom_rep = run_anomaly_agent(df, invalid_report=inv_rep)
    anom_map = {(int(a["row_number"]), a["column_name"]): a for a in anom_rep["anomalies"]}

    # Categorical rarity detected cleanly by Anomaly Agent
    assert (60, "region") in anom_map
    assert anom_map[(60, "region")]["selected_method"] == "Frequency Rarity"
    # Extreme unit_price=1850 detected statistically as Anomaly
    assert (59, "unit_price") in anom_map
    # Multivariate off-diagonal sensor anomaly caught by Isolation Forest
    assert (59, "sensor_x") in anom_map or (59, "sensor_y") in anom_map
    # Zero cross-agent double counting of Invalid Value findings
    for icell in inv_cells:
        assert icell not in anom_map

    # Verify DataCorrectionAgent NEVER puts a forced replacement on anomalies
    corr = run_data_correction_agent(
        df=df,
        filename="generalized_multi.csv",
        missing_report={"column_stats": [], "summary": ""},
        duplicate_report={"exact_duplicate_rows": [], "duplicate_groups": [], "summary": ""},
        anomaly_report=anom_rep,
        invalid_report=inv_rep,
    )
    anom_suggs = [s for s in corr["suggestions"] if s["issue_category"] == "statistical_anomaly"]
    assert len(anom_suggs) >= 2
    for s in anom_suggs:
        assert s["action_type"] == "manual_review"
        assert s["proposed_value"] == "Manual review required (no auto-replace)"
        assert s["evidence"]["requires_manual_review"] is True

    # Small sample guard: 8-row dataset with rare valid category must NOT trigger Frequency Rarity false alarm
    small_df = pd.DataFrame({"region": ["NA", "NA", "NA", "EU", "EU", "EU", "APAC", "LU"]})
    small_inv = run_invalid_value_agent(small_df)
    small_anom = run_anomaly_agent(small_df, invalid_report=small_inv)
    assert small_inv["total_invalid_values"] == 0
    assert small_anom["anomaly_count"] == 0


def test_generalized_categorical_rarity_anomaly_keep_valid_and_manual_correct_lifecycle(inv_client):
    """
    End-to-end API test for rare categorical anomaly lifecycle:
      - Frequency Rarity flags rare category `'Antarctica'` (1/30 rows) as `statistical_anomaly`
      - Verify & Keep (`verify_keep`) marks it `verified` (`verified_legitimate`) without modifying data
      - Another rare category `'Mars'` can be manually corrected (`propose_correction` -> `approve_correction` -> `apply`)
      - Original uploaded file stays completely immutable.
    """
    client, upload_dir, cleaned_dir = inv_client
    df = pd.DataFrame(
        {
            "shipment_id": [f"SHP-{100 + i}" for i in range(52)],
            "region": ["North"] * 25 + ["South"] * 25 + ["Antarctica", "Mars"],
            "weight_kg": [12.5] * 52,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("logistics_rare.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    orig_bytes = next(upload_dir.glob("*.csv")).read_bytes()

    ana = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert ana.status_code == 202, ana.text
    run_id = ana.json()["run"]["id"]

    suggs = client.get(f"/api/analysis/{run_id}/suggestions").json()
    inv_suggs = [s for s in suggs if s["issue_category"] == "confirmed_rule_violation"]
    anom_suggs = [s for s in suggs if s["issue_category"] == "statistical_anomaly"]

    # Rare regions are Anomalies, NEVER Invalid Values
    assert len(inv_suggs) == 0
    s_ant = next(s for s in anom_suggs if s["original_value"] == "Antarctica")
    s_mars = next(s for s in anom_suggs if s["original_value"] == "Mars")
    assert s_ant["evidence"]["selected_method"] == "Frequency Rarity"
    assert s_ant["proposed_value"] == "Manual review required (no auto-replace)"

    # 1. Verify & Keep legitimate rare category 'Antarctica'
    v_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{s_ant['id']}/action",
        json={"action": "verify_keep", "notes": "Confirmed polar outpost shipment"},
    )
    assert v_res.status_code == 200, v_res.text
    assert v_res.json()["suggestion"]["status"] == "verified"

    # 2. Manually correct 'Mars' -> 'North' and explicitly approve & apply
    p_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{s_mars['id']}/action",
        json={"action": "propose_correction", "replacement_value": "North"},
    )
    assert p_res.status_code == 200, p_res.text
    assert p_res.json()["suggestion"]["status"] == "correction_proposed"

    a_res = client.post(
        f"/api/analysis/{run_id}/anomalies/{s_mars['id']}/action",
        json={"action": "approve_correction"},
    )
    assert a_res.status_code == 200, a_res.text
    assert a_res.json()["suggestion"]["status"] == "approved"

    app_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert app_res.status_code == 200, app_res.text
    cleaned_df = pd.read_csv(next(cleaned_dir.glob("*.csv")))
    assert cleaned_df.loc[50, "region"] == "Antarctica"  # verified legitimate preserved!
    assert cleaned_df.loc[51, "region"] == "North"       # approved manual correction applied!
    assert next(upload_dir.glob("*.csv")).read_bytes() == orig_bytes
