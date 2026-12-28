"""Regression tests for explicit AI-Cleaned Output three-artifact evaluation."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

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


def _sha256_tree(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.exists():
        return hashes
    for p in sorted(root.rglob("*")):
        if p.is_file():
            hashes[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


@pytest.fixture()
def eval_env(tmp_path, monkeypatch):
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

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Offline test environment")),
    )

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

    current_claims = {"uid": "eval-3art-user", "email": "eval3@dataguard.ai", "name": "Eval User"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(current_claims)

    with TestClient(app) as client:
        yield client, dirs

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def _to_xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False)
    return buf.getvalue()


def test_tabular_csv_three_artifact_evaluation_without_rerunning_cleaning(eval_env):
    client, dirs = eval_env

    clean_df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Age": [22.0, 38.0, 26.0, 35.0, 30.0, 42.0],
            "Fare": [7.25, 71.28, 7.92, 53.1, 8.05, 13.0],
            "Survived": [0, 1, 1, 1, 0, 0],
        }
    )
    # 3 corrupted cells in Age (rows 2, 4, 6)
    corr_df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Age": [22.0, None, 26.0, None, 30.0, None],
            "Fare": [7.25, 71.28, 7.92, 53.1, 8.05, 13.0],
            "Survived": [0, 1, 1, 1, 0, 0],
        }
    )
    # Uploaded AI-Cleaned Output:
    # - row 2 Age fixed accurately -> 38.0
    # - row 4 Age fixed inaccurately -> 99.0 (expected 35.0)
    # - row 6 Age left missing (None) -> unresolved
    ai_cleaned_df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5, 6],
            "Age": [22.0, 38.0, 26.0, 99.0, 30.0, None],
            "Fare": [7.25, 71.28, 7.92, 53.1, 8.05, 13.0],
            "Survived": [0, 1, 1, 1, 0, 0],
        }
    )

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Titanic 3-Artifact Bench"},
        files={
            "corrupted_file": ("titanic_corrupted.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("titanic_clean_ref.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("titanic_ai_cleaned.csv", io.BytesIO(ai_cleaned_df.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert up.status_code == 201, up.text
    bench = up.json()["benchmark"]
    assert bench["corrupted_filename"] == "titanic_corrupted.csv"
    assert bench["clean_filename"] == "titanic_clean_ref.csv"
    assert bench["cleaned_filename"] == "titanic_ai_cleaned.csv"
    assert bench["has_cleaned_output"] is True
    assert bench["has_ground_truth"] is True

    eval_hashes_before = _sha256_tree(dirs["evaluation"])
    cleaned_exports_before = _sha256_tree(dirs["cleaned"])

    # Even when caller passes auto_apply_mode='safe_auto', explicit AI-Cleaned Output must NOT rerun cleaning
    ev = client.post(
        "/api/evaluation/run",
        json={
            "benchmark_id": bench["id"],
            "auto_apply_mode": "safe_auto",
        },
    )
    assert ev.status_code == 201, ev.text
    res = ev.json()
    assert res["status"] == "completed"
    assert res["cleaned_export_id"] is None

    # Uploaded cleaned file and cleaned export storage were never modified or regenerated
    assert _sha256_tree(dirs["evaluation"]) == eval_hashes_before
    assert _sha256_tree(dirs["cleaned"]) == cleaned_exports_before

    # All three artifact names must appear in evaluation artifacts
    arts = res["artifacts"]
    assert arts["corrupted_input_filename"] == "titanic_corrupted.csv"
    assert arts["clean_reference_filename"] == "titanic_clean_ref.csv"
    assert arts["cleaned_output_filename"] == "titanic_ai_cleaned.csv"
    assert arts["cleaned_output_source"] == "benchmark_upload"

    # Three-artifact correction accuracy reflects uploaded cleaned output (1 exact, 1 wrong = 50%, 1 untouched)
    corr = res["correction_metrics"]
    assert corr["available"] is True
    assert corr["total_ground_truth_errors"] == 3
    assert corr["total_evaluated_corrections"] == 2
    assert corr["correct_corrections"] == 1
    assert corr["incorrect_corrections_count"] == 1
    assert corr["unresolved_errors_count"] == 2
    assert corr["correction_accuracy"] == pytest.approx(50.0, abs=0.01)

    pres = res["preservation_metrics"]
    assert pres["available"] is True
    assert pres["preservation_rate"] == pytest.approx(100.0, abs=0.01)

    # Markdown report should include all three artifact names
    rep = client.get(f"/api/evaluation/{res['id']}/report")
    assert rep.status_code == 200
    assert "titanic_corrupted.csv" in rep.text
    assert "titanic_clean_ref.csv" in rep.text
    assert "titanic_ai_cleaned.csv" in rep.text


def test_tabular_xlsx_three_artifact_upload_and_evaluation(eval_env):
    client, _dirs = eval_env

    clean_df = pd.DataFrame({"id": [1, 2, 3, 4], "age": [20, 30, 40, 50], "city": ["NY", "LA", "SF", "TX"]})
    corr_df = pd.DataFrame({"id": [1, 2, 3, 4], "age": [20, None, 40, 50], "city": ["NY", "LA", "SF", "TX"]})
    cleaned_df = pd.DataFrame({"id": [1, 2, 3, 4], "age": [20, 30, 40, 50], "city": ["NY", "LA", "SF", "TX"]})

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "XLSX 3-Artifact Bench"},
        files={
            "corrupted_file": ("corr.xlsx", io.BytesIO(_to_xlsx_bytes(corr_df)), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            "clean_file": ("clean.xlsx", io.BytesIO(_to_xlsx_bytes(clean_df)), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            "cleaned_file": ("ai_cleaned.xlsx", io.BytesIO(_to_xlsx_bytes(cleaned_df)), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        },
    )
    assert up.status_code == 201, up.text
    bench = up.json()["benchmark"]
    assert bench["cleaned_file_type"] == "xlsx"

    ev = client.post("/api/evaluation/run", json={"benchmark_id": bench["id"], "auto_apply_mode": "none"})
    assert ev.status_code == 201, ev.text
    res = ev.json()
    assert res["correction_metrics"]["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert res["preservation_metrics"]["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert res["artifacts"]["cleaned_output_filename"] == "ai_cleaned.xlsx"


def test_text_modality_three_artifact_evaluation_without_auto_apply(eval_env):
    client, _dirs = eval_env

    clean_csv = (
        "doc_id,text,label\n"
        "1,Great product review,pos\n"
        "2,Solid quality overall,pos\n"
    ).encode("utf-8")
    corr_csv = (
        "doc_id,text,label\n"
        "1,<b>Great   product review</b>,pos\n"
        "2,Solid quality   overall,pos\n"
    ).encode("utf-8")
    cleaned_csv = (
        "doc_id,text,label\n"
        "1,Great product review,pos\n"
        "2,Solid quality overall,pos\n"
    ).encode("utf-8")

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Text 3-Artifact Bench", "dataset_type_hint": "text"},
        files={
            "corrupted_file": ("text_corr.csv", io.BytesIO(corr_csv), "text/csv"),
            "clean_file": ("text_clean.csv", io.BytesIO(clean_csv), "text/csv"),
            "cleaned_file": ("text_ai_cleaned.csv", io.BytesIO(cleaned_csv), "text/csv"),
        },
    )
    assert up.status_code == 201, up.text
    bench = up.json()["benchmark"]
    assert bench["dataset_type"] == "text"
    assert bench["cleaned_filename"] == "text_ai_cleaned.csv"

    ev = client.post("/api/evaluation/run", json={"benchmark_id": bench["id"], "auto_apply_mode": "safe_auto"})
    assert ev.status_code == 201, ev.text
    res = ev.json()
    assert res["dataset_type"] == "text"
    assert res["artifacts"]["cleaned_output_filename"] == "text_ai_cleaned.csv"
    assert res["artifacts"]["cleaned_output_source"] == "benchmark_upload"
    assert res["correction_metrics"]["available"] is True
    assert res["correction_metrics"]["correction_accuracy"] == pytest.approx(100.0, abs=0.01)


def test_backward_compatible_no_cleaned_output_marks_unavailable(eval_env):
    client, _dirs = eval_env

    clean_df = pd.DataFrame({"id": [1, 2, 3], "val": [10.0, 20.0, 30.0]})
    corr_df = pd.DataFrame({"id": [1, 2, 3], "val": [10.0, None, 30.0]})

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Two-Artifact Bench"},
        files={
            "corrupted_file": ("corr_2.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("clean_2.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert up.status_code == 201, up.text
    bench = up.json()["benchmark"]
    assert bench["cleaned_filename"] is None
    assert bench["has_cleaned_output"] is False

    ev = client.post("/api/evaluation/run", json={"benchmark_id": bench["id"], "auto_apply_mode": "none"})
    assert ev.status_code == 201, ev.text
    res = ev.json()
    assert res["correction_metrics"]["correction_accuracy"] is None
    assert res["correction_metrics"]["reason"]
    assert res["preservation_metrics"]["available"] is False
    assert res["artifacts"]["corrupted_input_filename"] == "corr_2.csv"
    assert res["artifacts"]["clean_reference_filename"] == "clean_2.csv"
    assert res["artifacts"]["cleaned_output_filename"] is None


def test_three_artifact_compatibility_validation_rejects_mismatches(eval_env):
    client, _dirs = eval_env

    corr_df = pd.DataFrame({"PassengerId": [1, 2, 3], "Age": [20.0, None, 40.0]})
    clean_df = pd.DataFrame({"PassengerId": [1, 2, 3], "Age": [20.0, 30.0, 40.0]})

    # 1. Column schema mismatch
    bad_cols = pd.DataFrame({"CompletelyDifferent": ["a", "b", "c"], "Other": [1, 2, 3]})
    r_col = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("bad_cols.csv", io.BytesIO(bad_cols.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert r_col.status_code == 400
    assert "Schema mismatch" in r_col.text

    # 2. Record alignment mismatch (more rows than corrupted or disjoint IDs)
    more_rows = pd.DataFrame({"PassengerId": [1, 2, 3, 4], "Age": [20.0, 30.0, 40.0, 50.0]})
    r_rows = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("more_rows.csv", io.BytesIO(more_rows.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert r_rows.status_code == 400
    assert "Record alignment mismatch" in r_rows.text

    disjoint_ids = pd.DataFrame({"PassengerId": [901, 902, 903], "Age": [20.0, 30.0, 40.0]})
    r_ids = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("disjoint.csv", io.BytesIO(disjoint_ids.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert r_ids.status_code == 400
    assert "Record alignment mismatch" in r_ids.text

    # 3. Dataset type mismatch (plain TXT uploaded against tabular CSV)
    r_type = client.post(
        "/api/evaluation/benchmark/upload",
        files={
            "corrupted_file": ("corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("notes.txt", io.BytesIO(b"hello world\nsecond line\n"), "text/plain"),
        },
    )
    assert r_type.status_code == 400
    assert "Incompatible AI-Cleaned Output" in r_type.text


def test_reordered_rows_two_deletions_one_valid_edit_and_pre_existing_missing_preserved():
    """
    Verify semantic Identifier alignment (generic non-Titanic key `PassengerId` or `PatientCode`):
    - Reordered rows with identical values match cleanly with 100% accuracy and 100% preservation.
    - Deleting 2 specific records aligns remaining rows without shifting subsequent records into false diffs.
    - Modifying 1 valid cell affects preservation only (not false correction errors).
    - Pre-existing missing values preserved as null remain separate from injected errors.
    """
    from app.evaluation.benchmark_manager import align_tabular_records
    from app.evaluation.correction_metrics import evaluate_corrections
    from app.evaluation.preservation_metrics import evaluate_preservation

    # Use generic domain dataset (`PatientCode`) to prove zero Titanic special-casing
    clean_df = pd.DataFrame(
        {
            "PatientCode": ["P101", "P102", "P103", "P104", "P105", "P106"],
            "Age": [22.0, 35.0, 28.0, 41.0, 50.0, 60.0],
            "Department": ["ER", "ICU", "Lab", "ER", "ICU", "Lab"],
            "Notes": [None, "stable", None, "followup", "clear", "ok"],  # P101 & P103 Notes naturally missing
        }
    )
    # Injected errors: P101 Age -> -5, P105 Age -> 999
    corr_df = pd.DataFrame(
        {
            "PatientCode": ["P101", "P102", "P103", "P104", "P105", "P106"],
            "Age": [-5.0, 35.0, 28.0, 41.0, 999.0, 60.0],
            "Department": ["ER", "ICU", "Lab", "ER", "ICU", "Lab"],
            "Notes": [None, "stable", None, "followup", "clear", "ok"],
        }
    )
    annotations = [
        {
            "error_type": "invalid_value",
            "row_number": 1,
            "record_id": "P101",
            "column_name": "Age",
            "corrupted_value": "-5",
            "expected_value": "22",
        },
        {
            "error_type": "anomaly",
            "row_number": 5,
            "record_id": "P105",
            "column_name": "Age",
            "corrupted_value": "999",
            "expected_value": "50",
        },
    ]

    # Scenario A: Reordered cleaned rows, all injected errors repaired, pre-existing missing preserved
    reordered_cleaned = corr_df.copy()
    reordered_cleaned.loc[0, "Age"] = 22.0
    reordered_cleaned.loc[4, "Age"] = 50.0
    reordered_cleaned = reordered_cleaned.iloc[[4, 2, 0, 5, 1, 3]].reset_index(drop=True)

    al_reord = align_tabular_records(corr_df, reordered_cleaned)
    assert al_reord["key_columns"] == ["PatientCode"]
    assert al_reord["alignment_mode"] == "semantic_identifier"
    assert al_reord["reordered"] is True
    assert al_reord["deleted_records"] == []
    assert al_reord["added_records"] == []

    cm_a = evaluate_corrections(
        True,
        annotations,
        [],
        corr_df,
        cleaned_df=reordered_cleaned,
        clean_ref_df=clean_df,
        explicit_cleaned_output=True,
    )
    assert cm_a["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert cm_a["total_evaluated_corrections"] == 2
    assert cm_a["correct_corrections"] == 2
    assert cm_a["incorrect_corrections_count"] == 0
    assert cm_a["pre_existing_missing_summary"]["total_pre_existing_missing"] == 2
    assert cm_a["pre_existing_missing_summary"]["preserved_missing_count"] == 2
    assert cm_a["pre_existing_missing_summary"]["imputed_count"] == 0

    pm_a = evaluate_preservation(
        corr_df,
        reordered_cleaned,
        True,
        annotations,
        [],
        explicit_cleaned_output=True,
        clean_ref_df=clean_df,
    )
    assert pm_a["preservation_rate"] == pytest.approx(100.0, abs=0.01)
    assert pm_a["modified_valid_cells_count"] == 0
    assert pm_a["unintended_deleted_rows_count"] == 0
    assert pm_a["record_alignment"]["reordered"] is True

    # Scenario B: Reordered + 2 rows deleted (P102, P104) + 1 valid cell modified (P106 Department Lab -> Ward)
    # + 2 injected errors (P101, P105) repaired cleanly + pre-existing NaNs (P101, P103 Notes) preserved!
    edited_subset = reordered_cleaned[~reordered_cleaned["PatientCode"].isin(["P102", "P104"])].reset_index(drop=True)
    p106_idx = edited_subset.index[edited_subset["PatientCode"] == "P106"][0]
    edited_subset.loc[p106_idx, "Department"] = "Ward"

    cm_b = evaluate_corrections(
        True,
        annotations,
        [],
        corr_df,
        cleaned_df=edited_subset,
        clean_ref_df=clean_df,
        explicit_cleaned_output=True,
    )
    assert cm_b["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert cm_b["total_evaluated_corrections"] == 2
    assert cm_b["correct_corrections"] == 2
    # Modifying 1 valid cell (P106 Department) must NOT be counted as an incorrect GT correction
    assert cm_b["incorrect_corrections_count"] == 0

    pm_b = evaluate_preservation(
        corr_df,
        edited_subset,
        True,
        annotations,
        [],
        explicit_cleaned_output=True,
        clean_ref_df=clean_df,
    )
    assert pm_b["unintended_deleted_rows_count"] == 2
    assert sorted(r["record_id"] for r in pm_b["unintended_deleted_records"]) == ["P102", "P104"]
    assert pm_b["modified_valid_cells_count"] == 1
    assert pm_b["modified_non_missing_valid_cells_count"] == 1
    assert pm_b["modified_valid_cells"][0]["record_id"] == "P106"
    assert pm_b["modified_valid_cells"][0]["column_name"] == "Department"
    # Total valid cells = 6 * 4 - 2 GT = 22. Lost in 2 deleted rows = 8, modified = 1 -> 13 / 22 preserved!
    assert pm_b["total_original_valid_cells"] == 22
    assert pm_b["preserved_valid_cells"] == 13
    assert pm_b["preservation_rate"] == pytest.approx(round(13 / 22 * 100.0, 2), abs=0.01)
    assert pm_b["pre_existing_missing_preserved_count"] == 2
    assert pm_b["pre_existing_missing_imputed_count"] == 0


def test_missing_identifier_uses_generalized_alignment_when_rows_differ(eval_env):
    """
    When datasets have no reliable Identifier (ID) column and row counts differ,
    generalized multi-strategy alignment (composite fingerprints + content similarity)
    reliably aligns matching rows and isolates deleted rows—both automatically and
    with explicit `composite_key_columns` configured.
    """
    client, _dirs = eval_env

    # No identifier column — only numeric & categorical measurements
    clean_df = pd.DataFrame(
        {
            "metric_a": [10.0, 20.0, 30.0, 40.0],
            "metric_b": [100, 200, 300, 400],
            "group_name": ["alpha", "beta", "gamma", "delta"],
        }
    )
    corr_df = pd.DataFrame(
        {
            "metric_a": [-5.0, 20.0, 30.0, 40.0],
            "metric_b": [100, 200, 300, 400],
            "group_name": ["alpha", "beta", "gamma", "delta"],
        }
    )
    # 1 row deleted -> generalized fingerprint & composite matching aligns alpha/beta/delta cleanly!
    cleaned_df = pd.DataFrame(
        {
            "metric_a": [10.0, 20.0, 40.0],
            "metric_b": [100, 200, 400],
            "group_name": ["alpha", "beta", "delta"],
        }
    )

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Keyless Bench"},
        files={
            "corrupted_file": ("keyless_corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("keyless_clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
            "cleaned_file": ("keyless_cleaned.csv", io.BytesIO(cleaned_df.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert up.status_code == 201, up.text
    bench = up.json()["benchmark"]

    # Generalized multi-strategy alignment succeeds automatically without composite_key_columns
    ev_auto = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench["id"], "auto_apply_mode": "none"},
    )
    assert ev_auto.status_code == 201, ev_auto.text
    res_auto = ev_auto.json()
    assert res_auto["status"] == "completed"
    assert res_auto["correction_metrics"]["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert res_auto["preservation_metrics"]["unintended_deleted_rows_count"] == 1
    assert res_auto["preservation_metrics"]["unintended_deleted_records"][0]["row_number"] == 3
    assert res_auto["preservation_metrics"]["modified_valid_cells_count"] == 0

    # With explicit composite_key_columns=["group_name"] -> succeeds via explicit key too
    ev_ok = client.post(
        "/api/evaluation/run",
        json={
            "benchmark_id": bench["id"],
            "auto_apply_mode": "none",
            "composite_key_columns": ["group_name"],
        },
    )
    assert ev_ok.status_code == 201, ev_ok.text
    res_ok = ev_ok.json()
    assert res_ok["status"] == "completed"
    assert res_ok["correction_metrics"]["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert res_ok["preservation_metrics"]["unintended_deleted_rows_count"] == 1
    assert res_ok["preservation_metrics"]["unintended_deleted_records"][0]["record_id"] == "gamma"
    assert res_ok["preservation_metrics"]["modified_valid_cells_count"] == 0


def test_duplicate_and_unexpected_added_keys_detected_explicitly():
    from app.evaluation.benchmark_manager import align_tabular_records

    orig = pd.DataFrame({"PassengerId": [1, 2, 3], "Name": ["A", "B", "C"]})
    cleaned = pd.DataFrame({"PassengerId": [3, 1, 1, 99], "Name": ["C", "A", "A-dup", "New"]})

    al = align_tabular_records(orig, cleaned)
    assert al["key_columns"] == ["PassengerId"]
    assert al["reordered"] is True
    assert al["row_mapping"] == {0: 1, 1: None, 2: 0}
    assert [d["record_id"] for d in al["deleted_records"]] == ["2"]
    assert [(a["record_id"], a["reason"]) for a in al["added_records"]] == [
        ("1", "duplicate_key_in_cleaned"),
        ("99", "unexpected_record_id"),
    ]
    assert al["duplicate_cleaned_keys"] == [{"record_id": "1", "rows": [2, 3]}]


def test_titanic_benchmark_excludes_866_pre_existing_missing_from_false_positives(eval_env):
    """
    Reproduce the Titanic benchmark (891 rows; Cabin=687, Age=177, Embarked=2 = 866 pre-existing NaNs):
    - Missing Value Agent must still detect all 866 pre-existing missing values & generate suggestions.
    - All 866 must be classified as `pre_existing_missing` with column-wise counts and excluded from FP.
    - Only explicit injected GT errors affect TP/FP/FN and precision/recall/F1.
    """
    import json
    import numpy as np

    client, _dirs = eval_env

    n = 891
    rng = np.random.default_rng(7)
    ages = np.round(rng.uniform(18.0, 65.0, size=n), 1).astype(object)
    ages[:177] = None
    cabins = np.array([f"C{100 + i}" for i in range(n)], dtype=object)
    cabins[:687] = None
    embarked = np.array(["S"] * n, dtype=object)
    embarked[:2] = None

    clean_df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Survived": [i % 2 for i in range(n)],
            "Pclass": [(i % 3) + 1 for i in range(n)],
            "Name": [f"Passenger {i}" for i in range(1, n + 1)],
            "Sex": ["male" if i % 2 == 0 else "female" for i in range(n)],
            "Age": ages,
            "SibSp": [0] * n,
            "Parch": [0] * n,
            "Ticket": [f"TKT-{10000 + i}" for i in range(n)],
            "Fare": np.round(rng.uniform(10.0, 80.0, size=n), 2),
            "Cabin": cabins,
            "Embarked": embarked,
        }
    )
    corr_df = clean_df.copy()
    # Inject 2 non-missing errors on rows NOT pre-existing missing (rows 500 & 600)
    corr_df.loc[499, "Age"] = -5.0
    corr_df.loc[599, "SibSp"] = 99

    annotations = [
        {
            "error_type": "invalid_value",
            "row_number": 500,
            "record_id": "500",
            "column_name": "Age",
            "corrupted_value": "-5",
            "expected_value": str(clean_df.loc[499, "Age"]),
        },
        {
            "error_type": "anomaly",
            "row_number": 600,
            "record_id": "600",
            "column_name": "SibSp",
            "corrupted_value": "99",
            "expected_value": "0",
        },
    ]

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={
            "name": "Titanic 866 Pre-Existing Missing Bench",
            "annotations_json": json.dumps(annotations),
        },
        files={
            "corrupted_file": ("titanic_corr.csv", io.BytesIO(corr_df.to_csv(index=False).encode()), "text/csv"),
            "clean_file": ("titanic_clean.csv", io.BytesIO(clean_df.to_csv(index=False).encode()), "text/csv"),
        },
    )
    assert up.status_code == 201, up.text
    bench_id = up.json()["benchmark"]["id"]

    ev = client.post(
        "/api/evaluation/run",
        json={"benchmark_id": bench_id, "auto_apply_mode": "none"},
    )
    assert ev.status_code == 201, ev.text
    res = ev.json()
    det = res["detection_metrics"]

    pre = det["pre_existing_missing"]
    assert pre["available"] is True
    assert pre["total"] == 866
    assert pre["raw_missing_detected_total"] == 866
    assert pre["by_column"] == {"Cabin": 687, "Age": 177, "Embarked": 2}

    mv = det["agents"]["missing_value"]
    # Missing Value Agent still detected all 866 legitimately missing cells, yet FP == 0!
    assert mv["raw_predicted_count"] == 866
    assert mv["pre_existing_missing_count"] == 866
    assert mv["fp"] == 0
    assert mv["tp"] == 0
    assert mv["fn"] == 0

    # Overall FP must equal only non-missing agent FPs (anomaly/invalid_value), NEVER 866+!
    other_fps = sum(
        v["fp"] for k, v in det["agents"].items() if k != "missing_value"
    )
    assert det["overall"]["fp"] == other_fps
    assert det["overall"]["fp"] < 866

    # Correction suggestions from Missing Value Agent were still preserved cleanly
    assert res["correction_metrics"]["total_suggested_corrections"] >= 1

    # Report markdown exposes pre-existing missing breakdown
    rep = client.get(f"/api/evaluation/{res['id']}/report")
    assert rep.status_code == 200
    assert "**Pre-Existing Missing Values (Excluded from False Positives):** 866" in rep.text
    assert "Cabin: 687" in rep.text


def test_injected_missing_values_evaluated_separately_from_pre_existing_missing():
    """
    When explicit GT missing_value annotations exist alongside pre-existing NaNs,
    injected missing values evaluate cleanly via TP/FP/FN while pre-existing NaNs remain separate.
    """
    from app.evaluation.detection_metrics import evaluate_detection

    clean_df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5],
            "Age": [22.0, None, 26.0, 35.0, None],      # rows 2, 5 pre-existing NaN
            "Cabin": [None, "C85", None, "C123", "E46"], # rows 1, 3 pre-existing NaN
        }
    )
    # Row 1 Age and Row 4 Age intentionally corrupted to NaN
    corr_df = pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5],
            "Age": [None, None, 26.0, None, None],
            "Cabin": [None, "C85", None, "C123", "E46"],
        }
    )
    annotations = [
        {"error_type": "missing_value", "row_number": 1, "record_id": "1", "column_name": "Age", "expected_value": "22"},
        {"error_type": "missing_value", "row_number": 4, "record_id": "4", "column_name": "Age", "expected_value": "35"},
    ]
    missing_report = {
        "column_stats": [
            # Detects all 4 pre-existing + row 1 injected (row 4 missed -> FN=1), plus 1 bogus FP on row 3 Age
            {"column": "Age", "per_row_proposals": {1: {}, 2: {}, 3: {}, 5: {}}},
            {"column": "Cabin", "per_row_proposals": {1: {}, 3: {}}},
        ],
        "findings": [],
    }

    det = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report=missing_report,
        duplicate_report={},
        anomaly_report={},
        corrupted_df=corr_df,
        clean_ref_df=clean_df,
    )
    assert det["pre_existing_missing"]["total"] == 4
    assert det["pre_existing_missing"]["by_column"] == {"Age": 2, "Cabin": 2}

    mv = det["agents"]["missing_value"]
    assert mv["raw_predicted_count"] == 6
    assert mv["pre_existing_missing_count"] == 4
    assert mv["tp"] == 1  # Row 1 Age
    assert mv["fp"] == 1  # Row 3 Age (not missing in clean/corr and not in GT!)
    assert mv["fn"] == 1  # Row 4 Age missed
    assert mv["precision"] == 0.5
    assert mv["recall"] == 0.5


def test_titanic_anomaly_excludes_clean_outliers_and_reconciles_invalid_value_overlap():
    """
    Reproduce Titanic Evaluation #16 anomaly findings:
    - Legitimate extreme observations unchanged from Clean Reference (Fare, SibSp, Parch)
      remain in raw anomaly predictions (Anomalies tab untouched) but are classified as
      `pre_existing_outliers`, not False Positives.
    - Extreme Age errors (999, 250) caught by Invalid Value Agent and skipped by Anomaly Agent
      are reconciled without double-counting (no Invalid Value FP + Anomaly FN penalty).
    - Injected corruptions labeled `invalid_value` (Pclass=9, Fare=-100, Parch=-3) caught by
      Anomaly Agent are excluded from Anomaly FP without artificially boosting Invalid Value TP.
    - A spurious anomaly prediction on a changed non-GT cell still counts strictly as FP=1.
    """
    import numpy as np
    from app.evaluation.adapters import TabularEvaluationAdapter, select_evaluation_pipeline
    from app.evaluation.detection_metrics import evaluate_detection

    n = 120
    rng = np.random.default_rng(19)
    fares = np.round(rng.uniform(7.5, 25.0, size=n), 2)
    # Inject legitimate high 1st-class Titanic-like clean fares (unchanged in corrupted input)
    fares[3] = 53.1
    fares[27] = 263.0
    fares[65] = 512.33
    sibsp = np.zeros(n, dtype=int)
    sibsp[7] = 3
    sibsp[16] = 4
    sibsp[59] = 5
    parch = np.zeros(n, dtype=int)
    parch[25] = 5

    clean_df = pd.DataFrame(
        {
            "PassengerId": list(range(1, n + 1)),
            "Survived": [i % 2 for i in range(n)],
            "Pclass": [(i % 3) + 1 for i in range(n)],
            "Age": np.round(rng.uniform(18.0, 50.0, size=n), 1),
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fares,
        }
    )
    corr_df = clean_df.copy()
    # Injected GT anomalies (including Age=999 and Age=250 which Invalid Value catches first!)
    corr_df.loc[3, "Age"] = 999.0     # row 4
    corr_df.loc[34, "Age"] = 250.0    # row 35
    corr_df.loc[9, "Fare"] = 9999.0   # row 10
    corr_df.loc[4, "SibSp"] = 99      # row 5
    # Injected GT invalid values caught statistically by Anomaly Agent
    corr_df.loc[6, "Pclass"] = 9      # row 7
    corr_df.loc[15, "Fare"] = -100.0  # row 16
    # Non-GT change on row 80 Fare so we verify genuine unexplained change -> true FP if flagged
    corr_df.loc[79, "Fare"] = 9500.0

    sel = select_evaluation_pipeline(raw_filename="titanic_anom.csv", explicit_dataset_type="tabular")
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        from pathlib import Path

        p = Path(td) / "titanic_anom.csv"
        corr_df.to_csv(p, index=False)
        res = TabularEvaluationAdapter().execute(
            selection=sel,
            source_path=p,
            source_file_type="csv",
            auto_apply_mode="none",
        )
    tpay = res.tabular_payload
    # Thresholds/agent output unchanged: Anomalies tab still retains legitimate high Fare/SibSp extremes!
    raw_anoms = {(int(a["row_number"]), a["column_name"]) for a in tpay["anomaly_report"]["anomalies"]}
    assert (28, "Fare") in raw_anoms
    assert (66, "Fare") in raw_anoms
    assert (80, "Fare") in raw_anoms  # unexplained 9500 non-GT corruption
    # Age=999 & Age=250 were caught by Invalid Value Agent and skipped by Anomaly Agent
    inv_cells = {(int(x["row_number"]), x["column_name"]) for x in tpay["invalid_report"]["invalid_findings"]}
    assert (4, "Age") in inv_cells
    assert (35, "Age") in inv_cells
    assert (4, "Age") not in raw_anoms
    assert (35, "Age") not in raw_anoms

    annotations = [
        {"error_type": "anomaly", "row_number": 4, "record_id": "4", "column_name": "Age", "expected_value": str(clean_df.loc[3, "Age"])},
        {"error_type": "anomaly", "row_number": 35, "record_id": "35", "column_name": "Age", "expected_value": str(clean_df.loc[34, "Age"])},
        {"error_type": "anomaly", "row_number": 10, "record_id": "10", "column_name": "Fare", "expected_value": str(clean_df.loc[9, "Fare"])},
        {"error_type": "anomaly", "row_number": 5, "record_id": "5", "column_name": "SibSp", "expected_value": "0"},
        {"error_type": "invalid_value", "row_number": 7, "record_id": "7", "column_name": "Pclass", "expected_value": str(clean_df.loc[6, "Pclass"])},
        {"error_type": "invalid_value", "row_number": 16, "record_id": "16", "column_name": "Fare", "expected_value": str(clean_df.loc[15, "Fare"])},
    ]

    det = evaluate_detection(
        has_ground_truth=True,
        annotations=annotations,
        missing_report=tpay["missing_report"],
        duplicate_report=tpay["duplicate_report"],
        anomaly_report=tpay["anomaly_report"],
        invalid_report=tpay["invalid_report"],
        corrupted_df=corr_df,
        clean_ref_df=clean_df,
    )

    # Clean extreme Fares/SibSp are separated into pre_existing_outliers, not counted as FP
    pre_out = det["pre_existing_outliers"]
    assert pre_out["available"] is True
    assert pre_out["total"] >= 3
    assert pre_out["by_column"].get("Fare", 0) >= 2

    anom = det["agents"]["anomaly"]
    assert anom["raw_predicted_count"] == len(raw_anoms)
    assert anom["tp"] == 4  # rows 5, 10 direct + rows 4, 35 via Invalid Value deduplication
    assert anom["fn"] == 0
    assert anom["fp"] == 1  # ONLY row 80 Fare=9500 (genuine unexplained non-GT difference!)
    assert anom["cross_agent_reconciled_tp_count"] == 2
    assert anom["cross_agent_overlap_count"] == 1  # unconfigured Pclass=9 caught statistically by Anomaly Agent

    inv = det["agents"]["invalid_value"]
    assert inv["fp"] == 0  # Age=999 & Age=250 not double-penalized as Invalid Value FP!
    assert inv["tp"] == 1  # Fare=-100 caught directly as semantic non-negative Invalid Value
    assert inv["fn"] == 1  # unconfigured Pclass=9 without explicit range rule left to Anomaly Agent


def test_cross_agent_overlap_reconciliation_synthetic():
    """
    When Anomaly Agent statistically catches an `invalid_value`-labeled GT cell
    that Invalid Value Agent missed, evaluation excludes it from Anomaly FP
    without artificially boosting Invalid Value TP.
    """
    from app.evaluation.detection_metrics import evaluate_detection

    clean_df = pd.DataFrame({"PassengerId": [1, 2, 3], "Metric": [10.0, 12.0, 11.0]})
    corr_df = pd.DataFrame({"PassengerId": [1, 2, 3], "Metric": [10.0, 999.0, 11.0]})
    det = evaluate_detection(
        has_ground_truth=True,
        annotations=[{"error_type": "invalid_value", "row_number": 2, "record_id": "2", "column_name": "Metric", "expected_value": "12.0"}],
        missing_report={},
        duplicate_report={},
        anomaly_report={"anomalies": [{"row_number": 2, "column_name": "Metric", "observed_value": "999.0"}]},
        invalid_report={"invalid_findings": []},
        corrupted_df=corr_df,
        clean_ref_df=clean_df,
    )
    assert det["agents"]["anomaly"]["fp"] == 0
    assert det["agents"]["anomaly"]["cross_agent_overlap_count"] == 1
    assert det["agents"]["invalid_value"]["tp"] == 0
    assert det["agents"]["invalid_value"]["fn"] == 1
    assert det["agents"]["invalid_value"]["caught_by_other_agent_fn_count"] == 1



