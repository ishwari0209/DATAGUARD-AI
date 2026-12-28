"""Comprehensive regression tests for automatic CSV delimiter detection and end-to-end persistence."""

from __future__ import annotations

import hashlib
import io
import json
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
from app.services.conversation_preprocessing import _parse_conversation_rows
from app.services.profiling_service import validate_and_profile_bytes
from app.services.text_preprocessing import preprocess_text_bytes
from app.utils.validators import (
    DatasetValidationError,
    detect_csv_delimiter_from_text,
    inspect_csv_structure,
    validate_csv_structure,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture()
def delimiter_env(tmp_path, monkeypatch):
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
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "5")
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

    current_claims = {
        "uid": "firebase-uid-delim",
        "email": "delim@dataguard.ai",
        "name": "Delimiter Tester",
    }

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: current_claims

    with TestClient(app) as client:
        yield client, dirs

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# Unit tests: delimiter detection, quotes, empties, inconsistent & malformed CSV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("delim", "label"),
    [
        (",", "Comma (,)"),
        (";", "Semicolon (;)"),
        ("\t", "Tab (\\t)"),
        ("|", "Pipe (|)"),
    ],
)
def test_detect_all_four_delimiters_with_quotes_and_empties(delim: str, label: str):
    lines = [
        delim.join(["id", "customer_name", "notes", "score", "status"]),
        delim.join(["1", f'"Doe{delim} John"', f'"multi{delim}val ""ok"""', "91.5", "active"]),
        delim.join(["2", '""', "", "84.0", "inactive"]),
        delim.join(["3", '"Smith, Jane"', '"plain note"', "", "active"]),
    ]
    text = "\n".join(lines) + "\n"
    det = detect_csv_delimiter_from_text(text)

    assert det.delimiter == delim
    assert det.delimiter_label == label
    assert det.is_ambiguous is False
    assert det.candidates[0]["column_count"] == 5

    profiled = validate_and_profile_bytes(
        "sample.csv",
        text.encode("utf-8"),
        max_bytes=5 * 1024 * 1024,
        max_mb=5,
    )
    assert [c.name for c in profiled.columns] == ["id", "customer_name", "notes", "score", "status"]
    assert profiled.total_rows == 3
    assert profiled.csv_delimiter == delim
    assert profiled.csv_delimiter_label == label
    assert profiled.preview_rows[0]["customer_name"] == f"Doe{delim} John"
    assert profiled.preview_rows[1]["customer_name"] is None
    assert profiled.preview_rows[1]["notes"] is None


def test_detect_17_column_semicolon_dataset_with_quoted_headers():
    csv_text = (
        '"age";"job";"marital";"education";"default";"balance";"housing";"loan";'
        '"contact";"day";"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"\n'
        '58;"management";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;"unknown";"no"\n'
        '44;"technician";"single";"secondary";"no";29;"yes";"no";"unknown";5;"may";151;1;-1;0;"unknown";"no"\n'
        '33;"entrepreneur";"married";"secondary";"no";2;"yes";"yes";"unknown";5;"may";76;1;-1;0;"unknown";"no"\n'
        '47;"blue-collar";"married";"unknown";"no";;"yes";"no";"unknown";5;"may";92;1;-1;0;"unknown";"no"\n'
    )
    profiled = validate_and_profile_bytes(
        "bank-full.csv",
        csv_text.encode("utf-8"),
        max_bytes=5 * 1024 * 1024,
        max_mb=5,
    )
    assert profiled.csv_delimiter == ";"
    assert profiled.csv_delimiter_label == "Semicolon (;)"
    assert profiled.total_columns == 17
    col_names = [c.name for c in profiled.columns]
    assert col_names[:5] == ["age", "job", "marital", "education", "default"]
    assert col_names[-1] == "y"
    assert profiled.total_rows == 4


def test_inconsistent_rows_and_malformed_quotes_rejected():
    inconsistent = (
        "a;b;c\n"
        "1;2;3\n"
        "4;5\n"
    ).encode("utf-8")
    with pytest.raises(DatasetValidationError):
        validate_and_profile_bytes(
            "bad_rows.csv",
            inconsistent,
            max_bytes=5 * 1024 * 1024,
            max_mb=5,
        )

    unterminated_quote = (
        "a;b;c\n"
        '1;"unclosed quote;3\n'
        "4;5;6\n"
    ).encode("utf-8")
    with pytest.raises(DatasetValidationError):
        validate_and_profile_bytes(
            "malformed.csv",
            unterminated_quote,
            max_bytes=5 * 1024 * 1024,
            max_mb=5,
        )


def test_ambiguous_csv_flagged_until_explicit_delimiter_given():
    ambiguous_text = (
        "a;b|c\n"
        "1;2|3\n"
        "4;5|6\n"
    )
    det = detect_csv_delimiter_from_text(ambiguous_text)
    assert det.is_ambiguous is True
    assert {c["delimiter"] for c in det.candidates} >= {";", "|"}

    profiled = validate_and_profile_bytes(
        "ambiguous.csv",
        ambiguous_text.encode("utf-8"),
        max_bytes=5 * 1024 * 1024,
        max_mb=5,
        explicit_delimiter="|",
        reject_ambiguous_delimiter=True,
    )
    assert profiled.csv_delimiter == "|"
    assert [c.name for c in profiled.columns] == ["a;b", "c"]
    assert profiled.total_rows == 2


# ---------------------------------------------------------------------------
# End-to-end API tests across upload, preview, classification, cleaning & eval
# ---------------------------------------------------------------------------


def test_semicolon_bank_style_csv_end_to_end_lifecycle(delimiter_env):
    client, dirs = delimiter_env

    # 17-column semicolon CSV with missing balance value on row 3 & quoted separator inside job
    raw_bytes = (
        '"age";"job";"marital";"education";"default";"balance";"housing";"loan";'
        '"contact";"day";"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"\n'
        '58;"management, senior";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;"unknown";"no"\n'
        '44;"technician";"single";"secondary";"no";29;"yes";"no";"unknown";5;"may";151;1;-1;0;"unknown";"no"\n'
        '33;"entrepreneur";"married";"secondary";"no";;"yes";"yes";"unknown";5;"may";76;1;-1;0;"unknown";"no"\n'
        '47;"blue-collar";"married";"unknown";"no";1506;"yes";"no";"unknown";5;"may";92;1;-1;0;"unknown";"no"\n'
        '35;"admin";"single";"tertiary";"no";500;"no";"no";"cellular";10;"jun";180;2;-1;0;"unknown";"yes"\n'
    ).encode("utf-8")
    raw_hash = _sha256_bytes(raw_bytes)

    # 1. Unified Upload -> inspect status -> detects tabular + semicolon delimiter & 17 columns
    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("bank-full.csv", io.BytesIO(raw_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]
    staged = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert staged["status"] == "completed"
    assert staged["detected_type"] == "tabular"
    assert staged["csv_delimiter"] == ";"
    assert staged["csv_delimiter_label"] == "Semicolon (;)"
    assert staged["delimiter_ambiguous"] is False
    assert len(staged["available_columns"]) == 17
    assert staged["available_columns"][0] == "age"
    assert staged["available_columns"][-1] == "y"
    assert staged["sample_preview"][0]["job"] == "management, senior"

    # 2. Confirm -> persists dataset with csv_delimiter=";" and untouched original upload bytes
    conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "tabular"},
    )
    assert conf.status_code == 201, conf.text
    dataset_id = conf.json()["dataset_id"]

    # Check original uploaded file bytes on disk remain 100% immutable
    stored_files = [p for p in dirs["uploads"].rglob("*") if p.is_file()]
    assert any(_sha256_bytes(p.read_bytes()) == raw_hash for p in stored_files)

    # 3. Preview & Columns profile return all 17 columns and delimiter metadata
    prev = client.get(f"/api/datasets/{dataset_id}/preview?limit=10")
    assert prev.status_code == 200, prev.text
    prev_json = prev.json()
    assert prev_json["csv_delimiter"] == ";"
    assert prev_json["csv_delimiter_label"] == "Semicolon (;)"
    assert prev_json["dataset"]["total_columns"] == 17
    assert prev_json["dataset"]["total_rows"] == 5
    assert len(prev_json["columns"]) == 17
    assert prev_json["rows"][0]["job"] == "management, senior"

    cols_res = client.get(f"/api/datasets/{dataset_id}/columns")
    assert cols_res.status_code == 200, cols_res.text
    assert len(cols_res.json()["columns"]) == 17

    # 4. Run full analysis -> detects missing balance cleanly across 17 columns
    an = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert an.status_code in (200, 202), an.text
    run_id = an.json()["run"]["id"]
    run_res = client.get(f"/api/analysis/{run_id}/results")
    assert run_res.status_code == 200, run_res.text
    run_data = run_res.json()
    assert run_data["run"]["status"] == "completed"
    missing_suggs = [
        s for s in run_data["suggestions"]
        if s.get("target_column") == "balance" and s.get("issue_category") == "missing_value"
    ]
    assert len(missing_suggs) == 1

    # Approve and apply correction -> exported CSV keeps semicolon delimiter and re-analyzes with 17 columns
    sugg_id = missing_suggs[0]["id"]
    dec = client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": [sugg_id], "decision": "approved"},
    )
    assert dec.status_code == 200, dec.text

    applied = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert applied.status_code == 200, applied.text
    cleaned_export = applied.json()["cleaned_export"]
    export_id = cleaned_export["id"]
    assert cleaned_export["validation_report"]["dataset_version"] == "v2 (Cleaned)"

    dl = client.get(f"/api/analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    first_line = dl.content.decode("utf-8").splitlines()[0]
    assert first_line.count(";") == 16

    re_an = client.post(
        f"/api/analysis/{run_id}/reanalyze-cleaned",
        params={"export_id": export_id},
    )
    assert re_an.status_code in (200, 202), re_an.text
    re_run_id = re_an.json()["run"]["id"]
    re_res = client.get(f"/api/analysis/{re_run_id}/results").json()
    assert re_res["run"]["status"] == "completed"
    assert len(cols_res.json()["columns"]) == 17


@pytest.mark.parametrize(
    ("filename", "delim", "expected_label"),
    [
        ("standard.csv", ",", "Comma (,)"),
        ("tab_separated.csv", "\t", "Tab (\\t)"),
        ("pipe_separated.csv", "|", "Pipe (|)"),
    ],
)
def test_comma_tab_pipe_csv_upload_and_preview(delimiter_env, filename: str, delim: str, expected_label: str):
    client, _dirs = delimiter_env
    content = (
        delim.join(["record_id", "category", "amount"]) + "\n"
        + delim.join(["1", "alpha", "10.5"]) + "\n"
        + delim.join(["2", "beta", "20.0"]) + "\n"
        + delim.join(["3", "gamma", "30.25"]) + "\n"
    ).encode("utf-8")

    up = client.post(
        "/api/datasets/upload",
        files={"file": (filename, io.BytesIO(content), "text/csv")},
    )
    assert up.status_code == 201, up.text
    payload = up.json()
    assert payload["csv_delimiter"] == delim
    assert payload["csv_delimiter_label"] == expected_label
    assert payload["dataset"]["total_columns"] == 3
    assert payload["dataset"]["total_rows"] == 3


def test_ambiguous_csv_requires_manual_delimiter_in_direct_and_unified_flows(delimiter_env):
    client, _dirs = delimiter_env
    ambiguous_bytes = (
        "k;v|tag\n"
        "1;a|x\n"
        "2;b|y\n"
    ).encode("utf-8")

    # Direct upload rejects ambiguous without explicit delimiter
    bad_up = client.post(
        "/api/datasets/upload",
        files={"file": ("ambig.csv", io.BytesIO(ambiguous_bytes), "text/csv")},
    )
    assert bad_up.status_code == 400
    assert "ambiguous" in bad_up.json()["detail"].lower()

    # Direct upload succeeds with explicit delimiter
    good_up = client.post(
        "/api/datasets/upload",
        data={"delimiter": "|"},
        files={"file": ("ambig.csv", io.BytesIO(ambiguous_bytes), "text/csv")},
    )
    assert good_up.status_code == 201, good_up.text
    assert good_up.json()["csv_delimiter"] == "|"
    assert [c["name"] for c in client.get(f"/api/datasets/{good_up.json()['dataset']['id']}/preview").json()["columns"]] == ["k;v", "tag"]

    # Unified flow stages with delimiter_ambiguous=True, rejects confirm without selected_delimiter,
    # then updates preview via preview-delimiter and confirms with selected_delimiter
    st = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("ambig_unified.csv", io.BytesIO(ambiguous_bytes), "text/csv")},
    )
    assert st.status_code == 201, st.text
    pending_id = st.json()["pending_id"]
    st_json = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert st_json["status"] == "completed"
    assert st_json["delimiter_ambiguous"] is True

    reject_conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "tabular"},
    )
    assert reject_conf.status_code == 400

    re_prev = client.post(
        f"/api/datasets/unified/{pending_id}/preview-delimiter",
        json={"delimiter": ";"},
    )
    assert re_prev.status_code == 200, re_prev.text
    re_json = re_prev.json()
    assert re_json["delimiter_ambiguous"] is False
    assert re_json["csv_delimiter"] == ";"
    assert re_json["available_columns"] == ["k", "v|tag"]

    ok_conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "tabular", "selected_delimiter": ";"},
    )
    assert ok_conf.status_code == 201, ok_conf.text


def test_text_and_conversational_csv_delimiter_detection():
    text_csv = (
        "id;text;label\n"
        "1;Great battery life;positive\n"
        "2;Broken screen out of box;negative\n"
    )
    parsed = preprocess_text_bytes(text_csv.encode("utf-8"), "csv")
    assert len(parsed.records) == 2
    assert parsed.selected_text_column == "text"
    assert parsed.selected_label_column == "label"
    assert parsed.records[0].original_text == "Great battery life"

    conv_bytes = (
        "conversation_id|turn_number|speaker_role|message\n"
        "c1|1|user|Hello\n"
        "c1|2|assistant|Hi there!\n"
    ).encode("utf-8")
    _, _, _, conv_cols, conv_rows, conv_malformed = _parse_conversation_rows(conv_bytes, "csv")
    assert conv_cols == ["conversation_id", "turn_number", "speaker_role", "message"]
    assert len(conv_rows) == 2
    assert conv_malformed == []


def test_semicolon_csv_three_artifact_evaluation(delimiter_env):
    client, _dirs = delimiter_env

    clean_csv = (
        "client_id;age;job;balance;y\n"
        "101;35;admin;1200;no\n"
        "102;44;technician;850;yes\n"
        "103;58;management;2140;no\n"
    ).encode("utf-8")
    corrupted_csv = (
        "client_id;age;job;balance;y\n"
        "101;35;admin;1200;no\n"
        "102;44;technician;;yes\n"
        "103;58;management;2140;no\n"
    ).encode("utf-8")
    cleaned_csv = clean_csv

    up = client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Semicolon Delimiter Bench"},
        files={
            "corrupted_file": ("corr_semi.csv", io.BytesIO(corrupted_csv), "text/csv"),
            "clean_file": ("clean_semi.csv", io.BytesIO(clean_csv), "text/csv"),
            "cleaned_file": ("cleaned_semi.csv", io.BytesIO(cleaned_csv), "text/csv"),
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
    assert res["correction_metrics"]["correction_accuracy"] == pytest.approx(100.0, abs=0.01)
    assert res["preservation_metrics"]["preservation_rate"] == pytest.approx(100.0, abs=0.01)


def test_stale_pending_classification_self_heals_on_reupload_and_status_and_manual_preview(delimiter_env):
    """
    Reproduce the exact bank-full.csv bug:
    A previously staged CSV record lacking signals.csv_delimiter (1 unsplit column, detected_type='ambiguous')
    must NOT be returned stale on duplicate re-upload or status fetch, and manual delimiter switches via
    preview-delimiter must genuinely reparse column count, columns, signals, and sample_preview.
    """
    from app.models.text_dataset import DatasetClassification

    client, dirs = delimiter_env

    # Seed actual bank-full.csv sample (or real stored file if present)
    real_bank_path = (
        Path(__file__).resolve().parents[1]
        / "storage"
        / "pending_uploads"
        / "0c6d01b09f774350b86aa3b719d04cbc.bin"
    )
    if real_bank_path.is_file():
        bank_bytes = real_bank_path.read_bytes()
        expected_rows = 45211
    else:
        bank_bytes = (
            '"age";"job";"marital";"education";"default";"balance";"housing";"loan";'
            '"contact";"day";"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"\n'
            '58;"management";"married";"tertiary";"no";2143;"yes";"no";"unknown";5;"may";261;1;-1;0;"unknown";"no"\n'
            '44;"technician";"single";"secondary";"no";29;"yes";"no";"unknown";5;"may";151;1;-1;0;"unknown";"no"\n'
            '33;"entrepreneur";"married";"secondary";"no";2;"yes";"yes";"unknown";5;"may";76;1;-1;0;"unknown";"no"\n'
        ).encode("utf-8")
        expected_rows = 3

    # Step 1: Upload initially so user + pending file exist, then corrupt the staged record in DB to mimic pre-fix stale row
    up1 = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("bank-full.csv", io.BytesIO(bank_bytes), "text/csv")},
    )
    assert up1.status_code == 201, up1.text
    pending_id = up1.json()["pending_id"]

    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        rec = db.query(DatasetClassification).filter(DatasetClassification.pending_id == pending_id).first()
        assert rec is not None
        rec.status = "completed"
        rec.detected_type = "ambiguous"
        rec.is_ambiguous = True
        rec.available_columns = [
            'age;"job";"marital";"education";"default";"balance";"housing";"loan";"contact";"day";"month";"duration";"campaign";"pdays";"previous";"poutcome";"y"'
        ]
        rec.signals = {"total_columns": 1, "free_text_columns": [], "numeric_like_columns": []}
        rec.sample_preview = [{"age;\"job\"": "58;\"management\""}]
        db.commit()
    finally:
        db.close()

    # Step 2: Re-uploading identical bank-full.csv must NOT return the stale 1-column record
    up2 = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("bank-full.csv", io.BytesIO(bank_bytes), "text/csv")},
    )
    assert up2.status_code == 201, up2.text
    st2 = client.get(f"/api/datasets/unified/{up2.json()['pending_id']}/status").json()
    assert st2["status"] == "completed"
    assert st2["csv_delimiter"] == ";"
    assert st2["csv_delimiter_label"] == "Semicolon (;)"
    assert st2["detected_type"] == "tabular"
    assert len(st2["available_columns"]) == 17
    assert st2["available_columns"][0] == "age"
    assert st2["available_columns"][-1] == "y"

    # Step 3: Manual delimiter selection via preview-delimiter genuinely reparses backend state
    comma_prev = client.post(
        f"/api/datasets/unified/{pending_id}/preview-delimiter",
        json={"delimiter": ","},
    )
    assert comma_prev.status_code == 200, comma_prev.text
    cp = comma_prev.json()
    assert cp["csv_delimiter"] == ","
    assert len(cp["available_columns"]) == 1
    assert cp["detected_type"] == "ambiguous"

    semi_prev = client.post(
        f"/api/datasets/unified/{pending_id}/preview-delimiter",
        json={"delimiter": ";"},
    )
    assert semi_prev.status_code == 200, semi_prev.text
    sp = semi_prev.json()
    assert sp["csv_delimiter"] == ";"
    assert sp["csv_delimiter_label"] == "Semicolon (;)"
    assert sp["detected_type"] == "tabular"
    assert len(sp["available_columns"]) == 17
    assert sp["available_columns"][0] == "age"
    assert sp["available_columns"][-1] == "y"
    assert len(sp["sample_preview"][0].keys()) == 17

    # Step 4: Confirm & Preview persisted dataset
    conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "tabular", "selected_delimiter": ";"},
    )
    assert conf.status_code == 201, conf.text
    dataset_id = conf.json()["dataset_id"]

    prev = client.get(f"/api/datasets/{dataset_id}/preview?limit=10").json()
    assert prev["csv_delimiter"] == ";"
    assert prev["dataset"]["total_rows"] == expected_rows
    assert prev["dataset"]["total_columns"] == 17
    assert prev["columns"][0]["name"] == "age"
    assert prev["columns"][-1]["name"] == "y"
