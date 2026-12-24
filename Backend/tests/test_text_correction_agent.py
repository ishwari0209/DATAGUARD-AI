"""Comprehensive tests for Text Correction Agent, review lifecycle, bulk guard, apply, undo, history & export."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.text.text_correction_agent import TextCorrectionAgent
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def text_corr_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    text_dir = tmp_path / "text_datasets"
    cleaned_dir = tmp_path / "cleaned"
    pending_dir = tmp_path / "pending_uploads"
    for d in (text_dir, cleaned_dir, pending_dir):
        d.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "TEXT_UPLOAD_DIR", str(text_dir))
    monkeypatch.setattr(settings, "CLEANED_DIR", str(cleaned_dir))
    monkeypatch.setattr(settings, "PENDING_UPLOAD_DIR", str(pending_dir))
    monkeypatch.setattr("app.main.init_db", lambda: None)

    claims = {
        "uid": "text-corr-alice",
        "email": "alice.corr@dataguard.ai",
        "name": "Alice TextQA",
    }

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "claims": claims,
                "text_dir": text_dir,
                "cleaned_dir": cleaned_dir,
                "session_local": TestingSessionLocal,
            }
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _upload_and_analyze_text(
    client: TestClient,
    filename: str,
    raw_bytes: bytes,
    mime_type: str,
    analyze_config: dict | None = None,
) -> tuple[int, int]:
    up = client.post(
        "/api/text-datasets/upload",
        files={"file": (filename, raw_bytes, mime_type)},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]

    start = client.post(
        f"/api/text-datasets/{ds_id}/analyze",
        json=analyze_config or {},
    )
    assert start.status_code == 202, start.text
    run_id = start.json()["id"]
    return ds_id, run_id


def test_text_correction_agent_generates_all_categories_and_semantic_manual_guard() -> None:
    sample_issues = [
        {
            "agent_name": "Missing Text Agent",
            "issue_category": "missing_text",
            "issue_type": "null_placeholder",
            "severity": "medium",
            "record_id": "r1",
            "row_number": 1,
            "field_name": "text",
            "original_text": "N/A",
            "explanation": "Placeholder token.",
            "details": {},
        },
        {
            "agent_name": "Duplicate Text Agent",
            "issue_category": "duplicate_text",
            "issue_type": "exact_duplicate",
            "severity": "high",
            "record_id": "r2",
            "row_number": 2,
            "field_name": "text",
            "original_text": "Duplicate row text.",
            "matched_record_id": "r0",
            "matched_text": "Duplicate row text.",
            "similarity_score": 1.0,
            "explanation": "Exact copy of r0.",
            "details": {"duplicate_method": "exact", "anchor_row_number": 1},
        },
        {
            "agent_name": "Duplicate Text Agent",
            "issue_category": "duplicate_text",
            "issue_type": "semantic_duplicate",
            "severity": "medium",
            "record_id": "r3",
            "row_number": 3,
            "field_name": "text",
            "original_text": "Delivery was very quick.",
            "matched_record_id": "r0",
            "matched_text": "Fast shipping speed.",
            "similarity_score": 0.91,
            "explanation": "Semantic similarity.",
            "details": {"duplicate_method": "semantic"},
        },
        {
            "agent_name": "Text Noise Agent",
            "issue_category": "text_noise",
            "issue_type": "html_tags",
            "severity": "medium",
            "record_id": "r4",
            "row_number": 4,
            "field_name": "text",
            "original_text": "<p>Great   product!</p>",
            "suggested_correction": "Great   product!",
            "explanation": "HTML tag found.",
            "details": {},
        },
        {
            "agent_name": "Spelling & Grammar Agent",
            "issue_category": "spelling_grammar",
            "issue_type": "spelling_error",
            "severity": "medium",
            "record_id": "r5",
            "row_number": 5,
            "field_name": "text",
            "original_text": "Fast shippment arrived.",
            "suggested_correction": "Fast shipment arrived.",
            "explanation": "Spelling error.",
            "details": {"misspellings": [{"word": "shippment", "suggestion": "shipment"}]},
        },
        {
            "agent_name": "Text Structure & Label Agent",
            "issue_category": "structure_label",
            "issue_type": "inconsistent_category",
            "severity": "medium",
            "record_id": "r6",
            "row_number": 6,
            "field_name": "label",
            "original_text": "Positive ",
            "suggested_correction": "positive",
            "explanation": "Label casing mismatch.",
            "details": {"canonical_label": "positive"},
        },
    ]

    out = TextCorrectionAgent().generate_suggestions(sample_issues, records=[])
    suggestions = out["suggestions"]
    assert len(suggestions) == 6
    for s in suggestions:
        assert "original_text" in s
        assert "suggested_text" in s
        assert s["issue_type"]
        assert s["reasoning"]
        assert isinstance(s["evidence"], dict) and s["evidence"]["rule_applied"]
        assert 0.0 <= s["confidence"] <= 1.0
        assert s["recommended_action"]

    sem = next(s for s in suggestions if s["issue_type"] == "semantic_duplicate")
    assert sem["requires_manual_review"] is True
    assert sem["recommended_action"] == "manual_review_semantic_duplicate"

    html_sugg = next(s for s in suggestions if s["issue_type"] == "html_tags")
    assert html_sugg["requires_manual_review"] is False
    assert html_sugg["confidence"] >= 0.90


def test_csv_correction_review_bulk_guard_apply_undo_history_and_download(
    text_corr_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = text_corr_env["client"]

    # Deterministic dense embeddings so semantic duplicate detection is tested cleanly alongside exact & noise
    def fake_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=64):
        vecs = []
        for t in texts:
            low = t.lower()
            if "delivery" in low or "shipping" in low:
                v = np.array([1.0, 0.05, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            vecs.append(v / np.linalg.norm(v))
        return np.vstack(vecs)

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        fake_embeddings,
    )

    csv_bytes = (
        "id,text,label\n"
        '1,"Fast shipping and great quality product.",positive\n'
        '2,"Fast shipping and great quality product.",positive\n'
        '3,"Delivery was quick with awesome build quality.",Positive\n'
        '4,"<p>Clean support   resolved issue</p>",positive\n'
        '5,"The the order arrived safely.",positive\n'
    ).encode("utf-8")

    ds_id, run_id = _upload_and_analyze_text(
        client,
        "reviews_corr.csv",
        csv_bytes,
        "text/csv",
        analyze_config={"valid_labels": ["positive", "negative"], "semantic_threshold": 0.90},
    )

    res = client.get(f"/api/text-analysis/{run_id}/results").json()
    assert res["run"]["status"] == "completed"
    assert "Text Correction Agent" in res["run"]["agent_states"]
    suggs = res["suggestions"]
    assert len(suggs) >= 5

    # Verify every detected issue is linked to its suggestion via stable issue_id
    issue_ids = {iss["id"] for iss in res["issues"]}
    linked_ids = {s["issue_id"] for s in suggs if s.get("issue_id") is not None}
    assert issue_ids.issubset(linked_ids)
    assert all(isinstance(s["issue_id"], int) and s["issue_id"] > 0 for s in suggs)

    sem = next(s for s in suggs if s["issue_type"] == "semantic_duplicate")
    assert sem["requires_manual_review"] is True

    # Semantic duplicate CANNOT be bulk-approved
    bad_bulk = client.post(
        f"/api/text-analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": [sem["id"]], "decision": "approved"},
    )
    assert bad_bulk.status_code == 400

    # Mixed bulk-approve approves safe high-confidence items while skipping semantic/manual items
    safe_and_sem_ids = [s["id"] for s in suggs]
    bulk_res = client.post(
        f"/api/text-analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": safe_and_sem_ids, "decision": "approved"},
    )
    assert bulk_res.status_code == 200, bulk_res.text
    bulk_data = bulk_res.json()
    assert bulk_data["updated_count"] >= 3
    assert sem["id"] in bulk_data["skipped_manual_review_ids"]

    # Manual edit + approve for row 4 label or row 3 semantic (here we reject semantic duplicate so it is kept!)
    reject_sem = client.post(
        f"/api/text-suggestions/{sem['id']}/decision",
        json={"decision": "rejected", "notes": "Distinct phrasing, keep record"},
    )
    assert reject_sem.status_code == 200
    assert reject_sem.json()["suggestion"]["status"] == "rejected"

    # Apply approved corrections -> generates separate cleaned CSV
    apply_res = client.post(f"/api/text-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    apply_data = apply_res.json()
    assert apply_data["applied_count"] >= 3
    assert apply_data["cleaned_export"]["file_type"] == "csv"
    assert apply_data["cleaned_export"]["total_records"] == 4  # Exact dup row 2 dropped; 4 unique kept

    # Verify results filter by correction_status works via stable issue_id linkage
    applied_res = client.get(
        f"/api/text-analysis/{run_id}/results",
        params={"correction_status": "applied"},
    )
    assert applied_res.status_code == 200
    applied_payload = applied_res.json()
    assert len(applied_payload["issues"]) == apply_data["applied_count"]
    assert applied_payload["suggestion_counts"]["applied"] == apply_data["applied_count"]
    assert applied_payload["suggestion_counts"]["rejected"] >= 1

    # Verify original file on disk is 100% unchanged!
    stored_originals = list(text_corr_env["text_dir"].iterdir())
    assert len(stored_originals) == 1
    assert stored_originals[0].read_bytes() == csv_bytes

    # Download cleaned CSV and verify actual content fixes (HTML stripped + multi-space collapsed + repeated word removed + label normalized)
    dl = client.get(f"/api/text-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    assert "text/csv" in dl.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(dl.text)))
    assert len(rows) == 4
    row4 = next(r for r in rows if r["id"] == "4")
    assert row4["text"] == "Clean support resolved issue"
    row3 = next(r for r in rows if r["id"] == "3")
    assert row3["label"] == "positive"
    row5 = next(r for r in rows if r["id"] == "5")
    assert row5["text"] == "The order arrived safely."

    # Check unified analysis endpoint reflects applied suggestions count
    unified_runs = client.get("/api/analysis/unified?type_filter=text").json()
    assert unified_runs[0]["applied_suggestions"] >= 3

    # History & Undo test
    hist = client.get(f"/api/text-analysis/{run_id}/history").json()
    assert len(hist["history_batches"]) == 1
    assert len(hist["decision_logs"]) >= 4

    undo_res = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"export_id": apply_data["cleaned_export"]["id"], "target_status": "pending"},
    )
    assert undo_res.status_code == 200, undo_res.text
    assert undo_res.json()["reverted_count"] == apply_data["applied_count"]

    # After full undo, active cleaned download returns 404 until re-applied
    assert client.get(f"/api/text-analysis/{run_id}/cleaned/download").status_code == 404

    # Strict ownership check
    text_corr_env["claims"]["uid"] = "other-bob-uid"
    assert client.get(f"/api/text-analysis/{run_id}/suggestions").status_code == 404
    assert client.post(f"/api/text-analysis/{run_id}/apply-corrections").status_code == 404


def test_apply_failure_does_not_mark_suggestions_applied(
    text_corr_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = text_corr_env["client"]
    raw_txt = b"<p>Hello   world</p>\nSecond clean line.\n"
    _, run_id = _upload_and_analyze_text(client, "notes.txt", raw_txt, "text/plain")

    suggs = client.get(f"/api/text-analysis/{run_id}/suggestions").json()
    target_ids = [s["id"] for s in suggs]
    client.post(
        f"/api/text-analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": target_ids, "decision": "approved"},
    )

    # Simulate cleaned export write/commit failure AFTER cleaned bytes creation
    def fail_commit(*args, **kwargs):
        raise RuntimeError("Simulated persistence failure")

    with pytest.MonkeyPatch.context() as m:
        m.setattr("sqlalchemy.orm.Session.commit", fail_commit)
        with pytest.raises(RuntimeError):
            client.post(f"/api/text-analysis/{run_id}/apply-corrections")

    # Suggestions MUST still be 'approved' (never prematurely marked 'applied') and no orphaned cleaned file left!
    after_suggs = client.get(f"/api/text-analysis/{run_id}/suggestions").json()
    assert all(s["status"] == "approved" for s in after_suggs)
    assert len(list(text_corr_env["cleaned_dir"].iterdir())) == 0


def test_cleaned_export_formats_txt_json_and_jsonl(text_corr_env: dict) -> None:
    client: TestClient = text_corr_env["client"]

    # 1. TXT format preservation & inline human edit
    txt_bytes = b"<p>Hello   TXT</p>\nClean line stays intact.\n"
    _, txt_run = _upload_and_analyze_text(client, "doc.txt", txt_bytes, "text/plain")
    txt_suggs = client.get(f"/api/text-analysis/{txt_run}/suggestions").json()
    safe_ids = [s["id"] for s in txt_suggs if not s["requires_manual_review"]]
    client.post(
        f"/api/text-analysis/{txt_run}/suggestions/bulk-decision",
        json={"suggestion_ids": safe_ids, "decision": "approved"},
    )
    assert client.post(f"/api/text-analysis/{txt_run}/apply-corrections").status_code == 200
    dl_txt = client.get(f"/api/text-analysis/{txt_run}/cleaned/download")
    assert dl_txt.status_code == 200
    assert "text/plain" in dl_txt.headers["content-type"]
    assert dl_txt.text == "Hello TXT\nClean line stays intact."

    # 2. JSON format preservation (wrapper object + untouched metadata preserved)
    json_bytes = json.dumps(
        {
            "source": "audit",
            "records": [
                {"id": "j1", "comment": "<p>Spaced   JSON</p>", "priority": "high"},
                {"id": "j2", "comment": "The the untouched extra field check.", "priority": "low"},
            ],
        }
    ).encode("utf-8")
    _, json_run = _upload_and_analyze_text(client, "audit.json", json_bytes, "application/json")
    jsuggs = client.get(f"/api/text-analysis/{json_run}/suggestions").json()
    jsafe = [s["id"] for s in jsuggs if not s["requires_manual_review"]]
    client.post(
        f"/api/text-analysis/{json_run}/suggestions/bulk-decision",
        json={"suggestion_ids": jsafe, "decision": "approved"},
    )
    assert client.post(f"/api/text-analysis/{json_run}/apply-corrections").status_code == 200
    dl_json = client.get(f"/api/text-analysis/{json_run}/cleaned/download")
    assert dl_json.status_code == 200
    parsed_json = json.loads(dl_json.text)
    assert parsed_json["source"] == "audit"
    assert parsed_json["records"][0]["comment"] == "Spaced JSON"
    assert parsed_json["records"][0]["priority"] == "high"
    assert parsed_json["records"][1]["comment"] == "The untouched extra field check."

    # 3. JSONL format preservation
    jsonl_bytes = (
        '{"id": "l1", "text": "<b>Line   one</b>", "meta": 1}\n'
        '{"id": "l2", "text": "Exact line", "meta": 2}\n'
        '{"id": "l3", "text": "Exact line", "meta": 3}\n'
    ).encode("utf-8")
    _, jl_run = _upload_and_analyze_text(client, "events.jsonl", jsonl_bytes, "application/jsonl")
    jlsuggs = client.get(f"/api/text-analysis/{jl_run}/suggestions").json()
    jlsafe = [s["id"] for s in jlsuggs if not s["requires_manual_review"]]
    client.post(
        f"/api/text-analysis/{jl_run}/suggestions/bulk-decision",
        json={"suggestion_ids": jlsafe, "decision": "approved"},
    )
    assert client.post(f"/api/text-analysis/{jl_run}/apply-corrections").status_code == 200
    dl_jl = client.get(f"/api/text-analysis/{jl_run}/cleaned/download")
    assert dl_jl.status_code == 200
    jl_lines = [json.loads(line) for line in dl_jl.text.strip().splitlines()]
    assert len(jl_lines) == 2
    assert jl_lines[0]["text"] == "Line one"
    assert jl_lines[0]["meta"] == 1


def test_missing_text_delete_row_fill_and_undo_restores_exact_order(text_corr_env: dict) -> None:
    """Verify Missing Text: empty & whitespace -> Delete Row; null -> Fill or Delete Row; undo restores full row & order."""
    client: TestClient = text_corr_env["client"]

    records = [
        {"id": "m1", "text": "Valid opening record stays untouched.", "tag": "alpha"},
        {"id": "m2", "text": "", "tag": "beta"},
        {"id": "m3", "text": "   \t  ", "tag": "gamma"},
        {"id": "m4", "text": None, "tag": "delta"},
        {"id": "m5", "text": "Valid closing record stays untouched.", "tag": "epsilon"},
    ]
    raw_json = json.dumps(records).encode("utf-8")
    _, run_id = _upload_and_analyze_text(
        client,
        "missing_cases.json",
        raw_json,
        "application/json",
    )

    suggs = client.get(
        f"/api/text-analysis/{run_id}/suggestions",
        params={"category": "missing_text"},
    ).json()
    by_type = {s["issue_type"]: s for s in suggs}

    assert by_type["empty_string"]["recommended_action"] == "delete_row"
    assert by_type["whitespace_only"]["recommended_action"] == "delete_row"
    assert by_type["null_value"]["recommended_action"] == "fill_missing_text"

    # Empty fill_missing_text approval must be rejected
    blank_fill = client.post(
        f"/api/text-suggestions/{by_type['null_value']['id']}/decision",
        json={"decision": "approved", "selected_action": "fill_missing_text", "edited_text": "   "},
    )
    assert blank_fill.status_code == 400

    # Approve delete_row for empty & whitespace-only records
    r_empty = client.post(
        f"/api/text-suggestions/{by_type['empty_string']['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_row", "confirm_destructive": True},
    )
    assert r_empty.status_code == 200
    assert r_empty.json()["suggestion"]["recommended_action"] == "delete_row"
    assert r_empty.json()["suggestion"]["evidence"]["affected_record_ids"] == ["m2"]

    r_ws = client.post(
        f"/api/text-suggestions/{by_type['whitespace_only']['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_row", "confirm_destructive": True},
    )
    assert r_ws.status_code == 200

    # Null value -> user chooses Fill Missing Text with replacement text
    r_null = client.post(
        f"/api/text-suggestions/{by_type['null_value']['id']}/decision",
        json={
            "decision": "approved",
            "selected_action": "fill_missing_text",
            "edited_text": "Customer confirmed delivery arrived on time.",
        },
    )
    assert r_null.status_code == 200
    assert r_null.json()["suggestion"]["recommended_action"] == "fill_missing_text"

    # Apply approved corrections
    apply_res = client.post(f"/api/text-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    assert apply_res.json()["applied_count"] == 3
    assert apply_res.json()["cleaned_export"]["total_records"] == 3

    dl = client.get(f"/api/text-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    cleaned_rows = json.loads(dl.text)
    assert [r["id"] for r in cleaned_rows] == ["m1", "m4", "m5"]
    assert cleaned_rows[1]["text"] == "Customer confirmed delivery arrived on time."
    assert cleaned_rows[1]["tag"] == "delta"

    # Verify history records the deletions
    hist = client.get(f"/api/text-analysis/{run_id}/history").json()
    assert any(log["decision"] == "applied" and log["after_value"] == "[row deleted]" for log in hist["decision_logs"])

    # Undo ONLY the empty_string deletion -> restores complete m2 row back between m1 and m4!
    undo_res = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"suggestion_id": by_type["empty_string"]["id"], "target_status": "pending"},
    )
    assert undo_res.status_code == 200, undo_res.text
    dl_after_undo = client.get(f"/api/text-analysis/{run_id}/cleaned/download")
    assert dl_after_undo.status_code == 200
    restored_rows = json.loads(dl_after_undo.text)
    assert [r["id"] for r in restored_rows] == ["m1", "m2", "m4", "m5"]
    assert restored_rows[1] == {"id": "m2", "text": "", "tag": "beta"}

    # Null value -> user can also choose Delete Row
    r_null_undo = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"suggestion_id": by_type["null_value"]["id"], "target_status": "pending"},
    )
    assert r_null_undo.status_code == 200
    r_null_del = client.post(
        f"/api/text-suggestions/{by_type['null_value']['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_row", "confirm_destructive": True},
    )
    assert r_null_del.status_code == 200
    assert client.post(f"/api/text-analysis/{run_id}/apply-corrections").status_code == 200
    rows_after_null_del = json.loads(client.get(f"/api/text-analysis/{run_id}/cleaned/download").text)
    assert [r["id"] for r in rows_after_null_del] == ["m1", "m2", "m5"]


def test_duplicate_text_three_resolutions_manual_guards_and_undo(
    text_corr_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Duplicate Text: Keep Original & Delete Copy, Keep Both, Delete Both (confirmed), manual guards & undo."""
    client: TestClient = text_corr_env["client"]

    def fake_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=64):
        vecs = []
        for t in texts:
            low = t.lower()
            if "battery" in low or "charge" in low:
                v = np.array([1.0, 0.04, 0.0], dtype=np.float32)
            elif "speaker" in low:
                v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            vecs.append(v / np.linalg.norm(v))
        return np.vstack(vecs)

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        fake_embeddings,
    )

    csv_bytes = (
        "id,text,note\n"
        'd1,"Excellent battery durability.",anchor1\n'
        'd2,"Excellent battery durability.",copy1\n'
        'd3,"  excellent battery   durability. ",norm1\n'
        'd4,"Great speaker sound clarity for music.",anchor2\n'
        'd5,"Great speaker sound clarity for music.",copy2\n'
        'd6,"Battery charge lasts all week cleanly.",sem1\n'
        'd7,"Completely unrelated record stays intact.",clean7\n'
    ).encode("utf-8")

    _, run_id = _upload_and_analyze_text(
        client,
        "dup_modes.csv",
        csv_bytes,
        "text/csv",
        analyze_config={"semantic_threshold": 0.90},
    )

    suggs = client.get(
        f"/api/text-analysis/{run_id}/suggestions",
        params={"category": "duplicate_text"},
    ).json()
    by_rec = {s["record_id"]: s for s in suggs}

    assert by_rec["d2"]["recommended_action"] == "keep_original_delete_copy"
    assert by_rec["d2"]["requires_manual_review"] is False
    assert by_rec["d3"]["issue_type"] == "normalized_duplicate"
    assert by_rec["d3"]["requires_manual_review"] is True
    assert by_rec["d6"]["issue_type"] == "semantic_duplicate"
    assert by_rec["d6"]["requires_manual_review"] is True
    assert by_rec["d6"]["evidence"]["reference_values"]["safe_default_action"] == "keep_both"

    # Normalized & semantic duplicates CANNOT be bulk-approved
    assert (
        client.post(
            f"/api/text-analysis/{run_id}/suggestions/bulk-decision",
            json={"suggestion_ids": [by_rec["d3"]["id"], by_rec["d6"]["id"]], "decision": "approved"},
        ).status_code
        == 400
    )

    # Delete Both MUST fail without explicit confirm_destructive=True
    unconfirmed_del_both = client.post(
        f"/api/text-suggestions/{by_rec['d5']['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_both", "confirm_destructive": False},
    )
    assert unconfirmed_del_both.status_code == 400

    # Option A (d2): Keep Original (d1) & Delete Copy (d2)
    assert (
        client.post(
            f"/api/text-suggestions/{by_rec['d2']['id']}/decision",
            json={"decision": "approved", "selected_action": "keep_original_delete_copy"},
        ).status_code
        == 200
    )
    # Option B (d3 normalized & d6 semantic): Keep Both
    assert (
        client.post(
            f"/api/text-suggestions/{by_rec['d3']['id']}/decision",
            json={"decision": "approved", "selected_action": "keep_both"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/text-suggestions/{by_rec['d6']['id']}/decision",
            json={"decision": "approved", "selected_action": "keep_both"},
        ).status_code
        == 200
    )
    # Option C (d5): Delete Both (d4 AND d5) with confirmation
    del_both_res = client.post(
        f"/api/text-suggestions/{by_rec['d5']['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_both", "confirm_destructive": True},
    )
    assert del_both_res.status_code == 200
    assert set(del_both_res.json()["suggestion"]["evidence"]["affected_record_ids"]) == {"d4", "d5"}

    # Apply approved corrections -> d2, d4, d5 removed; d1, d3, d6, d7 preserved!
    apply_res = client.post(f"/api/text-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    rows = list(csv.DictReader(io.StringIO(client.get(f"/api/text-analysis/{run_id}/cleaned/download").text)))
    assert [r["id"] for r in rows] == ["d1", "d3", "d6", "d7"]

    # Undo ONLY Delete Both (d5) -> restores BOTH d4 and d5 at their exact original positions!
    undo_res = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"suggestion_id": by_rec["d5"]["id"], "target_status": "pending"},
    )
    assert undo_res.status_code == 200, undo_res.text
    restored = list(csv.DictReader(io.StringIO(client.get(f"/api/text-analysis/{run_id}/cleaned/download").text)))
    assert [r["id"] for r in restored] == ["d1", "d3", "d4", "d5", "d6", "d7"]
    assert restored[2]["note"] == "anchor2"
    assert restored[3]["note"] == "copy2"
