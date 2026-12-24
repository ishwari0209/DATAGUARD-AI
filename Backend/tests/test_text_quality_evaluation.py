"""Tests for Before & After Data Quality Evaluation on Text datasets (DQS 0-100)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.quality_scorer import (
    compute_text_quality_scores,
    compute_weighted_dqs,
)
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def text_eval_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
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
        "uid": "text-eval-alice",
        "email": "alice.eval@dataguard.ai",
        "name": "Alice Eval",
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
            yield {"client": client}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _upload_and_run(
    client: TestClient,
    filename: str,
    raw_bytes: bytes,
    mime: str,
    analyze_config: dict | None = None,
) -> int:
    up = client.post(
        "/api/text-datasets/upload",
        files={"file": (filename, raw_bytes, mime)},
    )
    assert up.status_code == 201, up.text
    ds_id = up.json()["id"]
    res = client.post(f"/api/text-datasets/{ds_id}/analyze", json=analyze_config or {})
    assert res.status_code == 202, res.text
    return res.json()["id"]


def test_text_scorer_formula_edge_cases_and_no_double_counting() -> None:
    # 1. Empty dataset -> 0.0 everywhere
    empty_res = compute_text_quality_scores(total_records=0, issues=[])
    assert empty_res["overall_score"] == 0.0
    assert empty_res["completeness_score"] == 0.0
    assert empty_res["uniqueness_score"] == 0.0
    assert empty_res["validity_score"] == 0.0
    assert empty_res["consistency_score"] == 0.0
    assert empty_res["is_empty"] is True

    # 2. Dataset with zero detected issues -> 100.0 everywhere
    clean_res = compute_text_quality_scores(total_records=10, issues=[])
    assert clean_res["overall_score"] == 100.0
    assert clean_res["completeness_score"] == 100.0
    assert clean_res["uniqueness_score"] == 100.0
    assert clean_res["validity_score"] == 100.0
    assert clean_res["consistency_score"] == 100.0

    # 3. Record 1 has MULTIPLE validity issues (html_tags + spelling_error) -> counted ONCE for Validity!
    issues = [
        {"issue_category": "missing_text", "issue_type": "empty_string", "record_id": "r2", "row_number": 2},
        {"issue_category": "duplicate_text", "issue_type": "exact_duplicate", "record_id": "r3", "row_number": 3},
        {"issue_category": "text_noise", "issue_type": "html_tags", "record_id": "r1", "row_number": 1},
        {"issue_category": "spelling_grammar", "issue_type": "spelling_error", "record_id": "r1", "row_number": 1},
        {"issue_category": "text_noise", "issue_type": "excessive_whitespace", "record_id": "r4", "row_number": 4},
    ]
    scored = compute_text_quality_scores(total_records=4, issues=issues)
    assert scored["completeness_score"] == 75.0
    assert scored["uniqueness_score"] == 75.0
    assert scored["validity_score"] == 75.0  # Not 50.0! No double counting on row 1
    assert scored["consistency_score"] == 75.0
    expected_dqs = compute_weighted_dqs(75.0, 75.0, 75.0, 75.0)
    assert scored["overall_score"] == expected_dqs == 75.0


def test_before_after_improvement_partial_undo_and_full_undo_csv(text_eval_env: dict) -> None:
    client: TestClient = text_eval_env["client"]

    csv_bytes = (
        "id,text,label\n"
        '1,"Excellent battery life and screen clarity.",positive\n'
        '2,"Excellent battery life and screen clarity.",positive\n'
        '3,"<p>Fast   delivery service</p>",positive\n'
        '4,"The the package arrived intact.",positive\n'
        '5,"",negative\n'
    ).encode("utf-8")

    run_id = _upload_and_run(
        client,
        "eval_reviews.csv",
        csv_bytes,
        "text/csv",
        analyze_config={"enable_semantic_duplicates": False},
    )

    # 1. Before correction evaluation exists immediately; After is None
    before_res = client.get(f"/api/text-analysis/{run_id}/results").json()
    qe_before = before_res["quality_evaluation"]
    assert qe_before is not None
    assert qe_before["before"]["overall_score"] < 100.0
    assert qe_before["after"] is None
    assert qe_before["comparison"] is None
    orig_before_score = qe_before["before"]["overall_score"]

    # 2. Approve safe fixes + Delete Row on empty string
    suggs = before_res["suggestions"]
    empty_sugg = next(s for s in suggs if s["issue_type"] == "empty_string")
    safe_ids = [s["id"] for s in suggs if not s["requires_manual_review"]]
    assert len(safe_ids) >= 3

    assert (
        client.post(
            f"/api/text-analysis/{run_id}/suggestions/bulk-decision",
            json={"suggestion_ids": safe_ids, "decision": "approved"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/text-suggestions/{empty_sugg['id']}/decision",
            json={"decision": "approved", "selected_action": "delete_row", "confirm_destructive": True},
        ).status_code
        == 200
    )

    # 3. Apply -> genuine score improvement recorded on actual cleaned CSV!
    apply_res = client.post(f"/api/text-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    qe_after = apply_res.json()["quality_evaluation"]
    assert qe_after["before"]["overall_score"] == orig_before_score  # Preserved untouched
    assert qe_after["after"]["overall_score"] == 100.0
    assert qe_after["comparison"]["overall_delta"] > 0.0
    assert qe_after["comparison"]["outcome"] == "improved"

    # Verify persisted GET results & history batch reflect updated evaluation
    results_after = client.get(f"/api/text-analysis/{run_id}/results").json()
    assert results_after["quality_evaluation"]["after"]["overall_score"] == 100.0
    hist = client.get(f"/api/text-analysis/{run_id}/history").json()
    assert hist["history_batches"][-1]["quality_score_after"] == 100.0

    # 4. Partial Undo (revert ONLY empty_string deletion) -> score drops cleanly from 100.0 on partial export!
    partial_undo = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"suggestion_id": empty_sugg["id"], "target_status": "pending"},
    )
    assert partial_undo.status_code == 200
    qe_partial = partial_undo.json()["quality_evaluation"]
    assert qe_partial["before"]["overall_score"] == orig_before_score
    assert qe_partial["after"]["overall_score"] < 100.0
    assert qe_partial["after"]["completeness_score"] < 100.0

    # 5. Full Undo of remaining active export -> After returns to None ("Not evaluated yet"), Before preserved!
    active_exp_id = partial_undo.json()["active_export"]["id"]
    full_undo = client.post(
        f"/api/text-analysis/{run_id}/undo",
        json={"export_id": active_exp_id, "target_status": "pending"},
    )
    assert full_undo.status_code == 200
    qe_reverted = full_undo.json()["quality_evaluation"]
    assert qe_reverted["before"]["overall_score"] == orig_before_score
    assert qe_reverted["after"] is None
    assert qe_reverted["comparison"] is None


def test_quality_unchanged_and_quality_decrease_scenarios(text_eval_env: dict) -> None:
    client: TestClient = text_eval_env["client"]

    # Case A: Quality remains UNCHANGED when exact duplicate uses Keep Both
    dup_csv = (
        "id,text\n"
        '1,"Exact copy stays twice in dataset."\n'
        '2,"Exact copy stays twice in dataset."\n'
    ).encode("utf-8")
    dup_run = _upload_and_run(
        client,
        "unchanged.csv",
        dup_csv,
        "text/csv",
        analyze_config={"enable_semantic_duplicates": False},
    )
    dup_suggs = client.get(f"/api/text-analysis/{dup_run}/suggestions").json()
    assert len(dup_suggs) == 1
    assert (
        client.post(
            f"/api/text-suggestions/{dup_suggs[0]['id']}/decision",
            json={"decision": "approved", "selected_action": "keep_both"},
        ).status_code
        == 200
    )
    apply_dup = client.post(f"/api/text-analysis/{dup_run}/apply-corrections").json()
    assert apply_dup["quality_evaluation"]["comparison"]["overall_delta"] == 0.0
    assert apply_dup["quality_evaluation"]["comparison"]["outcome"] == "unchanged"

    # Case B: Quality DECREASES if user's manual edit introduces worse issues (e.g., all rows deleted -> 0.0, or noisy duplicate edit!)
    degrade_csv = (
        "id,text\n"
        '1,"Valid clean anchor sentence here."\n'
        '2,"<b>Small noise</b>"\n'
    ).encode("utf-8")
    deg_run = _upload_and_run(
        client,
        "degrade.csv",
        degrade_csv,
        "text/csv",
        analyze_config={"enable_semantic_duplicates": False},
    )
    deg_suggs = client.get(f"/api/text-analysis/{deg_run}/suggestions").json()
    html_sugg = next(s for s in deg_suggs if s["issue_type"] == "html_tags")
    # Human supplies an edit that matches row 1 EXACTLY while adding repeated word / whitespace noise or creating an exact dup + noise
    assert (
        client.post(
            f"/api/text-suggestions/{html_sugg['id']}/decision",
            json={
                "decision": "approved",
                "edited_text": "<script>x</script>  the the",
            },
        ).status_code
        == 200
    )
    apply_deg = client.post(f"/api/text-analysis/{deg_run}/apply-corrections").json()
    deg_comp = apply_deg["quality_evaluation"]["comparison"]
    assert deg_comp["overall_after"] < deg_comp["overall_before"]
    assert deg_comp["overall_delta"] < 0.0
    assert deg_comp["outcome"] == "declined"


def test_consistent_dqs_across_txt_csv_json_and_jsonl(text_eval_env: dict) -> None:
    """Equivalent clean and corrupted records across TXT, CSV, JSON, JSONL yield consistent scores."""
    client: TestClient = text_eval_env["client"]
    cfg = {"enable_semantic_duplicates": False}

    txt_run = _upload_and_run(
        client,
        "same.txt",
        b"<p>Dirty HTML   text</p>\nSecond valid line stays clean.\n",
        "text/plain",
        cfg,
    )
    csv_run = _upload_and_run(
        client,
        "same.csv",
        b'id,text\n1,"<p>Dirty HTML   text</p>"\n2,"Second valid line stays clean."\n',
        "text/csv",
        cfg,
    )
    json_run = _upload_and_run(
        client,
        "same.json",
        json.dumps(
            [
                {"id": "1", "text": "<p>Dirty HTML   text</p>"},
                {"id": "2", "text": "Second valid line stays clean."},
            ]
        ).encode("utf-8"),
        "application/json",
        cfg,
    )
    jsonl_run = _upload_and_run(
        client,
        "same.jsonl",
        b'{"id": "1", "text": "<p>Dirty HTML   text</p>"}\n{"id": "2", "text": "Second valid line stays clean."}\n',
        "application/jsonl",
        cfg,
    )

    scores = []
    for rid in (txt_run, csv_run, json_run, jsonl_run):
        res = client.get(f"/api/text-analysis/{rid}/results").json()
        before = res["quality_evaluation"]["before"]
        assert before["total_records"] == 2
        scores.append(before["overall_score"])

        # Apply safe HTML/whitespace cleanup -> all 4 reach 100.0 identically
        safe_ids = [s["id"] for s in res["suggestions"] if not s["requires_manual_review"]]
        client.post(
            f"/api/text-analysis/{rid}/suggestions/bulk-decision",
            json={"suggestion_ids": safe_ids, "decision": "approved"},
        )
        applied = client.post(f"/api/text-analysis/{rid}/apply-corrections").json()
        assert applied["quality_evaluation"]["after"]["overall_score"] == 100.0

    # Baseline scores are identical across all 4 file formats!
    assert len(set(scores)) == 1
