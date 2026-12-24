"""Comprehensive tests for the Unified DataGuard AI Platform (Tabular + Text)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Generator

import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


def _make_xlsx_bytes(rows: list[list]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


@pytest.fixture()
def unified_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    upload_dir = tmp_path / "uploads"
    text_dir = tmp_path / "text_datasets"
    pending_dir = tmp_path / "pending_uploads"
    cleaned_dir = tmp_path / "cleaned"
    for d in (upload_dir, text_dir, pending_dir, cleaned_dir):
        d.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "TEXT_UPLOAD_DIR", str(text_dir))
    monkeypatch.setattr(settings, "PENDING_UPLOAD_DIR", str(pending_dir))
    monkeypatch.setattr(settings, "CLEANED_DIR", str(cleaned_dir))

    # Avoid downloading embedding weights in offline test environment
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    claims = {
        "uid": "unified-alice-uid",
        "email": "alice@dataguard.ai",
        "name": "Alice Unified",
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
                "session_local": TestingSessionLocal,
                "upload_dir": upload_dir,
                "text_dir": text_dir,
                "pending_dir": pending_dir,
            }
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_unified_csv_classification_tabular_vs_text_and_execution(unified_env: dict) -> None:
    client: TestClient = unified_env["client"]

    # 1 & 2: Tabular CSV (students.csv) -> correctly identified as Tabular & analyzed via Tabular agents
    students_csv = (
        "student_id,name,age,grade,score,attendance_pct\n"
        "1,Alice Johnson,20,A,92.5,98\n"
        "2,Bob Smith,21,B,81.0,91\n"
        "3,Charlie Brown,,C,74.5,88\n"
        "4,Diana Prince,22,A,95.0,99\n"
    ).encode("utf-8")

    up_tab = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("students.csv", students_csv, "text/csv")},
    )
    assert up_tab.status_code == 201, up_tab.text
    assert up_tab.json()["status"] == "pending"
    cls_tab = client.get(f"/api/datasets/unified/{up_tab.json()['pending_id']}/status").json()
    assert cls_tab["status"] == "completed"
    assert cls_tab["detected_type"] == "tabular"
    assert cls_tab["is_ambiguous"] is False
    assert cls_tab["confidence"] is not None and cls_tab["confidence"] >= 0.80
    assert cls_tab["started_at"] is not None and cls_tab["completed_at"] is not None
    assert cls_tab["duration_ms"] is not None

    conf_tab = client.post(
        f"/api/datasets/unified/{cls_tab['pending_id']}/confirm",
        json={"confirmed_type": "tabular"},
    )
    assert conf_tab.status_code == 201, conf_tab.text
    tab_meta = conf_tab.json()
    assert tab_meta["confirmed_type"] == "tabular"
    assert "Anomaly Detection Agent" in tab_meta["selected_agents"]

    # Execute existing Tabular analysis pipeline
    tab_run = client.post(f"/api/datasets/{tab_meta['dataset_id']}/analyze")
    assert tab_run.status_code in (200, 202), tab_run.text
    tab_run_id = tab_run.json()["run"]["id"]
    tab_res = client.get(f"/api/analysis/{tab_run_id}/results")
    assert tab_res.status_code == 200
    assert tab_res.json()["run"]["status"] == "completed"

    # Original tabular file preserved byte-for-byte
    stored_tab = list(unified_env["upload_dir"].iterdir())
    assert len(stored_tab) == 1
    assert stored_tab[0].read_bytes() == students_csv

    # 3 & 4: Text CSV (customer_reviews.csv) -> correctly identified as Text & analyzed via Text agents
    reviews_csv = (
        "review_id,review_text,sentiment\n"
        'r1,"Fast shipping and the product arrived in perfect condition for our office team!",positive\n'
        'r2,"The package was delayed and the the outer box had minor water damage.",negative\n'
        'r3,"Fast shipping and the product arrived in perfect condition for our office team!",positive\n'
        'r4,"<p>Amazing customer support team helped resolve everything quickly.</p>",positive\n'
    ).encode("utf-8")

    up_text = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("customer_reviews.csv", reviews_csv, "text/csv")},
    )
    assert up_text.status_code == 201, up_text.text
    assert up_text.json()["status"] == "pending"
    cls_text = client.get(f"/api/datasets/unified/{up_text.json()['pending_id']}/status").json()
    assert cls_text["status"] == "completed"
    assert cls_text["detected_type"] == "text"
    assert cls_text["recommended_text_column"] == "review_text"
    assert cls_text["recommended_label_column"] == "sentiment"
    assert cls_text["confidence"] is not None

    conf_text = client.post(
        f"/api/datasets/unified/{cls_text['pending_id']}/confirm",
        json={
            "confirmed_type": "text",
            "selected_text_column": "review_text",
            "selected_label_column": "sentiment",
        },
    )
    assert conf_text.status_code == 201, conf_text.text
    text_meta = conf_text.json()
    assert text_meta["confirmed_type"] == "text"
    assert "Text Noise Detection Agent" in text_meta["selected_agents"]

    # Execute existing Text analysis pipeline
    text_run = client.post(f"/api/text-datasets/{text_meta['dataset_id']}/analyze", json={})
    assert text_run.status_code == 202, text_run.text
    trun_id = text_run.json()["id"]
    tres = client.get(f"/api/text-analysis/{trun_id}/results")
    assert tres.status_code == 200
    assert tres.json()["overview"]["exact_duplicate_count"] >= 1
    assert tres.json()["overview"]["noise_issues_count"] >= 1

    # Original text file preserved byte-for-byte
    stored_text = list(unified_env["text_dir"].iterdir())
    assert len(stored_text) == 1
    assert stored_text[0].read_bytes() == reviews_csv

    # Verify Unified Datasets listing + type filters + Unified Analyses listing
    all_list = client.get("/api/datasets/unified").json()
    assert all_list["stats"]["total_datasets"] == 2
    assert all_list["stats"]["tabular_count"] == 1
    assert all_list["stats"]["text_count"] == 1

    tab_only = client.get("/api/datasets/unified?type_filter=tabular").json()
    assert tab_only["total_count"] == 1
    assert tab_only["datasets"][0]["dataset_type"] == "tabular"

    text_only = client.get("/api/datasets/unified?type_filter=text").json()
    assert text_only["total_count"] == 1
    assert text_only["datasets"][0]["dataset_type"] == "text"

    unified_runs = client.get("/api/analysis/unified").json()
    assert {r["dataset_type"] for r in unified_runs} == {"tabular", "text"}


def test_xlsx_txt_json_jsonl_and_xls_classification_paths(
    unified_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = unified_env["client"]

    # 5: XLSX dataset (sales.xlsx)
    xlsx_bytes = _make_xlsx_bytes([
        ["order_id", "region", "revenue", "units"],
        [1001, "West", 1250.50, 12],
        [1002, "East", 980.00, 9],
    ])
    res_xlsx = client.post(
        "/api/datasets/unified/upload",
        files={
            "file": (
                "sales.xlsx",
                xlsx_bytes,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert res_xlsx.status_code == 201
    xlsx_status = client.get(f"/api/datasets/unified/{res_xlsx.json()['pending_id']}/status").json()
    assert xlsx_status["detected_type"] == "tabular"
    conf_xlsx = client.post(
        f"/api/datasets/unified/{res_xlsx.json()['pending_id']}/confirm",
        json={"confirmed_type": "tabular"},
    )
    assert conf_xlsx.status_code == 201
    assert conf_xlsx.json()["confirmed_type"] == "tabular"

    # 6: TXT (research.txt)
    txt_bytes = (
        b"Autonomous multi-agent architectures enable scalable data quality monitoring.\n"
        b"Evaluation metrics measure precision, recall, and preservation accurately.\n"
    )
    res_txt = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("research.txt", txt_bytes, "text/plain")},
    )
    assert res_txt.status_code == 201
    txt_status = client.get(f"/api/datasets/unified/{res_txt.json()['pending_id']}/status").json()
    assert txt_status["detected_type"] == "text"
    conf_txt = client.post(
        f"/api/datasets/unified/{res_txt.json()['pending_id']}/confirm",
        json={"confirmed_type": "text"},
    )
    assert conf_txt.status_code == 201
    assert conf_txt.json()["confirmed_type"] == "text"

    # 7: JSON
    json_bytes = json.dumps([
        {"id": "1", "content": "Detailed compliance audit findings across multiple departments."},
        {"id": "2", "content": "Quarterly reliability report summarizing latency and availability."},
    ]).encode("utf-8")
    res_json = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("reports.json", json_bytes, "application/json")},
    )
    assert res_json.status_code == 201
    json_status = client.get(f"/api/datasets/unified/{res_json.json()['pending_id']}/status").json()
    assert json_status["detected_type"] == "text"
    assert json_status["recommended_text_column"] == "content"

    # 8: JSONL (documents.jsonl)
    jsonl_bytes = (
        '{"id": "d1", "text": "Document one discusses neural semantic embeddings for retrieval."}\n'
        '{"id": "d2", "text": "Document two outlines automated validation pipelines for corpora."}\n'
    ).encode("utf-8")
    res_jsonl = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("documents.jsonl", jsonl_bytes, "application/jsonl")},
    )
    assert res_jsonl.status_code == 201
    jsonl_status = client.get(f"/api/datasets/unified/{res_jsonl.json()['pending_id']}/status").json()
    assert jsonl_status["detected_type"] == "text"

    # Verify OLE2 .xls signature check rejects corrupt .xls cleanly
    bad_xls = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("legacy.xls", b"not-an-ole2-workbook", "application/vnd.ms-excel")},
    )
    assert bad_xls.status_code == 400


def test_ambiguous_mixed_manual_override_and_ownership_isolation(unified_env: dict) -> None:
    client: TestClient = unified_env["client"]

    # Mixed CSV with both numeric metrics and free-text notes triggers honest ambiguity (no fake confidence)
    mixed_csv = (
        "order_id,amount,quantity,customer_feedback\n"
        '10,99.5,2,"The delivery arrived quickly and packaging kept the electronics safe."\n'
        '11,149.0,3,"Easy setup instructions and responsive technical support helped immediately."\n'
        '12,45.0,1,"Battery life exceeded expectations during our week-long field test."\n'
    ).encode("utf-8")

    up_mixed = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("mixed_orders.csv", mixed_csv, "text/csv")},
        data={"dataset_name": "Mixed Orders Study"},
    )
    assert up_mixed.status_code == 201, up_mixed.text
    pending_id = up_mixed.json()["pending_id"]
    cls_mixed = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert cls_mixed["filename"] == "Mixed Orders Study.csv"
    assert cls_mixed["is_mixed"] is True
    assert cls_mixed["is_ambiguous"] is True
    assert cls_mixed["detected_type"] == "ambiguous"
    assert cls_mixed["confidence"] is None  # Must NOT fabricate confidence on ambiguous dataset

    # Ownership check: another authenticated user cannot read, status-poll, retry, or confirm Alice's pending upload
    unified_env["claims"]["uid"] = "other-bob-uid"
    unified_env["claims"]["email"] = "bob@dataguard.ai"
    assert client.get(f"/api/datasets/unified/{pending_id}").status_code == 404
    assert client.get(f"/api/datasets/unified/{pending_id}/status").status_code == 404
    assert client.post(f"/api/datasets/unified/{pending_id}/retry").status_code == 404
    assert (
        client.post(
            f"/api/datasets/unified/{pending_id}/confirm",
            json={"confirmed_type": "tabular"},
        ).status_code
        == 404
    )

    # Restore Alice and manually choose/override to Tabular pipeline on mixed CSV
    unified_env["claims"]["uid"] = "unified-alice-uid"
    unified_env["claims"]["email"] = "alice@dataguard.ai"
    override_res = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "tabular"},
    )
    assert override_res.status_code == 201, override_res.text
    data = override_res.json()
    assert data["confirmed_type"] == "tabular"
    assert data["filename"] == "Mixed Orders Study.csv"
    assert data["preview_path"] == f"/datasets/{data['dataset_id']}"

    # Staging artifacts removed after confirmation
    assert client.get(f"/api/datasets/unified/{pending_id}").status_code == 404
    assert len(list(unified_env["pending_dir"].iterdir())) == 0

    # Unsupported format check
    bad_ext = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("video.mp4", b"\x00\x00\x00\x18ftypmp42", "video/mp4")},
    )
    assert bad_ext.status_code == 400


def test_async_upload_decoupling_duplicate_prevention_failure_preservation_and_retry(
    unified_env: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import time
    from app.agents.text.spelling_grammar_agent import SpellingGrammarAgent
    from app.services.classification_service import execute_dataset_classification
    from app.services.text_preprocessing import preprocess_text_bytes

    client: TestClient = unified_env["client"]

    # 1. Deferred execution: upload completes immediately as 'pending' even before classifier runs
    deferred_ids: list[str] = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(
            "app.api.routes.unified_datasets.execute_dataset_classification",
            lambda pid, sf: deferred_ids.append(pid),
        )

        sample_csv = (
            "id,review,rating\n"
            '1,"Excellent product quality and fast customer delivery overall.",5\n'
            '2,"Packaging was solid and instructions were very clear to follow.",4\n'
        ).encode("utf-8")

        up = client.post(
            "/api/datasets/unified/upload",
            files={"file": ("reviews_async.csv", sample_csv, "text/csv")},
        )
        assert up.status_code == 201
        up_data = up.json()
        pending_id = up_data["pending_id"]
        assert up_data["status"] == "pending"
        assert len(deferred_ids) == 1
        assert len(list(unified_env["pending_dir"].iterdir())) == 1  # Raw bytes saved cleanly

        # Confirming while still 'pending' is blocked safely with 409 Conflict
        early_confirm = client.post(
            f"/api/datasets/unified/{pending_id}/confirm",
            json={"confirmed_type": "text"},
        )
        assert early_confirm.status_code == 409

        # Duplicate upload retry while 'pending' reuses same record without spawning a second task
        up_dup = client.post(
            "/api/datasets/unified/upload",
            files={"file": ("reviews_async.csv", sample_csv, "text/csv")},
        )
        assert up_dup.status_code == 201
        assert up_dup.json()["pending_id"] == pending_id
        assert up_dup.json()["duplicate_prevented"] is True
        assert len(deferred_ids) == 1

    # 2. Simulate classification failure & CancelledError -> raw uploaded file MUST stay preserved!
    with pytest.MonkeyPatch.context() as m:
        m.setattr(
            "app.services.classification_service.classify_dataset_bytes",
            lambda *args, **kwargs: (_ for _ in ()).throw(asyncio.CancelledError("Simulated shutdown")),
        )
        with pytest.raises(asyncio.CancelledError):
            execute_dataset_classification(pending_id, unified_env["session_local"])

    failed_status = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert failed_status["status"] == "failed"
    assert "preserved" in failed_status["error_message"].lower()
    assert len(list(unified_env["pending_dir"].iterdir())) == 1  # Upload NOT lost!

    # 3. Retry after restoring normal classifier completes cleanly without duplicate jobs
    retry_resp = client.post(f"/api/datasets/unified/{pending_id}/retry")
    assert retry_resp.status_code == 200
    done_status = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert done_status["status"] == "completed"
    assert done_status["detected_type"] == "text"

    # Retrying an already completed record does NOT re-execute
    dup_retry = client.post(f"/api/datasets/unified/{pending_id}/retry")
    assert dup_retry.status_code == 200
    assert dup_retry.json()["duplicate_prevented"] is True

    # 4. Regression speed check: SpellingGrammarAgent with 1,200 unique long unknown words completes in < 3s (previously 3,093s!)
    long_typos = "\n".join(
        json.dumps({"id": f"k{i}", "text": f"unrecognizedtechterm{i} anomalouscompoundword{i} longtypo{i}"})
        for i in range(400)
    ).encode("utf-8")
    prep = preprocess_text_bytes(long_typos, "jsonl")
    t0 = time.perf_counter()
    SpellingGrammarAgent().detect(prep.records)
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"SpellingGrammarAgent took too long: {elapsed:.2f}s"
