"""Comprehensive Phase 1 tests for Text Dataset Upload, Preprocessing & Multi-Agent Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.text import (
    DuplicateTextAgent,
    MissingTextAgent,
    SpellingGrammarAgent,
    TextNoiseAgent,
    TextStructureAgent,
)
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.models.text_dataset import TextAnalysisRun, TextDataset
from app.services.text_preprocessing import preprocess_text_bytes


@pytest.fixture()
def text_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    text_dir = tmp_path / "text_datasets"
    tab_dir = tmp_path / "datasets"
    text_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    monkeypatch.setattr(settings, "TEXT_UPLOAD_DIR", str(text_dir))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tab_dir))

    active_claims = {
        "uid": "text-user-uid-1",
        "email": "textuser1@example.com",
        "name": "Text User One",
    }

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_claims() -> dict:
        return dict(active_claims)

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = override_claims

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "claims": active_claims,
                "session_local": TestingSessionLocal,
                "text_dir": text_dir,
            }
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_txt_upload_preview_preserves_original_and_computes_stats(text_client: dict) -> None:
    client: TestClient = text_client["client"]
    raw_bytes = (
        b"\xef\xbb\xbfFirst clean document!\n"
        b"  Second line keeps leading spaces!!  \n"
        b"\n"
        b"Fourth   line with trailing punctuation?\n"
    )
    resp = client.post(
        "/api/text-datasets/upload",
        files={"file": ("corpus.txt", raw_bytes, "text/plain")},
    )
    assert resp.status_code == 201, resp.text
    uploaded = resp.json()
    assert uploaded["file_type"] == "txt"
    assert uploaded["has_bom"] is True
    assert uploaded["detected_encoding"] == "utf-8-sig"
    assert uploaded["selected_text_column"] == "text"
    assert uploaded["total_records"] == 4
    assert uploaded["empty_records"] == 1

    # Stored raw file must remain 100% byte-identical
    stored_files = list(text_client["text_dir"].iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == raw_bytes

    preview = client.get(f"/api/text-datasets/{uploaded['id']}/preview")
    assert preview.status_code == 200
    pdata = preview.json()
    assert pdata["stats"]["empty_records"] == 1
    assert pdata["stats"]["total_words"] > 0
    # Verify leading/trailing spaces and punctuation were NOT stripped during preprocessing
    assert pdata["sample_records"][1]["original_text"] == "  Second line keeps leading spaces!!  "
    assert pdata["sample_records"][0]["original_text"] == "First clean document!"


def test_csv_text_column_selection_and_reconfigure(text_client: dict) -> None:
    client: TestClient = text_client["client"]
    csv_payload = (
        "id,title,review_body,sentiment\n"
        "101,Great,The product arrived on time and works well.,positive\n"
        "102,Bad,Terrible packaging!! Would not buy again.,negative\n"
        "103,Neutral,,neutral\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/text-datasets/upload",
        files={"file": ("reviews.csv", csv_payload, "text/csv")},
        data={"selected_text_column": "title"},
    )
    assert resp.status_code == 201, resp.text
    ds = resp.json()
    assert ds["selected_text_column"] == "title"
    assert ds["selected_label_column"] == "sentiment"
    assert ds["empty_records"] == 0

    # Reconfigure primary text column to review_body
    reconf = client.patch(
        f"/api/text-datasets/{ds['id']}/columns",
        json={"selected_text_column": "review_body", "selected_label_column": "sentiment"},
    )
    assert reconf.status_code == 200, reconf.text
    rdata = reconf.json()
    assert rdata["dataset"]["selected_text_column"] == "review_body"
    assert rdata["stats"]["empty_records"] == 1
    assert rdata["sample_records"][0]["record_id"] == "101"


def test_json_and_jsonl_parsing_including_malformed_lines(text_client: dict) -> None:
    client: TestClient = text_client["client"]

    # JSON array
    json_payload = json.dumps(
        {
            "records": [
                {"id": "j1", "comment": "Clean JSON comment here.", "category": "support"},
                {"id": "j2", "comment": None, "category": "billing"},
            ]
        }
    ).encode("utf-8")
    r_json = client.post(
        "/api/text-datasets/upload",
        files={"file": ("tickets.json", json_payload, "application/json")},
    )
    assert r_json.status_code == 201
    j_ds = r_json.json()
    assert j_ds["file_type"] == "json"
    assert j_ds["selected_text_column"] == "comment"
    assert j_ds["empty_records"] == 1

    # JSONL with malformed lines mixed in
    jsonl_payload = (
        '{"id": "l1", "text": "Valid first line."}\n'
        '{broken json line here\n'
        '{"id": "l3", "text": "Valid third line."}\n'
    ).encode("utf-8")
    r_jsonl = client.post(
        "/api/text-datasets/upload",
        files={"file": ("stream.jsonl", jsonl_payload, "application/jsonl")},
    )
    assert r_jsonl.status_code == 201
    jl_ds = r_jsonl.json()
    assert jl_ds["file_type"] == "jsonl"
    assert jl_ds["total_records"] == 2
    assert jl_ds["malformed_records"] == 1

    prep = client.post(f"/api/text-datasets/{jl_ds['id']}/preprocess")
    assert prep.status_code == 200
    assert len(prep.json()["malformed_records"]) == 1
    assert prep.json()["malformed_records"][0]["row_number"] == 2


def test_invalid_file_formats_and_empty_file_rejected(text_client: dict) -> None:
    client: TestClient = text_client["client"]

    bad_ext = client.post(
        "/api/text-datasets/upload",
        files={"file": ("malware.exe", b"MZ\x90\x00binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    disguised_pdf = client.post(
        "/api/text-datasets/upload",
        files={"file": ("fake.txt", b"%PDF-1.7 disguised binary", "text/plain")},
    )
    assert disguised_pdf.status_code == 400

    empty_file = client.post(
        "/api/text-datasets/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 400


def test_missing_text_detection_agent() -> None:
    jsonl = (
        '{"id": "m1", "text": null}\n'
        '{"id": "m2", "text": ""}\n'
        '{"id": "m3", "text": "   \\t  "}\n'
        '{"id": "m4"}\n'
        '{"id": "m5", "text": "N/A"}\n'
        '{"id": "m6", "text": "Legitimate complete text sentence."}\n'
    ).encode("utf-8")
    ds = preprocess_text_bytes(jsonl, "jsonl")
    res = MissingTextAgent().detect(ds.records, file_type="jsonl")
    types = {item["record_id"]: item["issue_type"] for item in res["issues"]}
    assert types == {
        "m1": "null_value",
        "m2": "empty_string",
        "m3": "whitespace_only",
        "m4": "missing_field",
        "m5": "null_placeholder",
    }


def test_duplicate_text_agent_exact_normalized_and_semantic_with_mock_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"id": "d1", "text": "Fast shipping and great quality!"},
        {"id": "d2", "text": "Fast shipping and great quality!"},  # exact duplicate of d1
        {"id": "d3", "text": "  fast   SHIPPING and Great Quality! "},  # normalized duplicate of d1
        {"id": "d4", "text": "Delivery was quick and the build quality is awesome."},  # semantic pair
        {"id": "d5", "text": "Billing statement inquiry regarding invoice 8821."},
    ]
    payload = "\n".join(json.dumps(r) for r in rows).encode("utf-8")
    ds = preprocess_text_bytes(payload, "jsonl")

    # 1. Mock SentenceTransformer embedding encoding to test dense cosine path
    def fake_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=64):
        mat = []
        for t in texts:
            if "shipping" in t.lower() or "delivery" in t.lower():
                vec = np.array([1.0, 0.05, 0.0], dtype=np.float32)
            else:
                vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            mat.append(vec / np.linalg.norm(vec))
        return np.vstack(mat)

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        fake_embeddings,
    )
    res = DuplicateTextAgent().detect(ds.records, config={"semantic_threshold": 0.90})
    issue_types = {i["record_id"]: i["issue_type"] for i in res["issues"]}
    assert issue_types["d2"] == "exact_duplicate"
    assert issue_types["d3"] == "normalized_duplicate"
    assert issue_types["d4"] == "semantic_duplicate"
    assert res["summary"]["semantic_status"] == "sentence_transformer"

    sem_issue = next(i for i in res["issues"] if i["issue_type"] == "semantic_duplicate")
    assert sem_issue["details"]["requires_manual_review"] is True
    assert sem_issue["details"]["auto_delete"] is False
    assert sem_issue["similarity_score"] >= 0.90

    # 2. Simulate SentenceTransformer unavailable -> honest TF-IDF fallback + exact/norm still intact
    def fail_embeddings(*args, **kwargs):
        raise RuntimeError("Offline environment: weights unavailable")

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        fail_embeddings,
    )
    res_fallback = DuplicateTextAgent().detect(ds.records, config={"semantic_threshold": 0.85})
    assert res_fallback["summary"]["semantic_status"] == "tfidf_fallback"
    assert "unavailable" in res_fallback["summary"]["semantic_error"]
    assert res_fallback["summary"]["exact_duplicates"] == 1
    assert res_fallback["summary"]["normalized_duplicates"] == 1


def test_text_noise_agent_detects_html_mojibake_ocr_repetition_and_whitespace() -> None:
    rows = [
        {"id": "n1", "text": "<p>Great &amp; fast service!</p>"},
        {"id": "n2", "text": "CafÃ© service was brokenâ€”need help"},
        {"id": "n3", "text": "Th3 w0rld had l0ading glitches and te|xt."},
        {"id": "n4", "text": "Sooooo excited about this!!!!!"},
        {"id": "n5", "text": "   Too   many   spaces   here   "},
        {"id": "n6", "text": "%%%###@@@^^^&&&***~~~!!!"},
        {"id": "n7", "text": "Clean, standard sentence with normal punctuation: $24.99."},
    ]
    ds = preprocess_text_bytes("\n".join(json.dumps(r) for r in rows).encode("utf-8"), "jsonl")
    res = TextNoiseAgent().detect(ds.records)

    by_id = {}
    for issue in res["issues"]:
        by_id.setdefault(issue["record_id"], set()).add(issue["issue_type"])

    assert "html_tags" in by_id["n1"]
    assert "corrupted_text" in by_id["n2"]
    assert "ocr_artifacts" in by_id["n3"]
    assert "repeated_characters" in by_id["n4"]
    assert "excessive_whitespace" in by_id["n5"]
    assert "excessive_special_chars" in by_id["n6"]
    assert "n7" not in by_id


def test_spelling_grammar_agent_and_unsupported_language_graceful_fallback() -> None:
    rows = [
        {"id": "s1", "text": "This documnt has a speling mistake."},
        {"id": "s2", "text": "We checked the the final summary."},
        {"id": "s3", "text": "Hello ,this spacing is wrong."},
        {"id": "s4", "text": "i could of bought a apple yesterday."},
        {"id": "s5", "text": "Everything in this sentence is completely accurate."},
    ]
    ds = preprocess_text_bytes("\n".join(json.dumps(r) for r in rows).encode("utf-8"), "jsonl")
    res = SpellingGrammarAgent().detect(ds.records, config={"language": "en"})
    by_id = {}
    for issue in res["issues"]:
        by_id.setdefault(issue["record_id"], set()).add(issue["issue_type"])

    assert "spelling_error" in by_id["s1"]
    assert "repeated_word" in by_id["s2"]
    assert "spacing_error" in by_id["s3"]
    assert "grammar_error" in by_id["s4"]
    assert "s5" not in by_id

    # Verify original text was never modified on records
    assert ds.records[0].original_text == "This documnt has a speling mistake."

    # Unsupported language must NOT crash; still detects repeated word & spacing
    res_unsupported = SpellingGrammarAgent().detect(ds.records, config={"language": "zz"})
    assert res_unsupported["summary"]["language_supported"] is False
    assert "not supported" in res_unsupported["summary"]["language_warning"]
    assert any(i["issue_type"] == "repeated_word" for i in res_unsupported["issues"])


def test_text_structure_and_label_validation_agent() -> None:
    csv_bytes = (
        "id,text,category\n"
        "r1,Valid customer feedback record.,positive\n"
        "r2,ok,negative\n"
        "r3,ANOTHER NORMAL FEEDBACK RECORD HERE.,Positive\n"
        "r4,Unknown label present on this row.,spam_label\n"
        "r5,Missing category on this row.,\n"
    ).encode("utf-8")
    ds = preprocess_text_bytes(csv_bytes, "csv", selected_text_column="text", selected_label_column="category")
    res = TextStructureAgent().detect(
        records=ds.records,
        encoding_issues=ds.encoding_issues,
        malformed_records=ds.malformed_records,
        label_column="category",
        config={"valid_labels": ["positive", "negative", "neutral"], "min_length_threshold": 5},
    )
    types_by_id = {}
    for issue in res["issues"]:
        types_by_id.setdefault(issue["record_id"], set()).add(issue["issue_type"])

    assert "extremely_short_text" in types_by_id["r2"]
    assert "inconsistent_formatting" in types_by_id["r3"]
    assert "inconsistent_category" in types_by_id["r3"]
    assert "invalid_label" in types_by_id["r4"]
    assert "missing_label" in types_by_id["r5"]


def test_end_to_end_analysis_pipeline_large_dataset_auth_isolation_and_tabular_intact(
    text_client: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: TestClient = text_client["client"]

    # Force lightweight TF-IDF semantic fallback in API E2E test so no network model download occurs
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    # 450-row dataset exercising batched nearest-neighbor indexing & all 5 agents
    lines = ["id,text,label"]
    for i in range(445):
        lines.append(f"id_{i},Customer review number {i} about reliable delivery speed.,positive")
    lines.append("id_dup_exact,Customer review number 10 about reliable delivery speed.,positive")
    lines.append("id_dup_norm,  customer REVIEW number 10 about reliable delivery speed. ,positive")
    lines.append("id_missing,,negative")
    lines.append("id_noise,<br>Terrible packaging!!!!,UNKNOWN_LBL")
    lines.append("id_spell,The shippment had the the wrong address.,negative")

    csv_bytes = "\n".join(lines).encode("utf-8")
    up = client.post(
        "/api/text-datasets/upload",
        files={"file": ("large_corpus.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 201, up.text
    ds = up.json()
    assert ds["total_records"] == 450

    # Launch Phase 1 multi-agent analysis (TestClient runs BackgroundTasks before returning or inside request cycle)
    start = client.post(
        f"/api/text-datasets/{ds['id']}/analyze",
        json={
            "valid_labels": ["positive", "negative"],
            "semantic_threshold": 0.85,
            "language": "en",
        },
    )
    assert start.status_code == 202, start.text
    run_id = start.json()["id"]

    status_resp = client.get(f"/api/text-analysis/{run_id}/status")
    assert status_resp.status_code == 200
    sdata = status_resp.json()
    assert sdata["status"] == "completed"
    assert len(sdata["agent_states"]) == 6
    assert "Text Correction Agent" in sdata["agent_states"]
    assert all(v["status"] == "completed" for v in sdata["agent_states"].values())

    # Overview & pagination checks
    res_resp = client.get(f"/api/text-analysis/{run_id}/results?page=1&page_size=10")
    assert res_resp.status_code == 200
    rdata = res_resp.json()
    overview = rdata["overview"]
    assert overview["total_records"] == 450
    assert overview["missing_text_count"] >= 1
    assert overview["exact_duplicate_count"] >= 1
    assert overview["normalized_duplicate_count"] >= 1
    assert overview["noise_issues_count"] >= 1
    assert overview["spelling_grammar_count"] >= 1
    assert overview["structure_label_count"] >= 1
    assert rdata["page_size"] == 10

    # Filter by category & inspect individual issue detail
    spell_resp = client.get(f"/api/text-analysis/{run_id}/results?category=spelling_grammar")
    assert spell_resp.status_code == 200
    spell_issues = spell_resp.json()["issues"]
    assert len(spell_issues) >= 1
    issue_detail = client.get(f"/api/text-analysis/{run_id}/issues/{spell_issues[0]['id']}")
    assert issue_detail.status_code == 200
    assert issue_detail.json()["agent_name"] == "Spelling & Grammar Agent"

    # Original file must still be byte-for-byte unchanged
    stored_files = list(text_client["text_dir"].iterdir())
    assert stored_files[0].read_bytes() == csv_bytes

    # Auth ownership isolation: switch authenticated user to user 2
    text_client["claims"]["uid"] = "other-user-uid-999"
    text_client["claims"]["email"] = "other@example.com"
    assert client.get(f"/api/text-datasets/{ds['id']}/preview").status_code == 404
    assert client.get(f"/api/text-analysis/{run_id}/results").status_code == 404
    assert client.delete(f"/api/text-datasets/{ds['id']}").status_code == 404

    # Switch back to user 1 and verify delete cleans up DB & file
    text_client["claims"]["uid"] = "text-user-uid-1"
    text_client["claims"]["email"] = "textuser1@example.com"
    del_resp = client.delete(f"/api/text-datasets/{ds['id']}")
    assert del_resp.status_code == 200
    assert len(list(text_client["text_dir"].iterdir())) == 0

    # Quick sanity check that existing Tabular datasets listing still responds cleanly
    tab_list = client.get("/api/datasets")
    assert tab_list.status_code == 200
