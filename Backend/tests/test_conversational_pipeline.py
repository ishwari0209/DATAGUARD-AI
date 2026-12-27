"""Comprehensive backend tests for the Conversational Data Quality Management Pipeline."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import openpyxl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.agents.conversational import (
    CONVERSATION_NEW_AGENTS,
    CONVERSATION_REUSED_TEXT_AGENTS,
    ConversationConsistencyAgent,
    ConversationStructureAgent,
    run_conversational_detection_pipeline,
)
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.services.conversation_evaluation_service import compute_conversation_quality_scores
from app.services.conversation_preprocessing import preprocess_conversation_bytes
from app.services.dataset_classifier import classify_dataset_bytes


def _make_xlsx_bytes(headers: list[str], rows: list[list[object]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(headers)
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.fixture()
def conv_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    dirs = {}
    for key, attr in (
        ("upload", "UPLOAD_DIR"),
        ("text", "TEXT_UPLOAD_DIR"),
        ("image", "IMAGE_UPLOAD_DIR"),
        ("audio", "AUDIO_UPLOAD_DIR"),
        ("conversation", "CONVERSATION_UPLOAD_DIR"),
        ("pending", "PENDING_UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
    ):
        d = tmp_path / key
        d.mkdir(parents=True, exist_ok=True)
        dirs[key] = d
        monkeypatch.setattr(get_settings(), attr, str(d))

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    claims = {"uid": "conv-user-uid", "email": "conv@dataguard.ai", "name": "Conv User"}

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
            yield {"client": client, "dirs": dirs, "session_local": TestingSessionLocal}
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_conversation_structure_consistency_and_text_agent_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("No local model")),
    )

    csv_payload = (
        "conversation_id,turn_number,speaker_role,message,timestamp\n"
        "conv_1,1,user,Hello I need help with my invoice,2026-01-10T10:00:00Z\n"
        "conv_1,2,assistant,Sure please share your <b>order</b> id,2026-01-10T10:01:00Z\n"
        "conv_2,1,user,Hi support team can you check shipping?,2026-01-10T11:00:00Z\n"
        "conv_1,2,USR,,2026-01-10T09:59:00Z\n"  # grouping interleaved + dup turn 2 + USR alias + empty msg + backwards ts
        "conv_1,5,wizard,Teh package is delayed,\n"  # turn gap (2->5) + invalid role + spelling error + missing ts
        ",6,assistant,Sure please share your <b>order</b> id,not-a-timestamp\n"  # missing conv_id + dup msg + invalid ts
    ).encode("utf-8")

    prep = preprocess_conversation_bytes(csv_payload, "csv")
    assert prep.conversation_stats["total_conversations"] == 2
    assert prep.conversation_stats["total_records"] == 6

    res = run_conversational_detection_pipeline(
        preprocessed=prep,
        config={"valid_roles": ["user", "assistant", "system"]},
    )
    issues = res["issues"]
    issue_types = {i["issue_type"] for i in issues}

    # Structure Agent findings
    assert "missing_conversation_id" in issue_types
    assert "duplicate_turn_number" in issue_types
    assert "turn_sequence_gap" in issue_types
    assert "invalid_conversation_grouping" in issue_types

    # Consistency Agent findings
    assert "invalid_speaker_role" in issue_types
    assert "missing_timestamp" in issue_types
    assert "invalid_timestamp" in issue_types
    assert "inconsistent_timestamp_ordering" in issue_types

    # Reused Text Agent findings
    assert "empty_string" in issue_types  # MissingTextAgent
    assert "exact_duplicate" in issue_types  # DuplicateTextAgent
    assert "html_tags" in issue_types  # TextNoiseAgent
    assert "spelling_error" in issue_types  # SpellingGrammarAgent

    # Every agent in summary matches reused + new definitions
    for ag in CONVERSATION_REUSED_TEXT_AGENTS + CONVERSATION_NEW_AGENTS:
        assert res["agent_states"][ag]["status"] == "completed"

    # Safety invariant: never auto-recommend row/message deletion based solely on duplicate/missing content
    suggs = res["suggestions"]
    assert all(s["recommended_action"] not in {"remove_row", "delete_row", "keep_original_delete_copy"} for s in suggs)
    assert all("evidence" in s and 0.0 <= s["confidence"] <= 1.0 for s in suggs)


def test_conversational_formats_and_configurable_column_mapping() -> None:
    # 1. CSV auto-classification
    csv_bytes = (
        "conversation_id,turn_number,speaker_role,message,timestamp\n"
        "c1,1,user,Hello there can you help me reset my account?,2026-01-01T09:00:00Z\n"
        "c1,2,assistant,Of course please check your verification email.,2026-01-01T09:01:00Z\n"
    ).encode("utf-8")
    cls_csv = classify_dataset_bytes("dialogues.csv", csv_bytes)
    assert cls_csv.detected_type == "conversational"
    assert cls_csv.signals["conversation_schema"]["conversation_column"] == "conversation_id"

    # 2. XLSX parsing + custom column mapping
    xlsx_bytes = _make_xlsx_bytes(
        ["chat_id", "seq", "author", "utterance", "sent_at"],
        [
            ["chat_10", 1, "customer", "Where is my parcel?", "2026-02-01T10:00:00Z"],
            ["chat_10", 2, "agent", "It arrives tomorrow afternoon.", "2026-02-01T10:02:00Z"],
        ],
    )
    cls_xlsx = classify_dataset_bytes("support_chats.xlsx", xlsx_bytes)
    assert cls_xlsx.detected_type == "conversational"
    prep_xlsx = preprocess_conversation_bytes(
        xlsx_bytes,
        "xlsx",
        selected_conversation_column="chat_id",
        selected_turn_column="seq",
        selected_speaker_column="author",
        selected_message_column="utterance",
        selected_timestamp_column="sent_at",
    )
    assert prep_xlsx.selected_conversation_column == "chat_id"
    assert prep_xlsx.selected_message_column == "utterance"
    assert prep_xlsx.conversation_stats["total_conversations"] == 1

    # 3. Nested JSON conversation format
    nested_json = json.dumps(
        [
            {
                "conversation_id": "nested_1",
                "turns": [
                    {"turn_number": 1, "speaker_role": "user", "message": "Hi, how does billing work?"},
                    {"turn_number": 2, "speaker_role": "assistant", "message": "Billing is monthly on the 1st."},
                ],
            }
        ]
    ).encode("utf-8")
    cls_json = classify_dataset_bytes("nested.json", nested_json)
    assert cls_json.detected_type == "conversational"
    prep_json = preprocess_conversation_bytes(nested_json, "json")
    assert len(prep_json.records) == 2
    assert prep_json.records[0].conversation_id == "nested_1"

    # 4. JSONL format
    jsonl_bytes = (
        '{"session_id":"s1","turn_id":1,"speaker":"user","content":"Good morning assistant"}\n'
        '{"session_id":"s1","turn_id":2,"speaker":"assistant","content":"Good morning how can I assist?"}\n'
    ).encode("utf-8")
    cls_jsonl = classify_dataset_bytes("turns.jsonl", jsonl_bytes)
    assert cls_jsonl.detected_type == "conversational"

    # 5. Ordinary Tabular & Review-Text regressions preserved
    tab_csv = b"order_id,price,quantity,category\n1,29.99,2,electronics\n2,14.50,1,books\n"
    assert classify_dataset_bytes("orders.csv", tab_csv).detected_type == "tabular"
    review_csv = b"review,sentiment\nI loved this product so much and recommend it to everyone!,positive\nTerrible build quality broke on day two.,negative\n"
    assert classify_dataset_bytes("reviews.csv", review_csv).detected_type == "text"


def test_conversational_e2e_upload_review_apply_undo_dqs_and_preservation(conv_api_env: dict) -> None:
    client: TestClient = conv_api_env["client"]
    conv_dir: Path = conv_api_env["dirs"]["conversation"]

    csv_bytes = (
        "chat_id,turn_number,speaker_role,message,timestamp\n"
        "conv_a,1,user,Hello I need help with <b>billing</b>.,2026-03-01T10:00:00Z\n"
        "conv_a,1,USER,Hello I need help with <b>billing</b>.,2026-03-01T10:01:00Z\n"
        "conv_b,1,user,,2026-03-01T10:05:00Z\n"
        "conv_b,2,assistant,Please provide your account email address.,2026-03-01T10:06:00Z\n"
    ).encode("utf-8")
    orig_sha = hashlib.sha256(csv_bytes).hexdigest()

    # 1. Unified upload & classification -> Confirm into Conversational pipeline
    up = client.post(
        "/api/datasets/unified/upload",
        files={"file": ("support_conv.csv", csv_bytes, "application/zip" if False else "text/csv")},
    )
    assert up.status_code == 201, up.text
    pending_id = up.json()["pending_id"]
    status_res = client.get(f"/api/datasets/unified/{pending_id}/status").json()
    assert status_res["detected_type"] == "conversational"

    conf = client.post(
        f"/api/datasets/unified/{pending_id}/confirm",
        json={"confirmed_type": "conversational"},
    )
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    # 2. Preview & Column schema endpoint
    prev = client.get(f"/api/conversation-datasets/{ds_id}/preview")
    assert prev.status_code == 200
    assert prev.json()["stats"]["total_conversations"] == 2
    assert prev.json()["stats"]["total_records"] == 4

    patch_col = client.patch(
        f"/api/conversation-datasets/{ds_id}/columns",
        json={"selected_conversation_column": "chat_id", "selected_message_column": "message"},
    )
    assert patch_col.status_code == 200

    # 3. Run analysis
    run_resp = client.post(
        f"/api/conversation-datasets/{ds_id}/analyze",
        json={"valid_roles": ["user", "assistant"]},
    )
    assert run_resp.status_code == 202, run_resp.text
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/conversation-analysis/{run_id}/results?page_size=50").json()
    assert results["run"]["status"] == "completed"
    assert results["quality_evaluation"]["before"]["overall_score"] < 100.0
    suggs = results["suggestions"]

    html_suggs = [s for s in suggs if s["issue_type"] == "html_tags"]
    dup_turn_sugg = next(s for s in suggs if s["issue_type"] == "duplicate_turn_number")
    role_sugg = next(s for s in suggs if s["issue_type"] == "invalid_speaker_role")
    empty_sugg = next(s for s in suggs if s["issue_type"] == "empty_string")
    dup_text_sugg = next(s for s in suggs if s["issue_type"] == "exact_duplicate")

    # Approve safe HTML strip + renumber turn + normalize role; edit missing message; skip duplicate text
    for s in html_suggs:
        assert client.post(f"/api/conversation-suggestions/{s['id']}/decision", json={"decision": "approved"}).status_code == 200
    assert client.post(f"/api/conversation-suggestions/{dup_turn_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200
    assert client.post(f"/api/conversation-suggestions/{role_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200
    assert client.post(
        f"/api/conversation-suggestions/{empty_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "fill_missing_value", "edited_value": "Hello can I check my balance?"},
    ).status_code == 200
    assert client.post(
        f"/api/conversation-suggestions/{dup_text_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "keep_both"},
    ).status_code == 200

    # 4. Apply approved corrections -> separate cleaned export & improved After DQS
    applied = client.post(f"/api/conversation-analysis/{run_id}/apply-corrections")
    assert applied.status_code == 200, applied.text
    q_eval = applied.json()["quality_evaluation"]
    assert q_eval["after"]["overall_score"] > q_eval["before"]["overall_score"]
    assert q_eval["comparison"]["outcome"] == "improved"

    dl = client.get(f"/api/conversation-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    cleaned_txt = dl.content.decode("utf-8")
    assert "<b>billing</b>" not in cleaned_txt
    assert "Hello can I check my balance?" in cleaned_txt

    # Original file immutability check
    stored_raw = next(conv_dir.glob("conv_*.csv"))
    assert hashlib.sha256(stored_raw.read_bytes()).hexdigest() == orig_sha

    # 5. History & Undo check
    hist = client.get(f"/api/conversation-analysis/{run_id}/history")
    assert hist.status_code == 200
    assert len(hist.json()["history_batches"]) == 1
    assert len(hist.json()["decision_logs"]) >= 5

    undo = client.post(f"/api/conversation-analysis/{run_id}/undo", json={"target_status": "pending"})
    assert undo.status_code == 200
    assert undo.json()["reverted_count"] >= 5
    assert undo.json()["quality_evaluation"]["after"] is None

    # 6. Unified workspace listing & filter check
    u_ds = client.get("/api/datasets/unified?type_filter=conversational").json()
    assert u_ds["stats"]["conversational_count"] == 1
    u_runs = client.get("/api/analysis/unified?type_filter=conversational").json()
    assert len(u_runs) == 1
    assert u_runs[0]["dataset_type"] == "conversational"


def test_conversational_dqs_formula_and_no_double_counting() -> None:
    issues = [
        {"issue_category": "conversation_structure", "issue_type": "missing_conversation_id", "row_number": 1, "record_id": "r1"},
        {"issue_category": "missing_text", "issue_type": "empty_string", "row_number": 1, "record_id": "r1"},  # same row -> single completeness penalty
        {"issue_category": "conversation_consistency", "issue_type": "invalid_speaker_role", "row_number": 2, "record_id": "r2"},
        {"issue_category": "conversation_consistency", "issue_type": "inconsistent_timestamp_ordering", "row_number": 3, "record_id": "r3"},
        {"issue_category": "duplicate_text", "issue_type": "normalized_duplicate", "row_number": 4, "record_id": "r4", "original_value": "Hello", "matched_value": "hello"},
    ]
    res = compute_conversation_quality_scores(
        total_records=4,
        total_conversations=2,
        issues=issues,
        policy_kept_pairs=[tuple(sorted(("Hello", "hello")))],
    )
    # 1/4 incomplete (75%), 0/4 dup after keep_both (100%), 1/4 invalid (75%), 1/4 inconsistent (75%)
    assert res["completeness_score"] == 75.0
    assert res["uniqueness_score"] == 100.0
    assert res["validity_score"] == 75.0
    assert res["consistency_score"] == 75.0
    expected_overall = round(0.30 * 75.0 + 0.25 * 100.0 + 0.25 * 75.0 + 0.20 * 75.0, 1)
    assert res["overall_score"] == expected_overall


def test_conversational_progress_tracker_stage_transitions_and_completion(
    conv_api_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.agents.conversational.conversational_supervisor import CONVERSATION_PIPELINE_STAGES

    client: TestClient = conv_api_env["client"]
    observed_snapshots: list[dict] = []
    agent_events: list[tuple[str, str]] = []
    expected_agents = (
        "Missing Text Agent",
        "Duplicate Text Agent",
        "Text Noise Agent",
        "Spelling & Grammar Agent",
        "Conversation Structure Agent",
        "Conversation Consistency Agent",
    )

    from app.services import conversation_analysis_service as conv_svc

    orig_run_pipeline = conv_svc.run_conversational_detection_pipeline

    def spy_run_pipeline(*args, **kwargs):
        orig_cb = kwargs.get("progress_callback")

        def wrapped_cb(stage_name, states):
            if isinstance(states, dict):
                pipe = states.get("_pipeline")
                if pipe:
                    observed_snapshots.append(
                        {
                            "current_stage_key": pipe["current_stage_key"],
                            "completed_stages": pipe["completed_stages"],
                            "progress_percentage": pipe["progress_percentage"],
                            "records_processed": pipe["records_processed"],
                            "stages": [(s["key"], s["status"]) for s in pipe["stages"]],
                        }
                    )
                for agent_name in expected_agents:
                    if agent_name in states and isinstance(states[agent_name], dict):
                        st_val = states[agent_name].get("status")
                        if st_val in {"running", "completed", "failed"}:
                            agent_events.append((agent_name, st_val))
            if orig_cb:
                return orig_cb(stage_name, states)

        kwargs["progress_callback"] = wrapped_cb
        return orig_run_pipeline(*args, **kwargs)

    monkeypatch.setattr(conv_svc, "run_conversational_detection_pipeline", spy_run_pipeline)

    csv_body = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,Hello there\n"
        "c1,2,assistant,Hi how can I help?\n"
    ).encode("utf-8")
    up = client.post(
        "/api/conversation-datasets/upload",
        files={"file": ("progress_test.csv", io.BytesIO(csv_body), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    run_resp = client.post(f"/api/conversation-datasets/{ds_id}/analyze", json={})
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    status_resp = client.get(f"/api/conversation-analysis/{run_id}/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["status"] == "completed"

    pipe = status_data["agent_states"]["_pipeline"]
    expected_keys = [k for k, _ in CONVERSATION_PIPELINE_STAGES]
    assert [s["key"] for s in pipe["stages"]] == expected_keys
    assert all(s["status"] == "completed" for s in pipe["stages"])
    assert pipe["completed_stages"] == 7
    assert pipe["total_stages"] == 7
    assert pipe["progress_percentage"] == 100.0
    assert pipe["records_processed"] == 2
    assert pipe["total_records"] == 2
    assert pipe["elapsed_ms"] >= 0

    # Verify progressive monotonically non-decreasing stage snapshots were emitted
    pcts = [snap["progress_percentage"] for snap in observed_snapshots]
    assert pcts == sorted(pcts)
    assert pcts[0] < 100.0
    assert pcts[-1] == 100.0
    assert any(s == "running_text_agents" for s in (snap["current_stage_key"] for snap in observed_snapshots))
    assert any(s == "checking_structure" for s in (snap["current_stage_key"] for snap in observed_snapshots))
    assert any(s == "calculating_dqs" for s in (snap["current_stage_key"] for snap in observed_snapshots))

    # Every detection agent must transition through running BEFORE completed in final state
    for agent_name in expected_agents:
        assert status_data["agent_states"][agent_name]["status"] == "completed"
        run_idx = agent_events.index((agent_name, "running"))
        done_idx = agent_events.index((agent_name, "completed"))
        assert run_idx < done_idx

    # Sequential agents: Conversation Structure starts/finishes before Conversation Consistency runs
    struct_start = agent_events.index(("Conversation Structure Agent", "running"))
    consist_start = agent_events.index(("Conversation Consistency Agent", "running"))
    assert struct_start < consist_start


def test_conversational_progress_tracker_failure_and_retry(
    conv_api_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = conv_api_env["client"]
    csv_body = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,First message\n"
        "c1,2,assistant,Second message\n"
    ).encode("utf-8")
    up = client.post(
        "/api/conversation-datasets/upload",
        files={"file": ("retry_test.csv", io.BytesIO(csv_body), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    from app.agents.conversational.conversation_structure_agent import ConversationStructureAgent

    orig_detect = ConversationStructureAgent.detect

    def failing_structure(self, *args, **kwargs):
        raise RuntimeError("Simulated structure validation failure")

    monkeypatch.setattr(ConversationStructureAgent, "detect", failing_structure)

    run_resp = client.post(f"/api/conversation-datasets/{ds_id}/analyze", json={})
    assert run_resp.status_code == 202
    failed_run_id = run_resp.json()["id"]

    failed_status = client.get(f"/api/conversation-analysis/{failed_run_id}/status").json()
    assert failed_status["status"] == "failed"
    assert "Simulated structure validation failure" in (failed_status["error_message"] or "")
    pipe = failed_status["agent_states"]["_pipeline"]
    stage_by_key = {s["key"]: s for s in pipe["stages"]}
    assert stage_by_key["preprocessing"]["status"] == "completed"
    assert stage_by_key["running_text_agents"]["status"] == "completed"
    assert stage_by_key["checking_structure"]["status"] == "failed"
    assert "Simulated structure validation failure" in (stage_by_key["checking_structure"]["error"] or "")
    assert failed_status["agent_states"]["Conversation Structure Agent"]["status"] == "failed"
    assert failed_status["agent_states"]["Conversation Consistency Agent"]["status"] == "pending"
    assert pipe["progress_percentage"] < 100.0

    # Restore agent and retry the failed run
    monkeypatch.setattr(ConversationStructureAgent, "detect", orig_detect)
    retry_resp = client.post(f"/api/conversation-analysis/{failed_run_id}/retry")
    assert retry_resp.status_code == 202, retry_resp.text
    retry_run_id = retry_resp.json()["id"]
    assert retry_run_id != failed_run_id

    retry_status = client.get(f"/api/conversation-analysis/{retry_run_id}/status").json()
    assert retry_status["status"] == "completed"
    assert retry_status["agent_states"]["_pipeline"]["progress_percentage"] == 100.0


def test_conversational_duplicate_resolution_keep_both_keep_one_delete_copies_and_undo(
    conv_api_env: dict,
) -> None:
    client: TestClient = conv_api_env["client"]
    conv_dir: Path = conv_api_env["dirs"]["conversation"]

    csv_body = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,How do I reset my password?\n"
        "c1,2,assistant,Click Forgot Password on login.\n"
        "c1,3,assistant,Let me know if you need a reset link.\n"
        "c1,4,user,How do I reset my password?\n"
    ).encode("utf-8")
    orig_sha = hashlib.sha256(csv_body).hexdigest()

    up = client.post(
        "/api/conversation-datasets/upload",
        files={"file": ("dup_res.csv", io.BytesIO(csv_body), "text/csv")},
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    run_resp = client.post(f"/api/conversation-datasets/{ds_id}/analyze", json={})
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/conversation-analysis/{run_id}/results?page_size=50").json()
    dup_sugg = next(s for s in results["suggestions"] if s["issue_type"] == "exact_duplicate")
    avail_keys = [a["key"] for a in dup_sugg["evidence"]["available_actions"]]
    assert "delete_copies" in avail_keys
    assert "keep_one" in avail_keys
    assert "keep_both" in avail_keys
    occs = dup_sugg["evidence"]["occurrences"]
    assert len(occs) == 2
    assert occs[0]["row_number"] == 1
    assert occs[1]["row_number"] == 4

    # Destructive action without confirm_destructive must be rejected
    bad_del = client.post(
        f"/api/conversation-suggestions/{dup_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_copies", "confirm_destructive": False},
    )
    assert bad_del.status_code == 400

    # 1) Delete Copies: retains original row 1, removes copy row 4
    del_resp = client.post(
        f"/api/conversation-suggestions/{dup_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "delete_copies", "confirm_destructive": True},
    )
    assert del_resp.status_code == 200
    assert del_resp.json()["suggestion"]["evidence"]["retained_row_number"] == 1
    assert del_resp.json()["suggestion"]["evidence"]["removed_row_numbers"] == [4]

    applied_del = client.post(f"/api/conversation-analysis/{run_id}/apply-corrections")
    assert applied_del.status_code == 200
    assert applied_del.json()["quality_evaluation"]["after"]["uniqueness_score"] == 100.0
    assert applied_del.json()["quality_evaluation"]["after"]["overall_score"] > applied_del.json()["quality_evaluation"]["before"]["overall_score"]

    dl_del = client.get(f"/api/conversation-analysis/{run_id}/cleaned/download").content.decode("utf-8")
    lines_del = [ln for ln in dl_del.strip().splitlines() if ln.strip()]
    assert len(lines_del) == 4  # header + 3 remaining rows
    assert "c1,1,user,How do I reset my password?" in dl_del
    assert "c1,4,user,How do I reset my password?" not in dl_del

    # History stores action & decision details
    hist = client.get(f"/api/conversation-analysis/{run_id}/history").json()
    assert len(hist["history_batches"]) == 1
    assert hist["decision_logs"][-1]["decision"] in {"delete_copies", "applied"}
    assert any(log["decision"] == "delete_copies" for log in hist["decision_logs"])

    # Undo restores original order (all 4 data rows back in place)
    undo1 = client.post(f"/api/conversation-analysis/{run_id}/undo", json={"target_status": "pending"})
    assert undo1.status_code == 200
    assert undo1.json()["quality_evaluation"]["after"] is None

    # 2) Keep One: user selects occurrence 2 (Row 4) instead of Row 1
    keep_one_resp = client.post(
        f"/api/conversation-suggestions/{dup_sugg['id']}/decision",
        json={
            "decision": "approved",
            "selected_action": "keep_one",
            "retained_record_id": occs[1]["record_id"],
            "retained_row_number": 4,
            "confirm_destructive": True,
        },
    )
    assert keep_one_resp.status_code == 200
    assert keep_one_resp.json()["suggestion"]["evidence"]["retained_row_number"] == 4
    assert keep_one_resp.json()["suggestion"]["evidence"]["removed_row_numbers"] == [1]

    assert client.post(f"/api/conversation-analysis/{run_id}/apply-corrections").status_code == 200
    dl_keep_one = client.get(f"/api/conversation-analysis/{run_id}/cleaned/download").content.decode("utf-8")
    assert "c1,4,user,How do I reset my password?" in dl_keep_one
    assert "c1,1,user,How do I reset my password?" not in dl_keep_one

    # Undo again before testing Keep Both
    assert client.post(f"/api/conversation-analysis/{run_id}/undo", json={"target_status": "pending"}).status_code == 200

    # 3) Keep Both: preserves all occurrences and clears uniqueness penalty
    keep_both_resp = client.post(
        f"/api/conversation-suggestions/{dup_sugg['id']}/decision",
        json={"decision": "approved", "selected_action": "keep_both"},
    )
    assert keep_both_resp.status_code == 200
    applied_both = client.post(f"/api/conversation-analysis/{run_id}/apply-corrections").json()
    assert applied_both["quality_evaluation"]["after"]["uniqueness_score"] == 100.0

    dl_both = client.get(f"/api/conversation-analysis/{run_id}/cleaned/download").content.decode("utf-8")
    lines_both = [ln for ln in dl_both.strip().splitlines() if ln.strip()]
    assert len(lines_both) == 5  # header + all 4 rows preserved

    # Original file remains 100% immutable throughout
    stored_raw = next(conv_dir.glob("conv_*.csv"))
    assert hashlib.sha256(stored_raw.read_bytes()).hexdigest() == orig_sha
