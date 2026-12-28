"""Phase B tests: Modality-Aware Evaluation Router, Adapters, 8-Stage Progress & Status API."""

from __future__ import annotations

import io
import os
import struct
import wave
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.evaluation.adapters import EVALUATION_PIPELINE_STAGES
from app.main import app


def _make_png(color=(30, 140, 220), size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_wav(freq_hz=440, duration_ms=150, sample_rate=8000) -> bytes:
    n_samples = int(sample_rate * duration_ms / 1000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * ((i * freq_hz % sample_rate) / sample_rate * 2.0 - 1.0))
            frames.extend(struct.pack("<h", max(-32767, min(32767, val))))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


@pytest.fixture()
def phase_b_client(tmp_path, monkeypatch):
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
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    # Keep DuplicateTextAgent deterministic offline without downloading HF weights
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

    claims = {"uid": "uid-phase-b", "email": "phaseb@dataguard.ai", "name": "Phase B"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def test_router_executes_all_six_dataset_pipelines_and_tracks_8_stages(phase_b_client: TestClient):
    client = phase_b_client
    expected_stage_keys = [k for k, _ in EVALUATION_PIPELINE_STAGES]

    # 1. TEXT
    txt_csv = (
        "doc_id,review_text,sentiment\n"
        "d1,<b>Great camera quality and battery endurance</b>,positive\n"
        "d2,,positive\n"
        "d3,<b>Great camera quality and battery endurance</b>,positive\n"
    ).encode("utf-8")
    b_txt = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("text_bench.csv", io.BytesIO(txt_csv), "text/csv")},
    ).json()["benchmark"]
    r_txt = client.post("/api/evaluation/run", json={"benchmark_id": b_txt["id"]})
    assert r_txt.status_code == 201, r_txt.text
    d_txt = r_txt.json()
    assert d_txt["dataset_type"] == "text"
    assert d_txt["pipeline_name"] == "Text Quality Detection Pipeline"
    assert "Missing Text Agent" in d_txt["pipeline_agents"]
    assert d_txt["efficiency_metrics"]["errors_detected"] >= 2
    assert [s["key"] for s in d_txt["progress_state"]["stages"]] == expected_stage_keys
    assert d_txt["progress_state"]["progress_percentage"] == 100.0
    assert d_txt["agent_states"]["Missing Text Agent"]["status"] == "completed"

    # Check status API
    st_txt = client.get(f"/api/evaluation/{d_txt['id']}/status")
    assert st_txt.status_code == 200
    assert st_txt.json()["status"] == "completed"
    assert st_txt.json()["pipeline_name"] == "Text Quality Detection Pipeline"

    # 2. CONVERSATIONAL (must NOT route as plain Text)
    conv_csv = (
        "conversation_id,turn_number,speaker_role,message\n"
        "c1,1,user,How do I reset my PIN?\n"
        "c1,2,bot_invalid,\n"
        ",1,assistant,You can reset it in settings.\n"
    ).encode("utf-8")
    b_conv = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("conv_bench.csv", io.BytesIO(conv_csv), "text/csv")},
    ).json()["benchmark"]
    r_conv = client.post("/api/evaluation/run", json={"benchmark_id": b_conv["id"]})
    assert r_conv.status_code == 201, r_conv.text
    d_conv = r_conv.json()
    assert d_conv["dataset_type"] == "conversational"
    assert d_conv["pipeline_name"] == "Conversational Quality Detection Pipeline"
    assert "Conversation Structure Agent" in d_conv["pipeline_agents"]
    assert "Conversation Consistency Agent" in d_conv["pipeline_agents"]
    assert d_conv["agent_states"]["Conversation Structure Agent"]["status"] == "completed"
    assert d_conv["agent_states"]["Conversation Consistency Agent"]["status"] == "completed"
    assert d_conv["efficiency_metrics"]["errors_detected"] >= 3

    # 3. IMAGE
    png1 = _make_png((25, 110, 210))
    img_zip = _make_zip({"imgs/a.png": png1, "imgs/a_dup.png": png1, "imgs/bad.png": b"corrupt_png_bytes"})
    b_img = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("img_bench.zip", io.BytesIO(img_zip), "application/zip")},
    ).json()["benchmark"]
    r_img = client.post("/api/evaluation/run", json={"benchmark_id": b_img["id"]})
    assert r_img.status_code == 201, r_img.text
    d_img = r_img.json()
    assert d_img["dataset_type"] == "image"
    assert d_img["pipeline_name"] == "Image Quality Detection Pipeline"
    assert "Duplicate Image Agent" in d_img["pipeline_agents"]
    assert d_img["agent_states"]["Duplicate Image Agent"]["status"] == "completed"
    assert d_img["efficiency_metrics"]["errors_detected"] >= 2

    # 4. AUDIO
    wav1 = _make_wav(440)
    aud_zip = _make_zip({"clips/a.wav": wav1, "clips/a_dup.wav": wav1, "clips/bad.wav": b"corrupt_wav"})
    b_aud = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("aud_bench.zip", io.BytesIO(aud_zip), "application/zip")},
    ).json()["benchmark"]
    r_aud = client.post("/api/evaluation/run", json={"benchmark_id": b_aud["id"]})
    assert r_aud.status_code == 201, r_aud.text
    d_aud = r_aud.json()
    assert d_aud["dataset_type"] == "audio"
    assert d_aud["pipeline_name"] == "Audio Quality Detection Pipeline"
    assert "Audio Integrity Agent" in d_aud["pipeline_agents"]
    assert d_aud["agent_states"]["Audio Integrity Agent"]["status"] == "completed"
    assert d_aud["efficiency_metrics"]["errors_detected"] >= 2

    # 5. MULTIMODAL (Images + Text + Labels)
    mm_meta = "image_path,caption,label\nimgs/p1.png,Ocean sunset view,beach\nimgs/p2.png,,mountain\n".encode("utf-8")
    mm_zip = _make_zip({"imgs/p1.png": png1, "imgs/p2.png": b"bad_img", "metadata.csv": mm_meta})
    b_mm = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("mm_bench.zip", io.BytesIO(mm_zip), "application/zip")},
    ).json()["benchmark"]
    r_mm = client.post("/api/evaluation/run", json={"benchmark_id": b_mm["id"]})
    assert r_mm.status_code == 201, r_mm.text
    d_mm = r_mm.json()
    assert d_mm["dataset_type"] == "multimodal"
    assert d_mm["pipeline_name"] == "Multimodal Quality Detection Pipeline"
    assert "Duplicate Text Agent" in d_mm["pipeline_agents"]
    assert "Tabular Metadata Agents" in d_mm["pipeline_agents"]
    assert d_mm["modality_metrics"]["issue_counts_by_modality"].get("image", 0) >= 1

    # 6. AUDIO-MULTIMODAL (Audio + Transcripts ZIP)
    aud_mm_meta = "audio_path,transcript,speaker_id\naudio/s1.wav,Hello welcome,spk_1\naudio/s2.wav,,spk_2\n".encode("utf-8")
    aud_mm_zip = _make_zip({"audio/s1.wav": wav1, "audio/s2.wav": _make_wav(660), "transcripts.csv": aud_mm_meta})
    b_aud_mm = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("aud_mm_bench.zip", io.BytesIO(aud_mm_zip), "application/zip")},
    ).json()["benchmark"]
    r_aud_mm = client.post("/api/evaluation/run", json={"benchmark_id": b_aud_mm["id"]})
    assert r_aud_mm.status_code == 201, r_aud_mm.text
    d_aud_mm = r_aud_mm.json()
    assert d_aud_mm["dataset_type"] == "multimodal"
    assert d_aud_mm["pipeline_name"] == "Audio-Multimodal Quality Detection Pipeline"
    assert "Audio Signal Quality Agent" in d_aud_mm["pipeline_agents"]


def test_router_evaluates_uploaded_typed_datasets_and_async_execution(phase_b_client: TestClient):
    client = phase_b_client

    # Upload a ConversationalDataset directly via Conversational API, then run Evaluation async
    conv_bytes = (
        "conversation_id,turn_number,speaker_role,message\n"
        "s1,1,user,Hello\n"
        "s1,2,assistant,Hi!\n"
    ).encode("utf-8")
    up_conv = client.post(
        "/api/conversation-datasets/upload",
        files={"file": ("uploaded_conv.csv", io.BytesIO(conv_bytes), "text/csv")},
    )
    assert up_conv.status_code == 201, up_conv.text
    conv_ds_id = up_conv.json()["id"]

    r_async = client.post(
        "/api/evaluation/run",
        json={"dataset_id": conv_ds_id, "source_dataset_type": "conversational", "async_execution": True},
    )
    assert r_async.status_code == 201, r_async.text
    eval_id = r_async.json()["id"]

    # TestClient executes BackgroundTasks before returning, so /status shows completed 8 stages
    st = client.get(f"/api/evaluation/{eval_id}/status")
    assert st.status_code == 200
    assert st.json()["status"] == "completed"
    assert st.json()["dataset_type"] == "conversational"
    assert st.json()["source_dataset_id"] == conv_ds_id
    assert st.json()["progress_state"]["progress_percentage"] == 100.0


def test_router_handles_unsupported_modalities_and_pipeline_failures_safely(
    phase_b_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    client = phase_b_client

    # Unsupported source_dataset_type rejected with 400/422
    r_bad = client.post(
        "/api/evaluation/run",
        json={"dataset_id": 1, "source_dataset_type": "video_unknown"},
    )
    assert r_bad.status_code in (400, 422)

    # Simulated runtime failure during Text adapter marks stage 'failed' safely without server crash
    txt_csv = b"doc_id,review_text\nd1,Valid review text sample here\n"
    b_txt = client.post(
        "/api/evaluation/benchmark/upload",
        files={"corrupted_file": ("fail_txt.csv", io.BytesIO(txt_csv), "text/csv")},
    ).json()["benchmark"]

    from app.evaluation.adapters import TextEvaluationAdapter

    def broken_execute(self, **kwargs):
        raise RuntimeError("Simulated LangGraph text pipeline failure")

    monkeypatch.setattr(TextEvaluationAdapter, "execute", broken_execute)
    r_fail = client.post("/api/evaluation/run", json={"benchmark_id": b_txt["id"]})
    assert r_fail.status_code == 201
    data = r_fail.json()
    assert data["status"] == "failed"
    assert data["current_stage"] == "failed"
    assert "Simulated LangGraph text pipeline failure" in (data["error_message"] or "")
    st_by_key = {s["key"]: s for s in data["progress_state"]["stages"]}
    assert st_by_key["pipeline_selection"]["status"] == "completed"
    assert st_by_key["agent_execution"]["status"] == "failed"

    st_api = client.get(f"/api/evaluation/{data['id']}/status").json()
    assert st_api["status"] == "failed"
