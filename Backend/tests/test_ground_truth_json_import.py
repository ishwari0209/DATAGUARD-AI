"""Regression tests for GroundTruthAnnotation JSON import & validation errors."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.evaluation.benchmark_manager import parse_annotations_payload
from app.evaluation.schemas import GroundTruthAnnotation
from app.main import app


FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "iris_ground_truth_template.json"


@pytest.fixture()
def gt_import_client(tmp_path, monkeypatch):
    for key, env_name in (
        ("uploads", "UPLOAD_DIR"),
        ("cleaned", "CLEANED_DIR"),
        ("evaluation", "EVALUATION_DIR"),
        ("pending", "PENDING_UPLOAD_DIR"),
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

    claims = {"uid": "uid-gt-import", "email": "gt@dataguard.ai", "name": "GT Importer"}
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def _make_150_row_iris_csv() -> bytes:
    rows = []
    for i in range(150):
        species = "setosa" if i < 50 else "versicolor" if i < 100 else "virginica"
        rows.append(
            {
                "sepal_length": round(4.5 + (i % 20) * 0.1, 1),
                "sepal_width": round(2.5 + (i % 15) * 0.1, 1),
                "petal_length": round(1.2 + (i % 25) * 0.1, 1),
                "petal_width": round(0.2 + (i % 10) * 0.1, 1),
                "species": species,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def test_iris_15_annotation_json_passes_pydantic_and_upload_api(gt_import_client):
    raw_json = FIXTURE_PATH.read_text(encoding="utf-8")

    # 1. Direct Pydantic & payload parser validation (as array)
    parsed = parse_annotations_payload(raw_json, default_source="explicit_verified")
    assert len(parsed) == 15
    for item in parsed:
        GroundTruthAnnotation.model_validate(item)

    # 2. Wrapped object {"annotations": [...]} also accepted
    wrapped = json.dumps({"annotations": json.loads(raw_json)})
    parsed_wrapped = parse_annotations_payload(wrapped, default_source="explicit_verified")
    assert len(parsed_wrapped) == 15

    # 3. Full API upload against 150-row Iris CSV
    iris_bytes = _make_150_row_iris_csv()
    up = gt_import_client.post(
        "/api/evaluation/benchmark/upload",
        data={"name": "Iris GT Import Test", "annotations_json": raw_json},
        files={"corrupted_file": ("iris_corrupted.csv", io.BytesIO(iris_bytes), "text/csv")},
    )
    assert up.status_code == 201, up.text
    body = up.json()
    assert body["annotations_count"] == 15
    assert body["benchmark"]["has_ground_truth"] is True
    assert body["benchmark"]["annotation_source"] == "explicit_verified"


def test_ground_truth_json_rejection_cases(gt_import_client):
    iris_bytes = _make_150_row_iris_csv()

    def _upload(raw_payload: str):
        return gt_import_client.post(
            "/api/evaluation/benchmark/upload",
            data={"name": "Bad GT", "annotations_json": raw_payload},
            files={"corrupted_file": ("iris_corrupted.csv", io.BytesIO(iris_bytes), "text/csv")},
        )

    # 1. Unsupported error_type: negative_measurement
    res_neg = _upload(
        json.dumps([{"error_type": "negative_measurement", "row_number": 1, "column_name": "sepal_length"}])
    )
    assert res_neg.status_code == 400
    assert "negative_measurement" in res_neg.json()["detail"]

    # 2. Invalid JSON syntax (single-quoted keys / trailing comma)
    res_quote = _upload("[{'error_type': 'invalid_value', 'row_number': 1}]")
    assert res_quote.status_code == 400
    assert "Invalid ground-truth annotations JSON" in res_quote.json()["detail"]

    res_trailing = _upload('[{"error_type": "invalid_value", "row_number": 1,}]')
    assert res_trailing.status_code == 400
    assert "Invalid ground-truth annotations JSON" in res_trailing.json()["detail"]

    # 3. Syntactically valid JSON with wrong top-level object key (e.g. {"errors": [...]})
    res_obj = _upload(json.dumps({"errors": [{"error_type": "invalid_value", "row_number": 1}]}))
    assert res_obj.status_code == 400
    assert "JSON list" in res_obj.json()["detail"]

    # 4. Syntactically valid JSON with numeric expected_value/corrupted_value instead of string
    res_num = _upload(
        json.dumps([{"error_type": "invalid_value", "row_number": 1, "column_name": "sepal_length", "expected_value": 5.1}])
    )
    assert res_num.status_code == 400
    assert "string" in res_num.json()["detail"].lower()

    # 5. Missing locator (row_number/record_id/duplicate_group_rows omitted)
    with pytest.raises(ValidationError):
        GroundTruthAnnotation(error_type="invalid_value", column_name="sepal_length")

    # 6. Unknown column name rejected by benchmark compatibility validation
    res_col = _upload(
        json.dumps([{"error_type": "invalid_value", "row_number": 1, "column_name": "sepal length"}])
    )
    assert res_col.status_code == 400
    assert "unknown field/column" in res_col.json()["detail"].lower()

    # 7. Out-of-bounds row_number rejected
    res_row = _upload(
        json.dumps([{"error_type": "invalid_value", "row_number": 151, "column_name": "sepal_length"}])
    )
    assert res_row.status_code == 400
    assert "exceeds corrupted dataset rows" in res_row.json()["detail"].lower()
