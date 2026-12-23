import io
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Set isolated test env before importing app modules
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def test_env(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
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
        "uid": "firebase-uid-alice",
        "email": "alice@dataguard.ai",
        "name": "Alice Mercer",
    }

    def override_claims():
        return current_claims

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = override_claims

    with TestClient(app) as client:
        yield client, current_claims, upload_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    get_settings.cache_clear()


def _make_xlsx_bytes(rows):
    wb = Workbook()
    ws = wb.active
    for row in rows:
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def test_health_endpoint(test_env):
    client, _, _ = test_env
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_private_endpoints_require_auth(tmp_path):
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        assert client.get("/api/users/me").status_code == 401
        assert client.get("/api/datasets").status_code == 401
        assert client.get("/api/datasets/1").status_code == 401
        assert client.get("/api/datasets/1/preview").status_code == 401
        assert client.delete("/api/datasets/1").status_code == 401


def test_user_me_provisioning(test_env):
    client, _, _ = test_env
    res = client.get("/api/users/me")
    assert res.status_code == 200
    data = res.json()
    assert data["firebase_uid"] == "firebase-uid-alice"
    assert data["email"] == "alice@dataguard.ai"
    assert data["full_name"] == "Alice Mercer"


def test_csv_upload_preview_ownership_and_delete(test_env):
    client, claims, upload_dir = test_env

    # Build a 25-row CSV to verify preview caps at 20 rows while total_rows is 25
    lines = ["id,customer_name,score,active"]
    for i in range(1, 26):
        lines.append(f"{i},User {i},{80.5 + i},true")
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")

    res = client.post(
        "/api/datasets/upload",
        files={"file": ("../../customers_report.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 201, res.text
    payload = res.json()
    ds = payload["dataset"]
    assert ds["filename"] == "customers_report.csv"
    assert ds["file_type"] == "csv"
    assert ds["total_rows"] == 25
    assert ds["total_columns"] == 4
    assert "file_path" not in ds
    assert "stored_filename" not in ds
    assert payload["preview_row_count"] == 20
    assert len(payload["rows"]) == 20
    assert [c["name"] for c in payload["columns"]] == [
        "id",
        "customer_name",
        "score",
        "active",
    ]

    # Stored file exists inside upload_dir with untouched bytes
    stored_files = list(upload_dir.glob("*.csv"))
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == csv_bytes

    dataset_id = ds["id"]

    # List datasets & dashboard stats
    list_res = client.get("/api/datasets", params={"search": "customers"})
    assert list_res.status_code == 200
    list_data = list_res.json()
    assert list_data["total_count"] == 1
    assert list_data["stats"]["total_datasets"] == 1
    assert list_data["stats"]["datasets_analyzed"] == 0
    assert list_data["stats"]["issues_detected"] == 0
    assert list_data["stats"]["corrections_approved"] == 0

    # Preview endpoint respects limit <= 20
    prev_res = client.get(f"/api/datasets/{dataset_id}/preview", params={"limit": 10})
    assert prev_res.status_code == 200
    assert prev_res.json()["preview_row_count"] == 10

    # Detail endpoint
    detail_res = client.get(f"/api/datasets/{dataset_id}")
    assert detail_res.status_code == 200
    assert len(detail_res.json()["columns"]) == 4

    # Switch authenticated user to Bob -> strict ownership isolation
    claims["uid"] = "firebase-uid-bob"
    claims["email"] = "bob@dataguard.ai"
    claims["name"] = "Bob Stone"

    assert client.get("/api/datasets").json()["total_count"] == 0
    assert client.get(f"/api/datasets/{dataset_id}").status_code == 404
    assert client.get(f"/api/datasets/{dataset_id}/preview").status_code == 404
    assert client.delete(f"/api/datasets/{dataset_id}").status_code == 404

    # Switch back to Alice and delete
    claims["uid"] = "firebase-uid-alice"
    del_res = client.delete(f"/api/datasets/{dataset_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_id"] == dataset_id
    assert len(list(upload_dir.glob("*.csv"))) == 0


def test_xlsx_upload_and_validation_errors(test_env):
    client, _, _ = test_env

    # Valid XLSX
    valid_xlsx = _make_xlsx_bytes([
        ["order_id", "amount", "status"],
        [1001, 49.95, "paid"],
        [1002, 120.00, "pending"],
    ])
    res = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "orders.xlsx",
                valid_xlsx,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert res.status_code == 201, res.text
    assert res.json()["dataset"]["total_rows"] == 2
    assert res.json()["dataset"]["total_columns"] == 3

    # Duplicate column names in CSV
    dup_csv = b"id,email,email\n1,a@b.com,c@d.com\n"
    res = client.post("/api/datasets/upload", files={"file": ("dup.csv", dup_csv, "text/csv")})
    assert res.status_code == 400
    assert "Duplicate column" in res.json()["detail"]

    # Missing header in CSV
    missing_hdr = b"id,,status\n1,x,ok\n"
    res = client.post("/api/datasets/upload", files={"file": ("missing.csv", missing_hdr, "text/csv")})
    assert res.status_code == 400
    assert "Missing or empty column header" in res.json()["detail"]

    # Empty CSV
    res = client.post("/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert res.status_code == 400

    # Headers only CSV
    res = client.post("/api/datasets/upload", files={"file": ("hdr_only.csv", b"a,b,c\n", "text/csv")})
    assert res.status_code == 400

    # Disguised binary as CSV
    res = client.post("/api/datasets/upload", files={"file": ("fake.csv", b"%PDF-1.5\nbinary", "text/csv")})
    assert res.status_code == 400

    # Corrupted XLSX
    res = client.post("/api/datasets/upload", files={"file": ("bad.xlsx", b"PK\x03\x04corrupt", "application/octet-stream")})
    assert res.status_code == 400

    # Unsupported extension
    res = client.post("/api/datasets/upload", files={"file": ("data.json", b'{"a":1}', "application/json")})
    assert res.status_code == 400

    # Oversized file (> 1 MB in test env)
    oversized = b"a,b\n" + (b"1,2\n" * 300000)
    res = client.post("/api/datasets/upload", files={"file": ("big.csv", oversized, "text/csv")})
    assert res.status_code == 413
