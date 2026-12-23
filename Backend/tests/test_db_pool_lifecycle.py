import concurrent.futures
import io
import os
import time
from pathlib import Path

import pytest
import sqlalchemy
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import app.services.analysis_service as analysis_service
from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app


@pytest.fixture()
def pool_env(tmp_path, monkeypatch):
    """
    Create a strict QueuePool (pool_size=2, max_overflow=1, pool_timeout=2) backed by a
    temporary SQLite file so real pool checkout/return counts and exhaustion limits are tested.
    """
    upload_dir = tmp_path / "uploads"
    cleaned_dir = tmp_path / "cleaned"
    upload_dir.mkdir(parents=True, exist_ok=True)
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))
    monkeypatch.setenv("CLEANED_DIR", str(cleaned_dir))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    db_file = tmp_path / "pool_test.db"
    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=QueuePool,
        pool_size=2,
        max_overflow=1,
        pool_timeout=2.0,
        pool_pre_ping=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_wal(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    claims = {
        "uid": "uid-pool-tester",
        "email": "pool@dataguard.ai",
        "name": "Pool Tester",
    }
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: claims

    with TestClient(app) as client:
        yield client, engine, TestingSessionLocal, upload_dir, cleaned_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
    get_settings.cache_clear()


def _build_csv_with_20_plus_issues() -> bytes:
    """Build a CSV dataset guaranteed to produce at least 20 deterministically fixable suggestions."""
    lines = ["id,age,city,amount,order_date"]
    for i in range(1, 31):
        if i <= 12:
            # 12 missing age cells -> 12 missing_value suggestions
            lines.append(f"{i},,Pune,{100 + i},2025-01-{(i % 28) + 1:02d}")
        elif i <= 22:
            # 10 negative amounts -> 10 confirmed_rule_violation suggestions (with fix/set_missing or text/date)
            # Also lowercase city 'pune' on rows 13..22 -> 10 formatting_inconsistency suggestions
            lines.append(f"{i},30,pune,{100 + i},2025-01-{(i % 28) + 1:02d}")
        else:
            lines.append(f"{i},29,Pune,{100 + i},2025-01-{(i % 28) + 1:02d}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def test_postgresql_pool_configuration_kwargs(monkeypatch):
    """Verify connection.py configures safe pool_size, max_overflow, pool_timeout, pool_recycle, and pool_pre_ping."""
    import importlib
    import app.database.connection as conn_mod

    captured_calls = []
    real_create_engine = sqlalchemy.create_engine

    def fake_create_engine(url, **kwargs):
        captured_calls.append((url, kwargs))
        return real_create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})

    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/dataguard_ai")
    monkeypatch.setenv("DB_POOL_SIZE", "10")
    monkeypatch.setenv("DB_MAX_OVERFLOW", "10")
    monkeypatch.setenv("DB_POOL_TIMEOUT", "30")
    monkeypatch.setenv("DB_POOL_RECYCLE", "1800")
    get_settings.cache_clear()
    monkeypatch.setattr(sqlalchemy, "create_engine", fake_create_engine)

    try:
        importlib.reload(conn_mod)
        assert len(captured_calls) == 1
        url, kwargs = captured_calls[0]
        assert url.startswith("postgresql+psycopg2://")
        assert kwargs["pool_pre_ping"] is True
        assert kwargs["pool_size"] == 10
        assert kwargs["max_overflow"] == 10
        assert kwargs["pool_timeout"] == 30
        assert kwargs["pool_recycle"] == 1800
    finally:
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        get_settings.cache_clear()
        monkeypatch.setattr(sqlalchemy, "create_engine", real_create_engine)
        importlib.reload(conn_mod)


def test_authenticated_requests_and_apply_20_corrections_release_pool(pool_env, monkeypatch):
    """
    Run multiple authenticated requests, apply >= 20 approved corrections, and verify
    zero DB connections are held during Pandas/validation processing and after completion.
    """
    client, engine, _, upload_dir, _ = pool_env

    # Repeated authenticated requests against strict max-3 pool
    for _ in range(12):
        res = client.get("/api/users/me")
        assert res.status_code == 200
        assert engine.pool.checkedout() == 0

    raw_csv = _build_csv_with_20_plus_issues()
    up = client.post("/api/datasets/upload", files={"file": ("twenty_issues.csv", raw_csv, "text/csv")})
    assert up.status_code == 201, up.text
    dataset_id = up.json()["dataset"]["id"]
    assert engine.pool.checkedout() == 0

    start = client.post(f"/api/datasets/{dataset_id}/analyze")
    assert start.status_code == 202
    run_id = start.json()["run"]["id"]
    assert engine.pool.checkedout() == 0

    results = client.get(f"/api/analysis/{run_id}/results").json()
    assert engine.pool.checkedout() == 0

    fixable = [
        s for s in results["suggestions"]
        if s["action_type"] not in ("manual_review",)
    ]
    assert len(fixable) >= 20, f"Expected >=20 fixable suggestions, got {len(fixable)}"

    sugg_ids = [s["id"] for s in fixable[:20]]
    bulk = client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": sugg_ids, "decision": "approved"},
    )
    assert bulk.status_code == 200
    assert bulk.json()["updated_count"] == 20
    assert engine.pool.checkedout() == 0

    # Spy on validate_cleaned_dataset to verify 0 connections are checked out during Pandas work
    checkedout_during_pandas = []
    real_validate = analysis_service.validate_cleaned_dataset

    def spy_validate(*args, **kwargs):
        checkedout_during_pandas.append(engine.pool.checkedout())
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(analysis_service, "validate_cleaned_dataset", spy_validate)

    apply_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    export_data = apply_res.json()["cleaned_export"]
    assert export_data["applied_corrections_count"] == 20
    assert checkedout_during_pandas == [0]
    assert engine.pool.checkedout() == 0

    # Original file remains untouched
    stored_files = list(upload_dir.glob("*.csv"))
    assert len(stored_files) == 1
    assert stored_files[0].read_bytes() == raw_csv


def test_apply_corrections_while_concurrent_api_requests_execute(pool_env, monkeypatch):
    """
    Simulate an expensive apply-corrections operation running concurrently with other
    authenticated API requests on a tiny pool (size=2, overflow=1, timeout=2s).
    """
    client, engine, _, _, _ = pool_env

    raw_csv = _build_csv_with_20_plus_issues()
    up = client.post("/api/datasets/upload", files={"file": ("concurrent.csv", raw_csv, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    results = client.get(f"/api/analysis/{run_id}/results").json()
    sugg_ids = [s["id"] for s in results["suggestions"] if s["action_type"] != "manual_review"][:20]
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": sugg_ids, "decision": "approved"},
    ).status_code == 200

    observed_checkedout = []
    real_validate = analysis_service.validate_cleaned_dataset

    def slow_validate(*args, **kwargs):
        observed_checkedout.append(engine.pool.checkedout())
        time.sleep(0.5)
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(analysis_service, "validate_cleaned_dataset", slow_validate)

    def do_apply():
        return client.post(f"/api/analysis/{run_id}/apply-corrections")

    def do_concurrent_read(idx: int):
        if idx % 3 == 0:
            return client.get("/api/users/me")
        if idx % 3 == 1:
            return client.get(f"/api/analysis/{run_id}/status")
        return client.get("/api/datasets")

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        apply_future = executor.submit(do_apply)
        read_futures = [executor.submit(do_concurrent_read, i) for i in range(12)]
        apply_resp = apply_future.result(timeout=15)
        read_resps = [f.result(timeout=15) for f in read_futures]

    assert apply_resp.status_code == 200, apply_resp.text
    assert all(r.status_code == 200 for r in read_resps)
    assert len(observed_checkedout) == 1
    assert engine.pool.checkedout() == 0


def test_exception_releases_session_and_cleans_up(pool_env, monkeypatch):
    """Verify exceptions during Pandas processing, DB commit, and routes roll back and return connections."""
    client, engine, TestingSessionLocal, _, cleaned_dir = pool_env

    raw_csv = _build_csv_with_20_plus_issues()
    up = client.post("/api/datasets/upload", files={"file": ("err_case.csv", raw_csv, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    results = client.get(f"/api/analysis/{run_id}/results").json()
    sugg_ids = [s["id"] for s in results["suggestions"] if s["action_type"] != "manual_review"][:5]
    assert client.post(
        f"/api/analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": sugg_ids, "decision": "approved"},
    ).status_code == 200

    # 1. Exception during Phase 2 (Pandas/Validation)
    def boom_validate(*args, **kwargs):
        raise RuntimeError("Simulated validation crash")

    monkeypatch.setattr(analysis_service, "validate_cleaned_dataset", boom_validate)
    with pytest.raises(RuntimeError, match="Simulated validation crash"):
        client.post(f"/api/analysis/{run_id}/apply-corrections")
    assert engine.pool.checkedout() == 0
    assert len(list(cleaned_dir.glob("*"))) == 0

    # 2. Exception during Phase 3 (DB persistence commit failure) -> rollback + delete orphan file + close session
    monkeypatch.undo()
    real_validate = analysis_service.validate_cleaned_dataset
    monkeypatch.setattr(analysis_service, "validate_cleaned_dataset", real_validate)

    @event.listens_for(sqlalchemy.orm.Session, "before_commit")
    def fail_on_export_commit(session):
        for obj in session.new:
            if obj.__class__.__name__ == "CleanedDatasetExport":
                raise RuntimeError("Simulated DB commit failure")

    try:
        with pytest.raises(RuntimeError, match="Simulated DB commit failure"):
            client.post(f"/api/analysis/{run_id}/apply-corrections")
    finally:
        event.remove(sqlalchemy.orm.Session, "before_commit", fail_on_export_commit)

    assert engine.pool.checkedout() == 0
    # Orphan cleaned file must be cleaned up on rollback
    assert len(list(cleaned_dir.glob("*"))) == 0
    # Suggestions remain approved and not erroneously marked applied
    suggs = client.get(f"/api/analysis/{run_id}/suggestions", params={"status": "approved"}).json()
    assert len(suggs) == 5

    # 3. 404 exception on standard Depends(get_db) route releases connection
    not_found = client.get("/api/datasets/999999")
    assert not_found.status_code == 404
    assert engine.pool.checkedout() == 0


def test_no_pool_exhaustion_after_repeated_operations(pool_env):
    """Execute many more cycles than pool_size + max_overflow (3) and verify zero exhaustion."""
    client, engine, _, _, _ = pool_env

    raw_csv = _build_csv_with_20_plus_issues()
    up = client.post("/api/datasets/upload", files={"file": ("repeat.csv", raw_csv, "text/csv")})
    assert up.status_code == 201
    dataset_id = up.json()["dataset"]["id"]

    run_id = client.post(f"/api/datasets/{dataset_id}/analyze").json()["run"]["id"]
    results = client.get(f"/api/analysis/{run_id}/results").json()
    fixable_ids = [s["id"] for s in results["suggestions"] if s["action_type"] != "manual_review"][:10]

    # Run 10 full approve -> apply -> fetch -> list -> status cycles on a pool with max 3 connections
    for sid in fixable_ids:
        dec = client.post(f"/api/suggestions/{sid}/decision", json={"decision": "approved"})
        assert dec.status_code == 200
        app_res = client.post(f"/api/analysis/{run_id}/apply-corrections")
        assert app_res.status_code == 200, app_res.text
        assert client.get(f"/api/analysis/{run_id}/status").status_code == 200
        assert client.get(f"/api/analysis/{run_id}/results").status_code == 200
        assert client.get("/api/datasets").status_code == 200
        assert client.get("/api/users/me").status_code == 200
        assert engine.pool.checkedout() == 0
