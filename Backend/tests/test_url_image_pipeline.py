"""Comprehensive tests for URL-based Image & Multimodal Datasets, SSRF security, and DQS."""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, Generator, List

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings
from app.core.security import get_verified_firebase_claims
from app.database.base import Base
from app.database.connection import get_db
from app.main import app
from app.services.dataset_classifier import classify_dataset_bytes
from app.services.image_preprocessing import ingest_image_bundle
from app.services.image_url_service import (
    fetch_and_cache_image_url,
    fetch_image_urls_deduplicated,
    validate_url_and_resolve,
)


def _make_textured_image(
    fmt: str = "PNG",
    size: tuple[int, int] = (128, 128),
    seed: int = 42,
) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    base = rng.integers(80, 180, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(base, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([w // 5, h // 5, (w * 4) // 5, (h * 4) // 5], outline=(255, 255, 255), width=3)
    draw.line([0, h - 1, w - 1, 0], fill=(10, 220, 40), width=3)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def url_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    dirs = {}
    for name in ("uploads", "text_datasets", "image_datasets", "image_thumbnails", "pending_uploads", "cleaned"):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        dirs[name] = d

    settings = get_settings()
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(dirs["uploads"]))
    monkeypatch.setattr(settings, "TEXT_UPLOAD_DIR", str(dirs["text_datasets"]))
    monkeypatch.setattr(settings, "IMAGE_UPLOAD_DIR", str(dirs["image_datasets"]))
    monkeypatch.setattr(settings, "IMAGE_THUMBNAIL_DIR", str(dirs["image_thumbnails"]))
    monkeypatch.setattr(settings, "PENDING_UPLOAD_DIR", str(dirs["pending_uploads"]))
    monkeypatch.setattr(settings, "CLEANED_DIR", str(dirs["cleaned"]))
    monkeypatch.setattr("app.main.init_db", lambda: None)

    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Offline test")),
    )

    claims = {"uid": "url-alice-uid", "email": "alice.url@dataguard.ai", "name": "Alice URL"}

    def _override_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(claims)

    try:
        with TestClient(app) as client:
            yield {"client": client, "dirs": dirs, "claims": claims, "tmp_path": tmp_path}
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_url_classification_across_formats_and_website_url_distinction() -> None:
    # 1. URL-only CSV -> IMAGE
    buf_img_csv = io.StringIO(newline="")
    csv.writer(buf_img_csv).writerows(
        [
            ["image_url"],
            ["https://cdn.example.com/photos/cat1.png"],
            ["https://cdn.example.com/photos/dog2.jpg"],
            ["https://cdn.example.com/photos/bird3.webp"],
        ]
    )
    res_img_csv = classify_dataset_bytes("only_urls.csv", buf_img_csv.getvalue().encode("utf-8"))
    assert res_img_csv.detected_type == "image"
    assert res_img_csv.recommended_image_column == "image_url"
    assert res_img_csv.signals["is_url_dataset"] is True

    # 2. URL + metadata CSV -> MULTIMODAL
    buf_mm_csv = io.StringIO(newline="")
    csv.writer(buf_mm_csv).writerows(
        [
            ["id", "image_url", "caption", "label", "price"],
            ["1", "https://cdn.example.com/p1.png", "Red sneaker studio shot", "shoes", "79.99"],
            ["2", "https://cdn.example.com/p2.jpg", "Blue canvas backpack", "bags", "49.50"],
        ]
    )
    res_mm_csv = classify_dataset_bytes("catalog_urls.csv", buf_mm_csv.getvalue().encode("utf-8"))
    assert res_mm_csv.detected_type == "multimodal"
    assert res_mm_csv.recommended_image_column == "image_url"
    assert res_mm_csv.recommended_text_column == "caption"
    assert res_mm_csv.recommended_label_column == "label"

    # 3. URL XLSX -> MULTIMODAL
    df_xlsx = pd.DataFrame(
        [
            {"photo_url": "https://cdn.example.com/a.png", "category": "cat", "weight": 4.2},
            {"photo_url": "https://cdn.example.com/b.jpg", "category": "dog", "weight": 12.0},
        ]
    )
    xlsx_buf = io.BytesIO()
    df_xlsx.to_excel(xlsx_buf, index=False, engine="openpyxl")
    res_xlsx = classify_dataset_bytes("pets.xlsx", xlsx_buf.getvalue())
    assert res_xlsx.detected_type == "multimodal"
    assert res_xlsx.recommended_image_column == "photo_url"

    # 4. URL JSON & JSONL -> IMAGE (no extra metadata) and MULTIMODAL (with caption/label)
    json_urls_only = json.dumps(
        ["https://cdn.example.com/1.png", "https://cdn.example.com/2.jpg"]
    ).encode("utf-8")
    res_json_img = classify_dataset_bytes("urls.json", json_urls_only)
    assert res_json_img.detected_type == "image"

    jsonl_mm = "\n".join(
        [
            json.dumps({"img_url": "https://cdn.example.com/1.png", "caption": "A bright sunset over calm water", "label": "nature"}),
            json.dumps({"img_url": "https://cdn.example.com/2.jpg", "caption": "Snowy mountain peak at dawn", "label": "nature"}),
        ]
    ).encode("utf-8")
    res_jsonl_mm = classify_dataset_bytes("scenes.jsonl", jsonl_mm)
    assert res_jsonl_mm.detected_type == "multimodal"
    assert res_jsonl_mm.recommended_image_column == "img_url"

    # 5. Ordinary website URLs must NOT be misclassified as IMAGE or MULTIMODAL
    buf_sites = io.StringIO(newline="")
    csv.writer(buf_sites).writerows(
        [
            ["company", "website", "employees", "revenue"],
            ["Acme", "https://acme.example.com", "120", "4500000"],
            ["Beta", "https://beta.example.org/about.html", "45", "1200000"],
            ["Gamma", "https://gamma.io/docs/index.php", "80", "2100000"],
        ]
    )
    res_sites = classify_dataset_bytes("companies.csv", buf_sites.getvalue().encode("utf-8"))
    assert res_sites.detected_type == "tabular"
    assert "image_url_column" not in res_sites.signals


def test_ssrf_protection_malicious_urls_redirects_timeouts_and_size_limits(tmp_path: Path) -> None:
    def _public_resolver(host: str, port: int) -> List[str]:
        if host == "evil-rebind.example.com":
            return ["10.0.0.42"]
        if host == "meta-dns.example.com":
            return ["169.254.169.254"]
        return ["93.184.216.34"]

    blocked_cases = [
        "file:///etc/passwd",
        "ftp://cdn.example.com/image.png",
        "javascript:alert(1)",
        "https://user:secret@cdn.example.com/image.png",
        "http://localhost/admin.png",
        "http://127.0.0.1:8000/secret.png",
        "http://10.0.0.1/internal.png",
        "http://172.16.5.4/internal.png",
        "http://192.168.1.50/router.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/loopback.png",
        "http://[::ffff:127.0.0.1]/mapped.png",
        "http://metadata.google.internal/computeMetadata/v1/",
        "https://evil-rebind.example.com/pic.png",
        "https://meta-dns.example.com/pic.png",
    ]
    for bad_url in blocked_cases:
        ok, err_cat, _, _ = validate_url_and_resolve(bad_url, resolver=_public_resolver)
        assert not ok, f"Expected SSRF block for {bad_url}"
        assert err_cat == "unsafe_url_ssrf", f"Got {err_cat} for {bad_url}"

    valid_png = _make_textured_image("PNG", size=(96, 96), seed=15)

    def _handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if url_str == "https://cdn.example.com/redirect-safe.png":
            return httpx.Response(302, headers={"Location": "https://cdn2.example.com/final.png"})
        if url_str == "https://cdn2.example.com/final.png":
            return httpx.Response(200, content=valid_png, headers={"Content-Type": "image/png"})
        if url_str == "https://cdn.example.com/redirect-ssrf.png":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        if url_str == "https://cdn.example.com/redirect-file.png":
            return httpx.Response(302, headers={"Location": "file:///etc/passwd"})
        if url_str == "https://cdn.example.com/redirect-loop":
            return httpx.Response(302, headers={"Location": "https://cdn.example.com/redirect-loop"})
        if url_str == "https://cdn.example.com/huge.png":
            return httpx.Response(200, content=b"A" * 5000, headers={"Content-Type": "image/png", "Content-Length": "5000"})
        if url_str == "https://cdn.example.com/timeout.png":
            raise httpx.ReadTimeout("Simulated timeout", request=request)
        if url_str == "https://cdn.example.com/html.jpg":
            return httpx.Response(200, content=b"<!doctype html><html><body>Error</body></html>", headers={"Content-Type": "text/html"})
        return httpx.Response(404, content=b"Not Found", headers={"Content-Type": "text/plain"})

    transport = httpx.MockTransport(_handler)
    cache_dir = tmp_path / "cache"

    # Safe redirect succeeds
    safe_r = fetch_and_cache_image_url(
        "https://cdn.example.com/redirect-safe.png",
        cache_dir,
        transport=transport,
        resolver=_public_resolver,
    )
    assert safe_r.ok is True
    assert safe_r.cached_disk_path is not None and safe_r.cached_disk_path.read_bytes() == valid_png

    # Unsafe redirect to metadata or file:// is blocked before connecting to target
    for redir_bad in (
        "https://cdn.example.com/redirect-ssrf.png",
        "https://cdn.example.com/redirect-file.png",
    ):
        bad_r = fetch_and_cache_image_url(redir_bad, cache_dir, transport=transport, resolver=_public_resolver)
        assert bad_r.ok is False
        assert bad_r.error_category == "unsafe_url_ssrf"

    # Redirect loop blocked
    loop_r = fetch_and_cache_image_url(
        "https://cdn.example.com/redirect-loop",
        cache_dir,
        max_redirects=2,
        transport=transport,
        resolver=_public_resolver,
    )
    assert loop_r.ok is False
    assert loop_r.error_category == "inaccessible_url"

    # Download size limit enforced
    huge_r = fetch_and_cache_image_url(
        "https://cdn.example.com/huge.png",
        cache_dir,
        max_bytes=1024,
        transport=transport,
        resolver=_public_resolver,
    )
    assert huge_r.ok is False
    assert huge_r.error_category == "size_limit_exceeded"

    # Timeout handled cleanly
    timeout_r = fetch_and_cache_image_url(
        "https://cdn.example.com/timeout.png",
        cache_dir,
        max_retries=0,
        transport=transport,
        resolver=_public_resolver,
    )
    assert timeout_r.ok is False
    assert timeout_r.error_category == "timeout"

    # HTML response disguised as .jpg caught cleanly
    html_r = fetch_and_cache_image_url(
        "https://cdn.example.com/html.jpg",
        cache_dir,
        transport=transport,
        resolver=_public_resolver,
    )
    assert html_r.ok is False
    assert html_r.error_category == "html_or_non_image"


def test_url_deduplication_cache_fetches_identical_url_once(tmp_path: Path) -> None:
    calls: Dict[str, int] = {}
    png_bytes = _make_textured_image("PNG", size=(80, 80), seed=31)

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        calls[u] = calls.get(u, 0) + 1
        return httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})

    res = fetch_image_urls_deduplicated(
        [
            "https://cdn.example.com/shared.png",
            "https://cdn.example.com/shared.png",
            "https://cdn.example.com/shared.png",
        ],
        tmp_path / "url_cache",
        transport=httpx.MockTransport(_handler),
        resolver=lambda h, p: ["93.184.216.34"],
    )
    assert calls["https://cdn.example.com/shared.png"] == 1
    assert res["https://cdn.example.com/shared.png"].ok is True


def test_end_to_end_url_multimodal_workflow_edit_replace_remove_undo_and_dqs(
    url_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    client: TestClient = url_env["client"]
    png_ok = _make_textured_image("PNG", size=(128, 128), seed=50)
    png_ok_replacement = _make_textured_image("PNG", size=(128, 128), seed=88)
    with Image.open(io.BytesIO(png_ok)) as im:
        near_buf = io.BytesIO()
        im.resize((96, 96), Image.Resampling.BILINEAR).save(near_buf, format="PNG")
        png_near = near_buf.getvalue()

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u in {
            "https://cdn.example.com/orig.png",
            "https://cdn.example.com/dup_different_url.png",
            "https://cdn.example.com/conflict.png",
        }:
            return httpx.Response(200, content=png_ok, headers={"Content-Type": "image/png"})
        if u == "https://cdn.example.com/near_copy.png":
            return httpx.Response(200, content=png_near, headers={"Content-Type": "image/png"})
        if u == "https://cdn.example.com/fixed_good.png":
            return httpx.Response(200, content=png_ok_replacement, headers={"Content-Type": "image/png"})
        if u == "https://cdn.example.com/broken_404.png":
            return httpx.Response(404, content=b"Not Found", headers={"Content-Type": "text/plain"})
        if u == "https://cdn.example.com/html_page.png":
            return httpx.Response(200, content=b"<html><body>Not an image</body></html>", headers={"Content-Type": "text/html"})
        if u == "https://cdn.example.com/timeout.png":
            raise httpx.ReadTimeout("Timeout", request=request)
        if u == "https://cdn.example.com/corrupt.png":
            return httpx.Response(200, content=b"CORRUPT_PNG_HEADER_BYTES", headers={"Content-Type": "image/png"})
        return httpx.Response(404, content=b"Missing")

    mock_transport = httpx.MockTransport(_handler)
    mock_resolver = lambda h, p: ["127.0.0.1"] if h in {"127.0.0.1", "localhost"} else ["93.184.216.34"]

    # Wire offline DNS & MockTransport cleanly for httpx.Client inside image_url_service
    monkeypatch.setattr("app.services.image_url_service._resolve_host_ips", mock_resolver)
    orig_client_cls = httpx.Client

    def _patched_client(*args, **kwargs):
        kwargs.setdefault("transport", mock_transport)
        return orig_client_cls(*args, **kwargs)

    monkeypatch.setattr("app.services.image_url_service.httpx.Client", _patched_client)

    rows = [
        ["id", "image_url", "caption", "label"],
        ["r1", "https://cdn.example.com/orig.png", "Crisp golden retriever outdoors.", "dog"],
        ["r2", "https://cdn.example.com/dup_different_url.png", "Crisp golden retriever outdoors duplicate.", "dog"],
        ["r3", "https://cdn.example.com/conflict.png", "Unique caption with different label on same bytes.", "cat"],
        ["r4", "https://cdn.example.com/near_copy.png", "Slightly resized version of golden retriever.", "dog"],
        ["r5", "https://cdn.example.com/broken_404.png", "Missing asset returning 404.", "dog"],
        ["r6", "https://cdn.example.com/html_page.png", "HTML webpage disguised as image.", "cat"],
        ["r7", "not-a-valid-url", "Malformed URL cell.", "cat"],
        ["r8", "http://169.254.169.254/latest/meta-data/", "Blocked SSRF metadata URL.", "cat"],
        ["r9", "https://cdn.example.com/timeout.png", "Timed out remote image URL.", "dog"],
        ["r10", "", "Empty image URL row.", "cat"],
    ]
    csv_buf = io.StringIO(newline="")
    csv.writer(csv_buf).writerows(rows)
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    # 1. Unified upload + status -> MULTIMODAL
    up = client.post("/api/datasets/unified/upload", files={"file": ("url_dataset.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201, up.text
    cls_res = client.get(f"/api/datasets/unified/{up.json()['pending_id']}/status").json()
    assert cls_res["status"] == "completed"
    assert cls_res["detected_type"] == "multimodal"
    assert cls_res["recommended_image_column"] == "image_url"

    # 2. Confirm into Multimodal pipeline -> fetches valid URLs into url_cache, leaves raw untouched
    conf = client.post(
        f"/api/datasets/unified/{cls_res['pending_id']}/confirm",
        json={"confirmed_type": "multimodal", "selected_image_column": "image_url"},
    )
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    bundle_dir = next(url_env["dirs"]["image_datasets"].iterdir())
    assert (bundle_dir / "raw" / "url_dataset.csv").read_bytes() == csv_bytes
    assert (bundle_dir / "url_cache").is_dir()

    # Preview includes original source_url, thumbnails, and metadata
    prev = client.get(f"/api/image-datasets/{ds_id}/preview?page_size=20").json()
    assert prev["total_records"] == 10
    r1_prev = next(r for r in prev["records"] if r["record_id"] == "r1")
    assert r1_prev["source_url"] == "https://cdn.example.com/orig.png"
    assert r1_prev["width"] == 128
    assert r1_prev["detected_format"] == "PNG"
    assert r1_prev["thumbnail_url"] is not None
    assert client.get(r1_prev["thumbnail_url"]).status_code == 200

    # 3. Start Image & Multimodal analysis
    run_resp = client.post(
        f"/api/image-datasets/{ds_id}/analyze",
        json={"valid_labels": ["cat", "dog"], "near_duplicate_threshold": 0.84},
    )
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/image-analysis/{run_id}/results?page_size=100").json()
    assert results["run"]["status"] == "completed"
    issue_pairs = {(i["record_id"], i["issue_type"]) for i in results["issues"]}
    assert ("r2", "exact_image_duplicate") in issue_pairs
    assert ("r3", "image_label_conflict") in issue_pairs
    assert ("r4", "near_image_duplicate") in issue_pairs
    assert ("r5", "broken_image_url") in issue_pairs
    assert ("r6", "non_image_url_response") in issue_pairs
    assert ("r7", "invalid_image_url") in issue_pairs
    assert ("r8", "unsafe_image_url") in issue_pairs
    assert ("r9", "inaccessible_image_url") in issue_pairs
    assert ("r10", "null_image_reference") in issue_pairs
    assert all(i["issue_type"] != "semantic_image_duplicate" for i in results["issues"])

    q_before = results["quality_evaluation"]["before"]
    assert q_before["overall_score"] is not None
    assert q_before["completeness_score"] < 100.0
    assert q_before["validity_score"] < 100.0
    assert results["quality_evaluation"]["after"] is None

    # 4. SSRF replacement URL MUST be rejected on decision API
    suggs_by_rec = {(s["record_id"], s["issue_type"]): s for s in results["suggestions"]}
    s_broken = suggs_by_rec[("r5", "broken_image_url")]
    assert [a["key"] for a in s_broken["evidence"]["available_actions"]] == [
        "edit_url",
        "replace_url",
        "remove_row",
        "reject",
    ]
    bad_edit = client.post(
        f"/api/image-suggestions/{s_broken['id']}/decision",
        json={"decision": "approved", "selected_action": "edit_url", "edited_value": "http://127.0.0.1/secret.png"},
    )
    assert bad_edit.status_code == 400

    # 5. Apply edit_url on r5 (broken 404 -> valid), replace_url on r6 (html -> valid),
    #    remove_row on r7/r8/r9/r10, and exact duplicate removal on r2
    assert (
        client.post(
            f"/api/image-suggestions/{s_broken['id']}/decision",
            json={"decision": "approved", "selected_action": "edit_url", "edited_value": "https://cdn.example.com/fixed_good.png"},
        ).status_code
        == 200
    )
    s_html = suggs_by_rec[("r6", "non_image_url_response")]
    assert (
        client.post(
            f"/api/image-suggestions/{s_html['id']}/decision",
            json={"decision": "approved", "selected_action": "replace_url", "edited_value": "https://cdn.example.com/fixed_good.png"},
        ).status_code
        == 200
    )
    for rec_id, itype in (
        ("r7", "invalid_image_url"),
        ("r8", "unsafe_image_url"),
        ("r9", "inaccessible_image_url"),
        ("r10", "null_image_reference"),
    ):
        assert (
            client.post(
                f"/api/image-suggestions/{suggs_by_rec[(rec_id, itype)]['id']}/decision",
                json={"decision": "approved", "selected_action": "remove_row"},
            ).status_code
            == 200
        )
    s_exact = suggs_by_rec[("r2", "exact_image_duplicate")]
    assert client.post(f"/api/image-suggestions/{s_exact['id']}/decision", json={"decision": "approved"}).status_code == 200

    # 6. Apply corrections -> cleaned export has fixed URLs, removes deleted rows, preserves raw/ untouched, improves DQS!
    apply_res = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    apply_json = apply_res.json()
    q_after = apply_json["quality_evaluation"]["after"]
    assert q_after is not None
    assert q_after["completeness_score"] > q_before["completeness_score"]
    assert q_after["validity_score"] > q_before["validity_score"]
    assert q_after["overall_score"] > q_before["overall_score"]

    dl = client.get(f"/api/image-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        cleaned_rows = list(csv.DictReader(io.StringIO(zf.read("url_dataset.csv").decode("utf-8"))))
        kept_ids = {r["id"] for r in cleaned_rows}
        assert kept_ids == {"r1", "r3", "r4", "r5", "r6"}
        assert next(r for r in cleaned_rows if r["id"] == "r5")["image_url"] == "https://cdn.example.com/fixed_good.png"
        assert next(r for r in cleaned_rows if r["id"] == "r6")["image_url"] == "https://cdn.example.com/fixed_good.png"

    # Raw original uploaded CSV remains strictly immutable
    assert (bundle_dir / "raw" / "url_dataset.csv").read_bytes() == csv_bytes

    # 7. Undo reverts After DQS back to None
    undo_res = client.post(f"/api/image-analysis/{run_id}/undo", json={})
    assert undo_res.status_code == 200
    assert undo_res.json()["quality_evaluation"]["after"] is None


def test_url_image_only_csv_ingestion_direct(tmp_path: Path) -> None:
    png_bytes = _make_textured_image("PNG", size=(96, 96), seed=19)
    raw_csv = "image_url\nhttps://cdn.example.com/pic1.png\nhttps://cdn.example.com/pic2.png\n".encode("utf-8")

    ds = ingest_image_bundle(
        files_payload=[("urls.csv", raw_csv)],
        dataset_mode="image",
        selected_image_column="image_url",
        url_transport=httpx.MockTransport(
            lambda req: httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})
        ),
        url_resolver=lambda h, p: ["93.184.216.34"],
    )
    assert ds.dataset_mode == "image"
    assert ds.source_type == "url_image"
    assert len(ds.records) == 2
    assert all(r.is_readable and r.source_url is not None and r.width == 96 for r in ds.records)
