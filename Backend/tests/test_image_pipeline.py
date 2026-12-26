"""Comprehensive tests for Image-Only & Multimodal Dataset Pipelines in DataGuard AI."""

from __future__ import annotations

import csv
import io
import json
import os
import zipfile
from pathlib import Path
from typing import Generator

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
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
from app.services.image_evaluation_service import compute_image_quality_scores
from app.services.image_preprocessing import inspect_zip_manifest, safe_extract_zip_bytes
from app.utils.validators import DatasetValidationError


def _make_textured_image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (128, 128),
    mode: str = "RGB",
    seed: int = 42,
    brightness_bias: int = 120,
    blurry: bool = False,
) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    if blurry:
        # Smooth uniform gradient -> very low Laplacian variance
        arr = np.full((h, w, 3), brightness_bias, dtype=np.uint8)
    else:
        base = rng.integers(max(0, brightness_bias - 40), min(255, brightness_bias + 40), size=(h, w, 3), dtype=np.uint8)
        img = Image.fromarray(base, mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([w // 6, h // 6, (w * 5) // 6, (h * 5) // 6], outline=(255, 255, 255), width=3)
        draw.line([0, 0, w - 1, h - 1], fill=(20, 220, 20), width=2)
        arr = np.asarray(img, dtype=np.uint8)

    pil_img = Image.fromarray(arr, mode="RGB")
    if mode != "RGB":
        pil_img = pil_img.convert(mode)
    buf = io.BytesIO()
    if fmt.upper() in {"JPEG", "JPG"} and pil_img.mode not in {"RGB", "L", "CMYK"}:
        pil_img = pil_img.convert("RGB")
    pil_img.save(buf, format="JPEG" if fmt.upper() == "JPG" else fmt.upper())
    return buf.getvalue()


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, data in entries.items():
            zf.writestr(path, data)
    return buf.getvalue()


@pytest.fixture()
def image_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[dict, None, None]:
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

    # Keep Text semantic duplicate detection deterministic & offline in multimodal tests
    monkeypatch.setattr(
        "app.agents.text.duplicate_text_agent.compute_semantic_embeddings",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Offline test")),
    )

    active_claims = {
        "uid": "img-alice-uid",
        "email": "alice.img@dataguard.ai",
        "name": "Alice Image",
    }

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_verified_firebase_claims] = lambda: dict(active_claims)

    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "claims": active_claims,
                "dirs": dirs,
                "session_local": TestingSessionLocal,
            }
    finally:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def test_zip_path_traversal_and_unsafe_extraction_blocked(tmp_path: Path) -> None:
    traversal_zip = _make_zip_bytes({"../../evil.png": b"1234", "ok/pic.png": _make_textured_image_bytes()})
    with pytest.raises(DatasetValidationError, match="traversal"):
        inspect_zip_manifest(traversal_zip)

    abs_zip = _make_zip_bytes({"/etc/passwd.png": b"1234"})
    with pytest.raises(DatasetValidationError, match="absolute path"):
        safe_extract_zip_bytes(abs_zip, tmp_path / "dest")


def test_classification_rules_image_multimodal_and_standalone_csv(image_env: dict) -> None:
    client: TestClient = image_env["client"]

    # 1. Image-only ZIP with nested folders -> IMAGE
    img_zip = _make_zip_bytes(
        {
            "cats/cat1.jpg": _make_textured_image_bytes("JPEG", seed=1),
            "dogs/nested/dog1.png": _make_textured_image_bytes("PNG", seed=2),
            "birds/b1.webp": _make_textured_image_bytes("WEBP", seed=3),
        }
    )
    up_img = client.post("/api/datasets/unified/upload", files={"file": ("pets.zip", img_zip, "application/zip")})
    assert up_img.status_code == 201, up_img.text
    cls_img = client.get(f"/api/datasets/unified/{up_img.json()['pending_id']}/status").json()
    assert cls_img["detected_type"] == "image"
    assert cls_img["is_ambiguous"] is False
    assert cls_img["signals"]["image_count"] == 3

    # 2. Standalone CSV containing image paths WITHOUT actual images -> NOT multimodal (stays Tabular)
    csv_only = (
        "id,image_path,price,stock\n"
        "1,imgs/item1.jpg,19.99,10\n"
        "2,imgs/item2.jpg,29.50,5\n"
        "3,imgs/item3.jpg,9.99,0\n"
    ).encode("utf-8")
    up_csv = client.post("/api/datasets/unified/upload", files={"file": ("catalog.csv", csv_only, "text/csv")})
    assert up_csv.status_code == 201
    cls_csv = client.get(f"/api/datasets/unified/{up_csv.json()['pending_id']}/status").json()
    assert cls_csv["detected_type"] == "tabular"

    # 3. Multimodal ZIP (CSV + referenced images available) -> MULTIMODAL
    mm_csv = (
        "id,image_path,caption,label\n"
        '1,images/a.png,"Sunny park scene with green trees.",outdoor\n'
        '2,images/b.png,"Cozy indoor reading desk with lamp.",indoor\n'
    ).encode("utf-8")
    mm_zip = _make_zip_bytes(
        {
            "metadata.csv": mm_csv,
            "images/a.png": _make_textured_image_bytes("PNG", seed=10),
            "images/b.png": _make_textured_image_bytes("PNG", seed=20),
        }
    )
    up_mm = client.post("/api/datasets/unified/upload", files={"file": ("mm_bundle.zip", mm_zip, "application/zip")})
    assert up_mm.status_code == 201, up_mm.text
    cls_mm = client.get(f"/api/datasets/unified/{up_mm.json()['pending_id']}/status").json()
    assert cls_mm["detected_type"] == "multimodal"
    assert cls_mm["recommended_image_column"] == "image_path"
    assert cls_mm["recommended_text_column"] == "caption"
    assert cls_mm["recommended_label_column"] == "label"

    # 4. Ambiguous ZIP (images + unrelated CSV with zero path matches) -> ambiguous
    unrel_csv = b"col_a,col_b\n1,2\n3,4\n"
    amb_zip = _make_zip_bytes(
        {
            "data.csv": unrel_csv,
            "pic1.png": _make_textured_image_bytes("PNG", seed=30),
        }
    )
    up_amb = client.post("/api/datasets/unified/upload", files={"file": ("mixed_unmatched.zip", amb_zip, "application/zip")})
    assert up_amb.status_code == 201
    cls_amb = client.get(f"/api/datasets/unified/{up_amb.json()['pending_id']}/status").json()
    assert cls_amb["detected_type"] == "ambiguous"
    assert cls_amb["is_ambiguous"] is True


def test_supported_formats_metadata_extraction_and_unlabeled_skips_labels(image_env: dict) -> None:
    client: TestClient = image_env["client"]
    bundle = _make_zip_bytes(
        {
            "a.jpg": _make_textured_image_bytes("JPEG", size=(128, 128), seed=1),
            "b.png": _make_textured_image_bytes("PNG", size=(128, 128), seed=2),
            "c.webp": _make_textured_image_bytes("WEBP", size=(128, 128), seed=3),
            "d.bmp": _make_textured_image_bytes("BMP", size=(128, 128), seed=4),
            "e.tiff": _make_textured_image_bytes("TIFF", size=(128, 128), seed=5),
            "f.gif": _make_textured_image_bytes("GIF", size=(128, 128), seed=6),
        }
    )
    up = client.post("/api/datasets/unified/upload", files={"file": ("all_formats.zip", bundle, "application/zip")})
    pid = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pid}/confirm", json={"confirmed_type": "image"})
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    prev = client.get(f"/api/image-datasets/{ds_id}/preview").json()
    assert prev["total_records"] == 6
    formats = {r["detected_format"] for r in prev["records"]}
    assert {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"}.issubset(formats)

    # Thumbnail endpoint works with auth
    first_rec = prev["records"][0]
    thumb_resp = client.get(first_rec["thumbnail_url"])
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"].startswith("image/")

    # Run analysis -> unlabeled dataset MUST skip label validation (0 missing_label issues!)
    run_resp = client.post(f"/api/image-datasets/{ds_id}/analyze", json={"enable_semantic_duplicates": False})
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]
    res = client.get(f"/api/image-analysis/{run_id}/results").json()
    assert res["run"]["status"] == "completed"
    assert res["overview"]["labels_evaluated"] is False
    assert res["overview"]["image_label_count"] == 0


def test_image_agents_duplicates_quality_format_replace_remove_undo_and_before_after_dqs(image_env: dict) -> None:
    client: TestClient = image_env["client"]

    base_img = _make_textured_image_bytes("PNG", size=(128, 128), seed=100, brightness_bias=130)
    # Near duplicate (resized slightly)
    with Image.open(io.BytesIO(base_img)) as im:
        near_buf = io.BytesIO()
        im.resize((96, 96), Image.Resampling.BILINEAR).save(near_buf, format="JPEG", quality=85)
        near_img = near_buf.getvalue()

    blurry_img = _make_textured_image_bytes("PNG", size=(128, 128), seed=101, brightness_bias=130, blurry=True)
    tiny_img = _make_textured_image_bytes("PNG", size=(16, 16), seed=102, brightness_bias=130)
    overexp_img = _make_textured_image_bytes("PNG", size=(128, 128), seed=103, brightness_bias=250, blurry=True)
    cmyk_img = _make_textured_image_bytes("JPEG", size=(128, 128), mode="CMYK", seed=104)
    corrupted_img = b"NOT_A_VALID_PNG_BYTES_CORRUPT_HEADER"
    # Wrong extension: PNG bytes saved with .jpg extension
    wrong_ext_png_as_jpg = _make_textured_image_bytes("PNG", size=(128, 128), seed=105)

    bundle = _make_zip_bytes(
        {
            "01_original.png": base_img,
            "02_exact_dup_diff_name.png": base_img,
            "03_near_dup.jpg": near_img,
            "04_blurry.png": blurry_img,
            "05_tiny.png": tiny_img,
            "06_overexposed.png": overexp_img,
            "07_cmyk.jpg": cmyk_img,
            "08_corrupted.png": corrupted_img,
            "09_wrong_ext.jpg": wrong_ext_png_as_jpg,
        }
    )

    up = client.post("/api/datasets/unified/upload", files={"file": ("quality_suite.zip", bundle, "application/zip")})
    assert up.status_code == 201
    pid = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pid}/confirm", json={"confirmed_type": "image"})
    assert conf.status_code == 201
    ds_id = conf.json()["dataset_id"]

    # Record original raw file bytes to prove immutability
    bundle_raw_zip = image_env["dirs"]["image_datasets"] / next(image_env["dirs"]["image_datasets"].iterdir()).name / "raw" / "quality_suite.zip"
    assert bundle_raw_zip.read_bytes() == bundle

    run_resp = client.post(
        f"/api/image-datasets/{ds_id}/analyze",
        json={"near_duplicate_threshold": 0.84},
    )
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/image-analysis/{run_id}/results?page_size=100").json()
    assert results["run"]["status"] == "completed"
    ov = results["overview"]
    assert ov["missing_image_count"] >= 1  # corrupted
    assert ov["exact_duplicate_count"] >= 1
    assert ov["near_duplicate_count"] >= 1
    assert ov["image_quality_count"] >= 3  # blurry, tiny, overexposed
    assert ov["image_format_count"] >= 2  # cmyk, wrong_ext

    # Before score present, After score MUST NOT be present yet
    q_eval = results["quality_evaluation"]
    assert q_eval["before"]["overall_score"] is not None
    assert q_eval["after"] is None
    assert q_eval["comparison"] is None
    before_score = q_eval["before"]["overall_score"]

    # Exact & Near duplicates should expose group paths, hashes, and similarity evidence
    exact_issue = next(i for i in results["issues"] if i["issue_type"] == "exact_image_duplicate")
    assert exact_issue["details"]["sha256_hash"]
    assert len(exact_issue["details"]["image_paths"]) >= 2
    assert len(exact_issue["details"]["hashes"]) >= 2
    near_issue = next(i for i in results["issues"] if i["issue_type"] == "near_image_duplicate")
    assert near_issue["similarity_score"] >= 0.84
    assert len(near_issue["details"]["image_paths"]) >= 2
    assert len(near_issue["details"]["hashes"]) >= 2
    assert all(i["issue_type"] != "semantic_image_duplicate" for i in results["issues"])

    suggs = results["suggestions"]
    near_sugg = next(s for s in suggs if s["issue_type"] == "near_image_duplicate")
    assert near_sugg["requires_manual_review"] is True
    assert near_sugg["recommended_action"] == "manual_review"

    # Bulk-approve guard: attempting to bulk-approve ONLY a near-duplicate must fail cleanly
    bulk_guard = client.post(
        f"/api/image-analysis/{run_id}/suggestions/bulk-decision",
        json={"suggestion_ids": [near_sugg["id"]], "decision": "approved"},
    )
    assert bulk_guard.status_code == 400

    # Replace corrupted image via /replace-image
    corrupt_sugg = next(s for s in suggs if s["issue_type"] == "corrupted_image")
    valid_rep = _make_textured_image_bytes("PNG", size=(128, 128), seed=999)
    rep_resp = client.post(
        f"/api/image-suggestions/{corrupt_sugg['id']}/replace-image",
        files={"file": ("fixed_image.png", valid_rep, "image/png")},
    )
    assert rep_resp.status_code == 200, rep_resp.text
    assert rep_resp.json()["suggestion"]["status"] == "approved"
    assert rep_resp.json()["suggestion"]["replacement_filename"] == "fixed_image.png"

    # Approve exact duplicate removal + CMYK -> RGB + wrong extension fix + remove tiny image
    exact_sugg = next(s for s in suggs if s["issue_type"] == "exact_image_duplicate")
    cmyk_sugg = next(s for s in suggs if s["issue_type"] == "unusual_color_mode")
    tiny_sugg = next(s for s in suggs if s["issue_type"] == "extremely_small_image")
    assert client.post(f"/api/image-suggestions/{exact_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200
    assert client.post(f"/api/image-suggestions/{cmyk_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200
    assert client.post(f"/api/image-suggestions/{tiny_sugg['id']}/decision", json={"decision": "approved", "selected_action": "remove_row"}).status_code == 200
    # Manual keep_both on near duplicate
    assert client.post(f"/api/image-suggestions/{near_sugg['id']}/decision", json={"decision": "approved", "selected_action": "keep_both"}).status_code == 200

    # Apply approved corrections -> generates separate cleaned ZIP + genuine After DQS
    apply_resp = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200, apply_resp.text
    apply_data = apply_resp.json()
    assert apply_data["applied_count"] == 5
    assert apply_data["cleaned_export"]["removed_count"] == 2
    assert apply_data["cleaned_export"]["replaced_count"] == 1
    after_eval = apply_data["quality_evaluation"]["after"]
    cmp_eval = apply_data["quality_evaluation"]["comparison"]
    assert after_eval is not None
    assert after_eval["overall_score"] > before_score
    assert cmp_eval["issues_resolved"] > 0

    # Download cleaned ZIP & verify original stays untouched
    dl = client.get(f"/api/image-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        names = zf.namelist()
        assert "cleaned_manifest.json" in names
        assert "02_exact_dup_diff_name.png" not in names
        assert "05_tiny.png" not in names
        assert "fixed_image.png" in names
    assert bundle_raw_zip.read_bytes() == bundle

    # Undo batch -> resets After score back to None
    undo_resp = client.post(f"/api/image-analysis/{run_id}/undo", json={})
    assert undo_resp.status_code == 200
    assert undo_resp.json()["reverted_count"] == 5
    assert undo_resp.json()["quality_evaluation"]["after"] is None


def test_multimodal_integration_image_label_conflicts_text_and_tabular_no_double_analysis(image_env: dict) -> None:
    client: TestClient = image_env["client"]
    shared_img = _make_textured_image_bytes("PNG", size=(128, 128), seed=55)
    other_img = _make_textured_image_bytes("PNG", size=(128, 128), seed=77)

    # Identical image bytes appear with conflicting labels ('cat' vs 'dog'),
    # plus exact duplicate text, invalid negative price, and missing multimodal image!
    rows = [
        ["id", "image_path", "caption", "label", "price"],
        ["r1", "imgs/cat1.png", "Fluffy orange tabby cat sitting by window.", "cat", "25"],
        ["r2", "imgs/cat2_same_bytes.png", "Fluffy orange tabby cat sitting by window.", "dog", "25"],
        ["r3", "imgs/missing_pic.png", "A calm brown dog resting outdoors.", "dog", "-10"],
        ["r4", "imgs/other.png", "Unique bright bird perched on branch.", " bird ", "15"],
    ]
    buf = io.StringIO(newline="")
    csv.writer(buf).writerows(rows)

    mm_zip = _make_zip_bytes(
        {
            "dataset.csv": buf.getvalue().encode("utf-8"),
            "imgs/cat1.png": shared_img,
            "imgs/cat2_same_bytes.png": shared_img,
            "imgs/other.png": other_img,
        }
    )

    up = client.post("/api/datasets/unified/upload", files={"file": ("multimodal_qa.zip", mm_zip, "application/zip")})
    assert up.status_code == 201
    pid = up.json()["pending_id"]
    conf = client.post(
        f"/api/datasets/unified/{pid}/confirm",
        json={
            "confirmed_type": "multimodal",
            "selected_image_column": "image_path",
            "selected_text_column": "caption",
            "selected_label_column": "label",
        },
    )
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    run_resp = client.post(
        f"/api/image-datasets/{ds_id}/analyze",
        json={"valid_labels": ["cat", "dog", "bird"]},
    )
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    res = client.get(f"/api/image-analysis/{run_id}/results?page_size=100").json()
    assert res["run"]["status"] == "completed"
    ov = res["overview"]
    assert ov["missing_image_count"] >= 1  # r3 missing_pic.png
    assert ov["image_label_conflict_count"] >= 1  # r1 vs r2 same SHA-256 with cat vs dog
    assert ov["text_metadata_count"] >= 1  # DuplicateTextAgent caught r1 vs r2 text dup
    assert ov["tabular_metadata_count"] >= 1  # negative price -10
    assert ov["image_label_count"] >= 1  # " bird " casing/whitespace mismatch

    # Image-label conflict must require manual review and never auto-delete
    conflict_sugg = next(s for s in res["suggestions"] if s["issue_type"] == "image_label_conflict")
    assert conflict_sugg["requires_manual_review"] is True
    assert conflict_sugg["recommended_action"] == "manual_review"

    # Remove Row on missing image record (r3) & normalize label on r4, then apply & check cleaned CSV
    miss_sugg = next(s for s in res["suggestions"] if s["issue_category"] == "missing_image")
    lbl_sugg = next(s for s in res["suggestions"] if s["issue_type"] == "inconsistent_label_format")
    assert client.post(f"/api/image-suggestions/{miss_sugg['id']}/decision", json={"decision": "approved", "selected_action": "remove_row"}).status_code == 200
    assert client.post(f"/api/image-suggestions/{lbl_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200

    apply_resp = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200
    dl = client.get(f"/api/image-analysis/{run_id}/cleaned/download")
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        cleaned_csv_text = zf.read("dataset.csv").decode("utf-8")
        parsed_rows = list(csv.DictReader(io.StringIO(cleaned_csv_text)))
        assert len(parsed_rows) == 3  # r3 removed
        r4 = next(r for r in parsed_rows if r["id"] == "r4")
        assert r4["label"] == "bird"


def test_multi_file_upload_auth_ownership_and_large_batch(image_env: dict) -> None:
    client: TestClient = image_env["client"]

    # 1. Multi-file upload (2 individual images)
    img1 = _make_textured_image_bytes("PNG", size=(96, 96), seed=11)
    img2 = _make_textured_image_bytes("JPEG", size=(96, 96), seed=12)
    up_multi = client.post(
        "/api/datasets/unified/upload",
        files=[
            ("files", ("sample1.png", img1, "image/png")),
            ("files", ("sample2.jpg", img2, "image/jpeg")),
        ],
    )
    assert up_multi.status_code == 201, up_multi.text
    cls_multi = client.get(f"/api/datasets/unified/{up_multi.json()['pending_id']}/status").json()
    assert cls_multi["detected_type"] == "image"
    conf_multi = client.post(f"/api/datasets/unified/{cls_multi['pending_id']}/confirm", json={"confirmed_type": "image"})
    assert conf_multi.status_code == 201
    ds_id = conf_multi.json()["dataset_id"]

    # 2. Ownership isolation: switch to Bob -> Bob cannot access Alice's image dataset
    image_env["claims"].update({"uid": "img-bob-uid", "email": "bob@dataguard.ai", "name": "Bob"})
    assert client.get(f"/api/image-datasets/{ds_id}/preview").status_code == 404
    assert client.delete(f"/api/image-datasets/{ds_id}").status_code == 404

    # 3. Authentication required when claims dependency is not overridden
    saved_override = app.dependency_overrides.pop(get_verified_firebase_claims, None)
    try:
        unauth = client.get(f"/api/image-datasets/{ds_id}/preview")
        assert unauth.status_code in (401, 403)
    finally:
        if saved_override is not None:
            app.dependency_overrides[get_verified_firebase_claims] = saved_override

    # 4. Batch processing & pagination on larger dataset (45 images)
    image_env["claims"].update({"uid": "img-alice-uid", "email": "alice.img@dataguard.ai", "name": "Alice Image"})
    large_entries = {
        f"batch_{i // 15}/img_{i:03d}.png": _make_textured_image_bytes("PNG", size=(64, 64), seed=200 + i)
        for i in range(45)
    }
    large_zip = _make_zip_bytes(large_entries)
    up_lg = client.post("/api/datasets/unified/upload", files={"file": ("large_batch.zip", large_zip, "application/zip")})
    assert up_lg.status_code == 201
    conf_lg = client.post(f"/api/datasets/unified/{up_lg.json()['pending_id']}/confirm", json={"confirmed_type": "image"})
    assert conf_lg.status_code == 201
    lg_id = conf_lg.json()["dataset_id"]

    p1 = client.get(f"/api/image-datasets/{lg_id}/preview?page=1&page_size=20").json()
    p3 = client.get(f"/api/image-datasets/{lg_id}/preview?page=3&page_size=20").json()
    assert p1["total_records"] == 45
    assert len(p1["records"]) == 20
    assert len(p3["records"]) == 5

    # 5. Scoring edge case: 0 readable images marks Uniqueness, Consistency & Overall as N/A
    na_eval = compute_image_quality_scores(
        total_records=3,
        readable_images=0,
        issues=[
            {"issue_category": "missing_image", "issue_type": "corrupted_image", "row_number": 1},
            {"issue_category": "missing_image", "issue_type": "corrupted_image", "row_number": 2},
            {"issue_category": "missing_image", "issue_type": "missing_image_file", "row_number": 3},
        ],
        dataset_mode="image",
    )
    assert na_eval["is_na"] is True
    assert na_eval["overall_score"] is None
    assert na_eval["uniqueness_score"] is None
    assert na_eval["consistency_score"] is None


def test_duplicate_image_agent_sha256_phash_thresholds_and_no_semantic(tmp_path: Path) -> None:
    """Verify exact SHA-256, configurable pHash thresholds, group evidence, and zero semantic classification."""
    import hashlib
    from app.agents.image.duplicate_image_agent import DuplicateImageAgent
    from app.agents.image.image_correction_agent import ImageCorrectionAgent
    from app.services.image_preprocessing import PreprocessedImageRecord, _compute_phash_from_gray

    def _save_and_record(
        rec_id: str,
        row: int,
        rel_path: str,
        raw: bytes,
        label: str | None = None,
    ) -> PreprocessedImageRecord:
        p = tmp_path / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        with Image.open(io.BytesIO(raw)) as im:
            ph = _compute_phash_from_gray(np.asarray(im.convert("L"), dtype=np.float32))
        return PreprocessedImageRecord(
            record_id=rec_id,
            row_number=row,
            filename=Path(rel_path).name,
            relative_path=rel_path,
            image_exists=True,
            is_readable=True,
            is_corrupted=False,
            sha256_hash=hashlib.sha256(raw).hexdigest(),
            phash=ph,
            label=label,
        )

    # Create base textured image, exact copy (diff filename), near copy (cropped border + JPEG recompressed),
    # and a visually distinct/unrelated image sharing similar brightness bias.
    rng = np.random.default_rng(7)
    base_arr = rng.integers(80, 180, size=(128, 128, 3), dtype=np.uint8)
    base_img = Image.fromarray(base_arr, mode="RGB")
    draw = ImageDraw.Draw(base_img)
    draw.rectangle([16, 16, 112, 112], fill=(240, 240, 240), outline=(10, 10, 10), width=4)
    buf_base = io.BytesIO()
    base_img.save(buf_base, format="PNG")
    base_bytes = buf_base.getvalue()

    # Near duplicate: slightly altered crop/contrast & JPEG recompress -> high pHash similarity (< 1.0)
    near_arr = np.asarray(base_img.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.uint8).copy()
    near_arr[:20, :20] = 30
    buf_near = io.BytesIO()
    Image.fromarray(near_arr, mode="RGB").save(buf_near, format="JPEG", quality=75)
    near_bytes = buf_near.getvalue()

    # Unrelated image with different structure
    unrelated_img = Image.new("RGB", (128, 128), color=(130, 130, 130))
    udraw = ImageDraw.Draw(unrelated_img)
    for k in range(0, 128, 16):
        udraw.line([(0, k), (128, 128 - k)], fill=(20, 40, 200), width=3)
    buf_unrel = io.BytesIO()
    unrelated_img.save(buf_unrel, format="PNG")
    unrelated_bytes = buf_unrel.getvalue()

    records = [
        _save_and_record("rec_1", 1, "a/original.png", base_bytes),
        _save_and_record("rec_2", 2, "b/renamed_copy.png", base_bytes),
        _save_and_record("rec_3", 3, "a/near_edit.jpg", near_bytes),
        _save_and_record("rec_4", 4, "c/unrelated.png", unrelated_bytes),
    ]

    # Measure actual distance between base and near_edit to validate threshold boundaries cleanly
    dist_near = (int(records[0].phash, 16) ^ int(records[2].phash, 16)).bit_count()
    sim_near = 1.0 - (dist_near / 64.0)
    assert 0.55 <= sim_near < 0.99

    agent = DuplicateImageAgent()

    # High threshold above sim_near -> only exact SHA-256 duplicate is flagged
    strict_res = agent.detect(records, config={"near_duplicate_threshold": min(0.99, round(sim_near + 0.05, 2))})
    strict_types = [i["issue_type"] for i in strict_res["issues"]]
    assert strict_types == ["exact_image_duplicate"]

    # Configurable threshold at/below sim_near -> exact + near pHash flagged, unrelated ignored, ZERO semantic issues
    loose_thresh = max(0.50, round(sim_near - 0.02, 2))
    loose_res = agent.detect(records, config={"near_duplicate_threshold": loose_thresh})
    loose_issues = loose_res["issues"]
    loose_types = [i["issue_type"] for i in loose_issues]
    assert "exact_image_duplicate" in loose_types
    assert "near_image_duplicate" in loose_types
    assert "semantic_image_duplicate" not in loose_types
    assert all(i["record_id"] != "rec_4" for i in loose_issues)

    exact_iss = next(i for i in loose_issues if i["issue_type"] == "exact_image_duplicate")
    assert exact_iss["suggested_action"] == "keep_original_delete_copy"
    assert exact_iss["details"]["image_paths"] == ["a/original.png", "b/renamed_copy.png"]
    assert exact_iss["details"]["sha256_hash"] == records[0].sha256_hash
    assert len(exact_iss["details"]["hashes"]) == 2

    near_iss = next(i for i in loose_issues if i["issue_type"] == "near_image_duplicate")
    assert near_iss["suggested_action"] == "manual_review"
    assert near_iss["details"]["requires_manual_review"] is True
    assert near_iss["details"]["auto_delete"] is False
    assert "a/near_edit.jpg" in near_iss["details"]["image_paths"]
    assert "a/original.png" in near_iss["details"]["image_paths"]
    assert near_iss["similarity_score"] >= loose_thresh
    assert len(near_iss["details"]["hashes"]) >= 2

    # Correction agent suggestions: exact -> keep_original_delete_copy, near -> manual_review
    suggs = ImageCorrectionAgent().generate_suggestions(loose_issues, records)["suggestions"]
    s_exact = next(s for s in suggs if s["issue_type"] == "exact_image_duplicate")
    s_near = next(s for s in suggs if s["issue_type"] == "near_image_duplicate")
    assert s_exact["recommended_action"] == "keep_original_delete_copy"
    assert s_exact["requires_manual_review"] is False
    assert s_near["recommended_action"] == "manual_review"
    assert s_near["requires_manual_review"] is True
    assert s_near["evidence"]["duplicate_group"]["hashes"]

    # Separate image-label conflict check
    labeled = [
        _save_and_record("lbl_1", 1, "x/img1.png", base_bytes, label="cat"),
        _save_and_record("lbl_2", 2, "x/img2.png", base_bytes, label="dog"),
    ]
    conflict_res = agent.detect(labeled)
    assert len(conflict_res["issues"]) == 1
    assert conflict_res["issues"][0]["issue_type"] == "image_label_conflict"
    assert conflict_res["issues"][0]["issue_category"] == "image_label"
    assert conflict_res["issues"][0]["details"]["requires_manual_review"] is True
