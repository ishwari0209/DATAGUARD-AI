"""Tests for Actual Image Quality & Aspect-Preserving Dimension Correction."""

from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter

from app.services.image_correction_processor import (
    adjust_image_brightness,
    denoise_noisy_image,
    enhance_image_contrast,
    parse_dimensions_spec,
    resize_preserving_aspect,
    sharpen_blurry_image,
    upscale_image_quality,
)
from app.services.image_preprocessing import _compute_quality_metrics
from tests.test_image_pipeline import _make_textured_image_bytes, _make_zip_bytes, image_env  # noqa: F401


def _make_soft_edge_image(size: tuple[int, int] = (160, 160)) -> Image.Image:
    im = Image.new("RGB", size, (40, 40, 40))
    draw = ImageDraw.Draw(im)
    draw.rectangle([30, 30, size[0] - 30, size[1] - 30], fill=(210, 210, 210))
    draw.line([0, size[1] // 2, size[0], size[1] // 2], fill=(250, 80, 80), width=4)
    return im.filter(ImageFilter.GaussianBlur(radius=3.5))


def test_dimension_correction_preserves_aspect_ratio_without_stretching():
    # Source wide 200x100 image (2:1) with distinctive inner circle/box centered
    src = Image.new("RGB", (200, 100), (20, 100, 200))
    draw = ImageDraw.Draw(src)
    draw.rectangle([50, 10, 150, 90], fill=(255, 220, 40))

    # Target 640x427 (~1.5:1): Pad strategy must scale 200x100 uniformly to 640x320 and letterbox pad vertically
    padded, pad_method = resize_preserving_aspect(src, 640, 427, strategy="pad")
    assert padded.size == (640, 427)
    assert "padding" in pad_method.lower()
    # Center row should still contain yellow box; top/bottom margin strips are padded uniformly without vertical stretch!
    arr_pad = np.asarray(padded)
    # 640x320 scaled box leaves (427-320)//2 = 53px padding top & bottom.
    # Yellow rectangle [50..150, 10..90] -> scaled x ~ [160..480], y ~ 53 + [32..288] = [85..341].
    # Pixel at (320, 60) lies inside scaled source background (blue), NOT yellow! (Stretching would pull rect edges differently)
    assert tuple(int(c) for c in arr_pad[65, 320]) == (20, 100, 200)
    assert tuple(int(c) for c in arr_pad[213, 320]) == (255, 220, 40)

    # Crop strategy must scale uniformly to cover 640x427 and center-crop horizontally without vertical distortion
    cropped, crop_method = resize_preserving_aspect(src, 640, 427, strategy="crop")
    assert cropped.size == (640, 427)
    assert "crop" in crop_method.lower()

    tw, th, strat = parse_dimensions_spec("640 × 427 (crop)", 100, 100)
    assert (tw, th, strat) == (640, 427, "crop")


def test_quality_enhancement_processors_improve_measured_defects():
    # 1. Upscale low-res preserving aspect ratio (40x20 -> aspect 2:1)
    low_res = Image.new("RGB", (40, 20), (80, 140, 200))
    up_im, up_m = upscale_image_quality(low_res, min_width=128, min_height=128)
    assert up_im.width >= 128 and up_im.height >= 80
    assert up_im.width / up_im.height == pytest.approx(2.0, abs=0.05)
    assert "lanczos" in up_m.lower()

    # 2. Sharpen blurry soft edges -> blur_score increases
    blurry_im = _make_soft_edge_image((160, 160))
    q_before, _ = _compute_quality_metrics(blurry_im)
    sharp_im, sharp_m = sharpen_blurry_image(blurry_im, blur_score=q_before["blur_score"], blur_threshold=80.0)
    q_after, _ = _compute_quality_metrics(sharp_im)
    assert q_after["blur_score"] > q_before["blur_score"]
    assert "unsharp" in sharp_m.lower()

    # 3. Denoise noisy image -> noise_level drops measurably
    rng = np.random.default_rng(7)
    clean_base = np.full((128, 128, 3), 120, dtype=np.int16)
    clean_base[30:98, 30:98] = 200
    noise = rng.normal(0, 35, size=(128, 128, 3))
    noisy_arr = np.clip(clean_base + noise, 0, 255).astype(np.uint8)
    noisy_im = Image.fromarray(noisy_arr, mode="RGB")
    qn_before, _ = _compute_quality_metrics(noisy_im)
    den_im, den_m = denoise_noisy_image(noisy_im, noise_level=qn_before["noise_level"])
    qn_after, _ = _compute_quality_metrics(den_im)
    assert qn_after["noise_level"] < qn_before["noise_level"]
    assert "denois" in den_m.lower()

    # 4. Underexposed brightness lift & overexposed highlight balance
    dark_arr = np.full((96, 96, 3), 18, dtype=np.uint8)
    dark_arr[20:76, 20:76] = 28
    dark_im = Image.fromarray(dark_arr, mode="RGB")
    qb_before, _ = _compute_quality_metrics(dark_im)
    bright_im, _ = adjust_image_brightness(dark_im, mean_brightness=qb_before["mean_brightness"], mode="brighten")
    qb_after, _ = _compute_quality_metrics(bright_im)
    assert qb_after["mean_brightness"] > 80.0
    assert qb_after["mean_brightness"] > qb_before["mean_brightness"] + 40.0

    over_arr = np.full((96, 96, 3), 235, dtype=np.uint8)
    over_arr[20:76, 20:76] = 220
    over_im = Image.fromarray(over_arr, mode="RGB")
    qo_before, _ = _compute_quality_metrics(over_im)
    bal_im, _ = adjust_image_brightness(over_im, mean_brightness=qo_before["mean_brightness"], mode="darken")
    qo_after, _ = _compute_quality_metrics(bal_im)
    assert qo_after["mean_brightness"] < qo_before["mean_brightness"]

    # 5. Low-contrast image enhancement -> contrast_std & dynamic_range expand
    washed_arr = np.full((96, 96, 3), 120, dtype=np.uint8)
    washed_arr[20:76, 20:76] = 136
    washed_im = Image.fromarray(washed_arr, mode="RGB")
    qc_before, _ = _compute_quality_metrics(washed_im)
    con_im, _ = enhance_image_contrast(washed_im, contrast_std=qc_before["contrast_std"])
    qc_after, _ = _compute_quality_metrics(con_im)
    assert qc_after["contrast_std"] > qc_before["contrast_std"]
    assert qc_after["dynamic_range"] > qc_before["dynamic_range"]


def test_end_to_end_image_dimension_and_quality_corrections_workflow(image_env: dict) -> None:  # noqa: F811
    client: TestClient = image_env["client"]

    # 3 standard 160x120 images so 160x120 is detected as dataset standard (>60%)
    std1 = _make_textured_image_bytes("PNG", size=(160, 120), seed=1)
    std2 = _make_textured_image_bytes("PNG", size=(160, 120), seed=2)
    std3 = _make_textured_image_bytes("PNG", size=(160, 120), seed=3)

    # Off-dimension 240x80 image (different dims + aspect ratio)
    off_dim = _make_textured_image_bytes("PNG", size=(240, 80), seed=4)

    # Soft blurry image at standard 160x120
    blurry_buf = io.BytesIO()
    _make_soft_edge_image((160, 120)).save(blurry_buf, format="PNG")
    blurry_bytes = blurry_buf.getvalue()

    # Low-contrast washed image (160x120, pixel values [115..135])
    lc_arr = np.full((120, 160, 3), 115, dtype=np.uint8)
    lc_arr[30:90, 40:120] = 135
    lc_buf = io.BytesIO()
    Image.fromarray(lc_arr, mode="RGB").save(lc_buf, format="PNG")
    low_contrast_bytes = lc_buf.getvalue()

    # Underexposed dark image (160x120)
    dark_bytes = _make_textured_image_bytes("PNG", size=(160, 120), seed=5, brightness_bias=16, blurry=False)
    # Keep mean brightness strictly <= 30
    dk = np.full((120, 160, 3), 14, dtype=np.uint8)
    dk[20:100, 20:140] = 35
    dk_buf = io.BytesIO()
    Image.fromarray(dk, mode="RGB").save(dk_buf, format="PNG")
    dark_bytes = dk_buf.getvalue()

    bundle = _make_zip_bytes(
        {
            "01_std.png": std1,
            "02_std.png": std2,
            "03_std.png": std3,
            "04_off_dim.png": off_dim,
            "05_blurry.png": blurry_bytes,
            "06_low_contrast.png": low_contrast_bytes,
            "07_dark.png": dark_bytes,
        }
    )

    up = client.post("/api/datasets/unified/upload", files={"file": ("quality_fix.zip", bundle, "application/zip")})
    assert up.status_code == 201, up.text
    pid = up.json()["pending_id"]
    conf = client.post(f"/api/datasets/unified/{pid}/confirm", json={"confirmed_type": "image"})
    assert conf.status_code == 201
    ds_id = conf.json()["dataset_id"]

    bundle_raw_zip = image_env["dirs"]["image_datasets"] / next(image_env["dirs"]["image_datasets"].iterdir()).name / "raw" / "quality_fix.zip"
    assert bundle_raw_zip.read_bytes() == bundle

    run_resp = client.post(f"/api/image-datasets/{ds_id}/analyze", json={})
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/image-analysis/{run_id}/results?page_size=100").json()
    suggs = results["suggestions"]

    dim_sugg = next(s for s in suggs if s["issue_type"] == "inconsistent_dimensions" and "04_off_dim.png" in (s["image_path"] or ""))
    blur_sugg = next(s for s in suggs if s["issue_type"] == "blurry_image" and "05_blurry.png" in (s["image_path"] or ""))
    lc_sugg = next(s for s in suggs if s["issue_type"] == "low_contrast_image" and "06_low_contrast.png" in (s["image_path"] or ""))
    dark_sugg = next(s for s in suggs if s["issue_type"] == "underexposed_image" and "07_dark.png" in (s["image_path"] or ""))

    assert dim_sugg["recommended_action"] == "normalize_dimensions"
    assert dim_sugg["suggested_value"] == "160x120"
    assert blur_sugg["recommended_action"] == "sharpen_image"
    assert blur_sugg["requires_manual_review"] is True
    assert lc_sugg["recommended_action"] == "enhance_contrast"
    assert dark_sugg["recommended_action"] == "adjust_brightness"

    # Approve each suggestion
    for s in (dim_sugg, blur_sugg, lc_sugg, dark_sugg):
        dec = client.post(f"/api/image-suggestions/{s['id']}/decision", json={"decision": "approved"})
        assert dec.status_code == 200, dec.text
        assert dec.json()["suggestion"]["status"] == "approved"

    # Apply corrections -> real image processing executed & persisted in cleaned dir + ZIP
    apply_resp = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert apply_resp.status_code == 200, apply_resp.text
    apply_data = apply_resp.json()
    assert apply_data["applied_count"] == 4

    applied_by_id = {s["id"]: s for s in apply_data["suggestions"]}
    for s_id in (dim_sugg["id"], blur_sugg["id"], lc_sugg["id"], dark_sugg["id"]):
        ap = applied_by_id[s_id]
        assert ap["status"] == "applied"
        proc = ap["evidence"]["processing_result"]
        assert proc["processing_status"] == "applied"
        assert proc["correction_method"]
        assert proc["cleaned_image_url"]
        assert proc["original_image_url"]

    assert applied_by_id[dim_sugg["id"]]["evidence"]["processing_result"]["before_dimensions"] == "240x80"
    assert applied_by_id[dim_sugg["id"]]["evidence"]["processing_result"]["after_dimensions"] == "160x120"

    # Cleaned output directory exists on disk & Before/After endpoint serves actual resized 160x120 image!
    cleaned_dir_name = apply_data["quality_evaluation"]["after"]["cleaned_dir_name"]
    cleaned_dir = image_env["dirs"]["cleaned"] / cleaned_dir_name
    assert (cleaned_dir / "04_off_dim.png").is_file()
    with Image.open(cleaned_dir / "04_off_dim.png") as cleaned_im:
        assert cleaned_im.size == (160, 120)

    cleaned_img_resp = client.get(applied_by_id[dim_sugg["id"]]["evidence"]["processing_result"]["cleaned_image_url"])
    assert cleaned_img_resp.status_code == 200
    with Image.open(io.BytesIO(cleaned_img_resp.content)) as served_im:
        assert served_im.size == (160, 120)

    # Original uploaded image remains 240x80 untouched
    orig_img_resp = client.get(applied_by_id[dim_sugg["id"]]["evidence"]["processing_result"]["original_image_url"])
    assert orig_img_resp.status_code == 200
    with Image.open(io.BytesIO(orig_img_resp.content)) as orig_served:
        assert orig_served.size == (240, 80)
    assert bundle_raw_zip.read_bytes() == bundle

    # Cleaned ZIP contains processed images + updated manifest metadata
    dl = client.get(f"/api/image-analysis/{run_id}/cleaned/download")
    assert dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(dl.content)) as zf:
        manifest = json.loads(zf.read("cleaned_manifest.json").decode("utf-8"))
        assert manifest["processed_count"] == 4
        rec04 = next(r for r in manifest["records"] if r["relative_path"] == "04_off_dim.png")
        assert rec04["dimensions"] == "160x120"
        with Image.open(io.BytesIO(zf.read("04_off_dim.png"))) as zip_im:
            assert zip_im.size == (160, 120)


def test_processing_failure_prevents_applied_status_and_reports_error(image_env: dict) -> None:  # noqa: F811
    client: TestClient = image_env["client"]
    std1 = _make_textured_image_bytes("PNG", size=(120, 120), seed=10)
    std2 = _make_textured_image_bytes("PNG", size=(120, 120), seed=11)
    std3 = _make_textured_image_bytes("PNG", size=(120, 120), seed=12)
    off = _make_textured_image_bytes("PNG", size=(80, 60), seed=13)
    bundle = _make_zip_bytes({"a.png": std1, "b.png": std2, "c.png": std3, "d.png": off})

    up = client.post("/api/datasets/unified/upload", files={"file": ("fail_test.zip", bundle, "application/zip")})
    conf = client.post(f"/api/datasets/unified/{up.json()['pending_id']}/confirm", json={"confirmed_type": "image"})
    ds_id = conf.json()["dataset_id"]
    run_id = client.post(f"/api/image-datasets/{ds_id}/analyze", json={}).json()["id"]

    results = client.get(f"/api/image-analysis/{run_id}/results?page_size=50").json()
    dim_sugg = next(s for s in results["suggestions"] if s["issue_type"] == "inconsistent_dimensions")
    assert client.post(f"/api/image-suggestions/{dim_sugg['id']}/decision", json={"decision": "approved"}).status_code == 200

    # Delete extracted working file (not raw) right before Apply to simulate disk failure
    ds_bundle = next(image_env["dirs"]["image_datasets"].iterdir())
    (ds_bundle / "extracted" / "d.png").unlink()

    fail_resp = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert fail_resp.status_code == 422
    assert "missing" in fail_resp.json()["detail"].lower()

    after_fail = client.get(f"/api/image-analysis/{run_id}/results?page_size=50").json()
    sugg_after = next(s for s in after_fail["suggestions"] if s["id"] == dim_sugg["id"])
    assert sugg_after["status"] == "approved"
    assert sugg_after["evidence"]["processing_result"]["processing_status"] == "failed"
    assert sugg_after["evidence"]["processing_result"]["processing_error"]


def test_url_dataset_quality_issues_recommend_enhancement_not_replace_url(
    image_env: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    URL-backed image datasets that were fetched into url_cache must recommend real
    image enhancement (`sharpen_image`, `upscale_image`, `denoise_image`, `adjust_brightness`,
    `enhance_contrast`) rather than `replace_url`, keeping Replace URL optional.
    """
    import csv
    import httpx

    client: TestClient = image_env["client"]

    blur_buf = io.BytesIO()
    _make_soft_edge_image((160, 120)).save(blur_buf, format="PNG")
    blur_bytes = blur_buf.getvalue()

    lowres_buf = io.BytesIO()
    Image.new("RGB", (40, 40), (90, 140, 200)).save(lowres_buf, format="PNG")
    lowres_bytes = lowres_buf.getvalue()

    rng = np.random.default_rng(21)
    noisy_arr = np.clip(
        np.full((120, 160, 3), 120, dtype=np.int16) + rng.normal(0, 36, size=(120, 160, 3)),
        0,
        255,
    ).astype(np.uint8)
    noisy_buf = io.BytesIO()
    Image.fromarray(noisy_arr, mode="RGB").save(noisy_buf, format="PNG")
    noisy_bytes = noisy_buf.getvalue()

    dark_arr = np.full((120, 160, 3), 14, dtype=np.uint8)
    dark_arr[20:100, 20:140] = 34
    dark_buf = io.BytesIO()
    Image.fromarray(dark_arr, mode="RGB").save(dark_buf, format="PNG")
    dark_bytes = dark_buf.getvalue()

    lc_arr = np.full((120, 160, 3), 115, dtype=np.uint8)
    lc_arr[25:95, 30:130] = 135
    lc_buf = io.BytesIO()
    Image.fromarray(lc_arr, mode="RGB").save(lc_buf, format="PNG")
    lc_bytes = lc_buf.getvalue()

    payloads = {
        "https://cdn.example.com/blur.png": blur_bytes,
        "https://cdn.example.com/lowres.png": lowres_bytes,
        "https://cdn.example.com/noisy.png": noisy_bytes,
        "https://cdn.example.com/dark.png": dark_bytes,
        "https://cdn.example.com/lowcontrast.png": lc_bytes,
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        body = payloads.get(str(request.url))
        if body is None:
            return httpx.Response(404, content=b"Not Found")
        return httpx.Response(200, content=body, headers={"Content-Type": "image/png"})

    mock_transport = httpx.MockTransport(_handler)
    monkeypatch.setattr(
        "app.services.image_url_service._resolve_host_ips",
        lambda h, p: ["93.184.216.34"],
    )
    orig_client_cls = httpx.Client
    monkeypatch.setattr(
        "app.services.image_url_service.httpx.Client",
        lambda *args, **kwargs: orig_client_cls(*args, **{**kwargs, "transport": mock_transport}),
    )

    csv_buf = io.StringIO(newline="")
    writer = csv.writer(csv_buf)
    writer.writerow(["id", "image_url", "caption"])
    writer.writerow(["u1", "https://cdn.example.com/blur.png", "Soft blurry photo"])
    writer.writerow(["u2", "https://cdn.example.com/lowres.png", "Small low resolution photo"])
    writer.writerow(["u3", "https://cdn.example.com/noisy.png", "Grainy noisy photo"])
    writer.writerow(["u4", "https://cdn.example.com/dark.png", "Underexposed dark photo"])
    writer.writerow(["u5", "https://cdn.example.com/lowcontrast.png", "Low contrast washed photo"])
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    up = client.post("/api/datasets/unified/upload", files={"file": ("url_quality.csv", csv_bytes, "text/csv")})
    assert up.status_code == 201, up.text
    conf = client.post(
        f"/api/datasets/unified/{up.json()['pending_id']}/confirm",
        json={"confirmed_type": "multimodal", "selected_image_column": "image_url"},
    )
    assert conf.status_code == 201, conf.text
    ds_id = conf.json()["dataset_id"]

    run_resp = client.post(f"/api/image-datasets/{ds_id}/analyze", json={})
    assert run_resp.status_code == 202
    run_id = run_resp.json()["id"]

    results = client.get(f"/api/image-analysis/{run_id}/results?page_size=100").json()
    suggs_by_pair = {(s["record_id"], s["issue_type"]): s for s in results["suggestions"]}

    blur_s = suggs_by_pair[("u1", "blurry_image")]
    lowres_s = suggs_by_pair[("u2", "low_resolution_image")]
    noisy_s = suggs_by_pair[("u3", "noisy_image")]
    dark_s = suggs_by_pair[("u4", "underexposed_image")]
    lc_s = suggs_by_pair[("u5", "low_contrast_image")]

    # Primary recommended actions MUST be image enhancement (NOT replace_url)
    assert blur_s["recommended_action"] == "sharpen_image"
    assert lowres_s["recommended_action"] == "upscale_image"
    assert noisy_s["recommended_action"] == "denoise_image"
    assert dark_s["recommended_action"] == "adjust_brightness"
    assert lc_s["recommended_action"] == "enhance_contrast"

    # Optional Replace URL remains available as secondary alternative
    blur_action_keys = [a["key"] for a in blur_s["evidence"]["available_actions"]]
    assert blur_action_keys[0] == "sharpen_image"
    assert "replace_url" in blur_action_keys
    assert len(blur_s["evidence"]["available_methods"]) >= 2

    # User chooses a specific sharpening method & approves all 5 enhancements
    dec_blur = client.post(
        f"/api/image-suggestions/{blur_s['id']}/decision",
        json={
            "decision": "approved",
            "selected_action": "sharpen_image",
            "edited_value": "Edge Detail Enhancement",
        },
    )
    assert dec_blur.status_code == 200
    for s in (lowres_s, noisy_s, dark_s, lc_s):
        assert client.post(f"/api/image-suggestions/{s['id']}/decision", json={"decision": "approved"}).status_code == 200

    apply_res = client.post(f"/api/image-analysis/{run_id}/apply-corrections")
    assert apply_res.status_code == 200, apply_res.text
    by_id = {s["id"]: s for s in apply_res.json()["suggestions"]}

    blur_proc = by_id[blur_s["id"]]["evidence"]["processing_result"]
    assert blur_proc["processing_status"] == "applied"
    assert "edge-detail" in blur_proc["correction_method"].lower()
    assert blur_proc["after_metrics"]["blur_score"] > blur_proc["before_metrics"]["blur_score"]

    lowres_proc = by_id[lowres_s["id"]]["evidence"]["processing_result"]
    assert lowres_proc["before_dimensions"] == "40x40"
    assert lowres_proc["after_dimensions"] != "40x40"

    noisy_proc = by_id[noisy_s["id"]]["evidence"]["processing_result"]
    assert noisy_proc["after_metrics"]["noise_level"] < noisy_proc["before_metrics"]["noise_level"]

    # Both original and enhanced cached URL images can be fetched cleanly
    assert client.get(blur_proc["original_image_url"]).status_code == 200
    assert client.get(blur_proc["cleaned_image_url"]).status_code == 200
