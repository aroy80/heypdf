"""Tests for ``pdf.compress_photo`` (exact target file size photo compression)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.core import registry
from app.core.errors import ToolError
from app.pdf.errors import PdfError
from tests.fixtures.pdf.factory import pdfs, run_tool  # noqa: F401  (session fixture)


def _noisy_photo(tmp_path, name: str = "photo.png", size: tuple[int, int] = (900, 700), seed: int = 42):
    """High-entropy synthetic photo that does not collapse trivially under JPEG/WebP."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    path = tmp_path / name
    Image.fromarray(arr).save(path, "PNG")
    return path


def test_compress_photo_hits_exact_target_kb_jpeg_and_webp(tmp_path):
    src = _noisy_photo(tmp_path, "portrait.png", size=(800, 600))
    for fmt, target_kb, expected_mime in (("jpg", 40, "image/jpeg"), ("webp", 35, "image/webp")):
        ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")],
                       {"target_kb": target_kb, "format": fmt})
        assert len(ctx.outputs) == 1
        out_path, out_name, out_mime = ctx.outputs[0]
        assert out_name == f"portrait_compressed.{fmt}"
        assert out_mime == expected_mime
        assert out_path.stat().st_size <= target_kb * 1024
        meta = ctx.data["files"][0]
        assert meta["target_reached"] is True
        assert meta["bytes_after"] == out_path.stat().st_size
        assert ctx.data["notes"]


def test_compress_photo_keeps_high_quality_when_already_under_target(tmp_path):
    src = tmp_path / "flat.png"
    Image.new("RGB", (400, 300), (40, 120, 200)).save(src, "PNG")
    ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")], {"target_kb": 100, "format": "jpg"})
    meta = ctx.data["files"][0]
    assert meta["target_reached"] is True
    assert meta["quality"] == 95
    assert meta["resized"] is False
    assert (meta["width"], meta["height"]) == (400, 300)


def test_compress_photo_auto_resizes_when_quality_alone_is_not_enough(tmp_path):
    src = _noisy_photo(tmp_path, "huge.png", size=(1200, 900), seed=99)
    ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")],
                   {"target_kb": 20, "format": "jpg", "allow_resize": True, "min_quality": 40})
    out_path = ctx.outputs[0][0]
    meta = ctx.data["files"][0]
    assert out_path.stat().st_size <= 20 * 1024
    assert meta["target_reached"] is True
    assert meta["resized"] is True
    assert meta["width"] < 1200 and meta["height"] < 900


def test_compress_photo_warns_when_allow_resize_is_false_and_target_missed(tmp_path):
    src = _noisy_photo(tmp_path, "strict.png", size=(1200, 900), seed=11)
    ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")],
                   {"target_kb": 10, "format": "jpg", "allow_resize": False, "min_quality": 70})
    meta = ctx.data["files"][0]
    assert meta["resized"] is False
    assert (meta["width"], meta["height"]) == (1200, 900)
    assert meta["target_reached"] is False
    assert any("without resizing" in w for w in ctx.warnings)


def test_compress_photo_flattens_alpha_for_jpeg_and_keeps_alpha_for_webp(tmp_path):
    src = tmp_path / "alpha.png"
    img = Image.new("RGBA", (200, 150), (0, 0, 0, 0))
    for x in range(50, 150):
        for y in range(30, 120):
            img.putpixel((x, y), (200, 30, 30, 255))
    img.save(src, "PNG")

    jpg_ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")], {"target_kb": 50, "format": "jpg"})
    with Image.open(jpg_ctx.outputs[0][0]) as im:
        assert im.mode == "RGB"
        assert im.getpixel((5, 5))[0] > 240  # transparent corner flattened onto white

    webp_ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")], {"target_kb": 50, "format": "webp"})
    with Image.open(webp_ctx.outputs[0][0]) as im:
        assert im.mode == "RGBA"


def test_compress_photo_respects_max_width_and_max_height(tmp_path):
    src = _noisy_photo(tmp_path, "wide.png", size=(1000, 500))
    ctx = run_tool("pdf.compress_photo", tmp_path, [(src, "image")],
                   {"target_kb": 200, "format": "jpg", "max_width": 400, "max_height": 400})
    with Image.open(ctx.outputs[0][0]) as im:
        assert im.size == (400, 200)


def test_compress_photo_batch_multiple_images(tmp_path):
    a = _noisy_photo(tmp_path, "one.png", size=(500, 400), seed=1)
    b = _noisy_photo(tmp_path, "two.png", size=(500, 400), seed=2)
    ctx = run_tool("pdf.compress_photo", tmp_path, [(a, "image"), (b, "image")],
                   {"target_kb": 30, "format": "jpg"})
    assert len(ctx.outputs) == 2
    assert [n for _, n, _ in ctx.outputs] == ["one_compressed.jpg", "two_compressed.jpg"]
    assert all(p.stat().st_size <= 30 * 1024 for p, _, _ in ctx.outputs)


def test_compress_photo_rejects_non_images_and_bad_options(pdfs, tmp_path):
    with pytest.raises(PdfError):
        run_tool("pdf.compress_photo", tmp_path, [(pdfs.not_pdf, "image")], {"target_kb": 50})
    tool = registry.get("pdf.compress_photo")
    with pytest.raises(ToolError):
        registry.parse_options(tool, {"target_kb": 1})  # below minimum 5 KB
    with pytest.raises(ToolError):
        registry.parse_options(tool, {"unknown_field": True})
