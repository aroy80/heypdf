"""Photo compression to an exact target file size (runs in the platform sandbox).

Decodes any image supported by ``app.pdf.util.load_image`` (JPG, PNG, WebP, AVIF, HEIC, TIFF, PSD,
SVG, camera RAW), normalises orientation and colour mode, and uses a binary search over encoder
quality — plus optional aspect-preserving downscaling — to keep each output at or below
``target_kb`` KB while preserving the highest visual quality possible.
"""
from __future__ import annotations

import io
import math
from pathlib import Path

from PIL import Image

from app.pdf import options as O
from app.pdf.errors import PdfError
from app.pdf.util import Result, Src, load_image, out_name

MAX_PHOTOS = 50
MAX_PIXELS = 50_000_000
MAX_QUALITY = 95
FLOOR_QUALITY = 5
MIN_DIM = 16
MAX_RESIZE_STEPS = 8
MIME_BY_FORMAT = {"jpg": "image/jpeg", "webp": "image/webp"}


def _prepare_image(img: Image.Image, fmt: str) -> Image.Image:
    """Convert ``img`` into a mode compatible with ``fmt`` (flattening alpha onto white for JPEG)."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if fmt == "jpg":
        if has_alpha:
            rgba = img.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            return flat
        if img.mode == "L":
            return img
        return img.convert("RGB")
    if has_alpha:
        return img.convert("RGBA")
    if img.mode in ("L", "RGB"):
        return img
    return img.convert("RGB")


def _fit_box(img: Image.Image, max_width: int | None, max_height: int | None) -> Image.Image:
    """Shrink ``img`` proportionally to fit inside ``max_width`` × ``max_height`` if larger."""
    w, h = img.size
    scale = 1.0
    if max_width is not None and w > max_width:
        scale = min(scale, max_width / w)
    if max_height is not None and h > max_height:
        scale = min(scale, max_height / h)
    if scale >= 1.0:
        return img
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def _encode(img: Image.Image, fmt: str, quality: int, *, icc_profile: bytes | None = None) -> bytes:
    """Encode ``img`` as progressive optimised JPEG or WebP."""
    buf = io.BytesIO()
    extra: dict = {}
    if icc_profile:
        extra["icc_profile"] = icc_profile
    if fmt == "jpg":
        img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True, **extra)
    else:
        img.save(buf, format="WEBP", quality=quality, method=4, **extra)
    return buf.getvalue()


def _search_quality(img: Image.Image, fmt: str, target_bytes: int, lo: int, hi: int, *,
                    icc_profile: bytes | None = None) -> tuple[bytes, int] | None:
    """Highest quality in ``[lo, hi]`` whose encoded size is ``<= target_bytes``; None if ``lo`` exceeds it."""
    high_data = _encode(img, fmt, hi, icc_profile=icc_profile)
    if len(high_data) <= target_bytes:
        return high_data, hi
    low_data = _encode(img, fmt, lo, icc_profile=icc_profile)
    if len(low_data) > target_bytes:
        return None
    best_data, best_q = low_data, lo
    left, right = lo + 1, hi - 1
    while left <= right:
        mid = (left + right) // 2
        cand = _encode(img, fmt, mid, icc_profile=icc_profile)
        if len(cand) <= target_bytes:
            best_data, best_q = cand, mid
            left = mid + 1
        else:
            right = mid - 1
    return best_data, best_q


def _compress_one(img: Image.Image, opts: O.CompressPhotoOptions, *,
                  icc_profile: bytes | None = None) -> tuple[bytes, int, tuple[int, int], bool]:
    """Compress a single prepared PIL image to ``opts.target_kb`` KB.

    Returns ``(encoded_bytes, quality_used, (width, height), target_reached)``.
    """
    target_bytes = opts.target_kb * 1024
    fmt = opts.format
    min_q = opts.min_quality
    work = _fit_box(img, opts.max_width, opts.max_height)

    # 1. Try quality search at the current dimensions first (no resizing unless required).
    hit = _search_quality(work, fmt, target_bytes, min_q, MAX_QUALITY, icc_profile=icc_profile)
    if hit is not None:
        return hit[0], hit[1], work.size, True

    # If resizing is disallowed, try down to FLOOR_QUALITY only if min_q > FLOOR_QUALITY?
    # Respect min_quality strictly when allow_resize is False so the user gets predictable quality.
    if not opts.allow_resize:
        fallback = _encode(work, fmt, min_q, icc_profile=icc_profile)
        return fallback, min_q, work.size, len(fallback) <= target_bytes

    # 2. Iteratively scale down dimensions until min_quality fits within target_bytes.
    cur = work
    best_data = _encode(cur, fmt, min_q, icc_profile=icc_profile)
    for _ in range(MAX_RESIZE_STEPS):
        w, h = cur.size
        if min(w, h) <= MIN_DIM:
            break
        ratio = math.sqrt(target_bytes / max(len(best_data), 1))
        factor = max(0.25, min(0.90, ratio * 0.94))
        nw = max(MIN_DIM, int(round(w * factor)))
        nh = max(MIN_DIM, int(round(h * factor)))
        if (nw, nh) == (w, h):
            nw = max(MIN_DIM, w - 1)
            nh = max(MIN_DIM, h - 1)
        cur = work.resize((nw, nh), Image.Resampling.LANCZOS)
        hit = _search_quality(cur, fmt, target_bytes, min_q, MAX_QUALITY, icc_profile=icc_profile)
        if hit is not None:
            return hit[0], hit[1], cur.size, True
        best_data = _encode(cur, fmt, min_q, icc_profile=icc_profile)

    # 3. Last resort at minimum dimensions: allow quality down to FLOOR_QUALITY.
    if min_q > FLOOR_QUALITY:
        hit = _search_quality(cur, fmt, target_bytes, FLOOR_QUALITY, min_q, icc_profile=icc_profile)
        if hit is not None:
            return hit[0], hit[1], cur.size, True
        best_data = _encode(cur, fmt, FLOOR_QUALITY, icc_profile=icc_profile)
        return best_data, FLOOR_QUALITY, cur.size, len(best_data) <= target_bytes

    return best_data, min_q, cur.size, len(best_data) <= target_bytes


def _fmt_kb(n_bytes: int) -> str:
    return f"{n_bytes / 1024:.1f} KB"


def compress_photo(srcs: list[Src], opts: O.CompressPhotoOptions, out_dir: str) -> Result:
    """Compress one or more images to ``opts.target_kb`` KB (or smaller)."""
    res = Result()
    imgs = [s for s in srcs if s.kind == "image"]
    if not imgs:
        raise PdfError(422, "Choose at least one image")
    if len(imgs) > MAX_PHOTOS:
        raise PdfError(413, f"At most {MAX_PHOTOS} photos can be compressed at once")

    ext = opts.format
    mime = MIME_BY_FORMAT[ext]
    files_meta: list[dict] = []
    notes: list[str] = []
    total_before = 0
    total_after = 0

    for i, src in enumerate(imgs):
        try:
            raw = Path(src.path).read_bytes()
        except OSError:
            raise PdfError(404, f"“{src.name}” is no longer available") from None
        try:
            decoded = load_image(raw, max_pixels=MAX_PIXELS, name=src.name)
        except PdfError as exc:
            raise PdfError(exc.status, f"“{src.name}”: {exc.detail}") from None

        icc = None if opts.strip_metadata else decoded.info.get("icc_profile")
        orig_w, orig_h = decoded.size
        prepared = _prepare_image(decoded, ext)
        encoded, quality, (out_w, out_h), reached = _compress_one(prepared, opts, icc_profile=icc)

        out_path = Path(out_dir) / f"photo-{i:04d}.{ext}"
        out_path.write_bytes(encoded)
        res.add(out_path, out_name(src.name, "compressed", ext), mime)

        before = len(raw)
        after = len(encoded)
        total_before += before
        total_after += after
        resized = (out_w, out_h) != (orig_w, orig_h)
        saved_pct = round(max(0.0, 100.0 * (1 - after / before)), 1) if before else 0.0

        files_meta.append({
            "name": src.name,
            "bytes_before": before,
            "bytes_after": after,
            "saved_percent": saved_pct,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "width": out_w,
            "height": out_h,
            "quality": quality,
            "resized": resized,
            "target_reached": reached,
        })

        dim_note = f"{orig_w}×{orig_h} → {out_w}×{out_h}" if resized else f"{out_w}×{out_h}"
        notes.append(f"{src.name}: {dim_note}, quality {quality}, {_fmt_kb(after)} (target {opts.target_kb} KB)")

        if not reached:
            if not opts.allow_resize:
                res.warn(f"“{src.name}” could not reach {opts.target_kb} KB without resizing "
                         f"(smallest at quality {quality} was {_fmt_kb(after)}). Enable “Resize if needed” "
                         "or lower the minimum quality.")
            else:
                res.warn(f"“{src.name}” could not be compressed below {_fmt_kb(after)} "
                         f"(target was {opts.target_kb} KB)")

    total_saved = round(max(0.0, 100.0 * (1 - total_after / total_before)), 1) if total_before else 0.0
    res.data.update(
        target_kb=opts.target_kb,
        format=ext,
        bytes_before=total_before,
        bytes_after=total_after,
        saved_percent=total_saved,
        files=files_meta,
        notes=notes,
    )
    return res
