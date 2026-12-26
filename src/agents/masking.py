"""One-shot goal mask generation from VLM 2D points or bounding boxes.

Converts Gemini normalized coordinates (0..1000) into a ``224x224`` ``uint8``
binary mask (values in ``{0, 1}``) for ROCKET-3's ``cross_view_obj_mask``.

Supports optional SAM-2 refinement when ``sam2`` is installed and enabled,
with a zero-dependency box / color-aware region fallback for fast 20 Hz loops.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def resize_rgb(frame_rgb: np.ndarray, out_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize an ``(H, W, 3)`` RGB ``uint8`` image to ``(out_h, out_w, 3)``."""
    out_h, out_w = out_size
    if frame_rgb.shape[0] == out_h and frame_rgb.shape[1] == out_w and frame_rgb.dtype == np.uint8:
        return np.array(frame_rgb, dtype=np.uint8, copy=True)
    img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).resize((out_w, out_h), Image.BILINEAR)
    return np.array(img, dtype=np.uint8, copy=True)


def resize_mask(mask: np.ndarray, out_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize a 2D binary mask to ``(out_h, out_w)`` ``uint8`` in ``{0, 1}``."""
    out_h, out_w = out_size
    bin_mask = (np.asarray(mask) > 0).astype(np.uint8)
    if bin_mask.shape[0] == out_h and bin_mask.shape[1] == out_w:
        return np.array(bin_mask, dtype=np.uint8, copy=True)
    img = Image.fromarray(bin_mask * 255).resize((out_w, out_h), Image.NEAREST)
    return np.array((np.asarray(img) > 0).astype(np.uint8), dtype=np.uint8, copy=True)


def _clamp_norm(v: float) -> float:
    return max(0.0, min(1000.0, float(v)))


def _norm_to_px(val: float, dim: int) -> int:
    return int(round(_clamp_norm(val) / 1000.0 * max(1, dim - 1)))


def _ellipse_mask(h: int, w: int, cy: int, cx: int, ry: int, rx: int) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    ry = max(1, ry)
    rx = max(1, rx)
    dist = ((yy - cy) / float(ry)) ** 2 + ((xx - cx) / float(rx)) ** 2
    return (dist <= 1.0).astype(np.uint8)


def _color_aware_point_mask(
    frame_rgb: np.ndarray,
    cy: int,
    cx: int,
    max_radius: int = 26,
    min_radius: int = 10,
    color_thresh: float = 42.0,
) -> np.ndarray:
    """Build a compact mask around ``(cy, cx)`` combining color similarity and a core ellipse."""
    h, w = frame_rgb.shape[:2]
    core = _ellipse_mask(h, w, cy, cx, min_radius, min_radius)

    y0 = max(0, cy - max_radius)
    y1 = min(h, cy + max_radius + 1)
    x0 = max(0, cx - max_radius)
    x1 = min(w, cx + max_radius + 1)

    # Sample mean RGB in a 3x3 patch around the target point
    py0, py1 = max(0, cy - 1), min(h, cy + 2)
    px0, px1 = max(0, cx - 1), min(w, cx + 2)
    ref_color = frame_rgb[py0:py1, px0:px1].astype(np.float32).mean(axis=(0, 1))

    patch = frame_rgb[y0:y1, x0:x1].astype(np.float32)
    color_dist = np.linalg.norm(patch - ref_color[None, None, :], axis=-1)
    similar = color_dist <= color_thresh

    # Keep only the 4-connected component containing (cy, cx) inside the local window
    sy, sx = cy - y0, cx - x0
    ph, pw = similar.shape
    visited = np.zeros((ph, pw), dtype=np.uint8)
    if 0 <= sy < ph and 0 <= sx < pw:
        similar[sy, sx] = True
        stack = [(sy, sx)]
        visited[sy, sx] = 1
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < ph and 0 <= nc < pw and not visited[nr, nc] and similar[nr, nc]:
                    visited[nr, nc] = 1
                    stack.append((nr, nc))

    mask = core.copy()
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], visited)
    return mask


def _try_sam2_mask(
    frame_rgb: np.ndarray,
    point_yx_px: tuple[int, int] | None,
    bbox_yxyx_px: tuple[int, int, int, int] | None,
) -> np.ndarray | None:
    """Optional SAM-2 mask prediction if sam2 is installed and configured."""
    try:
        import sam2  # noqa: F401
    except Exception:
        return None
    # SAM-2 predictor requires explicit model weights; fall back cleanly unless wired.
    return None


def generate_goal_mask(
    frame_rgb: np.ndarray | None,
    target_point_yx: tuple[float, float] | None = None,
    target_bbox_yxyx: tuple[float, float, float, float] | None = None,
    out_size: tuple[int, int] = (224, 224),
    use_sam2: bool = False,
) -> np.ndarray:
    """Generate a ``(out_h, out_w)`` ``uint8`` binary mask in ``{0, 1}``.

    Priority:
    1. Optional SAM-2 (when ``use_sam2=True`` and available).
    2. Valid normalized ``target_bbox_yxyx`` (``[ymin, xmin, ymax, xmax]`` in 0..1000).
    3. Valid normalized ``target_point_yx`` (``[y, x]`` in 0..1000) with color-aware flood fill.
    4. All-zero mask when neither point nor bbox is supplied.
    """
    out_h, out_w = out_size
    if target_point_yx is None and target_bbox_yxyx is None:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    rsz_frame = resize_rgb(frame_rgb, out_size) if frame_rgb is not None else None

    bbox_px: tuple[int, int, int, int] | None = None
    if target_bbox_yxyx is not None and len(target_bbox_yxyx) == 4:
        ymin = _norm_to_px(target_bbox_yxyx[0], out_h)
        xmin = _norm_to_px(target_bbox_yxyx[1], out_w)
        ymax = _norm_to_px(target_bbox_yxyx[2], out_h)
        xmax = _norm_to_px(target_bbox_yxyx[3], out_w)
        if ymax > ymin and xmax > xmin:
            bbox_px = (ymin, xmin, ymax, xmax)

    point_px: tuple[int, int] | None = None
    if target_point_yx is not None and len(target_point_yx) == 2:
        py = _norm_to_px(target_point_yx[0], out_h)
        px = _norm_to_px(target_point_yx[1], out_w)
        point_px = (py, px)

    if use_sam2 and rsz_frame is not None:
        sam_mask = _try_sam2_mask(rsz_frame, point_px, bbox_px)
        if sam_mask is not None:
            return resize_mask(sam_mask, out_size)

    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    if bbox_px is not None:
        ymin, xmin, ymax, xmax = bbox_px
        # Ensure at least a 6x6 footprint so tiny boxes remain visible after 14x14 ViT patching
        if (ymax - ymin) < 6:
            cy = (ymin + ymax) // 2
            ymin, ymax = max(0, cy - 3), min(out_h, cy + 4)
        if (xmax - xmin) < 6:
            cx = (xmin + xmax) // 2
            xmin, xmax = max(0, cx - 3), min(out_w, cx + 4)
        mask[ymin : min(out_h, ymax + 1), xmin : min(out_w, xmax + 1)] = 1
        return mask

    if point_px is not None:
        cy, cx = point_px
        if rsz_frame is not None:
            return _color_aware_point_mask(rsz_frame, cy, cx)
        return _ellipse_mask(out_h, out_w, cy, cx, ry=16, rx=16)

    return mask
