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
    max_radius: int = 28,
    min_radius: int = 14,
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


_CLOSEUP_GROUND_KEYWORDS = (
    "stone",
    "cobble",
    "dirt",
    "ground",
    "floor",
    "sand",
    "gravel",
    "ore",
    "coal",
    "iron",
    "dig",
    "rock",
    "grass_block",
)


def resolve_sam2_max_area_frac(skill_id: str = "", target_label: str = "") -> float:
    """Adaptive SAM-2 max area fraction: 0.30 for close-up ground/stone mining vs 0.16 for trees/mobs."""
    lbl = (target_label or "").strip().lower()
    sid = (skill_id or "").strip().lower()
    if sid == "look_down" or any(k in lbl for k in _CLOSEUP_GROUND_KEYWORDS):
        return 0.30
    return 0.16


def _select_cluster_mask(
    candidates: list[np.ndarray],
    iou_scores: list[float] | None,
    center_yx: tuple[int, int] | None,
    min_area_frac: float = 0.008,
    max_area_frac: float = 0.16,
    target_area_frac: float = 0.06,
    clip_radius_px: int | None = None,
) -> np.ndarray:
    """Pick a crisp ~2-3 block cluster mask from SAM-2's 3 granularity candidates.

    Prefers masks whose area fraction sits in ``[min_area_frac, max_area_frac]``
    (closest to ``target_area_frac``, roughly 2-3 adjacent Minecraft blocks at
    224x224), weighted by SAM-2's IoU confidence. If all candidates spill over
    ``max_area_frac`` (e.g., SAM-2 grabs an entire grass hillside), clips the
    smallest candidate to a tight local ellipse around ``center_yx``.
    """
    best_mask: np.ndarray | None = None
    best_score = -1e9
    scores = iou_scores if (iou_scores and len(iou_scores) == len(candidates)) else [1.0] * len(candidates)

    in_band: list[tuple[float, np.ndarray]] = []
    for m, iou in zip(candidates, scores):
        bin_m = (np.asarray(m) > 0).astype(np.uint8)
        frac = float(bin_m.mean())
        if min_area_frac <= frac <= max_area_frac:
            # Favor target_area_frac (~6% = 2-3 blocks) and high SAM-2 IoU
            area_penalty = abs(frac - target_area_frac) / max(1e-6, max_area_frac)
            score = float(iou) - 0.65 * area_penalty
            in_band.append((score, bin_m))
        else:
            # Track fallback score just in case none sit in-band
            score = float(iou) - 2.0 * abs(frac - target_area_frac)
            if score > best_score:
                best_score = score
                best_mask = bin_m

    if in_band:
        in_band.sort(key=lambda x: x[0], reverse=True)
        return in_band[0][1]

    # None in-band: pick smallest non-empty candidate and clip around center_yx if too large
    non_empty = [
        ((np.asarray(m) > 0).astype(np.uint8), float((np.asarray(m) > 0).mean()))
        for m in candidates
        if (np.asarray(m) > 0).any()
    ]
    if non_empty:
        non_empty.sort(key=lambda x: x[1])
        chosen, frac = non_empty[0]
        if frac > max_area_frac and center_yx is not None:
            h, w = chosen.shape[:2]
            rad = clip_radius_px if clip_radius_px is not None else max(16, int(round(0.20 * min(h, w))))
            clip = _ellipse_mask(h, w, center_yx[0], center_yx[1], rad, rad)
            clipped = (chosen & clip).astype(np.uint8)
            if clipped.sum() >= 16:
                return clipped
        return chosen

    return best_mask if best_mask is not None else np.zeros_like(candidates[0], dtype=np.uint8)


class _Sam2Masker:
    """Lazy-loaded singleton wrapper around HuggingFace ``facebook/sam2.1-hiera-tiny``."""

    _instance: "_Sam2Masker | None" = None
    _failed: bool = False

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-tiny") -> None:
        import socket
        import torch
        import urllib3.util.connection as urllib3_cn
        from transformers import Sam2Model, Sam2Processor

        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()

    @classmethod
    def get(cls) -> "_Sam2Masker | None":
        if cls._failed:
            return None
        if cls._instance is None:
            try:
                cls._instance = cls()
                print("[masking] loaded facebook/sam2.1-hiera-tiny for one-shot tight masks", flush=True)
            except Exception as exc:
                cls._failed = True
                print(f"[masking] SAM-2 unavailable, falling back to bbox/flood-fill: {exc}", flush=True)
                return None
        return cls._instance

    def predict(
        self,
        frame_rgb: np.ndarray,
        point_yx_px: tuple[int, int] | None,
        bbox_yxyx_px: tuple[int, int, int, int] | None,
        max_area_frac: float = 0.16,
    ) -> np.ndarray | None:
        import torch

        h, w = frame_rgb.shape[:2]
        pil_img = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8))

        # Prefer point-only prompting for tight SAM-2 multimask selection;
        # only include bbox if no point was given OR the bbox itself is already tight (<18% area).
        proc_kwargs: dict = {"images": pil_img, "return_tensors": "pt"}
        center_yx = point_yx_px
        if point_yx_px is not None:
            py, px = point_yx_px
            proc_kwargs["input_points"] = [[[[float(px), float(py)]]]]
            proc_kwargs["input_labels"] = [[[1]]]
        if bbox_yxyx_px is not None:
            ymin, xmin, ymax, xmax = bbox_yxyx_px
            box_area_frac = ((ymax - ymin) * (xmax - xmin)) / float(max(1, h * w))
            if point_yx_px is None or box_area_frac <= 0.18:
                proc_kwargs["input_boxes"] = [[[float(xmin), float(ymin), float(xmax), float(ymax)]]]
            if center_yx is None:
                center_yx = ((ymin + ymax) // 2, (xmin + xmax) // 2)

        inputs = self.processor(**proc_kwargs)
        orig_sizes = inputs.get("original_sizes")
        inputs = {
            k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
            if hasattr(v, "to")
            else v
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = self.model(**inputs, multimask_output=True)

        post = self.processor.post_process_masks(outputs.pred_masks.float().cpu(), orig_sizes)[0]
        # post shape: (num_objs, num_masks, H, W)
        masks_arr = post[0].numpy()
        iou_arr = outputs.iou_scores.float().cpu().numpy().reshape(-1).tolist()
        candidates = [masks_arr[i] for i in range(masks_arr.shape[0])]
        return _select_cluster_mask(candidates, iou_arr, center_yx=center_yx, max_area_frac=max_area_frac)


def _try_sam2_mask(
    frame_rgb: np.ndarray,
    point_yx_px: tuple[int, int] | None,
    bbox_yxyx_px: tuple[int, int, int, int] | None,
    max_area_frac: float = 0.16,
) -> np.ndarray | None:
    """One-shot SAM-2.1-hiera-tiny mask prediction via HuggingFace transformers."""
    masker = _Sam2Masker.get()
    if masker is None:
        return None
    try:
        return masker.predict(frame_rgb, point_yx_px, bbox_yxyx_px, max_area_frac=max_area_frac)
    except Exception as exc:
        print(f"[masking] SAM-2 inference error, falling back: {exc}", flush=True)
        return None


def generate_goal_mask(
    frame_rgb: np.ndarray | None,
    target_point_yx: tuple[float, float] | None = None,
    target_bbox_yxyx: tuple[float, float, float, float] | None = None,
    out_size: tuple[int, int] = (224, 224),
    use_sam2: bool = False,
    max_area_frac: float = 0.16,
) -> np.ndarray:
    """Generate a ``(out_h, out_w)`` ``uint8`` binary mask in ``{0, 1}``.

    Priority:
    1. Optional SAM-2 (when ``use_sam2=True`` and available), executed on the
       native aspect-ratio ``frame_rgb`` BEFORE resizing the binary mask to
       ``out_size`` so trunks/mobs are not horizontally squashed.
    2. Valid normalized ``target_bbox_yxyx`` (``[ymin, xmin, ymax, xmax]`` in 0..1000).
    3. Valid normalized ``target_point_yx`` (``[y, x]`` in 0..1000) with color-aware flood fill.
    4. All-zero mask when neither point nor bbox is supplied.
    """
    out_h, out_w = out_size
    if target_point_yx is None and target_bbox_yxyx is None:
        return np.zeros((out_h, out_w), dtype=np.uint8)

    if use_sam2 and frame_rgb is not None:
        nat_h, nat_w = frame_rgb.shape[:2]
        nat_bbox_px: tuple[int, int, int, int] | None = None
        if target_bbox_yxyx is not None and len(target_bbox_yxyx) == 4:
            nymin = _norm_to_px(target_bbox_yxyx[0], nat_h)
            nxmin = _norm_to_px(target_bbox_yxyx[1], nat_w)
            nymax = _norm_to_px(target_bbox_yxyx[2], nat_h)
            nxmax = _norm_to_px(target_bbox_yxyx[3], nat_w)
            if nymax > nymin and nxmax > nxmin:
                nat_bbox_px = (nymin, nxmin, nymax, nxmax)

        nat_point_px: tuple[int, int] | None = None
        if target_point_yx is not None and len(target_point_yx) == 2:
            npy = _norm_to_px(target_point_yx[0], nat_h)
            npx = _norm_to_px(target_point_yx[1], nat_w)
            nat_point_px = (npy, npx)

        sam_mask = _try_sam2_mask(frame_rgb, nat_point_px, nat_bbox_px, max_area_frac=max_area_frac)
        if sam_mask is not None:
            resized = resize_mask(sam_mask, out_size)
            # Enforce >= 1.0% minimum area floor so tiny SAM-2 fragments don't vanish after 14x14 ViT patching
            if float(resized.mean()) >= 0.01:
                return resized
            if target_point_yx is not None and len(target_point_yx) == 2:
                rsz_frame_fb = resize_rgb(frame_rgb, out_size)
                return _color_aware_point_mask(
                    rsz_frame_fb,
                    _norm_to_px(target_point_yx[0], out_h),
                    _norm_to_px(target_point_yx[1], out_w),
                )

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
