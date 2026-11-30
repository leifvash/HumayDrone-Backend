"""
Helpers for technician lesion annotations (polygons traced in the web Detection Review).

Polygons are stored normalized (0..1) on CloudInferenceResult.lesion_annotations:
    [{"label": "BLB_Lesion", "points": [[x, y], ...]}]

Shared by the COCO export (AnnotationExportView) and `manage.py evaluate_masks`.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np

COCO_CATEGORY_ID = 1
COCO_CATEGORY_NAME = "BLB_Lesion"


def polygon_to_pixels(points: Sequence[Sequence[float]], width: int, height: int) -> List[Tuple[float, float]]:
    """Normalized [[x, y], ...] -> pixel coordinates clamped to the image."""
    out = []
    for x, y in points:
        px = min(max(float(x), 0.0), 1.0) * (width - 1)
        py = min(max(float(y), 0.0), 1.0) * (height - 1)
        out.append((px, py))
    return out


def polygon_area(pixel_points: Sequence[Tuple[float, float]]) -> float:
    """Shoelace area in pixels."""
    n = len(pixel_points)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pixel_points[i]
        x2, y2 = pixel_points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def rasterize_polygons(polygons: List[Dict], width: int, height: int) -> np.ndarray:
    """Binary (uint8 0/1) lesion mask at full image resolution."""
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons or []:
        pts = polygon_to_pixels(poly.get("points") or [], width, height)
        if len(pts) >= 3:
            arr = np.round(np.array(pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [arr], 1)
    return mask


def box_overlaps_mask(mask: np.ndarray, box) -> bool:
    """
    True when a pixel box [x1, y1, x2, y2] touches any annotated lesion pixel.
    A missing/invalid box means "the whole frame" (e.g. edge false-positive negatives),
    so any annotation on the image counts as an overlap.
    """
    if not mask.any():
        return False
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return True
    h, w = mask.shape[:2]
    try:
        ax, ay, bx, by = (float(v) for v in box)
    except (TypeError, ValueError):
        return True
    x1 = int(max(0, min(w, np.floor(min(ax, bx)))))
    x2 = int(max(0, min(w, np.ceil(max(ax, bx)))))
    y1 = int(max(0, min(h, np.floor(min(ay, by)))))
    y2 = int(max(0, min(h, np.ceil(max(ay, by)))))
    if x2 <= x1 or y2 <= y1:
        return False
    return bool(mask[y1:y2, x1:x2].any())


def iou_and_dice(pred: np.ndarray, truth: np.ndarray) -> Tuple[float, float, int, int, int]:
    """Returns (iou, dice, intersection, pred_pixels, truth_pixels) for binary masks."""
    p = pred.astype(bool)
    t = truth.astype(bool)
    inter = int(np.count_nonzero(p & t))
    p_n = int(np.count_nonzero(p))
    t_n = int(np.count_nonzero(t))
    union = p_n + t_n - inter
    iou = inter / union if union else 1.0
    dice = (2 * inter) / (p_n + t_n) if (p_n + t_n) else 1.0
    return iou, dice, inter, p_n, t_n


def coco_annotations_for_capture(
    polygons: List[Dict], width: int, height: int, image_id: int, start_ann_id: int
) -> List[Dict]:
    """COCO 'annotations' entries (pixel polygons + bbox + area) for one image."""
    out = []
    ann_id = start_ann_id
    for poly in polygons or []:
        pts = polygon_to_pixels(poly.get("points") or [], width, height)
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x0, y0 = min(xs), min(ys)
        out.append({
            "id": ann_id,
            "image_id": image_id,
            "category_id": COCO_CATEGORY_ID,
            "segmentation": [[round(v, 2) for xy in pts for v in xy]],
            "bbox": [round(x0, 2), round(y0, 2), round(max(xs) - x0, 2), round(max(ys) - y0, 2)],
            "area": round(polygon_area(pts), 2),
            "iscrowd": 0,
        })
        ann_id += 1
    return out
