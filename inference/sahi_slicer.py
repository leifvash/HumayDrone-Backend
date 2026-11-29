"""
Lightweight pure-Python + NumPy SAHI (Slicing Aided Hyper Inference) slicer
for high-resolution drone captures using `YoloV8TFLiteDetector`.
"""
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def _parse_int_env(name: str, default: int, min_val: int) -> int:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return max(min_val, int(float(str(raw).strip())))
    except (ValueError, TypeError):
        return default


def _parse_float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = float(str(raw).strip())
        return max(min_val, min(max_val, val))
    except (ValueError, TypeError):
        return default


def get_sahi_tile_size() -> int:
    return _parse_int_env("SAHI_TILE_SIZE", default=1024, min_val=320)


def get_sahi_overlap_ratio() -> float:
    return _parse_float_env("SAHI_OVERLAP_RATIO", default=0.20, min_val=0.0, max_val=0.75)


def get_sahi_conf_threshold() -> float:
    return _parse_float_env("SAHI_CONF_THRESHOLD", default=0.22, min_val=0.01, max_val=0.99)


def get_sahi_max_stage2_boxes() -> int:
    return _parse_int_env("SAHI_MAX_STAGE2_BOXES", default=20, min_val=1)


def compute_tile_coordinates(
    width: int,
    height: int,
    tile_size: int = 1024,
    overlap_ratio: float = 0.20,
) -> List[Tuple[int, int, int, int]]:
    """
    Computes `(x1, y1, x2, y2)` sliding-window tile bounds matching
    `ml-training/prepare_hybrid_dataset.py:compute_sliding_tile_coords()`.
    """
    if width <= 0 or height <= 0:
        return []
    tile_size = max(1, int(tile_size))
    overlap_ratio = max(0.0, min(0.75, float(overlap_ratio)))

    if width <= tile_size and height <= tile_size:
        return [(0, 0, width, height)]

    stride = max(64, int(round(tile_size * (1.0 - overlap_ratio))))

    def _axis_starts(total: int) -> List[int]:
        if total <= tile_size:
            return [0]
        starts = []
        pos = 0
        while pos + tile_size < total:
            starts.append(pos)
            pos += stride
        last = max(0, total - tile_size)
        if not starts or starts[-1] != last:
            starts.append(last)
        return sorted(set(starts))

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    return [
        (x, y, min(width, x + tile_size), min(height, y + tile_size))
        for y in ys
        for x in xs
    ]


def calculate_ios(box1: List[float], box2: List[float]) -> float:
    """
    Computes Intersection-over-Smaller-Area (IoS) between two `[x1, y1, x2, y2]` boxes.
    """
    inter_left = max(box1[0], box2[0])
    inter_top = max(box1[1], box2[1])
    inter_right = min(box1[2], box2[2])
    inter_bottom = min(box1[3], box2[3])

    inter_w = max(0.0, inter_right - inter_left)
    inter_h = max(0.0, inter_bottom - inter_top)
    inter_area = inter_w * inter_h

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    smaller = min(area1, area2)
    return inter_area / smaller if smaller > 0.0 else 0.0


def merge_detections_nmm_nms(
    detections: List[Any],
    iou_threshold: float = 0.45,
    ios_threshold: float = 0.55,
) -> List[Any]:
    """
    Class-aware Greedy NMM + NMS merger for overlapping SAHI tiles.
    Merges each highest-confidence seed with candidates matching either IoU >= iou_threshold
    or IoS >= ios_threshold (compared strictly against the seed box) into their enclosing union box.
    """
    if not detections:
        return []

    from .models.yolo_tflite import DetectionResult, YoloV8TFLiteDetector

    merged_all: List[DetectionResult] = []
    grouped: Dict[int, List[Any]] = {}
    for det in detections:
        grouped.setdefault(int(det.class_index), []).append(det)

    for cls_idx, cls_dets in grouped.items():
        remaining = sorted(cls_dets, key=lambda d: float(d.confidence), reverse=True)
        while remaining:
            seed = remaining.pop(0)
            matched = [seed]
            kept_remaining = []
            for cand in remaining:
                iou = YoloV8TFLiteDetector.calculate_iou(seed.box, cand.box)
                ios = calculate_ios(seed.box, cand.box)
                if iou >= iou_threshold or ios >= ios_threshold:
                    matched.append(cand)
                else:
                    kept_remaining.append(cand)
            remaining = kept_remaining

            ux1 = min(float(d.box[0]) for d in matched)
            uy1 = min(float(d.box[1]) for d in matched)
            ux2 = max(float(d.box[2]) for d in matched)
            uy2 = max(float(d.box[3]) for d in matched)
            max_conf = max(float(d.confidence) for d in matched)
            merged_all.append(
                DetectionResult(
                    class_index=cls_idx,
                    label=seed.label,
                    confidence=max_conf,
                    box=[ux1, uy1, ux2, uy2],
                )
            )

    merged_all.sort(key=lambda d: float(d.confidence), reverse=True)
    return merged_all


class SahiTFLiteSlicer:
    """
    Executes sliding-window SAHI inference with `YoloV8TFLiteDetector` and merges
    cross-tile boxes with greedy NMM/NMS.
    """

    def __init__(
        self,
        detector: Any,
        tile_size: Optional[int] = None,
        overlap_ratio: Optional[float] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: float = 0.45,
        ios_threshold: float = 0.55,
        include_full_frame: bool = True,
    ):
        self.detector = detector
        self.tile_size = tile_size
        self.overlap_ratio = overlap_ratio
        self.conf_threshold = conf_threshold
        self.iou_threshold = float(iou_threshold)
        self.ios_threshold = float(ios_threshold)
        self.include_full_frame = bool(include_full_frame)

    def detect_sliced(
        self,
        image: Union[str, np.ndarray],
        tile_size: Optional[int] = None,
        overlap_ratio: Optional[float] = None,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        max_detections: Optional[int] = None,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        if isinstance(image, str):
            img_bgr = self.detector._read_image_bgr(image)
        else:
            img_bgr = self.detector._ensure_bgr_uint8(image)

        if img_bgr is None or img_bgr.size == 0:
            return [], {"max_confidence": 0.0, "best_class_index": 0, "best_label": "Healthy"}

        eff_tile = (
            int(tile_size)
            if tile_size is not None
            else (int(self.tile_size) if self.tile_size is not None else get_sahi_tile_size())
        )
        eff_overlap = (
            float(overlap_ratio)
            if overlap_ratio is not None
            else (
                float(self.overlap_ratio)
                if self.overlap_ratio is not None
                else get_sahi_overlap_ratio()
            )
        )
        eff_conf = (
            float(conf_threshold)
            if conf_threshold is not None
            else (
                float(self.conf_threshold)
                if self.conf_threshold is not None
                else get_sahi_conf_threshold()
            )
        )
        eff_iou = float(iou_threshold) if iou_threshold is not None else self.iou_threshold

        orig_h, orig_w = img_bgr.shape[:2]
        tiles = compute_tile_coordinates(
            orig_w, orig_h, tile_size=eff_tile, overlap_ratio=eff_overlap
        )

        if len(tiles) <= 1:
            merged, best_summary = self.detector.detect_with_raw_summary(
                img_bgr,
                confidence_threshold=eff_conf,
                iou_threshold=eff_iou,
            )
            best_summary = dict(best_summary or {})
            best_summary.update(
                {
                    "tiled_inference": False,
                    "sahi_tiles": len(tiles),
                    "sahi_tile_size": eff_tile,
                    "sahi_overlap_ratio": eff_overlap,
                    "sahi_conf_threshold": eff_conf,
                }
            )
        else:
            from .models.yolo_tflite import DetectionResult

            all_detections: List[DetectionResult] = []
            best_summary: Dict[str, Any] = {
                "max_confidence": 0.0,
                "best_class_index": 0,
                "best_label": "Healthy",
            }

            if self.include_full_frame:
                full_dets, full_summary = self.detector.detect_with_raw_summary(
                    img_bgr,
                    confidence_threshold=eff_conf,
                    iou_threshold=eff_iou,
                )
                if isinstance(full_summary, dict):
                    best_summary = dict(full_summary)
                    if best_summary.get("ignored_non_rice_model"):
                        return [], best_summary
                all_detections.extend(full_dets)

            for x1, y1, x2, y2 in tiles:
                tile_bgr = img_bgr[y1:y2, x1:x2]
                tile_dets, tile_summary = self.detector.detect_with_raw_summary(
                    tile_bgr,
                    confidence_threshold=eff_conf,
                    iou_threshold=eff_iou,
                )
                if isinstance(tile_summary, dict):
                    if tile_summary.get("ignored_non_rice_model"):
                        return [], dict(tile_summary)
                    if float(tile_summary.get("max_confidence", 0.0)) > float(
                        best_summary.get("max_confidence", 0.0)
                    ):
                        best_summary = dict(tile_summary)

                for det in tile_dets:
                    bx1, by1, bx2, by2 = det.box
                    all_detections.append(
                        DetectionResult(
                            class_index=det.class_index,
                            label=det.label,
                            confidence=det.confidence,
                            box=[
                                float(np.clip(bx1 + x1, 0.0, float(orig_w))),
                                float(np.clip(by1 + y1, 0.0, float(orig_h))),
                                float(np.clip(bx2 + x1, 0.0, float(orig_w))),
                                float(np.clip(by2 + y1, 0.0, float(orig_h))),
                            ],
                        )
                    )

            merged = merge_detections_nmm_nms(
                all_detections,
                iou_threshold=eff_iou,
                ios_threshold=self.ios_threshold,
            )
            best_summary["tiled_inference"] = True
            best_summary["sahi_tiles"] = len(tiles)
            best_summary["sahi_tile_size"] = eff_tile
            best_summary["sahi_overlap_ratio"] = eff_overlap
            best_summary["sahi_conf_threshold"] = eff_conf

        if max_detections is not None and len(merged) > int(max_detections):
            merged = merged[: int(max_detections)]

        return merged, best_summary
