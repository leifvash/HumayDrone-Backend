import os
import time
import threading
import cv2
import numpy as np
import datetime
from typing import Dict, Any, List, Optional, Tuple

from .models.resnet import RESNET_4_CLASSES, RESNET_2_CLASSES, load_resnet_from_checkpoint
from .models.unet import UNET_3_CLASSES, load_unet_from_checkpoint
<<<<<<< HEAD
from .grid_tiler import (
    generate_grid_tiles,
    get_grid_blb_conf_threshold,
    get_grid_max_unet_tiles,
    get_grid_overlap_ratio,
    get_grid_resnet_batch_size,
    get_grid_tile_size,
=======
from .sahi_slicer import (
    SahiTFLiteSlicer,
    get_sahi_conf_threshold,
    get_sahi_max_stage2_boxes,
    get_sahi_overlap_ratio,
    get_sahi_tile_size,
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
)


def _get_now():
    try:
        from django.utils import timezone
        return timezone.now()
    except Exception:
        return datetime.datetime.now(datetime.timezone.utc)


class CloudInferencePipeline:
    """
<<<<<<< HEAD
    Cloud Inference Engine coordinating the 3-stage Direct Grid Tiler cascade:
    1. Stage 1 — Direct Grid Tiler (`generate_grid_tiles`): 512x512 grid tiling
    2. Stage 2 — ResNet-50 (4-Class or Legacy 2/3-Class): Mini-batched tile classifier & hard-negative filter
    3. Stage 3 — ResNet-34 U-Net (3-Class or Legacy 1-Channel): BLB tile segmentation + np.uint8 severity canvas
    Plus graceful OpenCV fallback when neural weights are unavailable.
=======
    Cloud Inference Engine coordinating the strict 3-stage Sequential Cascade:
    1. Stage 1 — YOLOv8 + Native SAHI (`SahiTFLiteSlicer`): High-recall BLB localization
    2. Stage 2 — ResNet-50 (4-Class Filter or Legacy 2/3-Class): Full-res crop false-positive filter
    3. Stage 3 — ResNet-34 U-Net (3-Class or Legacy 1-Channel): Crop segmentation + np.uint8 severity canvas
    Plus graceful fallback for legacy/edge-only paths and expert treatment recommendations.
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
    """

    DISEASE_CLASSES = ["Healthy", "Bacterial Leaf Blight"]
    ACTIVE_DISEASE_CLASSES = ("Bacterial Leaf Blight",)
    RESNET_4_CLASSES = RESNET_4_CLASSES
    UNET_3_CLASSES = UNET_3_CLASSES
    MAX_CASCADE_BOXES = 20

    RECOMMENDATIONS = {
        "Bacterial Leaf Blight": (
            "Apply copper-based bactericides (e.g. Copper Hydroxide or Copper Oxychloride). "
            "Ensure proper drainage and avoid excessive nitrogen fertilizer application."
        ),
        "Healthy": "Canopy is healthy and showing normal vigor. No chemical action required.",
    }

    def __init__(self, yolo_weights: str = None, unet_weights: str = None, resnet_weights: str = None):
        # `yolo_weights` is accepted as a deprecated no-op parameter for signature compatibility.
        del yolo_weights
        base_dir = os.path.dirname(os.path.abspath(__file__))
        weights_dir = os.path.join(base_dir, "weights")

        self.unet_weights = unet_weights or os.path.join(weights_dir, "unet_canopy.pth")
        self.resnet_weights = resnet_weights or os.path.join(weights_dir, "resnet50_disease.pth")

        self.yolo_model = None
        self.yolo_tflite_detector = None
        self.sahi_slicer = None
        self.unet_model = None
        self.resnet_model = None
        self._resnet_num_classes = len(self.DISEASE_CLASSES)
        self._unet_out_channels = 1
        self._infer_lock = threading.Lock()
        self.device = None
        self.is_real_models_loaded = False

        self._load_models_if_available()

    @classmethod
    def _normalize_label(cls, label: Optional[str]) -> Optional[str]:
        if not label or not isinstance(label, str):
            return None
        cleaned = label.strip()
        lower = cleaned.lower()
        if lower in ("whitehead", "white head", "white_head", "deadheart", "dead heart", "dead_heart"):
            return None
        if lower in ("blb", "bacterial leaf blight", "bacterial_leaf_blight", "blight"):
            return "Bacterial Leaf Blight"
        if lower == "healthy":
            return "Healthy"
        return cleaned

    @staticmethod
    def _compute_hsv_masks(img_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Computes soil, specular glare, yellow-brown necrotic, white bleached panicle,
        and healthy green canopy boolean pixel masks for a BGR image.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        B_f = img_bgr[:, :, 0].astype(np.float32)
        G_f = img_bgr[:, :, 1].astype(np.float32)
        R_f = img_bgr[:, :, 2].astype(np.float32)

        # Exclude dark shadow / wet soil / mud background AND sunlit dry clay soil between rice hills
        soil_mask = (
            (V < 60)
            | ((V < 105) & (S < 50) & (G_f < R_f * 1.15) & (R_f < 115))
            | ((V < 225) & (S <= 28) & (G_f < R_f * 1.15))
        )
        # Exclude pure specular sunlight glare on leaves/water
        glare_mask = (V >= 252) & (S <= 8) & (B_f >= 245) & (G_f >= 245) & (R_f >= 245)
        excluded_bg = soil_mask | glare_mask

        chlorotic_mask = (
            (H >= 28) & (H <= 44) & (S >= 30) & (V >= 95) & (R_f >= G_f * 0.79) & (~excluded_bg)
        )
        yellow_brown_mask = (
            (
                ((H >= 6) & (H < 35) & (S >= 25) & (V >= 30))
                | ((H < 10) & (S >= 40) & (V >= 40))
            )
            & (~excluded_bg)
        ) | chlorotic_mask

        white_mask = (V >= 145) & (S <= 82) & (R_f >= G_f * 0.76) & (~excluded_bg)
        green_mask = (
            (H >= 35) & (H <= 88) & (S >= 28) & (V >= 30) & (~yellow_brown_mask) & (~white_mask)
        )
        return {
            "V": V,
            "S": S,
            "soil_mask": soil_mask,
            "glare_mask": glare_mask,
            "yellow_brown_mask": yellow_brown_mask,
            "white_mask": white_mask,
            "green_mask": green_mask,
        }

<<<<<<< HEAD
=======
    def _run_resnet_with_rois(
        self,
        rgb: np.ndarray,
        roi_boxes: List[List[float]],
        rois_are_neural: bool = True,
    ) -> tuple:
        """
        Runs batched ResNet-50 verification over the full image plus up to 6 lesion ROI crops.
        Projects legacy 3-class/4-class checkpoints cleanly onto the 2 active classes (Healthy, BLB).
        """
        import torch

        num_active = len(self.DISEASE_CLASSES)
        if self.resnet_model is None:
            uniform = np.full((num_active,), 1.0 / num_active, dtype=np.float32)
            return uniform, "Healthy", float(uniform[0])

        h, w = rgb.shape[:2]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        def _prep_crop(crop_rgb: np.ndarray) -> np.ndarray:
            resized = cv2.resize(crop_rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            norm = (resized - mean) / std
            return np.transpose(norm, (2, 0, 1))

        crops = [_prep_crop(rgb)]
        for box in roi_boxes[:6]:
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            bw, bh = x2 - x1, y2 - y1
            if bw < 24 or bh < 24:
                continue
            pad_x, pad_y = bw * 0.15, bh * 0.15
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(w, int(round(x2 + pad_x)))
            cy2 = min(h, int(round(y2 + pad_y)))
            if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
                crops.append(_prep_crop(rgb[cy1:cy2, cx1:cx2]))

        batch_arr = np.ascontiguousarray(np.stack(crops, axis=0))
        device = self.device or torch.device("cpu")
        batch_tensor = torch.from_numpy(batch_arr).to(device)
        with torch.inference_mode():
            logits = self.resnet_model(batch_tensor)
            raw_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()

        if raw_probs.shape[1] >= 3:
            # Project legacy 3-class [Healthy, BLB, White Head] or 4-class [Healthy, BLB, Dead Heart, White Head]
            # onto active 2-class taxonomy [Healthy, Bacterial Leaf Blight]
            proj = raw_probs[:, [0, 1]]
            row_sums = np.clip(proj.sum(axis=1, keepdims=True), 1e-6, None)
            active_probs = proj / row_sums
        else:
            active_probs = raw_probs[:, :num_active]

        full_probs = active_probs[0]
        if active_probs.shape[0] > 1:
            roi_probs = np.mean(active_probs[1:], axis=0)
            # Only let ROI crops outweigh the full frame when backed by YOLO/Edge neural boxes
            full_w = 0.40 if rois_are_neural else 0.65
            blended = full_w * full_probs + (1.0 - full_w) * roi_probs
            blended = blended / np.clip(blended.sum(), 1e-6, None)
            probs = blended.astype(np.float32)
        else:
            probs = full_probs.astype(np.float32)

        cls_idx = int(np.argmax(probs))
        return probs, self.DISEASE_CLASSES[cls_idx], float(probs[cls_idx])

>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
    def _render_overlay_and_encode_mask(
        self,
        img: np.ndarray,
        green_mask: np.ndarray,
        yb_mask: np.ndarray,
        white_mask: Optional[np.ndarray],
        yolo_detections: List[Dict[str, Any]],
        image_path: str,
    ) -> tuple:
        """
        Renders canopy discoloration overlay + detection boxes, returning (mask_bytes, mask_relative_path).
        Writes a local file under media/masks only when remote Supabase Storage is inactive.
        """
        mask_bytes: Optional[bytes] = None
        mask_relative_path = ""
        try:
            height, width = img.shape[:2]
            overlay = img.copy()
            overlay[green_mask] = [0, 210, 0]
            overlay[yb_mask] = [0, 70, 255]
            if white_mask is not None:
                overlay[white_mask] = [255, 255, 100]

            vis_mask = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)
            stroke = max(2, int(round(min(width, height) / 450)))
            for det in yolo_detections:
                box = det.get("box")
                if isinstance(box, list) and len(box) == 4:
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    color = (0, 200, 0) if det.get("label") == "Healthy" else (0, 180, 255)
                    cv2.rectangle(vis_mask, (x1, y1), (x2, y2), color, stroke)

            ok, buf = cv2.imencode(".jpg", vis_mask, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok and buf is not None:
                mask_bytes = bytes(buf.tobytes())

            use_remote_storage = bool(
                os.environ.get("SUPABASE_URL")
                and (
                    os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
                    or os.environ.get("SUPABASE_SECRET_KEY")
                )
            )
            if not use_remote_storage:
                media_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "media"))
                masks_dir = os.path.join(media_root, "masks")
                img_dir = os.path.abspath(os.path.dirname(image_path))
                captures_dir = os.path.join(media_root, "captures")
                rel_sub = os.path.relpath(img_dir, captures_dir)
                target_dir = os.path.join(masks_dir, rel_sub) if not rel_sub.startswith("..") else masks_dir
                os.makedirs(target_dir, exist_ok=True)
                mask_filename = "mask_" + os.path.splitext(os.path.basename(image_path))[0] + ".jpg"
                mask_full_path = os.path.join(target_dir, mask_filename)
                if self._write_image_bgr(mask_full_path, vis_mask):
                    mask_relative_path = os.path.relpath(mask_full_path, media_root).replace("\\", "/")
        except Exception:
            mask_relative_path = ""
        return mask_bytes, mask_relative_path

    @classmethod
    def _parse_edge_detections(cls, edge_detections: Any):
        edge_label = None
        edge_conf = 0.85
        edge_boxes: List[List[float]] = []

        if not edge_detections:
            return edge_label, edge_conf, edge_boxes

        if isinstance(edge_detections, str):
            try:
                import json
                edge_detections = json.loads(edge_detections)
            except Exception:
                return edge_label, edge_conf, edge_boxes

        if isinstance(edge_detections, dict):
            edge_detections = [edge_detections]

        if not isinstance(edge_detections, (list, tuple)):
            return edge_label, edge_conf, edge_boxes

        first_det = None
        for item in edge_detections:
            if isinstance(item, dict):
                first_det = item
                break

        if first_det is None:
            return edge_label, edge_conf, edge_boxes

        edge_label = cls._normalize_label(
            first_det.get("classification_label") or first_det.get("label")
        )
        raw_conf = first_det.get("confidence_score")
        if raw_conf is None:
            raw_conf = first_det.get("confidence", 0.85)
        try:
            edge_conf = float(raw_conf)
        except (ValueError, TypeError):
            edge_conf = 0.85

        raw_boxes = first_det.get("boxes") or first_det.get("bounding_boxes") or []
        if isinstance(raw_boxes, (list, tuple)):
            for b in raw_boxes:
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    try:
                        coords = [float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                        edge_boxes.append(coords)
                    except (ValueError, TypeError):
                        continue

        return edge_label, edge_conf, edge_boxes

    @staticmethod
    def _read_image_bgr(image_path: str) -> Optional[np.ndarray]:
        if not image_path or not os.path.exists(image_path):
            return None
        try:
            raw = np.fromfile(image_path, dtype=np.uint8)
            if raw.size > 0:
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.size > 0:
                    return bgr
        except Exception:
            pass
        try:
            bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                return bgr
        except Exception:
            pass
        try:
            from PIL import Image
            with Image.open(image_path) as pil_img:
                rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    @staticmethod
    def _write_image_bgr(image_path: str, img_bgr: np.ndarray) -> bool:
        try:
            ok, buf = cv2.imencode(".jpg", img_bgr)
            if ok:
                buf.tofile(image_path)
                return True
        except Exception:
            pass
        try:
            return bool(cv2.imwrite(image_path, img_bgr))
        except Exception:
            return False

    @staticmethod
    def _extract_lesion_boxes(
        lesion_mask: np.ndarray,
        class_index: int,
        label: str,
        confidence: float,
        max_boxes: int = 16,
    ) -> List[Dict[str, Any]]:
        if lesion_mask is None or lesion_mask.size == 0 or not np.any(lesion_mask):
            return []
        h, w = lesion_mask.shape[:2]
        mask_u8 = (lesion_mask.astype(np.uint8)) * 255

        # For high-resolution drone captures, open tiny noise speckles and close nearby leaf streaks
        if h * w >= 500000:
            k_open = np.ones((3, 3), np.uint8)
            k_close = np.ones((11, 11), np.uint8)
            mask_clean = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
            mask_closed = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, k_close)
            min_area = max(64.0, float(h * w) * 0.00012)
        else:
            kernel = np.ones((5, 5), np.uint8)
            mask_closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
            min_area = max(16.0, float(h * w) * 0.001)

        contours, _ = cv2.findContours(
            mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        raw_boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if h * w >= 500000 and bw > w * 0.55 and bh > h * 0.55:
                continue
            raw_boxes.append(
                (
                    area,
                    [
                        round(float(x), 2),
                        round(float(y), 2),
                        round(float(x + bw), 2),
                        round(float(y + bh), 2),
                    ],
                )
            )
        raw_boxes.sort(key=lambda item: item[0], reverse=True)

        # Containment-aware non-maximum suppression to prevent overlapping/nested boxes
        kept_boxes = []
        for area_b, b in raw_boxes:
            overlap = False
            for _, k in kept_boxes:
                ix1 = max(b[0], k[0])
                iy1 = max(b[1], k[1])
                ix2 = min(b[2], k[2])
                iy2 = min(b[3], k[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                b_rect_area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                if inter / b_rect_area > 0.45:
                    overlap = True
                    break
            if not overlap:
                kept_boxes.append((area_b, b))
            if len(kept_boxes) >= max_boxes:
                break

        results: List[Dict[str, Any]] = []
        for idx, (_, box) in enumerate(kept_boxes):
            box_conf = max(0.68, round(float(confidence) - idx * 0.012, 4))
            results.append(
                {
                    "class_index": int(class_index),
                    "label": label,
                    "confidence": box_conf,
                    "box": box,
                    "norm_box": [
                        round(float(box[0]) / max(1, w), 4),
                        round(float(box[1]) / max(1, h), 4),
                        round(float(box[2]) / max(1, w), 4),
                        round(float(box[3]) / max(1, h), 4),
                    ],
                }
            )
        return results

    @staticmethod
    def _to_pixel_box(img_h: int, img_w: int, box: Any) -> Optional[List[float]]:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        try:
            vals = [float(v) for v in box]
        except (ValueError, TypeError):
            return None
        if max(abs(v) for v in vals) <= 1.0 and img_w > 1 and img_h > 1:
            vals = [vals[0] * img_w, vals[1] * img_h, vals[2] * img_w, vals[3] * img_h]
        x1 = max(0.0, min(float(img_w), vals[0]))
        y1 = max(0.0, min(float(img_h), vals[1]))
        x2 = max(0.0, min(float(img_w), vals[2]))
        y2 = max(0.0, min(float(img_h), vals[3]))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    @staticmethod
    def _to_norm_box(img_h: int, img_w: int, px_box: List[float]) -> List[float]:
        w_denom = max(1.0, float(img_w))
        h_denom = max(1.0, float(img_h))
        return [
            round(max(0.0, min(1.0, float(px_box[0]) / w_denom)), 4),
            round(max(0.0, min(1.0, float(px_box[1]) / h_denom)), 4),
            round(max(0.0, min(1.0, float(px_box[2]) / w_denom)), 4),
            round(max(0.0, min(1.0, float(px_box[3]) / h_denom)), 4),
        ]

    @classmethod
    def _crop_box_padded(
        cls,
        img_h: int,
        img_w: int,
        box: Any,
        pad_ratio: float = 0.15,
        min_size: int = 16,
    ) -> Optional[Tuple[int, int, int, int]]:
        """Computes clamped full-resolution crop bounds with padding around a detection box."""
        if img_h < min_size or img_w < min_size:
            return None
        px = cls._to_pixel_box(img_h, img_w, box)
        if px is None:
            return None
        x1, y1, x2, y2 = px
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * pad_ratio, bh * pad_ratio
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(img_w, int(round(x2 + pad_x)))
        cy2 = min(img_h, int(round(y2 + pad_y)))

        if cx2 - cx1 < min_size:
            mid_x = (cx1 + cx2) // 2
            cx1 = max(0, mid_x - min_size // 2)
            cx2 = min(img_w, cx1 + min_size)
            cx1 = max(0, cx2 - min_size)
        if cy2 - cy1 < min_size:
            mid_y = (cy1 + cy2) // 2
            cy1 = max(0, mid_y - min_size // 2)
            cy2 = min(img_h, cy1 + min_size)
            cy1 = max(0, cy2 - min_size)

        if cx2 - cx1 < min_size or cy2 - cy1 < min_size:
            return None
        return cx1, cy1, cx2, cy2

<<<<<<< HEAD
    def _classify_grid_tiles_resnet(
        self,
        rgb: np.ndarray,
        tiles: List[Tuple[int, int, int, int]],
        conf_threshold: Optional[float] = None,
        batch_size: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Stage 2 ResNet-50 Mini-Batched Grid Classifier:
        Evaluates all 512x512 Stage-1 grid tiles in CPU-safe mini-batches (`batch_size=16`).
        - Tiles classified as `BLB` above `conf_threshold` become confirmed detections using
          their exact grid coordinates `[x1, y1, x2, y2]` as the bounding box.
        - `Dead_Lower_Leaves`, `Glare_Water_Soil`, borderline rejected `BLB`, and uncertain
          `Healthy_Canopy` (`blb_prob >= 0.15`) tiles populate `rejected_crops` for the
          Hard-Negative Mining Flywheel.
=======
    def _filter_crops_with_resnet(
        self,
        rgb: np.ndarray,
        candidate_detections: List[Dict[str, Any]],
        max_boxes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Stage 2 ResNet Crop Verifier:
        Evaluates up to top-N highest-confidence Stage-1 boxes (default 20) from full-resolution RGB.
        Supports both 4-class filtering (BLB, Healthy_Canopy, Dead_Lower_Leaves, Glare_Water_Soil)
        and legacy 2-class / 3-class checkpoints.
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        """
        import torch

        h, w = rgb.shape[:2]
<<<<<<< HEAD
        eff_thresh = (
            float(conf_threshold)
            if conf_threshold is not None
            else get_grid_blb_conf_threshold()
        )
        eff_batch = (
            max(1, int(batch_size))
            if batch_size is not None
            else get_grid_resnet_batch_size()
        )
=======
        cap = max(1, int(max_boxes)) if max_boxes is not None else get_sahi_max_stage2_boxes()
        sorted_cands = sorted(
            [d for d in (candidate_detections or []) if isinstance(d, dict)],
            key=lambda d: float(d.get("confidence", 0.0)),
            reverse=True,
        )
        dropped_by_cap = max(0, len(sorted_cands) - cap)
        capped_cands = sorted_cands[:cap]
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

<<<<<<< HEAD
        valid_boxes: List[List[float]] = []
        tile_tensors: List[np.ndarray] = []
        for raw_tile in tiles or []:
            if not isinstance(raw_tile, (list, tuple)) or len(raw_tile) != 4:
                continue
            cx1 = max(0, int(raw_tile[0]))
            cy1 = max(0, int(raw_tile[1]))
            cx2 = min(w, int(raw_tile[2]))
            cy2 = min(h, int(raw_tile[3]))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            resized = cv2.resize(rgb[cy1:cy2, cx1:cx2], (224, 224), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - mean) / std
            tile_tensors.append(np.transpose(norm, (2, 0, 1)))
            valid_boxes.append([float(cx1), float(cy1), float(cx2), float(cy2)])
=======
        valid_items = []
        crop_tensors = []
        for det in capped_cands:
            px_box = self._to_pixel_box(h, w, det.get("box"))
            crop_bounds = self._crop_box_padded(h, w, px_box, pad_ratio=0.15, min_size=16) if px_box else None
            if px_box is None or crop_bounds is None:
                continue
            cx1, cy1, cx2, cy2 = crop_bounds
            resized = cv2.resize(rgb[cy1:cy2, cx1:cx2], (224, 224), interpolation=cv2.INTER_LINEAR)
            norm = (resized.astype(np.float32) / 255.0 - mean) / std
            crop_tensors.append(np.transpose(norm, (2, 0, 1)))
            valid_items.append((det, px_box))
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48

        ckpt_classes = (
            int(getattr(self.resnet_model, "num_classes", self._resnet_num_classes))
            if self.resnet_model is not None
            else 0
        )

<<<<<<< HEAD
        if not valid_boxes or self.resnet_model is None:
            return {
                "confirmed_detections": [],
                "rejected_crops": [],
                "evaluated_count": len(valid_boxes),
                "batches_run": 0,
                "binary_probs": np.array([1.0, 0.0], dtype=np.float32),
                "four_class_probs": (
                    {
                        "BLB": 0.0,
                        "Healthy_Canopy": 1.0,
                        "Dead_Lower_Leaves": 0.0,
                        "Glare_Water_Soil": 0.0,
                    }
                    if ckpt_classes == 4
                    else None
                ),
=======
        if not valid_items:
            return {
                "confirmed_detections": [],
                "rejected_crops": [],
                "evaluated_count": 0,
                "dropped_by_cap_count": dropped_by_cap,
                "binary_probs": np.array([1.0, 0.0], dtype=np.float32),
                "four_class_probs": None,
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                "is_four_class": ckpt_classes == 4,
                "resnet_num_classes": ckpt_classes,
            }

<<<<<<< HEAD
        device = self.device or torch.device("cpu")
        prob_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(tile_tensors), eff_batch):
                batch_arr = np.ascontiguousarray(
                    np.stack(tile_tensors[start : start + eff_batch], axis=0),
                    dtype=np.float32,
                )
                batch_tensor = torch.from_numpy(batch_arr).to(device)
                logits = self.resnet_model(batch_tensor)
                chunk_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                prob_chunks.append(chunk_probs)

        raw_probs = np.concatenate(prob_chunks, axis=0)
=======
        confirmed_detections: List[Dict[str, Any]] = []
        rejected_crops: List[Dict[str, Any]] = []

        if self.resnet_model is None:
            for det, px_box in valid_items:
                yolo_conf = float(det.get("confidence", 0.5))
                norm_box = self._to_norm_box(h, w, px_box)
                confirmed_detections.append(
                    {
                        "class_index": 1,
                        "label": "Bacterial Leaf Blight",
                        "confidence": round(yolo_conf, 4),
                        "box": [round(v, 2) for v in px_box],
                        "norm_box": norm_box,
                        "resnet_class": "BLB",
                        "resnet_confidence": round(yolo_conf, 4),
                        "blb_probability": round(yolo_conf, 4),
                    }
                )
            mean_blb = float(np.mean([d["blb_probability"] for d in confirmed_detections]))
            return {
                "confirmed_detections": confirmed_detections,
                "rejected_crops": [],
                "evaluated_count": len(valid_items),
                "dropped_by_cap_count": dropped_by_cap,
                "binary_probs": np.array([max(0.0, 1.0 - mean_blb), min(1.0, mean_blb)], dtype=np.float32),
                "four_class_probs": None,
                "is_four_class": False,
                "resnet_num_classes": 0,
            }

        batch_arr = np.ascontiguousarray(np.stack(crop_tensors, axis=0), dtype=np.float32)
        device = self.device or torch.device("cpu")
        batch_tensor = torch.from_numpy(batch_arr).to(device)
        with torch.inference_mode():
            logits = self.resnet_model(batch_tensor)
            raw_probs = torch.softmax(logits, dim=1).detach().cpu().numpy()

>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        num_out_cols = int(raw_probs.shape[1])
        is_four_class = num_out_cols == 4
        if num_out_cols != ckpt_classes:
            ckpt_classes = num_out_cols

<<<<<<< HEAD
        confirmed_detections: List[Dict[str, Any]] = []
        rejected_crops: List[Dict[str, Any]] = []
=======
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        eval_binary: List[List[float]] = []
        conf_binary: List[List[float]] = []
        eval_4class: List[np.ndarray] = []
        conf_4class: List[np.ndarray] = []

<<<<<<< HEAD
        for idx, px_box in enumerate(valid_boxes):
            probs = raw_probs[idx]
=======
        for idx, (det, px_box) in enumerate(valid_items):
            probs = raw_probs[idx]
            yolo_conf = float(det.get("confidence", 0.0))
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            rounded_box = [round(v, 2) for v in px_box]
            norm_box = self._to_norm_box(h, w, px_box)

            if is_four_class:
                pred_idx = int(np.argmax(probs))
                pred_cls = self.RESNET_4_CLASSES[pred_idx]
                blb_prob = float(probs[0])
                healthy_equiv = max(0.0, 1.0 - blb_prob)
                probs_4_dict = {
                    cls_name: round(float(probs[i]), 4)
                    for i, cls_name in enumerate(self.RESNET_4_CLASSES)
                }
                eval_4class.append(probs[:4])
                eval_binary.append([healthy_equiv, blb_prob])

<<<<<<< HEAD
                if pred_cls == "BLB" and blb_prob >= eff_thresh:
=======
                if pred_cls == "BLB":
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                    conf_4class.append(probs[:4])
                    conf_binary.append([healthy_equiv, blb_prob])
                    confirmed_detections.append(
                        {
                            "class_index": 1,
                            "label": "Bacterial Leaf Blight",
<<<<<<< HEAD
                            "confidence": round(blb_prob, 4),
=======
                            "confidence": round(yolo_conf, 4),
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                            "box": rounded_box,
                            "norm_box": norm_box,
                            "resnet_class": "BLB",
                            "resnet_confidence": round(blb_prob, 4),
                            "blb_probability": round(blb_prob, 4),
                            "resnet_4class_probs": probs_4_dict,
<<<<<<< HEAD
                            "source": "grid_tile",
                        }
                    )
                elif pred_cls in ("Dead_Lower_Leaves", "Glare_Water_Soil"):
=======
                        }
                    )
                else:
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                    rejected_crops.append(
                        {
                            "box": rounded_box,
                            "norm_box": norm_box,
<<<<<<< HEAD
                            "yolo_confidence": round(blb_prob, 4),
=======
                            "yolo_confidence": round(yolo_conf, 4),
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                            "resnet_class": pred_cls,
                            "resnet_confidence": round(float(probs[pred_idx]), 4),
                            "blb_probability": round(blb_prob, 4),
                            "resnet_4class_probs": probs_4_dict,
<<<<<<< HEAD
                            "source": "grid_tile",
                        }
                    )
                elif (pred_cls == "BLB" and blb_prob < eff_thresh) or (
                    pred_cls == "Healthy_Canopy" and blb_prob >= 0.15
                ):
                    non_blb_idx = 1 + int(np.argmax(probs[1:4]))
                    hn_cls = self.RESNET_4_CLASSES[non_blb_idx]
                    rejected_crops.append(
                        {
                            "box": rounded_box,
                            "norm_box": norm_box,
                            "yolo_confidence": round(blb_prob, 4),
                            "resnet_class": hn_cls,
                            "resnet_confidence": round(float(healthy_equiv), 4),
                            "blb_probability": round(blb_prob, 4),
                            "resnet_4class_probs": probs_4_dict,
                            "source": "grid_tile",
=======
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                        }
                    )
            else:
                pair = probs[:2] if len(probs) >= 2 else np.array([1.0 - float(probs[0]), float(probs[0])])
                pair_sum = max(1e-6, float(np.sum(pair)))
                healthy_prob = float(pair[0] / pair_sum)
                blb_prob = float(pair[1] / pair_sum)
                eval_binary.append([healthy_prob, blb_prob])

<<<<<<< HEAD
                if blb_prob >= eff_thresh:
=======
                if blb_prob >= 0.5:
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                    conf_binary.append([healthy_prob, blb_prob])
                    confirmed_detections.append(
                        {
                            "class_index": 1,
                            "label": "Bacterial Leaf Blight",
<<<<<<< HEAD
                            "confidence": round(blb_prob, 4),
=======
                            "confidence": round(yolo_conf, 4),
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                            "box": rounded_box,
                            "norm_box": norm_box,
                            "resnet_class": "BLB",
                            "resnet_confidence": round(blb_prob, 4),
                            "blb_probability": round(blb_prob, 4),
<<<<<<< HEAD
                            "source": "grid_tile",
                        }
                    )
                elif blb_prob >= 0.15:
=======
                        }
                    )
                else:
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
                    rejected_crops.append(
                        {
                            "box": rounded_box,
                            "norm_box": norm_box,
<<<<<<< HEAD
                            "yolo_confidence": round(blb_prob, 4),
                            "resnet_class": "Healthy_Canopy",
                            "resnet_confidence": round(healthy_prob, 4),
                            "blb_probability": round(blb_prob, 4),
                            "source": "grid_tile",
                        }
                    )

        confirmed_detections.sort(
            key=lambda d: float(d.get("blb_probability", 0.0)),
            reverse=True,
        )

=======
                            "yolo_confidence": round(yolo_conf, 4),
                            "resnet_class": "Healthy_Canopy",
                            "resnet_confidence": round(healthy_prob, 4),
                            "blb_probability": round(blb_prob, 4),
                        }
                    )

>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        src_bin = conf_binary if conf_binary else eval_binary
        mean_bin = np.mean(np.array(src_bin, dtype=np.float32), axis=0)
        mean_bin = mean_bin / max(1e-6, float(np.sum(mean_bin)))

        four_class_summary = None
        if is_four_class and eval_4class:
            src_4 = conf_4class if conf_4class else eval_4class
            mean_4 = np.mean(np.array(src_4, dtype=np.float32), axis=0)
            four_class_summary = {
                cls_name: round(float(mean_4[i]), 4)
                for i, cls_name in enumerate(self.RESNET_4_CLASSES)
            }

        return {
            "confirmed_detections": confirmed_detections,
            "rejected_crops": rejected_crops,
<<<<<<< HEAD
            "evaluated_count": len(valid_boxes),
            "batches_run": len(prob_chunks),
=======
            "evaluated_count": len(valid_items),
            "dropped_by_cap_count": dropped_by_cap,
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            "binary_probs": mean_bin.astype(np.float32),
            "four_class_probs": four_class_summary,
            "is_four_class": is_four_class,
            "resnet_num_classes": ckpt_classes,
        }

    def _segment_confirmed_crops_unet(
        self,
        img_bgr: np.ndarray,
        rgb: np.ndarray,
        confirmed_detections: List[Dict[str, Any]],
        max_boxes: Optional[int] = None,
<<<<<<< HEAD
        pad_ratio: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Stage 3 U-Net Tile Severity Scorer:
        Segments only Stage-2 confirmed BLB tiles (capped to `GRID_MAX_UNET_TILES`) and
        composites predictions onto a memory-bounded `np.uint8` canvas (`0: Background`,
        `1: Healthy Green Leaf`, `2: BLB Lesion`) so edge-snapped tiles never double-count.
=======
    ) -> Dict[str, Any]:
        """
        Stage 3 U-Net Crop Severity Scorer:
        Segments only Stage-2 confirmed BLB crops and composites predictions onto a
        memory-bounded `np.uint8` full-resolution canvas (`0: Background`, `1: Healthy Green Leaf`, `2: BLB Lesion`)
        to prevent double-counting overlapping boxes.
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        Computes severity strictly as `BLB_pixels / (Healthy_Leaf_pixels + BLB_pixels) * 100`.
        """
        import torch

        height, width = img_bgr.shape[:2]
        label_canvas = np.zeros((height, width), dtype=np.uint8)
<<<<<<< HEAD
        cap = max(1, int(max_boxes)) if max_boxes is not None else get_grid_max_unet_tiles()
=======
        cap = max(1, int(max_boxes)) if max_boxes is not None else get_sahi_max_stage2_boxes()
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        unet_out_ch = (
            int(getattr(self.unet_model, "out_channels", self._unet_out_channels))
            if self.unet_model is not None
            else 0
        )

        if not confirmed_detections:
            return {
                "label_canvas": label_canvas,
                "blb_pixels": 0,
                "healthy_leaf_pixels": 0,
                "severity_score": 0.0,
                "unet_mean_activation": 0.0,
                "crops_segmented": 0,
                "is_three_class": unet_out_ch >= 3,
            }

        device = self.device or torch.device("cpu")
        unet_size = int(getattr(self.unet_model, "recommended_input_size", 256)) if self.unet_model else 256
        blb_means: List[float] = []
        crops_segmented = 0
        detected_three_class = unet_out_ch >= 3

        for det in confirmed_detections[:cap]:
<<<<<<< HEAD
            bounds = self._crop_box_padded(height, width, det.get("box"), pad_ratio=pad_ratio, min_size=16)
=======
            bounds = self._crop_box_padded(height, width, det.get("box"), pad_ratio=0.15, min_size=16)
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            if bounds is None:
                continue
            cx1, cy1, cx2, cy2 = bounds
            cw, ch = cx2 - cx1, cy2 - cy1
            crop_rgb = rgb[cy1:cy2, cx1:cx2]
            crop_bgr = img_bgr[cy1:cy2, cx1:cx2]

            if self.unet_model is not None:
                resized = cv2.resize(crop_rgb, (unet_size, unet_size), interpolation=cv2.INTER_LINEAR)
                inp = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
                tensor = torch.from_numpy(np.ascontiguousarray(inp)).unsqueeze(0).to(device)
                with torch.inference_mode():
                    unet_out = self.unet_model(tensor)

                if int(unet_out.shape[1]) >= 3:
                    detected_three_class = True
                    probs_raw = unet_out[0, :3].detach().cpu().numpy()
                    # Ensure valid probability range even if a mock model returns raw logits
                    if float(probs_raw.min()) < 0.0 or abs(float(probs_raw.sum(axis=0).mean()) - 1.0) > 1e-2:
                        probs_3 = torch.softmax(unet_out[0, :3], dim=0).detach().cpu().numpy()
                    else:
                        probs_3 = probs_raw
                    crop_cls_small = np.argmax(probs_3, axis=0).astype(np.uint8)
                    crop_cls = cv2.resize(crop_cls_small, (cw, ch), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
                    blb_means.append(float(np.mean(probs_3[2])))
                else:
                    prob_small = unet_out[0, 0].detach().cpu().numpy()
                    prob_crop = cv2.resize(prob_small, (cw, ch), interpolation=cv2.INTER_LINEAR)
                    hsv = self._compute_hsv_masks(crop_bgr)
                    bright_white = hsv["white_mask"] & (hsv["V"] >= 220) & (hsv["S"] <= 35)
                    excluded = hsv["soil_mask"] | hsv["glare_mask"] | bright_white
                    crop_blb = (
                        ((prob_crop >= 0.5) & (hsv["V"] >= 30) & (~hsv["green_mask"]))
                        | hsv["yellow_brown_mask"]
                    ) & (~excluded)
                    crop_healthy = hsv["green_mask"] & (~crop_blb)
                    crop_cls = np.zeros((ch, cw), dtype=np.uint8)
                    crop_cls[crop_healthy] = 1
                    crop_cls[crop_blb] = 2
                    blb_means.append(float(np.mean(prob_crop)))
            else:
                hsv = self._compute_hsv_masks(crop_bgr)
                crop_cls = np.zeros((ch, cw), dtype=np.uint8)
                crop_cls[hsv["green_mask"]] = 1
                crop_cls[hsv["yellow_brown_mask"]] = 2
                blb_means.append(float(np.mean(crop_cls == 2)))

            # Max-priority merge keeps BLB (2) over Healthy (1) over Background (0) without float arrays
            label_canvas[cy1:cy2, cx1:cx2] = np.maximum(label_canvas[cy1:cy2, cx1:cx2], crop_cls)
            crops_segmented += 1

        blb_pixels = int(np.count_nonzero(label_canvas == 2))
        healthy_leaf_pixels = int(np.count_nonzero(label_canvas == 1))
        denom = healthy_leaf_pixels + blb_pixels
        severity_score = round(min(100.0, (blb_pixels / denom) * 100.0), 2) if denom > 0 else 0.0

        return {
            "label_canvas": label_canvas,
            "blb_pixels": blb_pixels,
            "healthy_leaf_pixels": healthy_leaf_pixels,
            "severity_score": severity_score,
            "unet_mean_activation": float(np.mean(blb_means)) if blb_means else 0.0,
            "crops_segmented": crops_segmented,
            "is_three_class": detected_three_class,
        }

    def _load_models_if_available(self):
        """
<<<<<<< HEAD
        Loads PyTorch U-Net (`PretrainedResNet34UNet` / `RiceCanopyUNet`) and
        ResNet-50 (`RiceDiscolorationResNet50`) checkpoints for the 3-stage Direct Grid cascade.
        Cloud YOLOv8 has been removed to eliminate TFLite/YOLO RAM and recall overhead.
=======
        Dynamically loads TFLite YOLOv8 (`yolov8n_rice.tflite`), native SAHI slicer,
        and PyTorch U-Net (`PretrainedResNet34UNet` / `RiceCanopyUNet`) + ResNet-50 models.
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        """
        self.yolo_model = None
        self.yolo_tflite_detector = None
        self.sahi_slicer = None
        self.unet_model = None
        self.resnet_model = None

<<<<<<< HEAD
=======
        # 1. Load TFLite YOLOv8 detector (yolov8n_rice.tflite) + SAHI slicer
        tflite_candidate = (
            self.yolo_weights
            if (self.yolo_weights and self.yolo_weights.lower().endswith(".tflite"))
            else self.yolo_tflite_weights
        )
        if tflite_candidate and os.path.exists(tflite_candidate):
            try:
                from .models.yolo_tflite import YoloV8TFLiteDetector
                self.yolo_tflite_detector = YoloV8TFLiteDetector(model_path=tflite_candidate)
                self.yolo_model = self.yolo_tflite_detector
                self.sahi_slicer = SahiTFLiteSlicer(self.yolo_tflite_detector)
            except Exception:
                self.yolo_tflite_detector = None
                self.sahi_slicer = None

        # Optional Ultralytics .pt model support if explicitly provided
        if (
            self.yolo_model is None
            and self.yolo_weights
            and self.yolo_weights.lower().endswith(".pt")
            and os.path.exists(self.yolo_weights)
        ):
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(self.yolo_weights)
            except Exception:
                self.yolo_model = None

        # 2. Load PyTorch U-Net and ResNet-50 checkpoints (backward compatible with legacy & FP16)
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        has_unet = bool(self.unet_weights and os.path.exists(self.unet_weights))
        has_resnet = bool(self.resnet_weights and os.path.exists(self.resnet_weights))

        if has_unet or has_resnet:
            try:
                import torch
                try:
                    torch.set_num_threads(1)
                    torch.set_num_interop_threads(1)
                except Exception:
                    pass

                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                if has_unet:
                    self.unet_model = load_unet_from_checkpoint(
                        self.unet_weights, device=self.device
                    )
                    self._unet_out_channels = int(getattr(self.unet_model, "out_channels", 1))

                if has_resnet:
                    self.resnet_model = load_resnet_from_checkpoint(
                        self.resnet_weights, device=self.device
                    )
                    self._resnet_num_classes = int(getattr(self.resnet_model, "num_classes", 2))
            except Exception:
                self.unet_model = None
                self.resnet_model = None

        self.is_real_models_loaded = bool(
            self.resnet_model is not None or self.unet_model is not None
        )

    def process_image(self, image_path: str, edge_detections: List[Dict] = None) -> Dict[str, Any]:
        """
        Runs the Direct Grid Tiler + 4-Class ResNet-50 + 3-Class U-Net inference sequence,
        or falls back to pixel-level canopy discoloration analysis with OpenCV if weights are missing.
        """
        if self.is_real_models_loaded:
            try:
                return self._run_real_models(image_path, edge_detections)
            except Exception:
                return self._run_pixel_canopy_analysis(image_path, edge_detections)
        else:
            return self._run_pixel_canopy_analysis(image_path, edge_detections)

    def _build_normalized_boxes(
        self,
        detections: List[Dict[str, Any]],
        width: int,
        height: int,
    ) -> List[List[float]]:
        normalized_boxes: List[List[float]] = []
        for det in detections:
            if isinstance(det.get("norm_box"), list) and len(det["norm_box"]) == 4:
                normalized_boxes.append(det["norm_box"])
            elif isinstance(det.get("box"), list) and len(det["box"]) == 4:
                px = self._to_pixel_box(height, width, det["box"])
                if px is not None:
                    normalized_boxes.append(self._to_norm_box(height, width, px))
        return normalized_boxes

    def _run_real_models(self, image_path: str, edge_detections: List[Dict] = None) -> Dict[str, Any]:
        """
<<<<<<< HEAD
        3-Stage Direct Grid Cascade Orchestrator:
        1. Stage 1 — Direct Grid Tiler (`512x512` tiles, ~48 tiles per 12MP capture)
        2. Stage 2 — Mini-batched 4-Class ResNet-50 across all grid tiles (`BLB`, `Healthy_Canopy`,
                     `Dead_Lower_Leaves`, `Glare_Water_Soil`); tiles above `GRID_BLB_CONF_THRESHOLD`
                     are confirmed using their grid `[x1, y1, x2, y2]` box, while distractors &
                     borderline tiles populate `rejected_crops` for Hard-Negative Mining
        3. Stage 3 — 3-Class ResNet-34 U-Net segmentation strictly on confirmed `BLB` tiles (capped
                     to `GRID_MAX_UNET_TILES`), composited onto a `np.uint8` canvas for deduplicated
                     `BLB_pixels / (Healthy_Leaf_pixels + BLB_pixels) * 100` severity scoring.
        """
        edge_label, edge_conf, _edge_boxes = self._parse_edge_detections(edge_detections)

=======
        Strict Sequential Cascade Orchestrator:
        1. Stage 1 — YOLOv8 + Native SAHI (`SahiTFLiteSlicer`) at low threshold (`SAHI_CONF_THRESHOLD=0.22`)
        2. Stage 2 — Full-res crop filtering via 4-class ResNet-50 (or legacy 2/3-class projection), capped to top 20
        3. Stage 3 — U-Net (3-class ResNet-34 or legacy 1-channel) segmentation strictly on Stage-2 BLB crops,
                     composited onto a `np.uint8` canvas for deduplicated pixel severity scoring
        4. Graceful fallback to legacy full-frame fusion when legacy models return no Stage-1 candidates.
        """
        edge_label, edge_conf, edge_boxes = self._parse_edge_detections(edge_detections)

        # 1. Load image safely (supports Unicode paths on Windows & PIL fallback)
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        img = self._read_image_bgr(image_path)
        if img is None:
            suggested_class = edge_label if edge_label in self.DISEASE_CLASSES else "Healthy"
            severity_score = 15.0 if suggested_class != "Healthy" else 0.0
            return {
                "model_used": "GridTiler + ResNet-50 + ResNet34-UNet (Fallback - Unreadable Image)",
                "classification_label": suggested_class,
                "confidence_score": round(float(edge_conf), 2),
                "severity_score": severity_score,
                "treatment_recommendation": self.RECOMMENDATIONS.get(suggested_class, "Monitor regularly."),
                "mask_relative_path": "",
                "mask_bytes": None,
                "yolo_detections": [],
                "normalized_boxes": [],
                "processed_at": _get_now(),
                "status": "COMPLETED",
            }

        if self.resnet_model is None:
            return self._run_pixel_canopy_analysis(image_path, edge_detections)

        height, width = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

<<<<<<< HEAD
        tile_size = get_grid_tile_size()
        overlap_ratio = get_grid_overlap_ratio()
        conf_threshold = get_grid_blb_conf_threshold()
        batch_size = get_grid_resnet_batch_size()
        max_unet_tiles = get_grid_max_unet_tiles()

        resnet_classes = int(getattr(self.resnet_model, "num_classes", self._resnet_num_classes))
=======
        resnet_classes = (
            int(getattr(self.resnet_model, "num_classes", self._resnet_num_classes))
            if self.resnet_model is not None
            else 0
        )
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        unet_channels = (
            int(getattr(self.unet_model, "out_channels", self._unet_out_channels))
            if self.unet_model is not None
            else 0
        )
        is_modern_cascade = (resnet_classes == 4) or (unet_channels >= 3)
<<<<<<< HEAD

        with self._infer_lock:
            # Stage 1: Direct 512x512 Grid Tiling
            tiles = generate_grid_tiles(
                width,
                height,
                tile_size=tile_size,
                overlap_ratio=overlap_ratio,
            )

            # Stage 2: Mini-Batched ResNet-50 Verification
            stage2 = self._classify_grid_tiles_resnet(
                rgb=rgb,
                tiles=tiles,
                conf_threshold=conf_threshold,
                batch_size=batch_size,
            )
            confirmed = stage2["confirmed_detections"]
            rejected_crops = stage2["rejected_crops"]
            resnet_probs = stage2["binary_probs"]
            four_class_probs = stage2["four_class_probs"]

            if not confirmed:
                # Short-circuit Stage 3 U-Net (0 forward calls)
                classification = "Healthy"
                severity_score = 0.0
                yolo_detections: List[Dict[str, Any]] = []
                hard_negative_candidate = bool(rejected_crops) or bool(
                    edge_label in self.ACTIVE_DISEASE_CLASSES
                )
                confidence = min(0.99, max(0.50, float(resnet_probs[0])))
                unet_mean_act = 0.0
                label_canvas = np.zeros((height, width), dtype=np.uint8)
                blb_pixels = 0
                healthy_leaf_pixels = 0
                crops_segmented = 0
=======

        # ------------------------------------------------------------------
        # Stage 1: YOLOv8 + Native SAHI Localization
        # ------------------------------------------------------------------
        stage1_all_dicts: List[Dict[str, Any]] = []
        stage1_candidates: List[Dict[str, Any]] = []
        yolo_disease_label: Optional[str] = None
        yolo_disease_conf: float = 0.0
        yolo_top_label: Optional[str] = None
        yolo_top_conf: float = 0.0
        sahi_metadata: Dict[str, Any] = {
            "tile_size": get_sahi_tile_size(),
            "overlap_ratio": get_sahi_overlap_ratio(),
            "conf_threshold": get_sahi_conf_threshold(),
            "tiled_inference": False,
            "sahi_tiles": 0,
        }

        with self._infer_lock:
            if self.yolo_tflite_detector is not None:
                if (
                    not isinstance(self.sahi_slicer, SahiTFLiteSlicer)
                    or self.sahi_slicer.detector is not self.yolo_tflite_detector
                ):
                    self.sahi_slicer = SahiTFLiteSlicer(self.yolo_tflite_detector)
                det_objs, raw_summary = self.sahi_slicer.detect_sliced(img)
                if isinstance(raw_summary, dict):
                    sahi_metadata = {
                        "tile_size": int(raw_summary.get("sahi_tile_size", get_sahi_tile_size())),
                        "overlap_ratio": float(raw_summary.get("sahi_overlap_ratio", get_sahi_overlap_ratio())),
                        "conf_threshold": float(raw_summary.get("sahi_conf_threshold", get_sahi_conf_threshold())),
                        "tiled_inference": bool(raw_summary.get("tiled_inference", False)),
                        "sahi_tiles": int(raw_summary.get("sahi_tiles", 1)),
                    }
                stage1_all_dicts = [d.to_dict() for d in det_objs]
                if stage1_all_dicts:
                    yolo_top_label = self._normalize_label(stage1_all_dicts[0]["label"])
                    yolo_top_conf = float(stage1_all_dicts[0]["confidence"])
                    for d in stage1_all_dicts:
                        norm_lbl = self._normalize_label(d.get("label"))
                        if norm_lbl in self.ACTIVE_DISEASE_CLASSES:
                            stage1_candidates.append(d)
                            if yolo_disease_label is None:
                                yolo_disease_label = norm_lbl
                                yolo_disease_conf = float(d["confidence"])
                elif raw_summary:
                    yolo_top_label = self._normalize_label(raw_summary.get("best_label"))
                    yolo_top_conf = float(raw_summary.get("max_confidence", 0.0))

            # Merge any non-overlapping edge-provided BLB candidate boxes into Stage-1 candidates
            if edge_label in self.ACTIVE_DISEASE_CLASSES and edge_boxes:
                from .models.yolo_tflite import YoloV8TFLiteDetector

                existing_px_boxes = [
                    d["box"]
                    for d in stage1_candidates
                    if isinstance(d.get("box"), list) and len(d["box"]) == 4
                ]
                for raw_eb in edge_boxes:
                    px_eb = self._to_pixel_box(height, width, raw_eb)
                    if px_eb is None:
                        continue
                    overlaps = any(
                        YoloV8TFLiteDetector.calculate_iou(px_eb, eb) > 0.5
                        for eb in existing_px_boxes
                    )
                    if not overlaps:
                        stage1_candidates.append(
                            {
                                "class_index": 1,
                                "label": "Bacterial Leaf Blight",
                                "confidence": round(float(edge_conf), 4),
                                "box": [round(v, 2) for v in px_eb],
                                "source": "edge",
                            }
                        )
                        existing_px_boxes.append(px_eb)

            stage1_candidates.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)

            # Determine whether to run Strict Sequential Cascade or graceful legacy fallback
            run_cascade = bool(stage1_candidates) or (
                is_modern_cascade and self.yolo_tflite_detector is not None
            )

            if not run_cascade:
                return self._run_legacy_fallback(
                    img=img,
                    rgb=rgb,
                    image_path=image_path,
                    edge_label=edge_label,
                    edge_conf=edge_conf,
                    edge_boxes=edge_boxes,
                    yolo_detections=stage1_all_dicts,
                    yolo_disease_label=yolo_disease_label,
                    yolo_disease_conf=yolo_disease_conf,
                    yolo_top_label=yolo_top_label,
                    yolo_top_conf=yolo_top_conf,
                    sahi_metadata=sahi_metadata,
                )

            # ------------------------------------------------------------------
            # Strict Sequential Cascade (Stage 1 -> Stage 2 -> Stage 3)
            # ------------------------------------------------------------------
            stage2: Optional[Dict[str, Any]] = None
            stage3: Optional[Dict[str, Any]] = None

            if not stage1_candidates:
                # Modern model had 0 Stage-1 boxes -> short-circuit Stage 2 & Stage 3 cleanly
                classification = "Healthy"
                severity_score = 0.0
                confidence = min(
                    0.99,
                    max(0.85, yolo_top_conf if yolo_top_label == "Healthy" else 0.0),
                )
                yolo_detections: List[Dict[str, Any]] = []
                rejected_crops: List[Dict[str, Any]] = []
                hard_negative_candidate = bool(edge_label in self.ACTIVE_DISEASE_CLASSES)
                resnet_probs = np.array([1.0, 0.0], dtype=np.float32)
                four_class_probs = (
                    {
                        "BLB": 0.0,
                        "Healthy_Canopy": 1.0,
                        "Dead_Lower_Leaves": 0.0,
                        "Glare_Water_Soil": 0.0,
                    }
                    if resnet_classes == 4
                    else None
                )
                unet_mean_act = 0.0
                label_canvas = np.zeros((height, width), dtype=np.uint8)
                blb_pixels = 0
                healthy_leaf_pixels = 0
                crops_segmented = 0
            else:
                stage2 = self._filter_crops_with_resnet(rgb, stage1_candidates)
                confirmed = stage2["confirmed_detections"]
                rejected_crops = stage2["rejected_crops"]
                resnet_probs = stage2["binary_probs"]
                four_class_probs = stage2["four_class_probs"]

                # Safety valve for legacy Nov-17 3-class ResNet weights until 4-class weights are deployed
                if (
                    not confirmed
                    and stage2["resnet_num_classes"] == 3
                    and not is_modern_cascade
                    and float(stage1_candidates[0].get("confidence", 0.0)) >= 0.45
                ):
                    return self._run_legacy_fallback(
                        img=img,
                        rgb=rgb,
                        image_path=image_path,
                        edge_label=edge_label,
                        edge_conf=edge_conf,
                        edge_boxes=edge_boxes,
                        yolo_detections=stage1_all_dicts,
                        yolo_disease_label=yolo_disease_label,
                        yolo_disease_conf=yolo_disease_conf,
                        yolo_top_label=yolo_top_label,
                        yolo_top_conf=yolo_top_conf,
                        sahi_metadata=sahi_metadata,
                    )

                if not confirmed:
                    # All Stage-1 crops rejected by ResNet -> DO NOT run Stage 3 U-Net
                    classification = "Healthy"
                    severity_score = 0.0
                    yolo_detections = []
                    hard_negative_candidate = True
                    max_rej_conf = max(
                        [float(r.get("resnet_confidence", 0.0)) for r in rejected_crops] + [0.0]
                    )
                    confidence = min(0.99, max(max_rej_conf, float(resnet_probs[0])))
                    unet_mean_act = 0.0
                    label_canvas = np.zeros((height, width), dtype=np.uint8)
                    blb_pixels = 0
                    healthy_leaf_pixels = 0
                    crops_segmented = 0
                else:
                    stage3 = self._segment_confirmed_crops_unet(img, rgb, confirmed)
                    classification = "Bacterial Leaf Blight"
                    severity_score = stage3["severity_score"]
                    yolo_detections = confirmed
                    max_blb_prob = max(
                        float(d.get("blb_probability", 0.0)) for d in confirmed
                    )
                    max_yolo_conf = max(
                        float(d.get("confidence", 0.0)) for d in confirmed
                    )
                    confidence = min(0.99, max(max_blb_prob, max_yolo_conf))
                    unet_mean_act = stage3["unet_mean_activation"]
                    label_canvas = stage3["label_canvas"]
                    blb_pixels = stage3["blb_pixels"]
                    healthy_leaf_pixels = stage3["healthy_leaf_pixels"]
                    crops_segmented = stage3["crops_segmented"]
                    hard_negative_candidate = bool(rejected_crops)

        normalized_boxes = self._build_normalized_boxes(yolo_detections, width, height)

        mask_bytes, mask_relative_path = self._render_overlay_and_encode_mask(
            img=img,
            green_mask=(label_canvas == 1),
            yb_mask=(label_canvas == 2),
            white_mask=None,
            yolo_detections=yolo_detections,
            image_path=image_path,
        )

        recommendation = self.RECOMMENDATIONS.get(
            classification,
            "Canopy is showing discoloration. Monitor field regularly and test soil/leaf samples.",
        )
        model_used = (
            "YOLOv8-TFLite (SAHI) + ResNet-50 (4-Class) + ResNet34-UNet (3-Class)"
            if is_modern_cascade
            else "YOLOv8n-TFLite + RiceCanopyUNet + ResNet-50 (SAHI Sequential Cascade)"
        )

        return {
            "model_used": model_used,
            "classification_label": classification,
            "confidence_score": round(float(confidence), 2),
            "severity_score": severity_score,
            "treatment_recommendation": recommendation,
            "mask_relative_path": mask_relative_path,
            "mask_bytes": mask_bytes,
            "yolo_detections": yolo_detections,
            "normalized_boxes": normalized_boxes,
            "resnet_probabilities": {
                cls_name: round(float(resnet_probs[i]), 4)
                for i, cls_name in enumerate(self.DISEASE_CLASSES)
            },
            "resnet_4class_probabilities": four_class_probs,
            "unet_mean_activation": round(float(unet_mean_act), 4),
            "cascade_mode": "sequential",
            "sahi_metadata": sahi_metadata,
            "stage1_candidates_count": len(stage1_candidates),
            "stage2_confirmed_count": len(yolo_detections),
            "stage2_rejected_count": len(rejected_crops),
            "stage3_crops_segmented": crops_segmented,
            "rejected_crops": rejected_crops,
            "hard_negative_candidate": hard_negative_candidate,
            "severity_pixels": {
                "blb_pixels": blb_pixels,
                "healthy_leaf_pixels": healthy_leaf_pixels,
            },
            "processed_at": _get_now(),
            "status": "COMPLETED",
        }

    def _run_legacy_fallback(
        self,
        img: np.ndarray,
        rgb: np.ndarray,
        image_path: str,
        edge_label: Optional[str],
        edge_conf: float,
        edge_boxes: List[List[float]],
        yolo_detections: List[Dict[str, Any]],
        yolo_disease_label: Optional[str],
        yolo_disease_conf: float,
        yolo_top_label: Optional[str],
        yolo_top_conf: float,
        sahi_metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Graceful fallback for legacy 2/3-class ResNet + 1-channel U-Net weights when
        Stage 1 yields zero candidates or legacy Nov-17 weights require full-frame fusion.
        Called inside `self._infer_lock`.
        """
        import torch

        height, width = img.shape[:2]

        # Full-frame 1-channel U-Net + OpenCV HSV refinement
        unet_prob_map = np.zeros((height, width), dtype=np.float32)
        if self.unet_model is not None:
            device = self.device or torch.device("cpu")
            unet_size = int(getattr(self.unet_model, "recommended_input_size", 256))
            unet_resized = cv2.resize(rgb, (unet_size, unet_size), interpolation=cv2.INTER_LINEAR)
            unet_input = np.transpose(unet_resized.astype(np.float32) / 255.0, (2, 0, 1))
            unet_tensor = torch.from_numpy(np.ascontiguousarray(unet_input)).unsqueeze(0).to(device)
            with torch.inference_mode():
                unet_out = self.unet_model(unet_tensor)
            if int(unet_out.shape[1]) >= 3:
                unet_mask = unet_out[0, 2].detach().cpu().numpy()
            else:
                unet_mask = unet_out[0, 0].detach().cpu().numpy()
            unet_prob_map = cv2.resize(unet_mask, (width, height), interpolation=cv2.INTER_LINEAR)

        hsv_masks = self._compute_hsv_masks(img)
        H = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0]
        V = hsv_masks["V"]
        S = hsv_masks["S"]
        soil_mask = hsv_masks["soil_mask"]
        glare_mask = hsv_masks["glare_mask"]
        yellow_brown_mask = hsv_masks["yellow_brown_mask"]
        white_mask = hsv_masks["white_mask"]
        green_mask = hsv_masks["green_mask"]

        bright_white_mask = white_mask & (V >= 220) & (S <= 35)
        excluded_non_blb = soil_mask | glare_mask | bright_white_mask
        unet_lesion_mask = (
            (unet_prob_map >= 0.5)
            & (V >= 30)
            & (~green_mask)
            & (~excluded_non_blb)
        )
        if (height * width) >= 300_000 and self.unet_model is not None:
            unet_support = unet_prob_map >= 0.25
            strong_necrotic_yb = (
                yellow_brown_mask
                & (H >= 8)
                & (H <= 30)
                & (S >= 65)
                & (V >= 50)
            )
            refined_yb_mask = (
                (yellow_brown_mask & unet_support)
                | (strong_necrotic_yb & (unet_prob_map >= 0.12))
                | (unet_lesion_mask & (S >= 25))
            ) & (~excluded_non_blb)
        else:
            refined_yb_mask = (
                yellow_brown_mask | (unet_lesion_mask & (S >= 25))
            ) & (~excluded_non_blb)
        refined_green_mask = green_mask & (~refined_yb_mask)

        total_green = int(np.sum(refined_green_mask))
        total_yb = int(np.sum(refined_yb_mask))

        combined_boxes = list(edge_boxes) if isinstance(edge_boxes, list) else []
        for d in yolo_detections:
            if d.get("label") != "Healthy" and isinstance(d.get("box"), list):
                combined_boxes.append(d["box"])

        box_pixels = 0
        for b in combined_boxes:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                box_w = max(0, int(round(float(b[2]))) - int(round(float(b[0]))))
                box_h = max(0, int(round(float(b[3]))) - int(round(float(b[1]))))
                box_pixels += box_w * box_h

        total_discolored = total_yb
        has_disease_hint = (
            (edge_label in self.ACTIVE_DISEASE_CLASSES)
            or (yolo_disease_label in self.ACTIVE_DISEASE_CLASSES)
        )
        if box_pixels > 0 and total_discolored == 0 and has_disease_hint:
            total_discolored = box_pixels

        total_canopy = total_green + total_discolored
        if total_canopy <= 0:
            severity_score = 0.0
        else:
            raw_severity = (total_discolored / total_canopy) * 100.0
            severity_score = round(min(100.0, raw_severity), 2)

        unet_gated = (height * width) >= 300_000 and self.unet_model is not None
        rois_are_neural = bool(combined_boxes) or unet_gated
        roi_boxes_for_resnet = list(combined_boxes)
        if not roi_boxes_for_resnet and total_discolored > 0:
            prelim_rois = self._extract_lesion_boxes(
                lesion_mask=refined_yb_mask,
                class_index=1,
                label="Bacterial Leaf Blight",
                confidence=0.8,
                max_boxes=6,
            )
            roi_boxes_for_resnet = [r["box"] for r in prelim_rois if isinstance(r.get("box"), list)]

        resnet_probs, resnet_label, resnet_conf = self._run_resnet_with_rois(
            rgb=rgb,
            roi_boxes=roi_boxes_for_resnet,
            rois_are_neural=rois_are_neural,
        )

        unet_mean_act = float(np.mean(unet_prob_map))
        resnet_healthy_prob = float(resnet_probs[0])
        resnet_blb_prob = float(resnet_probs[1]) if len(resnet_probs) > 1 else 0.0
        has_explicit_edge_boxes = bool(edge_boxes) and box_pixels > 0

        healthy_override = (
            yolo_disease_label is None
            and not has_explicit_edge_boxes
            and resnet_label == "Healthy"
            and (
                (resnet_healthy_prob >= 0.60 and unet_mean_act < 0.05)
                or (resnet_healthy_prob >= 0.75 and unet_mean_act < 0.05 and severity_score < 12.0)
                or (resnet_blb_prob < 0.15 and unet_mean_act < 0.05)
            )
        )

        if (severity_score < 0.85 and not (has_disease_hint and box_pixels > 0)) or healthy_override:
            classification = "Healthy"
            severity_score = 0.0
            confidence = min(
                0.99,
                max(
                    resnet_healthy_prob,
                    yolo_top_conf if yolo_top_label == "Healthy" else 0.0,
                    0.50 if self.resnet_model is None else 0.0,
                ),
            )
        else:
            classification = "Bacterial Leaf Blight"
            if self.resnet_model is not None:
                neural_conf = max(
                    resnet_blb_prob,
                    yolo_disease_conf if yolo_disease_label == "Bacterial Leaf Blight" else 0.0,
                )
                if has_explicit_edge_boxes and edge_label == "Bacterial Leaf Blight":
                    confidence = min(0.99, max(neural_conf, edge_conf))
                else:
                    confidence = min(0.99, neural_conf)
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            else:
                # Stage 3: 3-Class U-Net Severity Segmentation on Confirmed BLB Tiles
                stage3 = self._segment_confirmed_crops_unet(
                    img,
                    rgb,
                    confirmed,
                    max_boxes=max_unet_tiles,
                    pad_ratio=0.0,
                )
                classification = "Bacterial Leaf Blight"
                severity_score = stage3["severity_score"]
                yolo_detections = confirmed
                confidence = min(
                    0.99,
                    max(float(d.get("blb_probability", 0.0)) for d in confirmed),
                )
                unet_mean_act = stage3["unet_mean_activation"]
                label_canvas = stage3["label_canvas"]
                blb_pixels = stage3["blb_pixels"]
                healthy_leaf_pixels = stage3["healthy_leaf_pixels"]
                crops_segmented = stage3["crops_segmented"]
                hard_negative_candidate = bool(rejected_crops)

<<<<<<< HEAD
=======
        if classification != "Healthy":
            cls_idx = self.DISEASE_CLASSES.index(classification)
            lesion_boxes = self._extract_lesion_boxes(
                lesion_mask=refined_yb_mask,
                class_index=cls_idx,
                label=classification,
                confidence=confidence,
                max_boxes=16,
            )
            if not yolo_detections:
                yolo_detections = lesion_boxes
            elif lesion_boxes:
                existing_boxes = [
                    d["box"] for d in yolo_detections if isinstance(d.get("box"), list) and len(d["box"]) == 4
                ]
                for lb in lesion_boxes:
                    b = lb["box"]
                    overlap = False
                    for eb in existing_boxes:
                        ix1 = max(b[0], eb[0])
                        iy1 = max(b[1], eb[1])
                        ix2 = min(b[2], eb[2])
                        iy2 = min(b[3], eb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        b_area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                        if inter / b_area > 0.4:
                            overlap = True
                            break
                    if not overlap and len(yolo_detections) < 16:
                        yolo_detections.append(lb)
                        existing_boxes.append(b)

            if not yolo_detections and edge_boxes:
                for b in edge_boxes[:5]:
                    yolo_detections.append(
                        {
                            "class_index": cls_idx,
                            "label": classification,
                            "confidence": round(float(confidence), 4),
                            "box": [round(float(v), 2) for v in b],
                        }
                    )

>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        normalized_boxes = self._build_normalized_boxes(yolo_detections, width, height)

        mask_bytes, mask_relative_path = self._render_overlay_and_encode_mask(
            img=img,
            green_mask=(label_canvas == 1),
            yb_mask=(label_canvas == 2),
            white_mask=None,
            yolo_detections=yolo_detections,
            image_path=image_path,
        )

        recommendation = self.RECOMMENDATIONS.get(
            classification,
            "Canopy is showing discoloration. Monitor field regularly and test soil/leaf samples.",
        )
        model_used = (
            f"GridTiler ({tile_size}x{tile_size}) + ResNet-50 (4-Class) + ResNet34-UNet (3-Class)"
            if is_modern_cascade
            else f"GridTiler ({tile_size}x{tile_size}) + ResNet-50 + RiceCanopyUNet"
        )
        grid_metadata = {
            "tile_size": tile_size,
            "overlap_ratio": overlap_ratio,
            "conf_threshold": conf_threshold,
            "batch_size": batch_size,
            "max_unet_tiles": max_unet_tiles,
            "tiles_total": len(tiles),
            "batches_run": stage2.get("batches_run", 0),
        }

        return {
            "model_used": model_used,
            "classification_label": classification,
            "confidence_score": round(float(confidence), 2),
            "severity_score": severity_score,
            "treatment_recommendation": recommendation,
            "mask_relative_path": mask_relative_path,
            "mask_bytes": mask_bytes,
            "yolo_detections": yolo_detections,
            "normalized_boxes": normalized_boxes,
            "resnet_probabilities": {
                cls_name: round(float(resnet_probs[i]), 4)
                for i, cls_name in enumerate(self.DISEASE_CLASSES)
            },
<<<<<<< HEAD
            "resnet_4class_probabilities": four_class_probs,
            "unet_mean_activation": round(float(unet_mean_act), 4),
            "cascade_mode": "grid_sequential",
            "grid_metadata": grid_metadata,
            "stage1_candidates_count": len(tiles),
            "stage2_confirmed_count": len(yolo_detections),
            "stage2_rejected_count": len(rejected_crops),
            "stage3_crops_segmented": crops_segmented,
            "rejected_crops": rejected_crops,
            "hard_negative_candidate": hard_negative_candidate,
            "severity_pixels": {
                "blb_pixels": blb_pixels,
                "healthy_leaf_pixels": healthy_leaf_pixels,
=======
            "resnet_4class_probabilities": None,
            "unet_mean_activation": round(float(unet_mean_act), 4),
            "cascade_mode": "legacy_fallback",
            "sahi_metadata": sahi_metadata,
            "stage1_candidates_count": len(yolo_detections),
            "stage2_confirmed_count": len(yolo_detections) if classification != "Healthy" else 0,
            "stage2_rejected_count": 0,
            "stage3_crops_segmented": 1 if self.unet_model is not None else 0,
            "rejected_crops": [],
            "hard_negative_candidate": bool(
                edge_label in self.ACTIVE_DISEASE_CLASSES and classification == "Healthy"
            ),
            "severity_pixels": {
                "blb_pixels": total_discolored,
                "healthy_leaf_pixels": total_green,
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            },
            "processed_at": _get_now(),
            "status": "COMPLETED",
        }

    def _run_pixel_canopy_analysis(self, image_path: str, edge_detections: List[Dict] = None) -> Dict[str, Any]:
        """
        Real pixel-level canopy discoloration segmentation and dynamic severity scoring.
        Formula:
            Severity % = (Discolored BLB Canopy Pixels / Total Canopy Pixels) * 100
        Analyzes healthy green canopy vs necrotic/yellow-brown BLB discoloration.
        """
        edge_label, edge_conf, edge_boxes = self._parse_edge_detections(edge_detections)

        img = self._read_image_bgr(image_path)
        if img is None:
            suggested_class = edge_label if edge_label in self.DISEASE_CLASSES else "Healthy"
            severity_score = 15.0 if suggested_class != "Healthy" else 0.0
            return {
                "model_used": "Cloud Pipeline (Simulated Fallback)",
                "classification_label": suggested_class,
                "confidence_score": edge_conf,
                "severity_score": severity_score,
                "treatment_recommendation": self.RECOMMENDATIONS.get(suggested_class, "Monitor regularly."),
                "mask_relative_path": "",
                "mask_bytes": None,
                "processed_at": _get_now(),
                "status": "COMPLETED",
            }

        hsv_masks = self._compute_hsv_masks(img)
        yellow_brown_mask = hsv_masks["yellow_brown_mask"]
        green_mask = hsv_masks["green_mask"]

        total_green = int(np.sum(green_mask))
        total_yb = int(np.sum(yellow_brown_mask))

        box_pixels = 0
        if edge_boxes and isinstance(edge_boxes, list):
            for b in edge_boxes:
                if isinstance(b, (list, tuple)) and len(b) == 4:
                    box_w = max(0, int(round(float(b[2]))) - int(round(float(b[0]))))
                    box_h = max(0, int(round(float(b[3]))) - int(round(float(b[1]))))
                    box_pixels += (box_w * box_h)

        total_discolored = total_yb
        if box_pixels > 0 and total_discolored == 0 and edge_label in self.ACTIVE_DISEASE_CLASSES:
            total_discolored = box_pixels

        total_canopy = total_green + total_discolored
        if total_canopy <= 0:
            severity_score = 0.0
        else:
            raw_severity = (total_discolored / total_canopy) * 100.0
            severity_score = round(min(100.0, raw_severity), 2)

        if severity_score < 0.85 and not (edge_label in self.ACTIVE_DISEASE_CLASSES and box_pixels > 0):
            classification = "Healthy"
            severity_score = 0.0
            confidence = 0.96
        else:
            classification = "Bacterial Leaf Blight"
            confidence = min(0.99, max(edge_conf if edge_label == "Bacterial Leaf Blight" else 0.0, 0.78 + (severity_score / 100.0) * 0.21))

        yolo_detections: List[Dict[str, Any]] = []
        if classification != "Healthy":
            cls_idx = self.DISEASE_CLASSES.index(classification)
            yolo_detections = self._extract_lesion_boxes(
                lesion_mask=yellow_brown_mask,
                class_index=cls_idx,
                label=classification,
                confidence=confidence,
                max_boxes=16,
            )
        normalized_boxes = [
            d["norm_box"] for d in yolo_detections if isinstance(d.get("norm_box"), list)
        ]

        mask_bytes, mask_relative_path = self._render_overlay_and_encode_mask(
            img=img,
            green_mask=green_mask,
            yb_mask=yellow_brown_mask,
            white_mask=None,
            yolo_detections=yolo_detections,
            image_path=image_path,
        )

        recommendation = self.RECOMMENDATIONS.get(
            classification,
            "Canopy is showing discoloration. Monitor field regularly and test soil/leaf samples."
        )

        return {
            "model_used": "Cloud Pipeline (Pixel Canopy Discoloration Analysis + ResNet-50)",
            "classification_label": classification,
            "confidence_score": round(confidence, 2),
            "severity_score": severity_score,
            "treatment_recommendation": recommendation,
            "mask_relative_path": mask_relative_path,
            "mask_bytes": mask_bytes,
            "yolo_detections": yolo_detections,
            "normalized_boxes": normalized_boxes,
            "processed_at": _get_now(),
            "status": "COMPLETED"
        }


_pipeline_singleton: Optional["CloudInferencePipeline"] = None
_pipeline_lock = threading.Lock()


def get_inference_pipeline(
    yolo_weights: Optional[str] = None,
    unet_weights: Optional[str] = None,
    resnet_weights: Optional[str] = None,
) -> CloudInferencePipeline:
    """
    Returns a process-wide thread-safe singleton instance of CloudInferencePipeline.
    """
    global _pipeline_singleton
    if _pipeline_singleton is None:
        with _pipeline_lock:
            if _pipeline_singleton is None:
                _pipeline_singleton = CloudInferencePipeline(
                    yolo_weights=yolo_weights,
                    unet_weights=unet_weights,
                    resnet_weights=resnet_weights,
                )
    return _pipeline_singleton

