"""
U-Net lesion segmentation IoU / Dice against technician-traced polygons.

For every capture with `lesion_annotations` (traced in the web "Edit with changes" tool):
  * Ground truth  = polygons rasterized at full image resolution.
  * End-to-end    = the deployed cascade (GridTiler -> 4-class ResNet-50 -> U-Net on
                    confirmed tiles). Misses by the ResNet count against IoU.
  * Segmentation  = U-Net run on every grid tile that overlaps a traced lesion,
                    ignoring the ResNet. Isolates segmentation quality.

Reports per-image IoU/Dice, the macro mean, and the micro (pixel-pooled) IoU/Dice.

Usage:
  python manage.py evaluate_masks --flight 12 --flight 13 [--csv masks.csv]
"""

import csv
from typing import List

import cv2
import numpy as np
from django.core.management.base import BaseCommand, CommandError

from core.annotations import iou_and_dice, rasterize_polygons
from core.models import CloudInferenceResult


class Command(BaseCommand):
    help = "Compute U-Net lesion IoU/Dice against technician-traced polygons."

    def add_arguments(self, parser):
        parser.add_argument("--flight", type=int, action="append", default=[],
                            help="DroneFlight id to include (repeatable). Defaults to all annotated captures.")
        parser.add_argument("--csv", dest="csv_path", default="", help="Optional per-image CSV output path.")

    def handle(self, *args, **opts):
        from inference.grid_tiler import (
            generate_grid_tiles,
            get_grid_blb_conf_threshold,
            get_grid_max_unet_tiles,
            get_grid_overlap_ratio,
            get_grid_resnet_batch_size,
            get_grid_tile_size,
        )
        from inference.pipeline import get_inference_pipeline

        qs = (
            CloudInferenceResult.objects.select_related("image")
            .exclude(lesion_annotations=[])
            .order_by("image__flight_id", "image_id")
        )
        if opts["flight"]:
            qs = qs.filter(image__flight_id__in=opts["flight"])
        results = list(qs)
        if not results:
            raise CommandError("No annotated captures found. Trace lesions with 'Edit with changes' first.")

        pipe = get_inference_pipeline()
        if pipe.resnet_model is None or pipe.unet_model is None:
            raise CommandError("ResNet-50 / U-Net weights are not loaded; cannot evaluate segmentation.")

        tile_size = get_grid_tile_size()
        rows: List[dict] = []
        pooled = {"e2e": [0, 0, 0], "seg": [0, 0, 0]}  # [intersection, pred_px, truth_px]

        for cloud in results:
            img_rec = cloud.image
            try:
                with img_rec.file.open("rb") as fh:
                    data = np.frombuffer(fh.read(), dtype=np.uint8)
                bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            except Exception as exc:  # storage/network errors should not abort the whole run
                self.stderr.write(f"Image #{img_rec.id}: cannot read file ({exc}); skipped")
                continue
            if bgr is None:
                self.stderr.write(f"Image #{img_rec.id}: undecodable image; skipped")
                continue

            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            truth = rasterize_polygons(cloud.lesion_annotations, w, h)
            tiles = generate_grid_tiles(w, h, tile_size=tile_size, overlap_ratio=get_grid_overlap_ratio())

            # End-to-end: the deployed cascade
            stage2 = pipe._classify_grid_tiles_resnet(
                rgb=rgb, tiles=tiles,
                conf_threshold=get_grid_blb_conf_threshold(),
                batch_size=get_grid_resnet_batch_size(),
            )
            confirmed = stage2["confirmed_detections"]
            e2e = pipe._segment_confirmed_crops_unet(
                bgr, rgb, confirmed, max_boxes=get_grid_max_unet_tiles(), pad_ratio=0.0
            )["label_canvas"] == 2

            # Segmentation-only: U-Net on every tile that overlaps a traced lesion
            lesion_tiles = [
                {"box": [float(x1), float(y1), float(x2), float(y2)]}
                for (x1, y1, x2, y2) in tiles
                if truth[y1:y2, x1:x2].any()
            ]
            seg = pipe._segment_confirmed_crops_unet(
                bgr, rgb, lesion_tiles, max_boxes=max(1, len(lesion_tiles)), pad_ratio=0.0
            )["label_canvas"] == 2

            e_iou, e_dice, e_int, e_p, e_t = iou_and_dice(e2e, truth)
            s_iou, s_dice, s_int, s_p, s_t = iou_and_dice(seg, truth)
            for key, (i_, p_, t_) in (("e2e", (e_int, e_p, e_t)), ("seg", (s_int, s_p, s_t))):
                pooled[key][0] += i_
                pooled[key][1] += p_
                pooled[key][2] += t_

            rows.append({
                "image_id": img_rec.id,
                "flight_id": img_rec.flight_id,
                "polygons": len(cloud.lesion_annotations),
                "truth_lesion_px": e_t,
                "resnet_confirmed_tiles": len(confirmed),
                "lesion_tiles": len(lesion_tiles),
                "e2e_iou": round(e_iou, 4),
                "e2e_dice": round(e_dice, 4),
                "seg_iou": round(s_iou, 4),
                "seg_dice": round(s_dice, 4),
            })

        if not rows:
            raise CommandError("No annotated capture could be read.")

        out = self.stdout
        out.write(self.style.MIGRATE_HEADING("U-Net lesion segmentation vs technician polygons"))
        out.write(f"{'image':>7} {'polys':>5} {'conf.tiles':>10} {'e2e IoU':>8} {'e2e Dice':>8} {'seg IoU':>8} {'seg Dice':>8}")
        for r in rows:
            out.write(
                f"{r['image_id']:>7} {r['polygons']:>5} {r['resnet_confirmed_tiles']:>10} "
                f"{r['e2e_iou']:>8.3f} {r['e2e_dice']:>8.3f} {r['seg_iou']:>8.3f} {r['seg_dice']:>8.3f}"
            )

        def _micro(key):
            inter, p_n, t_n = pooled[key]
            union = p_n + t_n - inter
            return (inter / union if union else 0.0), ((2 * inter) / (p_n + t_n) if (p_n + t_n) else 0.0)

        n = len(rows)
        for label, key in (("End-to-end (deployed cascade)", "e2e"), ("Segmentation-only (lesion tiles)", "seg")):
            m_iou = sum(r[f"{key}_iou"] for r in rows) / n
            m_dice = sum(r[f"{key}_dice"] for r in rows) / n
            u_iou, u_dice = _micro(key)
            out.write("")
            out.write(self.style.HTTP_INFO(label))
            out.write(f"  images={n}  mean IoU={m_iou:.3f}  mean Dice={m_dice:.3f}  "
                      f"pooled IoU={u_iou:.3f}  pooled Dice={u_dice:.3f}")

        if opts["csv_path"]:
            with open(opts["csv_path"], "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            out.write(self.style.SUCCESS(f"Per-image rows written to {opts['csv_path']}"))
