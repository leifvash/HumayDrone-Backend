"""
Evaluate cloud (and edge) predictions against technician review ground truth.

Ground truth comes from the web Detection Review workflow (CloudInferenceResult):
  * reviewed_label set                        -> that label is the truth
  * review_status VERIFIED, no override       -> the cloud AI label is confirmed correct
  * review_status REJECTED, no override,
    AI said BLB                               -> truth is Healthy (false alarm)
  * anything else (PENDING, NEEDS_INSPECTION,
    REJECTED on a Healthy AI label)           -> excluded and counted as unresolved

For unambiguous ground truth, technicians should always pick an explicit label
override (Healthy / Bacterial Leaf Blight) when reviewing a held-out test flight.

Optional end-to-end spot recall: pass a CSV of technician GPS-marked BLB spots
(columns: lat,lon[,note]). A spot counts as detected when any cloud-confirmed BLB
capture in the evaluated flights lies within --radius metres of it.

Note: every uploaded capture was triggered by the edge model, so per-photo metrics
here measure the cloud stage on edge-triggered photos. Edge misses are only visible
through spot recall.

Usage:
  python manage.py evaluate_reviews --flight 12 --flight 13
  python manage.py evaluate_reviews --flight 12 --spots blb_spots.csv --radius 3 --csv out.csv
"""

import csv
import math
from typing import Dict, Iterable, List, Optional, Tuple

from django.core.management.base import BaseCommand, CommandError

from core.models import ImageCapture

BLB = "BLB"
HEALTHY = "Healthy"


def normalize_label(raw: Optional[str]) -> Optional[str]:
    """Collapse free-text labels to the 2-class scope (BLB / Healthy)."""
    text = (raw or "").strip().lower()
    if not text:
        return None
    if "candidate" in text:
        # Edge queue label for Stage-1 triggers whose on-device verdict stayed Healthy.
        return HEALTHY
    if "blight" in text or text == "blb" or text.startswith("blb"):
        return BLB
    if "healthy" in text:
        return HEALTHY
    return None


def ground_truth(cloud) -> Tuple[Optional[str], str]:
    """Return (truth_label, reason). truth_label is None when unresolved."""
    override = normalize_label(cloud.reviewed_label)
    if override:
        return override, "override"
    ai = normalize_label(cloud.classification_label)
    status = (cloud.review_status or "PENDING").upper()
    if status == "VERIFIED" and ai:
        return ai, "verified"
    if status == "REJECTED" and ai == BLB:
        return HEALTHY, "rejected_false_alarm"
    return None, status.lower()


def binary_metrics(pairs: Iterable[Tuple[str, str]]) -> Dict[str, float]:
    """Precision/recall/F1/accuracy with BLB as the positive class. pairs = (truth, pred)."""
    tp = fp = fn = tn = 0
    for truth, pred in pairs:
        if truth == BLB and pred == BLB:
            tp += 1
        elif truth != BLB and pred == BLB:
            fp += 1
        elif truth == BLB and pred != BLB:
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": total,
        "precision": precision, "recall": recall, "f1": f1,
        "specificity": specificity, "accuracy": accuracy,
    }


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_spots(path: str) -> List[Tuple[float, float, str]]:
    spots = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            keys = {k.strip().lower(): v for k, v in row.items() if k}
            try:
                lat = float(keys.get("lat") or keys.get("latitude"))
                lon = float(keys.get("lon") or keys.get("lng") or keys.get("longitude"))
            except (TypeError, ValueError):
                continue
            spots.append((lat, lon, (keys.get("note") or "").strip()))
    return spots


class Command(BaseCommand):
    help = "Compute precision/recall/F1 of cloud and edge labels against technician review ground truth."

    def add_arguments(self, parser):
        parser.add_argument("--flight", type=int, action="append", default=[],
                            help="DroneFlight id to include (repeatable). Defaults to all flights.")
        parser.add_argument("--csv", dest="csv_path", default="",
                            help="Optional path to write per-capture rows for the paper appendix.")
        parser.add_argument("--spots", default="",
                            help="Optional CSV of technician GPS-marked BLB spots (lat,lon[,note]).")
        parser.add_argument("--radius", type=float, default=3.0,
                            help="Spot match radius in metres (default 3.0).")

    def handle(self, *args, **opts):
        qs = ImageCapture.objects.select_related("flight").order_by("flight_id", "id")
        if opts["flight"]:
            qs = qs.filter(flight_id__in=opts["flight"])

        rows = []
        unresolved: Dict[str, int] = {}
        no_cloud = 0
        for img in qs:
            cloud = getattr(img, "cloud_result", None) if _has_rel(img, "cloud_result") else None
            if cloud is None or (cloud.status or "").upper() != "COMPLETED":
                no_cloud += 1
                continue
            edge = getattr(img, "edge_result", None) if _has_rel(img, "edge_result") else None
            truth, reason = ground_truth(cloud)
            if truth is None:
                unresolved[reason] = unresolved.get(reason, 0) + 1
                continue
            rows.append({
                "image_id": img.id,
                "flight_id": img.flight_id,
                "latitude": img.latitude,
                "longitude": img.longitude,
                "truth": truth,
                "truth_source": reason,
                "cloud_pred": normalize_label(cloud.classification_label) or HEALTHY,
                "cloud_confidence": round(float(cloud.confidence_score or 0.0), 4),
                "severity_pct": round(float(cloud.severity_score or 0.0), 2),
                "edge_pred": normalize_label(edge.classification_label) if edge else "",
                "edge_confidence": round(float(edge.confidence_score), 4) if edge else "",
                "is_hard_negative": bool(cloud.is_hard_negative),
            })

        if not rows:
            raise CommandError(
                f"No reviewed, completed captures found (missing/incomplete cloud results: {no_cloud}, "
                f"unresolved reviews: {unresolved or 0}). Review captures in the web Detection Review first."
            )

        out = self.stdout
        out.write(self.style.MIGRATE_HEADING("HumayDrone held-out evaluation (positive class = BLB)"))
        out.write(f"Flights: {sorted({r['flight_id'] for r in rows})}")
        out.write(f"Evaluated captures: {len(rows)} | truth BLB: {sum(r['truth'] == BLB for r in rows)}"
                  f" | truth Healthy: {sum(r['truth'] == HEALTHY for r in rows)}")
        out.write(f"Excluded: no completed cloud result = {no_cloud}; unresolved reviews = {unresolved or 0}")

        self._report("Cloud pipeline (GridTiler + 4-class ResNet-50)",
                     [(r["truth"], r["cloud_pred"]) for r in rows])

        edge_pairs = [(r["truth"], r["edge_pred"]) for r in rows if r["edge_pred"]]
        if edge_pairs:
            self._report("Edge on-device verdict (EfficientNet-Lite HUD label)", edge_pairs)

        if opts["spots"]:
            self._spot_recall(opts["spots"], opts["radius"], rows)

        if opts["csv_path"]:
            with open(opts["csv_path"], "w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            out.write(self.style.SUCCESS(f"Per-capture rows written to {opts['csv_path']}"))

    def _report(self, title: str, pairs: List[Tuple[str, str]]):
        m = binary_metrics(pairs)
        out = self.stdout
        out.write("")
        out.write(self.style.HTTP_INFO(title))
        out.write("                 pred BLB   pred Healthy")
        out.write(f"  truth BLB      {m['tp']:>8}   {m['fn']:>12}")
        out.write(f"  truth Healthy  {m['fp']:>8}   {m['tn']:>12}")
        out.write(
            f"  n={m['n']}  precision={m['precision']:.3f}  recall={m['recall']:.3f}  "
            f"F1={m['f1']:.3f}  specificity={m['specificity']:.3f}  accuracy={m['accuracy']:.3f}"
        )

    def _spot_recall(self, path: str, radius: float, rows: List[dict]):
        try:
            spots = load_spots(path)
        except OSError as exc:
            raise CommandError(f"Cannot read spots CSV: {exc}")
        positives = [(r["latitude"], r["longitude"]) for r in rows if r["cloud_pred"] == BLB]
        hits = 0
        for lat, lon, _note in spots:
            if any(haversine_m(lat, lon, plat, plon) <= radius for plat, plon in positives):
                hits += 1
        out = self.stdout
        out.write("")
        out.write(self.style.HTTP_INFO(f"End-to-end spot recall (radius {radius:.1f} m)"))
        if spots:
            out.write(f"  detected {hits}/{len(spots)} technician-marked BLB spots "
                      f"= {hits / len(spots):.3f}")
        else:
            out.write("  no valid spots in CSV (expected columns: lat,lon[,note])")


def _has_rel(obj, name: str) -> bool:
    """True when a reverse one-to-one relation exists (avoids RelatedObjectDoesNotExist)."""
    try:
        getattr(obj, name)
        return True
    except Exception:
        return False
