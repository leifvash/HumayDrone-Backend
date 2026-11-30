import io
import json
import tempfile
import uuid
import zipfile
from django.db.models import Count
from django.http import FileResponse
from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser
from django.shortcuts import get_object_or_404
from django.utils import timezone

from .auth import verify_supabase_bearer_token, verify_supabase_admin_bearer_token
from .archive import (
    delete_flight_permanently,
    is_archive_expired,
    purge_expired_archived_records,
)
from .models import (
    SurveyMission,
    DroneFlight,
    ImageCapture,
    EdgeInferenceResult,
    CloudInferenceResult,
    AnalyticsReport,
    HardNegativeSample,
)
from .serializers import (
    SurveyMissionSerializer,
    DroneFlightSerializer,
    ImageCaptureSerializer,
    CloudInferenceResultSerializer,
    AnalyticsReportSerializer,
    HardNegativeSampleSerializer,
)
from .storage import local_image_path
from inference.tasks import process_cloud_inference_task


def _apply_archived_filter(queryset, archived_param: str, is_detail_action: bool):
    if is_detail_action:
        return queryset
    mode = str(archived_param or '').strip().lower()
    if mode in ('all', '*'):
        return queryset
    if mode in ('true', '1', 'only', 'archived'):
        return queryset.filter(archived_at__isnull=False).order_by('-archived_at')
    return queryset.filter(archived_at__isnull=True)


class SurveyMissionViewSet(viewsets.ModelViewSet):
    """
    REST endpoint for the `survey_missions` table structure, supporting
    list/retrieve/create, exact lat/lng disease pinpoint extraction,
    and admin-only 30-day archive / restore / permanent deletion.
    """
    queryset = SurveyMission.objects.all().order_by('-captured_at')
    serializer_class = SurveyMissionSerializer

    def get_queryset(self):
        purge_expired_archived_records(force=False)
        queryset = super().get_queryset()
        is_detail = getattr(self, 'action', None) in ('archive', 'restore', 'permanent_delete')
        return _apply_archived_filter(
            queryset,
            self.request.query_params.get('archived'),
            is_detail,
        )

    @action(detail=True, methods=['post'])
    def archive(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        mission = self.get_object()
        now = timezone.now()
        if mission.archived_at is None:
            mission.archived_at = now
            mission.archived_by = admin_user.display_identity
            mission.save(update_fields=['archived_at', 'archived_by'])

        DroneFlight.objects.filter(
            survey_mission_id=mission.id,
            archived_at__isnull=True,
        ).update(archived_at=now, archived_by=admin_user.display_identity)

        return Response(self.get_serializer(mission).data, status=status.HTTP_200_OK)

    @action(detail=True, methods=['post'])
    def restore(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        mission = self.get_object()
        if is_archive_expired(mission.archived_at):
            purge_expired_archived_records(force=True)
            return Response(
                {"error": "Archive retention (30 days) expired; mission was permanently deleted."},
                status=status.HTTP_410_GONE,
            )

        mission.archived_at = None
        mission.archived_by = ''
        mission.save(update_fields=['archived_at', 'archived_by'])

        DroneFlight.objects.filter(survey_mission_id=mission.id).update(
            archived_at=None,
            archived_by='',
        )
        return Response(self.get_serializer(mission).data, status=status.HTTP_200_OK)

    @action(detail=True, methods=['delete', 'post'], url_path='permanent-delete')
    def permanent_delete(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        mission = self.get_object()
        mission_id = mission.id
        linked_flights = list(DroneFlight.objects.filter(survey_mission_id=mission_id))
        images_deleted = 0
        for fl in linked_flights:
            images_deleted += delete_flight_permanently(fl)
        mission.delete()
        return Response({
            "message": "Survey mission permanently deleted",
            "mission_id": str(mission_id),
            "flights_deleted": len(linked_flights),
            "images_deleted": images_deleted,
        }, status=status.HTTP_200_OK)

    @action(detail=True, methods=['get'])
    def pinpoints(self, request, pk=None):
        mission = self.get_object()
        raw_points = mission.disease_points or []
        if isinstance(raw_points, str):
            try:
                raw_points = json.loads(raw_points)
            except Exception:
                raw_points = []

        raw_boundary = mission.boundary_points or []
        if isinstance(raw_boundary, str):
            try:
                raw_boundary = json.loads(raw_boundary)
            except Exception:
                raw_boundary = []

        grouped = {}
        blb_seq = 0

        for idx, pt in enumerate(raw_points):
            if not isinstance(pt, dict):
                continue
            label_raw = str(pt.get('disease_label') or pt.get('diseaseLabel') or 'Healthy')
            label_lower = label_raw.lower()
            if 'healthy' in label_lower or 'dead' in label_lower or 'white' in label_lower:
                continue

            norm_label = 'Bacterial Leaf Blight'
            lat = float(pt.get('lat', 0.0))
            lng = float(pt.get('lng', 0.0))
            conf = float(pt.get('confidence', 0.0))
            ts = int(pt.get('timestamp', 0))

            key = f"{norm_label}:{lat:.8f},{lng:.8f}"
            if key not in grouped:
                blb_seq += 1
                code = f"BLB-{blb_seq:03d}"
                grouped[key] = {
                    "id": key,
                    "code": code,
                    "lat": lat,
                    "lng": lng,
                    "disease_label": norm_label,
                    "confidence": conf,
                    "max_confidence": conf,
                    "avg_confidence": conf,
                    "occurrences": 1,
                    "timestamp": ts,
                    "point_index": idx,
                }
            else:
                g = grouped[key]
                total_conf = g["avg_confidence"] * g["occurrences"] + conf
                g["occurrences"] += 1
                g["avg_confidence"] = total_conf / g["occurrences"]
                if conf > g["max_confidence"]:
                    g["max_confidence"] = conf
                    g["confidence"] = conf

        pinpoints = list(grouped.values())
        features = [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [p["lng"], p["lat"]],
                },
                "properties": p,
            }
            for p in pinpoints
        ]

        return Response({
            "mission_id": str(mission.id),
            "title": mission.title,
            "total_scanned_count": mission.total_scanned_count,
            "blight_count": mission.blight_count,
            "whitehead_count": 0,
            "healthy_count": mission.healthy_count,
            "average_confidence": mission.average_confidence,
            "center_lat": mission.center_lat,
            "center_lng": mission.center_lng,
            "pinpoints_count": len(pinpoints),
            "boundary_points": raw_boundary,
            "pinpoints": pinpoints,
            "geojson": {
                "type": "FeatureCollection",
                "features": features,
            },
        }, status=status.HTTP_200_OK)


class DroneFlightViewSet(viewsets.ModelViewSet):
    queryset = DroneFlight.objects.all().order_by('-start_time')
    serializer_class = DroneFlightSerializer

    def get_queryset(self):
        purge_expired_archived_records(force=False)
        queryset = super().get_queryset()
        is_detail = getattr(self, 'action', None) in ('archive', 'restore', 'permanent_delete')
        queryset = _apply_archived_filter(
            queryset,
            self.request.query_params.get('archived'),
            is_detail,
        )
        farm_uuid = _parse_optional_uuid(self.request.query_params.get('farm_id'))
        if farm_uuid is not None:
            queryset = queryset.filter(farm_id=farm_uuid)
        survey_uuid = _parse_optional_uuid(self.request.query_params.get('survey_mission_id'))
        if survey_uuid is not None:
            queryset = queryset.filter(survey_mission_id=survey_uuid)
        return queryset

    @action(detail=True, methods=['post'])
    def archive(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        flight = self.get_object()
        now = timezone.now()
        if flight.archived_at is None:
            flight.archived_at = now
            flight.archived_by = admin_user.display_identity
            flight.save(update_fields=['archived_at', 'archived_by'])

        if flight.survey_mission_id:
            SurveyMission.objects.filter(
                id=flight.survey_mission_id,
                archived_at__isnull=True,
            ).update(archived_at=now, archived_by=admin_user.display_identity)

        return Response(self.get_serializer(flight).data, status=status.HTTP_200_OK)

    @action(detail=True, methods=['post'])
    def restore(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        flight = self.get_object()
        if is_archive_expired(flight.archived_at):
            purge_expired_archived_records(force=True)
            return Response(
                {"error": "Archive retention (30 days) expired; flight was permanently deleted."},
                status=status.HTTP_410_GONE,
            )

        flight.archived_at = None
        flight.archived_by = ''
        flight.save(update_fields=['archived_at', 'archived_by'])

        if flight.survey_mission_id:
            SurveyMission.objects.filter(id=flight.survey_mission_id).update(
                archived_at=None,
                archived_by='',
            )

        return Response(self.get_serializer(flight).data, status=status.HTTP_200_OK)

    @action(detail=True, methods=['delete', 'post'], url_path='permanent-delete')
    def permanent_delete(self, request, pk=None):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        flight = self.get_object()
        flight_id = flight.id
        mission_id = flight.survey_mission_id
        images_deleted = delete_flight_permanently(flight)
        surveys_deleted = 0
        if mission_id:
            surveys_deleted, _ = SurveyMission.objects.filter(id=mission_id).delete()

        return Response({
            "message": "Drone flight permanently deleted",
            "flight_id": flight_id,
            "images_deleted": images_deleted,
            "surveys_deleted": surveys_deleted,
        }, status=status.HTTP_200_OK)

    @action(detail=False, methods=['post'], url_path='sync-mission-archive')
    def sync_mission_archive(self, request):
        admin_user, auth_err, http_status = verify_supabase_admin_bearer_token(request)
        if admin_user is None:
            return Response({"error": auth_err}, status=http_status)

        mission_uuid = _parse_optional_uuid(request.data.get('survey_mission_id'))
        if mission_uuid is None:
            return Response(
                {"error": "Valid survey_mission_id UUID is required."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        action_name = str(request.data.get('action') or '').strip().lower()
        if action_name not in ('archive', 'restore', 'permanent_delete'):
            return Response(
                {"error": "action must be one of: archive, restore, permanent_delete."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        matching_flights = list(DroneFlight.objects.filter(survey_mission_id=mission_uuid))
        if action_name == 'archive':
            now = timezone.now()
            flights_updated = DroneFlight.objects.filter(
                survey_mission_id=mission_uuid,
                archived_at__isnull=True,
            ).update(archived_at=now, archived_by=admin_user.display_identity)
            surveys_updated = SurveyMission.objects.filter(
                id=mission_uuid,
                archived_at__isnull=True,
            ).update(archived_at=now, archived_by=admin_user.display_identity)
            return Response({
                "action": "archive",
                "survey_mission_id": str(mission_uuid),
                "flights_updated": flights_updated,
                "surveys_updated": surveys_updated,
            }, status=status.HTTP_200_OK)

        if action_name == 'restore':
            if any(is_archive_expired(fl.archived_at) for fl in matching_flights):
                purge_expired_archived_records(force=True)
                return Response(
                    {"error": "Archive retention (30 days) expired; linked flights were permanently deleted."},
                    status=status.HTTP_410_GONE,
                )
            flights_updated = DroneFlight.objects.filter(
                survey_mission_id=mission_uuid,
            ).update(archived_at=None, archived_by='')
            surveys_updated = SurveyMission.objects.filter(id=mission_uuid).update(
                archived_at=None,
                archived_by='',
            )
            return Response({
                "action": "restore",
                "survey_mission_id": str(mission_uuid),
                "flights_updated": flights_updated,
                "surveys_updated": surveys_updated,
            }, status=status.HTTP_200_OK)

        images_deleted = 0
        for fl in matching_flights:
            images_deleted += delete_flight_permanently(fl)
        surveys_deleted, _ = SurveyMission.objects.filter(id=mission_uuid).delete()
        return Response({
            "action": "permanent_delete",
            "survey_mission_id": str(mission_uuid),
            "flights_deleted": len(matching_flights),
            "images_deleted": images_deleted,
            "surveys_deleted": surveys_deleted,
        }, status=status.HTTP_200_OK)


_VALID_DIAGNOSTIC_LABELS = {
    "healthy": "Healthy",
    "blb": "Bacterial Leaf Blight",
    "blight": "Bacterial Leaf Blight",
    "bacterial leaf blight": "Bacterial Leaf Blight",
    "bacterial_leaf_blight": "Bacterial Leaf Blight",
}


def _normalize_review_label(raw_label: str):
    if raw_label is None:
        return None
    cleaned = str(raw_label).strip()
    if not cleaned:
        return ""
    return _VALID_DIAGNOSTIC_LABELS.get(cleaned.lower())


MAX_LESION_POLYGONS = 50
MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 500


def _validate_lesion_annotations(raw):
    """
    Validates technician lesion polygons sent by the web annotator.
    Expected: [{"label": "BLB_Lesion", "points": [[x, y], ...]}] with normalized 0..1 coords.
    Returns (clean_polygons, error_message).
    """
    import math

    if raw is None:
        return [], None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return None, "lesion_annotations must be a JSON list of polygons."
    if not isinstance(raw, list):
        return None, "lesion_annotations must be a list of polygons."
    if len(raw) > MAX_LESION_POLYGONS:
        return None, f"Too many lesion polygons (max {MAX_LESION_POLYGONS})."

    clean = []
    for idx, poly in enumerate(raw):
        points = poly.get('points') if isinstance(poly, dict) else None
        if not isinstance(points, list) or not (MIN_POLYGON_POINTS <= len(points) <= MAX_POLYGON_POINTS):
            return None, (
                f"Polygon #{idx + 1} needs {MIN_POLYGON_POINTS}-{MAX_POLYGON_POINTS} points."
            )
        clean_points = []
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                return None, f"Polygon #{idx + 1} has a malformed point."
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                return None, f"Polygon #{idx + 1} has a non-numeric point."
            if not (math.isfinite(x) and math.isfinite(y)) or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                return None, f"Polygon #{idx + 1} has a point outside the image (coords must be 0..1)."
            clean_points.append([round(x, 6), round(y, 6)])
        clean.append({'label': 'BLB_Lesion', 'points': clean_points})
    return clean, None


def _extract_dji_metadata_from_path(file_path: str):
    """
    Extracts DJI XMP `drone-dji:RelativeAltitude` (height above takeoff point, AGL)
    and EXIF GPS (latitude, longitude) from a saved DJI JPEG file if available.
    Does NOT substitute EXIF GPSAltitude (MSL elevation) as AGL height.
    """
    import os
    import re
    rel_alt = None
    lat = None
    lon = None
    if not file_path or not os.path.exists(file_path):
        return lat, lon, rel_alt
    try:
        with open(file_path, "rb") as f:
            head = f.read(131072)
        match = re.search(
            rb'(?:drone-dji:RelativeAltitude="([+-]?\d+(?:\.\d+)?)"|<drone-dji:RelativeAltitude>\s*([+-]?\d+(?:\.\d+)?)\s*</drone-dji:RelativeAltitude>)',
            head,
        )
        if match:
            raw_alt = match.group(1) or match.group(2)
            rel_alt = round(max(0.0, float(raw_alt.decode("ascii"))), 2)
    except Exception:
        pass
    try:
        from PIL import Image, ExifTags
        with Image.open(file_path) as img:
            exif = getattr(img, "_getexif", lambda: None)()
            if exif:
                gps_info = None
                for tag, val in exif.items():
                    if ExifTags.TAGS.get(tag, str(tag)) == "GPSInfo":
                        gps_info = val
                        break
                if gps_info:
                    def _dms(dms, ref):
                        dd = float(dms[0]) + (float(dms[1]) / 60.0) + (float(dms[2]) / 3600.0)
                        return -dd if ref in ("S", "W") else dd
                    if 2 in gps_info and 1 in gps_info:
                        lat = round(_dms(gps_info[2], gps_info[1]), 7)
                    if 4 in gps_info and 3 in gps_info:
                        lon = round(_dms(gps_info[4], gps_info[3]), 7)
    except Exception:
        pass
    return lat, lon, rel_alt


def _refine_image_metadata_from_storage(image_record: ImageCapture, update_coords: bool = False):
    """
    Safely inspects an ImageCapture file (supporting remote Supabase Storage)
    to extract DJI takeoff-relative altitude (`xmp_rel_alt >= 0`) and missing GPS coords.
    """
    try:
        with local_image_path(image_record.file) as path:
            if not path:
                return
            exif_lat, exif_lon, xmp_rel_alt = _extract_dji_metadata_from_path(path)
        updated_fields = []
        if xmp_rel_alt is not None and xmp_rel_alt >= 0.0 and image_record.altitude != xmp_rel_alt:
            image_record.altitude = xmp_rel_alt
            updated_fields.append('altitude')
        if update_coords and (image_record.latitude == 0.0 or image_record.longitude == 0.0) and exif_lat and exif_lon:
            image_record.latitude = exif_lat
            image_record.longitude = exif_lon
            updated_fields.extend(['latitude', 'longitude'])
        if updated_fields:
            image_record.save(update_fields=updated_fields)
    except Exception:
        pass


def _parse_optional_uuid(raw_value):
    if not raw_value:
        return None
    try:
        return uuid.UUID(str(raw_value).strip())
    except (ValueError, TypeError):
        return None


class ImageUploadAndInferView(APIView):
    """
    Ingests an aerial drone image along with its GPS metadata and edge inference data.
    Dispatches multi-model inference to a Celery background worker for non-blocking processing.
    """
    parser_classes = [MultiPartParser, FormParser, JSONParser]

    def post(self, request, *args, **kwargs):
        flight_id = request.data.get('flight_id')
        if not flight_id:
            return Response({"error": "flight_id is required"}, status=status.HTTP_400_BAD_REQUEST)

        survey_mission_uuid = _parse_optional_uuid(request.data.get('survey_mission_id'))
        farm_uuid = _parse_optional_uuid(request.data.get('farm_id'))
        farm_name = str(request.data.get('farm_name') or '').strip()[:255]
        flight_title = str(request.data.get('flight_title') or '').strip()[:200]
        default_title = flight_title or (
            f"[{farm_name}] Mission #{flight_id}" if farm_name else f"Field Mission #{flight_id}"
        )

        # Support offline-generated flight IDs by automatically finding or registering the flight session
        flight = DroneFlight.objects.filter(id=flight_id).first()
        if not flight:
            try:
                flight = DroneFlight.objects.create(
                    id=int(flight_id),
                    title=default_title,
                    survey_mission_id=survey_mission_uuid,
                    farm_id=farm_uuid,
                    farm_name=farm_name,
                )
            except Exception:
                flight = DroneFlight.objects.create(
                    title=default_title,
                    survey_mission_id=survey_mission_uuid,
                    farm_id=farm_uuid,
                    farm_name=farm_name,
                )
        else:
            updated_flight_fields = []
            if survey_mission_uuid and not flight.survey_mission_id:
                flight.survey_mission_id = survey_mission_uuid
                updated_flight_fields.append('survey_mission_id')
            if farm_uuid and not flight.farm_id:
                flight.farm_id = farm_uuid
                updated_flight_fields.append('farm_id')
            if farm_name and not flight.farm_name:
                flight.farm_name = farm_name
                updated_flight_fields.append('farm_name')
            if updated_flight_fields:
                flight.save(update_fields=updated_flight_fields)

        file = request.FILES.get('file')
        if not file:
            return Response({"error": "Image file is required"}, status=status.HTTP_400_BAD_REQUEST)

        def _safe_float(val, default):
            if val is None or (isinstance(val, str) and not val.strip()):
                return default
            try:
                return float(val)
            except (ValueError, TypeError):
                return default

        lat = _safe_float(request.data.get('latitude'), 0.0)
        lon = _safe_float(request.data.get('longitude'), 0.0)
        alt = _safe_float(request.data.get('altitude'), None)

        # 1. Save Image Capture record
        image_record = ImageCapture.objects.create(
            flight=flight,
            latitude=lat,
            longitude=lon,
            altitude=alt,
            file=file
        )

        # Auto-refine altitude (AGL) and GPS from DJI XMP/EXIF headers if present
        _refine_image_metadata_from_storage(image_record, update_coords=True)

        # 2. Parse Edge Inference Detections if provided
        edge_raw = request.data.get('edge_detections')
        edge_data = []
        if edge_raw:
            try:
                parsed = json.loads(edge_raw) if isinstance(edge_raw, str) else edge_raw
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    edge_data = [item for item in parsed if isinstance(item, dict)]

                if edge_data:
                    first = edge_data[0]
                    boxes_raw = first.get('boxes') or first.get('bounding_boxes') or []
                    boxes = boxes_raw if isinstance(boxes_raw, list) else []
                    EdgeInferenceResult.objects.create(
                        image=image_record,
                        model_used=str(first.get('model_used') or 'YOLOv8-Tiny'),
                        bounding_boxes=boxes,
                        classification_label=str(
                            first.get('classification_label') or first.get('label') or 'Uncertain'
                        ),
                        confidence_score=_safe_float(
                            first.get('confidence_score', first.get('confidence')), 0.0
                        )
                    )
            except Exception:
                edge_data = []

        # 3. Create initial PENDING CloudInferenceResult
        cloud_record = CloudInferenceResult.objects.create(
            image=image_record,
            status='PENDING'
        )

        # 4. Dispatch Asynchronous Celery Worker Task
        task = process_cloud_inference_task.delay(image_record.id, edge_data)

        # Return 202 Accepted with immediate task receipt
        return Response({
            "message": "Image accepted for processing",
            "image_id": image_record.id,
            "task_id": task.id,
            "status": "PENDING"
        }, status=status.HTTP_202_ACCEPTED)


class ImageDetailView(APIView):
    """
    Check real-time processing status of an uploaded image and its inference results.
    """
    def get(self, request, image_id, *args, **kwargs):
        image = get_object_or_404(ImageCapture, id=image_id)
        serializer = ImageCaptureSerializer(image)
        return Response(serializer.data, status=status.HTTP_200_OK)


class ImageListView(APIView):
    """
    Lists uploaded drone image captures with their edge and cloud inference results.
    Supports optional ?flight_id=<id> and ?farm_id=<uuid> filtering for the Web Dashboard.
    Excludes images belonging to archived flights unless ?include_archived=true.
    """
    def get(self, request, *args, **kwargs):
        purge_expired_archived_records(force=False)
        queryset = ImageCapture.objects.select_related(
            'flight', 'edge_result', 'cloud_result'
        ).order_by('-timestamp')
        include_archived = str(request.query_params.get('include_archived') or '').strip().lower() in ('true', '1', 'yes')
        if not include_archived:
            queryset = queryset.filter(flight__archived_at__isnull=True)
        flight_id = request.query_params.get('flight_id')
        if flight_id:
            queryset = queryset.filter(flight_id=flight_id)
        farm_uuid = _parse_optional_uuid(request.query_params.get('farm_id'))
        if farm_uuid is not None:
            queryset = queryset.filter(flight__farm_id=farm_uuid)
        serializer = ImageCaptureSerializer(queryset, many=True)
        return Response(serializer.data, status=status.HTTP_200_OK)


class ImageRetryInferenceView(APIView):
    """
    Re-runs the cloud inference pipeline on an existing ImageCapture record.
    Used by the Web Dashboard's Upload & Processing Queue retry action.
    """
    def post(self, request, image_id, *args, **kwargs):
        image = get_object_or_404(ImageCapture, id=image_id)
        _refine_image_metadata_from_storage(image, update_coords=False)
        edge = getattr(image, 'edge_result', None)
        edge_data = []
        if edge and edge.model_used not in ('yolov8n_rice.tflite', 'grid_resnet50_4class'):
            edge_data = [{
                "label": edge.classification_label,
                "confidence": edge.confidence_score,
                "boxes": edge.bounding_boxes,
                "model_used": edge.model_used,
            }]
        task = process_cloud_inference_task.delay(image.id, edge_data)
        image.refresh_from_db()
        serializer = ImageCaptureSerializer(image)
        return Response({
            "message": "Inference re-executed",
            "task_id": getattr(task, 'id', 'eager-sync'),
            "image": serializer.data
        }, status=status.HTTP_200_OK)


def _compute_and_store_flight_report(flight: DroneFlight) -> AnalyticsReport:
    """
    Computes diagnostic statistics and GeoJSON severity map for a flight, honoring
    technician verification statuses (`VERIFIED`, `NEEDS_INSPECTION`, `REJECTED`),
    corrected labels, and diagnostic field notes.
    """
    images = ImageCapture.objects.filter(flight=flight).select_related('cloud_result', 'edge_result').order_by('-timestamp')

    total_images = images.count()
    active_images = 0
    disease_counts = {}
    review_breakdown = {
        "PENDING": 0,
        "VERIFIED": 0,
        "NEEDS_INSPECTION": 0,
        "REJECTED": 0,
    }
    verified_findings = []
    inspection_checklist = []
    total_severity = 0.0
    geojson_features = []

    for img in images:
        cloud = getattr(img, 'cloud_result', None)
        edge = getattr(img, 'edge_result', None)

        review_status = (cloud.review_status if cloud else None) or 'PENDING'
        if review_status not in review_breakdown:
            review_status = 'PENDING'
        review_breakdown[review_status] += 1

        reviewed_label = (cloud.reviewed_label if cloud else '') or ''
        ai_label = cloud.classification_label if (cloud and cloud.classification_label) else (
            edge.classification_label if edge else "Unprocessed"
        )
        effective_label = reviewed_label or ai_label
        severity = cloud.severity_score if cloud else 0.0
        confidence = cloud.confidence_score if (cloud and cloud.confidence_score) else (
            edge.confidence_score if edge else 0.0
        )
        review_notes = (cloud.review_notes if cloud else '') or ''
        boxes = list(edge.bounding_boxes) if (edge and isinstance(edge.bounding_boxes, list)) else []

        if review_status != 'REJECTED':
            active_images += 1
            disease_counts[effective_label] = disease_counts.get(effective_label, 0) + 1
            total_severity += severity
            geojson_features.append({
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [img.longitude, img.latitude]
                },
                "properties": {
                    "image_id": img.id,
                    "timestamp": img.timestamp.isoformat() if img.timestamp else None,
                    "altitude": img.altitude,
                    "disease": effective_label,
                    "ai_disease": ai_label,
                    "confidence": confidence,
                    "severity": severity,
                    "status": cloud.status if cloud else "PENDING",
                    "model_used": cloud.model_used if cloud else "YOLOv8-Tiny",
                    "recommendation": cloud.treatment_recommendation if cloud else "",
                    "image_url": img.file.url if img.file else None,
                    "segmentation_mask": cloud.segmentation_mask.url if (cloud and cloud.segmentation_mask) else None,
                    "review_status": review_status,
                    "review_notes": review_notes,
                    "reviewed_label": reviewed_label,
                    "reviewed_by": (cloud.reviewed_by if cloud else '') or '',
                    "reviewed_at": cloud.reviewed_at.isoformat() if (cloud and cloud.reviewed_at) else None,
                    "boxes_count": len(boxes),
                }
            })

        entry_summary = {
            "image_id": img.id,
            "timestamp": img.timestamp.isoformat() if img.timestamp else None,
            "latitude": img.latitude,
            "longitude": img.longitude,
            "altitude": img.altitude,
            "label": effective_label,
            "effective_label": effective_label,
            "ai_label": ai_label,
            "severity": severity,
            "confidence": confidence,
            "boxes_count": len(boxes),
            "review_status": review_status,
            "review_notes": review_notes,
            "reviewed_by": (cloud.reviewed_by if cloud else '') or '',
            "reviewed_at": cloud.reviewed_at.isoformat() if (cloud and cloud.reviewed_at) else None,
            "recommendation": cloud.treatment_recommendation if cloud else "",
        }
        if review_status == 'VERIFIED':
            verified_findings.append(entry_summary)
        elif review_status == 'NEEDS_INSPECTION':
            inspection_checklist.append(entry_summary)

    avg_severity = (total_severity / active_images) if active_images > 0 else 0.0

    summary_stats = {
        "total_images_analyzed": active_images,
        "total_images_captured": total_images,
        "rejected_count": review_breakdown["REJECTED"],
        "average_severity_percentage": round(avg_severity, 2),
        "disease_breakdown": disease_counts,
        "review_breakdown": review_breakdown,
        "verified_findings": verified_findings,
        "inspection_checklist": inspection_checklist,
    }

    geojson_map = {
        "type": "FeatureCollection",
        "features": geojson_features
    }

    blb_count = disease_counts.get("Bacterial Leaf Blight", 0)
    advice_parts = []
    if blb_count > 0:
        advice_parts.append(
            f"{blb_count} capture(s) flagged Bacterial Leaf Blight — inspect leaf lesions, improve paddy drainage, and schedule copper-based bactericide only on confirmed plots."
        )
    if inspection_checklist:
        advice_parts.append(
            f"{len(inspection_checklist)} capture(s) marked Needs Field Inspection require ground validation prior to treatment."
        )
    if not advice_parts:
        advice_parts.append(
            "All non-rejected captures indicate healthy canopy conditions with minimal discoloration."
            if active_images > 0
            else "No active analyzed captures yet for this flight."
        )

    report, _ = AnalyticsReport.objects.update_or_create(
        flight=flight,
        defaults={
            "summary_statistics": summary_stats,
            "severity_map": geojson_map,
            "recommendations": " ".join(advice_parts),
        }
    )
    return report


class ImageReviewView(APIView):
    """
    Persists technician detection verification status (`PENDING`, `VERIFIED`,
    `NEEDS_INSPECTION`, `REJECTED`), diagnostic notes, and optional 2-class label override.
    Requires a valid Supabase Bearer JWT (`Authorization: Bearer <token>`).
    """
    def patch(self, request, image_id, *args, **kwargs):
        verified_user, auth_err = verify_supabase_bearer_token(request)
        if verified_user is None:
            return Response({"error": auth_err}, status=status.HTTP_401_UNAUTHORIZED)

        image = get_object_or_404(ImageCapture, id=image_id)
        cloud_result, _ = CloudInferenceResult.objects.get_or_create(
            image=image,
            defaults={'status': 'PENDING'},
        )

        valid_statuses = {choice[0] for choice in CloudInferenceResult.REVIEW_STATUS_CHOICES}
        if 'review_status' in request.data:
            req_status = str(request.data.get('review_status') or '').strip().upper()
            if req_status not in valid_statuses:
                return Response(
                    {"error": f"Invalid review_status '{req_status}'. Allowed: {sorted(valid_statuses)}"},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            cloud_result.review_status = req_status

        if 'review_notes' in request.data:
            notes = request.data.get('review_notes')
            cloud_result.review_notes = '' if notes is None else str(notes).strip()

        if 'reviewed_label' in request.data:
            raw_lbl = request.data.get('reviewed_label')
            norm_lbl = _normalize_review_label('' if raw_lbl is None else str(raw_lbl))
            if norm_lbl is None:
                return Response(
                    {"error": "Invalid reviewed_label. Allowed: Healthy, Bacterial Leaf Blight, or empty string."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            cloud_result.reviewed_label = norm_lbl

        update_fields = [
            'review_status',
            'review_notes',
            'reviewed_label',
            'reviewed_by',
            'reviewed_at',
        ]
        now = timezone.now()
        if 'lesion_annotations' in request.data:
            polygons, ann_err = _validate_lesion_annotations(request.data.get('lesion_annotations'))
            if ann_err:
                return Response({"error": ann_err}, status=status.HTTP_400_BAD_REQUEST)
            cloud_result.lesion_annotations = polygons
            cloud_result.annotated_by = verified_user.display_identity if polygons else ''
            cloud_result.annotated_at = now if polygons else None
            # Traced lesions are positive ground truth unless the technician said otherwise.
            if polygons and 'reviewed_label' not in request.data:
                cloud_result.reviewed_label = 'Bacterial Leaf Blight'
            update_fields += ['lesion_annotations', 'annotated_by', 'annotated_at']

        # Keep ground truth self-consistent for evaluation and retraining exports:
        #  * REJECTED means "false alarm" -> the capture is Healthy.
        #  * A Healthy capture cannot carry BLB lesion outlines.
        polygons_sent = bool(request.data.get('lesion_annotations')) if 'lesion_annotations' in request.data else False
        if cloud_result.review_status == 'REJECTED':
            if polygons_sent:
                return Response(
                    {"error": "A rejected (false alarm) capture cannot have BLB lesion outlines."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            cloud_result.reviewed_label = 'Healthy'
        cleared_annotations = 0
        if cloud_result.reviewed_label == 'Healthy' and cloud_result.lesion_annotations:
            if polygons_sent:
                return Response(
                    {"error": "BLB lesion outlines require the label 'Bacterial Leaf Blight', not 'Healthy'."},
                    status=status.HTTP_400_BAD_REQUEST,
                )
            cleared_annotations = len(cloud_result.lesion_annotations)
            cloud_result.lesion_annotations = []
            cloud_result.annotated_by = ''
            cloud_result.annotated_at = None
            for field in ('lesion_annotations', 'annotated_by', 'annotated_at'):
                if field not in update_fields:
                    update_fields.append(field)

        cloud_result.reviewed_by = verified_user.display_identity
        cloud_result.reviewed_at = now
        cloud_result.save(update_fields=update_fields)

        if hasattr(image.flight, 'report'):
            _compute_and_store_flight_report(image.flight)

        image.refresh_from_db()
        return Response({
            "message": "Detection review updated",
            "image": ImageCaptureSerializer(image).data,
            "cleared_lesion_annotations": cleared_annotations,
        }, status=status.HTTP_200_OK)


class FlightAnalyticsReportView(APIView):
    """
    Returns or computes the aggregate Analytics Report and GeoJSON for a flight.
    """
    def get(self, request, flight_id, *args, **kwargs):
        flight = get_object_or_404(DroneFlight, id=flight_id)
        report = _compute_and_store_flight_report(flight)
        serializer = AnalyticsReportSerializer(report)
        return Response(serializer.data, status=status.HTTP_200_OK)


def _parse_int_query(raw_val, default: int, min_val: int, max_val: int) -> int:
    if raw_val is None or str(raw_val).strip() == '':
        return default
    try:
        parsed = int(str(raw_val).strip())
        return max(min_val, min(max_val, parsed))
    except (ValueError, TypeError):
        return default


def _parse_bool_query(raw_val, default: bool) -> bool:
    if raw_val is None or str(raw_val).strip() == '':
        return default
    lower = str(raw_val).strip().lower()
    if lower in ('true', '1', 'yes'):
        return True
    if lower in ('false', '0', 'no'):
        return False
    return default


class HardNegativeListView(APIView):
    """
    Returns summary statistics and recent crops captured by the Hard-Negative Flywheel.
    Supports optional `resnet_class`, `exported`, `flight_id`, and `limit` query params.
    """
    def get(self, request, *args, **kwargs):
        base_qs = HardNegativeSample.objects.select_related('flight', 'image').order_by('-created_at')

        flight_id = request.query_params.get('flight_id')
        if flight_id:
            try:
                base_qs = base_qs.filter(flight_id=int(flight_id))
            except (ValueError, TypeError):
                pass

        counts_by_class = {
            'Healthy_Canopy': 0,
            'Dead_Lower_Leaves': 0,
            'Glare_Water_Soil': 0,
        }
        for row in base_qs.order_by().values('resnet_class').annotate(cnt=Count('id')):
            cls_name = row.get('resnet_class')
            if cls_name in counts_by_class:
                counts_by_class[cls_name] = int(row['cnt'])

        total_count = base_qs.count()
        unexported_count = base_qs.filter(exported=False).count()

        filtered_qs = base_qs
        resnet_class = str(request.query_params.get('resnet_class') or '').strip()
        if resnet_class:
            filtered_qs = filtered_qs.filter(resnet_class=resnet_class)

        exported_param = request.query_params.get('exported')
        if exported_param is not None and str(exported_param).strip() != '':
            filtered_qs = filtered_qs.filter(exported=_parse_bool_query(exported_param, False))

        limit = _parse_int_query(request.query_params.get('limit'), default=50, min_val=1, max_val=500)
        samples = list(filtered_qs[:limit])
        serializer = HardNegativeSampleSerializer(samples, many=True, context={'request': request})

        return Response(
            {
                'total_count': total_count,
                'unexported_count': unexported_count,
                'counts_by_class': counts_by_class,
                'samples': serializer.data,
            },
            status=status.HTTP_200_OK,
        )


def _make_hard_negative_annotation_filter(samples):
    """
    Returns `overlaps(sample) -> bool`: True when a hard-negative crop overlaps a
    technician-traced BLB lesion on the same capture (or when that cannot be verified),
    so contradictory "not BLB" crops never reach the retraining export.
    Only captures that actually carry annotations are opened, once each.
    """
    from PIL import Image as PILImage
    from .annotations import box_overlaps_mask, rasterize_polygons

    image_ids = {s.image_id for s in samples}
    annotated = {
        c.image_id: c.lesion_annotations
        for c in CloudInferenceResult.objects.filter(image_id__in=image_ids)
        .exclude(lesion_annotations=[])
        .only('image_id', 'lesion_annotations')
    }
    mask_cache = {}

    def _mask_for(sample):
        if sample.image_id not in mask_cache:
            mask = None
            try:
                with sample.image.file.open('rb') as f:
                    with PILImage.open(f) as pil:
                        width, height = pil.size
                mask = rasterize_polygons(annotated[sample.image_id], width, height)
            except Exception:
                mask = None  # unreadable capture -> treat as overlapping (conservative)
            mask_cache[sample.image_id] = mask
        return mask_cache[sample.image_id]

    def overlaps(sample) -> bool:
        if sample.image_id not in annotated:
            return False
        mask = _mask_for(sample)
        if mask is None:
            return True
        return box_overlaps_mask(mask, sample.bounding_box)

    return overlaps


class HardNegativeExportView(APIView):
    """
    Streams a memory-bounded SpooledTemporaryFile ZIP archive of hard-negative crops
    formatted directly for `ml-training/assemble_hybrid_dataset.py --import-hard-negatives`.
    """
    def get(self, request, *args, **kwargs):
        limit = _parse_int_query(request.query_params.get('limit'), default=200, min_val=1, max_val=1000)
        only_unexported = _parse_bool_query(request.query_params.get('only_unexported'), default=False)
        mark_exported = _parse_bool_query(request.query_params.get('mark_exported'), default=True)

        qs = HardNegativeSample.objects.select_related('image', 'flight').order_by('-created_at')
        resnet_class = str(request.query_params.get('resnet_class') or '').strip()
        if resnet_class:
            qs = qs.filter(resnet_class=resnet_class)

        flight_id = request.query_params.get('flight_id')
        if flight_id:
            try:
                qs = qs.filter(flight_id=int(flight_id))
            except (ValueError, TypeError):
                pass

        if only_unexported:
            qs = qs.filter(exported=False)

        samples = list(qs[:limit])
        now = timezone.now()
        stamp = now.strftime('%Y%m%d_%H%M%S')
        overlaps_annotation = _make_hard_negative_annotation_filter(samples)

        # Spill to disk once archive exceeds 10 MB so Render workers never OOM
        spool = tempfile.SpooledTemporaryFile(max_size=10 * 1024 * 1024, mode='w+b')
        try:
            manifest_samples = []
            exported_ids = []
            skipped_overlap_ids = []
            counts_by_class = {
                'Healthy_Canopy': 0,
                'Dead_Lower_Leaves': 0,
                'Glare_Water_Soil': 0,
            }

            with zipfile.ZipFile(spool, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
                for sample in samples:
                    if not sample.crop_file or not getattr(sample.crop_file, 'name', None):
                        continue
                    # Never export a "not BLB" crop that a technician outlined as BLB.
                    if overlaps_annotation(sample):
                        skipped_overlap_ids.append(sample.id)
                        continue
                    try:
                        with sample.crop_file.open('rb') as f:
                            raw_bytes = f.read()
                    except Exception:
                        continue
                    if not raw_bytes:
                        continue

                    if sample.source_trigger == 'edge_false_positive':
                        arc_path = f"yolo_negatives/hn_{sample.id}_img{sample.image_id}.jpg"
                    else:
                        arc_path = f"resnet/{sample.resnet_class}/hn_{sample.id}_img{sample.image_id}.jpg"

                    zf.writestr(arc_path, raw_bytes)
                    exported_ids.append(sample.id)
                    if sample.resnet_class in counts_by_class:
                        counts_by_class[sample.resnet_class] += 1

                    manifest_samples.append({
                        'id': sample.id,
                        'image_id': sample.image_id,
                        'flight_id': sample.flight_id,
                        'archive_path': arc_path,
                        'resnet_class': sample.resnet_class,
                        'resnet_confidence': round(float(sample.resnet_confidence), 4),
                        'yolo_confidence': round(float(sample.yolo_confidence), 4),
                        'bounding_box': sample.bounding_box,
                        'source_trigger': sample.source_trigger,
                        'created_at': sample.created_at.isoformat() if sample.created_at else None,
                    })

                manifest = {
                    'exported_at': now.isoformat(),
                    'total_samples': len(manifest_samples),
                    'limit': limit,
                    'counts_by_class': counts_by_class,
                    'samples': manifest_samples,
                    'skipped_overlapping_annotations': len(skipped_overlap_ids),
                    'skipped_sample_ids': skipped_overlap_ids,
                }
                zf.writestr('manifest.json', json.dumps(manifest, indent=2))

            if mark_exported and exported_ids:
                HardNegativeSample.objects.filter(id__in=exported_ids).update(
                    exported=True,
                    exported_at=now,
                )

            spool.seek(0)
            return FileResponse(
                spool,
                as_attachment=True,
                filename=f"humaydrone_hard_negatives_{stamp}.zip",
                content_type='application/zip',
            )
        except Exception:
            spool.close()
            raise


class AnnotationExportView(APIView):
    """
    Exports technician lesion polygons as a COCO instance-segmentation dataset ZIP:
      images/img_<id>.jpg + annotations_coco.json (category `BLB_Lesion`).
    COCO imports into CVAT / Roboflow / Ultralytics, and converts to U-Net masks,
    YOLO boxes, or ResNet tile labels for retraining.
    Requires a valid Supabase Bearer JWT. Optional `flight_id` and `limit` query params.
    """
    def get(self, request, *args, **kwargs):
        from PIL import Image as PILImage
        from .annotations import COCO_CATEGORY_ID, COCO_CATEGORY_NAME, coco_annotations_for_capture

        verified_user, auth_err = verify_supabase_bearer_token(request)
        if verified_user is None:
            return Response({"error": auth_err}, status=status.HTTP_401_UNAUTHORIZED)

        limit = _parse_int_query(request.query_params.get('limit'), default=200, min_val=1, max_val=1000)
        qs = (
            CloudInferenceResult.objects.select_related('image', 'image__flight')
            .exclude(lesion_annotations=[])
            .order_by('-annotated_at', '-id')
        )
        flight_id = request.query_params.get('flight_id')
        if flight_id:
            try:
                qs = qs.filter(image__flight_id=int(flight_id))
            except (ValueError, TypeError):
                pass

        now = timezone.now()
        stamp = now.strftime('%Y%m%d_%H%M%S')
        spool = tempfile.SpooledTemporaryFile(max_size=10 * 1024 * 1024, mode='w+b')
        try:
            coco_images, coco_anns = [], []
            next_ann_id = 1
            with zipfile.ZipFile(spool, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
                for cloud in qs[:limit]:
                    img = cloud.image
                    if not cloud.lesion_annotations or not img.file or not getattr(img.file, 'name', None):
                        continue
                    try:
                        with img.file.open('rb') as f:
                            raw_bytes = f.read()
                        with PILImage.open(io.BytesIO(raw_bytes)) as pil:
                            width, height = pil.size
                    except Exception:
                        continue

                    file_name = f"images/img_{img.id}.jpg"
                    zf.writestr(file_name, raw_bytes)
                    coco_images.append({
                        "id": img.id,
                        "file_name": file_name,
                        "width": width,
                        "height": height,
                        "flight_id": img.flight_id,
                        "latitude": img.latitude,
                        "longitude": img.longitude,
                        "altitude": img.altitude,
                        "cloud_label": cloud.classification_label,
                        "reviewed_label": cloud.reviewed_label,
                        "review_status": cloud.review_status,
                        "annotated_by": cloud.annotated_by,
                        "annotated_at": cloud.annotated_at.isoformat() if cloud.annotated_at else None,
                    })
                    anns = coco_annotations_for_capture(
                        cloud.lesion_annotations, width, height, img.id, next_ann_id
                    )
                    next_ann_id += len(anns)
                    coco_anns.extend(anns)

                coco = {
                    "info": {
                        "description": "HumayDrone technician-traced BLB lesions",
                        "date_created": now.isoformat(),
                    },
                    "categories": [{"id": COCO_CATEGORY_ID, "name": COCO_CATEGORY_NAME, "supercategory": "disease"}],
                    "images": coco_images,
                    "annotations": coco_anns,
                }
                zf.writestr('annotations_coco.json', json.dumps(coco, indent=2))

            spool.seek(0)
            return FileResponse(
                spool,
                as_attachment=True,
                filename=f"humaydrone_lesion_annotations_{stamp}.zip",
                content_type='application/zip',
            )
        except Exception:
            spool.close()
            raise
