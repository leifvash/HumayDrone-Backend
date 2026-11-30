import io
import os
from PIL import Image
from django.test import TestCase, override_settings
from django.urls import reverse
from rest_framework.test import APIClient
from rest_framework import status

from .models import SurveyMission, DroneFlight, ImageCapture, CloudInferenceResult

class HumayDroneBackendTestCase(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.flight = DroneFlight.objects.create(
            title="Opol Experimental Rice Plot Test",
            flight_path=[{"lat": 8.4542, "lon": 124.6319}, {"lat": 8.4545, "lon": 124.6322}]
        )

    def _generate_test_image(self):
        file = io.BytesIO()
        image = Image.new('RGB', (320, 320), color=(34, 139, 34)) # Rice canopy green
        image.save(file, 'jpeg')
        file.name = 'test_canopy.jpg'
        file.seek(0)
        return file

    def _load_blight_fixture_image(self):
        fixture_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', 'inference', 'test_fixtures', 'demo_blight.jpg')
        )
        with open(fixture_path, 'rb') as f:
            file = io.BytesIO(f.read())
        file.name = 'demo_blight.jpg'
        file.seek(0)
        return file

    def test_create_flight(self):
        response = self.client.post('/api/flights/', {
            "title": "Grid Flight 50x50",
            "flight_path": []
        }, format='json')
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(DroneFlight.objects.count(), 2)

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_image_upload_and_async_inference(self):
        test_img = self._load_blight_fixture_image()
        payload = {
            'flight_id': self.flight.id,
            'latitude': 8.45431,
            'longitude': 124.63205,
            'altitude': 3.0,
            'file': test_img,
            'edge_detections': '[{"label": "Bacterial Leaf Blight", "confidence": 0.89, "boxes": [[10, 10, 50, 50]]}]'
        }

        # 1. Test immediate 202 Accepted response with task_id
        response = self.client.post('/api/images/upload/', payload, format='multipart')
        self.assertEqual(response.status_code, status.HTTP_202_ACCEPTED)
        data = response.json()
        self.assertIn('task_id', data)
        self.assertIn('image_id', data)
        image_id = data['image_id']

        # 2. Check that ImageCapture and CloudInferenceResult were created and completed by eager worker
        self.assertEqual(ImageCapture.objects.count(), 1)
        self.assertEqual(CloudInferenceResult.objects.count(), 1)

        result = CloudInferenceResult.objects.first()
        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.classification_label, "Bacterial Leaf Blight")
        self.assertGreater(result.severity_score, 0.0)
        self.assertTrue(len(result.treatment_recommendation) > 0)

        # 3. Test image detail retrieval
        detail_resp = self.client.get(f'/api/images/{image_id}/')
        self.assertEqual(detail_resp.status_code, status.HTTP_200_OK)
        detail_data = detail_resp.json()
        self.assertEqual(detail_data['cloud_result']['status'], 'COMPLETED')

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_flight_analytics_report(self):
        # First upload an image
        test_img = self._generate_test_image()
        self.client.post('/api/images/upload/', {
            'flight_id': self.flight.id,
            'latitude': 8.45431,
            'longitude': 124.63205,
            'altitude': 3.0,
            'file': test_img
        }, format='multipart')

        # Retrieve report
        url = reverse('flight-report', kwargs={'flight_id': self.flight.id})
        response = self.client.get(url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = response.json()
        self.assertIn('summary_statistics', data)
        self.assertIn('severity_map', data)
        self.assertEqual(data['summary_statistics']['total_images_analyzed'], 1)
        self.assertEqual(data['severity_map']['type'], 'FeatureCollection')

    def test_survey_missions_schema_and_pinpoints_endpoint(self):
        mission_uuid = "414dce7a-c0dc-4e64-ac0e-967a3fdc81bb"
        payload = {
            "id": mission_uuid,
            "user_id": "e7e41bd5-6ca5-42ba-b43a-37a6cd65484e",
            "title": "Survey Oct 28, 2026 • 04:59 PM",
            "captured_at": "2026-10-28T08:59:47.380000Z",
            "total_scanned_count": 1155,
            "blight_count": 448,
            "whitehead_count": 4,
            "healthy_count": 703,
            "average_confidence": 0.885655,
            "center_lat": 8.50448420249072,
            "center_lng": 124.575954162071,
            "surveyed_area_m2": 2402.62,
            "surveyed_area_ha": 0.2403,
            "disease_points": [
                {
                    "lat": 8.50438101714454,
                    "lng": 124.57592802312033,
                    "timestamp": 1793177581014,
                    "confidence": 0.8573869,
                    "disease_label": "Bacterial Leaf Blight",
                },
                {
                    "lat": 8.50438101714454,
                    "lng": 124.57592802312033,
                    "timestamp": 1793177581014,
                    "confidence": 0.57163274,
                    "disease_label": "Whitehead",
                },
                {
                    "lat": 8.504493026179066,
                    "lng": 124.57612826587429,
                    "timestamp": 1793177463689,
                    "confidence": 0.90392905,
                    "disease_label": "Healthy",
                },
            ],
            "boundary_points": [
                {"lat": 8.504494647786717, "lng": 124.57615862749517},
                {"lat": 8.504272521728408, "lng": 124.57600674778222},
                {"lat": 8.504352543866941, "lng": 124.57582099363208},
            ],
        }
        create_resp = self.client.post('/api/survey-missions/', payload, format='json')
        self.assertEqual(create_resp.status_code, status.HTTP_201_CREATED)
        self.assertEqual(SurveyMission.objects.count(), 1)

        pinpoints_resp = self.client.get(f'/api/survey-missions/{mission_uuid}/pinpoints/')
        self.assertEqual(pinpoints_resp.status_code, status.HTTP_200_OK)
        pdata = pinpoints_resp.json()
        self.assertEqual(pdata['mission_id'], mission_uuid)
        self.assertEqual(pdata['total_scanned_count'], 1155)
        self.assertEqual(pdata['blight_count'], 448)
        self.assertEqual(pdata['whitehead_count'], 0)
        self.assertEqual(pdata['healthy_count'], 703)
        self.assertEqual(pdata['pinpoints_count'], 1)
        codes = [p['code'] for p in pdata['pinpoints']]
        self.assertEqual(codes, ['BLB-001'])
        self.assertEqual(pdata['geojson']['type'], 'FeatureCollection')
        self.assertEqual(len(pdata['geojson']['features']), 1)

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True, SUPABASE_JWT_SECRET="test-jwt-secret-key-at-least-32b")
    def test_review_workflow_report_aggregation_and_mission_link(self):
        import base64
        import hashlib
        import hmac
        import json

        mission_uuid = "914dce7a-c0dc-4e64-ac0e-967a3fdc8199"
        self.flight.survey_mission_id = mission_uuid
        self.flight.save(update_fields=["survey_mission_id"])

        # Upload 3 captures into linked flight
        ids = []
        for idx, edge_lbl in enumerate(["Bacterial Leaf Blight", "Whitehead", "Bacterial Leaf Blight"]):
            resp = self.client.post(
                '/api/images/upload/',
                {
                    'flight_id': self.flight.id,
                    'latitude': 8.45431 + idx * 0.0001,
                    'longitude': 124.63205,
                    'altitude': 1.5,
                    'file': self._generate_test_image(),
                    'edge_detections': json.dumps([
                        {"label": edge_lbl, "confidence": 0.85, "boxes": [[10, 10, 80, 80]]}
                    ]),
                },
                format='multipart',
            )
            self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
            ids.append(resp.json()['image_id'])

        # Unauthenticated review must fail 401
        unauth_resp = self.client.patch(
            f'/api/images/{ids[0]}/review/',
            {'review_status': 'VERIFIED', 'review_notes': 'Confirmed blight'},
            format='json',
        )
        self.assertEqual(unauth_resp.status_code, status.HTTP_401_UNAUTHORIZED)

        # Construct real HS256 Supabase JWT token
        def _b64(obj):
            raw = json.dumps(obj, separators=(',', ':')).encode('utf-8')
            return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')

        hdr = _b64({"alg": "HS256", "typ": "JWT"})
        pld = _b64({
            "sub": "tech-user-123",
            "email": "agronomist@humaydrone.test",
            "role": "authenticated",
            "exp": 4102444800,
        })
        sig = hmac.new(b"test-jwt-secret-key-at-least-32b", f"{hdr}.{pld}".encode('ascii'), hashlib.sha256).digest()
        jwt_token = f"{hdr}.{pld}.{base64.urlsafe_b64encode(sig).decode('ascii').rstrip('=')}"
        auth_headers = {"HTTP_AUTHORIZATION": f"Bearer {jwt_token}"}

        # 1. Verify image 0 with label override to Bacterial Leaf Blight + notes
        r0 = self.client.patch(
            f'/api/images/{ids[0]}/review/',
            {
                'review_status': 'VERIFIED',
                'reviewed_label': 'blb',
                'review_notes': 'Confirmed yellow-orange leaf blight streaks near paddy bund.',
            },
            format='json',
            **auth_headers,
        )
        self.assertEqual(r0.status_code, status.HTTP_200_OK)
        self.assertEqual(r0.json()['image']['cloud_result']['reviewed_label'], 'Bacterial Leaf Blight')
        self.assertEqual(r0.json()['image']['cloud_result']['reviewed_by'], 'agronomist@humaydrone.test')

        # 2. Mark image 1 NEEDS_INSPECTION with note
        r1 = self.client.patch(
            f'/api/images/{ids[1]}/review/',
            {
                'review_status': 'NEEDS_INSPECTION',
                'review_notes': 'Check tiller base manually on-site.',
            },
            format='json',
            **auth_headers,
        )
        self.assertEqual(r1.status_code, status.HTTP_200_OK)

        # 3. Mark image 2 REJECTED -> must be excluded from severity stats & geojson map
        r2 = self.client.patch(
            f'/api/images/{ids[2]}/review/',
            {
                'review_status': 'REJECTED',
                'review_notes': 'Sun glare on water puddle.',
            },
            format='json',
            **auth_headers,
        )
        self.assertEqual(r2.status_code, status.HTTP_200_OK)

        # 4. Excluded "Dead Heart" and "White Head" overrides must return 400
        for rejected_lbl in ('Dead Heart', 'White Head'):
            bad = self.client.patch(
                f'/api/images/{ids[0]}/review/',
                {'review_status': 'VERIFIED', 'reviewed_label': rejected_lbl},
                format='json',
                **auth_headers,
            )
            self.assertEqual(bad.status_code, status.HTTP_400_BAD_REQUEST)

        # 5. Flight analytics report aggregates verified/active captures and excludes REJECTED
        report_resp = self.client.get(f'/api/flights/{self.flight.id}/report/')
        self.assertEqual(report_resp.status_code, status.HTTP_200_OK)
        rep = report_resp.json()
        self.assertEqual(rep['survey_mission_id'], mission_uuid)
        stats = rep['summary_statistics']
        self.assertEqual(stats['total_images_captured'], 3)
        self.assertEqual(stats['total_images_analyzed'], 2)
        self.assertEqual(stats['rejected_count'], 1)
        self.assertEqual(stats['review_breakdown']['VERIFIED'], 1)
        self.assertEqual(stats['review_breakdown']['NEEDS_INSPECTION'], 1)
        self.assertEqual(stats['review_breakdown']['REJECTED'], 1)
        self.assertEqual(len(rep['severity_map']['features']), 2)
        self.assertEqual(len(stats['verified_findings']), 1)
        self.assertEqual(stats['verified_findings'][0]['effective_label'], 'Bacterial Leaf Blight')
        self.assertEqual(len(stats['inspection_checklist']), 1)

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_dji_xmp_relative_altitude_ignores_exif_msl_fallback(self):
        # Construct a JPEG with EXIF GPSAltitude = 33.1m MSL AND DJI XMP RelativeAltitude = 0.50m AGL
        buf = io.BytesIO()
        img = Image.new('RGB', (160, 160), color=(34, 139, 34))
        exif = img.getexif()
        exif[0x8825] = {6: 33.1}  # GPSInfo IFD GPSAltitude = 33.1m sea-level
        xmp_payload = (
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            b'<rdf:Description drone-dji:RelativeAltitude="+0.50"/>'
            b'</rdf:RDF></x:xmpmeta>'
        )
        img.save(buf, format='JPEG', exif=exif.tobytes())
        raw_jpeg = buf.getvalue()
        # Inject XMP packet cleanly right after SOI marker (\xff\xd8)
        xmp_app1_body = b'http://ns.adobe.com/xap/1.0/\x00' + xmp_payload
        xmp_segment = b'\xff\xe1' + len(xmp_app1_body + b'\x00\x00').to_bytes(2, 'big') + xmp_app1_body
        injected = raw_jpeg[:2] + xmp_segment + raw_jpeg[2:]

        upload_file = io.BytesIO(injected)
        upload_file.name = 'dji_xmp_05m.jpg'
        resp = self.client.post(
            '/api/images/upload/',
            {'flight_id': self.flight.id, 'file': upload_file},
            format='multipart',
        )
        self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
        cap = ImageCapture.objects.get(id=resp.json()['image_id'])
        self.assertIsNotNone(cap.altitude)
        self.assertAlmostEqual(cap.altitude, 0.5, places=2)

    def test_supabase_storage_no_path_crash_with_local_image_path(self):
        from unittest.mock import patch, MagicMock
        from django.core.files.uploadedfile import SimpleUploadedFile
        from core.storage import SupabaseMediaStorage, local_image_path

        storage = SupabaseMediaStorage(
            supabase_url="https://example.supabase.co",
            service_role_key="service-role-secret",
            bucket="inference-media",
        )
        # Calling .path() on SupabaseMediaStorage raises NotImplementedError as expected
        with self.assertRaises(NotImplementedError):
            storage.path("captures/sample.jpg")

        sample_bytes = self._generate_test_image().read()
        resp_cm = MagicMock()
        resp_cm.__enter__ = lambda s: s
        resp_cm.__exit__ = lambda s, *a: None
        resp_cm.read.return_value = sample_bytes

        storage_new = SupabaseMediaStorage(
            supabase_url="https://example.supabase.co",
            service_role_key="sb_secret_new_format_key",
            bucket="inference-media",
        )
        new_headers = storage_new._headers()
        self.assertEqual(new_headers, {"apikey": "sb_secret_new_format_key"})
        self.assertNotIn("Authorization", new_headers)

        storage_legacy = SupabaseMediaStorage(
            supabase_url="https://example.supabase.co",
            service_role_key="eyJhbGciOiJIUzI1NiJ9.payload.sig",
            bucket="inference-media",
        )
        legacy_headers = storage_legacy._headers()
        self.assertEqual(legacy_headers["apikey"], "eyJhbGciOiJIUzI1NiJ9.payload.sig")
        self.assertEqual(legacy_headers["Authorization"], "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig")

        with patch.object(storage, "exists", return_value=False), patch(
            "core.storage.urllib.request.urlopen", return_value=resp_cm
        ):
            saved_name = storage.save("captures/sample.jpg", SimpleUploadedFile("sample.jpg", sample_bytes))
            self.assertEqual(saved_name, "captures/sample.jpg")
            self.assertEqual(
                storage.url(saved_name),
                "https://example.supabase.co/storage/v1/object/public/inference-media/captures/sample.jpg",
            )

            field_mock = MagicMock()
            field_mock.name = saved_name
            field_mock.storage = storage
            type(field_mock).path = property(lambda self: (_ for _ in ()).throw(NotImplementedError()))
            field_mock.open.return_value.__enter__ = lambda s: io.BytesIO(sample_bytes)
            field_mock.open.return_value.__exit__ = lambda s, *a: None

            with local_image_path(field_mock) as tmp_local:
                import os
                self.assertTrue(os.path.exists(tmp_local))

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_upload_binds_farm_id_and_filters_by_farm(self):
        farm_a = "11111111-1111-4111-8111-111111111111"
        farm_b = "22222222-2222-4222-8222-222222222222"
        mission_uuid = "33333333-3333-4333-8333-333333333333"
        img_a = io.BytesIO()
        Image.new('RGB', (160, 160), color=(34, 139, 34)).save(img_a, 'jpeg')
        img_a.name = 'farm_a.jpg'
        img_a.seek(0)

        resp = self.client.post('/api/images/upload/', {
            'flight_id': 9101,
            'farm_id': farm_a,
            'farm_name': 'TAB-01 North Plot',
            'survey_mission_id': mission_uuid,
            'latitude': 8.4543,
            'longitude': 124.6321,
            'file': img_a,
        }, format='multipart')
        self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)

        flights_a = self.client.get(f'/api/flights/?farm_id={farm_a}').json()
        self.assertEqual(len(flights_a), 1)
        self.assertEqual(flights_a[0]['farm_id'], farm_a)
        self.assertEqual(flights_a[0]['farm_name'], 'TAB-01 North Plot')
        self.assertEqual(flights_a[0]['survey_mission_id'], mission_uuid)

        flights_b = self.client.get(f'/api/flights/?farm_id={farm_b}').json()
        self.assertEqual(len(flights_b), 0)

        imgs_a = self.client.get(f'/api/images/?farm_id={farm_a}').json()
        self.assertEqual(len(imgs_a), 1)
        self.assertEqual(imgs_a[0]['farm_id'], farm_a)
        self.assertEqual(imgs_a[0]['survey_mission_id'], mission_uuid)

        report_a = self.client.get('/api/flights/9101/report/').json()
        self.assertEqual(report_a['farm_id'], farm_a)
        self.assertEqual(report_a['farm_name'], 'TAB-01 North Plot')

    def test_archive_restore_and_30_day_auto_purge_requires_admin(self):
        from datetime import timedelta
        from unittest.mock import patch
        from django.core.files.uploadedfile import SimpleUploadedFile
        from django.utils import timezone
        from core.auth import AuthenticatedSupabaseUser
        from core.archive import purge_expired_archived_records
        from core.models import EdgeInferenceResult, AnalyticsReport

        mission_uuid = "44444444-4444-4444-8444-444444444444"
        flight = DroneFlight.objects.create(
            title="Archivable Mission",
            survey_mission_id=mission_uuid,
        )
        survey = SurveyMission.objects.create(
            id=mission_uuid,
            title="Archivable Survey",
            total_scanned_count=12,
        )
        img = ImageCapture.objects.create(
            flight=flight,
            latitude=8.45,
            longitude=124.63,
            file=SimpleUploadedFile(
                "test_canopy.jpg",
                self._generate_test_image().read(),
                content_type="image/jpeg",
            ),
        )
        EdgeInferenceResult.objects.create(
            image=img,
            classification_label="Bacterial Leaf Blight",
            confidence_score=0.91,
            bounding_boxes=[[1, 2, 3, 4]],
        )
        CloudInferenceResult.objects.create(
            image=img,
            status="COMPLETED",
            classification_label="Bacterial Leaf Blight",
            confidence_score=0.95,
            severity_score=14.2,
        )
        AnalyticsReport.objects.create(flight=flight, summary_statistics={}, severity_map={})

        # 1. Unauthenticated caller rejected with 401
        resp_anon = self.client.post(f"/api/flights/{flight.id}/archive/")
        self.assertEqual(resp_anon.status_code, status.HTTP_401_UNAUTHORIZED)

        # 2. Non-admin technician caller rejected with 403
        tech_user = AuthenticatedSupabaseUser(user_id="tech-1", email="tech@humaydrone.test", role="authenticated")
        with patch("core.auth.verify_supabase_bearer_token", return_value=(tech_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=False):
            resp_tech = self.client.post(f"/api/flights/{flight.id}/archive/")
            self.assertEqual(resp_tech.status_code, status.HTTP_403_FORBIDDEN)

        # 3. Admin archives flight -> cascades to SurveyMission, hides from active lists, shows in ?archived=true
        admin_user = AuthenticatedSupabaseUser(user_id="admin-1", email="admin@humaydrone.test", role="authenticated")
        with patch("core.auth.verify_supabase_bearer_token", return_value=(admin_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=True):
            resp_arch = self.client.post(f"/api/flights/{flight.id}/archive/")
            self.assertEqual(resp_arch.status_code, status.HTTP_200_OK)
            arch_data = resp_arch.json()
            self.assertIsNotNone(arch_data["archived_at"])
            self.assertEqual(arch_data["days_remaining"], 30)

        survey.refresh_from_db()
        self.assertIsNotNone(survey.archived_at)

        active_ids = [f["id"] for f in self.client.get("/api/flights/").json()]
        self.assertNotIn(flight.id, active_ids)
        self.assertEqual(len(self.client.get(f"/api/images/?flight_id={flight.id}").json()), 0)

        archived_list = self.client.get("/api/flights/?archived=true").json()
        self.assertEqual(len(archived_list), 1)
        self.assertEqual(archived_list[0]["id"], flight.id)

        # 4. Admin restores flight -> returns to active list
        with patch("core.auth.verify_supabase_bearer_token", return_value=(admin_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=True):
            resp_rest = self.client.post(f"/api/flights/{flight.id}/restore/")
            self.assertEqual(resp_rest.status_code, status.HTTP_200_OK)
            self.assertIsNone(resp_rest.json()["archived_at"])

        survey.refresh_from_db()
        self.assertIsNone(survey.archived_at)
        self.assertIn(flight.id, [f["id"] for f in self.client.get("/api/flights/").json()])

        # 5. Archive via sync-mission-archive, backdate 31 days -> auto-purged permanently
        with patch("core.auth.verify_supabase_bearer_token", return_value=(admin_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=True):
            resp_sync = self.client.post(
                "/api/flights/sync-mission-archive/",
                {"survey_mission_id": mission_uuid, "action": "archive"},
                format="json",
            )
            self.assertEqual(resp_sync.status_code, status.HTTP_200_OK)
            self.assertEqual(resp_sync.json()["flights_updated"], 1)

        expired_ts = timezone.now() - timedelta(days=31)
        DroneFlight.objects.filter(id=flight.id).update(archived_at=expired_ts)
        SurveyMission.objects.filter(id=mission_uuid).update(archived_at=expired_ts)

        # Attempting restore of an expired flight triggers purge & returns 410 Gone
        with patch("core.auth.verify_supabase_bearer_token", return_value=(admin_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=True):
            resp_expired = self.client.post(f"/api/flights/{flight.id}/restore/")
            self.assertEqual(resp_expired.status_code, status.HTTP_410_GONE)

        purge_expired_archived_records(force=True)
        self.assertFalse(DroneFlight.objects.filter(id=flight.id).exists())
        self.assertFalse(SurveyMission.objects.filter(id=mission_uuid).exists())
        self.assertFalse(ImageCapture.objects.filter(id=img.id).exists())
        self.assertFalse(CloudInferenceResult.objects.filter(image_id=img.id).exists())

        # 6. Immediate permanent-delete endpoint removes another flight
        flight_2 = DroneFlight.objects.create(title="Immediate Delete Test")
        with patch("core.auth.verify_supabase_bearer_token", return_value=(admin_user, None)), \
             patch("core.auth._is_supabase_active_admin", return_value=True):
            resp_del = self.client.delete(f"/api/flights/{flight_2.id}/permanent-delete/")
            self.assertEqual(resp_del.status_code, status.HTTP_200_OK)
        self.assertFalse(DroneFlight.objects.filter(id=flight_2.id).exists())




class EvaluateReviewsCommandTests(TestCase):
    """Held-out evaluation command: technician review -> precision/recall/F1."""

    def _capture(self, flight, lat, lon, cloud_label, review_status="PENDING",
                 reviewed_label="", edge_label=None, status="COMPLETED"):
        from .models import EdgeInferenceResult
        img = ImageCapture.objects.create(flight=flight, latitude=lat, longitude=lon, file="captures/x.jpg")
        CloudInferenceResult.objects.create(
            image=img, status=status, classification_label=cloud_label, confidence_score=0.9,
            review_status=review_status, reviewed_label=reviewed_label,
        )
        if edge_label:
            EdgeInferenceResult.objects.create(image=img, classification_label=edge_label, confidence_score=0.5)
        return img

    def test_metrics_ground_truth_rules_and_spot_recall(self):
        import tempfile
        from django.core.management import call_command

        flight = DroneFlight.objects.create(title="Held-out BLB plot")
        other = DroneFlight.objects.create(title="Excluded flight")
        # TP: cloud BLB, verified
        self._capture(flight, 8.5000, 124.5000, "Bacterial Leaf Blight", "VERIFIED", edge_label="Bacterial Leaf Blight")
        # FP: cloud BLB, rejected as false alarm -> truth Healthy
        self._capture(flight, 8.5010, 124.5010, "Bacterial Leaf Blight", "REJECTED",
                      edge_label="YOLOv8sCandidate (EffNet:Healthy)")
        # FN: cloud Healthy, technician override to BLB
        self._capture(flight, 8.5020, 124.5020, "Healthy", "VERIFIED", reviewed_label="Bacterial Leaf Blight")
        # TN: cloud Healthy, verified
        self._capture(flight, 8.5030, 124.5030, "Healthy", "VERIFIED")
        # Excluded: pending review, needs inspection, failed cloud run, other flight
        self._capture(flight, 8.5040, 124.5040, "Bacterial Leaf Blight", "PENDING")
        self._capture(flight, 8.5050, 124.5050, "Healthy", "NEEDS_INSPECTION")
        self._capture(flight, 8.5060, 124.5060, "Bacterial Leaf Blight", "VERIFIED", status="FAILED")
        self._capture(other, 8.6000, 124.6000, "Bacterial Leaf Blight", "VERIFIED")

        with tempfile.TemporaryDirectory() as tmp:
            spots = os.path.join(tmp, "spots.csv")
            with open(spots, "w", encoding="utf-8") as fh:
                fh.write("lat,lon,note\n8.50001,124.50001,near TP\n8.5100,124.5100,missed\n")
            rows_csv = os.path.join(tmp, "rows.csv")
            out = io.StringIO()
            call_command("evaluate_reviews", "--flight", str(flight.id), "--spots", spots,
                         "--radius", "3", "--csv", rows_csv, stdout=out)
            text = out.getvalue()
            with open(rows_csv, encoding="utf-8") as fh:
                csv_lines = fh.read().strip().splitlines()

        self.assertIn("Evaluated captures: 4", text)
        self.assertIn("precision=0.500  recall=0.500  F1=0.500", text)
        self.assertIn("unresolved reviews = {'pending': 1, 'needs_inspection': 1}", text)
        self.assertIn("no completed cloud result = 1", text)
        self.assertIn("Edge on-device verdict", text)
        self.assertIn("detected 1/2", text)
        self.assertEqual(len(csv_lines), 5)  # header + 4 rows

    def test_no_reviewed_captures_raises(self):
        from django.core.management import call_command
        from django.core.management.base import CommandError

        flight = DroneFlight.objects.create(title="Unreviewed")
        self._capture(flight, 8.5, 124.5, "Bacterial Leaf Blight", "PENDING")
        with self.assertRaises(CommandError):
            call_command("evaluate_reviews", "--flight", str(flight.id), stdout=io.StringIO())


class LesionAnnotationTests(TestCase):
    """Technician 'Edit with changes' polygons: review PATCH validation, serializer, COCO export."""

    def setUp(self):
        import tempfile
        from django.core.files.uploadedfile import SimpleUploadedFile
        from django.test import override_settings
        from core.auth import AuthenticatedSupabaseUser

        self._media = tempfile.mkdtemp()
        self._settings = override_settings(MEDIA_ROOT=self._media)
        self._settings.enable()
        self.addCleanup(self._settings.disable)
        self.addCleanup(lambda: __import__('shutil').rmtree(self._media, ignore_errors=True))

        self.client = APIClient()
        self.user = AuthenticatedSupabaseUser(user_id="tech-9", email="tech9@humaydrone.test", role="authenticated")
        self.flight = DroneFlight.objects.create(title="Annotation flight")
        buf = io.BytesIO()
        Image.new('RGB', (400, 200), color=(40, 140, 40)).save(buf, 'jpeg')
        self.img = ImageCapture.objects.create(
            flight=self.flight, latitude=8.5, longitude=124.5,
            file=SimpleUploadedFile('cap.jpg', buf.getvalue(), content_type='image/jpeg'),
        )
        CloudInferenceResult.objects.create(image=self.img, status='COMPLETED', classification_label='Healthy')

    def _patch(self, payload, user=True):
        from unittest.mock import patch
        ret = (self.user, None) if user else (None, "Missing bearer token")
        with patch("core.views.verify_supabase_bearer_token", return_value=ret):
            return self.client.patch(f'/api/images/{self.img.id}/review/', payload, format='json')

    def test_annotations_saved_and_default_to_blb_ground_truth(self):
        poly = {"label": "BLB_Lesion", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}
        r = self._patch({"review_status": "VERIFIED", "lesion_annotations": [poly]})
        self.assertEqual(r.status_code, 200, r.content)
        cloud = r.json()["image"]["cloud_result"]
        self.assertEqual(cloud["reviewed_label"], "Bacterial Leaf Blight")
        self.assertEqual(cloud["lesion_annotations"][0]["points"], poly["points"])
        self.assertEqual(cloud["annotated_by"], "tech9@humaydrone.test")
        self.assertIsNotNone(cloud["annotated_at"])

    def test_invalid_annotations_rejected(self):
        bad = [
            [{"points": [[0.1, 0.1], [0.2, 0.2]]}],                  # too few points
            [{"points": [[0.1, 0.1], [1.4, 0.2], [0.3, 0.3]]}],      # outside image
            [{"points": [[0.1, "x"], [0.2, 0.2], [0.3, 0.3]]}],      # non-numeric
            "not-a-list",
        ]
        for payload in bad:
            r = self._patch({"lesion_annotations": payload})
            self.assertEqual(r.status_code, 400, payload)
        r = self._patch({"lesion_annotations": []}, user=False)
        self.assertEqual(r.status_code, 401)

    def test_coco_export_zip(self):
        import json as _json
        import zipfile as _zipfile
        from unittest.mock import patch

        self._patch({"lesion_annotations": [
            {"points": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]},
        ]})
        with patch("core.views.verify_supabase_bearer_token", return_value=(self.user, None)):
            r = self.client.get(f'/api/annotations/export/?flight_id={self.flight.id}')
        self.assertEqual(r.status_code, 200)
        zf = _zipfile.ZipFile(io.BytesIO(b"".join(r.streaming_content)))
        self.assertIn(f"images/img_{self.img.id}.jpg", zf.namelist())
        coco = _json.loads(zf.read("annotations_coco.json"))
        self.assertEqual(coco["images"][0]["width"], 400)
        self.assertEqual(coco["images"][0]["height"], 200)
        ann = coco["annotations"][0]
        self.assertEqual(ann["category_id"], 1)
        self.assertEqual(ann["bbox"], [0.0, 0.0, 199.5, 199.0])
        self.assertAlmostEqual(ann["area"], 199.5 * 199.0, places=1)

        with patch("core.views.verify_supabase_bearer_token", return_value=(None, "nope")):
            self.assertEqual(self.client.get('/api/annotations/export/').status_code, 401)


class AnnotationConsistencyTests(LesionAnnotationTests):
    """Reject / Healthy reviews must not leave BLB outlines behind; HN export skips overlaps."""

    POLY = [{"points": [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]]}]  # top-left quarter

    def test_reject_after_annotation_clears_outlines_and_sets_healthy(self):
        self.assertEqual(self._patch({"review_status": "VERIFIED", "lesion_annotations": self.POLY}).status_code, 200)
        # Web form re-sends the remembered BLB label with the reject; backend must still win.
        r = self._patch({"review_status": "REJECTED", "reviewed_label": "Bacterial Leaf Blight"})
        self.assertEqual(r.status_code, 200, r.content)
        body = r.json()
        cloud = body["image"]["cloud_result"]
        self.assertEqual(cloud["review_status"], "REJECTED")
        self.assertEqual(cloud["reviewed_label"], "Healthy")
        self.assertEqual(cloud["lesion_annotations"], [])
        self.assertEqual(cloud["annotated_by"], "")
        self.assertIsNone(cloud["annotated_at"])
        self.assertEqual(body["cleared_lesion_annotations"], 1)

    def test_healthy_override_clears_outlines(self):
        self._patch({"review_status": "VERIFIED", "lesion_annotations": self.POLY})
        r = self._patch({"review_status": "VERIFIED", "reviewed_label": "Healthy"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["image"]["cloud_result"]["lesion_annotations"], [])

    def test_confirm_and_inspect_keep_outlines(self):
        self._patch({"review_status": "VERIFIED", "lesion_annotations": self.POLY})
        for st in ("NEEDS_INSPECTION", "VERIFIED"):
            r = self._patch({"review_status": st, "reviewed_label": "Bacterial Leaf Blight"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(len(r.json()["image"]["cloud_result"]["lesion_annotations"]), 1)

    def test_contradictory_requests_rejected(self):
        r = self._patch({"review_status": "REJECTED", "lesion_annotations": self.POLY})
        self.assertEqual(r.status_code, 400)
        r = self._patch({"review_status": "VERIFIED", "reviewed_label": "Healthy", "lesion_annotations": self.POLY})
        self.assertEqual(r.status_code, 400)

    def test_hard_negative_export_skips_crops_overlapping_outlines(self):
        import json as _json
        import zipfile as _zipfile
        from django.core.files.uploadedfile import SimpleUploadedFile
        from .models import HardNegativeSample

        self._patch({"review_status": "VERIFIED", "lesion_annotations": self.POLY})  # 400x200 image, lesion at x<200,y<100

        def _crop():
            buf = io.BytesIO()
            Image.new('RGB', (16, 16), color=(120, 120, 120)).save(buf, 'jpeg')
            return SimpleUploadedFile('c.jpg', buf.getvalue(), content_type='image/jpeg')

        def _hn(image, box, trigger='stage2_crop'):
            return HardNegativeSample.objects.create(
                image=image, flight=self.flight, crop_file=_crop(), resnet_class='Dead_Lower_Leaves',
                bounding_box=box, source_trigger=trigger,
            )

        overlap = _hn(self.img, [150, 50, 250, 150])         # touches the traced lesion
        clear = _hn(self.img, [300, 120, 390, 190])           # far from it
        whole = _hn(self.img, [], trigger='edge_false_positive')  # whole frame of an annotated capture
        buf = io.BytesIO()
        Image.new('RGB', (400, 200), color=(40, 140, 40)).save(buf, 'jpeg')
        other_img = ImageCapture.objects.create(
            flight=self.flight, latitude=8.5, longitude=124.5,
            file=SimpleUploadedFile('other.jpg', buf.getvalue(), content_type='image/jpeg'),
        )
        other = _hn(other_img, [])                            # unannotated capture -> kept

        r = self.client.get('/api/hard-negatives/export/?limit=50')
        self.assertEqual(r.status_code, 200)
        zf = _zipfile.ZipFile(io.BytesIO(b"".join(r.streaming_content)))
        manifest = _json.loads(zf.read("manifest.json"))
        exported = {s["id"] for s in manifest["samples"]}
        self.assertEqual(exported, {clear.id, other.id})
        self.assertEqual(sorted(manifest["skipped_sample_ids"]), sorted([overlap.id, whole.id]))
        self.assertEqual(manifest["skipped_overlapping_annotations"], 2)
        overlap.refresh_from_db()
        self.assertFalse(overlap.exported)


class AnnotationMaskHelperTests(TestCase):
    def test_rasterize_and_iou(self):
        import numpy as np
        from core.annotations import iou_and_dice, rasterize_polygons

        mask = rasterize_polygons([{"points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]}], 101, 101)
        self.assertEqual(mask.shape, (101, 101))
        self.assertEqual(int(mask[:50].sum()), 101 * 50)
        self.assertEqual(int(mask[52:].sum()), 0)

        pred = np.zeros((10, 10), dtype=np.uint8); pred[:, :5] = 1
        truth = np.zeros((10, 10), dtype=np.uint8); truth[:, :]= 1
        iou, dice, inter, p_n, t_n = iou_and_dice(pred, truth)
        self.assertAlmostEqual(iou, 0.5)
        self.assertAlmostEqual(dice, 2 * 50 / 150)
        self.assertEqual((inter, p_n, t_n), (50, 50, 100))
