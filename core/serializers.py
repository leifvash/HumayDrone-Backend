from rest_framework import serializers
from .archive import compute_archive_metadata
from .models import (
    SurveyMission,
    DroneFlight,
    ImageCapture,
    EdgeInferenceResult,
    CloudInferenceResult,
    AnalyticsReport,
    HardNegativeSample,
)

class SurveyMissionSerializer(serializers.ModelSerializer):
    id = serializers.UUIDField(required=False)
    purge_after = serializers.SerializerMethodField()
    days_remaining = serializers.SerializerMethodField()

    class Meta:
        model = SurveyMission
        fields = [
            'id',
            'user_id',
            'title',
            'captured_at',
            'total_scanned_count',
            'blight_count',
            'whitehead_count',
            'healthy_count',
            'average_confidence',
            'center_lat',
            'center_lng',
            'surveyed_area_m2',
            'surveyed_area_ha',
            'disease_points',
            'boundary_points',
            'created_at',
            'archived_at',
            'archived_by',
            'purge_after',
            'days_remaining',
        ]

    def get_purge_after(self, obj):
        purge_after, _ = compute_archive_metadata(obj.archived_at)
        return purge_after

    def get_days_remaining(self, obj):
        _, days = compute_archive_metadata(obj.archived_at)
        return days

class EdgeInferenceResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = EdgeInferenceResult
        fields = ['id', 'model_used', 'bounding_boxes', 'classification_label', 'confidence_score', 'created_at']

class CloudInferenceResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = CloudInferenceResult
        fields = [
            'id', 'model_used', 'status', 'segmentation_mask',
            'severity_score', 'classification_label', 'confidence_score',
            'treatment_recommendation', 'error_message', 'processed_at',
            'review_status', 'review_notes', 'reviewed_label',
            'reviewed_by', 'reviewed_at',
            'resnet_4class_probabilities', 'is_hard_negative',
            'lesion_annotations', 'annotated_by', 'annotated_at',
        ]


class HardNegativeSampleSerializer(serializers.ModelSerializer):
    flight_title = serializers.CharField(source='flight.title', read_only=True)

    class Meta:
        model = HardNegativeSample
        fields = [
            'id',
            'image',
            'flight',
            'flight_title',
            'crop_file',
            'resnet_class',
            'resnet_confidence',
            'yolo_confidence',
            'bounding_box',
            'source_trigger',
            'exported',
            'exported_at',
            'created_at',
        ]

class ImageCaptureSerializer(serializers.ModelSerializer):
    flight_id = serializers.IntegerField(source='flight.id', read_only=True)
    flight_title = serializers.CharField(source='flight.title', read_only=True)
    flight_start_time = serializers.DateTimeField(source='flight.start_time', read_only=True)
    survey_mission_id = serializers.UUIDField(source='flight.survey_mission_id', read_only=True)
    farm_id = serializers.UUIDField(source='flight.farm_id', read_only=True)
    farm_name = serializers.CharField(source='flight.farm_name', read_only=True)
    edge_result = EdgeInferenceResultSerializer(read_only=True)
    cloud_result = CloudInferenceResultSerializer(read_only=True)

    class Meta:
        model = ImageCapture
        fields = [
            'id', 'flight', 'flight_id', 'flight_title', 'flight_start_time',
            'survey_mission_id', 'farm_id', 'farm_name',
            'timestamp', 'latitude', 'longitude', 'altitude', 'file', 'edge_result', 'cloud_result',
        ]

class DroneFlightSerializer(serializers.ModelSerializer):
    images_count = serializers.IntegerField(source='images.count', read_only=True)
    purge_after = serializers.SerializerMethodField()
    days_remaining = serializers.SerializerMethodField()

    class Meta:
        model = DroneFlight
        fields = [
            'id', 'title', 'survey_mission_id', 'farm_id', 'farm_name', 'start_time', 'end_time',
            'flight_path', 'telemetry_log', 'is_completed', 'images_count',
            'archived_at', 'archived_by', 'purge_after', 'days_remaining',
        ]

    def get_purge_after(self, obj):
        purge_after, _ = compute_archive_metadata(obj.archived_at)
        return purge_after

    def get_days_remaining(self, obj):
        _, days = compute_archive_metadata(obj.archived_at)
        return days

class AnalyticsReportSerializer(serializers.ModelSerializer):
    flight_id = serializers.IntegerField(source='flight.id', read_only=True)
    flight_title = serializers.CharField(source='flight.title', read_only=True)
    survey_mission_id = serializers.UUIDField(source='flight.survey_mission_id', read_only=True)
    farm_id = serializers.UUIDField(source='flight.farm_id', read_only=True)
    farm_name = serializers.CharField(source='flight.farm_name', read_only=True)

    class Meta:
        model = AnalyticsReport
        fields = [
            'id',
            'flight_id',
            'flight_title',
            'survey_mission_id',
            'farm_id',
            'farm_name',
            'created_at',
            'summary_statistics',
            'severity_map',
            'recommendations',
        ]

