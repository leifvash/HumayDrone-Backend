from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import (
    SurveyMissionViewSet,
    DroneFlightViewSet,
    ImageListView,
    ImageUploadAndInferView,
    ImageDetailView,
    ImageRetryInferenceView,
    ImageReviewView,
    FlightAnalyticsReportView,
    HardNegativeListView,
    HardNegativeExportView,
    AnnotationExportView,
)

router = DefaultRouter()
router.register(r'flights', DroneFlightViewSet, basename='flight')
router.register(r'survey-missions', SurveyMissionViewSet, basename='survey-mission')

urlpatterns = [
    path('', include(router.urls)),
    path('images/', ImageListView.as_view(), name='image-list'),
    path('images/upload/', ImageUploadAndInferView.as_view(), name='image-upload-infer'),
    path('images/<int:image_id>/', ImageDetailView.as_view(), name='image-detail'),
    path('images/<int:image_id>/retry/', ImageRetryInferenceView.as_view(), name='image-retry'),
    path('images/<int:image_id>/review/', ImageReviewView.as_view(), name='image-review'),
    path('flights/<int:flight_id>/report/', FlightAnalyticsReportView.as_view(), name='flight-report'),
    path('hard-negatives/', HardNegativeListView.as_view(), name='hard-negative-list'),
    path('hard-negatives/export/', HardNegativeExportView.as_view(), name='hard-negative-export'),
    path('annotations/export/', AnnotationExportView.as_view(), name='annotation-export'),
]


