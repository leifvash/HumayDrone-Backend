import logging
import os
import cv2
from celery import shared_task
from django.core.files.base import ContentFile
from django.utils import timezone
from core.models import ImageCapture, EdgeInferenceResult, CloudInferenceResult, HardNegativeSample
from core.storage import local_image_path
from inference.pipeline import CloudInferencePipeline, get_inference_pipeline

logger = logging.getLogger(__name__)

MAX_HARD_NEGATIVE_CROPS_PER_IMAGE = 5
VALID_HARD_NEGATIVE_CLASSES = {
    'Healthy_Canopy',
    'Dead_Lower_Leaves',
    'Glare_Water_Soil',
}


def _save_hard_negative_samples(
    image_record: ImageCapture,
    img_path: str,
    inference_out: dict,
    max_crops: int = MAX_HARD_NEGATIVE_CROPS_PER_IMAGE,
) -> int:
    """
    Persists up to `max_crops` (default 5) highest-confidence Stage-2 rejected crops
    or a resized full-frame edge false positive into `HardNegativeSample`.
    Clears prior samples for `image_record` first so retries are idempotent.
    """
    for existing in list(image_record.hard_negatives.all()):
        if existing.crop_file and getattr(existing.crop_file, 'name', None):
            try:
                existing.crop_file.delete(save=False)
            except Exception:
                pass
        existing.delete()

    rejected_crops = inference_out.get('rejected_crops') or []
    is_hn = bool(inference_out.get('hard_negative_candidate', False))
    if not rejected_crops and not is_hn:
        return 0

    img_bgr = CloudInferencePipeline._read_image_bgr(img_path)
    if img_bgr is None or img_bgr.size == 0:
        return 0
    height, width = img_bgr.shape[:2]
    saved_count = 0

    if rejected_crops:
        ranked = sorted(
            [c for c in rejected_crops if isinstance(c, dict)],
            key=lambda c: float(c.get('resnet_confidence', 0.0)),
            reverse=True,
        )[:max_crops]

        for idx, crop_meta in enumerate(ranked):
            raw_cls = str(crop_meta.get('resnet_class') or 'Healthy_Canopy')
            resnet_class = raw_cls if raw_cls in VALID_HARD_NEGATIVE_CLASSES else 'Healthy_Canopy'
<<<<<<< HEAD
            pad_ratio = 0.0 if crop_meta.get('source') == 'grid_tile' else 0.15
            bounds = CloudInferencePipeline._crop_box_padded(
                height, width, crop_meta.get('box'), pad_ratio=pad_ratio, min_size=16
=======
            bounds = CloudInferencePipeline._crop_box_padded(
                height, width, crop_meta.get('box'), pad_ratio=0.15, min_size=16
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
            )
            if bounds is None:
                continue
            cx1, cy1, cx2, cy2 = bounds
            crop_bgr = img_bgr[cy1:cy2, cx1:cx2]
            ok, buf = cv2.imencode('.jpg', crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok or buf is None:
                continue

            sample = HardNegativeSample(
                image=image_record,
                flight=image_record.flight,
                resnet_class=resnet_class,
                resnet_confidence=float(crop_meta.get('resnet_confidence', 0.0)),
                yolo_confidence=float(crop_meta.get('yolo_confidence', 0.0)),
                bounding_box=crop_meta.get('box') or [],
                source_trigger='stage2_crop',
            )
            fname = f"hn_img{image_record.id}_{resnet_class.lower()}_{idx}.jpg"
            sample.crop_file.save(fname, ContentFile(buf.tobytes()), save=False)
            sample.save()
            saved_count += 1
    elif is_hn:
        max_dim = max(height, width)
        full_bgr = img_bgr
        if max_dim > 1024:
            scale = 1024.0 / float(max_dim)
            new_w = max(1, int(round(width * scale)))
            new_h = max(1, int(round(height * scale)))
            full_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode('.jpg', full_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok and buf is not None:
            sample = HardNegativeSample(
                image=image_record,
                flight=image_record.flight,
                resnet_class='Healthy_Canopy',
                resnet_confidence=float(inference_out.get('confidence_score', 0.0)),
                yolo_confidence=0.0,
                bounding_box=[],
                source_trigger='edge_false_positive',
            )
            fname = f"hn_img{image_record.id}_edge_fp.jpg"
            sample.crop_file.save(fname, ContentFile(buf.tobytes()), save=False)
            sample.save()
            saved_count += 1

    return saved_count


@shared_task(bind=True, max_retries=3)
def process_cloud_inference_task(self, image_id: int, edge_data: list = None):
    """
<<<<<<< HEAD
    Celery background worker task for running multi-model cloud inference:
    - Direct 512x512 Grid Tiler (Stage 1)
    - Batched ResNet-50 4-class verification & hard-negative rejection capture (Stage 2)
    - 3-class U-Net canopy discoloration segmentation & severity calculation (Stage 3)
=======
    Celery background worker task for running heavy multi-model inference:
    - YOLOv8 candidate detection (yolov8n_rice.tflite)
    - ResNet-50 4-class verification & hard-negative rejection capture
    - U-Net canopy discoloration segmentation & % calculation
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
    - Chemical/Cultural treatment recommendations
    """
    try:
        image_record = ImageCapture.objects.get(id=image_id)
    except ImageCapture.DoesNotExist:
        logger.error(f"ImageCapture with ID {image_id} not found.")
        return

    # Update or create the pending record
    cloud_result, _ = CloudInferenceResult.objects.get_or_create(
        image=image_record,
        defaults={'status': 'PROCESSING'}
    )
    cloud_result.status = 'PROCESSING'
    cloud_result.save(update_fields=['status'])

    try:
        pipeline = get_inference_pipeline()
        if not pipeline.is_real_models_loaded:
            pipeline._load_models_if_available()

        # Keep local_image_path open for both cascade inference and hard-negative crop extraction
        with local_image_path(image_record.file) as img_path:
            inference_out = pipeline.process_image(
                image_path=img_path,
                edge_detections=edge_data
            )

            cloud_result.model_used = inference_out.get('model_used', cloud_result.model_used)
            cloud_result.status = inference_out.get('status', 'COMPLETED')
            cloud_result.severity_score = inference_out.get('severity_score', 0.0)
            cloud_result.classification_label = inference_out.get('classification_label', 'Healthy')
            cloud_result.confidence_score = inference_out.get('confidence_score', 0.0)
            cloud_result.treatment_recommendation = inference_out.get('treatment_recommendation', '')
            cloud_result.processed_at = inference_out.get('processed_at', timezone.now())
            cloud_result.resnet_4class_probabilities = inference_out.get('resnet_4class_probabilities') or {}
            cloud_result.is_hard_negative = bool(inference_out.get('hard_negative_candidate', False))

            mask_bytes = inference_out.get('mask_bytes')
            if mask_bytes:
                base_name = os.path.splitext(
                    os.path.basename(image_record.file.name or f'img_{image_id}')
                )[0]
                cloud_result.segmentation_mask.save(
                    f"mask_{base_name}.jpg",
                    ContentFile(mask_bytes),
                    save=False,
                )
            else:
                mask_path = inference_out.get('mask_relative_path')
                if mask_path:
                    cloud_result.segmentation_mask = mask_path
            cloud_result.error_message = ''
            cloud_result.save()
<<<<<<< HEAD
=======

            try:
                _save_hard_negative_samples(image_record, img_path, inference_out)
            except Exception as hn_exc:
                logger.warning(f"Hard-negative save skipped for Image #{image_id}: {hn_exc}")
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48

            try:
                _save_hard_negative_samples(image_record, img_path, inference_out)
            except Exception as hn_exc:
                logger.warning(f"Hard-negative save skipped for Image #{image_id}: {hn_exc}")

        # Populate or refresh cloud-synthesized EdgeInferenceResult from Stage-2 grid detections
        yolo_dets = inference_out.get('yolo_detections') or []
        norm_boxes = inference_out.get('normalized_boxes') or []
        boxes = (
            norm_boxes
            if norm_boxes
            else [d.get('box') for d in yolo_dets if isinstance(d, dict) and isinstance(d.get('box'), list)]
        )
        top_label = yolo_dets[0].get('label') if yolo_dets else cloud_result.classification_label
        top_conf = float(yolo_dets[0].get('confidence', 0.0)) if yolo_dets else cloud_result.confidence_score

        existing_edge = EdgeInferenceResult.objects.filter(image=image_record).first()
        if existing_edge is None:
            EdgeInferenceResult.objects.create(
                image=image_record,
                model_used='grid_resnet50_4class',
                bounding_boxes=boxes,
                classification_label=top_label or 'Healthy',
                confidence_score=top_conf,
            )
        elif (
            existing_edge.model_used in ('grid_resnet50_4class', 'yolov8n_rice.tflite')
            or edge_data is None
        ):
            existing_edge.model_used = 'grid_resnet50_4class'
            existing_edge.bounding_boxes = boxes
            existing_edge.classification_label = top_label or 'Healthy'
            existing_edge.confidence_score = top_conf
            existing_edge.save(
                update_fields=['model_used', 'bounding_boxes', 'classification_label', 'confidence_score']
            )
        else:
            updated_edge_fields = []
            if not existing_edge.bounding_boxes and boxes:
                existing_edge.bounding_boxes = boxes
                updated_edge_fields.append('bounding_boxes')
            if existing_edge.classification_label == 'Dead Heart':
                existing_edge.classification_label = top_label or 'Healthy'
                updated_edge_fields.append('classification_label')
            if updated_edge_fields:
                existing_edge.save(update_fields=updated_edge_fields)

        logger.info(f"Cloud inference completed for Image #{image_id}: {cloud_result.classification_label} ({cloud_result.severity_score}%)")
        return {
            "image_id": image_id,
            "status": "COMPLETED",
            "classification": cloud_result.classification_label,
            "severity": cloud_result.severity_score
        }

    except Exception as exc:
        logger.exception(f"Error during inference on image {image_id}: {exc}")
        cloud_result.status = 'FAILED'
        cloud_result.error_message = str(exc)
        cloud_result.save(update_fields=['status', 'error_message'])
        raise self.retry(exc=exc, countdown=5)
