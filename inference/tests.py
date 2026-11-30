import os
import shutil
import tempfile
import cv2
import numpy as np
import torch
from django.test import TestCase

from inference.pipeline import CloudInferencePipeline
from inference.models import (
    PretrainedMobileNetUNet,
    PretrainedResNet34UNet,
    RiceCanopyUNet,
    RiceDiscolorationResNet50,
    load_resnet_from_checkpoint,
    load_unet_from_checkpoint,
)


class CloudNeuralInferenceTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.pipeline = CloudInferencePipeline()
        cls.demo_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "test_fixtures")
        )

    def test_weights_bundled_and_cloud_yolo_removed(self):
        weights_dir = os.path.join(os.path.dirname(__file__), "weights")
        self.assertFalse(
            os.path.exists(os.path.join(weights_dir, "yolov8n_rice.tflite")),
            "Cloud yolov8n_rice.tflite must be removed",
        )
        self.assertTrue(
            os.path.exists(os.path.join(weights_dir, "unet_canopy.pth")),
            "unet_canopy.pth must exist in inference/weights/",
        )
        self.assertTrue(
            os.path.exists(os.path.join(weights_dir, "resnet50_disease.pth")),
            "resnet50_disease.pth must exist in inference/weights/",
        )
        self.assertTrue(self.pipeline.is_real_models_loaded)
        self.assertIsNone(self.pipeline.yolo_model)
        self.assertIsNone(self.pipeline.yolo_tflite_detector)
        self.assertIsNotNone(self.pipeline.unet_model)
        self.assertIsNotNone(self.pipeline.resnet_model)
        self.assertEqual(int(self.pipeline.resnet_model.num_classes), 4)
        self.assertGreaterEqual(int(self.pipeline.unet_model.out_channels), 3)

<<<<<<< HEAD
    def test_model_architectures_and_fp16_checkpoint_loaders(self):
        resnet_4cls = RiceDiscolorationResNet50(num_classes=4, pretrained=False)
=======
    def test_yolo_tflite_detector_live_inference_and_tensor_decoding(self):
        detector = self.pipeline.yolo_tflite_detector
        self.assertIsInstance(detector, YoloV8TFLiteDetector)

        # 1. Run real TFLite interpreter on demo images
        blight_path = os.path.join(self.demo_dir, "demo_blight.jpg")
        dets, summary = detector.detect_with_raw_summary(blight_path)
        self.assertIsInstance(dets, list)
        self.assertIn("max_confidence", summary)
        self.assertEqual(summary["num_anchors"], 8400)

        # 1b. Test single-class BLB [1, 5, 8400] and [1, 8400, 5] + zero-score fallback to Healthy
        tensor_cf5 = np.zeros((1, 5, 8400), dtype=np.float32)
        tensor_cf5[0, 0:4, 15] = [0.5, 0.5, 0.2, 0.2]
        tensor_cf5[0, 4, 15] = 0.87
        decoded_cf5, sum_cf5 = detector.decode_output(tensor_cf5, orig_width=800, orig_height=600)
        self.assertEqual(len(decoded_cf5), 1)
        self.assertEqual(decoded_cf5[0].label, "Bacterial Leaf Blight")
        self.assertEqual(decoded_cf5[0].class_index, 1)
        self.assertEqual(sum_cf5["best_label"], "Bacterial Leaf Blight")

        tensor_cl5_zero = np.zeros((1, 8400, 5), dtype=np.float32)
        decoded_cl5_empty, sum_cl5_empty = detector.decode_output(tensor_cl5_zero, orig_width=800, orig_height=600)
        self.assertEqual(len(decoded_cl5_empty), 0)
        self.assertEqual(sum_cl5_empty["best_label"], "Healthy")

        # 2. Test decoding channels-first [1, 6, 8400] (2-class) and [1, 7, 8400] (legacy 3-class)
        tensor_cf6 = np.zeros((1, 6, 8400), dtype=np.float32)
        tensor_cf6[0, 0:4, 8] = [0.5, 0.5, 0.2, 0.2]
        tensor_cf6[0, 4 + 1, 8] = 0.90  # BLB
        decoded_cf6, _ = detector.decode_output(tensor_cf6, orig_width=1000, orig_height=500)
        self.assertEqual(len(decoded_cf6), 1)
        self.assertEqual(decoded_cf6[0].label, "Bacterial Leaf Blight")

        tensor_cf7 = np.zeros((1, 7, 8400), dtype=np.float32)
        # Anchor 10: normalized coords [0.5, 0.5, 0.2, 0.2], class 1 (BLB) score = 0.88
        tensor_cf7[0, 0:4, 10] = [0.5, 0.5, 0.2, 0.2]
        tensor_cf7[0, 4 + 1, 10] = 0.88
        # Anchor 11: overlapping same-class box with lower confidence = 0.60 (should be suppressed by NMS)
        tensor_cf7[0, 0:4, 11] = [0.51, 0.50, 0.2, 0.2]
        tensor_cf7[0, 4 + 1, 11] = 0.60
        # Anchor 20: legacy class 2 ("White Head") must be suppressed even above threshold
        tensor_cf7[0, 0:4, 20] = [0.2, 0.2, 0.1, 0.1]
        tensor_cf7[0, 4 + 2, 20] = 0.93

        decoded_cf7, _ = detector.decode_output(tensor_cf7, orig_width=1000, orig_height=500)
        self.assertEqual(len(decoded_cf7), 1)
        self.assertEqual(decoded_cf7[0].label, "Bacterial Leaf Blight")
        self.assertAlmostEqual(decoded_cf7[0].confidence, 0.88, places=4)
        self.assertAlmostEqual(decoded_cf7[0].box[0], 400.0, places=1)
        self.assertAlmostEqual(decoded_cf7[0].box[1], 200.0, places=1)
        self.assertAlmostEqual(decoded_cf7[0].box[2], 600.0, places=1)
        self.assertAlmostEqual(decoded_cf7[0].box[3], 300.0, places=1)

        # 3. Test decoding channels-last [1, 8400, 8] with pixel-scale coordinates
        tensor_cl8 = np.zeros((1, 8400, 8), dtype=np.float32)
        tensor_cl8[0, 41, 0:4] = [320.0, 320.0, 128.0, 128.0]
        tensor_cl8[0, 41, 4 + 1] = 0.91  # Class 1: Bacterial Leaf Blight
        # Legacy class 2 ("Dead Heart") and legacy class 3 ("White Head") must both be suppressed
        tensor_cl8[0, 42, 0:4] = [200.0, 200.0, 100.0, 100.0]
        tensor_cl8[0, 42, 4 + 3] = 0.94
        tensor_cl8[0, 43, 0:4] = [100.0, 100.0, 64.0, 64.0]
        tensor_cl8[0, 43, 4 + 2] = 0.95
        decoded_cl8, _ = detector.decode_output(tensor_cl8, orig_width=640, orig_height=640)
        self.assertEqual(len(decoded_cl8), 1)
        self.assertEqual(decoded_cl8[0].label, "Bacterial Leaf Blight")
        self.assertAlmostEqual(decoded_cl8[0].confidence, 0.91, places=4)
        self.assertAlmostEqual(decoded_cl8[0].box[0], 256.0, places=1)
        self.assertAlmostEqual(decoded_cl8[0].box[2], 384.0, places=1)

        # 4. Test rejecting 80-class COCO [1, 84, 8400] without bogus blight detections
        tensor_coco = np.zeros((1, 84, 8400), dtype=np.float32)
        tensor_coco[0, 0:4, 5] = [0.5, 0.5, 0.4, 0.4]
        tensor_coco[0, 4 + 1, 5] = 0.99
        decoded_coco, summary_coco = detector.decode_output(tensor_coco, orig_width=640, orig_height=640)
        self.assertEqual(len(decoded_coco), 0)
        self.assertTrue(summary_coco.get("ignored_non_rice_model"))

        # 5. Test 2-class PyTorch ResNet-50 architecture instantiation
        resnet_2cls = RiceDiscolorationResNet50(num_classes=2, pretrained=False)
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        sample_batch = torch.zeros((2, 3, 224, 224), dtype=torch.float32)
        logits_4cls = resnet_4cls(sample_batch)
        self.assertEqual(tuple(logits_4cls.shape), (2, 4))

<<<<<<< HEAD
=======
        # 6. Test RiceCanopyUNet and PretrainedMobileNetUNet forward_logits + auto checkpoint loader
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        unet_net = RiceCanopyUNet()
        unet_in = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
        self.assertEqual(tuple(unet_net.forward_logits(unet_in).shape), (1, 1, 256, 256))

<<<<<<< HEAD
=======
        from inference.models import PretrainedMobileNetUNet, load_unet_from_checkpoint
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        mb_unet = PretrainedMobileNetUNet(pretrained=False).eval()
        mb_in = torch.rand((1, 3, 384, 384), dtype=torch.float32)
        with torch.no_grad():
            mb_probs = mb_unet(mb_in)
        self.assertEqual(tuple(mb_probs.shape), (1, 1, 384, 384))
        self.assertGreaterEqual(float(mb_probs.min()), 0.0)
        self.assertLessEqual(float(mb_probs.max()), 1.0)
<<<<<<< HEAD

=======
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp_ckpt:
            ckpt_path = tmp_ckpt.name
        try:
            fp16_sd = {
                k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in mb_unet.state_dict().items()
            }
            torch.save(fp16_sd, ckpt_path)
            reloaded_mb = load_unet_from_checkpoint(ckpt_path)
            self.assertIsInstance(reloaded_mb, PretrainedMobileNetUNet)
            self.assertEqual(reloaded_mb.recommended_input_size, 384)
        finally:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

<<<<<<< HEAD
        reloaded_r4 = load_resnet_from_checkpoint(self.pipeline.resnet_weights)
        reloaded_u3 = load_unet_from_checkpoint(self.pipeline.unet_weights)
        self.assertIsInstance(reloaded_r4, RiceDiscolorationResNet50)
        self.assertIsInstance(reloaded_u3, PretrainedResNet34UNet)
        self.assertEqual(int(reloaded_r4.num_classes), 4)
        self.assertEqual(int(reloaded_u3.out_channels), 3)

    def test_grid_tiler_resnet_and_unet_live_forward_execution(self):
=======
    def test_unet_and_resnet_neural_forward_execution(self):
        # Verify U-Net and ResNet-50 execute real forward passes and distinguish healthy vs diseased rice
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        healthy_path = os.path.join(self.demo_dir, "demo_healthy.jpg")
        blight_path = os.path.join(self.demo_dir, "demo_blight.jpg")
        whitehead_path = os.path.join(self.demo_dir, "demo_whitehead.jpg")

        healthy_res = self.pipeline._run_real_models(healthy_path)
        blight_res = self.pipeline._run_real_models(blight_path)
        whitehead_res = self.pipeline._run_real_models(whitehead_path)

        self.assertEqual(healthy_res["status"], "COMPLETED")
        self.assertEqual(healthy_res["cascade_mode"], "grid_sequential")
        self.assertEqual(healthy_res["classification_label"], "Healthy")
        self.assertEqual(healthy_res["severity_score"], 0.0)
        self.assertEqual(healthy_res["stage3_crops_segmented"], 0)
        self.assertFalse(healthy_res["hard_negative_candidate"])
        self.assertIn("GridTiler (512x512) + ResNet-50 (4-Class) + ResNet34-UNet (3-Class)", healthy_res["model_used"])

        self.assertEqual(blight_res["status"], "COMPLETED")
        self.assertEqual(blight_res["cascade_mode"], "grid_sequential")
        self.assertEqual(blight_res["classification_label"], "Bacterial Leaf Blight")
        self.assertGreater(blight_res["severity_score"], 0.0)
        self.assertGreater(blight_res["stage2_confirmed_count"], 0)
        self.assertEqual(blight_res["stage3_crops_segmented"], 1)
        self.assertGreater(
            blight_res["unet_mean_activation"],
            healthy_res["unet_mean_activation"],
        )
        self.assertEqual(
            set(blight_res["resnet_probabilities"].keys()),
            {"Healthy", "Bacterial Leaf Blight"},
        )
        self.assertGreater(
            blight_res["resnet_probabilities"]["Bacterial Leaf Blight"],
            0.5,
        )
        self.assertTrue(len(blight_res["yolo_detections"]) > 0)
        self.assertEqual(len(blight_res["normalized_boxes"]), len(blight_res["yolo_detections"]))
        self.assertTrue(isinstance(blight_res.get("mask_bytes"), bytes) and len(blight_res["mask_bytes"]) > 0)

        # Excluded Whitehead class is never emitted by the 4-class BLB classifier
        self.assertEqual(whitehead_res["status"], "COMPLETED")
        self.assertEqual(whitehead_res["classification_label"], "Healthy")

    def test_edge_cases_missing_image_excluded_classes_and_unicode_paths(self):
        missing_res = self.pipeline._run_real_models(
            "non_existent_path_12345.jpg",
            edge_detections=[{"label": "Bacterial Leaf Blight", "confidence": 0.87}],
        )
        self.assertEqual(missing_res["status"], "COMPLETED")
        self.assertEqual(missing_res["classification_label"], "Bacterial Leaf Blight")

        for legacy_label in ("Dead Heart", "White Head", "Whitehead"):
            excluded_res = self.pipeline._run_real_models(
                "non_existent_path_12345.jpg",
                edge_detections=[{"label": legacy_label, "confidence": 0.92}],
            )
            self.assertEqual(excluded_res["status"], "COMPLETED")
            self.assertEqual(excluded_res["classification_label"], "Healthy")

        # Bright white reflection/patch on green canopy must stay Healthy
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            wh_path = tmp.name
        try:
            wh_small = np.full((128, 128, 3), [34, 139, 34], dtype=np.uint8)
            wh_small[30:90, 40:80] = [230, 235, 235]
            cv2.imwrite(wh_path, wh_small)
            wh_res = self.pipeline._run_real_models(wh_path)
            self.assertEqual(wh_res["status"], "COMPLETED")
            self.assertEqual(wh_res["classification_label"], "Healthy")
            self.assertEqual(wh_res["severity_score"], 0.0)
        finally:
            if os.path.exists(wh_path):
                os.remove(wh_path)

        # Unicode directory & filename on Windows using photographic BLB fixture
        uni_dir = tempfile.mkdtemp(prefix="humay_piña_•_")
        try:
            uni_path = os.path.join(uni_dir, "captura_ñ_•.jpg")
            blight_bgr = self.pipeline._read_image_bgr(os.path.join(self.demo_dir, "demo_blight.jpg"))
            self.assertIsNotNone(blight_bgr)
            self.assertTrue(self.pipeline._write_image_bgr(uni_path, blight_bgr))
            uni_res = self.pipeline.process_image(uni_path)
            self.assertEqual(uni_res["status"], "COMPLETED")
            self.assertEqual(uni_res["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(uni_res["severity_score"], 0.0)
            self.assertTrue(len(uni_res["mask_relative_path"]) > 0)
        finally:
            shutil.rmtree(uni_dir, ignore_errors=True)

    def test_upload_corrupted_and_malformed_edge_payloads(self):
        import io
        import json
        from PIL import Image
        from django.test import override_settings
        from rest_framework.test import APIClient
        from core.models import DroneFlight, CloudInferenceResult, EdgeInferenceResult

        client = APIClient()
        flight = DroneFlight.objects.create(title="Edge Robustness Flight")

        def make_png(mode="RGBA"):
            buf = io.BytesIO()
            color = 120 if mode == "L" else (34, 139, 34, 255)[: len(mode)]
            Image.new(mode, (128, 128), color=color).save(buf, "PNG")
            buf.name = f"test_{mode}.png"
            buf.seek(0)
            return buf

        with override_settings(CELERY_TASK_ALWAYS_EAGER=True):
            resp1 = client.post(
                "/api/images/upload/",
                {
                    "flight_id": flight.id,
                    "latitude": "",
                    "longitude": "",
                    "altitude": "",
                    "file": make_png("RGBA"),
                    "edge_detections": json.dumps(
                        {"label": "Whitehead", "confidence": 0.91, "boxes": [[10, 10, 60, 60]]}
                    ),
                },
                format="multipart",
            )
            self.assertEqual(resp1.status_code, 202)
            img1_id = resp1.json()["image_id"]
            res1 = CloudInferenceResult.objects.get(image_id=img1_id)
            self.assertEqual(res1.status, "COMPLETED")
            self.assertEqual(res1.classification_label, "Healthy")

            resp2 = client.post(
                "/api/images/upload/",
                {
                    "flight_id": flight.id,
                    "file": make_png("L"),
                    "edge_detections": "[null]",
                },
                format="multipart",
            )
            self.assertEqual(resp2.status_code, 202)
            img2_id = resp2.json()["image_id"]
            res2 = CloudInferenceResult.objects.get(image_id=img2_id)
            self.assertEqual(res2.status, "COMPLETED")
            edge2 = EdgeInferenceResult.objects.get(image_id=img2_id)
            self.assertEqual(edge2.model_used, "grid_resnet50_4class")

            retry_resp = client.post(f"/api/images/{img2_id}/retry/")
            self.assertEqual(retry_resp.status_code, 200)
            self.assertEqual(retry_resp.json()["image"]["cloud_result"]["status"], "COMPLETED")

    def test_soil_mask_and_edge_preservation_guards(self):
        import io
        import json
        from PIL import Image
        from django.test import override_settings
        from rest_framework.test import APIClient
        from core.models import DroneFlight, CloudInferenceResult, EdgeInferenceResult

        patch_bgr = np.full((120, 120, 3), [34, 139, 34], dtype=np.uint8)
        patch_bgr[10:50, 10:50] = [175, 180, 185]  # dry gray-tan mud (V=185, S=14)
        patch_bgr[60:100, 60:100] = [230, 235, 235]  # bright white lesion
        masks = CloudInferencePipeline._compute_hsv_masks(patch_bgr)
        self.assertTrue(bool(np.all(masks["soil_mask"][15:45, 15:45])))
        self.assertFalse(bool(np.any(masks["white_mask"][15:45, 15:45])))
        self.assertFalse(bool(np.any(masks["yellow_brown_mask"][15:45, 15:45])))
        self.assertTrue(bool(np.all(masks["white_mask"][65:95, 65:95])))

<<<<<<< HEAD
        # Verify EdgeInferenceResult keeps original Edge label when Cloud predicts Healthy
=======
        # 2. Minor dry specks (1%..10% HSV) + strong ResNet Healthy must NOT fall back to BLB
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            speck_path = tmp.name
        try:
            speck_bgr = np.full((200, 200, 3), [34, 139, 34], dtype=np.uint8)
            speck_bgr[80:115, 80:115] = [35, 165, 215]  # ~3% minor yellow-brown speck
            cv2.imwrite(speck_path, speck_bgr)

            with patch.object(
                self.pipeline,
                "_run_resnet_with_rois",
                return_value=(np.array([0.92, 0.08], dtype=np.float32), "Healthy", 0.92),
            ), patch.object(
                self.pipeline,
                "unet_model",
                None,
            ), patch.object(
                self.pipeline,
                "yolo_tflite_detector",
                None,
            ):
                res_healthy = self.pipeline._run_real_models(speck_path)
            self.assertEqual(res_healthy["classification_label"], "Healthy")
            self.assertEqual(res_healthy["severity_score"], 0.0)
        finally:
            if os.path.exists(speck_path):
                os.remove(speck_path)

        # 3. Dull pale reflections must stay in 2-class taxonomy and never emit White Head
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            blb_pale_path = tmp.name
        try:
            blb_pale = np.full((200, 200, 3), [34, 139, 34], dtype=np.uint8)
            blb_pale[20:140, 20:140] = [148, 178, 178]  # dull pale straw/mud (S=43, V=178)
            cv2.imwrite(blb_pale_path, blb_pale)

            with patch.object(
                self.pipeline,
                "_run_resnet_with_rois",
                return_value=(np.array([0.35, 0.65], dtype=np.float32), "Bacterial Leaf Blight", 0.65),
            ):
                res_blb = self.pipeline._run_real_models(blb_pale_path)
            self.assertEqual(res_blb["classification_label"], "Bacterial Leaf Blight")
        finally:
            if os.path.exists(blb_pale_path):
                os.remove(blb_pale_path)

        # 4. Non-neural HSV speck ROIs weight full-frame Healthy higher than neural YOLO ROIs
        class _DummyResNet(torch.nn.Module):
            def forward(self, x):
                # Row 0 = full image (Healthy 0.85), Row 1 = ROI (BLB 0.95)
                out = torch.tensor([[1.7346, 0.0], [0.0, 2.9444]], dtype=torch.float32)
                return out[: x.shape[0]]

        orig_resnet = self.pipeline.resnet_model
        try:
            self.pipeline.resnet_model = _DummyResNet()
            dummy_rgb = np.full((224, 224, 3), 100, dtype=np.uint8)
            _, lbl_hsv, _ = self.pipeline._run_resnet_with_rois(
                dummy_rgb, roi_boxes=[[40, 40, 120, 120]], rois_are_neural=False
            )
            _, lbl_yolo, _ = self.pipeline._run_resnet_with_rois(
                dummy_rgb, roi_boxes=[[40, 40, 120, 120]], rois_are_neural=True
            )
            self.assertEqual(lbl_hsv, "Healthy")
            self.assertEqual(lbl_yolo, "Bacterial Leaf Blight")
        finally:
            self.pipeline.resnet_model = orig_resnet

    def test_cloud_overrides_false_positive_edge_label_and_calibrates_confidence(self):
        import io
        import json
        from unittest.mock import patch
        from PIL import Image
        from django.test import override_settings
        from rest_framework.test import APIClient
        from core.models import DroneFlight, CloudInferenceResult, EdgeInferenceResult

        # 1. High-res aerial frame where Edge guessed "White Head" (no boxes)
        #    but ResNet-50 sees Healthy (0.85) & U-Net activation is low -> Cloud corrects to Healthy.
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            aerial_path = tmp.name
        try:
            aerial = np.full((800, 1000, 3), [34, 139, 34], dtype=np.uint8)
            aerial[100:260, 100:260] = [180, 195, 200]
            cv2.imwrite(aerial_path, aerial)

            with patch.object(
                self.pipeline,
                "_run_resnet_with_rois",
                return_value=(np.array([0.85, 0.15], dtype=np.float32), "Healthy", 0.85),
            ):
                res_override = self.pipeline._run_real_models(
                    aerial_path,
                    edge_detections=[{"label": "White Head", "confidence": 0.83}],
                )
            self.assertEqual(res_override["classification_label"], "Healthy")
            self.assertEqual(res_override["severity_score"], 0.0)
            self.assertAlmostEqual(res_override["confidence_score"], 0.85, places=2)

            # 2. When lesion pixels exist and ResNet-50 predicts BLB (0.52) against an edge White Head
            #    hint (no boxes), Cloud chooses BLB with calibrated ~0.52 confidence (not >= 0.78 floor).
            blb_aerial = np.full((800, 1000, 3), [34, 139, 34], dtype=np.uint8)
            blb_aerial[120:420, 180:520] = [35, 165, 215]  # ~12.8% necrotic yellow-brown lesion
            cv2.imwrite(aerial_path, blb_aerial)
            with patch.object(
                self.pipeline,
                "_run_resnet_with_rois",
                return_value=(np.array([0.48, 0.52], dtype=np.float32), "Bacterial Leaf Blight", 0.52),
            ), patch.object(
                self.pipeline,
                "yolo_tflite_detector",
                None,
            ):
                res_blb = self.pipeline._run_real_models(
                    aerial_path,
                    edge_detections=[{"label": "White Head", "confidence": 0.83}],
                )
            self.assertEqual(res_blb["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(res_blb["severity_score"], 0.0)
            self.assertAlmostEqual(res_blb["confidence_score"], 0.52, places=2)
        finally:
            if os.path.exists(aerial_path):
                os.remove(aerial_path)

        # 3. Verify EdgeInferenceResult keeps original Edge label even if Cloud overrides to Healthy
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
        client = APIClient()
        flight = DroneFlight.objects.create(title="Edge Preservation Flight")
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), color=(34, 139, 34)).save(buf, "JPEG")
        buf.name = "healthy_field.jpg"
        buf.seek(0)

        with override_settings(CELERY_TASK_ALWAYS_EAGER=True):
            resp = client.post(
                "/api/images/upload/",
                {
                    "flight_id": flight.id,
                    "file": buf,
                    "edge_detections": json.dumps(
                        {"label": "White Head", "confidence": 0.83, "boxes": []}
                    ),
                },
                format="multipart",
            )
        self.assertEqual(resp.status_code, 202)
        img_id = resp.json()["image_id"]
        edge_rec = EdgeInferenceResult.objects.get(image_id=img_id)
        cloud_rec = CloudInferenceResult.objects.get(image_id=img_id)
        self.assertEqual(edge_rec.classification_label, "White Head")
        self.assertAlmostEqual(edge_rec.confidence_score, 0.83, places=2)
        self.assertEqual(cloud_rec.classification_label, "Healthy")


<<<<<<< HEAD
class DirectGridCascadeTests(TestCase):
    def _make_blank_pipeline(self):
        """Constructs an isolated CloudInferencePipeline without loading weight files."""
        from unittest.mock import patch
=======
class SequentialCascadeTests(TestCase):
    def _make_blank_pipeline(self):
        """Constructs an isolated CloudInferencePipeline without loading weight files."""
        from unittest.mock import patch

        with patch.object(CloudInferencePipeline, "_load_models_if_available", return_value=None):
            pipe = CloudInferencePipeline()
        pipe.device = torch.device("cpu")
        pipe.is_real_models_loaded = True
        return pipe

    def test_sahi_tile_coordinates_and_env_config(self):
        from unittest.mock import MagicMock, patch
        from inference.sahi_slicer import (
            SahiTFLiteSlicer,
            compute_tile_coordinates,
            get_sahi_conf_threshold,
            get_sahi_max_stage2_boxes,
            get_sahi_overlap_ratio,
            get_sahi_tile_size,
        )

        tiles_1024 = compute_tile_coordinates(4000, 3000, tile_size=1024, overlap_ratio=0.20)
        tiles_640 = compute_tile_coordinates(4000, 3000, tile_size=640, overlap_ratio=0.20)
        tiles_small = compute_tile_coordinates(800, 600, tile_size=1024, overlap_ratio=0.20)
        self.assertEqual(len(tiles_1024), 20)
        self.assertEqual(len(tiles_640), 48)
        self.assertEqual(tiles_small, [(0, 0, 800, 600)])

        mock_det = MagicMock()
        mock_det._ensure_bgr_uint8.side_effect = lambda arr: arr
        mock_det.detect_with_raw_summary.return_value = (
            [],
            {"max_confidence": 0.1, "best_class_index": 0, "best_label": "Healthy"},
        )
        slicer = SahiTFLiteSlicer(mock_det, include_full_frame=False)
        img = np.zeros((1000, 1000, 3), dtype=np.uint8)

        with patch.dict(
            os.environ,
            {
                "SAHI_TILE_SIZE": "640",
                "SAHI_OVERLAP_RATIO": "0.25",
                "SAHI_CONF_THRESHOLD": "0.28",
                "SAHI_MAX_STAGE2_BOXES": "12",
            },
        ):
            self.assertEqual(get_sahi_tile_size(), 640)
            self.assertAlmostEqual(get_sahi_overlap_ratio(), 0.25, places=4)
            self.assertAlmostEqual(get_sahi_conf_threshold(), 0.28, places=4)
            self.assertEqual(get_sahi_max_stage2_boxes(), 12)

            _, summary = slicer.detect_sliced(img)
            self.assertTrue(summary["tiled_inference"])
            self.assertEqual(summary["sahi_tile_size"], 640)
            self.assertAlmostEqual(summary["sahi_overlap_ratio"], 0.25, places=4)
            self.assertAlmostEqual(summary["sahi_conf_threshold"], 0.28, places=4)
            self.assertEqual(summary["sahi_tiles"], 4)
            for call in mock_det.detect_with_raw_summary.call_args_list:
                self.assertAlmostEqual(call.kwargs["confidence_threshold"], 0.28, places=4)

    def test_sahi_nmm_nms_merge_and_top20_cap(self):
        from inference.sahi_slicer import merge_detections_nmm_nms

        seam_a = DetectionResult(1, "Bacterial Leaf Blight", 0.72, [100.0, 100.0, 220.0, 220.0])
        seam_b = DetectionResult(1, "Bacterial Leaf Blight", 0.55, [145.0, 105.0, 245.0, 215.0])
        nested = DetectionResult(1, "Bacterial Leaf Blight", 0.61, [120.0, 120.0, 170.0, 170.0])
        distinct = DetectionResult(1, "Bacterial Leaf Blight", 0.48, [400.0, 400.0, 500.0, 500.0])

        merged = merge_detections_nmm_nms(
            [seam_a, seam_b, nested, distinct],
            iou_threshold=0.45,
            ios_threshold=0.55,
        )
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0].confidence, 0.72, places=4)
        self.assertEqual(merged[0].box, [100.0, 100.0, 245.0, 220.0])
        self.assertAlmostEqual(merged[1].confidence, 0.48, places=4)

        pipe = self._make_blank_pipeline()

        class _AcceptAll4ResNet(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                logits = torch.full((x.shape[0], 4), -5.0, dtype=torch.float32)
                logits[:, 0] = 5.0  # BLB
                return logits

        pipe.resnet_model = _AcceptAll4ResNet()
        pipe._resnet_num_classes = 4
        rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
        candidates = [
            {
                "class_index": 1,
                "label": "Bacterial Leaf Blight",
                "confidence": round(0.10 + i * 0.02, 4),
                "box": [float((i % 7) * 120), float((i // 7) * 120), float((i % 7) * 120 + 80), float((i // 7) * 120 + 80)],
            }
            for i in range(35)
        ]

        res = pipe._filter_crops_with_resnet(rgb, candidates)
        self.assertEqual(res["evaluated_count"], 20)
        self.assertEqual(res["dropped_by_cap_count"], 15)
        self.assertEqual(len(res["confirmed_detections"]), 20)
        confs = [d["confidence"] for d in res["confirmed_detections"]]
        expected_top20 = sorted([c["confidence"] for c in candidates], reverse=True)[:20]
        self.assertEqual(confs, expected_top20)

    def test_stage2_four_class_resnet_filtering_and_stage3_short_circuit(self):
        pipe = self._make_blank_pipeline()

        class _FourClassFilterMock(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                rows = torch.tensor(
                    [
                        [5.0, -3.0, -3.0, -3.0],  # 0: BLB
                        [-3.0, 5.0, -3.0, -3.0],  # 1: Healthy_Canopy
                        [-3.0, -3.0, 5.0, -3.0],  # 2: Dead_Lower_Leaves
                        [-3.0, -3.0, -3.0, 5.0],  # 3: Glare_Water_Soil
                    ],
                    dtype=torch.float32,
                )
                return rows[: x.shape[0]]

        pipe.resnet_model = _FourClassFilterMock()
        pipe._resnet_num_classes = 4
        rgb = np.full((300, 300, 3), 120, dtype=np.uint8)
        cands = [
            {"confidence": 0.90, "box": [10.0, 10.0, 60.0, 60.0]},
            {"confidence": 0.80, "box": [70.0, 10.0, 120.0, 60.0]},
            {"confidence": 0.70, "box": [130.0, 10.0, 180.0, 60.0]},
            {"confidence": 0.60, "box": [190.0, 10.0, 240.0, 60.0]},
        ]
        s2 = pipe._filter_crops_with_resnet(rgb, cands)
        self.assertEqual(len(s2["confirmed_detections"]), 1)
        self.assertEqual(s2["confirmed_detections"][0]["resnet_class"], "BLB")
        self.assertEqual(
            [r["resnet_class"] for r in s2["rejected_crops"]],
            ["Healthy_Canopy", "Dead_Lower_Leaves", "Glare_Water_Soil"],
        )

        # Now verify Stage 3 U-Net is skipped (0 forward calls) when Stage 2 rejects every candidate
        class _AllReject4ResNet(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                logits = torch.full((x.shape[0], 4), -4.0, dtype=torch.float32)
                if x.shape[0] >= 1:
                    logits[0, 2] = 5.0  # Dead_Lower_Leaves
                if x.shape[0] >= 2:
                    logits[1, 3] = 5.0  # Glare_Water_Soil
                if x.shape[0] > 2:
                    logits[2:, 1] = 5.0
                return logits

        class _CountingUNet(torch.nn.Module):
            out_channels = 3
            recommended_input_size = 64

            def __init__(self):
                super().__init__()
                self.call_count = 0

            def forward(self, x):
                self.call_count += 1
                probs = torch.zeros((x.shape[0], 3, x.shape[2], x.shape[3]), dtype=torch.float32)
                probs[:, 1] = 1.0
                return probs

        class _FixedYolo:
            def _read_image_bgr(self, path):
                return cv2.imread(path)

            def _ensure_bgr_uint8(self, arr):
                return arr

            def detect_with_raw_summary(self, img_bgr, confidence_threshold=None, iou_threshold=None):
                return (
                    [
                        DetectionResult(1, "Bacterial Leaf Blight", 0.52, [10.0, 10.0, 70.0, 70.0]),
                        DetectionResult(1, "Bacterial Leaf Blight", 0.41, [110.0, 110.0, 170.0, 170.0]),
                    ],
                    {"max_confidence": 0.52, "best_class_index": 1, "best_label": "Bacterial Leaf Blight"},
                )

        counting_unet = _CountingUNet()
        pipe.resnet_model = _AllReject4ResNet()
        pipe._resnet_num_classes = 4
        pipe.unet_model = counting_unet
        pipe._unet_out_channels = 3
        pipe.yolo_tflite_detector = _FixedYolo()
        pipe.sahi_slicer = None

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img_path = tmp.name
        try:
            cv2.imwrite(img_path, np.full((240, 240, 3), 80, dtype=np.uint8))
            out = pipe._run_real_models(img_path)
            self.assertEqual(counting_unet.call_count, 0)
            self.assertEqual(out["cascade_mode"], "sequential")
            self.assertEqual(out["classification_label"], "Healthy")
            self.assertEqual(out["severity_score"], 0.0)
            self.assertEqual(out["yolo_detections"], [])
            self.assertTrue(out["hard_negative_candidate"])
            self.assertEqual(len(out["rejected_crops"]), 2)
            self.assertEqual(
                [r["resnet_class"] for r in out["rejected_crops"]],
                ["Dead_Lower_Leaves", "Glare_Water_Soil"],
            )
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)

    def test_stage3_three_class_unet_severity_formula_and_uint8_canvas_dedup(self):
        pipe = self._make_blank_pipeline()

        class _Scripted3ClassUNet(torch.nn.Module):
            out_channels = 3
            recommended_input_size = 64

            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                probs = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
                if self.calls == 1:
                    # Top half: Healthy (1), Bottom-right quarter: BLB (2), Rest: Background (0)
                    probs[0, 1, :32, :] = 1.0
                    probs[0, 2, 32:, 32:] = 1.0
                    probs[0, 0, 32:, :32] = 1.0
                else:
                    # Half Background (0), Half BLB (2) overlapping part of crop 1
                    probs[0, 0, :, :32] = 1.0
                    probs[0, 2, :, 32:] = 1.0
                return probs

        scripted_unet = _Scripted3ClassUNet()
        pipe.unet_model = scripted_unet
        pipe._unet_out_channels = 3

        img_bgr = np.full((200, 200, 3), 90, dtype=np.uint8)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        confirmed = [
            {"box": [20.0, 20.0, 120.0, 120.0], "confidence": 0.85},
            {"box": [60.0, 40.0, 160.0, 140.0], "confidence": 0.78},
        ]
        s3 = pipe._segment_confirmed_crops_unet(img_bgr, rgb, confirmed)
        canvas = s3["label_canvas"]
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertEqual(canvas.shape, (200, 200))
        self.assertEqual(s3["crops_segmented"], 2)

        blb_px = int(np.count_nonzero(canvas == 2))
        healthy_px = int(np.count_nonzero(canvas == 1))
        bg_px = int(np.count_nonzero(canvas == 0))
        self.assertGreater(blb_px, 0)
        self.assertGreater(healthy_px, 0)
        self.assertGreater(bg_px, 0)
        expected_sev = round((blb_px / (healthy_px + blb_px)) * 100.0, 2)
        self.assertAlmostEqual(s3["severity_score"], expected_sev, places=2)

        # Full end-to-end sequential cascade with 4-class ResNet + 3-class U-Net
        class _ConfirmAll4ResNet(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                logits = torch.full((x.shape[0], 4), -4.0, dtype=torch.float32)
                logits[:, 0] = 5.0
                return logits

        class _SingleBoxYolo:
            def _read_image_bgr(self, path):
                return cv2.imread(path)

            def _ensure_bgr_uint8(self, arr):
                return arr

            def detect_with_raw_summary(self, img_bgr, confidence_threshold=None, iou_threshold=None):
                return (
                    [DetectionResult(1, "Bacterial Leaf Blight", 0.34, [20.0, 20.0, 120.0, 120.0])],
                    {"max_confidence": 0.34, "best_class_index": 1, "best_label": "Bacterial Leaf Blight"},
                )

        pipe.resnet_model = _ConfirmAll4ResNet()
        pipe._resnet_num_classes = 4
        pipe.unet_model = _Scripted3ClassUNet()
        pipe._unet_out_channels = 3
        pipe.yolo_tflite_detector = _SingleBoxYolo()
        pipe.sahi_slicer = None

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, img_bgr)
            out = pipe._run_real_models(tmp_path)
            self.assertEqual(out["cascade_mode"], "sequential")
            self.assertEqual(out["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(out["severity_score"], 0.0)
            self.assertEqual(set(out["resnet_probabilities"].keys()), {"Healthy", "Bacterial Leaf Blight"})
            self.assertEqual(set(out["resnet_4class_probabilities"].keys()), set(pipe.RESNET_4_CLASSES))
            self.assertEqual(out["stage3_crops_segmented"], 1)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_graceful_legacy_two_class_resnet_and_one_channel_unet_cascade(self):
        pipe = self._make_blank_pipeline()

        class _TwoClassBlbResNet(torch.nn.Module):
            num_classes = 2

            def forward(self, x):
                logits = torch.zeros((x.shape[0], 2), dtype=torch.float32)
                logits[:, 1] = 4.5  # Bacterial Leaf Blight
                return logits

        class _TwoClassHealthyResNet(torch.nn.Module):
            num_classes = 2

            def forward(self, x):
                logits = torch.zeros((x.shape[0], 2), dtype=torch.float32)
                logits[:, 0] = 4.5  # Healthy
                return logits

        class _LegacyOneBoxYolo:
            def _read_image_bgr(self, path):
                return cv2.imread(path)

            def _ensure_bgr_uint8(self, arr):
                return arr

            def detect_with_raw_summary(self, img_bgr, confidence_threshold=None, iou_threshold=None):
                return (
                    [DetectionResult(1, "Bacterial Leaf Blight", 0.31, [40.0, 40.0, 180.0, 180.0])],
                    {"max_confidence": 0.31, "best_class_index": 1, "best_label": "Bacterial Leaf Blight"},
                )

        pipe.unet_model = RiceCanopyUNet(out_channels=1).eval()
        pipe._unet_out_channels = 1
        pipe.yolo_tflite_detector = _LegacyOneBoxYolo()
        pipe.sahi_slicer = None

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            img = np.full((240, 240, 3), [34, 139, 34], dtype=np.uint8)
            img[60:160, 60:160] = [30, 120, 185]  # yellow-brown lesion inside box
            cv2.imwrite(tmp_path, img)

            pipe.resnet_model = _TwoClassBlbResNet()
            pipe._resnet_num_classes = 2
            res_blb = pipe._run_real_models(tmp_path)
            self.assertEqual(res_blb["cascade_mode"], "sequential")
            self.assertEqual(res_blb["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(res_blb["severity_score"], 0.0)
            self.assertIsNone(res_blb["resnet_4class_probabilities"])

            pipe.resnet_model = _TwoClassHealthyResNet()
            pipe._resnet_num_classes = 2
            res_healthy = pipe._run_real_models(tmp_path)
            self.assertEqual(res_healthy["cascade_mode"], "sequential")
            self.assertEqual(res_healthy["classification_label"], "Healthy")
            self.assertEqual(res_healthy["severity_score"], 0.0)
            self.assertTrue(res_healthy["hard_negative_candidate"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class HardNegativeFlywheelTests(TestCase):
    def setUp(self):
        self._created_files = []

    def tearDown(self):
        from core.models import HardNegativeSample

        for hn in HardNegativeSample.objects.all():
            if hn.crop_file and getattr(hn.crop_file, "name", None):
                try:
                    hn.crop_file.delete(save=False)
                except Exception:
                    pass
        for fp in self._created_files:
            if fp and os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    def test_task_saves_hard_negative_crops_capped_at_top5(self):
        import io
        from unittest.mock import MagicMock, patch
        from PIL import Image
        from django.core.files.uploadedfile import SimpleUploadedFile
        from django.utils import timezone
        from core.models import CloudInferenceResult, DroneFlight, HardNegativeSample, ImageCapture
        from inference.tasks import process_cloud_inference_task

        flight = DroneFlight.objects.create(title="Flywheel Cap Flight")
        buf = io.BytesIO()
        Image.new("RGB", (400, 400), color=(60, 120, 50)).save(buf, "JPEG")
        img_file = SimpleUploadedFile("flywheel_cap.jpg", buf.getvalue(), content_type="image/jpeg")
        capture = ImageCapture.objects.create(
            flight=flight,
            latitude=14.1,
            longitude=121.2,
            file=img_file,
        )

        confs = [0.55, 0.97, 0.62, 0.89, 0.71, 0.94, 0.85, 0.91]
        classes = [
            "Healthy_Canopy",
            "Glare_Water_Soil",
            "Dead_Lower_Leaves",
            "Dead_Lower_Leaves",
            "Healthy_Canopy",
            "Glare_Water_Soil",
            "Dead_Lower_Leaves",
            "Healthy_Canopy",
        ]
        rejected_crops = [
            {
                "box": [float(10 + i * 35), 20.0, float(40 + i * 35), 70.0],
                "yolo_confidence": 0.30 + i * 0.02,
                "resnet_class": classes[i],
                "resnet_confidence": confs[i],
            }
            for i in range(8)
        ]

        mock_pipeline = MagicMock()
        mock_pipeline.is_real_models_loaded = True
        mock_pipeline.process_image.return_value = {
            "model_used": "YOLOv8-TFLite (SAHI) + ResNet-50 (4-Class) + ResNet34-UNet (3-Class)",
            "classification_label": "Healthy",
            "confidence_score": 0.97,
            "severity_score": 0.0,
            "treatment_recommendation": "Canopy is healthy.",
            "mask_relative_path": "",
            "mask_bytes": None,
            "yolo_detections": [],
            "normalized_boxes": [],
            "resnet_4class_probabilities": {
                "BLB": 0.03,
                "Healthy_Canopy": 0.25,
                "Dead_Lower_Leaves": 0.32,
                "Glare_Water_Soil": 0.40,
            },
            "rejected_crops": rejected_crops,
            "hard_negative_candidate": True,
            "processed_at": timezone.now(),
            "status": "COMPLETED",
        }

        try:
            with patch("inference.tasks.get_inference_pipeline", return_value=mock_pipeline):
                result = process_cloud_inference_task(capture.id)
                self.assertEqual(result["classification"], "Healthy")

                cloud_res = CloudInferenceResult.objects.get(image=capture)
                self.assertTrue(cloud_res.is_hard_negative)
                self.assertEqual(cloud_res.resnet_4class_probabilities["Glare_Water_Soil"], 0.40)

                saved = list(HardNegativeSample.objects.filter(image=capture))
                self.assertEqual(len(saved), 5)
                saved_confs = sorted([round(s.resnet_confidence, 2) for s in saved], reverse=True)
                self.assertEqual(saved_confs, sorted(confs, reverse=True)[:5])
                for s in saved:
                    self.assertTrue(bool(s.crop_file.name))
                    with s.crop_file.open("rb") as f:
                        self.assertGreater(len(f.read()), 100)

                # Re-running the task must remain idempotent (still 5 crops, no duplicates)
                process_cloud_inference_task(capture.id)
                self.assertEqual(HardNegativeSample.objects.filter(image=capture).count(), 5)
        finally:
            if capture.file and getattr(capture.file, "name", None):
                capture.file.delete(save=False)

    def test_hard_negative_list_and_spooled_zip_export_layout(self):
        import io
        import json
        import zipfile
        from PIL import Image
        from django.core.files.base import ContentFile
        from rest_framework.test import APIClient
        from core.models import DroneFlight, HardNegativeSample, ImageCapture

        flight = DroneFlight.objects.create(title="Export Zip Flight")
        img_buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(80, 110, 40)).save(img_buf, "JPEG")
        jpg_bytes = img_buf.getvalue()

        capture = ImageCapture.objects.create(
            flight=flight,
            latitude=14.15,
            longitude=121.25,
            file=ContentFile(jpg_bytes, name="orig_capture.jpg"),
        )
        try:
            specs = [
                ("Dead_Lower_Leaves", 0.91, "stage2_crop"),
                ("Glare_Water_Soil", 0.88, "stage2_crop"),
                ("Healthy_Canopy", 0.84, "stage2_crop"),
                ("Healthy_Canopy", 0.79, "edge_false_positive"),
            ]
            for idx, (cls_name, conf, src_trigger) in enumerate(specs):
                sample = HardNegativeSample(
                    image=capture,
                    flight=flight,
                    resnet_class=cls_name,
                    resnet_confidence=conf,
                    yolo_confidence=0.28,
                    bounding_box=[5.0, 5.0, 45.0, 45.0] if src_trigger == "stage2_crop" else [],
                    source_trigger=src_trigger,
                )
                sample.crop_file.save(f"export_test_{idx}.jpg", ContentFile(jpg_bytes), save=False)
                sample.save()

            client = APIClient()
            list_resp = client.get("/api/hard-negatives/")
            self.assertEqual(list_resp.status_code, 200)
            list_data = list_resp.json()
            self.assertEqual(list_data["total_count"], 4)
            self.assertEqual(list_data["unexported_count"], 4)
            self.assertEqual(list_data["counts_by_class"]["Dead_Lower_Leaves"], 1)
            self.assertEqual(list_data["counts_by_class"]["Glare_Water_Soil"], 1)
            self.assertEqual(list_data["counts_by_class"]["Healthy_Canopy"], 2)
            self.assertEqual(len(list_data["samples"]), 4)

            export_resp = client.get("/api/hard-negatives/export/?limit=3")
            self.assertEqual(export_resp.status_code, 200)
            self.assertEqual(export_resp["Content-Type"], "application/zip")
            zip_bytes = b"".join(export_resp.streaming_content)
            export_resp.close()

            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = zf.namelist()
                self.assertIn("manifest.json", names)
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest["total_samples"], 3)
                self.assertEqual(manifest["limit"], 3)
                image_entries = [n for n in names if n.endswith(".jpg")]
                self.assertEqual(len(image_entries), 3)
                self.assertTrue(
                    all(
                        n.startswith("resnet/") or n.startswith("yolo_negatives/")
                        for n in image_entries
                    )
                )

            self.assertEqual(HardNegativeSample.objects.filter(exported=True).count(), 3)
            self.assertEqual(HardNegativeSample.objects.filter(exported=False).count(), 1)

            # Second export with only_unexported=true gets only the 1 remaining sample
            export_rem = client.get("/api/hard-negatives/export/?only_unexported=true")
            self.assertEqual(export_rem.status_code, 200)
            rem_bytes = b"".join(export_rem.streaming_content)
            export_rem.close()
            with zipfile.ZipFile(io.BytesIO(rem_bytes), "r") as zf:
                manifest_rem = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest_rem["total_samples"], 1)
                self.assertEqual(HardNegativeSample.objects.filter(exported=True).count(), 4)
        finally:
            if capture.file and getattr(capture.file, "name", None):
                capture.file.delete(save=False)

    def test_image_list_flight_metadata_and_flight_id_filter(self):
        import io
        from PIL import Image
        from django.core.files.base import ContentFile
        from rest_framework.test import APIClient
        from core.models import DroneFlight, ImageCapture

        flight_a = DroneFlight.objects.create(title="Mission Alpha", farm_name="Plot A1")
        flight_b = DroneFlight.objects.create(title="Mission Beta", farm_name="Plot B2")

        img_buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(40, 120, 40)).save(img_buf, "JPEG")
        jpg = img_buf.getvalue()

        cap_a = ImageCapture.objects.create(
            flight=flight_a,
            latitude=14.1,
            longitude=121.1,
            file=ContentFile(jpg, name="alpha_1.jpg"),
        )
        cap_b = ImageCapture.objects.create(
            flight=flight_b,
            latitude=14.2,
            longitude=121.2,
            file=ContentFile(jpg, name="beta_1.jpg"),
        )
        try:
            client = APIClient()
            all_resp = client.get("/api/images/")
            self.assertEqual(all_resp.status_code, 200)
            by_id = {row["id"]: row for row in all_resp.json()}
            self.assertIn(cap_a.id, by_id)
            row_a = by_id[cap_a.id]
            self.assertEqual(row_a["flight"], flight_a.id)
            self.assertEqual(row_a["flight_id"], flight_a.id)
            self.assertEqual(row_a["flight_title"], "Mission Alpha")
            self.assertEqual(row_a["farm_name"], "Plot A1")
            self.assertTrue(bool(row_a.get("flight_start_time")))

            filtered_resp = client.get(f"/api/images/?flight_id={flight_b.id}")
            self.assertEqual(filtered_resp.status_code, 200)
            filtered = filtered_resp.json()
            self.assertEqual([r["id"] for r in filtered], [cap_b.id])
            self.assertEqual(filtered[0]["flight_title"], "Mission Beta")
        finally:
            for c in (cap_a, cap_b):
                if c.file and getattr(c.file, "name", None):
                    c.file.delete(save=False)

>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48

        with patch.object(CloudInferencePipeline, "_load_models_if_available", return_value=None):
            pipe = CloudInferencePipeline()
        pipe.device = torch.device("cpu")
        pipe.is_real_models_loaded = True
        return pipe

    def test_grid_tiler_coordinates_and_env_config(self):
        from unittest.mock import patch
        from inference.grid_tiler import (
            generate_grid_tiles,
            get_grid_blb_conf_threshold,
            get_grid_max_unet_tiles,
            get_grid_overlap_ratio,
            get_grid_resnet_batch_size,
            get_grid_tile_size,
        )

        # Default 12MP (4000x3000) -> 8x6 = 48 clean edge-snapped 512x512 tiles
        tiles_12mp = generate_grid_tiles(4000, 3000, tile_size=512, overlap_ratio=0.0)
        self.assertEqual(len(tiles_12mp), 48)
        for x1, y1, x2, y2 in tiles_12mp:
            self.assertEqual(x2 - x1, 512)
            self.assertEqual(y2 - y1, 512)

        tiles_800 = generate_grid_tiles(800, 600, tile_size=512, overlap_ratio=0.0)
        self.assertEqual(len(tiles_800), 4)
        self.assertEqual(tiles_800, [(0, 0, 512, 512), (288, 0, 800, 512), (0, 88, 512, 600), (288, 88, 800, 600)])

        tiles_small = generate_grid_tiles(300, 300, tile_size=512, overlap_ratio=0.0)
        self.assertEqual(tiles_small, [(0, 0, 300, 300)])

        with patch.dict(
            os.environ,
            {
                "GRID_TILE_SIZE": "640",
                "GRID_OVERLAP_RATIO": "0.15",
                "GRID_BLB_CONF_THRESHOLD": "0.60",
                "GRID_RESNET_BATCH_SIZE": "12",
                "GRID_MAX_UNET_TILES": "10",
            },
        ):
            self.assertEqual(get_grid_tile_size(), 640)
            self.assertAlmostEqual(get_grid_overlap_ratio(), 0.15, places=4)
            self.assertAlmostEqual(get_grid_blb_conf_threshold(), 0.60, places=4)
            self.assertEqual(get_grid_resnet_batch_size(), 12)
            self.assertEqual(get_grid_max_unet_tiles(), 10)

    def test_stage2_batched_four_class_resnet_and_grid_box_coordinates(self):
        from inference.grid_tiler import generate_grid_tiles

        pipe = self._make_blank_pipeline()

        class _Batched4ClassResNet(torch.nn.Module):
            num_classes = 4

            def __init__(self):
                super().__init__()
                self.batch_sizes = []
                self._offset = 0

            def forward(self, x):
                bs = x.shape[0]
                self.batch_sizes.append(bs)
                # 12 tiles total:
                # tile 0: BLB confident (0.98)
                # tile 1: Dead_Lower_Leaves
                # tile 2: Glare_Water_Soil
                # tile 3: borderline BLB below 0.50 threshold -> goes to rejected_crops
                # tiles 4..10: clean Healthy_Canopy -> NOT added to rejected_crops
                # tile 11: BLB confident (0.95)
                rows = []
                for idx in range(self._offset, self._offset + bs):
                    if idx == 0:
                        rows.append([4.0, -2.0, -2.0, -2.0])
                    elif idx == 1:
                        rows.append([-2.0, -2.0, 4.0, -2.0])
                    elif idx == 2:
                        rows.append([-2.0, -2.0, -2.0, 4.0])
                    elif idx == 3:
                        # BLB logit slightly leads others, softmax BLB ~0.40 < 0.50 threshold
                        rows.append([0.3, 0.0, -0.1, -0.1])
                    elif idx == 11:
                        rows.append([3.2, -2.0, -2.0, -2.0])
                    else:
                        rows.append([-3.0, 4.0, -3.0, -3.0])
                self._offset += bs
                return torch.tensor(rows, dtype=torch.float32)

        resnet_mock = _Batched4ClassResNet()
        pipe.resnet_model = resnet_mock
        pipe._resnet_num_classes = 4

        # 2000x1500 @ 512x512 = 4x3 = 12 tiles; batch_size=5 -> 3 mini-batches [5, 5, 2]
        rgb = np.full((1500, 2000, 3), 110, dtype=np.uint8)
        tiles = generate_grid_tiles(2000, 1500, tile_size=512, overlap_ratio=0.0)
        self.assertEqual(len(tiles), 12)

        s2 = pipe._classify_grid_tiles_resnet(rgb, tiles, conf_threshold=0.50, batch_size=5)
        self.assertEqual(resnet_mock.batch_sizes, [5, 5, 2])
        self.assertEqual(s2["batches_run"], 3)
        self.assertEqual(s2["evaluated_count"], 12)
        self.assertEqual(len(s2["confirmed_detections"]), 2)
        self.assertEqual(s2["confirmed_detections"][0]["box"], [0.0, 0.0, 512.0, 512.0])
        self.assertEqual(s2["confirmed_detections"][1]["box"], [1488.0, 988.0, 2000.0, 1500.0])
        self.assertEqual(len(s2["rejected_crops"]), 3)
        self.assertEqual(
            [r["resnet_class"] for r in s2["rejected_crops"]],
            ["Dead_Lower_Leaves", "Glare_Water_Soil", "Healthy_Canopy"],
        )

    def test_stage3_short_circuits_when_zero_blb_tiles_confirmed(self):
        from unittest.mock import patch

        pipe = self._make_blank_pipeline()

        class _AllReject4ResNet(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                logits = torch.full((x.shape[0], 4), -4.0, dtype=torch.float32)
                if x.shape[0] >= 1:
                    logits[0, 2] = 5.0  # Dead_Lower_Leaves
                if x.shape[0] >= 2:
                    logits[1, 3] = 5.0  # Glare_Water_Soil
                if x.shape[0] > 2:
                    logits[2:, 1] = 5.0  # Healthy_Canopy
                return logits

        class _CountingUNet(torch.nn.Module):
            out_channels = 3
            recommended_input_size = 64

            def __init__(self):
                super().__init__()
                self.call_count = 0

            def forward(self, x):
                self.call_count += 1
                probs = torch.zeros((x.shape[0], 3, x.shape[2], x.shape[3]), dtype=torch.float32)
                probs[:, 1] = 1.0
                return probs

        counting_unet = _CountingUNet()
        pipe.resnet_model = _AllReject4ResNet()
        pipe._resnet_num_classes = 4
        pipe.unet_model = counting_unet
        pipe._unet_out_channels = 3

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            img_path = tmp.name
        try:
            cv2.imwrite(img_path, np.full((600, 800, 3), 80, dtype=np.uint8))
            with patch.dict(os.environ, {"GRID_TILE_SIZE": "512", "GRID_OVERLAP_RATIO": "0.0"}):
                out = pipe._run_real_models(img_path)
            self.assertEqual(counting_unet.call_count, 0)
            self.assertEqual(out["cascade_mode"], "grid_sequential")
            self.assertEqual(out["classification_label"], "Healthy")
            self.assertEqual(out["severity_score"], 0.0)
            self.assertEqual(out["yolo_detections"], [])
            self.assertTrue(out["hard_negative_candidate"])
            self.assertEqual(len(out["rejected_crops"]), 2)
            self.assertEqual(
                [r["resnet_class"] for r in out["rejected_crops"]],
                ["Dead_Lower_Leaves", "Glare_Water_Soil"],
            )
        finally:
            if os.path.exists(img_path):
                os.remove(img_path)

    def test_stage3_three_class_unet_severity_uint8_canvas_and_tile_cap(self):
        pipe = self._make_blank_pipeline()

        class _Scripted3ClassUNet(torch.nn.Module):
            out_channels = 3
            recommended_input_size = 64

            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, x):
                self.calls += 1
                probs = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
                if self.calls == 1:
                    probs[0, 1, :32, :] = 1.0
                    probs[0, 2, 32:, 32:] = 1.0
                    probs[0, 0, 32:, :32] = 1.0
                else:
                    probs[0, 0, :, :32] = 1.0
                    probs[0, 2, :, 32:] = 1.0
                return probs

        scripted_unet = _Scripted3ClassUNet()
        pipe.unet_model = scripted_unet
        pipe._unet_out_channels = 3

        img_bgr = np.full((200, 200, 3), 90, dtype=np.uint8)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        confirmed = [
            {"box": [20.0, 20.0, 120.0, 120.0], "confidence": 0.85},
            {"box": [60.0, 40.0, 160.0, 140.0], "confidence": 0.78},
        ]
        s3 = pipe._segment_confirmed_crops_unet(img_bgr, rgb, confirmed, pad_ratio=0.0)
        canvas = s3["label_canvas"]
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertEqual(canvas.shape, (200, 200))
        self.assertEqual(s3["crops_segmented"], 2)

        blb_px = int(np.count_nonzero(canvas == 2))
        healthy_px = int(np.count_nonzero(canvas == 1))
        bg_px = int(np.count_nonzero(canvas == 0))
        self.assertGreater(blb_px, 0)
        self.assertGreater(healthy_px, 0)
        self.assertGreater(bg_px, 0)
        expected_sev = round((blb_px / (healthy_px + blb_px)) * 100.0, 2)
        self.assertAlmostEqual(s3["severity_score"], expected_sev, places=2)

        # Verify cap limits U-Net calls to max_boxes (default 20)
        scripted_unet.calls = 0
        many_confirmed = [
            {"box": [10.0, 10.0, 90.0, 90.0], "confidence": 0.90}
            for _ in range(30)
        ]
        s3_capped = pipe._segment_confirmed_crops_unet(img_bgr, rgb, many_confirmed, max_boxes=5, pad_ratio=0.0)
        self.assertEqual(scripted_unet.calls, 5)
        self.assertEqual(s3_capped["crops_segmented"], 5)

        # Full end-to-end Grid cascade with 4-class ResNet + 3-class U-Net
        class _ConfirmAll4ResNet(torch.nn.Module):
            num_classes = 4

            def forward(self, x):
                logits = torch.full((x.shape[0], 4), -4.0, dtype=torch.float32)
                logits[:, 0] = 5.0
                return logits

        pipe.resnet_model = _ConfirmAll4ResNet()
        pipe._resnet_num_classes = 4
        scripted_unet.calls = 0
        pipe.unet_model = scripted_unet

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, img_bgr)
            out = pipe._run_real_models(tmp_path)
            self.assertEqual(out["cascade_mode"], "grid_sequential")
            self.assertEqual(out["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(out["severity_score"], 0.0)
            self.assertEqual(set(out["resnet_probabilities"].keys()), {"Healthy", "Bacterial Leaf Blight"})
            self.assertEqual(set(out["resnet_4class_probabilities"].keys()), set(pipe.RESNET_4_CLASSES))
            self.assertEqual(out["stage1_candidates_count"], 1)
            self.assertEqual(out["stage2_confirmed_count"], 1)
            self.assertEqual(out["stage3_crops_segmented"], 1)
            self.assertEqual(out["yolo_detections"][0]["box"], [0.0, 0.0, 200.0, 200.0])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_graceful_legacy_two_class_resnet_and_one_channel_unet_cascade(self):
        pipe = self._make_blank_pipeline()

        class _TwoClassBlbResNet(torch.nn.Module):
            num_classes = 2

            def forward(self, x):
                logits = torch.zeros((x.shape[0], 2), dtype=torch.float32)
                logits[:, 1] = 4.5  # Bacterial Leaf Blight
                return logits

        class _TwoClassHealthyResNet(torch.nn.Module):
            num_classes = 2

            def forward(self, x):
                logits = torch.zeros((x.shape[0], 2), dtype=torch.float32)
                logits[:, 0] = 4.5  # Healthy
                return logits

        pipe.unet_model = RiceCanopyUNet(out_channels=1).eval()
        pipe._unet_out_channels = 1

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            img = np.full((240, 240, 3), [34, 139, 34], dtype=np.uint8)
            img[60:160, 60:160] = [30, 120, 185]  # yellow-brown lesion
            cv2.imwrite(tmp_path, img)

            pipe.resnet_model = _TwoClassBlbResNet()
            pipe._resnet_num_classes = 2
            res_blb = pipe._run_real_models(tmp_path)
            self.assertEqual(res_blb["cascade_mode"], "grid_sequential")
            self.assertEqual(res_blb["classification_label"], "Bacterial Leaf Blight")
            self.assertGreater(res_blb["severity_score"], 0.0)
            self.assertIsNone(res_blb["resnet_4class_probabilities"])

            pipe.resnet_model = _TwoClassHealthyResNet()
            pipe._resnet_num_classes = 2
            res_healthy = pipe._run_real_models(
                tmp_path,
                edge_detections=[{"label": "Bacterial Leaf Blight", "confidence": 0.88}],
            )
            self.assertEqual(res_healthy["cascade_mode"], "grid_sequential")
            self.assertEqual(res_healthy["classification_label"], "Healthy")
            self.assertEqual(res_healthy["severity_score"], 0.0)
            self.assertTrue(res_healthy["hard_negative_candidate"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


class HardNegativeFlywheelTests(TestCase):
    def setUp(self):
        self._created_files = []

    def tearDown(self):
        from core.models import HardNegativeSample

        for hn in HardNegativeSample.objects.all():
            if hn.crop_file and getattr(hn.crop_file, "name", None):
                try:
                    hn.crop_file.delete(save=False)
                except Exception:
                    pass
        for fp in self._created_files:
            if fp and os.path.exists(fp):
                try:
                    os.remove(fp)
                except OSError:
                    pass

    def test_task_saves_hard_negative_crops_capped_at_top5(self):
        import io
        from unittest.mock import MagicMock, patch
        from PIL import Image
        from django.core.files.uploadedfile import SimpleUploadedFile
        from django.utils import timezone
        from core.models import CloudInferenceResult, DroneFlight, HardNegativeSample, ImageCapture
        from inference.tasks import process_cloud_inference_task

        flight = DroneFlight.objects.create(title="Flywheel Cap Flight")
        buf = io.BytesIO()
        Image.new("RGB", (400, 400), color=(60, 120, 50)).save(buf, "JPEG")
        img_file = SimpleUploadedFile("flywheel_cap.jpg", buf.getvalue(), content_type="image/jpeg")
        capture = ImageCapture.objects.create(
            flight=flight,
            latitude=14.1,
            longitude=121.2,
            file=img_file,
        )

        confs = [0.55, 0.97, 0.62, 0.89, 0.71, 0.94, 0.85, 0.91]
        classes = [
            "Healthy_Canopy",
            "Glare_Water_Soil",
            "Dead_Lower_Leaves",
            "Dead_Lower_Leaves",
            "Healthy_Canopy",
            "Glare_Water_Soil",
            "Dead_Lower_Leaves",
            "Healthy_Canopy",
        ]
        rejected_crops = [
            {
                "box": [float(10 + i * 35), 20.0, float(40 + i * 35), 70.0],
                "yolo_confidence": 0.30 + i * 0.02,
                "resnet_class": classes[i],
                "resnet_confidence": confs[i],
                "source": "grid_tile",
            }
            for i in range(8)
        ]

        mock_pipeline = MagicMock()
        mock_pipeline.is_real_models_loaded = True
        mock_pipeline.process_image.return_value = {
            "model_used": "GridTiler (512x512) + ResNet-50 (4-Class) + ResNet34-UNet (3-Class)",
            "classification_label": "Healthy",
            "confidence_score": 0.97,
            "severity_score": 0.0,
            "treatment_recommendation": "Canopy is healthy.",
            "mask_relative_path": "",
            "mask_bytes": None,
            "yolo_detections": [],
            "normalized_boxes": [],
            "resnet_4class_probabilities": {
                "BLB": 0.03,
                "Healthy_Canopy": 0.25,
                "Dead_Lower_Leaves": 0.32,
                "Glare_Water_Soil": 0.40,
            },
            "rejected_crops": rejected_crops,
            "hard_negative_candidate": True,
            "processed_at": timezone.now(),
            "status": "COMPLETED",
        }

        try:
            with patch("inference.tasks.get_inference_pipeline", return_value=mock_pipeline):
                result = process_cloud_inference_task(capture.id)
                self.assertEqual(result["classification"], "Healthy")

                cloud_res = CloudInferenceResult.objects.get(image=capture)
                self.assertTrue(cloud_res.is_hard_negative)
                self.assertEqual(cloud_res.resnet_4class_probabilities["Glare_Water_Soil"], 0.40)

                saved = list(HardNegativeSample.objects.filter(image=capture))
                self.assertEqual(len(saved), 5)
                saved_confs = sorted([round(s.resnet_confidence, 2) for s in saved], reverse=True)
                self.assertEqual(saved_confs, sorted(confs, reverse=True)[:5])
                for s in saved:
                    self.assertTrue(bool(s.crop_file.name))
                    with s.crop_file.open("rb") as f:
                        self.assertGreater(len(f.read()), 100)

                # Re-running the task must remain idempotent (still 5 crops, no duplicates)
                process_cloud_inference_task(capture.id)
                self.assertEqual(HardNegativeSample.objects.filter(image=capture).count(), 5)
        finally:
            if capture.file and getattr(capture.file, "name", None):
                capture.file.delete(save=False)

    def test_hard_negative_list_and_spooled_zip_export_layout(self):
        import io
        import json
        import zipfile
        from PIL import Image
        from django.core.files.base import ContentFile
        from rest_framework.test import APIClient
        from core.models import DroneFlight, HardNegativeSample, ImageCapture

        flight = DroneFlight.objects.create(title="Export Zip Flight")
        img_buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(80, 110, 40)).save(img_buf, "JPEG")
        jpg_bytes = img_buf.getvalue()

        capture = ImageCapture.objects.create(
            flight=flight,
            latitude=14.15,
            longitude=121.25,
            file=ContentFile(jpg_bytes, name="orig_capture.jpg"),
        )
        try:
            specs = [
                ("Dead_Lower_Leaves", 0.91, "stage2_crop"),
                ("Glare_Water_Soil", 0.88, "stage2_crop"),
                ("Healthy_Canopy", 0.84, "stage2_crop"),
                ("Healthy_Canopy", 0.79, "edge_false_positive"),
            ]
            for idx, (cls_name, conf, src_trigger) in enumerate(specs):
                sample = HardNegativeSample(
                    image=capture,
                    flight=flight,
                    resnet_class=cls_name,
                    resnet_confidence=conf,
                    yolo_confidence=0.28,
                    bounding_box=[5.0, 5.0, 45.0, 45.0] if src_trigger == "stage2_crop" else [],
                    source_trigger=src_trigger,
                )
                sample.crop_file.save(f"export_test_{idx}.jpg", ContentFile(jpg_bytes), save=False)
                sample.save()

            client = APIClient()
            list_resp = client.get("/api/hard-negatives/")
            self.assertEqual(list_resp.status_code, 200)
            list_data = list_resp.json()
            self.assertEqual(list_data["total_count"], 4)
            self.assertEqual(list_data["unexported_count"], 4)
            self.assertEqual(list_data["counts_by_class"]["Dead_Lower_Leaves"], 1)
            self.assertEqual(list_data["counts_by_class"]["Glare_Water_Soil"], 1)
            self.assertEqual(list_data["counts_by_class"]["Healthy_Canopy"], 2)
            self.assertEqual(len(list_data["samples"]), 4)

            export_resp = client.get("/api/hard-negatives/export/?limit=3")
            self.assertEqual(export_resp.status_code, 200)
            self.assertEqual(export_resp["Content-Type"], "application/zip")
            zip_bytes = b"".join(export_resp.streaming_content)
            export_resp.close()

            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = zf.namelist()
                self.assertIn("manifest.json", names)
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest["total_samples"], 3)
                self.assertEqual(manifest["limit"], 3)
                image_entries = [n for n in names if n.endswith(".jpg")]
                self.assertEqual(len(image_entries), 3)
                self.assertTrue(
                    all(
                        n.startswith("resnet/") or n.startswith("yolo_negatives/")
                        for n in image_entries
                    )
                )

            self.assertEqual(HardNegativeSample.objects.filter(exported=True).count(), 3)
            self.assertEqual(HardNegativeSample.objects.filter(exported=False).count(), 1)

            export_rem = client.get("/api/hard-negatives/export/?only_unexported=true")
            self.assertEqual(export_rem.status_code, 200)
            rem_bytes = b"".join(export_rem.streaming_content)
            export_rem.close()
            with zipfile.ZipFile(io.BytesIO(rem_bytes), "r") as zf:
                manifest_rem = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest_rem["total_samples"], 1)
                self.assertEqual(HardNegativeSample.objects.filter(exported=True).count(), 4)
        finally:
            if capture.file and getattr(capture.file, "name", None):
                capture.file.delete(save=False)

    def test_image_list_flight_metadata_and_flight_id_filter(self):
        import io
        from PIL import Image
        from django.core.files.base import ContentFile
        from rest_framework.test import APIClient
        from core.models import DroneFlight, ImageCapture

        flight_a = DroneFlight.objects.create(title="Mission Alpha", farm_name="Plot A1")
        flight_b = DroneFlight.objects.create(title="Mission Beta", farm_name="Plot B2")

        img_buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(40, 120, 40)).save(img_buf, "JPEG")
        jpg = img_buf.getvalue()

        cap_a = ImageCapture.objects.create(
            flight=flight_a,
            latitude=14.1,
            longitude=121.1,
            file=ContentFile(jpg, name="alpha_1.jpg"),
        )
        cap_b = ImageCapture.objects.create(
            flight=flight_b,
            latitude=14.2,
            longitude=121.2,
            file=ContentFile(jpg, name="beta_1.jpg"),
        )
        try:
            client = APIClient()
            all_resp = client.get("/api/images/")
            self.assertEqual(all_resp.status_code, 200)
            by_id = {row["id"]: row for row in all_resp.json()}
            self.assertIn(cap_a.id, by_id)
            row_a = by_id[cap_a.id]
            self.assertEqual(row_a["flight"], flight_a.id)
            self.assertEqual(row_a["flight_id"], flight_a.id)
            self.assertEqual(row_a["flight_title"], "Mission Alpha")
            self.assertEqual(row_a["farm_name"], "Plot A1")
            self.assertTrue(bool(row_a.get("flight_start_time")))

            filtered_resp = client.get(f"/api/images/?flight_id={flight_b.id}")
            self.assertEqual(filtered_resp.status_code, 200)
            filtered = filtered_resp.json()
            self.assertEqual([r["id"] for r in filtered], [cap_b.id])
            self.assertEqual(filtered[0]["flight_title"], "Mission Beta")
        finally:
            for c in (cap_a, cap_b):
                if c.file and getattr(c.file, "name", None):
                    c.file.delete(save=False)
