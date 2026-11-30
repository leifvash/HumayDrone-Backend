def __getattr__(name):
    if name == "RiceCanopyUNet":
        from .unet import RiceCanopyUNet
        return RiceCanopyUNet
    if name == "PretrainedMobileNetUNet":
        from .unet import PretrainedMobileNetUNet
        return PretrainedMobileNetUNet
    if name == "PretrainedResNet34UNet":
        from .unet import PretrainedResNet34UNet
        return PretrainedResNet34UNet
    if name == "UNET_3_CLASSES":
        from .unet import UNET_3_CLASSES
        return UNET_3_CLASSES
    if name == "load_unet_from_checkpoint":
        from .unet import load_unet_from_checkpoint
        return load_unet_from_checkpoint
    if name == "RiceDiscolorationResNet50":
        from .resnet import RiceDiscolorationResNet50
        return RiceDiscolorationResNet50
    if name == "RESNET_4_CLASSES":
        from .resnet import RESNET_4_CLASSES
        return RESNET_4_CLASSES
    if name == "RESNET_2_CLASSES":
        from .resnet import RESNET_2_CLASSES
        return RESNET_2_CLASSES
    if name == "load_resnet_from_checkpoint":
        from .resnet import load_resnet_from_checkpoint
        return load_resnet_from_checkpoint
<<<<<<< HEAD
=======
    if name == "YoloV8TFLiteDetector":
        from .yolo_tflite import YoloV8TFLiteDetector
        return YoloV8TFLiteDetector
    if name == "DetectionResult":
        from .yolo_tflite import DetectionResult
        return DetectionResult
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "RiceCanopyUNet",
    "PretrainedMobileNetUNet",
    "PretrainedResNet34UNet",
    "UNET_3_CLASSES",
    "load_unet_from_checkpoint",
    "RiceDiscolorationResNet50",
    "RESNET_4_CLASSES",
    "RESNET_2_CLASSES",
    "load_resnet_from_checkpoint",
<<<<<<< HEAD
=======
    "YoloV8TFLiteDetector",
    "DetectionResult",
>>>>>>> 3e2876adcf75528279d8bc7ccb2607cdc2747d48
]
