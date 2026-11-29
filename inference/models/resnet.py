"""
ResNet-50 deep feature extractor and classifier for rice discoloration symptoms.
Supports both the 4-class false-positive filter taxonomy:
  0: BLB
  1: Healthy_Canopy
  2: Dead_Lower_Leaves
  3: Glare_Water_Soil
and legacy 2-class/3-class checkpoints (Healthy vs Bacterial Leaf Blight).

Keeps inference 100% pure-PyTorch (when pretrained=False) while transferring
torchvision ImageNet weights into PureResNet50 when pretrained=True during training.
"""
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

RESNET_4_CLASSES = ("BLB", "Healthy_Canopy", "Dead_Lower_Leaves", "Glare_Water_Soil")
RESNET_2_CLASSES = ("Healthy", "Bacterial Leaf Blight")

if nn is not None:
    class Bottleneck(nn.Module):
        expansion = 4

        def __init__(self, inplanes, planes, stride=1, downsample=None):
            super().__init__()
            self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(planes * self.expansion)
            self.relu = nn.ReLU(inplace=True)
            self.downsample = downsample
            self.stride = stride

        def forward(self, x):
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            out += identity
            return self.relu(out)

    class PureResNet50(nn.Module):
        def __init__(self, num_classes=4):
            super().__init__()
            self.inplanes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, 3)
            self.layer2 = self._make_layer(128, 4, stride=2)
            self.layer3 = self._make_layer(256, 6, stride=2)
            self.layer4 = self._make_layer(512, 3, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Sequential(
                nn.Dropout(p=0.3),
                nn.Linear(512 * Bottleneck.expansion, num_classes)
            )

        def _make_layer(self, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or self.inplanes != planes * Bottleneck.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(self.inplanes, planes * Bottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes * Bottleneck.expansion)
                )
            layers = [Bottleneck(self.inplanes, planes, stride, downsample)]
            self.inplanes = planes * Bottleneck.expansion
            for _ in range(1, blocks):
                layers.append(Bottleneck(self.inplanes, planes))
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.fc(x)

    class RiceDiscolorationResNet50(nn.Module):
        def __init__(self, num_classes=4, pretrained=False):
            super().__init__()
            self.num_classes = int(num_classes)
            self.class_names = RESNET_4_CLASSES if self.num_classes == 4 else RESNET_2_CLASSES
            self.base = PureResNet50(num_classes=self.num_classes)
            if pretrained:
                self._load_imagenet_backbone()

        def _load_imagenet_backbone(self) -> None:
            import torchvision.models as models

            try:
                tv_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            except AttributeError:
                tv_model = models.resnet50(pretrained=True)

            tv_sd = tv_model.state_dict()
            backbone_sd = {k: v for k, v in tv_sd.items() if not k.startswith("fc.")}
            missing, unexpected = self.base.load_state_dict(backbone_sd, strict=False)
            if unexpected:
                raise RuntimeError(f"Unexpected keys during ImageNet ResNet-50 transfer: {unexpected}")
            non_fc_missing = [k for k in missing if not k.startswith("fc.")]
            if non_fc_missing:
                raise RuntimeError(f"Missing non-fc keys during ImageNet ResNet-50 transfer: {non_fc_missing}")

        def forward(self, x):
            return self.base(x)

    def load_resnet_from_checkpoint(weights_path: str, device=None):
        """Load 2-class, 3-class, or 4-class FP16/FP32 ResNet-50 checkpoint automatically."""
        try:
            state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]
        clean_sd = {
            k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float16 else v)
            for k, v in state_dict.items()
        }
        fc_key = next(
            (k for k in clean_sd.keys() if k.endswith("fc.1.weight") or k.endswith("fc.weight")),
            None,
        )
        ckpt_classes = int(clean_sd[fc_key].shape[0]) if fc_key is not None else 2
        model = RiceDiscolorationResNet50(num_classes=ckpt_classes, pretrained=False)
        model.load_state_dict(clean_sd, strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()
else:
    class RiceDiscolorationResNet50:
        pass

    def load_resnet_from_checkpoint(weights_path: str, device=None):
        raise RuntimeError("PyTorch is required to load ResNet-50 checkpoints.")
