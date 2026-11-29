"""
U-Net architectures for pixel-level rice canopy discoloration segmentation.
Supports:
  1. PretrainedResNet34UNet (recommended default: 3-class @ 384x384):
       0: Background (Soil / Water / Dead Debris)
       1: Healthy Green Leaf
       2: BLB Lesion
  2. PretrainedMobileNetUNet (binary or multi-class @ 384x384)
  3. RiceCanopyUNet (legacy from-scratch binary 256x256 model)
"""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
    nn = None
    F = None

UNET_3_CLASSES = ("Background", "Healthy_Green_Leaf", "BLB_Lesion")

if nn is not None:
    class DoubleConv(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            return self.conv(x)

    class RiceCanopyUNet(nn.Module):
        """
        Legacy U-Net network predicting binary discoloration masks:
        0: Healthy Canopy / Background
        1: Discolored Lesion (Bacterial Leaf Blight)
        """
        recommended_input_size = 256

        def __init__(self, in_channels=3, out_channels=1):
            super().__init__()
            self.out_channels = int(out_channels)
            self.inc = DoubleConv(in_channels, 32)
            self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
            self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
            self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))

            self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
            self.conv1 = DoubleConv(256, 128)

            self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
            self.conv2 = DoubleConv(128, 64)

            self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.conv3 = DoubleConv(64, 32)

            self.outc = nn.Conv2d(32, out_channels, kernel_size=1)
            self.sigmoid = nn.Sigmoid()

        def forward_logits(self, x):
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)

            x = self.up1(x4)
            x = self.conv1(torch.cat([x, x3], dim=1))

            x = self.up2(x)
            x = self.conv2(torch.cat([x, x2], dim=1))

            x = self.up3(x)
            x = self.conv3(torch.cat([x, x1], dim=1))

            return self.outc(x)

        def forward(self, x):
            logits = self.forward_logits(x)
            if self.out_channels > 1:
                return torch.softmax(logits, dim=1)
            return self.sigmoid(logits)

    class PretrainedMobileNetUNet(nn.Module):
        """Pretrained MobileNetV2 U-Net decoder for aerial BLB lesion segmentation."""

        recommended_input_size = 384

        def __init__(self, in_channels=3, out_channels=1, pretrained=False):
            super().__init__()
            import torchvision.models as models

            self.out_channels = int(out_channels)
            weights = None
            if pretrained:
                try:
                    weights = models.MobileNet_V2_Weights.DEFAULT
                except AttributeError:
                    weights = None
            try:
                backbone = models.mobilenet_v2(weights=weights)
            except TypeError:
                backbone = models.mobilenet_v2(pretrained=pretrained)

            feats = backbone.features
            self.enc1 = nn.Sequential(*feats[:2])    # 16 ch, stride 2
            self.enc2 = nn.Sequential(*feats[2:4])   # 24 ch, stride 4
            self.enc3 = nn.Sequential(*feats[4:7])   # 32 ch, stride 8
            self.enc4 = nn.Sequential(*feats[7:14])  # 96 ch, stride 16
            self.enc5 = nn.Sequential(*feats[14:18]) # 320 ch, stride 32

            self.register_buffer(
                "img_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "img_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            )

            self.dec4 = DoubleConv(320 + 96, 128)
            self.dec3 = DoubleConv(128 + 32, 64)
            self.dec2 = DoubleConv(64 + 24, 48)
            self.dec1 = DoubleConv(48 + 16, 32)
            self.head = nn.Sequential(
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, out_channels, kernel_size=1),
            )
            self.sigmoid = nn.Sigmoid()

        def set_encoder_trainable(self, trainable: bool) -> None:
            """Freeze or unfreeze MobileNetV2 encoder blocks during warmup epochs."""
            for enc in (self.enc1, self.enc2, self.enc3, self.enc4, self.enc5):
                for param in enc.parameters():
                    param.requires_grad = trainable

        def forward_logits(self, x):
            z = (x - self.img_mean) / self.img_std
            s1 = self.enc1(z)
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            s4 = self.enc4(s3)
            s5 = self.enc5(s4)

            d = self.dec4(torch.cat([F.interpolate(s5, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
            d = self.dec3(torch.cat([F.interpolate(d, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
            d = self.dec2(torch.cat([F.interpolate(d, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
            d = self.dec1(torch.cat([F.interpolate(d, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))
            d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
            return self.head(d)

        def forward(self, x):
            logits = self.forward_logits(x)
            if self.out_channels > 1:
                return torch.softmax(logits, dim=1)
            return self.sigmoid(logits)

    class PretrainedResNet34UNet(nn.Module):
        """
        Pretrained ResNet-34 / ResNet-50 encoder U-Net for 3-class leaf-lesion severity:
          0: Background (Soil / Water / Dead Debris)
          1: Healthy Green Leaf
          2: BLB Lesion
        """

        recommended_input_size = 384

        def __init__(self, in_channels=3, out_channels=3, pretrained=False, backbone="resnet34"):
            super().__init__()
            import torchvision.models as models

            self.out_channels = int(out_channels)
            self.backbone_name = str(backbone).lower()

            if self.backbone_name == "resnet50":
                weights = None
                if pretrained:
                    try:
                        weights = models.ResNet50_Weights.DEFAULT
                    except AttributeError:
                        weights = None
                try:
                    bb = models.resnet50(weights=weights)
                except TypeError:
                    bb = models.resnet50(pretrained=pretrained)
                chs = (64, 256, 512, 1024, 2048)
            else:
                self.backbone_name = "resnet34"
                weights = None
                if pretrained:
                    try:
                        weights = models.ResNet34_Weights.DEFAULT
                    except AttributeError:
                        weights = None
                try:
                    bb = models.resnet34(weights=weights)
                except TypeError:
                    bb = models.resnet34(pretrained=pretrained)
                chs = (64, 64, 128, 256, 512)

            self.enc1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)  # stride 2
            self.enc2 = nn.Sequential(bb.maxpool, bb.layer1)      # stride 4
            self.enc3 = bb.layer2                                 # stride 8
            self.enc4 = bb.layer3                                 # stride 16
            self.enc5 = bb.layer4                                 # stride 32

            self.register_buffer(
                "img_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "img_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            )

            self.dec4 = DoubleConv(chs[4] + chs[3], 256)
            self.dec3 = DoubleConv(256 + chs[2], 128)
            self.dec2 = DoubleConv(128 + chs[1], 64)
            self.dec1 = DoubleConv(64 + chs[0], 32)
            self.head = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, out_channels, kernel_size=1),
            )
            self.sigmoid = nn.Sigmoid()

        def set_encoder_trainable(self, trainable: bool) -> None:
            """Freeze or unfreeze ResNet encoder blocks during warmup epochs."""
            for enc in (self.enc1, self.enc2, self.enc3, self.enc4, self.enc5):
                for param in enc.parameters():
                    param.requires_grad = trainable

        def forward_logits(self, x):
            z = (x - self.img_mean) / self.img_std
            s1 = self.enc1(z)
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            s4 = self.enc4(s3)
            s5 = self.enc5(s4)

            d = self.dec4(torch.cat([F.interpolate(s5, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
            d = self.dec3(torch.cat([F.interpolate(d, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
            d = self.dec2(torch.cat([F.interpolate(d, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
            d = self.dec1(torch.cat([F.interpolate(d, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))
            d = F.interpolate(d, size=x.shape[2:], mode="bilinear", align_corners=False)
            return self.head(d)

        def forward(self, x):
            logits = self.forward_logits(x)
            if self.out_channels > 1:
                return torch.softmax(logits, dim=1)
            return self.sigmoid(logits)

    def load_unet_from_checkpoint(weights_path: str, device=None):
        """Auto-detect architecture (ResNet-34/50, MobileNetV2, Legacy) and out_channels (1 or 3)."""
        try:
            state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        except TypeError:
            state_dict = torch.load(weights_path, map_location=device)
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]
        # Promote FP16 checkpoints cleanly to FP32 parameters
        clean_sd = {
            k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float16 else v)
            for k, v in state_dict.items()
        }
        if "head.3.weight" in clean_sd:
            out_ch = int(clean_sd["head.3.weight"].shape[0])
        elif "outc.weight" in clean_sd:
            out_ch = int(clean_sd["outc.weight"].shape[0])
        else:
            out_ch = 1

        is_resnet_conv1 = (
            "enc1.0.weight" in clean_sd
            and tuple(clean_sd["enc1.0.weight"].shape) == (64, 3, 7, 7)
        )
        if is_resnet_conv1 and "enc5.0.conv3.weight" in clean_sd:
            model = PretrainedResNet34UNet(out_channels=out_ch, pretrained=False, backbone="resnet50")
        elif is_resnet_conv1:
            model = PretrainedResNet34UNet(out_channels=out_ch, pretrained=False, backbone="resnet34")
        elif any(k.startswith("enc1.") or k.startswith("dec4.") for k in clean_sd.keys()):
            model = PretrainedMobileNetUNet(out_channels=out_ch, pretrained=False)
        else:
            model = RiceCanopyUNet(out_channels=out_ch)

        model.load_state_dict(clean_sd, strict=True)
        if device is not None:
            model = model.to(device)
        return model.eval()
else:
    class RiceCanopyUNet:
        pass

    class PretrainedMobileNetUNet:
        pass

    class PretrainedResNet34UNet:
        pass

    def load_unet_from_checkpoint(weights_path: str, device=None):
        raise RuntimeError("PyTorch is required to load U-Net checkpoints.")
