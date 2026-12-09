import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.ops import batched_nms

from .utils import Anchors, BBoxTransform, ClipBoxes

# compound_coef -> (backbone, BiFPN width, BiFPN repeats, head depth, input size)
EFFICIENTDET_CONFIGS = {
    0: ("efficientnet_b0", 64, 3, 3, 512),
    1: ("efficientnet_b1", 88, 4, 3, 640),
    2: ("efficientnet_b2", 112, 5, 3, 768),
    3: ("efficientnet_b3", 160, 6, 4, 896),
    4: ("efficientnet_b4", 224, 7, 4, 1024),
    5: ("efficientnet_b5", 288, 7, 4, 1280),
    6: ("efficientnet_b6", 384, 8, 5, 1280),
    7: ("efficientnet_b6", 384, 8, 5, 1536),
}

BN_MOMENTUM = 0.01  # PyTorch convention; equals a 0.99 moving-average decay
BN_EPS = 1e-3


def _bn(channels):
    return nn.BatchNorm2d(channels, momentum=BN_MOMENTUM, eps=BN_EPS)


class SeparableConv(nn.Module):
    """Depthwise 3x3 convolution followed by a pointwise 1x1 convolution."""

    def __init__(self, in_channels, out_channels=None, bias=True):
        super().__init__()
        out_channels = out_channels or in_channels
        self.depthwise = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class FusionConv(nn.Module):
    """Swish -> separable conv -> BN, applied after each BiFPN fusion node."""

    def __init__(self, channels):
        super().__init__()
        self.conv = SeparableConv(channels, bias=False)
        self.bn = _bn(channels)

    def forward(self, x):
        return self.bn(self.conv(F.silu(x)))


def _upsample_to(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode="nearest")


def _downsample_to(x, ref):
    x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
    if x.shape[-2:] != ref.shape[-2:]:
        x = F.interpolate(x, size=ref.shape[-2:], mode="nearest")
    return x


class BiFPN(nn.Module):
    """One BiFPN layer: a top-down then a bottom-up pass over P3-P7 with fast normalized fusion."""

    def __init__(self, channels, epsilon=1e-4):
        super().__init__()
        self.epsilon = epsilon

        self.conv6_up = FusionConv(channels)
        self.conv5_up = FusionConv(channels)
        self.conv4_up = FusionConv(channels)
        self.conv3_up = FusionConv(channels)
        self.conv4_down = FusionConv(channels)
        self.conv5_down = FusionConv(channels)
        self.conv6_down = FusionConv(channels)
        self.conv7_down = FusionConv(channels)

        # Learnable, non-negative fusion weights for each node's inputs.
        self.p6_w1 = nn.Parameter(torch.ones(2))
        self.p5_w1 = nn.Parameter(torch.ones(2))
        self.p4_w1 = nn.Parameter(torch.ones(2))
        self.p3_w1 = nn.Parameter(torch.ones(2))
        self.p4_w2 = nn.Parameter(torch.ones(3))
        self.p5_w2 = nn.Parameter(torch.ones(3))
        self.p6_w2 = nn.Parameter(torch.ones(3))
        self.p7_w2 = nn.Parameter(torch.ones(2))

    def _fuse(self, weights, *inputs):
        w = F.relu(weights)
        w = w / (w.sum() + self.epsilon)
        return sum(w[i] * x for i, x in enumerate(inputs))

    def forward(self, inputs):
        p3_in, p4_in, p5_in, p6_in, p7_in = inputs

        # Top-down pathway
        p6_up = self.conv6_up(self._fuse(self.p6_w1, p6_in, _upsample_to(p7_in, p6_in)))
        p5_up = self.conv5_up(self._fuse(self.p5_w1, p5_in, _upsample_to(p6_up, p5_in)))
        p4_up = self.conv4_up(self._fuse(self.p4_w1, p4_in, _upsample_to(p5_up, p4_in)))
        p3_out = self.conv3_up(self._fuse(self.p3_w1, p3_in, _upsample_to(p4_up, p3_in)))

        # Bottom-up pathway
        p4_out = self.conv4_down(self._fuse(self.p4_w2, p4_in, p4_up, _downsample_to(p3_out, p4_in)))
        p5_out = self.conv5_down(self._fuse(self.p5_w2, p5_in, p5_up, _downsample_to(p4_out, p5_in)))
        p6_out = self.conv6_down(self._fuse(self.p6_w2, p6_in, p6_up, _downsample_to(p5_out, p6_in)))
        p7_out = self.conv7_down(self._fuse(self.p7_w2, p7_in, _downsample_to(p6_out, p7_in)))

        return [p3_out, p4_out, p5_out, p6_out, p7_out]


class Head(nn.Module):
    """Box or class prediction head. Convolutions are shared across pyramid levels;
    batch norm is kept per level, as in the paper."""

    def __init__(self, channels, outputs_per_anchor, num_anchors, num_layers, num_levels=5):
        super().__init__()
        self.outputs_per_anchor = outputs_per_anchor
        self.convs = nn.ModuleList([SeparableConv(channels, bias=False) for _ in range(num_layers)])
        self.bns = nn.ModuleList([
            nn.ModuleList([_bn(channels) for _ in range(num_layers)]) for _ in range(num_levels)
        ])
        self.header = SeparableConv(channels, num_anchors * outputs_per_anchor, bias=True)

    def forward(self, features):
        outputs = []
        for level, x in enumerate(features):
            for conv, bn in zip(self.convs, self.bns[level]):
                x = F.silu(bn(conv(x)))
            x = self.header(x)
            # [B, A*K, H, W] -> [B, H*W*A, K], matching the anchor order
            outputs.append(x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, self.outputs_per_anchor))
        return torch.cat(outputs, dim=1)


class EfficientNetBackbone(nn.Module):
    """torchvision EfficientNet trunk returning C3 (stride 8), C4 (stride 16) and C5 (stride 32)."""

    # Stages of torchvision's `efficientnet.features`: stage 3 ends at stride 8,
    # stage 5 at stride 16 and stage 7 at stride 32. Stage 8 (the 1x1 head conv) is dropped.
    OUT_INDICES = (3, 5, 7)

    def __init__(self, name="efficientnet_b0", pretrained=True):
        super().__init__()
        net = getattr(models, name)(weights="DEFAULT" if pretrained else None)
        self.stages = net.features[:8]
        self.out_channels = self._probe_out_channels()

    def _probe_out_channels(self):
        was_training = self.training
        self.eval()
        with torch.no_grad():
            outs = self(torch.zeros(1, 3, 64, 64))
        self.train(was_training)
        return [o.shape[1] for o in outs]

    def forward(self, x):
        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.OUT_INDICES:
                outs.append(x)
        return outs


class EfficientDet(nn.Module):
    def __init__(self, num_classes=80, compound_coef=0, pretrained_backbone=True):
        super().__init__()
        if compound_coef not in EFFICIENTDET_CONFIGS:
            raise ValueError(f"compound_coef must be one of {sorted(EFFICIENTDET_CONFIGS)}")
        backbone_name, width, bifpn_repeats, head_layers, input_size = EFFICIENTDET_CONFIGS[compound_coef]

        self.num_classes = num_classes
        self.compound_coef = compound_coef
        self.input_size = input_size

        self.anchors = Anchors()
        num_anchors = self.anchors.num_anchors

        self.backbone = EfficientNetBackbone(backbone_name, pretrained=pretrained_backbone)
        c3, c4, c5 = self.backbone.out_channels

        def projection(in_channels):
            return nn.Sequential(nn.Conv2d(in_channels, width, 1), _bn(width))

        self.p3_proj = projection(c3)
        self.p4_proj = projection(c4)
        self.p5_proj = projection(c5)
        self.p6_proj = projection(c5)  # P6 = downsample(proj(C5)), P7 = downsample(P6)

        self.bifpn = nn.Sequential(*[BiFPN(width) for _ in range(bifpn_repeats)])

        self.regressor = Head(width, 4, num_anchors, head_layers)
        self.classifier = Head(width, num_classes, num_anchors, head_layers)

        self.regress_boxes = BBoxTransform()
        self.clip_boxes = ClipBoxes()

        self._init_head_weights()

    def _init_head_weights(self):
        # Start every anchor at a 1% foreground probability so the focal loss is stable early on.
        prior = 0.01
        nn.init.constant_(self.classifier.header.pointwise.bias, -math.log((1.0 - prior) / prior))
        nn.init.zeros_(self.regressor.header.pointwise.weight)
        nn.init.zeros_(self.regressor.header.pointwise.bias)

    def freeze_bn(self):
        """Put every BatchNorm layer in inference mode and stop its parameters training."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, images):
        """images: [B, 3, H, W] normalized. Returns (class logits [B, N, C], box deltas [B, N, 4], anchors [N, 4])."""
        c3, c4, c5 = self.backbone(images)

        p6 = F.max_pool2d(self.p6_proj(c5), kernel_size=3, stride=2, padding=1)
        p7 = F.max_pool2d(p6, kernel_size=3, stride=2, padding=1)
        features = self.bifpn([self.p3_proj(c3), self.p4_proj(c4), self.p5_proj(c5), p6, p7])

        regression = self.regressor(features)
        classification = self.classifier(features)
        anchors = self.anchors([f.shape[-2:] for f in features], images.device)
        return classification, regression, anchors

    @torch.no_grad()
    def detect(self, images, score_threshold=0.05, nms_threshold=0.5, max_detections=100, pre_nms_top_k=5000):
        """Run inference. Call model.eval() first.

        Returns one dict per image with 'scores' [K], 'labels' [K] and 'boxes' [K, 4]
        ([x1, y1, x2, y2] in input-image pixels), sorted by descending score.
        """
        classification, regression, anchors = self(images)
        height, width = images.shape[-2:]
        boxes = self.clip_boxes(self.regress_boxes(anchors, regression), height, width)
        scores_all, labels_all = classification.sigmoid().max(dim=2)

        results = []
        for b in range(images.shape[0]):
            keep = scores_all[b] > score_threshold
            scores, labels, bxs = scores_all[b][keep], labels_all[b][keep], boxes[b][keep]

            if scores.numel() > pre_nms_top_k:
                scores, idx = scores.topk(pre_nms_top_k)
                labels, bxs = labels[idx], bxs[idx]

            # torchvision's NMS kernel isn't available on every backend (e.g. MPS); run it on CPU there.
            nms_device = "cpu" if bxs.device.type == "mps" else bxs.device
            keep = batched_nms(bxs.float().to(nms_device), scores.float().to(nms_device),
                               labels.to(nms_device), nms_threshold)[:max_detections].to(bxs.device)
            results.append({"scores": scores[keep], "labels": labels[keep], "boxes": bxs[keep]})
        return results


def save_checkpoint(model, path, **extra):
    """Save weights plus the metadata needed to rebuild the model (see load_model)."""
    torch.save({
        "model": model.state_dict(),
        "num_classes": model.num_classes,
        "compound_coef": model.compound_coef,
        **extra,
    }, path)


def load_model(path, device="cpu"):
    """Rebuild an EfficientDet from a checkpoint written by save_checkpoint. Returns (model, checkpoint)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = EfficientDet(num_classes=checkpoint["num_classes"],
                         compound_coef=checkpoint["compound_coef"],
                         pretrained_backbone=False)
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


if __name__ == "__main__":
    model = EfficientDet(num_classes=80)
    print(f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters")
