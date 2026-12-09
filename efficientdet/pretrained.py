"""Load either a checkpoint trained with this repo or ready-made COCO-pretrained EfficientDet weights.

The COCO-pretrained weights come from Ross Wightman's `effdet` package
(https://github.com/rwightman/efficientdet-pytorch, Apache-2.0), which ports the official
Google AutoML EfficientDet checkpoints to PyTorch. They use that package's own network
definition, so they cannot be loaded into this repo's EfficientDet class; this module wraps
them behind the same `detect()` interface instead.

Use "coco-d0" ... "coco-d7" wherever a script takes --pretrained_model / --checkpoint.
The weights are downloaded on first use (D0 is about 15 MB).
"""
import torch

from .config import COCO_CATEGORY_IDS, COCO_CLASSES
from .model import load_model

PRETRAINED_PREFIX = "coco-d"
_COCO_ID_TO_LABEL = {coco_id: label for label, coco_id in enumerate(COCO_CATEGORY_IDS)}


class PretrainedCocoEfficientDet(torch.nn.Module):
    """COCO-pretrained EfficientDet from `effdet`, with this repo's detect() interface and 0-79 labels."""

    def __init__(self, compound_coef=0):
        super().__init__()
        try:
            from effdet import create_model
        except ImportError as e:
            raise SystemExit("COCO-pretrained weights need the effdet package: pip install effdet") from e
        self.net = create_model(f"tf_efficientdet_d{compound_coef}", bench_task="predict", pretrained=True)
        self.compound_coef = compound_coef
        self.num_classes = len(COCO_CLASSES)
        self.input_size = self.net.config.image_size[0]
        # Lookup from effdet's output class (the COCO category id) to our contiguous label; -1 = unused id.
        lookup = torch.full((max(COCO_CATEGORY_IDS) + 2,), -1, dtype=torch.long)
        for coco_id, label in _COCO_ID_TO_LABEL.items():
            lookup[coco_id] = label
        self.register_buffer("label_lookup", lookup, persistent=False)

    @torch.no_grad()
    def detect(self, images, score_threshold=0.05, nms_threshold=0.5, max_detections=100):
        """Same contract as EfficientDet.detect. effdet applies its own NMS (IoU 0.5), so
        nms_threshold is accepted for compatibility but not used."""
        output = self.net(images)  # [B, K, 6]: x1, y1, x2, y2, score, coco_category_id
        results = []
        for det in output:
            labels = self.label_lookup[det[:, 5].long().clamp(0, len(self.label_lookup) - 1)]
            keep = (det[:, 4] > score_threshold) & (labels >= 0)
            det, labels = det[keep][:max_detections], labels[keep][:max_detections]
            results.append({"scores": det[:, 4], "labels": labels, "boxes": det[:, :4]})
        return results


def load_detector(spec, device="cpu"):
    """Return (model, info). spec is "coco-d0".."coco-d7" or the path to a checkpoint from train.py.
    info has 'compound_coef', 'num_classes', 'image_size' and 'class_names'."""
    if spec.lower().startswith(PRETRAINED_PREFIX) and spec[len(PRETRAINED_PREFIX):].isdigit():
        model = PretrainedCocoEfficientDet(int(spec[len(PRETRAINED_PREFIX):])).to(device)
        info = {"compound_coef": model.compound_coef, "num_classes": model.num_classes,
                "image_size": model.input_size, "class_names": COCO_CLASSES}
        return model, info

    model, checkpoint = load_model(spec, device)
    info = dict(checkpoint)
    info.pop("model", None)
    if not info.get("class_names"):
        info["class_names"] = (COCO_CLASSES if checkpoint["num_classes"] == len(COCO_CLASSES)
                               else [f"class {i}" for i in range(checkpoint["num_classes"])])
    return model, info
