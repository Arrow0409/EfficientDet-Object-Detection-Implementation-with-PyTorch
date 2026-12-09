import argparse
import json

import torch
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from tqdm import tqdm

from efficientdet.dataset import CocoDataset, collater, get_transforms
from efficientdet.model import EFFICIENTDET_CONFIGS
from efficientdet.pretrained import load_detector
from efficientdet.utils import get_device


def get_args():
    parser = argparse.ArgumentParser("Evaluate EfficientDet on a COCO-format dataset (COCO mAP)")
    parser.add_argument("--data_path", type=str, default="data/COCO")
    parser.add_argument("--set_name", type=str, default="val2017")
    parser.add_argument("--checkpoint", type=str, default="trained_models/efficientdet_d0_coco.pth",
                        help='a checkpoint from train.py, or "coco-d0".."coco-d7" for COCO-pretrained weights')
    parser.add_argument("--image_size", type=int, default=None, help="defaults to the size used in training")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--score_threshold", type=float, default=0.05)
    parser.add_argument("--nms_threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps or cpu (default: auto)")
    return parser.parse_args()


def evaluate_coco(dataset, model, device, batch_size=8, num_workers=4,
                  score_threshold=0.05, nms_threshold=0.5, results_path=None):
    """Run the model over the dataset and print COCO bbox metrics. Returns COCOeval.stats, or None."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=collater, num_workers=num_workers)

    results, image_ids = [], []
    index = 0
    for batch in tqdm(loader, desc="Evaluating"):
        detections = model.detect(batch["img"].to(device), score_threshold=score_threshold,
                                  nms_threshold=nms_threshold)
        for det, scale in zip(detections, batch["scale"].tolist()):
            image_id = dataset.image_ids[index]
            index += 1
            image_ids.append(image_id)

            # Back to original-image pixels, then [x1, y1, x2, y2] -> COCO [x, y, w, h]
            boxes = det["boxes"].cpu() / scale
            boxes[:, 2:] -= boxes[:, :2]
            for score, label, box in zip(det["scores"].tolist(), det["labels"].tolist(), boxes.tolist()):
                results.append({
                    "image_id": int(image_id),
                    "category_id": dataset.label_to_coco_label(int(label)),
                    "score": float(score),
                    "bbox": [round(v, 2) for v in box],
                })

    if not results:
        print("No detections above the score threshold; nothing to evaluate.")
        return None

    results_path = results_path or f"{dataset.set_name}_bbox_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f)

    coco_pred = dataset.coco.loadRes(results_path)
    coco_eval = COCOeval(dataset.coco, coco_pred, "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval.stats


if __name__ == "__main__":
    opt = get_args()
    device = get_device(opt.device)
    model, checkpoint = load_detector(opt.checkpoint, device)
    image_size = (opt.image_size or checkpoint.get("image_size")
                  or EFFICIENTDET_CONFIGS[checkpoint["compound_coef"]][4])

    dataset = CocoDataset(opt.data_path, opt.set_name, transform=get_transforms(image_size, train=False))
    evaluate_coco(dataset, model, device, batch_size=opt.batch_size, num_workers=opt.num_workers,
                  score_threshold=opt.score_threshold, nms_threshold=opt.nms_threshold)
