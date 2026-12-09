import argparse
import os
import shutil

import cv2

from efficientdet.config import colors
from efficientdet.dataset import CocoDataset, get_transforms
from efficientdet.model import EFFICIENTDET_CONFIGS
from efficientdet.pretrained import load_detector
from efficientdet.utils import get_device


def get_args():
    parser = argparse.ArgumentParser("Draw EfficientDet predictions on a COCO-format image set")
    parser.add_argument("--data_path", type=str, default="data/COCO")
    parser.add_argument("--set_name", type=str, default="val2017")
    parser.add_argument("--image_size", type=int, default=None, help="defaults to the size used in training")
    parser.add_argument("--cls_threshold", type=float, default=0.5)
    parser.add_argument("--nms_threshold", type=float, default=0.5)
    parser.add_argument("--pretrained_model", type=str, default="trained_models/efficientdet_d0_coco.pth",
                        help='a checkpoint from train.py, or "coco-d0".."coco-d7" for COCO-pretrained weights')
    parser.add_argument("--output", type=str, default="predictions")
    parser.add_argument("--max_images", type=int, default=None, help="only process the first N images")
    parser.add_argument("--device", type=str, default=None, help="cuda, mps or cpu (default: auto)")
    return parser.parse_args()


def predict(opt):
    device = get_device(opt.device)
    model, checkpoint = load_detector(opt.pretrained_model, device)
    model.eval()
    image_size = (opt.image_size or checkpoint.get("image_size")
                  or EFFICIENTDET_CONFIGS[checkpoint["compound_coef"]][4])

    dataset = CocoDataset(opt.data_path, opt.set_name, transform=get_transforms(image_size, train=False))

    if os.path.isdir(opt.output):
        shutil.rmtree(opt.output)
    os.makedirs(opt.output)

    num_images = len(dataset) if opt.max_images is None else min(opt.max_images, len(dataset))
    for index in range(num_images):
        data = dataset[index]
        det = model.detect(data["img"].unsqueeze(0).to(device),
                           score_threshold=opt.cls_threshold, nms_threshold=opt.nms_threshold)[0]
        if det["scores"].numel() == 0:
            continue

        boxes = (det["boxes"].cpu() / data["scale"]).round().int().tolist()
        image_path = dataset.image_path(index)
        output_image = cv2.imread(image_path)

        for score, label, (xmin, ymin, xmax, ymax) in zip(det["scores"].tolist(), det["labels"].tolist(), boxes):
            color = colors[label % len(colors)]
            cv2.rectangle(output_image, (xmin, ymin), (xmax, ymax), color, 2)

            text = f"{dataset.labels[label]} : {score:.2f}"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1, 1)[0]
            cv2.rectangle(output_image, (xmin, ymin),
                          (xmin + text_size[0] + 3, ymin + text_size[1] + 4), color, -1)
            cv2.putText(output_image, text, (xmin, ymin + text_size[1] + 4),
                        cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

        name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(opt.output, f"{name}_prediction.jpg")
        cv2.imwrite(output_path, output_image)
        print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    predict(get_args())
