import os

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from torch.utils.data import Dataset

# OpenCV's own thread pool fights with DataLoader worker processes.
cv2.setNumThreads(0)

# torchvision's pretrained EfficientNet weights expect ImageNet-normalized RGB in [0, 1].
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CocoDataset(Dataset):
    """COCO-format detection dataset.

    Expects <root_dir>/images/<set_name>/*.jpg and
    <root_dir>/annotations/instances_<set_name>.json. Each sample is a dict with
    'img' (H x W x 3 float32 RGB in [0, 1] before transforms), 'annot' ([N, 5] float32
    rows of [x1, y1, x2, y2, class]) and 'scale' (resize factor applied, 1.0 by default).
    """

    def __init__(self, root_dir, set_name="train2017", transform=None):
        self.root_dir = root_dir
        self.set_name = set_name
        self.transform = transform

        self.coco = COCO(os.path.join(self.root_dir, "annotations", f"instances_{self.set_name}.json"))
        self.image_ids = self.coco.getImgIds()
        self.load_classes()

    def load_classes(self):
        # Contiguous labels 0..C-1 <-> COCO category ids (which have gaps).
        categories = self.coco.loadCats(self.coco.getCatIds())
        categories.sort(key=lambda x: x["id"])

        self.classes = {}
        self.coco_labels = {}
        self.coco_labels_inverse = {}
        for c in categories:
            self.coco_labels[len(self.classes)] = c["id"]
            self.coco_labels_inverse[c["id"]] = len(self.classes)
            self.classes[c["name"]] = len(self.classes)

        self.labels = {value: key for key, value in self.classes.items()}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        sample = {"img": self.load_image(idx), "annot": self.load_annotations(idx), "scale": 1.0}
        if self.transform:
            sample = self.transform(sample)
        return sample

    def image_path(self, image_index):
        image_info = self.coco.loadImgs(self.image_ids[image_index])[0]
        return os.path.join(self.root_dir, "images", self.set_name, image_info["file_name"])

    def load_image(self, image_index):
        path = self.image_path(image_index)
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img.astype(np.float32) / 255.0

    def load_annotations(self, image_index):
        annotations_ids = self.coco.getAnnIds(imgIds=self.image_ids[image_index], iscrowd=False)
        annotations = np.zeros((0, 5), dtype=np.float32)
        if len(annotations_ids) == 0:
            return annotations

        rows = []
        for a in self.coco.loadAnns(annotations_ids):
            # some annotations have basically no width / height, skip them
            if a["bbox"][2] < 1 or a["bbox"][3] < 1:
                continue
            x, y, w, h = a["bbox"]
            rows.append([x, y, x + w, y + h, self.coco_label_to_label(a["category_id"])])

        if rows:
            annotations = np.array(rows, dtype=np.float32)
        return annotations

    def coco_label_to_label(self, coco_label):
        return self.coco_labels_inverse[coco_label]

    def label_to_coco_label(self, label):
        return self.coco_labels[label]

    def num_classes(self):
        return len(self.classes)


class Normalizer:
    """ImageNet mean/std normalization."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        return {**sample, "img": (sample["img"] - self.mean) / self.std}


class Augmenter:
    """Random horizontal flip."""

    def __init__(self, flip_prob=0.5):
        self.flip_prob = flip_prob

    def __call__(self, sample):
        if np.random.rand() >= self.flip_prob:
            return sample
        image = sample["img"][:, ::-1, :].copy()
        annots = sample["annot"].copy()
        width = image.shape[1]
        x1 = annots[:, 0].copy()
        annots[:, 0] = width - annots[:, 2]
        annots[:, 2] = width - x1
        return {**sample, "img": image, "annot": annots}


class Resizer:
    """Resize the longer side to common_size, pad to a common_size square and convert to tensors.

    The output image is a [3, S, S] float tensor; boxes are scaled by the same factor,
    which is stored in 'scale' so predictions can be mapped back to the original image.
    """

    def __init__(self, common_size=512):
        self.common_size = common_size

    def __call__(self, sample):
        image, annots = sample["img"], sample["annot"]
        height, width, _ = image.shape
        scale = self.common_size / max(height, width)
        resized_height = int(round(height * scale))
        resized_width = int(round(width * scale))

        image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.common_size, self.common_size, 3), dtype=np.float32)
        canvas[:resized_height, :resized_width] = image

        annots = annots.copy()
        annots[:, :4] *= scale

        return {
            "img": torch.from_numpy(canvas).permute(2, 0, 1).contiguous(),
            "annot": torch.from_numpy(annots),
            "scale": sample.get("scale", 1.0) * scale,
        }


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


def get_transforms(common_size=512, train=False):
    if train:
        return Compose([Normalizer(), Augmenter(), Resizer(common_size)])
    return Compose([Normalizer(), Resizer(common_size)])


def collater(batch):
    """Stack images and pad annotations to the largest count in the batch with -1 rows."""
    images = torch.stack([s["img"] for s in batch])
    max_annots = max(1, max(s["annot"].shape[0] for s in batch))
    annots = torch.full((len(batch), max_annots, 5), -1.0, dtype=torch.float32)
    for i, s in enumerate(batch):
        n = s["annot"].shape[0]
        if n:
            annots[i, :n] = s["annot"]
    scales = torch.tensor([s["scale"] for s in batch], dtype=torch.float32)
    return {"img": images, "annot": annots, "scale": scales}
