# EfficientDet: Object Detection in PyTorch

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Devices](https://img.shields.io/badge/runs%20on-CUDA%20%7C%20Apple%20MPS%20%7C%20CPU-555)

A from-scratch PyTorch implementation of **EfficientDet** ([Tan, Pang & Le, CVPR 2020](https://arxiv.org/abs/1911.09070)), with a complete training and evaluation pipeline and a **real-time webcam demo** that runs out of the box with COCO-pretrained weights.

> This project started as a TensorFlow implementation and was ported to PyTorch. The TensorFlow version is still in the git history.

---

## Contents
- [Features](#features)
- [Quick start: live detection in 3 commands](#quick-start-live-detection-in-3-commands)
- [Models](#models)
- [Project structure](#project-structure)
- [Usage](#usage)
  - [Webcam / video](#webcam--video)
  - [Predict on images](#predict-on-images)
  - [Evaluate (COCO mAP)](#evaluate-coco-map)
  - [Train on your own data](#train-on-your-own-data)
  - [Use it from Python](#use-it-from-python)
- [How EfficientDet works](#how-efficientdet-works)
- [Limitations](#limitations)
- [Acknowledgements and references](#acknowledgements-and-references)

---

## Features
- **The full EfficientDet architecture**: EfficientNet backbone, BiFPN with fast normalized fusion, shared class and box heads, and compound scaling from **D0 to D7** (`--compound_coef`).
- **Training pipeline**: focal loss + smooth-L1 box loss, COCO-format data loading with augmentation, AdamW, LR scheduling, gradient clipping, early stopping, TensorBoard logging, and checkpoint resume.
- **COCO evaluation** with `pycocotools` (the standard mAP metrics).
- **Pretrained models**: `coco-d0` … `coco-d7` load official COCO weights (80 classes) and plug into every script, so no training is needed to get started.
- **Real-time webcam demo**: fp16 inference, GPU preprocessing and threaded capture give a smooth 30 FPS video with live detections.
- **Runs anywhere**: picks CUDA, then Apple Silicon (MPS), then CPU automatically.

---

## Quick start: live detection in 3 commands
```bash
git clone https://github.com/Arrow0409/EfficientDet-Object-Detection-Implementation-with-PyTorch.git
cd EfficientDet-Object-Detection-Implementation-with-PyTorch
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python webcam.py
```
The COCO-pretrained EfficientDet-D0 is downloaded on first run (~15 MB) and detects the [80 COCO classes](efficientdet/config.py) (people, vehicles, animals, phones, laptops, cups, food, furniture and more). Press `q` to quit.

> **macOS:** the first launch after installing can take a minute while macOS checks the new libraries. If the camera won't open, allow your terminal (or VS Code) under *System Settings → Privacy & Security → Camera*.

---

## Models

| Model | Input size | Params | COCO AP (paper) | Live detection FPS* |
|---|---|---|---|---|
| `coco-d0` | 512 | 3.9M | 34.6 | ~28 |
| `coco-d1` | 640 | 6.6M | 40.5 | |
| `coco-d2` | 768 | 8.1M | 43.9 | ~10 |
| `coco-d3` | 896 | 12.0M | 47.2 | |
| `coco-d4` | 1024 | 20.7M | 49.7 | |
| `coco-d5` | 1280 | 33.7M | 51.5 | |
| `coco-d6` | 1280 | 51.9M | 52.6 | |
| `coco-d7` | 1536 | 51.9M | 53.7 | |

\* Measured with `webcam.py` on an Apple Silicon Mac (MPS, fp16). The video itself stays at the camera's 30 FPS; this column is how often the boxes update. A CUDA GPU is much faster.

**Choosing a model:** start with `coco-d0` for smooth real-time use; `coco-d2` noticeably improves accuracy on small or ambiguous objects. Larger models are best for offline images and video.

The pretrained weights are the official Google AutoML checkpoints, ported to PyTorch by the [`effdet`](https://github.com/rwightman/efficientdet-pytorch) package. Checkpoints you train with `train.py` work in every script the same way.

---

## Project structure
```
.
├── efficientdet/            # the library
│   ├── model.py             #   EfficientDet: backbone, BiFPN, heads, detect(), checkpoint save/load
│   ├── loss.py              #   focal loss + smooth-L1 box regression loss
│   ├── dataset.py           #   COCO-format dataset, transforms, batch collation
│   ├── utils.py             #   anchors, box decoding/clipping, device selection
│   ├── pretrained.py        #   load_detector(): coco-d0..d7 or your own checkpoint
│   └── config.py            #   COCO class names, category ids, drawing colors
├── train.py                 # train / fine-tune
├── eval.py                  # COCO mAP evaluation
├── predict.py               # draw predictions on a folder of COCO-format images
├── webcam.py                # real-time detection on a webcam or video file
├── assets/                  # README images
└── requirements.txt
```

---

## Usage

Every script takes `--help`, and `--device cuda|mps|cpu` to override the automatic choice. Wherever a script asks for a model, you can pass either a pretrained name (`coco-d0` … `coco-d7`) or a `.pth` checkpoint from `train.py`.

### Webcam / video
```bash
python webcam.py                                        # webcam, EfficientDet-D0
python webcam.py --pretrained_model coco-d2             # more accurate
python webcam.py --cls_threshold 0.6                    # fewer false positives
python webcam.py --source 1                             # a second camera
python webcam.py --source clip.mp4 --output out.mp4     # annotate a video file
python webcam.py --pretrained_model trained_models/efficientdet_d0_coco.pth   # your own model
```
Camera input is shown at full frame rate while detection runs on a background thread on the newest frame. Video files are processed frame by frame, so every frame gets its own detections. fp16 is on by default on GPUs (`--no_fp16` to disable).

### Predict on images
Draws boxes on every image of a COCO-format split and saves them to `--output`:
```bash
python predict.py --pretrained_model coco-d2 --data_path data/COCO --set_name val2017 --output predictions
```

### Evaluate (COCO mAP)
```bash
python eval.py --checkpoint coco-d0 --data_path data/COCO --set_name val2017
python eval.py --checkpoint trained_models/efficientdet_d0_coco.pth
```

### Train on your own data
**1. Get the data in COCO format.** Tools like [CVAT](https://www.cvat.ai/), [Label Studio](https://labelstud.io/) and [Roboflow](https://roboflow.com/) export it directly. Lay it out like this:
```
data/COCO/
├── annotations/
│   ├── instances_train2017.json
│   └── instances_val2017.json
└── images/
    ├── train2017/
    └── val2017/
```
The split names are configurable (`--train_set`, `--val_set`), and the class list is read from the annotation file, so any number of classes works.

**2. Train:**
```bash
python train.py --data_path data/COCO --compound_coef 0 --batch_size 8 --num_epochs 100
```

| Option | Default | Meaning |
|---|---|---|
| `--compound_coef` | `0` | model size, D0-D7 |
| `--image_size` | per model | input size (512 for D0) |
| `--batch_size` | `8` | images per step |
| `--lr` | `1e-4` | AdamW learning rate (reduced ×0.1 on plateau) |
| `--num_epochs` | `500` | maximum epochs |
| `--es_patience` | `0` (off) | stop after N epochs without validation improvement |
| `--num_workers` | `4` | data-loading processes |
| `--resume` | | continue from a `*_last.pth` checkpoint |

Outputs:
- `trained_models/efficientdet_d0_coco.pth`: best model by validation loss (use this for inference)
- `trained_models/efficientdet_d0_coco_last.pth`: latest state, for `--resume`
- `tensorboard/`: loss curves (`tensorboard --logdir tensorboard`)

The backbone starts from ImageNet weights. Training a detector from that point needs a reasonably large dataset and many epochs; for the 80 everyday COCO classes, the pretrained `coco-d*` models are far stronger than anything practical to train on a laptop.

### Use it from Python
```python
import cv2, torch
from efficientdet import load_detector, get_transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
model, info = load_detector("coco-d0", device)           # or "trained_models/efficientdet_d0_coco.pth"
model.eval()

image = cv2.cvtColor(cv2.imread("photo.jpg"), cv2.COLOR_BGR2RGB).astype("float32") / 255
sample = get_transforms(info["image_size"])({"img": image, "annot": torch.zeros(0, 5).numpy(), "scale": 1.0})

det = model.detect(sample["img"][None].to(device), score_threshold=0.5)[0]
for score, label, box in zip(det["scores"], det["labels"], det["boxes"] / sample["scale"]):
    print(f"{info['class_names'][label]:>12}  {score:.2f}  {box.tolist()}")
```

---

## How EfficientDet works

![BiFPN Architecture](assets/bifpn.png)

1. **Backbone:** an ImageNet-pretrained **EfficientNet** extracts features at strides 8, 16 and 32 (P3-P5); two extra downsampling steps add P6 and P7 for large objects.
2. **BiFPN:** a **bidirectional feature pyramid** repeatedly fuses the five levels top-down and bottom-up. Each fusion node learns how much to trust each input (*fast normalized fusion*), and the block is stacked several times.
3. **Heads:** small convolutional heads, shared across all levels, predict a class score and a box offset for 9 anchors (3 scales × 3 aspect ratios) at every location.
4. **Loss:** **focal loss** handles the huge imbalance between background and object anchors; **smooth-L1** regresses box offsets for anchors that overlap a ground-truth box.
5. **Inference:** scores above a threshold are kept and **class-aware non-maximum suppression** removes duplicate boxes.
6. **Compound scaling:** a single coefficient (D0-D7) scales the backbone, the BiFPN's width and depth, the head depth and the input resolution together, trading speed for accuracy.

---

## Limitations
- **Closed set:** a model only detects the classes it was trained on (80 for COCO). Objects outside that list are missed or labeled as the most similar class, for example a tablet as a "laptop". Raise `--cls_threshold` to cut these down.
- **Detecting arbitrary objects from text prompts** ("find my keys") needs an open-vocabulary detector such as [OWLv2](https://huggingface.co/docs/transformers/model_doc/owlv2) or [YOLO-World](https://github.com/AILab-CVC/YOLO-World); that is a different kind of model.
- The pretrained `coco-d*` models use the `effdet` network definition, so they can be used for inference and evaluation here but are not loaded into `efficientdet/model.py` for further training.

---

## Acknowledgements and references
- Mingxing Tan, Ruoming Pang, Quoc V. Le. *EfficientDet: Scalable and Efficient Object Detection.* CVPR 2020. [arXiv:1911.09070](https://arxiv.org/abs/1911.09070)
- Official implementation: [google/automl](https://github.com/google/automl/tree/master/efficientdet)
- Pretrained PyTorch weights: [rwightman/efficientdet-pytorch](https://github.com/rwightman/efficientdet-pytorch) (`effdet`, Apache-2.0)
- Backbone: [torchvision EfficientNet](https://pytorch.org/vision/stable/models/efficientnet.html)
- Dataset: [COCO](https://cocodataset.org/)
