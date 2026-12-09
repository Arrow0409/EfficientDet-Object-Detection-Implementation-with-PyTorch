"""Live EfficientDet detection on a webcam (or a video file).

    python webcam.py                                   # COCO-pretrained EfficientDet-D0 (needs: pip install effdet)
    python webcam.py --pretrained_model coco-d2        # a bigger, slower, more accurate pretrained model
    python webcam.py --pretrained_model trained_models/efficientdet_d0_coco.pth   # your own trained model
    python webcam.py --source path/to/video.mp4 --output annotated.mp4 --no_display

Camera input runs in real time: frames are read and shown on the main thread at the camera's
own rate while detection runs on a second thread on the newest frame, so the video stays smooth
and boxes update as fast as the model allows. Video files are processed frame by frame instead.

Press q or Esc in the window to quit.
"""
import argparse
import threading
import time

print("Loading PyTorch and OpenCV (the first run after installing can take a minute)...", flush=True)

import cv2
import numpy as np
import torch

from efficientdet.config import colors
from efficientdet.dataset import IMAGENET_MEAN, IMAGENET_STD
from efficientdet.model import EFFICIENTDET_CONFIGS
from efficientdet.pretrained import load_detector
from efficientdet.utils import get_device


def get_args():
    parser = argparse.ArgumentParser("Live EfficientDet object detection")
    parser.add_argument("--pretrained_model", type=str, default="coco-d0",
                        help='"coco-d0".."coco-d7" for COCO-pretrained weights, or a checkpoint from train.py')
    parser.add_argument("--source", type=str, default="0", help="camera index (0, 1, ...) or a video file path")
    parser.add_argument("--image_size", type=int, default=None, help="defaults to the model's own input size")
    parser.add_argument("--cls_threshold", type=float, default=0.5)
    parser.add_argument("--nms_threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None, help="cuda, mps or cpu (default: auto)")
    parser.add_argument("--no_fp16", action="store_true",
                        help="run in full precision (fp16 is used by default on GPU: ~1.35x faster, same detections)")
    parser.add_argument("--output", type=str, default=None, help="optionally save the annotated video here (.mp4)")
    parser.add_argument("--no_display", action="store_true", help="don't open a window (e.g. headless + --output)")
    return parser.parse_args()


class Preprocessor:
    """Frame (BGR uint8) -> normalized, padded square tensor on the device.

    Resizes the small uint8 image first and normalizes on the device, which is ~6x faster than
    normalizing the full-resolution frame in numpy, and matches the training transforms
    (ImageNet normalization, longer side resized to image_size, zero padding bottom/right)."""

    def __init__(self, image_size, device, dtype):
        self.size, self.device, self.dtype = image_size, device, dtype
        self.mean = torch.tensor(IMAGENET_MEAN * 255, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD * 255, device=device).view(1, 3, 1, 1)

    def __call__(self, frame):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        rh, rw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float()
        image = (image - self.mean) / self.std
        canvas = torch.zeros((1, 3, self.size, self.size), device=self.device)
        canvas[:, :, :rh, :rw] = image
        return canvas.to(self.dtype), scale


def draw(frame, det, names):
    if det is None:
        return
    boxes, scores, labels = det
    for score, label, (xmin, ymin, xmax, ymax) in zip(scores, labels, boxes):
        color = colors[label % len(colors)]
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
        text = f"{names[label]} : {score:.2f}"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_PLAIN, 1, 1)[0]
        cv2.rectangle(frame, (xmin, ymin), (xmin + text_size[0] + 3, ymin + text_size[1] + 4), color, -1)
        cv2.putText(frame, text, (xmin, ymin + text_size[1] + 4), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)


class Detector:
    def __init__(self, model, preprocess, opt):
        self.model, self.preprocess, self.opt = model, preprocess, opt

    def __call__(self, frame):
        """Returns (boxes as int lists in frame pixels, scores, labels)."""
        image, scale = self.preprocess(frame)
        det = self.model.detect(image, score_threshold=self.opt.cls_threshold,
                                nms_threshold=self.opt.nms_threshold)[0]
        boxes = (det["boxes"].float().cpu() / scale).round().int().tolist()
        return boxes, det["scores"].float().cpu().tolist(), det["labels"].cpu().tolist()


class AsyncDetector(threading.Thread):
    """Runs the detector on the newest submitted frame in the background; stale frames are skipped."""

    def __init__(self, detect):
        super().__init__(daemon=True)
        self.detect = detect
        self.cond = threading.Condition()
        self.pending = None
        self.result = None
        self.fps = 0.0
        self.error = None
        self.running = True

    def submit(self, frame):
        with self.cond:
            self.pending = frame
            self.cond.notify()

    def run(self):
        try:
            while self.running:
                with self.cond:
                    while self.pending is None and self.running:
                        self.cond.wait(timeout=0.1)
                    frame, self.pending = self.pending, None
                if frame is None:
                    continue
                start = time.perf_counter()
                result = self.detect(frame)
                fps = 1.0 / max(time.perf_counter() - start, 1e-6)
                self.result = result
                self.fps = fps if self.fps == 0 else 0.9 * self.fps + 0.1 * fps
        except Exception as e:  # surface errors to the main thread instead of dying silently
            self.error = e

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify()


class FpsMeter:
    def __init__(self):
        self.last, self.fps = None, 0.0

    def tick(self):
        now = time.perf_counter()
        if self.last is not None:
            fps = 1.0 / max(now - self.last, 1e-6)
            self.fps = fps if self.fps == 0 else 0.9 * self.fps + 0.1 * fps
        self.last = now
        return self.fps


def main(opt):
    device = get_device(opt.device)
    use_fp16 = device.type in ("cuda", "mps") and not opt.no_fp16
    dtype = torch.float16 if use_fp16 else torch.float32

    print(f"Loading model {opt.pretrained_model} on {device}{' (fp16)' if use_fp16 else ''}...", flush=True)
    model, checkpoint = load_detector(opt.pretrained_model, device)
    model = model.to(dtype).eval()
    image_size = (opt.image_size or checkpoint.get("image_size")
                  or EFFICIENTDET_CONFIGS[checkpoint["compound_coef"]][4])
    names = checkpoint["class_names"]
    detect = Detector(model, Preprocessor(image_size, device, dtype), opt)
    detect(np.zeros((480, 640, 3), np.uint8))  # warm-up: the first GPU pass is slow

    is_camera = opt.source.isdigit()
    print(f"Opening video source {opt.source}...", flush=True)
    cap = cv2.VideoCapture(int(opt.source) if is_camera else opt.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {opt.source!r}. On macOS, allow camera access for "
                         "your terminal/VS Code in System Settings > Privacy & Security > Camera.")
    if is_camera:
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    worker = AsyncDetector(detect) if is_camera else None
    if worker:
        worker.start()
    video_fps, writer = FpsMeter(), None
    print(f"Running EfficientDet-D{checkpoint['compound_coef']} on {device} at {image_size}px. Press q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if worker:
                if worker.error:
                    raise worker.error
                worker.submit(frame.copy())
                det, det_fps = worker.result, worker.fps
            else:
                start = time.perf_counter()
                det = detect(frame)
                det_fps = 1.0 / max(time.perf_counter() - start, 1e-6)

            draw(frame, det, names)
            num_objects = len(det[1]) if det else 0
            status = (f"video {video_fps.tick():.0f} FPS | detection {det_fps:.0f} FPS | {num_objects} objects"
                      if worker else f"detection {det_fps:.0f} FPS | {num_objects} objects")
            (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
            cv2.putText(frame, status, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if opt.output:
                if writer is None:
                    h, w = frame.shape[:2]
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(opt.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
                writer.write(frame)
            if not opt.no_display:
                cv2.imshow("EfficientDet", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if worker:
            worker.stop()
            worker.join(timeout=2)
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Saved annotated video to {opt.output}")
        if not opt.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main(get_args())
