import math

import numpy as np
import torch
import torch.nn as nn


def get_device(name=None):
    """Pick a torch device: the one requested, else CUDA, else Apple MPS, else CPU."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BBoxTransform(nn.Module):
    """Decode regression deltas (dx, dy, dw, dh) against anchors into [x1, y1, x2, y2] boxes."""

    def __init__(self, mean=(0.0, 0.0, 0.0, 0.0), std=(0.1, 0.1, 0.2, 0.2)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32), persistent=False)
        # Cap exp() of the size deltas so a bad prediction can't overflow to inf.
        self.max_log_scale = math.log(1000.0 / 16)

    def forward(self, anchors, deltas):
        # anchors: [N, 4], deltas: [B, N, 4] -> boxes [B, N, 4]
        widths = anchors[:, 2] - anchors[:, 0]
        heights = anchors[:, 3] - anchors[:, 1]
        ctr_x = anchors[:, 0] + 0.5 * widths
        ctr_y = anchors[:, 1] + 0.5 * heights

        deltas = deltas * self.std + self.mean
        dx, dy, dw, dh = deltas.unbind(dim=-1)
        dw = dw.clamp(max=self.max_log_scale)
        dh = dh.clamp(max=self.max_log_scale)

        pred_ctr_x = ctr_x + dx * widths
        pred_ctr_y = ctr_y + dy * heights
        pred_w = torch.exp(dw) * widths
        pred_h = torch.exp(dh) * heights

        return torch.stack([
            pred_ctr_x - 0.5 * pred_w,
            pred_ctr_y - 0.5 * pred_h,
            pred_ctr_x + 0.5 * pred_w,
            pred_ctr_y + 0.5 * pred_h,
        ], dim=-1)


class ClipBoxes(nn.Module):
    """Clip [x1, y1, x2, y2] boxes to the image."""

    def forward(self, boxes, height, width):
        return torch.stack([
            boxes[..., 0].clamp(0, width),
            boxes[..., 1].clamp(0, height),
            boxes[..., 2].clamp(0, width),
            boxes[..., 3].clamp(0, height),
        ], dim=-1)


class Anchors(nn.Module):
    """Anchor boxes for pyramid levels P3-P7, in the same order as the heads' outputs
    (level, then row, then column, then anchor)."""

    def __init__(self, anchor_scale=4.0, pyramid_levels=(3, 4, 5, 6, 7),
                 ratios=(0.5, 1.0, 2.0), scales=(2 ** 0, 2 ** (1.0 / 3.0), 2 ** (2.0 / 3.0))):
        super().__init__()
        self.pyramid_levels = list(pyramid_levels)
        self.strides = [2 ** p for p in self.pyramid_levels]
        self.sizes = [anchor_scale * s for s in self.strides]
        self.ratios = np.array(ratios, dtype=np.float64)
        self.scales = np.array(scales, dtype=np.float64)
        self._cache = {}

    @property
    def num_anchors(self):
        return len(self.ratios) * len(self.scales)

    def forward(self, feature_shapes, device):
        """feature_shapes: the (H, W) of each pyramid level's feature map. Returns [N, 4]."""
        key = (tuple(tuple(int(v) for v in s) for s in feature_shapes), str(device))
        if key not in self._cache:
            all_anchors = [
                shift(shape, stride, generate_anchors(size, self.ratios, self.scales))
                for shape, stride, size in zip(key[0], self.strides, self.sizes)
            ]
            self._cache[key] = torch.from_numpy(
                np.concatenate(all_anchors, axis=0).astype(np.float32)).to(device)
        return self._cache[key]


def generate_anchors(base_size=16, ratios=None, scales=None):
    """Reference anchors centred on (0, 0) for one location, as [x1, y1, x2, y2]."""
    if ratios is None:
        ratios = np.array([0.5, 1, 2])
    if scales is None:
        scales = np.array([2 ** 0, 2 ** (1.0 / 3.0), 2 ** (2.0 / 3.0)])

    num_anchors = len(ratios) * len(scales)
    anchors = np.zeros((num_anchors, 4))
    anchors[:, 2:] = base_size * np.tile(scales, (2, len(ratios))).T
    areas = anchors[:, 2] * anchors[:, 3]
    anchors[:, 2] = np.sqrt(areas / np.repeat(ratios, len(scales)))
    anchors[:, 3] = anchors[:, 2] * np.repeat(ratios, len(scales))
    anchors[:, 0::2] -= np.tile(anchors[:, 2] * 0.5, (2, 1)).T
    anchors[:, 1::2] -= np.tile(anchors[:, 3] * 0.5, (2, 1)).T
    return anchors


def shift(shape, stride, anchors):
    """Tile the reference anchors over an (H, W) feature map with the given stride."""
    shift_x = (np.arange(0, shape[1]) + 0.5) * stride
    shift_y = (np.arange(0, shape[0]) + 0.5) * stride
    shift_x, shift_y = np.meshgrid(shift_x, shift_y)
    shifts = np.vstack((
        shift_x.ravel(), shift_y.ravel(),
        shift_x.ravel(), shift_y.ravel()
    )).transpose()

    A = anchors.shape[0]
    K = shifts.shape[0]
    all_anchors = anchors.reshape((1, A, 4)) + shifts.reshape((1, K, 4)).transpose((1, 0, 2))
    return all_anchors.reshape((K * A, 4))
