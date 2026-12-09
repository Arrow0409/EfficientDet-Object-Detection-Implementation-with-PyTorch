import torch
import torch.nn as nn
import torch.nn.functional as F


def calc_iou(a, b):
    """IoU between every box in a [N, 4] and every box in b [M, 4] -> [N, M]."""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    iw = (torch.min(a[:, None, 2], b[None, :, 2]) - torch.max(a[:, None, 0], b[None, :, 0])).clamp(min=0)
    ih = (torch.min(a[:, None, 3], b[None, :, 3]) - torch.max(a[:, None, 1], b[None, :, 1])).clamp(min=0)
    intersection = iw * ih
    union = (area_a[:, None] + area_b[None, :] - intersection).clamp(min=1e-8)
    return intersection / union


class FocalLoss(nn.Module):
    """Focal loss for classification + smooth-L1 loss for box regression.

    Anchors with IoU >= pos_iou to a ground-truth box are positives, IoU < neg_iou are
    background, and the band in between is ignored. Each ground-truth box is also
    matched to its single best anchor, so small objects always get a positive.
    """

    def __init__(self, alpha=0.25, gamma=1.5, pos_iou=0.5, neg_iou=0.4,
                 box_std=(0.1, 0.1, 0.2, 0.2), smooth_l1_beta=1.0 / 9.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_iou = pos_iou
        self.neg_iou = neg_iou
        self.smooth_l1_beta = smooth_l1_beta
        self.box_std = tuple(box_std)

    def _focal(self, logits, targets):
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = p * targets + (1 - p) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return alpha_t * (1 - p_t) ** self.gamma * ce

    def forward(self, classifications, regressions, anchors, annotations):
        """
        classifications: [B, N, C] class logits
        regressions:     [B, N, 4] box deltas
        anchors:         [N, 4] anchors as [x1, y1, x2, y2]
        annotations:     [B, M, 5] boxes [x1, y1, x2, y2, class], padded with -1 rows
        Returns (classification_loss, regression_loss). As in RetinaNet, both are summed over
        the batch and divided by the batch's total number of positive anchors, so images with
        no objects still teach background without dominating the loss.
        """
        anchors = anchors.float()
        box_targets_std = torch.tensor(self.box_std, dtype=torch.float32, device=anchors.device)
        anchor_widths = anchors[:, 2] - anchors[:, 0]
        anchor_heights = anchors[:, 3] - anchors[:, 1]
        anchor_ctr_x = anchors[:, 0] + 0.5 * anchor_widths
        anchor_ctr_y = anchors[:, 1] + 0.5 * anchor_heights

        cls_loss_sum = classifications.new_zeros((), dtype=torch.float32)
        reg_loss_sum = classifications.new_zeros((), dtype=torch.float32)
        total_positive = 0
        for j in range(classifications.shape[0]):
            logits = classifications[j].float()
            regression = regressions[j].float()
            bbox_annotation = annotations[j]
            bbox_annotation = bbox_annotation[bbox_annotation[:, 4] >= 0]

            targets = torch.zeros_like(logits)

            if bbox_annotation.shape[0] == 0:
                # No objects: every anchor is background.
                cls_loss_sum = cls_loss_sum + self._focal(logits, targets).sum()
                continue

            iou = calc_iou(anchors, bbox_annotation[:, :4])  # [N, M]
            iou_max, iou_argmax = iou.max(dim=1)

            positive = iou_max >= self.pos_iou
            # Guarantee each ground-truth box its best-overlapping anchor.
            gt_best_iou, gt_best_anchor = iou.max(dim=0)
            matched = gt_best_iou > 0
            gt_idx = torch.arange(bbox_annotation.shape[0], device=iou.device)
            iou_argmax[gt_best_anchor[matched]] = gt_idx[matched]
            positive[gt_best_anchor[matched]] = True

            ignore = (iou_max >= self.neg_iou) & ~positive
            assigned = bbox_annotation[iou_argmax]
            num_positive = int(positive.sum())
            total_positive += num_positive

            targets[positive, assigned[positive, 4].long()] = 1.0
            cls_loss = self._focal(logits, targets)
            cls_loss[ignore] = 0.0
            cls_loss_sum = cls_loss_sum + cls_loss.sum()

            if num_positive > 0:
                gt = assigned[positive]
                gt_widths = gt[:, 2] - gt[:, 0]
                gt_heights = gt[:, 3] - gt[:, 1]
                gt_ctr_x = gt[:, 0] + 0.5 * gt_widths
                gt_ctr_y = gt[:, 1] + 0.5 * gt_heights
                gt_widths = gt_widths.clamp(min=1.0)
                gt_heights = gt_heights.clamp(min=1.0)

                aw, ah = anchor_widths[positive], anchor_heights[positive]
                box_targets = torch.stack([
                    (gt_ctr_x - anchor_ctr_x[positive]) / aw,
                    (gt_ctr_y - anchor_ctr_y[positive]) / ah,
                    torch.log(gt_widths / aw),
                    torch.log(gt_heights / ah),
                ], dim=1) / box_targets_std

                # Averaged over the 4 box coordinates below.
                reg_loss_sum = reg_loss_sum + F.smooth_l1_loss(
                    regression[positive], box_targets, beta=self.smooth_l1_beta, reduction="sum") / 4.0

        normalizer = max(total_positive, 1)
        return cls_loss_sum / normalizer, reg_loss_sum / normalizer
