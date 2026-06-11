from __future__ import annotations

import torch

from .box_ops import box_iou


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        order = order[1:][ious <= iou_threshold]
    return torch.stack(keep) if keep else torch.empty((0,), dtype=torch.long, device=boxes.device)


def batched_class_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float,
    max_detections: int = 100,
) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    keep_all = []
    for cls in labels.unique():
        idx = torch.where(labels == cls)[0]
        keep = nms(boxes[idx], scores[idx], iou_threshold)
        keep_all.append(idx[keep])
    keep = torch.cat(keep_all) if keep_all else torch.empty((0,), dtype=torch.long, device=boxes.device)
    keep = keep[scores[keep].argsort(descending=True)]
    return keep[:max_detections]
