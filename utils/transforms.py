from __future__ import annotations

import random
from typing import Sequence

import torch
from PIL import Image, ImageEnhance, ImageOps
import torchvision.transforms.functional as F

from .box_ops import clip_boxes_to_image, remove_small_boxes
from .misc import IMAGENET_MEAN, IMAGENET_STD


def _filter_boxes(boxes: torch.Tensor, labels: torch.Tensor, height: int, width: int, min_size: float = 2.0):
    boxes = clip_boxes_to_image(boxes, height, width)
    keep = remove_small_boxes(boxes, min_size)
    return boxes[keep], labels[keep]


class DetectionTransform:
    def __init__(self, train: bool, img_size: int = 448, multiscale: Sequence[int] | None = None):
        self.train = train
        self.img_size = img_size
        self.multiscale = list(multiscale or [img_size])

    def __call__(self, image: Image.Image, target: dict) -> tuple[torch.Tensor, dict]:
        boxes = target["boxes"].clone().float()
        labels = target["labels"].clone().long()
        if self.train:
            image, boxes, labels = self._augment(image, boxes, labels)
        size = self.img_size
        image, boxes = self._resize_square(image, boxes, size)
        boxes, labels = _filter_boxes(boxes, labels, size, size)
        tensor = F.to_tensor(image)
        tensor = F.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        target = dict(target)
        target["boxes"] = boxes
        target["labels"] = labels
        target["size"] = torch.tensor([size, size], dtype=torch.long)
        return tensor, target

    def _augment(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor):
        if random.random() < 0.5:
            w, _ = image.size
            image = ImageOps.mirror(image)
            if boxes.numel() > 0:
                x1 = w - boxes[:, 2]
                x2 = w - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x1, x2

        image = self._color_jitter(image)

        scale = random.uniform(0.7, 1.3)
        if abs(scale - 1.0) > 1e-3:
            w, h = image.size
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            image = image.resize((nw, nh), Image.BILINEAR)
            boxes = boxes * torch.tensor([nw / w, nh / h, nw / w, nh / h], dtype=torch.float32)

        image, boxes, labels = self._safe_random_crop(image, boxes, labels)
        image, boxes, labels = self._random_translate(image, boxes, labels)

        return image, boxes, labels

    def _color_jitter(self, image: Image.Image) -> Image.Image:
        for enhancer, amount in [
            (ImageEnhance.Brightness, 0.1),
            (ImageEnhance.Contrast, 0.1),
            (ImageEnhance.Color, 0.1),
        ]:
            image = enhancer(image).enhance(random.uniform(1 - amount, 1 + amount))
        return image

    def _safe_random_crop(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor):
        w, h = image.size
        if w < 32 or h < 32 or random.random() > 0.5:
            return image, boxes, labels
        for _ in range(10):
            crop_w = random.randint(max(16, int(0.6 * w)), w)
            crop_h = random.randint(max(16, int(0.6 * h)), h)
            if boxes.numel() > 0:
                idx = random.randrange(boxes.shape[0])
                cx = float((boxes[idx, 0] + boxes[idx, 2]) * 0.5)
                cy = float((boxes[idx, 1] + boxes[idx, 3]) * 0.5)
                left = int(min(max(0, cx - random.uniform(0.2, 0.8) * crop_w), w - crop_w))
                top = int(min(max(0, cy - random.uniform(0.2, 0.8) * crop_h), h - crop_h))
            else:
                left = random.randint(0, w - crop_w)
                top = random.randint(0, h - crop_h)
            new_boxes = boxes.clone()
            if new_boxes.numel() > 0:
                new_boxes[:, [0, 2]] -= left
                new_boxes[:, [1, 3]] -= top
                new_boxes, new_labels = _filter_boxes(new_boxes, labels, crop_h, crop_w)
                if labels.numel() > 0 and new_boxes.numel() == 0:
                    continue
            else:
                new_labels = labels
            return image.crop((left, top, left + crop_w, top + crop_h)), new_boxes, new_labels
        return image, boxes, labels

    def _random_translate(self, image: Image.Image, boxes: torch.Tensor, labels: torch.Tensor):
        w, h = image.size
        max_dx, max_dy = int(0.1 * w), int(0.1 * h)
        if max_dx == 0 and max_dy == 0:
            return image, boxes, labels
        dx = random.randint(-max_dx, max_dx)
        dy = random.randint(-max_dy, max_dy)
        canvas = Image.new("RGB", (w, h), (0, 0, 0))
        canvas.paste(image, (dx, dy))
        if boxes.numel() > 0:
            boxes = boxes + torch.tensor([dx, dy, dx, dy], dtype=torch.float32)
            boxes, labels = _filter_boxes(boxes, labels, h, w)
        return canvas, boxes, labels

    def _resize_square(self, image: Image.Image, boxes: torch.Tensor, size: int):
        w, h = image.size
        image = image.resize((size, size), Image.BILINEAR)
        if boxes.numel() > 0:
            boxes = boxes * torch.tensor([size / w, size / h, size / w, size / h], dtype=torch.float32)
        return image, boxes
