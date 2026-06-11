from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .box_ops import clip_boxes_to_image, remove_small_boxes
from .misc import CLASSES, load_json


class DetectionDataset(Dataset):
    def __init__(self, annotation_path: str, image_dir: str, transforms=None):
        self.annotation_path = Path(annotation_path)
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        data = load_json(self.annotation_path)
        self.classes = data.get("classes", CLASSES)
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.images = data.get("images", [])
        anns_by_image = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_image[ann.get("image_id")].append(ann)
        self.anns_by_image = anns_by_image

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        image_id = info["id"]
        file_name = Path(info.get("file_name", image_id)).name
        image_path = self.image_dir / file_name
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        boxes = []
        labels = []
        for ann in self.anns_by_image.get(image_id, []):
            cls = ann.get("class")
            if cls not in self.class_to_idx:
                continue
            box = ann.get("bbox", [])
            if len(box) != 4:
                continue
            boxes.append([float(v) for v in box])
            labels.append(self.class_to_idx[cls])

        boxes_t = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_t = torch.tensor(labels, dtype=torch.long)
        if boxes_t.numel() > 0:
            boxes_t = clip_boxes_to_image(boxes_t, height, width)
            keep = remove_small_boxes(boxes_t, 2.0)
            boxes_t = boxes_t[keep]
            labels_t = labels_t[keep]

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": image_id,
            "orig_size": torch.tensor([height, width], dtype=torch.long),
            "size": torch.tensor([height, width], dtype=torch.long),
        }
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        return image, target
