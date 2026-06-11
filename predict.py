from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm.auto import tqdm

from models import FCOSDetector
from utils.box_ops import clip_boxes_to_image, remove_small_boxes
from utils.losses import LEVEL_STRIDES, flatten_predictions, make_grid_points, distances_to_boxes
from utils.checkpoint import ensure_checkpoint
from utils.misc import CLASSES, IMAGENET_MEAN, IMAGENET_STD, list_images, load_json, save_json
from utils.nms import batched_class_nms
import torchvision.transforms.functional as TF


def preprocess(image: Image.Image, img_size: int):
    ow, oh = image.size
    resized = image.resize((img_size, img_size), Image.BILINEAR)
    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
    return tensor, (oh, ow)


def decode_outputs(outputs, img_size: int, conf_thres: float = 0.25, nms_iou: float = 0.5, topk: int = 300, max_det: int = 100):
    cls_logits, reg_pred, ctr_logits = flatten_predictions(outputs)
    points = torch.cat(make_grid_points(outputs["cls"])[0], dim=0)
    results = []
    for b in range(cls_logits.shape[0]):
        cls_prob = cls_logits[b].sigmoid()
        ctr_prob = ctr_logits[b].sigmoid().unsqueeze(1)
        scores_all = cls_prob * ctr_prob
        scores, labels = scores_all.max(dim=1)
        keep = scores >= conf_thres
        if keep.sum() == 0:
            results.append({"boxes": scores.new_zeros((0, 4)), "scores": scores.new_zeros((0,)), "labels": labels.new_zeros((0,), dtype=torch.long)})
            continue
        scores, labels = scores[keep], labels[keep]
        regs = F.relu(reg_pred[b, keep])
        pts = points[keep]
        if scores.numel() > topk:
            top_scores, idx = scores.topk(topk)
            scores, labels, regs, pts = top_scores, labels[idx], regs[idx], pts[idx]
        boxes = distances_to_boxes(pts, regs)
        boxes = clip_boxes_to_image(boxes, img_size, img_size)
        valid = remove_small_boxes(boxes, 1.0)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        keep_idx = batched_class_nms(boxes, scores, labels, nms_iou, max_det)
        results.append({"boxes": boxes[keep_idx], "scores": scores[keep_idx], "labels": labels[keep_idx]})
    return results


def predict_one(model, image: Image.Image, device, img_size, conf, nms_iou, topk, tta=False):
    tensor, (oh, ow) = preprocess(image, img_size)
    with torch.no_grad():
        det = decode_outputs(model(tensor.unsqueeze(0).to(device)), img_size, conf, nms_iou, topk)[0]
    boxes, scores, labels = det["boxes"].cpu(), det["scores"].cpu(), det["labels"].cpu()
    if tta:
        flip = image.transpose(Image.FLIP_LEFT_RIGHT)
        ftensor, _ = preprocess(flip, img_size)
        with torch.no_grad():
            fdet = decode_outputs(model(ftensor.unsqueeze(0).to(device)), img_size, conf, nms_iou, topk)[0]
        fboxes = fdet["boxes"].cpu()
        if fboxes.numel() > 0:
            x1 = img_size - fboxes[:, 2]
            x2 = img_size - fboxes[:, 0]
            fboxes[:, 0], fboxes[:, 2] = x1, x2
            boxes = torch.cat([boxes, fboxes], dim=0)
            scores = torch.cat([scores, fdet["scores"].cpu()], dim=0)
            labels = torch.cat([labels, fdet["labels"].cpu()], dim=0)
            keep = batched_class_nms(boxes, scores, labels, nms_iou, 100)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if boxes.numel() > 0:
        boxes[:, [0, 2]] *= ow / img_size
        boxes[:, [1, 3]] *= oh / img_size
        boxes = clip_boxes_to_image(boxes, oh, ow)
    return boxes, scores, labels, (oh, ow)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--output", default="predictions.json")
    p.add_argument("--checkpoint", default="./models/best.pth")
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--nms_iou", type=float, default=None)
    p.add_argument("--topk", type=int, default=300)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--tta", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = ensure_checkpoint(args.checkpoint)
    ckpt = torch.load(checkpoint, map_location=device)
    img_size = int(args.img_size or ckpt.get("img_size", 448))
    config_path = checkpoint.with_name("best_config.json")
    conf, nms_iou = 0.25, 0.5
    if config_path.exists():
        cfg = load_json(config_path)
        conf = float(cfg.get("conf_threshold", conf))
        nms_iou = float(cfg.get("nms_iou", nms_iou))
    if args.conf is not None:
        conf = args.conf
    if args.nms_iou is not None:
        nms_iou = args.nms_iou
    model = FCOSDetector(num_classes=len(CLASSES), backbone_name=ckpt.get("backbone", "convnext_tiny")).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    image_paths = list_images(args.image_dir)
    outputs = []
    for image_path in tqdm(image_paths, desc="Predicting"):
        image = Image.open(image_path).convert("RGB")
        boxes, scores, labels, (oh, ow) = predict_one(model, image, device, img_size, conf, nms_iou, args.topk, args.tta)
        entry = {"image_id": image_path.name, "boxes": []}
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.tolist()
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(ow, x2), min(oh, y2)
            if x2 > x1 and y2 > y1:
                entry["boxes"].append({"class": CLASSES[int(label)], "confidence": float(max(0.0, min(1.0, float(score)))), "bbox": [x1, y1, x2, y2]})
        outputs.append(entry)
    save_json(outputs, args.output)
    print(f"Wrote {args.output} with {len(outputs)} images")


if __name__ == "__main__":
    main()
