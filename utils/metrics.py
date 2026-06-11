from __future__ import annotations

from collections import defaultdict

import numpy as np

from .misc import CLASSES, load_json


def iou_np(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union


def voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_map50(gt_json: str, predictions: list[dict], iou_thr: float = 0.5) -> float:
    gt = load_json(gt_json)
    classes = gt.get("classes", CLASSES)
    gt_by_class = {c: defaultdict(list) for c in classes}
    for ann in gt.get("annotations", []):
        if ann.get("class") in gt_by_class:
            gt_by_class[ann["class"]][ann["image_id"]].append(ann["bbox"])
    pred_by_class = {c: [] for c in classes}
    for item in predictions:
        image_id = item.get("image_id")
        for box in item.get("boxes", []):
            cls = box.get("class")
            if cls in pred_by_class:
                pred_by_class[cls].append((image_id, float(box.get("confidence", 0.0)), box.get("bbox", [0, 0, 0, 0])))
    aps = []
    for cls in classes:
        npos = sum(len(v) for v in gt_by_class[cls].values())
        if npos == 0:
            continue
        preds = sorted(pred_by_class[cls], key=lambda x: x[1], reverse=True)
        matched = {img: np.zeros(len(boxes), dtype=bool) for img, boxes in gt_by_class[cls].items()}
        tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
        for i, (img, _score, box) in enumerate(preds):
            gts = gt_by_class[cls].get(img, [])
            if not gts:
                fp[i] = 1
                continue
            ious = np.array([iou_np(box, gt_box) for gt_box in gts])
            j = int(ious.argmax())
            if ious[j] >= iou_thr and not matched[img][j]:
                tp[i] = 1; matched[img][j] = True
            else:
                fp[i] = 1
        if len(preds) == 0:
            aps.append(0.0)
            continue
        fp = np.cumsum(fp); tp = np.cumsum(tp)
        rec = tp / max(npos, np.finfo(np.float64).eps)
        prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        aps.append(voc_ap(rec, prec))
    return float(np.mean(aps)) if aps else 0.0
