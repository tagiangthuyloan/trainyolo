from __future__ import annotations

import argparse
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from models import FCOSDetector
from utils.dataset import DetectionDataset
from utils.losses import detection_loss
from utils.metrics import evaluate_map50
from utils.misc import CLASSES, ModelEma, collate_fn, ensure_dir, gpu_mem_mb, move_targets_to_device, run_external_eval, save_json, seed_everything
from utils.transforms import DetectionTransform


def set_backbone_trainable(model, trainable: bool):
    for p in model.backbone.parameters():
        p.requires_grad_(trainable)


def build_optimizer(model, backbone_lr, lr, weight_decay):
    return torch.optim.AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad], "lr": lr},
    ], weight_decay=weight_decay)


def predict_dataset(model, loader, device, out_path, conf=0.25, nms_iou=0.5, topk=300):
    from predict import decode_outputs
    model.eval()
    results = []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Validation inference", leave=False):
            images = images.to(device)
            outputs = model(images)
            decoded = decode_outputs(outputs, images.shape[-1], conf, nms_iou, topk)
            for det, tgt in zip(decoded, targets):
                oh, ow = int(tgt["orig_size"][0]), int(tgt["orig_size"][1])
                scale_x, scale_y = ow / images.shape[-1], oh / images.shape[-2]
                boxes = det["boxes"].cpu()
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y
                entry = {"image_id": tgt["image_id"], "boxes": []}
                for box, score, label in zip(boxes, det["scores"].cpu(), det["labels"].cpu()):
                    x1, y1, x2, y2 = box.tolist()
                    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(ow, x2), min(oh, y2)
                    if x2 > x1 and y2 > y1:
                        entry["boxes"].append({"class": CLASSES[int(label)], "confidence": float(score), "bbox": [x1, y1, x2, y2]})
                results.append(entry)
    save_json(results, out_path)
    return results


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_data", required=True)
    p.add_argument("--val_data", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--val_image_dir", required=True)
    p.add_argument("--checkpoint_dir", default="./models/")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--img_size", type=int, default=448)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone_lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--ema", action="store_true", help="Enable exponential moving average of weights (disabled by default).")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ensure_dir(args.checkpoint_dir)
    train_tf = DetectionTransform(True, args.img_size, [args.img_size])
    val_tf = DetectionTransform(False, args.img_size)
    train_ds = DetectionDataset(args.train_data, args.image_dir, train_tf)
    val_ds = DetectionDataset(args.val_data, args.val_image_dir, val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available())
    model = FCOSDetector(num_classes=len(CLASSES)).to(device)
    set_backbone_trainable(model, False)
    optimizer = build_optimizer(model, args.backbone_lr, args.lr, args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    ema = ModelEma(model) if args.ema else None
    best_map, bad_epochs = -1.0, 0

    for epoch in range(1, args.epochs + 1):
        if epoch == 4:
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(model, args.backbone_lr, args.lr, args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, (args.epochs - epoch + 1) * len(train_loader)))
        model.train()
        sums = {"loss": 0.0, "cls_loss": 0.0, "box_loss": 0.0, "centerness_loss": 0.0, "num_pos": 0.0}
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", leave=False)
        for images, targets in train_bar:
            images = images.to(device, non_blocking=True)
            targets = move_targets_to_device(targets, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                loss_dict = detection_loss(model(images), targets, len(CLASSES))
                loss = loss_dict["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            for k in sums:
                sums[k] += float(loss_dict[k])
            lr = optimizer.param_groups[-1]["lr"]
            train_bar.set_postfix(loss=f"{float(loss):.3f}", cls=f"{float(loss_dict['cls_loss']):.3f}", box=f"{float(loss_dict['box_loss']):.3f}", ctr=f"{float(loss_dict['centerness_loss']):.3f}", lr=f"{lr:.2e}", pos=int(loss_dict["num_pos"]), mem=f"{gpu_mem_mb():.0f}MB")

        eval_model = ema.module.to(device) if ema is not None else model
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch}/{args.epochs} [val]", leave=False)
        val_loss, val_batches = 0.0, 0
        eval_model.eval()
        with torch.no_grad():
            for images, targets in val_bar:
                images = images.to(device, non_blocking=True)
                targets_dev = move_targets_to_device(targets, device)
                loss_dict = detection_loss(eval_model(images), targets_dev, len(CLASSES))
                val_loss += float(loss_dict["loss"])
                val_batches += 1
                val_bar.set_postfix(loss=f"{float(loss_dict['loss']):.3f}", cls=f"{float(loss_dict['cls_loss']):.3f}", box=f"{float(loss_dict['box_loss']):.3f}", ctr=f"{float(loss_dict['centerness_loss']):.3f}", pos=int(loss_dict["num_pos"]), mem=f"{gpu_mem_mb():.0f}MB")

        pred_path = "val_predictions.json"
        preds = predict_dataset(eval_model, val_loader, device, pred_path, conf=0.25, nms_iou=0.5)
        map50 = run_external_eval(args.val_data, pred_path, "val_score.json")
        if map50 is None:
            map50 = evaluate_map50(args.val_data, preds)
            save_json({"mAP@0.5": map50, "source": "internal"}, "val_score.json")
        improved = map50 > best_map
        if improved:
            best_map = map50
            bad_epochs = 0
            torch.save({"model": eval_model.state_dict(), "classes": CLASSES, "img_size": args.img_size, "backbone": getattr(model, "backbone_name", "convnext_tiny")}, ckpt_dir / "best.pth")
        else:
            bad_epochs += 1
        n = max(1, len(train_loader))
        print(f"Epoch {epoch}: train_loss={sums['loss']/n:.4f} val_loss={val_loss/max(1,val_batches):.4f} mAP@0.5={map50:.4f} best={best_map:.4f}")
        if bad_epochs >= args.patience:
            print(f"Early stopping after {bad_epochs} epochs without improvement.")
            break

    best_cfg = {"conf_threshold": 0.25, "nms_iou": 0.5, "map50": best_map}
    save_json(best_cfg, ckpt_dir / "best_config.json")
    print(f"Inference config: {best_cfg}")


if __name__ == "__main__":
    main()
