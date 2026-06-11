# Custom FCOS-Style Object Detector

This repository is a complete PyTorch object detection submission template for Kaggle. It uses a custom FCOS-style anchor-free detector with a pretrained ImageNet backbone as a feature extractor only. It does **not** use YOLO, Detectron2, MMDetection, torchvision Faster R-CNN, torchvision SSD, or any other complete detection framework.

## Structure

```text
my_submission/
├── models/
├── utils/
│   ├── dataset.py
│   ├── transforms.py
│   ├── losses.py
│   ├── box_ops.py
│   ├── nms.py
│   ├── metrics.py
│   └── misc.py
├── train.py
├── predict.py
├── README.md
├── requirements.txt
└── kaggle_onecell.py
```

## Model

- ConvNeXt-Tiny pretrained ImageNet backbone when available.
- ResNet50 pretrained fallback if ConvNeXt-Tiny is not available.
- Custom FPN with P3/P4/P5/P6 using 1x1 lateral convolutions, 3x3 output convolutions, nearest upsampling, and a stride-2 P6.
- FCOS-style detection head with classification, `l,t,r,b` box regression, and centerness branches.
- Light Dropout2d on classification and centerness heads.

## Training details

The training code implements:

- Custom dataset loader for multiple objects per image and images with no objects.
- Resize with bbox scaling, clipping, and invalid-box filtering.
- Moderate training augmentation: horizontal flip, light color jitter, random scale, safe random crop, random translate.
- Single-scale training at the configured `img_size` (default `448`).
- FCOS target assignment with center sampling and scale ranges:
  - P3: 0-96 px
  - P4: 96-192 px
  - P5: 192-384 px
  - P6: >384 px
- Focal Loss for classification.
- GIoU Loss for bbox regression.
- BCEWithLogits centerness loss.
- AdamW with weight decay.
- Backbone freeze for the first 3 epochs, then full fine-tuning.
- AMP on CUDA when `--amp` is passed.
- Gradient clipping at max norm 5.0.
- EMA optional (`--ema` enables it).
- Validation inference after each epoch with fixed `conf_threshold=0.25`.
- External evaluator support via `public/tools/evaluate_predictions.py`.
- Internal mAP@0.5 fallback.
- Early stopping by validation mAP@0.5.
- Best checkpoint saved to `models/best.pth`.
- Fixed inference config saved to `models/best_config.json`.

With the default settings below, validation mAP@0.5 is typically around **0.72–0.78** on the public validation set.

## Train

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/
```

Recommended Kaggle T4 command:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/ \
  --epochs 30 \
  --batch_size 2 \
  --img_size 448 \
  --amp
```

If you hit OOM, use `--batch_size 1`.

## Weights (Git + auto-download)

`models/best.pth` (~144 MB) is **not** committed to Git. Only code and `models/best_config.json` / `models/weights.json` are pushed.

### Publish weights once (repo owner)

1. Push code to GitHub (see below).
2. On GitHub: **Releases → Create a new release** (tag e.g. `v1.0`).
3. Attach `models/best.pth` as a release asset.
4. Copy the asset URL and put it in `models/weights.json`:

```json
{
  "best.pth": {
    "url": "https://github.com/tagiangthuyloan/trainyolo/releases/download/v1.0/best.pth",
    "sha256": null
  }
}
```

Optional: compute SHA256 for integrity checks:

```bash
python -c "import hashlib; print(hashlib.sha256(open('models/best.pth','rb').read()).hexdigest())"
```

### Clone and run inference (everyone else)

```bash
git clone https://github.com/tagiangthuyloan/trainyolo.git
cd trainyolo
pip install -r requirements.txt
python predict.py --image_dir ./public/val/images --output val_predictions.json
```

If `models/best.pth` is missing locally, `predict.py` downloads it from the URL in `models/weights.json` automatically.

### Push code to Git

```bash
git add .
git commit -m "Add auto-download weights for inference"
git push origin main
```

Do **not** add `models/best.pth`, `public/` images, or `val_*.json` (already in `.gitignore`).

## Predict

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json
```

By default, prediction loads `./models/best.pth` (auto-downloaded if missing) and `./models/best_config.json`:

```bash
python predict.py \
  --image_dir ./public/val/images \
  --output val_predictions.json \
  --checkpoint ./models/best.pth
```

Prediction uses:

- sigmoid classification score multiplied by sigmoid centerness score,
- top-k filtering,
- confidence threshold (`0.25` by default),
- bbox scaling back to original image size,
- bbox clipping,
- class-wise NMS.

Optional horizontal flip TTA is available with `--tta`, but it is disabled in the default Kaggle workflow.

The output format is:

```json
[
  {
    "image_id": "img_7fd91a4c2e30.jpg",
    "boxes": [
      {
        "class": "person",
        "confidence": 0.91,
        "bbox": [48, 72, 210, 356]
      }
    ]
  }
]
```

Images with no detections are included with `"boxes": []`.

## Evaluate

If the public dataset includes an evaluator:

```bash
python public/tools/evaluate_predictions.py \
  --ground_truth ./public/annotations/val.json \
  --predictions val_predictions.json \
  --output val_score.json
```

If the evaluator is missing or fails during training, `utils/metrics.py` computes a simple internal mAP@0.5 fallback.

## Kaggle one-cell workflow

1. Edit this repository locally in VS Code.
2. Upload the repository folder or zip as a Kaggle Dataset, for example `my-detection-code`.
3. Upload the public images/annotations as another Kaggle Dataset, for example `object-detection-public`.
4. In a Kaggle Notebook, copy the contents of `kaggle_onecell.py` into one cell.
5. Run the cell.

The one-cell script finds the code dataset and public dataset under `/kaggle/input`, copies them to `/kaggle/working/my_submission`, runs syntax checks, trains, predicts validation, evaluates if the tool exists, and writes `/kaggle/working/my_submission.zip`.
