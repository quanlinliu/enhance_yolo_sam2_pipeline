# Rocket YOLO-SAM2 Pipeline

Local rocket image enhancement, detection, and segmentation pipeline built around `YOLO` and `SAM2`.

This repository is the final public version of the project line. It combines image enhancement, rocket-body detection, prompt filtering, and SAM2 mask generation into one local runtime workflow with reproducible outputs.

## Highlights

- Fully local runtime with no cloud API dependency
- `YOLO` detection followed by `SAM2` segmentation
- Built-in image enhancement before detection
- Rejects non-target classes such as `Engine Flames`
- Supports merged-box prompting or per-box prompting
- Includes optional training flow for the rocket detector

## Preview

### YOLO detection result

![YOLO detection preview](outputs/sample_rocket.before-kylin-portable-fix-20260719/03_yolo/yolo_boxes.jpg)

### SAM2 segmentation result

![SAM2 segmentation preview](outputs/sample_rocket.before-kylin-portable-fix-20260719/04_sam2/result.jpg)

## Pipeline Overview

The runtime flow is:

1. load an input image
2. enhance the image with the local OpenCV enhancement module
3. detect `Rocket Body` boxes with the local YOLO checkpoint
4. pass accepted boxes into the local SAM2 checkpoint
5. save the original image, enhanced image, detections, masks, overlays, and CSV metadata under `outputs/`

## Main Features

| Feature | Description |
|---|---|
| Enhancement | Improves the source image before detection |
| YOLO filtering | Keeps accepted `Rocket Body` detections and rejects irrelevant classes |
| SAM2 prompting | Supports merged long-box prompting or separate accepted boxes |
| Pure SAM2 mode | Runs one-point SAM2 inference without YOLO for quick testing |
| Training script | Retrains the local rocket detector when the dataset is present |
| Exported artifacts | Saves images, masks, overlays, boxes, and CSV summaries |

## Required Local Assets

Keep these files and directories when copying the project to another computer:

```text
configs/paths.yaml
models/yolo/rocket_body_yolo11_best.pt
models/sam2/checkpoints/sam2.1_hiera_small.real.pt
third_party/sam2/
src/
scripts/
requirements.txt
```

The training dataset is only needed if you want to retrain:

```text
datasets/rocket_detect_v37/
models/yolo/yolov8n_base.pt
```

## Quick Start

From the project root:

```bash
bash scripts/setup_env.sh
bash scripts/check_local_assets.sh
```

`check_local_assets.sh` verifies the local weights, SAM2 source, config, Python environment, and available device.

## Run Enhancement + YOLO + SAM2

Put images under `inputs/images/`, then run:

```bash
bash scripts/run_pipeline.sh \
  --source inputs/images/your_rocket_image.jpg \
  --conf 0.25 \
  --imgsz 960
```

`--source` can point to one image or a folder of images.

By default, accepted `Rocket Body` detections are merged into one enlarged long prompt box before SAM2. Non-target classes such as `Engine Flames` are rejected and do not enter SAM2. Use `--no-merge-box` to keep separate accepted boxes.

To send every YOLO detection into SAM2, run with:

```bash
bash scripts/run_pipeline.sh \
  --source inputs/images/your_rocket_image.jpg \
  --target-class all
```

Each image writes to:

```text
outputs/<image_name>/
├── 01_input/original.jpg
├── 02_enhanced/enhanced.jpg
├── 03_yolo/yolo_boxes.jpg
├── 03_yolo/detections.csv
├── 04_sam2/mask_001.png
├── 04_sam2/combined_mask.png
├── 04_sam2/overlay.png
├── 04_sam2/result.jpg
└── 04_sam2/segmentation.csv
```

## Run Pure SAM2 With One Point

For quick SAM2-only testing without YOLO boxes:

```bash
bash scripts/run_sam2_point.sh \
  --source inputs/images/your_rocket_image.jpg \
  --point center \
  --multimask
```

Use a custom point as `x,y`:

```bash
bash scripts/run_sam2_point.sh \
  --source inputs/images/your_rocket_image.jpg \
  --point 64,220 \
  --multimask
```

Pure SAM2 outputs go to:

```text
outputs/<image_name>_sam2_point/
├── mask_rank1_score_*.png
├── overlay_rank1_score_*.png
├── mask_rank2_score_*.png
├── overlay_rank2_score_*.png
├── mask_rank3_score_*.png
├── overlay_rank3_score_*.png
└── sam2_point.csv
```

The rank files are multiple candidate masks from one SAM2 inference call. They are not training, fine-tuning, or model updates.

## Train Rocket YOLO

Training is optional. It requires `datasets/rocket_detect_v37/` and `models/yolo/yolov8n_base.pt`.

```bash
bash scripts/train_rocket_yolo.sh
```

The script trains on `datasets/rocket_detect_v37/data.yaml` and copies the final checkpoint to:

```text
models/yolo/rocket_body_yolo11_best.pt
```

## Notes

- `runs/` and `outputs/` are generated results and can be deleted when you only want a clean runtime package.
- `detections.csv` stores YOLO boxes and acceptance status.
- `segmentation.csv` stores SAM2 score and mask pixel count.
- This pipeline accepts only `Rocket Body` boxes for SAM2 prompts by default.
- The Rocket Detect dataset has three labels: `Engine Flames`, `Rocket Body`, and `Space`.
