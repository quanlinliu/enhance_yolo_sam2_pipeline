from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from enhancer import enhance_rgb
from sam2_runner import Sam2Runner, save_sam2_outputs
from yolo_runner import YoloRunner, save_yolo_outputs


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enhance images, detect rocket boxes with YOLO, then segment with SAM2.")
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", default="configs/paths.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--top1", action="store_true")
    parser.add_argument("--max-det", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--expand-ratio", type=float, default=0.10)
    parser.add_argument("--min-box-area", type=float, default=16.0)
    parser.add_argument("--max-box-area-ratio", type=float, default=0.80)
    parser.add_argument("--merge-box", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--merge-expand-x", type=float, default=0.12)
    parser.add_argument("--merge-expand-y", type=float, default=0.18)
    parser.add_argument("--merge-min-aspect-ratio", type=float, default=3.0)
    parser.add_argument(
        "--target-class",
        action="append",
        default=None,
        help='YOLO class allowed into SAM2. Repeat for multiple classes, or use "all". Default: config target_classes or Rocket Body.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = _load_config(config_path)
    project_root = _resolve_path(config["project_root"], config_path.parent)
    source = _resolve_path(args.source, project_root)
    output_root = _resolve_path(config["default_output"], project_root)
    yolo_weights = _resolve_path(config["yolo_weights"], project_root)
    sam2_project = _resolve_path(config["sam2_project"], project_root)
    sam2_checkpoint = _resolve_path(config["sam2_checkpoint"], project_root)
    sam2_config_path = _resolve_path(config["sam2_config"], project_root)
    sam2_config_name = _sam2_config_name(sam2_config_path, sam2_project)
    device = _select_device(args.device)

    if not source.exists():
        raise FileNotFoundError(source)
    _require_file(yolo_weights)
    _require_file(sam2_checkpoint)
    _require_file(sam2_config_path)
    _require_dir(sam2_project)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    target_classes = args.target_class or config.get("target_classes") or ["Rocket Body"]
    yolo = YoloRunner(yolo_weights, device, set(target_classes))
    sam2 = Sam2Runner(
        sam2_project,
        sam2_checkpoint,
        sam2_config_name,
        device,
    )

    for image_path in _iter_images(source):
        process_image(image_path, output_root, yolo, sam2, args)


def process_image(image_path: Path, output_root: Path, yolo: YoloRunner, sam2: Sam2Runner, args: argparse.Namespace) -> None:
    print("[1/6] Loading input")
    image_rgb = np.array(Image.open(image_path).convert("RGB"))
    image_name = image_path.stem
    output_dir = output_root / image_name
    input_dir = output_dir / "01_input"
    enhanced_dir = output_dir / "02_enhanced"
    yolo_dir = output_dir / "03_yolo"
    sam2_dir = output_dir / "04_sam2"
    input_dir.mkdir(parents=True, exist_ok=True)
    enhanced_dir.mkdir(parents=True, exist_ok=True)
    _write_image(input_dir / "original.jpg", image_rgb)

    print("[2/6] Enhancing image")
    enhanced_rgb = enhance_rgb(image_rgb)
    enhanced_path = enhanced_dir / "enhanced.jpg"
    _write_image(enhanced_path, enhanced_rgb)

    print("[3/6] Running YOLO on enhanced image")
    detections = yolo.detect(
        enhanced_path,
        enhanced_rgb,
        conf=args.conf,
        imgsz=args.imgsz,
        iou=args.iou,
        max_det=args.max_det,
        top1=args.top1,
        min_box_area=args.min_box_area,
        max_box_area_ratio=args.max_box_area_ratio,
        merge_accepted=args.merge_box,
        merge_expand_x=args.merge_expand_x,
        merge_expand_y=args.merge_expand_y,
        min_aspect_ratio=args.merge_min_aspect_ratio,
    )

    print("[4/6] Saving YOLO results")
    save_yolo_outputs(enhanced_rgb, detections, yolo_dir)

    print("[5/6] Running SAM2 on enhanced image")
    segmentation = sam2.segment(enhanced_rgb, detections, args.expand_ratio)

    print("[6/6] Saving SAM2 results")
    save_sam2_outputs(segmentation, detections, sam2_dir)

    print("YOLO detections:")
    for det in detections:
        x1, y1, x2, y2 = det.box
        print(
            f"  id={det.detection_id} accepted={det.accepted} conf={det.confidence:.4f} "
            f"box=[{x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f}]"
        )
    print("SAM2 masks:")
    for det in detections:
        if det.accepted:
            score = "" if det.sam2_score is None else f"{det.sam2_score:.4f}"
            print(f"  id={det.detection_id} score={score} nonzero={det.mask_nonzero_pixels}")
    print(f"Output directory: {output_dir}")


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _select_device(requested: str) -> str:
    requested = (requested or "auto").lower()
    if requested != "auto":
        return requested
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _sam2_config_name(config_path: Path, sam2_project: Path) -> str:
    sam2_package_dir = sam2_project / "sam2"
    try:
        relative = config_path.resolve().relative_to(sam2_package_dir.resolve())
    except ValueError as exc:
        raise ValueError(f"sam2_config must be inside {sam2_package_dir}: {config_path}") from exc
    return relative.as_posix()


def _iter_images(source: Path) -> list[Path]:
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"source is not a supported image: {source}")
        return [source]
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"no supported images found under: {source}")
        return images
    raise FileNotFoundError(source)


def _require_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(path)


def _require_dir(path: Path) -> None:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(path)


def _write_image(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
