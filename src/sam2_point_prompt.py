from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CSV_FIELDS = ["rank", "score", "mask_nonzero_pixels", "point_x", "point_y"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAM2 with one positive point and no box prompt.")
    parser.add_argument("--source", required=True, help="Image file or folder of images.")
    parser.add_argument("--config", default="configs/paths.yaml")
    parser.add_argument("--point", default="center", help='Point as "x,y", or "center".')
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--output", default=None, help="Output root. Defaults to config default_output.")
    parser.add_argument("--multimask", action="store_true", help="Save SAM2 rank1/rank2/rank3 candidates.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    config = _load_config(config_path)
    project_root = _resolve_path(config["project_root"], config_path.parent)
    source = _resolve_path(args.source, project_root)
    output_root = _resolve_path(args.output or config["default_output"], project_root)
    sam2_project = _resolve_path(config["sam2_project"], project_root)
    sam2_checkpoint = _resolve_path(config["sam2_checkpoint"], project_root)
    sam2_config_path = _resolve_path(config["sam2_config"], project_root)
    sam2_config_name = _sam2_config_name(sam2_config_path, sam2_project)
    device = _select_device(args.device)

    _require_file(sam2_checkpoint)
    _require_file(sam2_config_path)
    _require_dir(sam2_project)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if str(sam2_project) not in sys.path:
        sys.path.insert(0, str(sam2_project))

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(sam2_config_name, str(sam2_checkpoint), device=device)
    predictor = SAM2ImagePredictor(model)

    for image_path in _iter_images(source):
        image_rgb = np.array(Image.open(image_path).convert("RGB"))
        point = _parse_point(args.point, image_rgb.shape[1], image_rgb.shape[0])
        process_image(image_path, image_rgb, point, predictor, output_root, args.multimask)


def process_image(
    image_path: Path,
    image_rgb: np.ndarray,
    point: np.ndarray,
    predictor,
    output_root: Path,
    multimask: bool,
) -> None:
    output_dir = output_root / f"{image_path.stem}_sam2_point"
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = np.array([1], dtype=np.int32)
    predictor.set_image(image_rgb)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(
            point_coords=point,
            point_labels=labels,
            multimask_output=multimask,
        )

    order = np.argsort(scores)[::-1]
    rows = []
    for rank, idx in enumerate(order, start=1):
        mask = masks[idx].astype(bool)
        score = float(scores[idx])
        rows.append(
            {
                "rank": rank,
                "score": f"{score:.6f}",
                "mask_nonzero_pixels": int(mask.sum()),
                "point_x": f"{point[0, 0]:.2f}",
                "point_y": f"{point[0, 1]:.2f}",
            }
        )
        suffix = f"rank{rank}_score_{score:.3f}" if multimask else "result"
        _write_mask(output_dir / f"mask_{suffix}.png", mask)
        _write_image(output_dir / f"overlay_{suffix}.png", _overlay_point(image_rgb, mask, point))
        if not multimask:
            break

    with (output_dir / "sam2_point.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Output directory: {output_dir.resolve()}")


def _parse_point(value: str, width: int, height: int) -> np.ndarray:
    if value.strip().lower() == "center":
        x = (width - 1) / 2.0
        y = (height - 1) / 2.0
    else:
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 2:
            raise ValueError('point must be "center" or "x,y"')
        x, y = float(parts[0]), float(parts[1])
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError(f"point outside image bounds {width}x{height}: {x},{y}")
    return np.array([[x, y]], dtype=np.float32)


def _overlay_point(image_rgb: np.ndarray, mask: np.ndarray, point: np.ndarray) -> np.ndarray:
    out = image_rgb.copy().astype(np.float32)
    red = np.zeros_like(out)
    red[..., 0] = 255
    out[mask] = out[mask] * 0.55 + red[mask] * 0.45
    out = out.astype(np.uint8)
    bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.circle(bgr, (int(round(point[0, 0])), int(round(point[0, 1]))), 4, (0, 255, 0), -1)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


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


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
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


def _write_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


if __name__ == "__main__":
    main()
