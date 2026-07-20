from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from yolo_runner import Detection, draw_boxes


@dataclass
class RoiPrompt:
    det: Detection
    expanded_box: tuple[int, int, int, int]
    roi_rgb: np.ndarray
    resized_roi: np.ndarray
    prompt_box: np.ndarray
    point_coords: np.ndarray
    point_labels: np.ndarray
    offset_x: int = 0
    offset_y: int = 0


@dataclass
class SegmentationResult:
    masks: dict[int, np.ndarray]
    combined_mask: np.ndarray
    overlay: np.ndarray
    result: np.ndarray


SEGMENTATION_CSV_FIELDS = [
    "detection_id",
    "sam2_score",
    "mask_nonzero_pixels",
    "x1",
    "y1",
    "x2",
    "y2",
    "accepted",
]


class Sam2Runner:
    def __init__(self, sam2_project: Path, checkpoint: Path, config: str, device: str):
        if str(sam2_project) not in sys.path:
            sys.path.insert(0, str(sam2_project))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        model = build_sam2(config, str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(model)

    def segment(self, image_rgb: np.ndarray, detections: list[Detection], expand_ratio: float) -> SegmentationResult:
        height, width = image_rgb.shape[:2]
        accepted = [det for det in detections if det.accepted]
        combined = np.zeros((height, width), dtype=bool)
        masks_by_id: dict[int, np.ndarray] = {}
        if not accepted:
            overlay = overlay_mask(image_rgb, combined)
            return SegmentationResult(masks_by_id, combined, overlay, draw_boxes(overlay, detections))

        prompts = [_prepare_roi_prompt(image_rgb, det, expand_ratio) for det in accepted]
        canvas = _build_roi_canvas(prompts)
        self.predictor.set_image(canvas)

        for prompt in prompts:
            det = prompt.det
            resized_h, resized_w = prompt.resized_roi.shape[:2]
            roi_h, roi_w = prompt.roi_rgb.shape[:2]
            ex1, ey1, ex2, ey2 = prompt.expanded_box
            with torch.inference_mode():
                sam_masks, scores, _ = self.predictor.predict(
                    box=prompt.prompt_box,
                    point_coords=prompt.point_coords,
                    point_labels=prompt.point_labels,
                    multimask_output=True,
                )
            best = int(np.argsort(scores)[::-1][0])
            det.sam2_score = float(scores[best])
            canvas_mask = sam_masks[best].astype(bool)
            resized_mask = canvas_mask[
                prompt.offset_y : prompt.offset_y + resized_h,
                prompt.offset_x : prompt.offset_x + resized_w,
            ]
            roi_mask = cv2.resize(resized_mask.astype(np.uint8), (roi_w, roi_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            full_mask = np.zeros((height, width), dtype=bool)
            full_mask[ey1:ey2, ex1:ex2] = roi_mask
            det.mask_nonzero_pixels = int(full_mask.sum())
            masks_by_id[det.detection_id] = full_mask
            combined |= full_mask

        overlay = overlay_mask(image_rgb, combined)
        return SegmentationResult(masks_by_id, combined, overlay, draw_boxes(overlay, detections))


def save_sam2_outputs(result: SegmentationResult, detections: list[Detection], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for detection_id, mask in sorted(result.masks.items()):
        _write_mask(output_dir / f"mask_{detection_id:03d}.png", mask)
    _write_mask(output_dir / "combined_mask.png", result.combined_mask)
    _write_image(output_dir / "overlay.png", result.overlay)
    _write_image(output_dir / "result.jpg", result.result)
    with (output_dir / "segmentation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SEGMENTATION_CSV_FIELDS)
        writer.writeheader()
        for det in detections:
            x1, y1, x2, y2 = det.box
            writer.writerow(
                {
                    "detection_id": det.detection_id,
                    "sam2_score": f"{det.sam2_score:.6f}" if det.sam2_score is not None else "",
                    "mask_nonzero_pixels": det.mask_nonzero_pixels,
                    "x1": f"{x1:.2f}",
                    "y1": f"{y1:.2f}",
                    "x2": f"{x2:.2f}",
                    "y2": f"{y2:.2f}",
                    "accepted": det.accepted,
                }
            )


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image_rgb.copy().astype(np.float32)
    red = np.zeros_like(out)
    red[..., 0] = 255
    out[mask] = out[mask] * (1.0 - alpha) + red[mask] * alpha
    return out.astype(np.uint8)


def _prepare_roi_prompt(image_rgb: np.ndarray, det: Detection, expand_ratio: float) -> RoiPrompt:
    height, width = image_rgb.shape[:2]
    expanded = _expand_box(det.box, width, height, expand_ratio)
    ex1, ey1, ex2, ey2 = expanded
    roi_rgb = image_rgb[ey1:ey2, ex1:ex2]
    resized_roi, scale_x, scale_y = _resize_roi_if_needed(roi_rgb)
    resized_h, resized_w = resized_roi.shape[:2]
    prompt_box = _original_box_to_resized_roi_box(det.box, expanded, scale_x, scale_y, resized_w, resized_h)
    center = np.array([[(prompt_box[0] + prompt_box[2]) / 2.0, (prompt_box[1] + prompt_box[3]) / 2.0]], dtype=np.float32)
    return RoiPrompt(det, expanded, roi_rgb, resized_roi, prompt_box, center, np.array([1], dtype=np.int32))


def _build_roi_canvas(prompts: list[RoiPrompt]) -> np.ndarray:
    max_width = max(prompt.resized_roi.shape[1] for prompt in prompts)
    total_height = sum(prompt.resized_roi.shape[0] for prompt in prompts)
    canvas = np.zeros((total_height, max_width, 3), dtype=np.uint8)
    y_offset = 0
    for prompt in prompts:
        h, w = prompt.resized_roi.shape[:2]
        prompt.offset_y = y_offset
        canvas[y_offset : y_offset + h, 0:w] = prompt.resized_roi
        prompt.prompt_box = prompt.prompt_box.copy()
        prompt.prompt_box[1::2] += y_offset
        prompt.point_coords = prompt.point_coords.copy()
        prompt.point_coords[:, 1] += y_offset
        y_offset += h
    return canvas


def _expand_box(box: tuple[float, float, float, float], width: int, height: int, expand_ratio: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * expand_ratio
    pad_y = (y2 - y1) * expand_ratio
    expanded = (
        int(np.floor(max(0.0, x1 - pad_x))),
        int(np.floor(max(0.0, y1 - pad_y))),
        int(np.ceil(min(float(width), x2 + pad_x))),
        int(np.ceil(min(float(height), y2 + pad_y))),
    )
    ex1, ey1, ex2, ey2 = expanded
    if ex2 <= ex1 or ey2 <= ey1:
        raise ValueError(f"expanded ROI is invalid: {expanded}")
    return expanded


def _resize_roi_if_needed(roi_rgb: np.ndarray, target_long_side: int = 1024) -> tuple[np.ndarray, float, float]:
    roi_h, roi_w = roi_rgb.shape[:2]
    long_side = max(roi_w, roi_h)
    if long_side >= target_long_side:
        return roi_rgb, 1.0, 1.0
    scale = target_long_side / float(long_side)
    resized_w = int(round(roi_w * scale))
    resized_h = int(round(roi_h * scale))
    resized = cv2.resize(roi_rgb, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)
    return resized, resized_w / float(roi_w), resized_h / float(roi_h)


def _original_box_to_resized_roi_box(
    box: tuple[float, float, float, float],
    roi_box: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    resized_width: int,
    resized_height: int,
) -> np.ndarray:
    x1, y1, x2, y2 = box
    rx1, ry1, _, _ = roi_box
    mapped = np.array(
        [
            (x1 - rx1) * scale_x,
            (y1 - ry1) * scale_y,
            (x2 - rx1) * scale_x,
            (y2 - ry1) * scale_y,
        ],
        dtype=np.float32,
    )
    mapped[0::2] = np.clip(mapped[0::2], 0, resized_width - 1)
    mapped[1::2] = np.clip(mapped[1::2], 0, resized_height - 1)
    return mapped


def _write_image(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def _write_mask(path: Path, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)
