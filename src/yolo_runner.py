from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    accepted: bool
    rejection_reason: str = ""
    sam2_score: float | None = None
    mask_nonzero_pixels: int = 0

    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


YOLO_CSV_FIELDS = [
    "detection_id",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "accepted",
    "rejection_reason",
]


class YoloRunner:
    def __init__(self, weights_path: Path, device: str, target_class_names: set[str] | None = None):
        self.model = YOLO(str(weights_path))
        self.device = device
        self.target_class_names = {name.strip().lower() for name in (target_class_names or {"rocket body"})}

    def detect(
        self,
        image_path: Path,
        image_rgb: np.ndarray,
        conf: float,
        imgsz: int,
        iou: float,
        max_det: int,
        top1: bool,
        min_box_area: float,
        max_box_area_ratio: float,
        merge_accepted: bool,
        merge_expand_x: float,
        merge_expand_y: float,
        min_aspect_ratio: float,
    ) -> list[Detection]:
        height, width = image_rgb.shape[:2]
        names = self.model.names
        accept_all_classes = "all" in self.target_class_names or "*" in self.target_class_names
        target_class_ids = (
            {int(i) for i in names}
            if accept_all_classes
            else {int(i) for i, name in names.items() if str(name).strip().lower() in self.target_class_names}
        )
        if not target_class_ids and len(names) == 1:
            only_id = int(next(iter(names)))
            print(f"WARNING: treating single YOLO class {only_id} ({names[only_id]!r}) as rocket body.")
            target_class_ids = {only_id}
        if not target_class_ids:
            raise ValueError(f"YOLO model has none of the target classes {sorted(self.target_class_names)}: {names}")

        result = self.model.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
            max_det=max_det,
            task="detect",
            verbose=False,
        )[0]
        boxes = list(result.boxes) if result.boxes is not None else []
        detections: list[Detection] = []
        for idx, box in enumerate(boxes, start=1):
            class_id = int(box.cls[0].item())
            class_name = str(names.get(class_id, class_id))
            confidence = float(box.conf[0].item())
            raw_box = tuple(float(v) for v in box.xyxy[0].tolist())
            accepted, reason, clamped = _validate_detection(
                raw_box,
                class_id,
                class_name,
                confidence,
                target_class_ids,
                width,
                height,
                conf,
                min_box_area,
                max_box_area_ratio,
            )
            detections.append(Detection(idx, class_id, class_name, confidence, clamped, accepted, reason))

        accepted = [det for det in detections if det.accepted]
        if top1 and accepted:
            keep = max(accepted, key=lambda det: det.confidence)
            for det in detections:
                if det.accepted and det is not keep:
                    det.accepted = False
                    det.rejection_reason = "top1 disabled lower-confidence accepted box"
        if merge_accepted:
            detections = _merge_accepted_detections(
                detections,
                width,
                height,
                merge_expand_x,
                merge_expand_y,
                min_aspect_ratio,
            )
        return detections


def save_yolo_outputs(image_rgb: np.ndarray, detections: list[Detection], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_image(output_dir / "yolo_boxes.jpg", draw_boxes(image_rgb, detections))
    with (output_dir / "detections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=YOLO_CSV_FIELDS)
        writer.writeheader()
        for det in detections:
            x1, y1, x2, y2 = det.box
            writer.writerow(
                {
                    "detection_id": det.detection_id,
                    "class_id": det.class_id,
                    "class_name": det.class_name,
                    "confidence": f"{det.confidence:.6f}",
                    "x1": f"{x1:.2f}",
                    "y1": f"{y1:.2f}",
                    "x2": f"{x2:.2f}",
                    "y2": f"{y2:.2f}",
                    "accepted": det.accepted,
                    "rejection_reason": det.rejection_reason,
                }
            )


def draw_boxes(image_rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.box]
        color = (0, 210, 0) if det.accepted else (0, 0, 220)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(bgr, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _validate_detection(
    raw_box: tuple[float, float, float, float],
    class_id: int,
    class_name: str,
    confidence: float,
    target_class_ids: set[int],
    width: int,
    height: int,
    conf: float,
    min_box_area: float,
    max_box_area_ratio: float,
) -> tuple[bool, str, tuple[float, float, float, float]]:
    box = _clamp_box(raw_box, width, height)
    x1, y1, x2, y2 = box
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    image_area = float(width * height)
    if class_id not in target_class_ids:
        return False, f"class is not in target classes: {class_name}", box
    if confidence < conf:
        return False, f"confidence below threshold: {confidence:.4f}", box
    if x2 <= x1:
        return False, "x2 must be greater than x1", box
    if y2 <= y1:
        return False, "y2 must be greater than y1", box
    if area < min_box_area:
        return False, f"box area below min_box_area: {area:.2f}", box
    if area / image_area > max_box_area_ratio:
        return False, f"box area ratio above max_box_area_ratio: {area / image_area:.4f}", box
    return True, "", box


def _clamp_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (
        max(0.0, min(float(x1), float(width - 1))),
        max(0.0, min(float(y1), float(height - 1))),
        max(0.0, min(float(x2), float(width))),
        max(0.0, min(float(y2), float(height))),
    )


def _merge_accepted_detections(
    detections: list[Detection],
    width: int,
    height: int,
    expand_x: float,
    expand_y: float,
    min_aspect_ratio: float,
) -> list[Detection]:
    accepted = [det for det in detections if det.accepted]
    if not accepted:
        return detections

    x1 = min(det.box[0] for det in accepted)
    y1 = min(det.box[1] for det in accepted)
    x2 = max(det.box[2] for det in accepted)
    y2 = max(det.box[3] for det in accepted)
    x1, y1, x2, y2 = _expand_box((x1, y1, x2, y2), width, height, expand_x, expand_y)
    x1, y1, x2, y2 = _enforce_min_aspect_ratio((x1, y1, x2, y2), width, height, min_aspect_ratio)

    confidence = max(det.confidence for det in accepted)
    class_id = accepted[0].class_id
    class_name = accepted[0].class_name
    for det in accepted:
        det.accepted = False
        det.rejection_reason = "merged into single Rocket Body prompt box"

    merged = Detection(
        detection_id=len(detections) + 1,
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        box=(x1, y1, x2, y2),
        accepted=True,
    )
    return detections + [merged]


def _expand_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    expand_x: float,
    expand_y: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * max(0.0, expand_x)
    pad_y = (y2 - y1) * max(0.0, expand_y)
    return _clamp_box((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def _enforce_min_aspect_ratio(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    min_aspect_ratio: float,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    if min_aspect_ratio <= 0 or box_h / box_w >= min_aspect_ratio:
        return box

    target_h = box_w * min_aspect_ratio
    extra = target_h - box_h
    y1 -= extra / 2.0
    y2 += extra / 2.0
    if y1 < 0:
        y2 -= y1
        y1 = 0.0
    if y2 > height:
        y1 -= y2 - height
        y2 = float(height)
    y1 = max(0.0, y1)
    return _clamp_box((x1, y1, x2, y2), width, height)


def _write_image(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
