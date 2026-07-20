from __future__ import annotations

from pathlib import Path

from PIL import Image


DATASET = Path("datasets/rocket_body_manual_v1")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    total_errors = 0
    for split in ("train", "valid", "test"):
        image_dir = DATASET / split / "images"
        label_dir = DATASET / split / "labels"
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        labels = sorted(label_dir.glob("*.txt"))
        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}
        missing_labels = sorted(image_stems - label_stems)
        extra_labels = sorted(label_stems - image_stems)
        errors = 0
        boxes = 0
        for label_path in labels:
            image_path = next((p for p in images if p.stem == label_path.stem), None)
            if image_path is None:
                continue
            width, height = Image.open(image_path).size
            with label_path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        print(f"ERROR {label_path}:{line_no}: expected 5 YOLO fields")
                        errors += 1
                        continue
                    cls, x, y, w, h = parts
                    try:
                        cls_id = int(cls)
                        values = [float(x), float(y), float(w), float(h)]
                    except ValueError:
                        print(f"ERROR {label_path}:{line_no}: non-numeric YOLO field")
                        errors += 1
                        continue
                    if cls_id != 0:
                        print(f"ERROR {label_path}:{line_no}: class id must be 0, got {cls_id}")
                        errors += 1
                    if not all(0.0 <= value <= 1.0 for value in values):
                        print(f"ERROR {label_path}:{line_no}: normalized values must be within 0..1")
                        errors += 1
                    if values[2] <= 0 or values[3] <= 0:
                        print(f"ERROR {label_path}:{line_no}: width and height must be positive")
                        errors += 1
                    boxes += 1
        print(
            f"{split}: images={len(images)} labels={len(labels)} boxes={boxes} "
            f"missing_labels={len(missing_labels)} extra_labels={len(extra_labels)} errors={errors}"
        )
        if missing_labels[:5]:
            print("  first missing labels:", ", ".join(missing_labels[:5]))
        if extra_labels[:5]:
            print("  first extra labels:", ", ".join(extra_labels[:5]))
        total_errors += errors
    raise SystemExit(1 if total_errors else 0)


if __name__ == "__main__":
    main()
