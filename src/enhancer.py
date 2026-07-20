from __future__ import annotations

import cv2
import numpy as np


def enhance_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """Enhance an RGB image before YOLO detection and SAM2 segmentation."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    enhanced_bgr = _enhance_bgr(bgr)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)


def _enhance_bgr(src: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    l_float = l_channel.astype(np.float32) / 255.0
    shadow_mask = 1.0 - l_float
    shadow_lift = l_float + 0.45 * shadow_mask * (1.0 - np.exp(-3.0 * l_float))
    l_channel = np.clip(shadow_lift * 255, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(6, 6))
    l_channel = clahe.apply(l_channel)

    result = cv2.cvtColor(cv2.merge([l_channel, a_channel, b_channel]), cv2.COLOR_LAB2BGR)

    lut = np.array(
        [np.clip((i / 255.0) ** 0.70 * 255, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    result = cv2.LUT(result, lut)

    result = cv2.fastNlMeansDenoisingColored(result, None, 5, 5, 7, 21)
    blurred = cv2.GaussianBlur(result, (0, 0), 1.5)
    return cv2.addWeighted(result, 1.55, blurred, -0.55, 0)
