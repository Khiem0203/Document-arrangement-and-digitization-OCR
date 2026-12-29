import cv2
import numpy as np
import os

# Color thresholds in Lab space, balanced against the paper color
CHROMA_LIGHT = 10
CHROMA_STRONG = 25
RED_HUE = ((330, 360), (0, 55))
BLUE_HUE = ((200, 310),)
INK_DELTA_L = 12
BLACK_L_DARK = 35
MIN_PIXELS = 60
MIN_PIXEL_RATIO = 0.0015


def _in_hue(hue, ranges):
    mask = np.zeros(hue.shape, dtype=bool)
    for lo, hi in ranges:
        mask |= (hue >= lo) & (hue < hi)
    return mask


def _level(count, strong_count, min_pixels):
    """Color level: đậm, nhạt, or empty if absent."""
    if count < min_pixels:
        return ""
    return "đậm" if strong_count >= min_pixels else "nhạt"


def analyze_colors(image):
    """Analyze the ink colors of an image."""
    # Balance against the paper color
    img = image.astype(np.float32)
    gray = img.mean(axis=2)
    bright = gray >= np.percentile(gray, 60)
    paper = np.median(img[bright], axis=0)
    img = np.clip(img * (255.0 / np.maximum(paper, 1.0)), 0, 255)

    lab = cv2.cvtColor(img / 255.0, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    # Smooth to remove color fringes from JPEG compression
    a = cv2.medianBlur(np.ascontiguousarray(lab[..., 1]), 3)
    b = cv2.medianBlur(np.ascontiguousarray(lab[..., 2]), 3)
    paper_L = float(np.median(L[bright]))

    chroma = np.hypot(a, b)
    hue = (np.degrees(np.arctan2(b, a)) + 360.0) % 360.0

    colored = chroma >= CHROMA_LIGHT
    strong = chroma >= CHROMA_STRONG
    # Locate ink pixels
    ink = (paper_L - L >= INK_DELTA_L) | colored

    red = ink & colored & _in_hue(hue, RED_HUE)
    blue = ink & colored & _in_hue(hue, BLUE_HUE)
    neutral = ink & ~colored

    min_pixels = max(MIN_PIXELS, int(MIN_PIXEL_RATIO * L.size))
    counts = {"Blue": int(blue.sum()), "Red": int(red.sum()), "Black": int(neutral.sum())}

    levels = {
        "Blue": _level(counts["Blue"], int((blue & strong).sum()), min_pixels),
        "Red": _level(counts["Red"], int((red & strong).sum()), min_pixels),
        "Black": _level(counts["Black"], int((neutral & (L < BLACK_L_DARK)).sum()), min_pixels).replace("nhạt", "mờ"),
    }

    return {
        "Blue": bool(levels["Blue"]),
        "Red": bool(levels["Red"]),
        "Black": bool(levels["Black"]),
        "Levels": levels,
        "Pixels": counts,
    }


def detect_colors_in_image(image_path):
    """Read an image and return the analyze_colors result."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Không tìm thấy file: {image_path}")

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không thể đọc file ảnh: {image_path}")

    return analyze_colors(image)
