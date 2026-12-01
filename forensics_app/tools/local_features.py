"""Shared ORB/SIFT keypoint detection and description."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from skimage.feature import ORB, SIFT

MIN_IMAGE_SIZE = {"ORB": 32, "SIFT": 12}
DESCRIPTOR_LAYOUT = {"ORB": (256, np.bool_), "SIFT": (128, np.uint8)}


def detect_and_describe(
    image: Image.Image,
    method: str = "ORB",
    *,
    n_keypoints: int = 500,
    fast_threshold: float = 0.08,
    n_octaves: int = 8,
    n_scales: int = 3,
    sigma_min: float = 1.6,
    upsampling: int = 2,
    c_dog: float | None = None,
    c_edge: float = 10.0,
    max_keypoints: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect keypoints and compute descriptors with ORB or SIFT."""
    method_upper = method.upper() if isinstance(method, str) else ""
    if method_upper not in ("ORB", "SIFT"):
        raise ValueError("Choose ORB or SIFT.")

    if method_upper == "ORB":
        if type(n_keypoints) is not int or n_keypoints < 1:
            raise ValueError("ORB keypoint count must be a positive integer.")
        if not math.isfinite(fast_threshold) or not 0 <= fast_threshold <= 1:
            raise ValueError("FAST threshold must be between 0 and 1.")
        extractor = ORB(n_keypoints=n_keypoints, fast_threshold=fast_threshold)
    else:
        if type(n_octaves) is not int or n_octaves < 1:
            raise ValueError("SIFT octave count must be a positive integer.")
        if type(n_scales) is not int or n_scales < 1:
            raise ValueError("SIFT scale count must be a positive integer.")
        if not math.isfinite(sigma_min) or sigma_min < 1.0:
            raise ValueError("SIFT sigma_min must be finite and at least 1.0.")
        sift_kwargs: dict[str, float | int] = {
            "upsampling": upsampling,
            "n_octaves": n_octaves,
            "n_scales": n_scales,
            "sigma_min": sigma_min,
            "c_edge": c_edge,
        }
        if c_dog is not None:
            sift_kwargs["c_dog"] = c_dog
        extractor = SIFT(**sift_kwargs)

    minimum_size = MIN_IMAGE_SIZE[method_upper]
    if min(image.size) < minimum_size:
        raise ValueError(
            f"{method_upper} needs an image at least "
            f"{minimum_size} by {minimum_size} pixels for this tool."
        )

    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    try:
        extractor.detect_and_extract(gray)
    except RuntimeError as error:
        if not str(error).startswith(f"{method_upper} found no features."):
            raise
        width, dtype = DESCRIPTOR_LAYOUT[method_upper]
        return np.empty((0, 2), dtype=np.float64), np.empty((0, width), dtype=dtype)
    keypoints = extractor.keypoints.copy()
    descriptors = extractor.descriptors.copy()
    if max_keypoints is not None and 0 < max_keypoints < len(keypoints):
        keypoints = keypoints[:max_keypoints]
        descriptors = descriptors[:max_keypoints]
    return keypoints, descriptors
