"""Regression tests for lossy encoding efficiency.

Lossy encoding must use the XYB color space (uses_original_profile = false).
Encoding in the original color space produced files several times larger,
with quality that got worse as distance decreased.
"""

import numpy as np
import pytest

import pylibjxl


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / mse))


@pytest.fixture(scope="module", params=["rgb", "gray"])
def lossy_case(request, sample_image):
    """Return (image, max lossy/lossless size ratio at distance 1.0).

    Measured on images/test.jpg: rgb 0.18 with XYB vs 0.47 without,
    gray 0.38 with XYB vs 0.93 without.
    """
    if request.param == "gray":
        gray = np.ascontiguousarray(sample_image.mean(axis=2).round().astype(np.uint8))
        return gray, 0.6
    return sample_image, 0.3


def test_lossy_quality_improves_as_distance_decreases(lossy_case):
    img, _ = lossy_case
    psnr = {
        d: _psnr(pylibjxl.decode(pylibjxl.encode(img, distance=d)), img)
        for d in (0.5, 1.0, 2.0)
    }
    assert psnr[0.5] > psnr[1.0] > psnr[2.0], psnr


def test_lossy_much_smaller_than_lossless(lossy_case):
    img, max_ratio = lossy_case
    lossless_size = len(pylibjxl.encode(img, lossless=True, effort=3))
    lossy_size = len(pylibjxl.encode(img, distance=1.0))
    assert lossy_size < max_ratio * lossless_size, (lossy_size, lossless_size)


def test_distance_zero_is_mathematically_lossless(sample_image):
    """distance=0.0 without explicit lossless=True must produce bit-exact lossless output."""
    crop = np.ascontiguousarray(sample_image[:128, :128])
    data = pylibjxl.encode(crop, distance=0.0, effort=3)
    decoded = pylibjxl.decode(data)
    np.testing.assert_array_equal(decoded, crop)
