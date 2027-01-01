import numpy as np

from cxr.cropping import mask_to_crop


def test_crop_keeps_only_mask_region():
    gray = np.full((100, 100), 200, dtype=np.uint8)
    mask = np.zeros_like(gray, dtype=bool)
    mask[20:60, 30:80] = True
    crop, box = mask_to_crop(gray, mask, margin=0.0)
    assert box == (20, 60, 30, 80)
    assert crop.shape == (40, 50)
    assert (crop == 200).all()


def test_pixels_outside_mask_are_black():
    gray = np.full((100, 100), 255, dtype=np.uint8)
    mask = np.zeros_like(gray, dtype=bool)
    mask[10:30, 10:30] = True
    mask[70:90, 70:90] = True  # two lungs -> bounding box contains a non-lung gap
    crop, box = mask_to_crop(gray, mask, margin=0.0)
    assert box == (10, 90, 10, 90)
    assert crop[30:50, 30:50].max() == 0  # gap between "lungs" blacked out
    assert crop[0, 0] == 255


def test_margin_is_clipped_to_image():
    gray = np.ones((50, 50), dtype=np.uint8)
    mask = np.zeros_like(gray, dtype=bool)
    mask[0:40, 0:40] = True
    _, box = mask_to_crop(gray, mask, margin=0.2)
    y0, y1, x0, x1 = box
    assert y0 == 0 and x0 == 0 and y1 <= 50 and x1 <= 50


def test_failed_segmentation_returns_full_image():
    gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    tiny = np.zeros_like(gray, dtype=bool)
    tiny[0, 0] = True
    crop, box = mask_to_crop(gray, tiny)
    assert box is None and np.array_equal(crop, gray)
    crop, box = mask_to_crop(gray, None)
    assert box is None
