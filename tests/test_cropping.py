import numpy as np
import pytest

from cxr.cropping import BACKGROUND, clean_mask, mask_box, pad_square, roi_crop


def _two_lungs():
    mask = np.zeros((200, 200), dtype=bool)
    mask[40:160, 30:80] = True
    mask[40:160, 120:170] = True
    return mask


def test_nothing_outside_the_mask_reaches_the_model():
    rng = np.random.default_rng(0)
    mask = _two_lungs()
    a = rng.integers(0, 255, mask.shape, dtype=np.uint8)
    b = np.where(mask, a, 255 - a).astype(np.uint8)  # same lungs, different surroundings
    ca, ma, ok = roi_crop(a, mask, use_clahe=False)
    cb, _, _ = roi_crop(b, mask, use_clahe=False)
    assert ok and np.array_equal(ca, cb)
    assert (ca[~ma] == BACKGROUND).all()


def test_crop_is_square_and_keeps_every_lung_pixel():
    mask = _two_lungs()
    crop, m, _ = roi_crop(np.full(mask.shape, 200, np.uint8), mask)
    assert crop.shape[0] == crop.shape[1] and crop.shape == m.shape
    assert m.sum() == mask.sum()


def test_margin_is_clipped_to_the_image():
    mask = np.zeros((50, 50), dtype=bool)
    mask[0:40, 0:40] = True
    assert mask_box(mask, 0.5) == (0, 50, 0, 50)


@pytest.mark.parametrize("mask", [None, np.zeros((10, 10), dtype=bool)])
def test_failed_segmentation_keeps_the_full_image(mask):
    gray = np.arange(100, dtype=np.uint8).reshape(10, 10)
    crop, m, ok = roi_crop(gray, mask, use_clahe=False)
    assert not ok and m.all() and np.array_equal(crop, gray)


def test_clean_mask_fills_holes_and_drops_fragments():
    mask = _two_lungs()
    mask[90:110, 45:65] = False  # hole left by a dense opacity
    mask[2:6, 2:6] = True  # stray fragment
    out = clean_mask(mask)
    assert out[90:110, 45:65].all()
    assert not out[2:6, 2:6].any()
    assert not out[100, 100]  # the two lungs are not merged


def test_pad_square_centres_the_content():
    out = pad_square(np.ones((2, 4), np.uint8), 7)
    assert out.shape == (4, 4) and (out[1:3] == 1).all() and (out[[0, 3]] == 7).all()
