import numpy as np

from cxr.boxes import crop_labels, read_labels


def test_box_is_remapped_to_the_crop():
    # 200x200 image, box spanning (60..100, 80..120); crop is y 50..150, x 50..150
    labels = np.array([[3, 0.4, 0.5, 0.2, 0.2]])
    out = crop_labels(labels, (200, 200), (50, 150, 50, 150))
    np.testing.assert_allclose(out, [[3, 0.3, 0.5, 0.4, 0.4]])


def test_box_outside_is_dropped_and_partial_box_is_clipped():
    labels = np.array([[0, 0.05, 0.05, 0.1, 0.1], [1, 0.25, 0.5, 0.2, 0.2]])
    out = crop_labels(labels, (100, 100), (0, 100, 20, 100))
    assert len(out) == 1 and out[0, 0] == 1
    np.testing.assert_allclose(out[0, 1] - out[0, 3] / 2, 0, atol=1e-9)


def test_read_labels_handles_missing_file(tmp_path):
    assert read_labels(str(tmp_path / "none.txt")).shape == (0, 5)
