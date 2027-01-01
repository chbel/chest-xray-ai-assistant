import pytest

from cxr.splits import check_no_patient_leak, group_split, patient_id


@pytest.mark.parametrize(
    "path,expected",
    [
        ("data/train/PNEUMONIA/person12_bacteria_45.jpeg", "person12"),
        ("x/person12_virus_7_jpeg.rf.a1b2c3.jpg", "person12"),
        ("NORMAL/IM-0115-0001.jpeg", "im-0115"),
        ("NORMAL/NORMAL2-IM-0007-0001_jpeg.rf.ff.jpg", "normal2-im-0007"),
        ("images/00013118_008_png.rf.ab12.jpg", "00013118"),
        ("other/random_name.png", "random_name"),
    ],
)
def test_patient_id(path, expected):
    assert patient_id(path) == expected


def _fake_items():
    items = []
    for p in range(40):  # 40 pneumonia patients, 3 images each
        items += [(f"person{p}_bacteria_{i}.jpeg", 1) for i in range(3)]
    for p in range(30):  # 30 normal patients, 2 images each
        items += [(f"IM-{1000 + p:04d}-{i:04d}.jpeg", 0) for i in range(2)]
    return items


def test_group_split_has_no_leak_and_keeps_everything():
    items = _fake_items()
    train, val, test = group_split(items, 0.15, 0.15, seed=1)
    assert check_no_patient_leak(train, val, test)
    assert sorted(train + val + test) == sorted(items)
    assert all(len(s) > 0 for s in (train, val, test))
    for split in (train, val, test):  # both classes present in every split
        assert {y for _, y in split} == {0, 1}


def test_group_split_is_deterministic():
    items = _fake_items()
    assert group_split(items, 0.15, 0.15, seed=7) == group_split(items, 0.15, 0.15, seed=7)


def test_leak_detector_finds_leak():
    assert not check_no_patient_leak([("person1_a.jpeg", 1)], [("person1_b.jpeg", 1)])


def test_invalid_fractions():
    with pytest.raises(ValueError):
        group_split(_fake_items(), 0.6, 0.5)
