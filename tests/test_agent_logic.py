from cxr.agent import agreement_flags

BOX = [{"finding": "Pneumonia", "confidence": 0.8, "box_xyxy": [0, 0, 10, 10]}]


def test_no_flag_when_tools_agree():
    assert agreement_flags(0.95, BOX, 0.5, ["Pneumonia"]) == []
    assert agreement_flags(0.05, [], 0.5, ["Pneumonia"]) == []


def test_uncertain_probability_is_flagged():
    assert any("uncertain" in f for f in agreement_flags(0.5, BOX, 0.5))


def test_disagreement_is_flagged_both_ways():
    assert any("no pneumonia box" in f for f in agreement_flags(0.9, [], 0.5, ["Pneumonia"]))
    assert any("classifier says normal" in f for f in agreement_flags(0.1, BOX, 0.5, ["Pneumonia"]))


def test_unreliable_detector_class_never_raises_a_disagreement():
    assert agreement_flags(0.9, [], 0.5, ["Cardiomegaly"]) == []
