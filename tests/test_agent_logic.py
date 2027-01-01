from cxr.agent import agreement_flags

PNEU_BOX = [{"finding": "Pneumonia", "confidence": 0.8, "box_xyxy": [0, 0, 10, 10]}]


def test_tools_agree_no_flags():
    assert agreement_flags(0.95, PNEU_BOX, threshold=0.5) == []
    assert agreement_flags(0.05, [], threshold=0.5) == []


def test_uncertain_probability_flagged():
    flags = agreement_flags(0.5, PNEU_BOX, threshold=0.5)
    assert any("UNCERTAIN" in f for f in flags)


def test_disagreement_flagged_both_ways():
    assert any("no box" in f for f in agreement_flags(0.9, [], threshold=0.5))
    assert any("classifier says normal" in f for f in agreement_flags(0.1, PNEU_BOX, threshold=0.5))
