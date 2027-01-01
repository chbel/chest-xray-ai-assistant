"""LangGraph agent: route the image through the tools, check agreement, then write the report.

    classify --(lungs found?)--> detect -> gradcam -> check -> report -> END
             \\--(no lungs)----> reject -> END
"""

from __future__ import annotations

import json
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    image: Any
    probs: dict
    seg_ok: bool
    crop: Any
    boxes: list
    det_image: Any
    cam_image: Any
    flags: list
    report: str


def agreement_flags(p_pneumonia: float, boxes: list, threshold: float) -> list[str]:
    flags = []
    if 0.35 <= p_pneumonia <= 0.65:
        flags.append("Classifier is UNCERTAIN (calibrated probability near 0.5).")
    has_pneu_box = any("pneu" in b["finding"].lower() for b in boxes)
    if p_pneumonia >= threshold and not boxes:
        flags.append("Classifier suggests pneumonia but the detector found no box.")
    if p_pneumonia < threshold and has_pneu_box:
        flags.append("Detector found a pneumonia box but the classifier says normal.")
    return flags


def build_agent(pipeline, reporter, max_new_tokens: int = 700):
    from langgraph.graph import END, StateGraph

    def classify(s):
        probs, ok, crop = pipeline.classify(s["image"])
        return {"probs": probs, "seg_ok": ok, "crop": crop}

    def route(s):
        return "detect" if s["seg_ok"] else "reject"

    def reject(s):
        msg = "Lungs could not be found: the image may not be a frontal chest X-ray."
        return {"flags": [msg], "boxes": [], "det_image": None, "cam_image": None,
                "report": f"**Analysis stopped.** {msg} Please upload a frontal (PA/AP) chest X-ray."}

    def detect(s):
        boxes, det_img = pipeline.detect(s["image"])
        return {"boxes": boxes, "det_image": det_img}

    def gradcam(s):
        return {"cam_image": pipeline.gradcam(s["crop"])}

    def check(s):
        return {"flags": agreement_flags(s["probs"]["Pneumonia"], s["boxes"], pipeline.threshold)}

    def report(s):
        summary = (
            f"Classifier: calibrated P(pneumonia)={s['probs']['Pneumonia']:.2f} "
            f"(decision threshold {pipeline.threshold:.2f}).\n"
            f"Detector boxes: {json.dumps(s['boxes']) if s['boxes'] else 'none'}.\n"
            f"Agent checks: {'; '.join(s['flags']) if s['flags'] else 'tools agree'}."
        )
        return {"report": reporter.report(s["image"], summary, max_new_tokens)}

    g = StateGraph(AgentState)
    for name, fn in [("classify", classify), ("reject", reject), ("detect", detect),
                     ("gradcam", gradcam), ("check", check), ("report", report)]:
        g.add_node(name, fn)
    g.set_entry_point("classify")
    g.add_conditional_edges("classify", route, {"detect": "detect", "reject": "reject"})
    g.add_edge("reject", END)
    g.add_edge("detect", "gradcam")
    g.add_edge("gradcam", "check")
    g.add_edge("check", "report")
    g.add_edge("report", END)
    return g.compile()
