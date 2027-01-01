"""Gradio web demo."""

from __future__ import annotations

DISCLAIMER = "⚠️ **Research and education only — NOT for clinical use.** Always consult a qualified radiologist."


def build_demo(agent, reporter):
    import gradio as gr

    def analyze(img):
        if img is None:
            return None, None, None, "Upload a chest X-ray first.", None
        r = agent.invoke({"image": img})
        text = r["report"]
        if r.get("flags"):
            text += "\n\n**Agent flags:** " + "; ".join(r["flags"])
        return r.get("probs"), r.get("cam_image"), r.get("det_image"), text, r

    def ask(question, history, state):
        history = history or []
        if not state or not state.get("seg_ok"):
            reply = "Analyze a frontal chest X-ray first."
        else:
            reply = reporter.answer(state["image"], state["report"], question)
        return history + [{"role": "user", "content": question}, {"role": "assistant", "content": reply}], ""

    with gr.Blocks(title="Chest X-ray AI Assistant") as demo:
        gr.Markdown("# 🫁 Chest X-ray AI Assistant\n" + DISCLAIMER)
        state = gr.State()
        with gr.Row():
            inp = gr.Image(type="pil", label="Chest X-ray", image_mode="RGB")
            probs = gr.Label(label="Classifier (calibrated)", num_top_classes=2)
        btn = gr.Button("Analyze", variant="primary")
        with gr.Row():
            cam = gr.Image(label="Grad-CAM on the lung crop")
            det = gr.Image(label="YOLO detections")
        report = gr.Markdown()
        gr.Markdown("### Ask about this image")
        try:
            chat = gr.Chatbot(type="messages", height=300)  # Gradio 4/5
        except TypeError:
            chat = gr.Chatbot(height=300)  # Gradio 6+: messages format by default
        q = gr.Textbox(placeholder="e.g. Is the heart enlarged? Where is the opacity?")
        btn.click(analyze, inp, [probs, cam, det, report, state])
        q.submit(ask, [q, chat, state], [chat, q])
    return demo
