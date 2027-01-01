"""MedGemma (medical vision-language model) for draft reports and Q&A."""

from __future__ import annotations

GUIDELINES = """Write a concise structured chest X-ray report with these sections:
1. TECHNIQUE: projection if visible (PA/AP), image quality.
2. FINDINGS: lungs (opacities, consolidation, nodules/masses, effusion, pneumothorax), heart size
   (cardiothoracic ratio above 0.5 on a PA view suggests cardiomegaly), mediastinum, bones, devices.
3. AI TOOL RESULTS: restate the classifier probability and detector boxes; say clearly when they disagree.
4. IMPRESSION: 1-3 short points, most important first, cautious wording ("suggests", "possible").
5. LIMITATIONS: AI-generated draft that must be reviewed by a qualified radiologist.
Never invent patient history. If the image is not a chest X-ray, say so and stop."""

SYSTEM_PROMPT = "You are an expert radiology assistant producing draft reports for research only. " + GUIDELINES


class MedGemmaReporter:
    def __init__(self, model_ids, hf_token: str | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        from transformers.utils import logging as transformers_logging

        if hf_token:
            from huggingface_hub import login

            login(token=hf_token)
        transformers_logging.disable_progress_bar()
        # Gemma 3 activations overflow in float16 and the model then returns empty text: use bfloat16.
        self.dtype = torch.bfloat16
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = self.processor = None
        self.model_id = None
        for mid in model_ids:
            try:
                self.processor = AutoProcessor.from_pretrained(mid)
                self.model = AutoModelForImageTextToText.from_pretrained(
                    mid, quantization_config=bnb, device_map="auto", dtype=self.dtype
                )
                self.model_id = mid
                print(f"Loaded {mid}")
                break
            except Exception as e:  # noqa: BLE001 - try the next model id
                print(f"Could not load {mid}: {str(e)[:200]}")
        if self.model is None:
            raise RuntimeError("Accept the MedGemma licence on Hugging Face and check your HF_TOKEN.")

    def _generate(self, messages, max_new_tokens: int) -> str:
        import torch

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device, dtype=self.dtype)
        n = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.decode(out[0][n:], skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError(f"{self.model_id} returned an empty answer")
        return text

    def _messages(self, image, text):
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": text}]},
        ]

    def report(self, image, tool_summary: str, max_new_tokens: int = 700) -> str:
        return self._generate(self._messages(image, f"AI tool results:\n{tool_summary}\n\nWrite the report."), max_new_tokens)

    def answer(self, image, report: str, question: str, max_new_tokens: int = 400) -> str:
        text = f"Draft report:\n{report}\n\nQuestion: {question}\nAnswer briefly and cautiously."
        return self._generate(self._messages(image, text), max_new_tokens)
