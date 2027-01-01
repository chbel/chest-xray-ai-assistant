# Model Card — Chest X-ray AI Assistant

## Model details
- **Classifier:** TorchXRayVision DenseNet-121 (`densenet121-res224-all`), new 2-class head (Normal / Pneumonia),
  fine-tuned in two phases. Input: lung + heart crop from a PSPNet segmentation, CLAHE, 224×224 grayscale.
  Probabilities calibrated with temperature scaling; decision threshold chosen on validation (Youden's J).
- **Detector:** Ultralytics YOLO11-s fine-tuned on NIH ChestX-ray14 bounding boxes (8 findings).
- **Report model:** MedGemma 1.5 4B (instruction-tuned), 4-bit, prompted with the tool outputs and reporting guidelines.
- **Orchestration:** LangGraph agent with a rejection route (no lungs found) and uncertainty / disagreement flags.

## Intended use
Education, research and portfolio demonstration of medical computer-vision engineering practices.

## Out-of-scope use
Any clinical decision, diagnosis, triage or patient communication. Not validated as a medical device.

## Training and evaluation data
- Kermany et al. (2018) pediatric chest X-rays (Guangzhou Women and Children's Medical Center), via Roboflow Universe, CC BY 4.0.
  Original splits are merged and re-split **by patient** (70/15/15, stratified) to prevent leakage.
- NIH ChestX-ray14 box annotations via Roboflow100-VL (MIT).

## Metrics
Test AUC, accuracy, F1, sensitivity, specificity, PPV, NPV with bootstrap 95% confidence intervals; Expected Calibration Error
before and after temperature scaling; detector mAP50, mAP50-95 and per-class AP50. Values are produced by the notebook (`results.md`).

## Known limitations and risks
- Single-centre, pediatric data: likely **domain shift** for adults, other scanners and other hospitals.
- Segmentation trained mostly on adults; failures fall back to the full image (rate reported).
- Labels in public datasets are partly noisy (text-mined for NIH).
- Grad-CAM gives coarse localisation and is not proof of correct reasoning.
- The VLM report can hallucinate findings; outputs are drafts that require expert review.

## Ethical considerations
Public, de-identified datasets only. The demo shows a disclaimer on every page. Do not upload identifiable patient data to the public demo link.
