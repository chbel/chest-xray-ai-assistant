# Chest X-ray AI Assistant

[![CI](https://github.com/chbel/chest-xray-ai-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/chbel/chest-xray-ai-assistant/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chbel/chest-xray-ai-assistant/blob/main/notebooks/Chest_Xray_AI_Assistant.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end computer-vision system for chest radiographs: **lung-focused pneumonia classification**, **multi-finding detection**,
**calibrated uncertainty**, **visual explanations** and **draft report generation** with a medical vision-language model,
orchestrated by an agent and served through a web demo. Runs entirely on a free Google Colab GPU.

> **Research and education only. Not a medical device and not for clinical use.**

---

## Pipeline

```mermaid
flowchart LR
    A[Chest X-ray] --> B[Lung + heart segmentation<br/>PSPNet]
    B -->|no lungs found| R[Reject: not a frontal CXR]
    B --> C[CLAHE + lung crop<br/>neutral background]
    C --> D[Classifier<br/>DenseNet-121, TTA,<br/>Platt scaling]
    C --> E[Grad-CAM]
    B --> F[YOLO11 detector<br/>on the thoracic crop]
    D --> G{Agent checks<br/>uncertainty and agreement}
    F --> G
    E --> G
    G --> H[MedGemma 1.5 4B<br/>structured draft report + Q&A]
    H --> I[Gradio demo]
```

## Key engineering decisions

| Problem | What can go wrong | What this project does |
|---|---|---|
| **Data leakage** | Images of the same patient in train and test inflate the score | Splits are rebuilt **by patient ID** for both datasets and checked automatically (`cxr.splits`) |
| **Shortcut learning** | The model learns text markers, borders or the outline of the mask instead of the lungs | Only lungs + heart are kept; background and contour are **randomised in training**; **probes** measure what is left (`cxr.robustness`) |
| **Low contrast** | Subtle opacities are hard to see | **CLAHE** on the real radiograph, before masking, so the black background never distorts the histograms |
| **Damaged masks** | A dense opacity leaves a hole in the segmentation and the disease is cropped out | Holes are filled and fragments removed (`cxr.cropping.clean_mask`) |
| **Small dataset** | Training from scratch overfits | Start from **TorchXRayVision** weights pre-trained on chest X-rays; 2-phase fine-tuning |
| **Biased probabilities** | Class-weighted training shifts the predicted prior, which temperature scaling cannot correct | **Platt scaling** (scale + bias) on validation; ECE and reliability diagram reported |
| **Threshold tuned on test** | Optimistic metrics | Threshold chosen on **validation** (Youden's J), applied unchanged to test |
| **Unstable metrics** | One number hides the variance | **Bootstrap 95% confidence intervals** for every metric |
| **Silent failures** | A wrong image type gets a confident answer | The agent **rejects** images without lungs and **flags** uncertainty |
| **Weak detector classes** | Low-precision boxes mislead the user | Classes below a minimum **validation AP50** are never shown |
| **Black box** | Nobody knows why the model decided | **Grad-CAM** of the predicted class, plus the share of its energy inside the lungs |

## Results

<!-- RESULTS:START -->
Test set: 928 images from 467 patients, none of them in train or validation. Thresholds and calibration were fitted on validation only.

### Pneumonia classifier (held-out test set: 928 images, split by patient)

| Metric | Value | 95% CI |
|---|---|---|
| AUC | 0.995 | [0.992, 0.998] |
| Accuracy | 0.966 | [0.953, 0.977] |
| F1 | 0.977 | [0.968, 0.985] |
| Sensitivity | 0.964 | [0.950, 0.977] |
| Specificity | 0.970 | [0.946, 0.991] |
| PPV | 0.990 | [0.981, 0.997] |
| NPV | 0.900 | [0.861, 0.936] |

| Calibration | ECE |
|---|---|
| Before | 0.095 |
| After Platt scaling | 0.009 |

### Shortcut-learning probes

| Test input | AUC | Question |
|---|---|---|
| Unmodified | 0.995 | Reference |
| Lung texture removed, outline kept | 0.777 | Does the lung shape alone carry signal? |
| Black background | 0.995 | Does the background matter? |
| Noise background | 0.994 | Does the background matter? |

Median Grad-CAM energy inside the lung + heart mask: 69% (the mask covers 48% of the input on average).

![Model input and segmentation](docs/images/region_of_interest.png)

![Classifier evaluation](docs/images/classifier_evaluation.png)

**Reading the probes.** Changing the background does not change the score (0.995 to 0.994), so the model does not use the area outside the lungs. The lung outline alone still gives an AUC of 0.777, so some signal comes from the shape of the lungs (for example hyperinflation or positioning) and not only from their texture. The most confident false positives show the Grad-CAM on the background next to the lungs.

**Version history.** v2 changed the preprocessing (neutral background, background and contour randomisation, CLAHE before masking) and used Platt scaling.

| | v1 | v2 |
|---|---|---|
| AUC | 0.985 | 0.995 |
| Sensitivity | 0.934 | 0.964 |
| Specificity | 0.944 | 0.970 |
| ECE | 0.081 | 0.009 |

![Grad-CAM of the predicted class](docs/images/gradcam_examples.png)

### Detector (held-out test set, split by patient)

| Metric | Value |
|---|---|
| mAP50 | 0.145 |
| mAP50-95 | 0.070 |
| precision | 0.161 |
| recall | 0.207 |

| Finding | Test AP50 | Shown in the demo |
|---|---|---|
| Atelectasis | 0.016 | no |
| Cardiomegaly | 0.659 | yes |
| Effusion | 0.038 | no |
| Infiltrate | 0.120 | no |
| Mass | 0.113 | no |
| Nodule | 0.075 | no |
| Pneumonia | 0.131 | no |
| Pneumothorax | 0.010 | no |

Only cardiomegaly passes the validation AP50 gate, so it is the only finding the demo draws.

![Detector AP50](docs/images/detector_ap50.png)

### Example output

The agent runs the classifier, the detector and Grad-CAM, then asks MedGemma for a draft report.

![Agent example](docs/images/agent_example.png)
<!-- RESULTS:END -->

## Quick start

1. Click **Open in Colab** above, then `Runtime → Change runtime type → T4 GPU`.
2. Create free keys: [Roboflow](https://roboflow.com) API key and [Hugging Face](https://huggingface.co) token (Read).
3. Accept the licence on the [MedGemma model page](https://huggingface.co/google/medgemma-1.5-4b-it).
4. In Colab **Secrets** add `ROBOFLOW_API_KEY` and `HF_TOKEN` (notebook access on).
5. `Runtime → Run all`. Datasets download directly into Colab; checkpoints are saved to Google Drive.


## Repository structure

```
chest-xray-ai-assistant/
├── configs/default.yaml          # all hyper-parameters in one place
├── notebooks/
│   └── Chest_Xray_AI_Assistant.ipynb   # Colab runner: train, evaluate, demo
├── src/cxr/
│   ├── config.py                 # typed configuration
│   ├── splits.py                 # patient-level split + leakage check
│   ├── cropping.py               # mask clean-up, CLAHE, lung crop
│   ├── segmentation.py           # PSPNet lung/heart segmentation, prepare_input
│   ├── data.py                   # download, crop cache, datasets, augmentation
│   ├── classifier.py             # model, 2-phase training, TTA, Platt scaling
│   ├── metrics.py                # metrics, bootstrap CI, ECE, reliability curve
│   ├── explain.py                # Grad-CAM
│   ├── robustness.py             # shortcut-learning probes
│   ├── boxes.py                  # YOLO label geometry
│   ├── detector.py               # thoracic crops, YOLO11 training and evaluation
│   ├── pipeline.py               # inference pipeline
│   ├── report.py                 # MedGemma report and Q&A
│   ├── agent.py                  # LangGraph agent with routing and checks
│   ├── results.py                # Markdown report of a run
│   └── app.py                    # Gradio demo
├── tests/                        # unit tests (CPU, run in CI)
├── docs/images/                  # figures used in this README
├── MODEL_CARD.md
└── .github/workflows/ci.yml      # lint + tests on every push
```

## Data and models

| Resource | Use | Licence |
|---|---|---|
| Chest X-Ray Images (Pneumonia), Kermany et al. 2018, via [Roboflow Universe](https://universe.roboflow.com/mohamed-traore-2ekkp/chest-x-rays-qjmia) | Classifier | CC BY 4.0 |
| NIH ChestX-ray14 boxes, via [Roboflow100-VL](https://universe.roboflow.com/roboflow100vl-full/nih-xray-sbyy) | Detector | MIT (dataset: NIH Clinical Center) |
| [TorchXRayVision](https://github.com/mlmed/torchxrayvision) DenseNet / PSPNet | Pretrained classifier and segmentation | Apache 2.0 |
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | Detector | AGPL-3.0 |
| [MedGemma](https://developers.google.com/health-ai-developer-foundations/medgemma) | Report generation | Health AI Developer Foundations terms |

## Limitations

- The lung outline alone reaches an AUC of 0.777, so the classifier partly uses lung shape. Confident false positives show Grad-CAM next to the lungs.
- The pneumonia dataset comes from a **single centre** and contains **pediatric** patients: performance on adults or other hospitals is not established.
- The segmentation model was trained mostly on adult radiographs; it failed on 3 of 5,824 images.
- The detector is trained on fewer than 1,000 images; most findings are not detected reliably.
- Detector and classifier are trained on different datasets and label definitions.
- Generated reports can contain errors and must be reviewed by a radiologist.

## Roadmap

- External validation on an independent dataset (e.g. RSNA Pneumonia, VinDr-CXR)
- Multi-label classification of 14 findings (NIH ChestX-ray14)
- QLoRA fine-tuning of MedGemma on image–report pairs
- Larger detection training set (e.g. VinDr-CXR)
- Ensemble with a 512-px ResNet-50 (`arch: resnet50-res512-all`)

## Citation

If you use this repository, please also cite the datasets and models listed above.

## Author

**Ben Nhila Chebil** · Computer Science Engineering student, ENISO (Tunisia)
[LinkedIn](https://linkedin.com/in/ben-nhila-chebil-a7781a319) · [GitHub](https://github.com/chbel)
