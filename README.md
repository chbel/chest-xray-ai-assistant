# 🫁 Chest X-ray AI Assistant

[![CI](https://github.com/chbel/chest-xray-ai-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/chbel/chest-xray-ai-assistant/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chbel/chest-xray-ai-assistant/blob/main/notebooks/Chest_Xray_AI_Assistant.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end computer-vision system for chest radiographs: **lung-focused pneumonia classification**, **multi-finding detection**,
**calibrated uncertainty**, **visual explanations** and **draft report generation** with a medical vision-language model,
orchestrated by an agent and served through a web demo. Runs entirely on a free Google Colab GPU.

> ⚠️ **Research and education only. Not a medical device and not for clinical use.**

---

## Pipeline

```mermaid
flowchart LR
    A[Chest X-ray] --> B[Lung + heart segmentation<br/>PSPNet]
    B -->|no lungs found| R[Reject: not a frontal CXR]
    B --> C[Lung crop + CLAHE]
    C --> D[Classifier<br/>DenseNet-121, TTA,<br/>temperature scaling]
    C --> E[Grad-CAM]
    A --> F[YOLO11 detector<br/>8 thoracic findings]
    D --> G{Agent checks<br/>uncertainty and agreement}
    F --> G
    E --> G
    G --> H[MedGemma 1.5 4B<br/>structured draft report + Q&A]
    H --> I[Gradio demo]
```

## Key engineering decisions

| Problem | What can go wrong | What this project does |
|---|---|---|
| **Data leakage** | Images of the same patient in train and test inflate the score | Splits are rebuilt **by patient ID** and checked automatically (`cxr.splits`) |
| **Shortcut learning** | The model learns text markers, borders or devices instead of the lungs | A segmentation model keeps **only lungs + heart**; the same `prepare_input` runs at training and inference |
| **Low contrast** | Subtle opacities are hard to see | **CLAHE** local contrast enhancement on the lung crop |
| **Small dataset** | Training from scratch overfits | Start from **TorchXRayVision** weights pre-trained on chest X-rays; 2-phase fine-tuning |
| **Overconfident probabilities** | "0.99" that is wrong 20% of the time | **Temperature scaling** on validation; ECE and reliability diagram reported |
| **Threshold tuned on test** | Optimistic metrics | Threshold chosen on **validation** (Youden's J), applied unchanged to test |
| **Unstable metrics** | One number hides the variance | **Bootstrap 95% confidence intervals** for every metric |
| **Silent failures** | A wrong image type gets a confident answer | The agent **rejects** images without lungs and **flags** uncertainty or tool disagreement |
| **Black box** | Nobody knows why the model decided | **Grad-CAM** on the exact model input + error gallery of false positives/negatives |

## Results

Run the notebook: it writes `results.md` to your Drive. Paste it here.

| Classifier (patient-level test set) | Value | 95% CI |
|---|---|---|
| AUC | _run notebook_ | |
| Sensitivity | | |
| Specificity | | |
| F1 | | |
| ECE (calibrated) | | |

| Detector (NIH boxes) | Value |
|---|---|
| mAP50 | _run notebook_ |
| mAP50-95 | |

## Quick start (nothing to install locally)

1. Click **Open in Colab** above, then `Runtime → Change runtime type → T4 GPU`.
2. Create free keys: [Roboflow](https://roboflow.com) API key and [Hugging Face](https://huggingface.co) token (Read).
3. Accept the licence on the [MedGemma model page](https://huggingface.co/google/medgemma-1.5-4b-it).
4. In Colab **Secrets** add `ROBOFLOW_API_KEY` and `HF_TOKEN` (notebook access on).
5. `Runtime → Run all`. Datasets download directly into Colab; checkpoints are saved to Google Drive.

Free T4 run time: about 45–75 minutes the first time, a few minutes afterwards (models reload from Drive).

## Repository structure

```
chest-xray-ai-assistant/
├── configs/default.yaml          # all hyper-parameters in one place
├── notebooks/
│   └── Chest_Xray_AI_Assistant.ipynb   # Colab runner: train, evaluate, demo
├── src/cxr/
│   ├── config.py                 # typed configuration
│   ├── splits.py                 # patient-level split + leakage check
│   ├── cropping.py               # mask -> lung crop, CLAHE
│   ├── segmentation.py           # PSPNet lung/heart segmentation, prepare_input
│   ├── data.py                   # download, crop cache, datasets, augmentation
│   ├── classifier.py             # model, 2-phase training, TTA, temperature scaling
│   ├── metrics.py                # metrics, bootstrap CI, ECE, reliability curve
│   ├── explain.py                # Grad-CAM
│   ├── detector.py               # YOLO11 training and per-class evaluation
│   ├── pipeline.py               # inference pipeline
│   ├── report.py                 # MedGemma report and Q&A
│   ├── agent.py                  # LangGraph agent with routing and checks
│   └── app.py                    # Gradio demo
├── tests/                        # unit tests (CPU, run in CI)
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

- The pneumonia dataset comes from a **single centre** and contains **pediatric** patients: performance on adults or other hospitals is not established.
- The segmentation model was trained mostly on adult radiographs; the notebook reports how often it falls back to the full image.
- Detector and classifier are trained on different datasets and label definitions.
- Generated reports can contain errors and must be reviewed by a radiologist.

## Roadmap

- External validation on an independent dataset (e.g. RSNA Pneumonia, VinDr-CXR)
- Multi-label classification of 14 findings (NIH ChestX-ray14)
- QLoRA fine-tuning of MedGemma on image–report pairs
- Ensemble with a 512-px ResNet-50 (`arch: resnet50-res512-all`)

## Citation

If you use this repository, please also cite the datasets and models listed above.

## Author

**Ben Nhila Chebil** · Computer Science Engineering student, ENISO (Tunisia)
[LinkedIn](https://linkedin.com/in/ben-nhila-chebil-a7781a319) · [GitHub](https://github.com/chbel)
