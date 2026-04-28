# Cross-Modal Concept Binding (CMB) Framework

> **Cross-Modal Concept Binding for Accessible Multimodal Anxiety Severity Assessment**  
> Rishi Raj · Dr. Muneeswaran Packiaraj — National Institute of Technology Calicut, Kerala, India

---

## Overview

This repository contains the official Python implementation of the **Cross-Modal Concept Binding (CMB)** framework proposed in the paper. CMB is a lightweight multimodal deep-learning framework that assesses anxiety severity from three behavioural modalities — **text**, **audio (speech)**, and **facial video** — using attention-driven cross-modal interactions.

### Key ideas from the paper

- **Cross-Modal Attention (CMA):** Each modality queries both other modalities so that evidence can reinforce or suppress one another (Eqs. 11–13).
- **Concept Binding Representation:** Cross-modally enhanced features are concatenated into a unified conceptual space *H*<sup>CMB</sup> (Eq. 14).
- **Stochastic Modality Dropout:** Random masking during training forces the model to remain useful when one modality is missing (Eq. 18) — critical for accessible healthcare.
- **Uncertainty-aware decision regions:** Predictions are assigned to POS(X) / BND(X) / NEG(X) and evaluated with Accuracy Rate (AR) and Corrected Error Rate (CER).

Experiments on **DAIC-WOZ**, **RAVDESS**, and **EmoSign** show the framework is competitive and stable while remaining computationally practical.

---

## Repository Structure

```
cmb_framework/
├── cmb/                        # Main Python package
│   ├── __init__.py             # Public API
│   ├── model.py                # CMBModel — end-to-end model
│   ├── encoders/
│   │   ├── text_encoder.py     # DistilBERT text encoder
│   │   ├── audio_encoder.py    # CNN-LSTM audio encoder (MFCC)
│   │   └── visual_encoder.py   # Inception-LSTM visual encoder
│   └── fusion/
│       ├── cross_modal_attention.py   # CMA (Eq. 10) + multi-head variant
│       └── concept_binding.py         # CMB module (Eqs. 11–14)
│   └── utils/
│       ├── losses.py           # Cross-entropy / MSE / TWD loss (Eq. 17)
│       ├── metrics.py          # AR, CER, SRCC, F1, Precision, Recall
│       ├── datasets.py         # DAIC-WOZ, RAVDESS, EmoSign loaders
│       └── trainer.py          # Full training loop (Algorithm 1)
├── scripts/
│   ├── train.py                # Training script (5-run protocol)
│   └── evaluate.py             # Evaluation / inference script
├── configs/
│   └── default.yaml            # Hyperparameters from the paper
├── tests/
│   └── test_cmb.py             # Unit tests (pytest)
├── examples/
│   └── quick_start.py          # Synthetic data demo
├── requirements.txt
├── setup.py
└── README.md
```

---

## Installation

### Prerequisites

- Python ≥ 3.8
- PyTorch ≥ 2.0 (with CUDA optional)

### Install from source

```bash
git clone https://github.com/rishiraj/cmb-anxiety.git
cd cmb-anxiety
pip install -e .
```

### Install dependencies only

```bash
pip install -r requirements.txt
```

---

## Quick Start

Run the synthetic demo (no real data required):

```bash
python examples/quick_start.py
```

### Minimal Python usage

```python
import torch
from cmb import CMBModel, AnxietySeverityLoss

# Build model (matches paper defaults)
model = CMBModel(
    embed_dim=256,
    num_heads=4,
    num_classes=3,            # POS / BND / NEG
    modality_dropout_p=0.2,
)

# Dummy inputs
text_input   = {"input_ids": torch.randint(0, 30522, (2, 32)),
                "attention_mask": torch.ones(2, 32, dtype=torch.long)}
audio_input  = torch.randn(2, 100, 40)   # (batch, frames, MFCC_dim)
visual_input = torch.randn(2,  60, 512)  # (batch, frames, visual_dim)

# Forward pass
logits = model(text_input, audio_input, visual_input)  # (2, 3)

# Inference with confidence
result = model.predict(text_input, audio_input, visual_input)
print(result["predictions"])   # tensor([0, 2])
print(result["confidence"])    # softmax probabilities
```

---

## Training

### DAIC-WOZ

```bash
python scripts/train.py \
    --dataset  daic_woz \
    --data_root /path/to/daic_woz \
    --embed_dim 256 \
    --num_heads 4 \
    --modality_dropout 0.2 \
    --lr 1e-4 \
    --batch_size 16 \
    --epochs 30 \
    --num_runs 5
```

### RAVDESS

```bash
python scripts/train.py \
    --dataset  ravdess \
    --data_root /path/to/ravdess \
    --num_classes 2
```

### EmoSign

```bash
python scripts/train.py \
    --dataset  emosign \
    --data_root /path/to/emosign
```

All results (mean ± std across 5 runs) are saved to `results/<dataset>_results.json`.

---

## Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/run_1/best_model.pt \
    --dataset    daic_woz \
    --data_root  /path/to/daic_woz \
    --output     results/eval_results.json
```

Outputs: **AR, CER, F1, Precision, Recall, SRCC**.

---

## Dataset Preparation

### DAIC-WOZ

Expected structure:

```
daic_woz/
  transcripts/        <session_id>_TRANSCRIPT.txt
  audio_features/     <session_id>_AUDIO.npy       # shape (L, 40) MFCC
  visual_features/    <session_id>_VIDEO.npy        # shape (L, 512) OpenFace
  labels.json         {"300": 12, "302": 4, ...}    # PHQ/GAD-7 scores
  train_ids.json      [300, 302, ...]
  val_ids.json        [...]
  test_ids.json       [...]
```

Apply for access at: [https://dcapswoz.ict.usc.edu](https://dcapswoz.ict.usc.edu)

### RAVDESS

Download from: [https://zenodo.org/record/1188976](https://zenodo.org/record/1188976)

Pre-extract MFCC features and OpenFace embeddings, then create `train_metadata.json` / `val_metadata.json` / `test_metadata.json`.

### EmoSign

Available at: [https://emosign.github.io](https://emosign.github.io) (or the dataset's official page).

---

## Results

### DAIC-WOZ

| Method | AR | CER | Precision | Recall | F1 | SRCC |
|---|---|---|---|---|---|---|
| Late Fusion | 0.585 | 0.415 | 0.552 | 0.575 | 0.563 | 0.360 |
| Early Fusion | 0.685 | 0.315 | 0.664 | 0.648 | 0.656 | 0.500 |
| Self-Attn Fusion | 0.715 | 0.285 | 0.701 | 0.676 | 0.688 | 0.550 |
| **CMB (Ours)** | **0.755** | **0.245** | **0.742** | **0.712** | **0.726** | **0.630** |

### RAVDESS & EmoSign

| Dataset | Method | AR | CER | F1 | SRCC |
|---|---|---|---|---|---|
| RAVDESS | CMB (Ours) | 0.819 | 0.181 | 0.653 | 0.560 |
| EmoSign | **CMB (Ours)** | **0.801** | **0.199** | **0.770** | **0.645** |

---

## Model Architecture

```
Text Input  ──► DistilBERT Encoder ──┐
Audio Input ──► CNN-LSTM Encoder    ──┤─► Cross-Modal Attention (CMA)
Visual Input──► Inception-LSTM Enc. ──┘         │
                                          Concept Binding H^CMB
                                                 │
                                         Temporal Mean Pooling
                                                 │
                                         MLP Severity Head
                                                 │
                                      Anxiety Severity Prediction ŷ
```

**Cross-Modal Interaction (Eqs. 11–13):**

```
Z^T = CMA(H^T, H^A) + CMA(H^T, H^V)   # Text enhanced by Audio + Visual
Z^A = CMA(H^A, H^T) + CMA(H^A, H^V)   # Audio enhanced by Text  + Visual
Z^V = CMA(H^V, H^T) + CMA(H^V, H^A)   # Visual enhanced by Text + Audio
H^CMB = [Z^T ; Z^A ; Z^V]              # Concept binding (Eq. 14)
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Configuration

All paper hyperparameters are in `configs/default.yaml`. Key values:

| Parameter | Value | Description |
|---|---|---|
| `embed_dim` | 256 | Shared embedding dimension *d* |
| `num_heads` | 4 | CMA attention heads *h* |
| `modality_dropout_p` | 0.2 | Modality dropout probability *p* |
| `lr` | 1e-4 | Adam learning rate |
| `batch_size` | 16 | Training batch size |
| `epochs` | 30 | Max training epochs |
| `alpha` | 0.8 | CER error weighting *α* |
| `theta` | 0.8 | Utility pursuit coefficient *ϑ* |
| `mu` | 0.4 | Risk aversion coefficient *μ* |
| `delta` | 0.4 | Risk preference coefficient *δ* |
| `rho` | 0.05 | Measurement error *ρ* |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{rishiraj2024cmb,
  title   = {Cross-Modal Concept Binding for Accessible Multimodal Anxiety Severity Assessment},
  author  = {Rishi Raj, L and Packiaraj, Muneeswaran},
  journal = {International Journal of Approximate Reasoning},
  year    = {2024},
  note    = {National Institute of Technology Calicut}
}
```

---

## License

MIT License. See `LICENSE` for details.

---

## Contact

- **Rishi Raj** — rishi_m240435cs@nitc.ac.in  
- **Dr. Muneeswaran Packiaraj** — muneeswaranp@nitc.ac.in  
- National Institute of Technology Calicut, Kozhikode, Kerala, India
