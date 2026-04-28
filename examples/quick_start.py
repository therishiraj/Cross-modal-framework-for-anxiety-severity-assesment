"""
examples/quick_start.py
========================
Demonstrates the CMB framework with randomly generated data.
No real dataset needed — useful for verifying the installation.

Run:
    python examples/quick_start.py
"""

import torch
import numpy as np

# ── 1. Instantiate the model ──────────────────────────────────────────────────
from cmb import CMBModel

print("Building CMB model...")
model = CMBModel(
    embed_dim=256,
    num_heads=4,
    num_classes=3,       # POS / BND / NEG
    modality_dropout_p=0.2,
    task="classification",
)
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable parameters: {total_params:,}")

# ── 2. Create synthetic batch ─────────────────────────────────────────────────
B     = 4    # batch size
L_T   = 32   # text sequence length (tokenized)
L_A   = 100  # audio frames (MFCC)
L_V   = 60   # visual frames (OpenFace)

# Tokenized text (normally from HuggingFace tokenizer)
text_input = {
    "input_ids":      torch.randint(0, 30522, (B, L_T)),  # DistilBERT vocab
    "attention_mask": torch.ones(B, L_T, dtype=torch.long),
}

audio_input  = torch.randn(B, L_A, 40)    # 40 MFCC coefficients
visual_input = torch.randn(B, L_V, 512)   # 512-dim visual features

# ── 3. Forward pass (training mode — modality dropout active) ─────────────────
model.train()
logits = model(text_input, audio_input, visual_input)
print(f"\n[Train] Logits shape : {logits.shape}")   # (4, 3)

# ── 4. Loss computation ───────────────────────────────────────────────────────
from cmb import AnxietySeverityLoss

labels   = torch.tensor([2, 0, 1, 2])  # POS=2, NEG=0, BND=1
loss_fn  = AnxietySeverityLoss(task="classification")
loss     = loss_fn(logits, labels)
print(f"[Train] Loss         : {loss.item():.4f}")

# ── 5. Inference (eval mode — no dropout) ────────────────────────────────────
result = model.predict(text_input, audio_input, visual_input)
print(f"\n[Eval]  Predictions  : {result['predictions']}")
print(f"[Eval]  Confidence   :\n{result['confidence'].round(decimals=3)}")

# ── 6. Metrics demo ───────────────────────────────────────────────────────────
from cmb.utils.metrics import evaluate_full

n = 40
true_labels = np.random.randint(0, 3, n)
pred_labels = np.random.randint(0, 3, n)
confidence  = np.random.dirichlet(np.ones(3), n)

metrics = evaluate_full(true_labels, pred_labels, confidence, num_classes=3)
print("\nSample evaluation metrics:")
for k, v in metrics.items():
    print(f"  {k:12s} : {v:.4f}")

print("\nQuick-start completed successfully!")
