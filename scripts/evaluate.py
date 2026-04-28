"""
evaluate.py — Evaluation Script for CMB Framework
===================================================
Loads a trained CMB checkpoint and evaluates on the test set,
reporting all metrics from the paper: AR, CER, F1, SRCC, Precision, Recall.

Usage:
    python scripts/evaluate.py \\
        --checkpoint checkpoints/run_1/best_model.pt \\
        --dataset daic_woz \\
        --data_root /path/to/data
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from cmb import CMBModel, DAICWOZDataset, RAVDESSDataset, EmoSignDataset, get_dataloader
from cmb.utils.metrics import evaluate_full


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--dataset", type=str, default="daic_woz",
        choices=["daic_woz", "ravdess", "emosign"]
    )
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--text_model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default="results/eval_results.json")
    return parser.parse_args()


def main():
    args = parse_args()

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # Tokenizer + Dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)

    ds_kwargs = dict(tokenizer=tokenizer, split="test")
    if args.dataset == "daic_woz":
        test_ds = DAICWOZDataset(args.data_root, **ds_kwargs)
    elif args.dataset == "ravdess":
        test_ds = RAVDESSDataset(args.data_root, **ds_kwargs)
    else:
        test_ds = EmoSignDataset(args.data_root, **ds_kwargs)

    test_loader = get_dataloader(test_ds, args.batch_size, shuffle=False)

    # Model
    model = CMBModel(
        text_model_name=args.text_model,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_classes=args.num_classes,
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    all_labels, all_preds, all_conf = [], [], []

    with torch.no_grad():
        for batch in test_loader:
            text = {k: v.to(device) for k, v in batch["text"].items()}
            audio = batch["audio"].to(device)
            visual = batch["visual"].to(device)
            labels = batch["label"].cpu().numpy()

            logits = model(text, audio, visual)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds = logits.argmax(dim=-1).cpu().numpy()

            all_labels.append(labels)
            all_preds.append(preds)
            all_conf.append(probs)

    true = np.concatenate(all_labels)
    pred = np.concatenate(all_preds)
    conf = np.concatenate(all_conf, axis=0)

    metrics = evaluate_full(true, pred, conf, num_classes=args.num_classes)

    print("\nEvaluation Results:")
    print("=" * 40)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
