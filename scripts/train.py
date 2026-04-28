"""
train.py — Training Script for CMB Framework
==============================================
Trains the Cross-Modal Concept Binding model on DAIC-WOZ, RAVDESS,
or EmoSign following the experimental setup in the paper:

    - 5 independent runs with different random seeds
    - Subject-independent 70/10/20 train/val/test split
    - Adam optimizer, lr=1e-4, batch_size=16, epochs=30
    - Early stopping (patience=5)
    - Reports mean metrics across runs

Usage:
    python scripts/train.py --dataset daic_woz --data_root /path/to/data
    python scripts/train.py --dataset ravdess   --data_root /path/to/ravdess
    python scripts/train.py --dataset emosign   --data_root /path/to/emosign
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from cmb import (
    CMBModel,
    CMBTrainer,
    DAICWOZDataset,
    RAVDESSDataset,
    EmoSignDataset,
    get_dataloader,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Cross-Modal Concept Binding (CMB) model."
    )
    # Dataset
    parser.add_argument(
        "--dataset",
        type=str,
        default="daic_woz",
        choices=["daic_woz", "ravdess", "emosign"],
        help="Which benchmark dataset to use.",
    )
    parser.add_argument(
        "--data_root", type=str, required=True, help="Root directory of the dataset."
    )
    # Model
    parser.add_argument(
        "--embed_dim", type=int, default=256, help="Shared embedding dimension d."
    )
    parser.add_argument(
        "--num_heads", type=int, default=4, help="Number of CMA attention heads."
    )
    parser.add_argument(
        "--num_classes", type=int, default=3, help="Number of severity classes."
    )
    parser.add_argument(
        "--modality_dropout",
        type=float,
        default=0.2,
        help="Modality dropout probability p.",
    )
    parser.add_argument(
        "--text_model",
        type=str,
        default="distilbert-base-uncased",
        help="HuggingFace model for text encoder.",
    )
    # Training
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument(
        "--num_runs", type=int, default=5, help="Number of independent runs."
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory to save metric results.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def build_datasets(args, tokenizer):
    """Build train/val/test datasets for the selected benchmark."""
    kwargs = dict(tokenizer=tokenizer)

    if args.dataset == "daic_woz":
        train_ds = DAICWOZDataset(args.data_root, split="train", **kwargs)
        val_ds = DAICWOZDataset(args.data_root, split="val", **kwargs)
        test_ds = DAICWOZDataset(args.data_root, split="test", **kwargs)
    elif args.dataset == "ravdess":
        train_ds = RAVDESSDataset(args.data_root, split="train", **kwargs)
        val_ds = RAVDESSDataset(args.data_root, split="val", **kwargs)
        test_ds = RAVDESSDataset(args.data_root, split="test", **kwargs)
    elif args.dataset == "emosign":
        train_ds = EmoSignDataset(args.data_root, split="train", **kwargs)
        val_ds = EmoSignDataset(args.data_root, split="val", **kwargs)
        test_ds = EmoSignDataset(args.data_root, split="test", **kwargs)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    return train_ds, val_ds, test_ds


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.text_model)

    train_ds, val_ds, test_ds = build_datasets(args, tokenizer)

    all_run_metrics = []

    seeds = [42, 123, 777, 2024, 31415]

    for run_idx, seed in enumerate(seeds[: args.num_runs]):
        print(f"\n{'=' * 60}")
        print(f"Run {run_idx + 1}/{args.num_runs}  |  Seed: {seed}")
        print(f"{'=' * 60}")
        set_seed(seed)

        run_ckpt_dir = os.path.join(args.checkpoint_dir, f"run_{run_idx + 1}")
        os.makedirs(run_ckpt_dir, exist_ok=True)

        # Dataloaders
        train_loader = get_dataloader(train_ds, args.batch_size, shuffle=True)
        val_loader = get_dataloader(val_ds, args.batch_size, shuffle=False)
        test_loader = get_dataloader(test_ds, args.batch_size, shuffle=False)

        # Model
        model = CMBModel(
            text_model_name=args.text_model,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            num_classes=args.num_classes,
            modality_dropout_p=args.modality_dropout,
        )

        # Trainer
        trainer = CMBTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lr=args.lr,
            epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=run_ckpt_dir,
            device=args.device,
        )

        trainer.train()

        # Load best checkpoint and evaluate on test set
        best_ckpt = os.path.join(run_ckpt_dir, "best_model.pt")
        if os.path.exists(best_ckpt):
            trainer.load_checkpoint(best_ckpt)

        test_metrics = trainer._validate.__func__(trainer)
        # Re-evaluate on test loader
        trainer.val_loader = test_loader
        test_metrics = trainer._validate()
        print(f"\nTest metrics (run {run_idx + 1}): {test_metrics}")
        all_run_metrics.append(test_metrics)

    # Aggregate across runs
    print(f"\n{'=' * 60}")
    print("Mean metrics across all runs:")
    aggregate = {}
    for key in all_run_metrics[0]:
        if key != "loss":
            vals = [m[key] for m in all_run_metrics if key in m]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals))
            aggregate[key] = {"mean": mean_v, "std": std_v}
            print(f"  {key:12s}: {mean_v:.4f} ± {std_v:.4f}")

    results_path = os.path.join(args.output_dir, f"{args.dataset}_results.json")
    with open(results_path, "w") as f:
        json.dump({"per_run": all_run_metrics, "aggregate": aggregate}, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
