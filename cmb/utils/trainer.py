"""
Trainer
========
Full training loop implementing Algorithm 1 from the paper.

Steps implemented:
    1. Unimodal feature extraction
    2. Stochastic modality dropout  (Eq. 18)
    3. Cross-modal attention binding (Eqs. 11-14)
    4. Temporal pooling + severity prediction (Eqs. 15-16)
    5. Loss computation + Adam optimizer update (Eq. 17)

Supports:
    - Early stopping on validation loss
    - Learning rate scheduling
    - Checkpoint saving/loading
    - Full metric logging (AR, CER, F1, SRCC)
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, List
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ..model import CMBModel
from .losses import AnxietySeverityLoss
from .metrics import evaluate_full


class CMBTrainer:
    """
    Trainer for the Cross-Modal Concept Binding framework.

    Args:
        model (CMBModel): The CMB model instance.
        train_loader (DataLoader): Training data loader.
        val_loader (DataLoader): Validation data loader.
        task (str): 'classification' or 'regression'.
        lr (float): Learning rate. Default: 1e-4 (from paper).
        weight_decay (float): Adam weight decay. Default: 1e-5.
        epochs (int): Maximum training epochs. Default: 30 (from paper).
        patience (int): Early stopping patience. Default: 5.
        checkpoint_dir (str): Directory to save model checkpoints.
        device (str): 'cuda', 'mps', or 'cpu'.
        label_smoothing (float): Label smoothing for classification loss.
    """

    def __init__(
        self,
        model: CMBModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        task: str = "classification",
        lr: float = 1e-4,
        weight_decay: float = 1e-5,
        epochs: int = 30,
        patience: int = 5,
        checkpoint_dir: str = "checkpoints",
        device: Optional[str] = None,
        label_smoothing: float = 0.0,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.task = task
        self.epochs = epochs
        self.patience = patience
        self.checkpoint_dir = checkpoint_dir

        # Device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.model.to(self.device)

        # Optimizer — Adam with β1=0.9, β2=0.999 (paper default)
        self.optimizer = Adam(
            model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", patience=3, factor=0.5, verbose=True
        )

        # Loss
        self.loss_fn = AnxietySeverityLoss(
            task=task, label_smoothing=label_smoothing
        )

        os.makedirs(checkpoint_dir, exist_ok=True)

        self.history: Dict[str, List] = {
            "train_loss": [], "val_loss": [],
            "val_ar": [], "val_cer": [], "val_f1": [],
        }

    # ── Training Loop ──────────────────────────────────────────────────────

    def train(self) -> Dict[str, List]:
        """
        Full training loop (Algorithm 1 in paper).

        Returns:
            dict: Training history with loss and metric curves.
        """
        best_val_loss = float("inf")
        patience_counter = 0

        print(f"Training on {self.device} for up to {self.epochs} epochs.")
        print("=" * 60)

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            train_loss = self._train_epoch()
            val_metrics = self._validate()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_ar"].append(val_metrics.get("ar", 0.0))
            self.history["val_cer"].append(val_metrics.get("cer", 1.0))
            self.history["val_f1"].append(val_metrics.get("f1", 0.0))

            self.scheduler.step(val_metrics["loss"])

            elapsed = time.time() - t0
            self._log_epoch(epoch, train_loss, val_metrics, elapsed)

            # Checkpoint
            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                patience_counter = 0
                self._save_checkpoint(epoch, val_metrics["loss"], best=True)
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

        return self.history

    def _train_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in self.train_loader:
            text = {k: v.to(self.device) for k, v in batch["text"].items()}
            audio = batch["audio"].to(self.device)
            visual = batch["visual"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(text, audio, visual)
            loss = self.loss_fn(logits, labels)
            loss.backward()

            # Gradient clipping for stability
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _validate(self) -> Dict:
        self.model.eval()
        total_loss = 0.0
        all_labels, all_preds, all_conf = [], [], []

        for batch in self.val_loader:
            text = {k: v.to(self.device) for k, v in batch["text"].items()}
            audio = batch["audio"].to(self.device)
            visual = batch["visual"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(text, audio, visual)
            loss = self.loss_fn(logits, labels)
            total_loss += loss.item()

            if self.task == "classification":
                import torch.nn.functional as F
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                preds = logits.argmax(dim=-1).cpu().numpy()
                all_conf.append(probs)
                all_preds.append(preds)
                all_labels.append(labels.cpu().numpy())

        metrics = {"loss": total_loss / len(self.val_loader)}

        if self.task == "classification" and all_labels:
            true = np.concatenate(all_labels)
            pred = np.concatenate(all_preds)
            conf = np.concatenate(all_conf, axis=0)
            full = evaluate_full(true, pred, conf)
            metrics.update(full)

        return metrics

    def _save_checkpoint(self, epoch: int, val_loss: float, best: bool = False):
        fname = "best_model.pt" if best else f"epoch_{epoch}.pt"
        path = os.path.join(self.checkpoint_dir, fname)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(f"Loaded checkpoint from {path} (epoch {ckpt['epoch']})")

    @staticmethod
    def _log_epoch(epoch, train_loss, val_metrics, elapsed):
        ar = val_metrics.get("ar", float("nan"))
        cer = val_metrics.get("cer", float("nan"))
        f1 = val_metrics.get("f1", float("nan"))
        vl = val_metrics["loss"]
        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {vl:.4f} | "
            f"AR: {ar:.3f} | CER: {cer:.3f} | F1: {f1:.3f} | "
            f"Time: {elapsed:.1f}s"
        )
