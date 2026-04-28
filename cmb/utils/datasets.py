"""
Dataset Loaders
================
PyTorch Dataset implementations for the three benchmark datasets
used in the paper:
    - DAIC-WOZ  (text transcripts, MFCC audio, OpenFace visual)
    - RAVDESS   (audio + facial video)
    - EmoSign   (sign language video + text annotations)

Each dataset returns a dict with keys:
    'text'   → tokenized dict  (input_ids, attention_mask)
    'audio'  → Tensor (L_A, audio_dim)
    'visual' → Tensor (L_V, visual_dim)
    'label'  → int or float severity label
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Callable, Dict, Tuple


# ── Base Multimodal Dataset ───────────────────────────────────────────────────

class BaseMultimodalDataset(Dataset):
    """
    Abstract base class for multimodal anxiety datasets.
    Subclass this and implement __len__ and __getitem__.
    """

    def __init__(
        self,
        tokenizer=None,
        max_text_len: int = 128,
        max_audio_len: int = 300,
        max_visual_len: int = 150,
        transform: Optional[Callable] = None,
    ):
        self.tokenizer = tokenizer
        self.max_text_len = max_text_len
        self.max_audio_len = max_audio_len
        self.max_visual_len = max_visual_len
        self.transform = transform

    def _tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        if self.tokenizer is None:
            raise ValueError("Tokenizer must be provided for text encoding.")
        enc = self.tokenizer(
            text,
            max_length=self.max_text_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def _pad_or_truncate(
        self, seq: np.ndarray, max_len: int
    ) -> torch.Tensor:
        """Pad or truncate a 2-D sequence (L, D) to (max_len, D)."""
        L, D = seq.shape
        if L >= max_len:
            out = seq[:max_len]
        else:
            pad = np.zeros((max_len - L, D), dtype=seq.dtype)
            out = np.concatenate([seq, pad], axis=0)
        return torch.tensor(out, dtype=torch.float32)


# ── DAIC-WOZ Dataset ──────────────────────────────────────────────────────────

class DAICWOZDataset(BaseMultimodalDataset):
    """
    Dataset for the DAIC-WOZ Distress Analysis Interview Corpus.

    Expected directory structure:
        root/
          ├── transcripts/        ← <session_id>_TRANSCRIPT.csv
          ├── audio_features/     ← <session_id>_AUDIO.npy  (MFCC, shape L×40)
          ├── visual_features/    ← <session_id>_VIDEO.npy  (OpenFace, shape L×512)
          └── labels.json         ← {"session_id": severity_score, ...}

    Args:
        root (str): Path to the DAIC-WOZ preprocessed data folder.
        split (str): 'train', 'val', or 'test'.
        tokenizer: HuggingFace tokenizer for text encoding.
        task (str): 'classification' or 'regression'.
        num_classes (int): 3 for POS/BND/NEG, 2 for binary. Default: 3
        **kwargs: Passed to BaseMultimodalDataset.
    """

    # PHQ-8 severity thresholds (can be adjusted)
    SEVERITY_BINS = [0, 4, 9, 24]  # → classes 0 (minimal), 1 (mild), 2 (moderate+)

    def __init__(
        self,
        root: str,
        split: str = "train",
        tokenizer=None,
        task: str = "classification",
        num_classes: int = 3,
        **kwargs,
    ):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.root = root
        self.split = split
        self.task = task
        self.num_classes = num_classes

        labels_path = os.path.join(root, "labels.json")
        with open(labels_path) as f:
            all_labels = json.load(f)

        split_path = os.path.join(root, f"{split}_ids.json")
        with open(split_path) as f:
            session_ids = json.load(f)

        self.samples = [
            (sid, all_labels[str(sid)]) for sid in session_ids if str(sid) in all_labels
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        session_id, raw_label = self.samples[idx]

        # ── Text ──────────────────────────────────────────────────────────
        transcript_path = os.path.join(
            self.root, "transcripts", f"{session_id}_TRANSCRIPT.txt"
        )
        with open(transcript_path, "r") as f:
            text = f.read().strip()
        text_enc = self._tokenize(text)

        # ── Audio (MFCC) ───────────────────────────────────────────────────
        audio_path = os.path.join(
            self.root, "audio_features", f"{session_id}_AUDIO.npy"
        )
        audio = np.load(audio_path)  # (L_A, 40)
        audio_tensor = self._pad_or_truncate(audio, self.max_audio_len)

        # ── Visual (OpenFace) ──────────────────────────────────────────────
        visual_path = os.path.join(
            self.root, "visual_features", f"{session_id}_VIDEO.npy"
        )
        visual = np.load(visual_path)  # (L_V, 512)
        visual_tensor = self._pad_or_truncate(visual, self.max_visual_len)

        # ── Label ──────────────────────────────────────────────────────────
        if self.task == "classification":
            label = int(np.digitize(raw_label, self.SEVERITY_BINS[1:]))
            label = min(label, self.num_classes - 1)
            label_tensor = torch.tensor(label, dtype=torch.long)
        else:
            label_tensor = torch.tensor(float(raw_label), dtype=torch.float32)

        return {
            "text": text_enc,
            "audio": audio_tensor,
            "visual": visual_tensor,
            "label": label_tensor,
            "session_id": session_id,
        }


# ── RAVDESS Dataset ───────────────────────────────────────────────────────────

class RAVDESSDataset(BaseMultimodalDataset):
    """
    Dataset for the Ryerson Audio-Visual Database of Emotional Speech and Song.

    Expected directory structure:
        root/
          ├── audio_features/   ← Actor_XX/filename.npy  (MFCC, L×40)
          ├── visual_features/  ← Actor_XX/filename.npy  (face, L×512)
          └── metadata.json     ← [{"audio": path, "visual": path, "emotion": int}, ...]

    RAVDESS emotion codes:
        01=neutral, 02=calm, 03=happy, 04=sad,
        05=angry, 06=fearful, 07=disgust, 08=surprised

    For anxiety mapping: fearful (06) and angry (05) are treated as
    anxiety-related (X), others as ¬X.
    """

    ANXIETY_EMOTIONS = {6, 5}  # fearful, angry → anxiety-related

    def __init__(
        self,
        root: str,
        split: str = "train",
        tokenizer=None,
        task: str = "classification",
        **kwargs,
    ):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.root = root
        self.task = task

        meta_path = os.path.join(root, f"{split}_metadata.json")
        with open(meta_path) as f:
            self.samples = json.load(f)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # Audio (MFCC)
        audio = np.load(os.path.join(self.root, sample["audio"]))
        audio_tensor = self._pad_or_truncate(audio, self.max_audio_len)

        # Visual
        visual = np.load(os.path.join(self.root, sample["visual"]))
        visual_tensor = self._pad_or_truncate(visual, self.max_visual_len)

        # Dummy text (RAVDESS has no transcripts; use a neutral placeholder)
        if self.tokenizer is not None:
            text_enc = self._tokenize("[NO TRANSCRIPT]")
        else:
            text_enc = {
                "input_ids": torch.zeros(self.max_text_len, dtype=torch.long),
                "attention_mask": torch.zeros(self.max_text_len, dtype=torch.long),
            }

        emotion = sample["emotion"]
        label = int(emotion in self.ANXIETY_EMOTIONS)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return {
            "text": text_enc,
            "audio": audio_tensor,
            "visual": visual_tensor,
            "label": label_tensor,
        }


# ── EmoSign Dataset ───────────────────────────────────────────────────────────

class EmoSignDataset(BaseMultimodalDataset):
    """
    Dataset for EmoSign (sign language emotion recognition).

    Expected structure:
        root/
          ├── visual_features/  ← <sample_id>.npy (sign video features, L×512)
          ├── text_annotations/ ← <sample_id>.txt  (gloss/text annotation)
          └── labels.json       ← {"sample_id": emotion_label, ...}
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        tokenizer=None,
        task: str = "classification",
        **kwargs,
    ):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.root = root
        self.task = task

        with open(os.path.join(root, "labels.json")) as f:
            all_labels = json.load(f)
        with open(os.path.join(root, f"{split}_ids.json")) as f:
            sample_ids = json.load(f)

        self.samples = [
            (sid, all_labels[str(sid)])
            for sid in sample_ids
            if str(sid) in all_labels
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample_id, label_val = self.samples[idx]

        # Text annotation (gloss)
        text_path = os.path.join(self.root, "text_annotations", f"{sample_id}.txt")
        with open(text_path) as f:
            text = f.read().strip()
        text_enc = self._tokenize(text)

        # Visual (sign video features)
        visual = np.load(
            os.path.join(self.root, "visual_features", f"{sample_id}.npy")
        )
        visual_tensor = self._pad_or_truncate(visual, self.max_visual_len)

        # Dummy audio (EmoSign is visual+text only)
        audio_tensor = torch.zeros(self.max_audio_len, 40)

        label_tensor = torch.tensor(int(label_val), dtype=torch.long)

        return {
            "text": text_enc,
            "audio": audio_tensor,
            "visual": visual_tensor,
            "label": label_tensor,
        }


# ── DataLoader Factory ────────────────────────────────────────────────────────

def get_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """
    Convenience function to create a DataLoader with sensible defaults
    matching the paper's experimental setup (batch size 16).
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
