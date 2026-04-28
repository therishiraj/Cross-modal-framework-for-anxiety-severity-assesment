# cmb/__init__.py
"""
Cross-Modal Concept Binding (CMB) Framework
=============================================
A lightweight multimodal framework for accessible anxiety severity assessment.

Reference:
    Rishi Raj et al., "Cross-Modal Concept Binding for Accessible
    Multimodal Anxiety Severity Assessment", NIT Calicut.

Quick start::

    from cmb import CMBModel
    model = CMBModel(embed_dim=256, num_heads=4, num_classes=3)
"""

from .model import CMBModel
from .fusion.cross_modal_attention import CrossModalAttention, MultiHeadCrossModalAttention
from .fusion.concept_binding import ConceptBindingModule
from .encoders.text_encoder import TextEncoder
from .encoders.audio_encoder import AudioEncoder
from .encoders.visual_encoder import VisualEncoder
from .utils.losses import AnxietySeverityLoss, TWDLoss
from .utils.metrics import (
    compute_ar,
    compute_cer,
    compute_srcc,
    compute_standard_metrics,
    evaluate_full,
)
from .utils.trainer import CMBTrainer
from .utils.datasets import DAICWOZDataset, RAVDESSDataset, EmoSignDataset, get_dataloader

__version__ = "1.0.0"
__author__ = "Rishi Raj, Dr. Muneeswaran Packiaraj — NIT Calicut"

__all__ = [
    "CMBModel",
    "CrossModalAttention",
    "MultiHeadCrossModalAttention",
    "ConceptBindingModule",
    "TextEncoder",
    "AudioEncoder",
    "VisualEncoder",
    "AnxietySeverityLoss",
    "TWDLoss",
    "compute_ar",
    "compute_cer",
    "compute_srcc",
    "compute_standard_metrics",
    "evaluate_full",
    "CMBTrainer",
    "DAICWOZDataset",
    "RAVDESSDataset",
    "EmoSignDataset",
    "get_dataloader",
]
