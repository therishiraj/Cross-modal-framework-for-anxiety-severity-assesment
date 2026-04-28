"""
Unit Tests for Cross-Modal Concept Binding Framework
=====================================================
Tests cover:
    - CrossModalAttention output shapes and properties
    - ConceptBindingModule forward pass
    - CMBModel end-to-end forward pass
    - Modality dropout behaviour
    - Loss functions
    - Metric computations (AR, CER, SRCC)
"""

import pytest
import torch
import numpy as np

# ── Fixtures ──────────────────────────────────────────────────────────────────

BATCH = 2
L_T, L_A, L_V = 16, 32, 24
D = 64  # Smaller dim for fast tests
NUM_HEADS = 4
NUM_CLASSES = 3


@pytest.fixture
def h_t():
    return torch.randn(BATCH, L_T, D)


@pytest.fixture
def h_a():
    return torch.randn(BATCH, L_A, D)


@pytest.fixture
def h_v():
    return torch.randn(BATCH, L_V, D)


# ── CrossModalAttention ───────────────────────────────────────────────────────

class TestCrossModalAttention:
    def test_output_shape_single_head(self, h_t, h_a):
        from cmb.fusion.cross_modal_attention import CrossModalAttention
        cma = CrossModalAttention(embed_dim=D)
        out = cma(h_t, h_a)
        assert out.shape == (BATCH, L_T, D), f"Expected {(BATCH, L_T, D)}, got {out.shape}"

    def test_output_shape_multi_head(self, h_t, h_a):
        from cmb.fusion.cross_modal_attention import MultiHeadCrossModalAttention
        mhcma = MultiHeadCrossModalAttention(embed_dim=D, num_heads=NUM_HEADS)
        out = mhcma(h_t, h_a)
        assert out.shape == (BATCH, L_T, D)

    def test_asymmetric_sequence_lengths(self, h_t, h_a, h_v):
        """CMA(H_T, H_A) output rows = L_T even if L_A ≠ L_T."""
        from cmb.fusion.cross_modal_attention import MultiHeadCrossModalAttention
        mhcma = MultiHeadCrossModalAttention(embed_dim=D, num_heads=NUM_HEADS)
        out = mhcma(h_t, h_v)
        assert out.shape == (BATCH, L_T, D)

    def test_key_padding_mask(self, h_t, h_a):
        from cmb.fusion.cross_modal_attention import MultiHeadCrossModalAttention
        mhcma = MultiHeadCrossModalAttention(embed_dim=D, num_heads=NUM_HEADS)
        mask = torch.zeros(BATCH, L_A, dtype=torch.bool)
        mask[:, -4:] = True  # Mask last 4 positions
        out = mhcma(h_t, h_a, key_padding_mask=mask)
        assert out.shape == (BATCH, L_T, D)
        assert not torch.isnan(out).any(), "NaN detected with padding mask"


# ── ConceptBindingModule ──────────────────────────────────────────────────────

class TestConceptBindingModule:
    def test_output_shape(self, h_t, h_a, h_v):
        from cmb.fusion.concept_binding import ConceptBindingModule
        cmb = ConceptBindingModule(embed_dim=D, num_heads=NUM_HEADS)
        out = cmb(h_t, h_a, h_v)
        assert out.shape == (BATCH, D * 3), f"Expected {(BATCH, D*3)}, got {out.shape}"

    def test_no_nan(self, h_t, h_a, h_v):
        from cmb.fusion.concept_binding import ConceptBindingModule
        cmb = ConceptBindingModule(embed_dim=D, num_heads=NUM_HEADS)
        out = cmb(h_t, h_a, h_v)
        assert not torch.isnan(out).any()

    def test_zero_modality_still_runs(self, h_t, h_a, h_v):
        """If a modality is zeroed (dropout), forward should not crash."""
        from cmb.fusion.concept_binding import ConceptBindingModule
        cmb = ConceptBindingModule(embed_dim=D, num_heads=NUM_HEADS)
        out = cmb(torch.zeros_like(h_t), h_a, h_v)
        assert out.shape == (BATCH, D * 3)


# ── Modality Dropout ──────────────────────────────────────────────────────────

class TestModalityDropout:
    def _make_model(self):
        from cmb.model import CMBModel
        # Minimal model with tiny encoders (no transformer to speed up tests)
        return CMBModel(
            audio_input_dim=40,
            visual_input_dim=64,
            embed_dim=D,
            num_heads=NUM_HEADS,
            num_classes=NUM_CLASSES,
            modality_dropout_p=0.5,
        )

    def test_at_least_one_modality_active(self):
        """_modality_dropout must keep at least one modality active."""
        import torch
        model = self._make_model()
        model.train()
        H = torch.randn(BATCH, 10, D)
        for _ in range(50):
            r_T, r_A, r_V = model._modality_dropout(H.clone(), H.clone(), H.clone())
            # At least one should be non-zero
            norms = [r_T.norm(), r_A.norm(), r_V.norm()]
            assert any(n > 0 for n in norms), "All modalities were dropped!"


# ── Losses ────────────────────────────────────────────────────────────────────

class TestLosses:
    def test_classification_loss(self):
        from cmb.utils.losses import AnxietySeverityLoss
        loss_fn = AnxietySeverityLoss(task="classification")
        logits = torch.randn(BATCH, NUM_CLASSES)
        targets = torch.randint(0, NUM_CLASSES, (BATCH,))
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0

    def test_regression_loss(self):
        from cmb.utils.losses import AnxietySeverityLoss
        loss_fn = AnxietySeverityLoss(task="regression")
        preds = torch.randn(BATCH, 1)
        targets = torch.randn(BATCH)
        loss = loss_fn(preds, targets)
        assert loss.item() >= 0

    def test_twd_loss_delta_zero(self):
        from cmb.utils.losses import TWDLoss
        loss_fn = TWDLoss(delta=0.0)
        logits = torch.randn(BATCH, NUM_CLASSES)
        targets = torch.randint(0, NUM_CLASSES, (BATCH,))
        loss = loss_fn(logits, targets)
        assert loss.item() >= 0


# ── Metrics ───────────────────────────────────────────────────────────────────

class TestMetrics:
    def _dummy_data(self, n=20):
        true = np.random.randint(0, 2, n)
        conf = np.random.dirichlet(np.ones(3), n)
        pred = conf.argmax(axis=1)
        return true, pred, conf

    def test_ar_range(self):
        from cmb.utils.metrics import compute_ar, assign_decision_regions
        true, pred, conf = self._dummy_data()
        regions = assign_decision_regions(conf, num_classes=3)
        ar = compute_ar(true, regions)
        assert 0.0 <= ar <= 1.0

    def test_cer_range(self):
        from cmb.utils.metrics import compute_cer, assign_decision_regions
        true, pred, conf = self._dummy_data()
        regions = assign_decision_regions(conf, num_classes=3)
        cer = compute_cer(true, regions)
        assert 0.0 <= cer <= 1.0

    def test_srcc_perfect(self):
        from cmb.utils.metrics import compute_srcc
        scores = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert compute_srcc(scores, scores) == pytest.approx(1.0)

    def test_evaluate_full(self):
        from cmb.utils.metrics import evaluate_full
        n = 30
        true = np.random.randint(0, NUM_CLASSES, n)
        pred = np.random.randint(0, NUM_CLASSES, n)
        conf = np.random.dirichlet(np.ones(NUM_CLASSES), n)
        metrics = evaluate_full(true, pred, conf, num_classes=NUM_CLASSES)
        for key in ["ar", "cer", "f1", "precision", "recall", "accuracy"]:
            assert key in metrics
