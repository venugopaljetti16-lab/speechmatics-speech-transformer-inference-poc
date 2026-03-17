"""
Tests for the Speech Transformer Inference POC.
Covers model forward pass, KV-caching, dynamic batching, and evaluation metrics.
"""

import pytest
import torch
from model import (
    SpeechClassifier, SpeechTransformerEncoder, PositionalEncoding,
    AUDIO_FEAT_DIM, HIDDEN_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM, NUM_CLASSES, MAX_SEQ_LEN,
)
from sample_data import synthetic_audio_batch, synthetic_labels, variable_length_samples, AUDIO_CLASSES
from evaluate import (
    benchmark_single_latency, benchmark_kv_cache_speedup,
    benchmark_throughput, evaluate_accuracy,
)


@pytest.fixture
def model():
    return SpeechClassifier(
        audio_feat_dim=AUDIO_FEAT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        num_classes=NUM_CLASSES,
    )


@pytest.fixture
def audio_batch():
    return synthetic_audio_batch(batch_size=8, seq_len=50, seed=42)


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------

class TestModel:
    def test_forward_output_shape(self, model, audio_batch):
        logits, caches = model(audio_batch)
        assert logits.shape == (8, NUM_CLASSES), f"Expected (8, {NUM_CLASSES}), got {logits.shape}"
        assert caches is None, "No cache returned when use_cache=False"

    def test_forward_with_kv_cache(self, model, audio_batch):
        logits, caches = model(audio_batch, use_cache=True)
        assert logits.shape == (8, NUM_CLASSES)
        assert caches is not None, "KV-cache should be returned when use_cache=True"
        assert len(caches) == NUM_LAYERS, f"Expected {NUM_LAYERS} layer caches, got {len(caches)}"
        for i, cache in enumerate(caches):
            assert "k" in cache and "v" in cache, f"Layer {i} cache missing k or v"

    def test_incremental_kv_cache_output(self, model):
        """Incremental cached inference should produce consistent logit shapes."""
        model.eval()
        with torch.no_grad():
            x_base = torch.randn(1, 30, AUDIO_FEAT_DIM)
            logits_base, kv_cache = model(x_base, use_cache=True)
            assert logits_base.shape == (1, NUM_CLASSES)

            x_new = torch.randn(1, 5, AUDIO_FEAT_DIM)
            logits_new, kv_cache2 = model(x_new, kv_cache=kv_cache, use_cache=True)
            assert logits_new.shape == (1, NUM_CLASSES)
            assert len(kv_cache2) == NUM_LAYERS

    def test_kv_cache_grows_on_incremental_decode(self, model):
        """KV-cache key size should grow as new frames are processed."""
        model.eval()
        with torch.no_grad():
            x1 = torch.randn(1, 10, AUDIO_FEAT_DIM)
            _, cache1 = model(x1, use_cache=True)
            k1_size = cache1[0]["k"].shape[2]  # cached sequence length in layer 0

            x2 = torch.randn(1, 5, AUDIO_FEAT_DIM)
            _, cache2 = model(x2, kv_cache=cache1, use_cache=True)
            k2_size = cache2[0]["k"].shape[2]

            assert k2_size == k1_size + 5, f"Cache should grow by 5, got {k2_size - k1_size}"

    def test_output_is_finite(self, model, audio_batch):
        logits, _ = model(audio_batch)
        assert torch.isfinite(logits).all(), "Logits contain NaN or Inf"

    def test_batch_size_1(self, model):
        x = synthetic_audio_batch(1, seq_len=30, seed=0)
        logits, _ = model(x)
        assert logits.shape == (1, NUM_CLASSES)


# ---------------------------------------------------------------------------
# Positional encoding tests
# ---------------------------------------------------------------------------

class TestPositionalEncoding:
    def test_output_shape_preserved(self):
        pe = PositionalEncoding(d_model=HIDDEN_DIM)
        x = torch.randn(4, 50, HIDDEN_DIM)
        out = pe(x)
        assert out.shape == x.shape

    def test_different_positions_differ(self):
        pe = PositionalEncoding(d_model=HIDDEN_DIM, dropout=0.0)
        x = torch.zeros(1, 10, HIDDEN_DIM)
        out = pe(x)
        # Positional encodings at different positions should differ
        assert not torch.allclose(out[0, 0, :], out[0, 1, :]), "Adjacent positions should have different encodings"


# ---------------------------------------------------------------------------
# Sample data tests
# ---------------------------------------------------------------------------

class TestSampleData:
    def test_audio_batch_shape(self):
        batch = synthetic_audio_batch(16, seq_len=50, seed=42)
        assert batch.shape == (16, 50, AUDIO_FEAT_DIM)

    def test_labels_shape_and_range(self):
        labels = synthetic_labels(32, seed=0)
        assert labels.shape == (32,)
        assert (labels >= 0).all() and (labels < NUM_CLASSES).all()

    def test_audio_classes_count(self):
        assert len(AUDIO_CLASSES) == NUM_CLASSES, f"Expected {NUM_CLASSES} audio classes, got {len(AUDIO_CLASSES)}"

    def test_variable_length_samples(self):
        samples = variable_length_samples(10, min_len=20, max_len=80, seed=7)
        assert len(samples) == 10
        for s in samples:
            assert s.shape[1] == AUDIO_FEAT_DIM
            assert 20 <= s.shape[0] <= 80


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------

class TestEvaluation:
    def test_latency_benchmark_keys(self, model):
        result = benchmark_single_latency(model, seq_len=20, num_runs=5)
        for key in ["mean_ms", "p50_ms", "p95_ms", "p99_ms"]:
            assert key in result
            assert result[key] >= 0.0

    def test_kv_cache_speedup_positive(self, model):
        result = benchmark_kv_cache_speedup(model, base_seq_len=20, incremental_steps=5, num_runs=5)
        assert result["speedup_factor"] > 0.0
        assert result["mean_full_ms"] >= 0.0
        assert result["mean_cached_ms"] >= 0.0

    def test_throughput_all_batch_sizes(self, model):
        result = benchmark_throughput(model, batch_sizes=[1, 4], seq_len=20, num_batches=5)
        assert 1 in result and 4 in result
        for bs, stats in result.items():
            assert stats["throughput_req_per_sec"] >= 0.0
            assert stats["mean_batch_latency_ms"] >= 0.0

    def test_throughput_increases_with_batch(self, model):
        """Larger batches should yield higher throughput (requests/sec)."""
        result = benchmark_throughput(model, batch_sizes=[1, 8], seq_len=20, num_batches=10)
        assert result[8]["throughput_req_per_sec"] > result[1]["throughput_req_per_sec"], \
            "Throughput should increase with batch size"

    def test_accuracy_in_valid_range(self, model):
        result = evaluate_accuracy(model, num_samples=50, seq_len=30, seed=42)
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["total"] == 50
        assert result["correct"] <= 50


# ---------------------------------------------------------------------------
# End-to-end integration test
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_train_then_evaluate(self, model):
        """Brief training followed by evaluation — no exceptions."""
        import torch.optim as optim
        import torch.nn as nn

        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        model.train()
        for _ in range(5):
            audio = synthetic_audio_batch(16, seq_len=30)
            labels = synthetic_labels(16)
            logits, _ = model(audio)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        model.eval()
        result = evaluate_accuracy(model, num_samples=20, seq_len=30, seed=0)
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_kv_cache_incremental_matches_full_shape(self, model):
        """Full-sequence and incremental decoding should yield same output shape."""
        model.eval()
        with torch.no_grad():
            x = torch.randn(2, 20, AUDIO_FEAT_DIM)
            logits_full, _ = model(x, use_cache=False)

            x1 = x[:, :10, :]
            logits_base, cache = model(x1, use_cache=True)
            x2 = x[:, 10:, :]
            logits_incr, _ = model(x2, kv_cache=cache, use_cache=True)

        assert logits_full.shape == logits_incr.shape == (2, NUM_CLASSES)
