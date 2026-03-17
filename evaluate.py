"""
Evaluation harness for the SpeechClassifier inference pipeline.

Measures:
- Inference latency (single-request, no cache vs. with KV-cache)
- Throughput (requests/second via dynamic batching server)
- Classification accuracy on synthetic data
- KV-cache speedup factor
"""

import time
import torch
import numpy as np
from typing import List, Tuple, Dict
from model import (
    SpeechClassifier,
    AUDIO_FEAT_DIM, NUM_CLASSES, HIDDEN_DIM, NUM_LAYERS, NUM_HEADS, FF_DIM, MAX_SEQ_LEN,
)
from sample_data import synthetic_audio_batch, synthetic_labels, AUDIO_CLASSES


# ---------------------------------------------------------------------------
# Latency benchmarks
# ---------------------------------------------------------------------------

def benchmark_single_latency(
    model: SpeechClassifier,
    seq_len: int = 50,
    num_runs: int = 50,
    use_cache: bool = False,
) -> Dict[str, float]:
    """
    Measure per-request inference latency (mean, p50, p95, p99).

    Args:
        model: SpeechClassifier
        seq_len: number of time frames in the audio input
        num_runs: number of repeated inference calls
        use_cache: whether to run with KV-cache enabled

    Returns:
        dict with latency statistics in milliseconds
    """
    model.eval()
    latencies = []

    with torch.no_grad():
        for _ in range(num_runs):
            x = torch.randn(1, seq_len, AUDIO_FEAT_DIM)
            start = time.perf_counter()
            _, _ = model(x, use_cache=use_cache)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

    latencies = sorted(latencies)
    return {
        "mean_ms": float(np.mean(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "num_runs": num_runs,
        "seq_len": seq_len,
        "use_cache": use_cache,
    }


def benchmark_kv_cache_speedup(
    model: SpeechClassifier,
    base_seq_len: int = 40,
    incremental_steps: int = 10,
    num_runs: int = 30,
) -> Dict[str, float]:
    """
    Compare latency of processing a full sequence vs. incremental (cached) inference.

    In the cached path, the base_seq_len frames are processed once, then
    each additional frame is processed incrementally using the KV-cache.
    This simulates streaming ASR where new audio frames arrive one at a time.
    """
    model.eval()

    # Full sequence latency (no cache)
    full_latencies = []
    total_len = base_seq_len + incremental_steps
    with torch.no_grad():
        for _ in range(num_runs):
            x = torch.randn(1, total_len, AUDIO_FEAT_DIM)
            t0 = time.perf_counter()
            model(x, use_cache=False)
            full_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Incremental (KV-cached) latency — base + each new frame
    cached_latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            x_base = torch.randn(1, base_seq_len, AUDIO_FEAT_DIM)
            t0 = time.perf_counter()
            _, kv_cache = model(x_base, use_cache=True)
            for _ in range(incremental_steps):
                x_new = torch.randn(1, 1, AUDIO_FEAT_DIM)
                _, kv_cache = model(x_new, kv_cache=kv_cache, use_cache=True)
            cached_latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_full = float(np.mean(full_latencies))
    mean_cached = float(np.mean(cached_latencies))
    speedup = mean_full / mean_cached if mean_cached > 0 else 1.0

    return {
        "mean_full_ms": mean_full,
        "mean_cached_ms": mean_cached,
        "speedup_factor": round(speedup, 3),
        "base_seq_len": base_seq_len,
        "incremental_steps": incremental_steps,
        "num_runs": num_runs,
    }


# ---------------------------------------------------------------------------
# Throughput benchmark
# ---------------------------------------------------------------------------

def benchmark_throughput(
    model: SpeechClassifier,
    batch_sizes: List[int] = (1, 4, 8, 16),
    seq_len: int = 50,
    num_batches: int = 20,
) -> Dict[int, Dict[str, float]]:
    """
    Measure requests-per-second throughput at different batch sizes.
    Simulates the effect of dynamic batching on overall serving capacity.
    """
    model.eval()
    results = {}

    with torch.no_grad():
        for bs in batch_sizes:
            latencies = []
            for _ in range(num_batches):
                x = torch.randn(bs, seq_len, AUDIO_FEAT_DIM)
                t0 = time.perf_counter()
                model(x)
                latencies.append((time.perf_counter() - t0) * 1000.0)

            mean_lat = float(np.mean(latencies))
            throughput = (bs * 1000.0) / mean_lat if mean_lat > 0 else 0.0
            results[bs] = {
                "mean_batch_latency_ms": mean_lat,
                "throughput_req_per_sec": round(throughput, 1),
            }

    return results


# ---------------------------------------------------------------------------
# Accuracy evaluation
# ---------------------------------------------------------------------------

def evaluate_accuracy(
    model: SpeechClassifier,
    num_samples: int = 200,
    seq_len: int = 50,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Evaluate classification accuracy on synthetic labeled data.
    Accuracy measures the model's ability to discriminate between classes
    based on control-signal-encoded audio features.
    """
    model.eval()
    correct = 0

    with torch.no_grad():
        audio_batch = synthetic_audio_batch(num_samples, seq_len=seq_len, seed=seed)
        labels = synthetic_labels(num_samples, seed=seed)
        logits, _ = model(audio_batch)
        preds = logits.argmax(dim=-1)
        correct = (preds == labels).sum().item()

    accuracy = correct / num_samples
    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": num_samples,
        "num_classes": NUM_CLASSES,
    }


# ---------------------------------------------------------------------------
# Full evaluation suite
# ---------------------------------------------------------------------------

def run_full_evaluation(model: SpeechClassifier) -> Dict:
    """Run the complete evaluation suite and return all metrics."""
    print("Running inference latency benchmark (no cache)...")
    latency_no_cache = benchmark_single_latency(model, seq_len=50, num_runs=50, use_cache=False)

    print("Running inference latency benchmark (with KV-cache)...")
    latency_with_cache = benchmark_single_latency(model, seq_len=50, num_runs=50, use_cache=True)

    print("Running KV-cache speedup benchmark...")
    kv_speedup = benchmark_kv_cache_speedup(model, base_seq_len=40, incremental_steps=10, num_runs=30)

    print("Running dynamic batching throughput benchmark...")
    throughput = benchmark_throughput(model, batch_sizes=[1, 4, 8, 16], seq_len=50, num_batches=20)

    print("Evaluating classification accuracy...")
    accuracy = evaluate_accuracy(model, num_samples=200, seq_len=50, seed=42)

    return {
        "latency_no_cache": latency_no_cache,
        "latency_with_cache": latency_with_cache,
        "kv_cache_speedup": kv_speedup,
        "throughput_by_batch_size": throughput,
        "accuracy": accuracy,
    }
