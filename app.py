"""
Speech Transformer Inference POC — CLI entry point.

Usage:
    python app.py                          # full demo: train + evaluate
    python app.py --train --epochs 50      # train only
    python app.py --train --evaluate       # train then run full evaluation
    python app.py --train --demo-server    # train then demo dynamic batch server
"""

import argparse
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim

from model import (
    SpeechClassifier,
    AUDIO_FEAT_DIM, HIDDEN_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM, NUM_CLASSES,
)
from sample_data import synthetic_audio_batch, synthetic_labels, variable_length_samples
from evaluate import run_full_evaluation


def train(model: SpeechClassifier, epochs: int = 30, batch_size: int = 32, lr: float = 1e-3):
    """Train the model on synthetic audio data."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()

    print(f"Training SpeechClassifier for {epochs} epochs (batch_size={batch_size})...")
    for epoch in range(1, epochs + 1):
        audio = synthetic_audio_batch(batch_size, seq_len=50)
        labels = synthetic_labels(batch_size)

        optimizer.zero_grad()
        logits, _ = model(audio)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            acc = (logits.detach().argmax(dim=-1) == labels).float().mean().item()
            print(f"  Epoch {epoch:3d}/{epochs} | loss={loss.item():.4f} | train_acc={acc:.3f}")

    model.eval()
    print("Training complete.")
    return model


def demo_kv_cache(model: SpeechClassifier):
    """Quick demo: compare single-pass vs. incremental KV-cache inference."""
    print("\n--- KV-Cache Demo ---")
    model.eval()
    with torch.no_grad():
        # Full sequence
        x_full = torch.randn(1, 50, AUDIO_FEAT_DIM)
        t0 = time.perf_counter()
        logits_full, _ = model(x_full, use_cache=False)
        t_full = (time.perf_counter() - t0) * 1000

        # Incremental (40 base frames + 10 new frames with cache)
        x_base = x_full[:, :40, :]
        t0 = time.perf_counter()
        _, kv_cache = model(x_base, use_cache=True)
        for i in range(10):
            x_new = x_full[:, 40 + i : 41 + i, :]
            _, kv_cache = model(x_new, kv_cache=kv_cache, use_cache=True)
        t_cached = (time.perf_counter() - t0) * 1000

    print(f"  Full-sequence inference:    {t_full:.2f} ms")
    print(f"  Incremental (KV-cached):    {t_cached:.2f} ms")
    speedup = t_full / t_cached if t_cached > 0 else 1.0
    print(f"  KV-cache speedup factor:    {speedup:.2f}x")


def demo_dynamic_batching(model: SpeechClassifier):
    """Demo: submit variable-length requests to the dynamic batch server."""
    from dynamic_batch_server import DynamicBatchServer

    print("\n--- Dynamic Batching Server Demo ---")
    server = DynamicBatchServer(model, max_batch_size=8, max_wait_ms=15.0)
    server.start()

    samples = variable_length_samples(20, min_len=20, max_len=80, seed=42)
    import threading

    results = []
    lock = threading.Lock()

    def submit_request(feat):
        logits = server.submit(feat)
        pred = logits.argmax().item()
        with lock:
            results.append(pred)

    threads = [threading.Thread(target=submit_request, args=(s,)) for s in samples]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    total_ms = (time.perf_counter() - t0) * 1000

    server.stop()
    stats = server.get_stats()

    print(f"  Submitted {len(samples)} variable-length requests")
    print(f"  Total wall time: {total_ms:.1f} ms")
    print(f"  Batches processed: {stats['total_batches']}")
    if "avg_batch_size" in stats:
        print(f"  Avg batch size: {stats['avg_batch_size']:.1f}")
    if "avg_batch_latency_ms" in stats:
        print(f"  Avg batch latency: {stats['avg_batch_latency_ms']:.2f} ms")
    print(f"  Batch size distribution: {dict(sorted(stats['batch_size_distribution'].items()))}")


def main():
    parser = argparse.ArgumentParser(description="Speech Transformer Inference POC")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--evaluate", action="store_true", help="Run full evaluation suite")
    parser.add_argument("--demo-server", action="store_true", help="Demo dynamic batching server")
    parser.add_argument("--demo-cache", action="store_true", help="Demo KV-cache speedup")
    args = parser.parse_args()

    # Default: run full demo
    if not any([args.train, args.evaluate, args.demo_server, args.demo_cache]):
        args.train = True
        args.evaluate = True
        args.demo_cache = True
        args.demo_server = True

    model = SpeechClassifier(
        audio_feat_dim=AUDIO_FEAT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        ff_dim=FF_DIM,
        num_classes=NUM_CLASSES,
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    if args.train:
        model = train(model, epochs=args.epochs)

    if args.demo_cache:
        demo_kv_cache(model)

    if args.demo_server:
        demo_dynamic_batching(model)

    if args.evaluate:
        print("\n--- Full Evaluation Suite ---")
        results = run_full_evaluation(model)

        print("\nLatency (no cache):")
        lnc = results["latency_no_cache"]
        print(f"  mean={lnc['mean_ms']:.2f}ms  p50={lnc['p50_ms']:.2f}ms  p95={lnc['p95_ms']:.2f}ms  p99={lnc['p99_ms']:.2f}ms")

        print("Latency (with KV-cache):")
        lwc = results["latency_with_cache"]
        print(f"  mean={lwc['mean_ms']:.2f}ms  p50={lwc['p50_ms']:.2f}ms  p95={lwc['p95_ms']:.2f}ms  p99={lwc['p99_ms']:.2f}ms")

        kv = results["kv_cache_speedup"]
        print(f"KV-cache speedup: {kv['speedup_factor']}x  (full={kv['mean_full_ms']:.2f}ms vs cached={kv['mean_cached_ms']:.2f}ms)")

        print("Throughput by batch size:")
        for bs, stats in sorted(results["throughput_by_batch_size"].items()):
            print(f"  batch={bs:2d}: {stats['throughput_req_per_sec']:.0f} req/s  latency={stats['mean_batch_latency_ms']:.2f}ms")

        acc = results["accuracy"]
        print(f"Accuracy: {acc['accuracy']:.4f}  ({acc['correct']}/{acc['total']} correct, {acc['num_classes']} classes)")

        with open("evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("\nFull results saved to evaluation_results.json")


if __name__ == "__main__":
    main()
