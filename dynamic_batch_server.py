"""
Dynamic batching server for the SpeechClassifier model.

Demonstrates:
- Request queuing with configurable max batch size and max wait time
- Variable-length sequence padding for batched inference
- Throughput and latency measurement per batch
"""

import time
import queue
import threading
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Optional
from model import SpeechClassifier, AUDIO_FEAT_DIM, NUM_CLASSES, HIDDEN_DIM, NUM_LAYERS, NUM_HEADS, FF_DIM


@dataclass
class InferenceRequest:
    audio_features: torch.Tensor  # (T, AUDIO_FEAT_DIM) — single sample
    result_queue: queue.Queue = field(default_factory=queue.Queue)
    submit_time: float = field(default_factory=time.perf_counter)


@dataclass
class BatchResult:
    logits: torch.Tensor          # (B, NUM_CLASSES)
    latency_ms: float             # batch processing latency
    batch_size: int
    max_seq_len: int              # padded sequence length used


class DynamicBatchServer:
    """
    Simulates a dynamic batching inference server.

    Requests are queued and processed in batches when either:
    - The batch reaches max_batch_size, OR
    - max_wait_ms has elapsed since the first queued request

    This pattern is standard in production model serving (Triton, TorchServe, etc.)
    """

    def __init__(
        self,
        model: SpeechClassifier,
        max_batch_size: int = 16,
        max_wait_ms: float = 20.0,
    ):
        self.model = model
        self.model.eval()
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms / 1000.0  # convert to seconds

        self._request_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)

        self.stats = {
            "total_requests": 0,
            "total_batches": 0,
            "total_latency_ms": 0.0,
            "batch_size_distribution": {},
        }

    def start(self):
        self._worker_thread.start()

    def stop(self):
        self._stop_event.set()
        self._worker_thread.join(timeout=2.0)

    def submit(self, audio_features: torch.Tensor) -> torch.Tensor:
        """
        Submit a single inference request. Blocks until result is ready.

        Args:
            audio_features: (T, AUDIO_FEAT_DIM) tensor

        Returns:
            logits: (NUM_CLASSES,) tensor
        """
        req = InferenceRequest(audio_features=audio_features)
        self._request_queue.put(req)
        result = req.result_queue.get(timeout=5.0)
        return result

    def _collect_batch(self) -> List[InferenceRequest]:
        """Collect requests up to max_batch_size, waiting at most max_wait_ms."""
        batch = []
        deadline = None

        while len(batch) < self.max_batch_size:
            now = time.perf_counter()
            if deadline is None:
                # Block until we have at least one request
                try:
                    req = self._request_queue.get(timeout=0.05)
                    batch.append(req)
                    deadline = time.perf_counter() + self.max_wait_ms
                except queue.Empty:
                    if self._stop_event.is_set():
                        break
                    continue
            else:
                remaining = deadline - now
                if remaining <= 0:
                    break
                try:
                    req = self._request_queue.get(timeout=min(remaining, 0.005))
                    batch.append(req)
                except queue.Empty:
                    break

        return batch

    def _pad_batch(self, requests: List[InferenceRequest]) -> torch.Tensor:
        """Pad variable-length sequences to max length in batch."""
        max_len = max(r.audio_features.shape[0] for r in requests)
        padded = []
        for r in requests:
            feat = r.audio_features
            pad_len = max_len - feat.shape[0]
            if pad_len > 0:
                feat = F.pad(feat, (0, 0, 0, pad_len))  # pad along time dim
            padded.append(feat)
        return torch.stack(padded, dim=0)  # (B, T, AUDIO_FEAT_DIM)

    def _worker_loop(self):
        """Continuous batch processing loop."""
        while not self._stop_event.is_set():
            batch = self._collect_batch()
            if not batch:
                continue

            padded = self._pad_batch(batch)
            start = time.perf_counter()
            with torch.no_grad():
                logits, _ = self.model(padded)
            latency_ms = (time.perf_counter() - start) * 1000.0

            # Dispatch results
            for i, req in enumerate(batch):
                req.result_queue.put(logits[i].detach())

            # Update stats
            bs = len(batch)
            self.stats["total_requests"] += bs
            self.stats["total_batches"] += 1
            self.stats["total_latency_ms"] += latency_ms
            self.stats["batch_size_distribution"][bs] = (
                self.stats["batch_size_distribution"].get(bs, 0) + 1
            )

    def get_stats(self) -> dict:
        stats = dict(self.stats)
        if stats["total_batches"] > 0:
            stats["avg_batch_latency_ms"] = stats["total_latency_ms"] / stats["total_batches"]
            stats["avg_batch_size"] = stats["total_requests"] / stats["total_batches"]
        return stats
