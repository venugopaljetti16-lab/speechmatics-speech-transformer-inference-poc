# Speech Transformer Inference POC

**Transformer-based speech processing with KV-caching and dynamic batching — Speechmatics-inspired.**

A proof-of-concept implementation demonstrating the core ML engineering concepts behind production speech AI systems: transformer encoder architectures for audio features, KV-cache for efficient inference, and dynamic batching for high-throughput model serving.

---

## What This Demonstrates

| Concept | Implementation |
|---|---|
| **Transformer architecture** | Multi-head attention with positional encoding for audio feature sequences |
| **KV-caching** | Key-value cache for incremental decoding — reduces latency on repeat/streaming contexts |
| **Distributed-ready design** | Modular encoder layers composable for distributed training pipelines |
| **Dynamic batching** | Request queue server batching variable-length inputs for high-throughput serving |
| **Inference optimisation** | Latency benchmarking across batch sizes, cache vs. no-cache comparison |
| **Evaluation harness** | Latency (p50/p95/p99), throughput (req/s), accuracy, and KV-cache speedup factor |
| **Reproducible experiments** | Docker packaging + deterministic seeding |

---

## Architecture

```
Audio Features (B, T, 80)
        │
        ▼
   Input Projection ──► (B, T, 256)
        │
        ▼
Positional Encoding
        │
        ▼
TransformerEncoderLayer × 4
  ├── MultiHeadAttention (8 heads, KV-cache enabled)
  ├── LayerNorm + Residual
  └── FeedForward (GELU, 512 hidden) + LayerNorm + Residual
        │
        ▼
   LayerNorm ──► Mean Pool (B, 256)
        │
        ▼
 Classification Head ──► Logits (B, 10)
```

**KV-Cache Inference:**
```
Base frames ──► Encoder ──► cache[K,V per layer]
                                     │
New frame ──► Encoder(kv_cache) ──► Updated cache + logits
(only new frame projected, cached K,V reused)
```

**Dynamic Batching:**
```
Request 1 ───┐
Request 2 ───┤ Queue ──► Batch when max_size reached or wait_ms elapsed
Request N ───┘           └──► Padded batch ──► Model ──► Dispatch results
```

---

## Control Parameters

| Parameter | Default | Description |
|---|---|---|
| `AUDIO_FEAT_DIM` | 80 | Mel-spectrogram bins |
| `HIDDEN_DIM` | 256 | Transformer hidden size |
| `NUM_HEADS` | 8 | Attention heads |
| `NUM_LAYERS` | 4 | Encoder layers |
| `FF_DIM` | 512 | Feed-forward expansion |
| `MAX_SEQ_LEN` | 200 | Maximum input frames |
| `max_batch_size` | 16 | Dynamic batching server |
| `max_wait_ms` | 20 | Max batch accumulation time |

---

## Evaluation Metrics

| Metric | What It Measures |
|---|---|
| **Latency (p50/p95/p99)** | Per-request inference time distribution |
| **KV-cache speedup** | Full-sequence vs. incremental decode time ratio |
| **Throughput** | Requests/second at different batch sizes |
| **Accuracy** | Classification correctness on synthetic labeled data |

---

## Quickstart

```bash
pip install -r requirements.txt

# Full demo: train + KV-cache demo + server demo + evaluate
python app.py

# Train only
python app.py --train --epochs 50

# Train and run full evaluation
python app.py --train --evaluate

# Run tests
pytest tests/ -v
```

---

## Docker

```bash
docker build -t speechmatics-inference-poc .
docker run --rm speechmatics-inference-poc python app.py --train --evaluate
```

---

## Extending to Distributed Training

The `SpeechTransformerEncoder` is composable — to extend for distributed training:
1. Wrap `SpeechClassifier` with `torch.nn.parallel.DistributedDataParallel`
2. Use `torch.distributed.init_process_group` for multi-GPU coordination
3. Apply gradient checkpointing on `TransformerEncoderLayerWithCache` for memory efficiency
4. Add flash attention via `torch.nn.functional.scaled_dot_product_attention` as a drop-in for `MultiHeadAttentionWithKVCache`

---

## Author

Venu Gopal Jetti | [LinkedIn](https://www.linkedin.com/in/venu-gopal-jetti-6a412124b/) | [GitHub](https://github.com/venugopaljetti16-lab)
