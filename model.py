"""
Speech-aware Transformer encoder with KV-caching for efficient inference.

Demonstrates:
- Multi-head attention with positional encoding for audio feature sequences
- KV-cache implementation for efficient autoregressive / incremental decoding
- Modular decoder head for audio classification tasks
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict

AUDIO_FEAT_DIM = 80   # Mel-spectrogram feature dimension (standard 80-bin)
HIDDEN_DIM = 256       # Transformer hidden dimension
NUM_HEADS = 8          # Number of attention heads
NUM_LAYERS = 4         # Number of transformer encoder layers
FF_DIM = 512           # Feed-forward hidden dimension
NUM_CLASSES = 10       # Audio classification targets (e.g., command words)
MAX_SEQ_LEN = 200      # Maximum input sequence length


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for variable-length audio sequences."""

    def __init__(self, d_model: int, max_len: int = MAX_SEQ_LEN, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttentionWithKVCache(nn.Module):
    """
    Multi-head attention that supports optional KV-cache for incremental decoding.

    In cached mode, keys and values from previous steps are stored and reused,
    so only the new query needs to be projected — this is the core of KV-caching.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

        self.scale = math.sqrt(self.head_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq, d_model) -> (batch, heads, seq, head_dim)
        B, S, D = x.shape
        return x.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: Optional[Dict[str, torch.Tensor]] = None,
        use_cache: bool = False,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """
        Args:
            query: (B, S_q, D)
            key:   (B, S_k, D)
            value: (B, S_v, D)
            kv_cache: dict with 'k' and 'v' tensors from previous step
            use_cache: if True, concatenate and return updated cache
            mask: optional attention mask

        Returns:
            output: (B, S_q, D)
            updated_kv_cache (or None if use_cache=False)
        """
        Q = self._split_heads(self.q_proj(query))
        K = self._split_heads(self.k_proj(key))
        V = self._split_heads(self.v_proj(value))

        # KV-cache: append current K,V to cached K,V
        new_cache = None
        if use_cache:
            if kv_cache is not None:
                K = torch.cat([kv_cache["k"], K], dim=2)  # (B, H, cached+new, head_dim)
                V = torch.cat([kv_cache["v"], V], dim=2)
            new_cache = {"k": K.detach(), "v": V.detach()}

        # Scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, H, S_q, S_k)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, V)  # (B, H, S_q, head_dim)
        # Merge heads
        B, H, S, D = context.shape
        context = context.transpose(1, 2).contiguous().view(B, S, H * D)
        output = self.out_proj(context)

        return output, new_cache


class TransformerEncoderLayerWithCache(nn.Module):
    """Transformer encoder layer with KV-cache support."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttentionWithKVCache(d_model, num_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Dict] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict]]:
        # Self-attention with pre-norm
        residual = x
        x = self.norm1(x)
        attn_out, new_cache = self.self_attn(x, x, x, kv_cache=kv_cache, use_cache=use_cache)
        x = residual + self.dropout(attn_out)

        # Feed-forward with pre-norm
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, new_cache


class SpeechTransformerEncoder(nn.Module):
    """
    Speech-aware transformer encoder.
    Input: Mel-spectrogram features (B, T, AUDIO_FEAT_DIM)
    Output: Sequence representations (B, T, HIDDEN_DIM)

    KV-cache usage:
        pass use_cache=True and optionally kv_cache (list of layer caches)
        to enable incremental decoding.
    """

    def __init__(
        self,
        audio_feat_dim: int = AUDIO_FEAT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        ff_dim: int = FF_DIM,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(audio_feat_dim, hidden_dim)
        self.pos_encoding = PositionalEncoding(hidden_dim, dropout=dropout)
        self.layers = nn.ModuleList(
            [TransformerEncoderLayerWithCache(hidden_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[list] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Args:
            x: (B, T, audio_feat_dim) — mel-spectrogram frames
            kv_cache: list of per-layer caches (or None for fresh inference)
            use_cache: enable KV-caching for incremental decoding

        Returns:
            encoded: (B, T, hidden_dim)
            new_kv_caches: list of updated per-layer caches (or None)
        """
        x = self.input_proj(x)
        x = self.pos_encoding(x)

        new_caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            layer_cache = kv_cache[i] if (kv_cache is not None and i < len(kv_cache)) else None
            x, new_cache = layer(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache:
                new_caches.append(new_cache)

        x = self.norm(x)
        return x, new_caches


class SpeechClassifier(nn.Module):
    """
    Full speech classification model: encoder + pooling + classification head.
    Suitable for short-utterance classification (e.g., keyword spotting, command detection).
    """

    def __init__(
        self,
        audio_feat_dim: int = AUDIO_FEAT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_heads: int = NUM_HEADS,
        num_layers: int = NUM_LAYERS,
        ff_dim: int = FF_DIM,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = SpeechTransformerEncoder(
            audio_feat_dim, hidden_dim, num_heads, num_layers, ff_dim, dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[list] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Returns:
            logits: (B, num_classes)
            new_kv_caches
        """
        encoded, new_caches = self.encoder(x, kv_cache=kv_cache, use_cache=use_cache)
        # Mean pooling over time dimension
        pooled = encoded.mean(dim=1)  # (B, hidden_dim)
        logits = self.classifier(pooled)
        return logits, new_caches
