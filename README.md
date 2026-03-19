# KV Cache OOM Demo: Sliding Window Truncation Fix

This project demonstrates how the KV (Key-Value) cache in transformer models can grow
unboundedly during long-sequence generation, causing GPU OOM errors, and how **sliding
window attention** truncates the cache to keep memory constant.

## Files

| File | Description |
|------|-------------|
| `kv_cache_oom.py` | Simulates unbounded KV cache growth that triggers OOM |
| `kv_cache_sliding_window.py` | Same workload with sliding window truncation — no OOM |
| `kv_cache_visualize.py` | Plots memory usage comparison between the two approaches |

## Quick Start

```bash
# 1. See the OOM scenario (will error out intentionally)
python kv_cache_oom.py

# 2. See the sliding window fix (runs to completion)
python kv_cache_sliding_window.py

# 3. Compare memory profiles side-by-side
python kv_cache_visualize.py
```

## Why KV Cache Causes OOM

In standard multi-head attention, every new token must attend to **all** previous tokens.
The KV cache stores past keys and values so they don't need to be recomputed:

```
Memory ∝ num_layers × num_heads × seq_len × head_dim × 2 (K + V) × dtype_bytes
```

For a model with 32 layers, 32 heads, head_dim=128, in float16:
- At seq_len = 4096:  ~1 GB
- At seq_len = 32768: ~8 GB
- At seq_len = 131072: ~32 GB  ← OOM on most GPUs

The cache grows **linearly** with sequence length, and there is no upper bound during
open-ended generation.

## How Sliding Window Fixes It

Sliding window attention limits each token to attending only the most recent `W` tokens.
The KV cache is truncated to keep at most `W` entries:

```
Memory ∝ num_layers × num_heads × W × head_dim × 2   (constant!)
```

With W = 4096, memory stays at ~1 GB regardless of how long generation runs.

Trade-off: tokens beyond the window are "forgotten." In practice, models like Mistral
use W = 4096 and still perform well because most relevant context is recent.
