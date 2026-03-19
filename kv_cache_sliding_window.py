"""
KV Cache Sliding Window Fix — Bounded Memory
===============================================
Same transformer simulation as kv_cache_oom.py, but with a sliding window
that truncates the KV cache to a fixed maximum length.

Memory stays constant regardless of how many tokens are generated.

Run:  python kv_cache_sliding_window.py
"""

import torch
import torch.nn.functional as F
import math
import os

# ---------------------------------------------------------------------------
# Config — identical to the OOM version
# ---------------------------------------------------------------------------
NUM_LAYERS = 32
NUM_HEADS = 32
HEAD_DIM = 128
VOCAB_SIZE = 32000
MAX_NEW_TOKENS = 2_000    # we can generate as many as we want now
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# ---------------------------------------------------------------------------
# THE FIX: sliding window size
# ---------------------------------------------------------------------------
SLIDING_WINDOW_SIZE = 256  # only keep the most recent W tokens in cache


def get_memory_used_gb() -> float:
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / (1024 ** 3)
    else:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 ** 3)


def single_head_attention(query, key, value):
    """Scaled dot-product attention — same as before, but key/value are bounded."""
    scale = math.sqrt(query.size(-1))
    scores = (query @ key.T) / scale
    weights = F.softmax(scores, dim=-1)
    return weights @ value


def truncate_kv_cache(
    k: torch.Tensor, v: torch.Tensor, window: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Truncate KV cache to the most recent `window` entries.

    This is the core of the sliding window fix:
      - If seq_len <= window: no-op
      - If seq_len >  window: slice off the oldest entries

    Args:
        k: (NUM_HEADS, seq_len, HEAD_DIM)
        v: (NUM_HEADS, seq_len, HEAD_DIM)
        window: maximum number of past tokens to retain

    Returns:
        Truncated (k, v) each of shape (NUM_HEADS, min(seq_len, window), HEAD_DIM)
    """
    if k.size(1) > window:
        k = k[:, -window:, :].contiguous()
        v = v[:, -window:, :].contiguous()
    return k, v


def main():
    print("=" * 70)
    print("KV CACHE SLIDING WINDOW — Bounded Memory")
    print("=" * 70)
    print(f"Device:          {DEVICE}")
    print(f"Layers:          {NUM_LAYERS}")
    print(f"Heads:           {NUM_HEADS}")
    print(f"Head dim:        {HEAD_DIM}")
    print(f"Window size:     {SLIDING_WINDOW_SIZE}")
    print(f"Max new tokens:  {MAX_NEW_TOKENS:,}")
    print()

    # Calculate expected peak KV cache memory
    bytes_per_entry = 2 if DTYPE == torch.float16 else 4
    cache_bytes = (
        NUM_LAYERS * NUM_HEADS * SLIDING_WINDOW_SIZE * HEAD_DIM * 2 * bytes_per_entry
    )
    print(f"Expected peak KV cache: {cache_bytes / (1024**2):.1f} MB  (constant!)")
    print("-" * 70)

    # Initialize KV cache
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(NUM_LAYERS):
        k_init = torch.empty(NUM_HEADS, 0, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        v_init = torch.empty(NUM_HEADS, 0, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        kv_cache.append((k_init, v_init))

    # Fake projection weights
    Wq = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02
    Wk = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02
    Wv = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02

    hidden = torch.randn(1, NUM_HEADS * HEAD_DIM, device=DEVICE, dtype=DTYPE)
    peak_mem = 0.0

    for step in range(MAX_NEW_TOKENS):
        h = hidden.view(NUM_HEADS, HEAD_DIM)

        for layer in range(NUM_LAYERS):
            q = torch.einsum("hd,hde->he", h, Wq[layer])
            k = torch.einsum("hd,hde->he", h, Wk[layer])
            v = torch.einsum("hd,hde->he", h, Wv[layer])

            # Append to cache
            prev_k, prev_v = kv_cache[layer]
            new_k = torch.cat([prev_k, k.unsqueeze(1)], dim=1)
            new_v = torch.cat([prev_v, v.unsqueeze(1)], dim=1)

            # ---------------------------------------------------------
            # THE FIX: truncate cache to sliding window size
            # ---------------------------------------------------------
            new_k, new_v = truncate_kv_cache(new_k, new_v, SLIDING_WINDOW_SIZE)
            kv_cache[layer] = (new_k, new_v)

            # Attention over bounded cache (at most SLIDING_WINDOW_SIZE entries)
            attn_out = []
            for head in range(NUM_HEADS):
                out = single_head_attention(
                    q[head].unsqueeze(0),
                    new_k[head],
                    new_v[head],
                )
                attn_out.append(out)
            h = torch.cat(attn_out, dim=-1).view(NUM_HEADS, HEAD_DIM)

        hidden = h.view(1, NUM_HEADS * HEAD_DIM)

        if step % 200 == 0:
            mem_gb = get_memory_used_gb()
            peak_mem = max(peak_mem, mem_gb)
            cache_len = kv_cache[0][0].size(1)
            print(
                f"Step {step:>6,} | "
                f"cache_len={cache_len:>5} (max {SLIDING_WINDOW_SIZE}) | "
                f"Memory: {mem_gb:.2f} GB"
            )

    # Final report
    mem_gb = get_memory_used_gb()
    peak_mem = max(peak_mem, mem_gb)
    cache_len = kv_cache[0][0].size(1)
    print("-" * 70)
    print(f"Completed {MAX_NEW_TOKENS:,} tokens successfully!")
    print(f"Final cache length: {cache_len} (window={SLIDING_WINDOW_SIZE})")
    print(f"Peak memory:        {peak_mem:.2f} GB")
    print(f"Final memory:       {mem_gb:.2f} GB")
    print()
    print("Memory stayed bounded because the sliding window truncates")
    print("the KV cache to a fixed size at every step.")


if __name__ == "__main__":
    main()
