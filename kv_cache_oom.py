"""
KV Cache OOM Demo — Unbounded Cache Growth
============================================
Simulates a transformer's KV cache growing without bound during autoregressive
generation until GPU (or CPU) memory is exhausted.

This is a simplified but faithful reproduction of the core memory problem:
each decoding step appends new K/V tensors to an ever-growing cache, and
attention is computed over the full history.

Run:  python kv_cache_oom.py
"""

import torch
import torch.nn.functional as F
import math
import os

# ---------------------------------------------------------------------------
# Config — tuned so OOM happens quickly even on modest hardware
# ---------------------------------------------------------------------------
NUM_LAYERS = 32
NUM_HEADS = 32
HEAD_DIM = 128
VOCAB_SIZE = 32000
MAX_NEW_TOKENS = 200_000  # intentionally huge to trigger OOM
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# For CPU demo: artificially lower the memory ceiling so we don't wait forever
CPU_MEMORY_LIMIT_GB = 2.0


def get_memory_used_gb() -> float:
    """Return memory consumed by the KV cache (approx)."""
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / (1024 ** 3)
    else:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 ** 3)


def single_head_attention(query, key, value):
    """Standard scaled dot-product attention over FULL key/value history."""
    # query: (1, head_dim)   key: (seq_len, head_dim)   value: (seq_len, head_dim)
    scale = math.sqrt(query.size(-1))
    scores = (query @ key.T) / scale          # (1, seq_len)
    weights = F.softmax(scores, dim=-1)       # (1, seq_len)
    return weights @ value                     # (1, head_dim)


def main():
    print("=" * 70)
    print("KV CACHE OOM DEMO — Unbounded Growth")
    print("=" * 70)
    print(f"Device:     {DEVICE}")
    print(f"Layers:     {NUM_LAYERS}")
    print(f"Heads:      {NUM_HEADS}")
    print(f"Head dim:   {HEAD_DIM}")
    print(f"KV per-layer per-step: {NUM_HEADS * HEAD_DIM * 2 * (2 if DTYPE == torch.float16 else 4) / 1024:.1f} KB")
    print(f"Attempting to generate {MAX_NEW_TOKENS:,} tokens...")
    print("-" * 70)

    # -------------------------------------------------------------------
    # KV cache: list of (K, V) per layer
    # Each K, V starts empty and grows by one row per step
    # -------------------------------------------------------------------
    #   kv_cache[layer] = (K_tensor, V_tensor)
    #   K_tensor shape after t steps: (NUM_HEADS, t, HEAD_DIM)
    #   V_tensor shape after t steps: (NUM_HEADS, t, HEAD_DIM)
    # -------------------------------------------------------------------
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(NUM_LAYERS):
        k_init = torch.empty(NUM_HEADS, 0, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        v_init = torch.empty(NUM_HEADS, 0, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        kv_cache.append((k_init, v_init))

    # Fake projection weights (we only care about memory, not correctness)
    # In a real model these would be nn.Linear layers
    Wq = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02
    Wk = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02
    Wv = torch.randn(NUM_LAYERS, NUM_HEADS, HEAD_DIM, HEAD_DIM, device=DEVICE, dtype=DTYPE) * 0.02

    hidden = torch.randn(1, NUM_HEADS * HEAD_DIM, device=DEVICE, dtype=DTYPE)

    try:
        for step in range(MAX_NEW_TOKENS):
            # Reshape hidden → per-head: (NUM_HEADS, HEAD_DIM)
            h = hidden.view(NUM_HEADS, HEAD_DIM)

            for layer in range(NUM_LAYERS):
                # Project to Q, K, V for this layer
                q = torch.einsum("hd,hde->he", h, Wq[layer])  # (NUM_HEADS, HEAD_DIM)
                k = torch.einsum("hd,hde->he", h, Wk[layer])  # (NUM_HEADS, HEAD_DIM)
                v = torch.einsum("hd,hde->he", h, Wv[layer])  # (NUM_HEADS, HEAD_DIM)

                # -------------------------------------------------------
                # APPEND to cache — this is where memory grows unboundedly
                # -------------------------------------------------------
                prev_k, prev_v = kv_cache[layer]
                new_k = torch.cat([prev_k, k.unsqueeze(1)], dim=1)  # (H, t+1, D)
                new_v = torch.cat([prev_v, v.unsqueeze(1)], dim=1)  # (H, t+1, D)
                kv_cache[layer] = (new_k, new_v)

                # Full attention over entire cache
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

            # Periodic status
            if step % 50 == 0:
                mem_gb = get_memory_used_gb()
                seq_len = kv_cache[0][0].size(1)
                print(f"Step {step:>6,} | seq_len={seq_len:>7,} | Memory: {mem_gb:.2f} GB")

                # CPU safety valve
                if DEVICE == "cpu" and mem_gb > CPU_MEMORY_LIMIT_GB:
                    raise MemoryError(
                        f"CPU memory limit ({CPU_MEMORY_LIMIT_GB} GB) exceeded — "
                        f"simulating OOM at seq_len={seq_len}"
                    )

    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        seq_len = kv_cache[0][0].size(1)
        mem_gb = get_memory_used_gb()
        print("\n" + "!" * 70)
        print(f"OOM at step {step}, seq_len={seq_len}")
        print(f"Memory at crash: {mem_gb:.2f} GB")
        print(f"Error: {e}")
        print("!" * 70)
        print("\nThe KV cache grew without bound and exhausted memory.")
        print("See kv_cache_sliding_window.py for the fix.")
        return

    print("\n(If you reached here, increase MAX_NEW_TOKENS or reduce CPU_MEMORY_LIMIT_GB)")


if __name__ == "__main__":
    main()
