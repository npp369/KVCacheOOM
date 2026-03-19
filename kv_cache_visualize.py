"""
KV Cache Memory Visualization
================================
Simulates both unbounded and sliding-window KV cache strategies and plots
their memory usage over time, showing why unbounded caches cause OOM.

Run:  python kv_cache_visualize.py
Outputs: kv_cache_memory_comparison.png
"""

import matplotlib.pyplot as plt
import numpy as np


def compute_kv_cache_memory_gb(
    seq_len: int,
    num_layers: int = 32,
    num_heads: int = 32,
    head_dim: int = 128,
    dtype_bytes: int = 2,  # float16
) -> float:
    """Compute KV cache memory in GB for a given sequence length."""
    # 2 for K and V
    total_bytes = num_layers * num_heads * seq_len * head_dim * 2 * dtype_bytes
    return total_bytes / (1024 ** 3)


def main():
    # Model config (similar to Llama-2 7B / Mistral 7B)
    num_layers = 32
    num_heads = 32
    head_dim = 128
    dtype_bytes = 2  # float16

    # Simulation parameters
    max_seq_len = 131_072  # 128K context
    gpu_memory_gb = 24.0   # typical GPU (e.g., RTX 4090, A5000)
    model_memory_gb = 14.0 # model weights + activations (approx for 7B fp16)
    available_for_kv = gpu_memory_gb - model_memory_gb  # ~10 GB for KV cache

    window_sizes = [1024, 4096, 8192]

    # Generate sequence lengths
    seq_lens = np.arange(0, max_seq_len + 1, 256)

    # --- Unbounded KV cache memory ---
    unbounded_mem = np.array([
        compute_kv_cache_memory_gb(s, num_layers, num_heads, head_dim, dtype_bytes)
        for s in seq_lens
    ])

    # --- Sliding window KV cache memory ---
    window_mems = {}
    for w in window_sizes:
        window_mems[w] = np.array([
            compute_kv_cache_memory_gb(min(s, w), num_layers, num_heads, head_dim, dtype_bytes)
            for s in seq_lens
        ])

    # ===================================================================
    # Plot
    # ===================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # --- Left: Full picture ---
    ax1.plot(seq_lens / 1000, unbounded_mem, "r-", linewidth=2.5, label="Unbounded KV Cache")
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    for (w, mem), color in zip(window_mems.items(), colors):
        ax1.plot(seq_lens / 1000, mem, "--", color=color, linewidth=2, label=f"Sliding Window (W={w:,})")

    ax1.axhline(y=available_for_kv, color="gray", linestyle=":", linewidth=1.5, alpha=0.8)
    ax1.text(max_seq_len / 1000 * 0.6, available_for_kv + 0.3,
             f"Available GPU memory for KV: {available_for_kv:.0f} GB",
             fontsize=10, color="gray")

    # Mark OOM point
    oom_seq_len = None
    for i, mem in enumerate(unbounded_mem):
        if mem > available_for_kv:
            oom_seq_len = seq_lens[i]
            break
    if oom_seq_len:
        oom_mem = compute_kv_cache_memory_gb(oom_seq_len, num_layers, num_heads, head_dim, dtype_bytes)
        ax1.plot(oom_seq_len / 1000, oom_mem, "rx", markersize=15, markeredgewidth=3)
        ax1.annotate(
            f"OOM!\nseq_len={oom_seq_len:,}",
            xy=(oom_seq_len / 1000, oom_mem),
            xytext=(oom_seq_len / 1000 + 15, oom_mem + 3),
            fontsize=11, color="red", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="red", lw=1.5),
        )

    ax1.set_xlabel("Sequence Length (thousands of tokens)", fontsize=12)
    ax1.set_ylabel("KV Cache Memory (GB)", fontsize=12)
    ax1.set_title("KV Cache Memory Growth:\nUnbounded vs Sliding Window", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=10, loc="upper left")
    ax1.set_xlim(0, max_seq_len / 1000)
    ax1.set_ylim(0, max(unbounded_mem[-1], available_for_kv + 5))
    ax1.grid(True, alpha=0.3)
    ax1.fill_between(
        seq_lens / 1000, available_for_kv, max(unbounded_mem[-1], available_for_kv + 5),
        alpha=0.1, color="red", label="_nolegend_"
    )
    ax1.text(max_seq_len / 1000 * 0.7, available_for_kv + (max(unbounded_mem[-1], available_for_kv + 5) - available_for_kv) * 0.5,
             "OOM ZONE", fontsize=16, color="red", alpha=0.3, fontweight="bold", ha="center")

    # --- Right: Zoomed into first 8K tokens ---
    zoom_max = 8192
    zoom_mask = seq_lens <= zoom_max
    zoom_lens = seq_lens[zoom_mask]

    ax2.plot(zoom_lens, unbounded_mem[zoom_mask], "r-", linewidth=2.5, label="Unbounded")
    for (w, mem), color in zip(window_mems.items(), colors):
        ax2.plot(zoom_lens, mem[zoom_mask], "--", color=color, linewidth=2, label=f"Window={w:,}")

    # Annotate the plateau
    for w, color in zip(window_sizes, colors):
        plateau_gb = compute_kv_cache_memory_gb(w, num_layers, num_heads, head_dim, dtype_bytes)
        ax2.annotate(
            f"{plateau_gb*1024:.0f} MB",
            xy=(min(w + 500, zoom_max - 200), plateau_gb),
            fontsize=9, color=color, fontweight="bold",
        )

    ax2.set_xlabel("Sequence Length (tokens)", fontsize=12)
    ax2.set_ylabel("KV Cache Memory (GB)", fontsize=12)
    ax2.set_title("Zoomed View: Cache Plateaus\nat Window Size", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, zoom_max)

    plt.tight_layout()
    output_path = "kv_cache_memory_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {output_path}")
    plt.close()

    # ===================================================================
    # Print summary table
    # ===================================================================
    print("\n" + "=" * 70)
    print("KV Cache Memory at Various Sequence Lengths (32L × 32H × 128D, fp16)")
    print("=" * 70)
    print(f"{'Seq Len':>10} | {'Unbounded':>12} | " +
          " | ".join(f"W={w:,}" for w in window_sizes))
    print("-" * 70)

    for s in [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]:
        ub = compute_kv_cache_memory_gb(s, num_layers, num_heads, head_dim, dtype_bytes)
        ws = [compute_kv_cache_memory_gb(min(s, w), num_layers, num_heads, head_dim, dtype_bytes)
              for w in window_sizes]
        ub_str = f"{ub:.2f} GB" if ub >= 1 else f"{ub*1024:.0f} MB"
        ws_strs = [f"{m:.2f} GB" if m >= 1 else f"{m*1024:.0f} MB" for m in ws]
        oom_marker = " ← OOM!" if ub > available_for_kv else ""
        print(f"{s:>10,} | {ub_str:>12}{oom_marker:>8} | " + " | ".join(f"{x:>10}" for x in ws_strs))

    print()
    print(f"GPU: {gpu_memory_gb:.0f} GB total, ~{model_memory_gb:.0f} GB for model → "
          f"{available_for_kv:.0f} GB available for KV cache")


if __name__ == "__main__":
    main()
