#!/usr/bin/env python3
"""
Generate benchmark charts from TurboQuant validation results JSON.
Produces PNG charts suitable for blog posts.
"""

import argparse
import json
import os
import sys


def generate_charts(input_file: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
        import numpy as np
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        sys.exit(1)

    with open(input_file) as f:
        data = json.load(f)

    platform = data["platform"]
    device = data["device"]
    ram = data["memory_available_gb"]
    out_dir = os.path.join(os.path.dirname(input_file), "..", "charts")
    os.makedirs(out_dir, exist_ok=True)

    COLORS = {
        "blue": "#2563EB",
        "green": "#16A34A",
        "red": "#DC2626",
        "orange": "#EA580C",
        "gray": "#6B7280",
        "light": "#F3F4F6",
    }

    # ── Chart 1: MSE by dimension ─────────────────────────
    t3 = data["tests"]["t3_mse_distortion"]["data"]
    dims = [64, 128, 256]
    mse_vals = [t3[f"dim{d}"]["mse"] for d in dims]
    cos_vals = [t3[f"dim{d}"]["cos_sim"] for d in dims]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"TurboQuant MSE & Cosine Similarity by Dimension\n{platform} | {device} | {ram}GB RAM",
                 fontsize=11, fontweight="bold")

    ax1.bar([str(d) for d in dims], mse_vals, color=COLORS["blue"], alpha=0.85, edgecolor="white")
    ax1.set_xlabel("Embedding Dimension")
    ax1.set_ylabel("MSE (3-bit)")
    ax1.set_title("MSE Distortion")
    ax1.axhline(y=0.034/256, color=COLORS["red"], linestyle="--", alpha=0.7, label="Paper bound (dim=256)")
    ax1.legend(fontsize=8)
    for i, v in enumerate(mse_vals):
        ax1.text(i, v + max(mse_vals)*0.02, f"{v:.4f}", ha="center", fontsize=9)

    ax2.bar([str(d) for d in dims], cos_vals, color=COLORS["green"], alpha=0.85, edgecolor="white")
    ax2.set_xlabel("Embedding Dimension")
    ax2.set_ylabel("Cosine Similarity")
    ax2.set_title("Cosine Similarity (higher = better)")
    ax2.set_ylim(0, 1.05)
    ax2.axhline(y=1.0, color=COLORS["gray"], linestyle="--", alpha=0.4)
    for i, v in enumerate(cos_vals):
        ax2.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    out = os.path.join(out_dir, f"mse_by_dim_{platform}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # ── Chart 2: Bit-width scaling ────────────────────────
    t4 = data["tests"]["t4_bit_scaling"]["data"]
    bits_list = [2, 3, 4]
    mse_bits = [t4[f"{b}bit"]["mse"] for b in bits_list]
    cos_bits = [t4[f"{b}bit"]["cos_sim"] for b in bits_list]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax2b = ax.twinx()
    bars = ax.bar([f"{b}-bit" for b in bits_list], mse_bits,
                  color=COLORS["orange"], alpha=0.7, label="MSE", width=0.4)
    line, = ax2b.plot([f"{b}-bit" for b in bits_list], cos_bits,
                      color=COLORS["blue"], marker="o", linewidth=2,
                      markersize=8, label="cos_sim")
    ax.set_ylabel("MSE", color=COLORS["orange"])
    ax2b.set_ylabel("Cosine Similarity", color=COLORS["blue"])
    ax2b.set_ylim(0.7, 1.05)
    ax.set_title(f"TurboQuant Quality vs Bit-width\n{platform} | dim=128",
                 fontweight="bold")
    lines = [bars, line]
    labels = ["MSE", "cos_sim"]
    ax.legend(lines, labels, loc="upper right")
    for i, (m, c) in enumerate(zip(mse_bits, cos_bits)):
        ax.text(i, m + max(mse_bits)*0.03, f"{m:.5f}", ha="center", fontsize=8)
        ax2b.text(i, c - 0.025, f"{c:.3f}", ha="center", fontsize=8, color=COLORS["blue"])

    plt.tight_layout()
    out = os.path.join(out_dir, f"bit_scaling_{platform}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # ── Chart 3: Long context memory ──────────────────────
    t8 = data["tests"]["t8_long_context"]["data"]
    ctx_labels = list(t8.keys())
    fp16_vals = [t8[k]["fp16_mb"] for k in ctx_labels]
    tq3_vals  = [t8[k]["tq3_mb"] for k in ctx_labels]
    ctx_k = [int(k)//1024 for k in ctx_labels]

    fig, ax = plt.subplots(figsize=(9, 4))
    x = range(len(ctx_labels))
    w = 0.35
    ax.bar([i - w/2 for i in x], fp16_vals, width=w, label="FP16 (baseline)",
           color=COLORS["red"], alpha=0.8)
    ax.bar([i + w/2 for i in x], tq3_vals, width=w, label="TurboQuant 3-bit",
           color=COLORS["green"], alpha=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{k}k" for k in ctx_k])
    ax.set_xlabel("Context Length (tokens)")
    ax.set_ylabel("KV Cache Memory (MB)")
    ax.set_title(f"KV Cache Memory: FP16 vs TurboQuant 3-bit\n{platform} | 32 heads | dim=128 | 5.33x compression",
                 fontweight="bold")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(out_dir, f"long_context_memory_{platform}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # ── Chart 4: Summary scorecard ────────────────────────
    tests = data["tests"]
    test_names = [
        "Codebook", "Rotation", "MSE Distortion",
        "Bit Scaling", "Compression", "Unbiasedness",
        "Batch KV", "Long Context"
    ]
    test_keys = [
        "t1_codebook", "t2_rotation", "t3_mse_distortion",
        "t4_bit_scaling", "t5_compression", "t6_unbiasedness",
        "t7_batch_kv", "t8_long_context"
    ]
    statuses = [tests.get(k, {}).get("status", "N/A") for k in test_keys]
    colors = [COLORS["green"] if s == "PASS" else COLORS["orange"] if s == "CHECK" else COLORS["red"]
              for s in statuses]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    passed = statuses.count("PASS")
    fig.suptitle(f"TurboQuant Validation Scorecard — {platform}\n"
                 f"{device} | {ram}GB RAM | {passed}/{len(statuses)} passed",
                 fontsize=12, fontweight="bold")
    for i, (name, status, color) in enumerate(zip(test_names, statuses, colors)):
        col = i % 4
        row = i // 4
        ax.add_patch(plt.Rectangle((col * 0.25, 1 - row * 0.5 - 0.45), 0.23, 0.38,
                                    color=color, alpha=0.85, transform=ax.transAxes))
        ax.text(col * 0.25 + 0.115, 1 - row * 0.5 - 0.22, name,
                ha="center", va="center", fontsize=9, fontweight="bold",
                color="white", transform=ax.transAxes)
        ax.text(col * 0.25 + 0.115, 1 - row * 0.5 - 0.36, status,
                ha="center", va="center", fontsize=8,
                color="white", transform=ax.transAxes)

    plt.tight_layout()
    out = os.path.join(out_dir, f"scorecard_{platform}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    print(f"\nAll charts saved to: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to results JSON file")
    args = parser.parse_args()
    generate_charts(args.input)
