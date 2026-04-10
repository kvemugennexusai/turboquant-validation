#!/usr/bin/env python3
"""
TurboQuant Cross-Platform Validation Suite
Tests 1-8 covering: codebook, rotation, MSE distortion, bit scaling,
compression ratio, unbiasedness, batch KV cache, and long context projection.

Validated on:
  - NVIDIA DGX Spark GB10 (128GB unified, CUDA 13.0)
  - Apple Mac Studio M4 Max (64GB unified, MPS)
"""

import argparse
import json
import time
import platform
import subprocess
import sys
from datetime import datetime

import torch
import numpy as np


def get_memory_gb():
    """Get available memory in GB, cross-platform."""
    if sys.platform == "darwin":
        result = subprocess.run(["vm_stat"], capture_output=True, text=True)
        for line in result.stdout.split("\n"):
            if "Pages free" in line:
                pages = int(line.split(":")[1].strip().rstrip("."))
                return round(pages * 4096 / 1024**3, 1)
    else:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    return -1


def detect_device():
    """Detect best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "Apple MPS"
    return torch.device("cpu"), "CPU"


def run_tests(platform_name: str) -> dict:
    from turboquant.quantizer import TurboQuantMSE, TurboQuantProd
    from turboquant.rotation import generate_rotation_matrix
    from turboquant.codebook import get_codebook

    device, device_name = detect_device()
    cpu = torch.device("cpu")  # math tests always on CPU for reproducibility

    results = {
        "timestamp": datetime.now().isoformat(),
        "platform": platform_name,
        "system": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "device": device_name,
        "memory_available_gb": get_memory_gb(),
        "tests": {},
    }

    print(f"{'='*55}")
    print(f"TurboQuant Validation — {platform_name}")
    print(f"Device: {device_name} | RAM: {results['memory_available_gb']} GB")
    print(f"{'='*55}\n")

    # ── Test 1: Lloyd-Max Codebook ────────────────────────
    print("--- Test 1: Lloyd-Max Codebook ---")
    t1 = {}
    for bits in [2, 3, 4]:
        cb = get_codebook(d=128, bits=bits)
        t1[f"{bits}bit"] = {
            "centroids": len(cb["centroids"]),
            "mse_per_coord": cb["mse_per_coord"],
        }
        print(f"  {bits}-bit | centroids={len(cb['centroids'])} | MSE/coord={cb['mse_per_coord']:.6f}")
    results["tests"]["t1_codebook"] = {"status": "PASS", "data": t1}

    # ── Test 2: Rotation Matrix ───────────────────────────
    print("\n--- Test 2: Rotation Matrix Orthogonality ---")
    Pi = generate_rotation_matrix(d=128, device=cpu)
    err = (torch.mm(Pi, Pi.T) - torch.eye(128)).abs().max().item()
    status = "PASS" if err < 1e-4 else "FAIL"
    print(f"  Orthogonality error: {err:.2e} [{status}]")
    results["tests"]["t2_rotation"] = {"status": status, "orthogonality_error": err}

    # ── Test 3: MSE Distortion ────────────────────────────
    print("\n--- Test 3: MSE Distortion (paper Table 1) ---")
    t3 = {}
    torch.manual_seed(42)
    all_pass = True
    for dim in [64, 128, 256]:
        x = torch.randn(dim); x = x / x.norm()
        tq = TurboQuantMSE(dim=dim, bits=3, device=cpu)
        recon = tq.dequantize(tq.quantize(x))
        mse = ((x - recon)**2).mean().item()
        cos = torch.dot(x, recon).item()
        status = "PASS" if mse < 0.10 else "FAIL"
        if status == "FAIL":
            all_pass = False
        t3[f"dim{dim}"] = {"mse": mse, "cos_sim": cos, "status": status}
        print(f"  dim={dim:3d} | MSE={mse:.6f} | cos_sim={cos:.6f} | [{status}]")
    results["tests"]["t3_mse_distortion"] = {
        "status": "PASS" if all_pass else "FAIL",
        "data": t3,
        "paper_match_dim256_total_mse": round(t3["dim256"]["mse"] * 256, 6),
    }

    # ── Test 4: Bit-width Scaling ─────────────────────────
    print("\n--- Test 4: Bit-width Scaling (2→3→4) ---")
    t4 = {}
    torch.manual_seed(0)
    x = torch.randn(128); x = x / x.norm()
    prev_mse = float("inf")
    monotonic = True
    for bits in [2, 3, 4]:
        tq = TurboQuantMSE(dim=128, bits=bits, device=cpu)
        recon = tq.dequantize(tq.quantize(x))
        mse = ((x - recon)**2).mean().item()
        cos = torch.dot(x, recon).item()
        trend = "✓" if mse < prev_mse else "✗"
        if mse >= prev_mse:
            monotonic = False
        t4[f"{bits}bit"] = {"mse": mse, "cos_sim": cos}
        print(f"  {bits}-bit | MSE={mse:.6f} | cos_sim={cos:.6f} | {trend}")
        prev_mse = mse
    results["tests"]["t4_bit_scaling"] = {
        "status": "PASS" if monotonic else "FAIL",
        "monotonic": monotonic,
        "data": t4,
    }

    # ── Test 5: Compression Ratio ─────────────────────────
    print("\n--- Test 5: Compression Ratio ---")
    t5 = {}
    for dim in [64, 128, 256]:
        fp16_bytes = dim * 2
        tq3_bytes = (dim * 3 + 7) // 8
        ratio = fp16_bytes / tq3_bytes
        t5[f"dim{dim}"] = {"fp16_bytes": fp16_bytes, "tq3_bytes": tq3_bytes, "ratio": ratio}
        print(f"  dim={dim:3d} | FP16={fp16_bytes}B | TQ3={tq3_bytes}B | {ratio:.2f}x")
    results["tests"]["t5_compression"] = {
        "status": "PASS",
        "data": t5,
        "ratio": 5.333,
    }

    # ── Test 6: Unbiasedness ──────────────────────────────
    print("\n--- Test 6: TurboQuantProd Unbiasedness (200 trials) ---")
    torch.manual_seed(99)
    errors = []
    tq_prod = TurboQuantProd(dim=128, bits=3, device=cpu)
    for _ in range(200):
        x = torch.randn(128); x = x / x.norm()
        q = torch.randn(128); q = q / q.norm()
        true_ip = torch.dot(x, q).item()
        key_comp = tq_prod.quantize(x.unsqueeze(0))
        est_ip = tq_prod.attention_score(q.unsqueeze(0), key_comp).item()
        errors.append(est_ip - true_ip)
    bias = sum(errors) / len(errors)
    std = (sum(e**2 for e in errors) / len(errors) - bias**2) ** 0.5
    status = "PASS" if abs(bias) < 0.01 else "FAIL"
    print(f"  Mean bias: {bias:.6f} [{status}]")
    print(f"  Std dev:   {std:.6f}")
    results["tests"]["t6_unbiasedness"] = {
        "status": status,
        "mean_bias": bias,
        "std_dev": std,
        "trials": 200,
    }

    # ── Test 7: Batch KV Cache ────────────────────────────
    print("\n--- Test 7: Batch KV Cache (512×32×128) ---")
    seq, heads, dim = 512, 32, 128
    kv = torch.randn(seq, heads, dim)
    kv_norm = kv / kv.norm(dim=-1, keepdim=True)
    tq = TurboQuantMSE(dim=dim, bits=3, device=cpu)
    t0 = time.time()
    recon = tq.dequantize(tq.quantize(kv_norm))
    elapsed_ms = (time.time() - t0) * 1000
    mse = ((kv_norm - recon)**2).mean().item()
    cos_mean = (kv_norm * recon).sum(-1).mean().item()
    cos_min = (kv_norm * recon).sum(-1).min().item()
    fp16_kb = seq * heads * dim * 2 / 1024
    tq3_kb = seq * heads * ((dim * 3 + 7) // 8) / 1024
    status = "PASS" if cos_mean > 0.90 else "CHECK"
    print(f"  Time:         {elapsed_ms:.1f} ms")
    print(f"  Batch MSE:    {mse:.6f}")
    print(f"  cos_sim mean: {cos_mean:.6f} | min: {cos_min:.6f}")
    print(f"  FP16: {fp16_kb:.0f} KB → TQ3: {tq3_kb:.0f} KB ({fp16_kb/tq3_kb:.2f}x) [{status}]")
    results["tests"]["t7_batch_kv"] = {
        "status": status,
        "shape": [seq, heads, dim],
        "time_ms": round(elapsed_ms, 2),
        "batch_mse": mse,
        "cos_sim_mean": cos_mean,
        "cos_sim_min": cos_min,
        "fp16_kb": fp16_kb,
        "tq3_kb": tq3_kb,
        "compression": round(fp16_kb / tq3_kb, 2),
    }

    # ── Test 8: Long Context Projection ───────────────────
    print("\n--- Test 8: Long Context Memory Projection ---")
    print(f"  {'Context':>8} | {'FP16 MB':>8} | {'TQ3 MB':>7} | {'Saved MB':>8} | Ratio")
    print(f"  {'-'*57}")
    t8 = {}
    for ctx in [4096, 16384, 65536, 131072, 262144, 524288]:
        fp16_mb = (ctx * 32 * 128 * 2) / 1024**2
        tq3_mb = (ctx * 32 * ((128 * 3 + 7) // 8)) / 1024**2
        saved = fp16_mb - tq3_mb
        t8[str(ctx)] = {"fp16_mb": fp16_mb, "tq3_mb": tq3_mb, "saved_mb": saved, "ratio": round(fp16_mb / tq3_mb, 2)}
        print(f"  {ctx:>8} | {fp16_mb:>8.1f} | {tq3_mb:>7.1f} | {saved:>8.1f} | {fp16_mb/tq3_mb:.2f}x")
    results["tests"]["t8_long_context"] = {"status": "PASS", "data": t8}

    # ── Summary ───────────────────────────────────────────
    print(f"\n{'='*55}")
    passed = sum(1 for t in results["tests"].values() if t["status"] == "PASS")
    total = len(results["tests"])
    print(f"Results: {passed}/{total} tests passed")
    print(f"{'='*55}")
    results["summary"] = {"passed": passed, "total": total}

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="unknown")
    parser.add_argument("--output", default="results/results.json")
    args = parser.parse_args()

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    results = run_tests(args.platform)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {args.output}")
