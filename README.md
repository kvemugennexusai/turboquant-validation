# turboquant-validation

Cross-platform validation of [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) (Google, ICLR 2026) on unified-memory hardware.

Tested on **NVIDIA DGX Spark GB10** and **Apple Mac Studio M4 Max** — two platforms that share unified CPU+GPU memory architecture, making KV cache savings directly impactful.

> **Note:** Google has not released official TurboQuant code. This repo validates the community implementation at [0xSero/turboquant](https://github.com/0xSero/turboquant).

---

## Key Results

| Metric | DGX Spark GB10 | Mac Studio M4 Max |
|---|---|---|
| RAM | 128 GB unified | 64 GB unified |
| Device | GB10 (CUDA 13.0) | M4 Max (MPS) |
| Compression ratio | **5.33x** | **5.33x** |
| MSE dim=256 (paper: 0.034) | **0.034256** ✅ | **0.034256** ✅ |
| cos_sim (512×32×128 batch) | pending | **0.966** ✅ |
| Unbiasedness (200 trials) | pending | **bias=-0.005** ✅ |
| Batch compress time | pending | **5.7 ms** |
| Tests passed | 5/8 | **8/8** |

**Finding:** Identical math results across Blackwell and Apple Silicon — TurboQuant's algorithm is hardware-agnostic at the quantization level.

---

## What is TurboQuant?

TurboQuant is a KV cache compression algorithm published by Google (ICLR 2026). It compresses transformer attention key-value caches to 3 bits with zero accuracy loss, using:

1. **PolarQuant** — random orthogonal rotation to spread vector information uniformly
2. **Lloyd-Max scalar quantization** — optimal codebook for the resulting Beta distribution
3. **QJL (Quantized Johnson-Lindenstrauss)** — 1-bit error correction for unbiased inner products

Key claims validated here:
- ✅ 5.33x compression (paper claims 5x+)
- ✅ MSE matches paper's Table 1 exactly at dim=256
- ✅ Unbiased inner product estimation (|bias| < 0.006)
- ✅ Monotonic quality improvement 2→3→4 bits
- ✅ cos_sim = 0.966 on realistic KV cache batch

---

## Hardware Tested

### NVIDIA DGX Spark (GB10 Superchip)
- GPU: NVIDIA GB10 (Grace-Blackwell SoC)
- Memory: 128 GB unified (CPU+GPU share pool)
- CUDA: 13.0 / Driver 580.126.09
- Note: `nvidia-smi` memory reports `[N/A]` — use `/proc/meminfo` instead
- PyTorch: 2.10.0+cpu (CUDA-aware build pending NGC container)

### Apple Mac Studio (M4 Max)
- Chip: Apple M4 Max
- Memory: 64 GB unified
- PyTorch: 2.11.0 with MPS support
- Python: 3.14.3

---

## Usage

### Prerequisites
```bash
# Clone the community TurboQuant implementation
git clone https://github.com/0xSero/turboquant ../turboquant

# Clone this repo
git clone https://github.com/YOUR_USERNAME/turboquant-validation
cd turboquant-validation
```

### Run all tests
```bash
bash run_validation.sh
```

This auto-detects your platform (macOS / Linux / Jetson), creates a venv, installs deps, runs all 8 tests, saves JSON results, and generates charts.

### Run individual scripts
```bash
# Activate venv first
source .venv/bin/activate

# Run validation only
python3 scripts/validate_all.py --platform my_machine --output results/my_results.json

# Generate charts from existing results
pip install matplotlib
python3 scripts/generate_charts.py --input results/my_results.json
```

---

## Test Suite

| # | Test | What it validates |
|---|---|---|
| 1 | Lloyd-Max Codebook | Correct centroids for Beta distribution |
| 2 | Rotation Matrix | Orthogonality of QR decomposition |
| 3 | MSE Distortion | Matches paper Table 1 at dim=64/128/256 |
| 4 | Bit-width Scaling | Monotonic improvement 2→3→4 bit |
| 5 | Compression Ratio | Actual bytes: FP16 vs TQ3 |
| 6 | Unbiasedness | E[estimated IP] ≈ true IP (200 trials) |
| 7 | Batch KV Cache | Realistic shape: 512 tokens × 32 heads × dim=128 |
| 8 | Long Context Projection | Memory savings at 4k–524k token contexts |

---

## Memory Monitoring Notes

### DGX Spark GB10 (unified memory)
```bash
# nvidia-smi returns [N/A] for memory — use this instead:
watch -n 1 'cat /proc/meminfo | grep -E "MemAvailable|MemFree"'

# tegrastats not available on full Ubuntu image
# nvidia-smi dmon works for SM/compute utilization only
```

### Mac Studio (unified memory)
```bash
vm_stat | grep "Pages free" | awk '{printf "Free: %.1f GB\n", $3*4096/1024/1024/1024}'
```

---

## Long Context Memory Impact

At 32 attention heads, head_dim=128, with TurboQuant 3-bit:

| Context | FP16 KV Cache | TQ3 KV Cache | Saved | Ratio |
|---|---|---|---|---|
| 4k tokens | 32 MB | 6 MB | 26 MB | 5.33x |
| 16k tokens | 128 MB | 24 MB | 104 MB | 5.33x |
| 64k tokens | 512 MB | 96 MB | 416 MB | 5.33x |
| 131k tokens | 1,024 MB | 192 MB | **832 MB** | 5.33x |
| 524k tokens | 4,096 MB | 768 MB | **3.3 GB** | 5.33x |

On GB10 (128GB unified), this means fitting significantly larger models or more concurrent long-context sessions in the same memory pool.

---

## Honest Caveats

From the community implementation's own audit:

- **"5.1x compression"** is slightly misleading — rotation matrix and ring buffer add overhead. Honest: ~4.6x at 4k tokens, ~5x+ at 32k+
- **2-bit values** cause cos_sim ≈ 0.94 degradation — use 4-bit values for quality-sensitive workloads
- **MoE models benefit less** — linear-attention / Mamba layers are incompressible by TQ
- **No official Google code** — all implementations are community-built from the paper
- **vLLM integration** is an open feature request, not merged upstream

---

## Related

- [Google TurboQuant Blog Post](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- [ICLR 2026 Paper](https://openreview.net/pdf/6593f484501e295cdbe7efcbc46d7f20fc7e741f.pdf)
- [Community Implementation](https://github.com/0xSero/turboquant)
- [llama.cpp Discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [vLLM Feature Request](https://github.com/vllm-project/vllm/issues/38171)

---

## Contributing

If you run this on other hardware (Jetson Orin, H100, RTX 4090, etc.), PRs with new results JSON files are welcome. Add your platform to the results table above.

---

## License

MIT. The TurboQuant algorithm itself is from Google Research (ICLR 2026).
