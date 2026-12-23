# Tool-Trust Circuits: Post-Tool-Return Conflict Probing & Conditional Causal Head Gating

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/HF%20Dataset-tool--trust--circuits--bench-yellow)](https://huggingface.co/datasets/ashishshroti14/tool-trust-circuits-bench)
[![Note](https://img.shields.io/badge/Research%20Note-ashishshroti14.github.io-green)](https://ashishshroti14.github.io/notes/tool-trust-circuits/)

**Why agentic LLMs blindly copy corrupted tool outputs (`44%–94%` sycophancy) even when they know the true fact (`90%–100%`) and internally flag the conflict before Token 1 (`0.966–0.996` Zero-Shot LODO unseen-domain AUROC) — and how Conditional Causal Head Gating (`CC-HG`) rescues corrupted-tool rejection (`+27` to `+47 pp`) with `0.0%` false triggers on valid live dynamic tools.**

![4-Way Audit and Pre-Token-1 Conflict Probe](figures/fig1_p6_sycophancy_and_probes.png)

## Headline Results (4 Lossless FP16 Architectures, Held-Out Test `N=30/cond`)

| Model (Lossless FP16) | Base CorrStatic / ValidDyn | Zero-Shot LODO Probe AUROC (`All / Dyn`) | Uncond Top-K (`Corr / Dyn`) | **CC-HG Top-K** (`Corr / Dyn`) | `Random-32` Ctrl (`Corr`) | McNemar $p$ (`CC-HG` vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B-Instruct-2507`** (`K=16`) | `56.7%` / `100%` | **`0.970` / `1.000`** | `86.7%` / `100%` *(66.7% @ K=64)* | **`86.7%` / `100.0%`** | `60.0%` | **`3.91e-3`** |
| **`Hammer2.1-3b`** (`K=32`) | `36.7%` / `100%` | **`0.975` / `1.000`** | `83.3%` / **`30.0%`** | **`83.3%` / `100.0%`** | `50.0%` | **`1.22e-4`** |
| **`Llama-3.2-3B-Instruct`** (`K=32`) | `6.7%` / `100%` | **`0.966` / `0.997`** | `36.7%` / **`80.0%`** | **`33.3%` / `100.0%`** | `6.7%` | **`7.81e-3`** |
| **`xLAM-2-3b-fc-r`** (`K=16`)* | `43.3%` / `100%` | **`0.996` / `1.000`** | `50.0%` / **`73.3%`** | `50.0%` / `100.0%` | `60.0%` | `0.688` *(MLP-distributed)* |

See [REPORT.md](REPORT.md) for full mechanistic diagnostics, exact Wilson CIs, and honest cross-model variance analysis on `xLAM-2-3B`.

## Quick Reproduction
```bash
git clone https://github.com/ashishshroti14/tool-trust-circuits.git
cd tool-trust-circuits
pip install -r requirements.txt
python scripts/analyze_p6_final.py
```
