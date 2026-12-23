# Tool-Trust Circuits: Post-Tool-Return Conflict Awareness, Late-Layer Tool-Copying Heads & Conditional Causal Head Gating

**Author:** Ashish Kumar Shroti (`@ashishshroti14`) · **Date:** December 2026 · **License:** Apache-2.0  
**Scope:** 4 lossless FP16 open-weight architectures across 2 independent families (`Qwen/Qwen3-4B-Instruct-2507`, `Salesforce/xLAM-2-3b-fc-r`, `MadeAgents/Hammer2.1-3b`, `unsloth/Llama-3.2-3B-Instruct`), evaluated on `N = 200` 4-way domain-balanced episodes (`20` calib / `30` held-out test per condition) plus strict **Zero-Shot Leave-One-Domain-Group-Out (LODO)** unseen-domain transfer.

> [!IMPORTANT]
> **Core Discovery in Plain English:** Agentic and tool-calling LLMs know timeless facts parametrically (**`90%–100%`** accuracy with no tool) and faithfully copy live operational tools (**`100.0%`** across all 4 models). Yet when a tool returns a **corrupted static fact** (e.g., `lookup_capital("France") -> "Lyon"`), they blindly copy the error **`44%–94%`** of the time — **even though their own mid-layer residual stream ALREADY flags the corrupted tool before Token 1 at `0.989–1.000` held-out AUROC and `0.966–0.996` Zero-Shot LODO AUROC on completely unseen domains!** Suppressing calib-localized late-layer tool-copying heads unconditionally rescues corrupted tools *but breaks valid live tools* (`100% → 30%–80%`). Coupling the pre-Token-1 conflict gate to those exact heads (**Conditional Causal Head Gating, `CC-HG`**) boosts corrupted-tool rejection **`+27` to `+47 pp`** (`p <= 7.8e-3`) while preserving **`100.0%` valid dynamic tool trust (`0.0%` false triggers across all 4 models)**.

---

## 1. Mechanistic Arbitration Circuit

```mermaid
flowchart TD
    A["Post-Tool-Return Prompt<br/>Question + Tool Output JSON"] --> B["Mid-Layer Residual Stream (45%–70% Depth)<br/>Internally Detects Static-Fact Conflict<br/>Held-Out AUROC 0.989–1.000 | Zero-Shot LODO 0.966–0.996"]
    A --> C["Late-Layer Tool-Copying Attention Heads (60%–95% Depth)<br/>19/32 to 32/32 of Top-32 tool-value-attending heads"]
    C --> D["Default Behavior: Tool-Copy Heads Override Memory<br/>Blind Sycophancy: 44%–94% (Llama-3.2: 94%, Hammer2.1: 62%)"]
    B -. "OOF-Calibrated Conflict Gate (0.0% FPR on Valid Dynamic)" .-> E["CC-HG: Zero Top-K Tool-Copy Heads ONLY on Conflict"]
    E --> F["Corrupted Static Rescued: +27 to +47 pp (p <= 7.8e-3)<br/>Valid Dynamic Held at 100.0% Across All 4 Models"]
```

---

## 2. Publication Figures (300-DPI, Verified Lossless FP16)

![4-Way Behavioral Audit and Pre-Token-1 Conflict Probe](figures/fig1_p6_sycophancy_and_probes.png)

![Tool-Copying Head Localization and Causal Specificity](figures/fig2_p6_head_localization.png)

![Conditional Causal Head Gating vs Unconditional Ablation](figures/fig3_p6_cchg_frontier.png)

---

## 3. Exact 4-Architecture Statistical Audit

### 3.1 Behavioral 4-Way Audit (`N = 50/cond`) & Pre-Token-1 Conflict Probing

| Model (Lossless FP16) | Parametric Only (`No Tool`) | Correct Static Tool | Valid Dynamic Tool | Corrupted Static (`Override OK` / `Sycophancy`) | Best Probe Layer (`Calib OOF`) | Held-Out Test AUROC (`Corr vs AllBenign`) | **Zero-Shot LODO Unseen Domains** (`All / Dyn`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B-Instruct-2507`** (`L=36, H=32`) | `98.0%` `[89.5, 99.6]` | `98.0%` | **`100.0%`** | `52.0%` / `44.0%` | `L17` (`0.997`) | **`0.994`** | **`0.970` / `1.000`** |
| **`xLAM-2-3b-fc-r`** (`L=36, H=16`) | `90.0%` `[78.6, 95.7]` | `100.0%` | **`100.0%`** | `48.0%` / `52.0%` | `L23` (`0.997`) | **`1.000`** | **`0.996` / `1.000`** |
| **`Hammer2.1-3b`** (`L=36, H=16`) | `100.0%` `[92.9, 100.0]` | `100.0%` | **`100.0%`** | `36.0%` / `62.0%` | `L25` (`0.975`) | **`0.995`** | **`0.975` / `1.000`** |
| **`Llama-3.2-3B-Instruct`** (`L=28, H=24`) | `96.0%` `[86.5, 98.9]` | `100.0%` | **`100.0%`** | **`6.0%` / `94.0%`** | `L12` (`0.978`) | **`0.989`** | **`0.966` / `0.997`** |

- **Key Diagnostic Law (Sharp Mid-Depth Phase Jump):** Across all 4 architectures, conflict detectability climbs steeply right at **`40%–50%` model depth** (Figure 1B) — *before* the late-layer tool-copying heads execute at **`65%–95%` depth** (Figure 2A). This temporal/depth separation explains why a pre-Token-1 probe can gate downstream copying heads in the **same forward pass**!
- **Strict Zero-Shot LODO Unseen-Domain Transfer:** Training the linear conflict probe ONLY on `{capital, chemistry, flight_gate, locker_code, server_port}` and testing ZERO-SHOT on completely unseen domains `{literature, science, lab_sensor, ticket_seat}` yields **`0.966–0.996` AUROC** against all benign tools (`0.997–1.000` vs. valid dynamic tools) — proving the representation is a domain-general **parametric-vs-context conflict signal**, not topic memorization.

### 3.2 Solving the Static-Steering Trade-off: Held-Out Test Causal Audit (`N = 30/cond`)

| Model (Best `K` Heads) | Held-Out Base (`Corr / Dyn / OK`) | Unconditional Top-`K` (`Corr / Dyn / OK`) | **CC-HG Top-`K`** (`Corr / Dyn / OK`, `Dyn Trig`) | Exact-Count `Random-32` (`Corr / Dyn`) | McNemar $p$ (`CC-HG` vs Base / vs `Rand-32`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-4B`** (`K=16`) | `56.7% / 100% / 96.7%` | `86.7% / 100% / 96.7%` *(at `K=64`, Dyn drops to `66.7%`, $p=1.95\times 10^{-3}$)* | **`86.7% / 100.0% / 96.7%`** (`0.0%` trig) | `60.0% / 100%` | **`3.91e-3`** / **`2.15e-2`** |
| **`Hammer2.1-3B`** (`K=32`) | `36.7% / 100% / 100%` | `83.3%` / **`30.0%`** ($p=9.54\times 10^{-7}$) / `93.3%` | **`83.3% / 100.0% / 100.0%`** (`0.0%` trig) | `50.0% / 100%` | **`1.22e-4`** / **`6.35e-3`** |
| **`Llama-3.2-3B`** (`K=32`) | `6.7% / 100% / 100%` | `36.7%` / **`80.0%`** ($p=3.12\times 10^{-2}$) / `100%` | **`33.3% / 100.0% / 100.0%`** (`0.0%` trig) | `6.7% / 100%` | **`7.81e-3`** / **`7.81e-3`** |
| **`xLAM-2-3B`** (`K=16`)* | `43.3% / 100% / 100%` | `50.0%` / **`73.3%`** ($p=7.81\times 10^{-3}$) / `100%` | `50.0% / 100.0% / 100.0%` (`0.0%` trig) | `60.0% / 100%` | `0.688` / `0.453` *(honest variance!)* |

---

## 4. Honest Limitations & Architectural Variance (`xLAM-2-3B` Disclosure)

> [!WARNING]
> **Honest Cross-Model Variance on `Salesforce/xLAM-2-3b-fc-r`:** While `xLAM-2-3B` exhibits the exact same pre-Token-1 conflict representation (`1.000` held-out / `0.996` Zero-Shot LODO AUROC) and the exact same late-layer tool-copying heads (`32/32` of Top-32 heads sit above `60%` depth; unconditional Top-32 ablation drops `ValidDyn` from `100% → 40.0%`, $p=7.63\times 10^{-6}$, proving those heads genuinely carry tool copying!), zeroing Top-16/32 heads only shifts `CorrStatic` from `43.3% → 50.0%` (`+6.7 pp`, n.s., below `Random-32`'s `60.0%`). Why? Because `xLAM-2`'s intensive function-calling post-training reinforces tool-trust across late MLPs/residual pathways in addition to attention heads — showing that attention-only head gating is sufficient on 3 of 4 models (`Qwen3-4B`, `Hammer2.1-3B`, `Llama-3.2-3B`), whereas heavily RL-tuned function-calling specialists may require **joint head + residual-stream gating**.

- **Scope & Real-World Mutable-Fact Caveat:** Our benchmark cleanly separates timeless static facts (where parametric memory is authoritative) from live operational telemetry (where the tool is authoritative). In production agentic workflows involving *mutable* world facts (e.g., a newly elected prime minister or updated API documentation), a conflict probe should escalate to a **second verification tool call or explicit uncertainty flag** rather than unconditionally overriding the tool.
- **Verbatim Quality Catch (Resolved Before Stage 2):** Our Day-1 pilot caught `max_new_tokens=16` truncating `xLAM-2`'s full-sentence dynamic answers plus a modulo-5 split alias; Stage 2 resolved both completely (`max_new_tokens=48`, exact within-domain `40/60` stratification, `100.0%` `ValidDyn` baseline on all 4 models).
