# GhostLoop Technical Report: Zero-Inference-Overhead Entropy-Triggered Tail-Loop Scaffolding Across Hybrid SSMs and Standard Transformers

**Version 0.1.0 · November 2026**

---

## Abstract

We introduce **GhostLoop**, a training-only, zero-router recurrent scaffolding method that attaches `~0.01%` auxiliary parameters (zero-initialized pass embeddings, zero-initialized per-channel residual gates, and cloned tail RMSNorm weights) to the last $K=8$ layers of a pretrained CausalLM during supervised fine-tuning (SFT), recycles high-entropy tokens through those shared tail layers for up to $R=3$ refinement passes using an exact Triton online-softmax entropy kernel, and **discards the scaffolding completely upon export**—producing a 100% standard HuggingFace BF16 checkpoint with zero extra inference parameters, zero architectural modifications, zero extra inference latency, and native `vLLM` compatibility.

Across **four distinct model architectures** (`Qwen3.5-0.8B` hybrid Gated DeltaNet on a separate pilot branch, `IBM Granite-4.0-H-1B` hybrid Mamba-2 + Attention, `Qwen2.5-1.5B` Base/Instruct classic Transformers, and `Qwen3-1.7B` QK-Norm Transformer) and **paired controls** (`Pure` full-parameter SFT across LR sweeps, parameter-matched shallow `Adapter` shock absorbers sharing the same 80-step frozen warmup, and merged `LoRA`), we uncover a clean **two-pillar mechanism**:

1. **Pillar 1 — Recurrent Depth Gains on Hybrid Linear-Attention / SSMs**: Because fixed-size recurrent states bottleneck single-pass reasoning depth, GhostLoop yields genuine target-domain accuracy gains *above* shallow shock absorbers with zero extra inference cost (`Qwen3.5-0.8B` pilot: `+6.7` vs `Pure` / `+3.0` vs `Adapter`, $p=0.035$; `IBM Granite-4.0-H-1B`: `321 → 325 → 329` on `Dual-420`, `Extreme +4.17 pp`, `KL(MATH-500) -47.9%`).
2. **Pillar 2 — Surgical Locality & Zero-Replay Continual SFT on Standard Transformers**: On full-attention backbones, weight sharing across tail passes anchors tail-layer Frobenius drift (`L20..L27` drift `12.5%–14.2%` lower than `Pure` and $5/5$ significantly lower than `Adapter`, $t=-13.71, p=0.00016$), creating a genuine **Pareto shift** in surgical fine-tuning:
   - On **L3 Surgical Tool-Calling** (zero negative replay), GhostLoop strictly Pareto-dominates `Pure` at all three tested learning rates (`1.5e-6`, `3e-6`, `5e-6`) on **Target Exact / Multi-Tool vs. Ring-2 Chat Spillover (`KL_R2`)**, cutting normal English chat spillover **8×** (`0.5%` vs `4.0%`, vs `LoRA 92.8%`) at `1.5e-6` and cutting cross-lingual Chinese spillover **~10×** (`6.4%` vs `62.8%`, vs `LoRA 73.6%`) at `5e-6`.
   - On **L4 Zero-Replay Sequential Continual SFT** (`Skill A: JSON Math → Skill B: RPC2 Tool-Calling`), two-stage `GhostLoop(A) → GhostLoop(B)` retains `97.7%` valid JSON / `94.3%` strict schema / `54.59%` GSM8K acc (**`98.6%` relative retention** vs `55.34%` start) on Skill A while mastering Skill B (`99.8%` RPC / `91.3%` multi-tool) and ranking **#1 across all 8 arms on both Native Math (`51.42%`) and Non-Math (`73.46%`)**—whereas `LoRA (r=16)` catastrophically collapses Skill A (`57.5% → 24.0%`, SVAMP `70.6% → 17.4%`).

We transparently report **every boundary condition and negative result**, including low-shock SFT (`NuminaMath-CoT 10K`, `val_ce=0.58`), intra-template pure semantic refusal with zero negative examples (Ring 1), high-LR (`5e-6`) Ring-2/Ring-2.5 `100%` spillover in L4 two-stage stacking, high-LR saturation on easy syntax tasks, Granite Mamba-2's leakier Ring-2 prior, and three eliminated architectural ablations (`v2`, `v3`, `MidLoop`).

---

## 1. Method & Systems Engineering

### 1.1 Zero-Init Tail-Loop Scaffolding (`TailLoop-v1`)
Given an $N$-layer decoder backbone (`L_0 .. L_{N-1}`) with hidden size $D$:
1. **Pass 1 (Standard Backbone)**: Run all $N$ layers normally to obtain pre-norm hidden states $h^{(0)} \in \mathbb{R}^{B \times T \times D}$ and post-norm Pass-1 states $h_{\text{p1}} = \text{Norm}(h^{(0)})$.
2. **Exact Full-Vocabulary Entropy Routing (Zero Router)**: Compute exact FP32 next-token Shannon entropy
   $$H(h_i) = \log \sum_{v=1}^{V} e^{z_{i,v}} - \sum_{v=1}^{V} p_{i,v} z_{i,v}$$
   exclusively over output-predicting positions using a fused Triton online-softmax kernel (`_entropy_only_kernel` in `ghostloop/scaffolding.py`) that never materializes FP32 `[B, T, V]` tensors.
3. **Sparse Compacted Tail Recycling (Up to $R=3$ Extra Passes)**: Select high-entropy positions (annealed per-sequence Top-$k$ during warmup/first 70% of unfrozen training, then threshold $\tau_H = 0.15$) and bounce only those compacted active tokens through the **shared last $K=8$ layers** (`L_{N-8} .. L_{N-1}`). For pass $r \in \{0, 1, 2\}$ and tail layer $k \in \{0, \dots, 7\}$, the scaffolding adds only:
   - Pass entry embedding $e_r \in \mathbb{R}^D$ (zero-init),
   - Cloned RMSNorm weights $\gamma^{\text{in}}_{r,k}, \gamma^{\text{post}}_{r,k} \in \mathbb{R}^D$ (cloned from backbone layer $N-K+k$),
   - Zero-initialized per-channel residual gates $g^{\text{attn}}_{r,k}, g^{\text{mlp}}_{r,k} \in \mathbb{R}^D$ applied via $\tanh(g)$:
   $$h \leftarrow h + \tanh(g^{\text{attn}}_{r,k}) \odot \text{Mixer}_{N-K+k}(\text{RMSNorm}(h; \gamma^{\text{in}}_{r,k}))$$
   $$h \leftarrow h + \tanh(g^{\text{mlp}}_{r,k}) \odot \text{MLP}_{N-K+k}(\text{RMSNorm}(h; \gamma^{\text{post}}_{r,k}))$$
   Because $e_r = 0$ and $\tanh(0) = 0$, **Step-0 functional identity is bit-exact** ($\max |h_{\text{ghost}} - h_{\text{std}}| = 0.000\text{e+00}$). Total auxiliary parameter count is $(R \cdot K \cdot 4 + R) D \approx 152\text{K}$ for $D=1536$ (**`0.0099%`** of a 1.5B backbone).
4. **Two-Phase Schedule (80-Step Frozen Shock Absorber + Symmetric Multi-Exit SFT)**:
   - **Steps `0..79` (Frozen Backbone)**: Backbone weights stay frozen (`lr_backbone = 0`); only the `~0.01%` scaffolding adapts (`aux_lr = 2.5e-3`), absorbing the sharpest initial format/distribution shock (e.g., dropping validation CE from `1.83 → 0.86` or `3.22 → 0.70`) before backbone weights move.
   - **Unfrozen Training (Matched Backbone Update Budget)**: Unfrozen batches and seeds are strictly paired across `Pure`, `Adapter`, `LoRA`, and `GhostLoop`. The backbone unfreezes (`backbone_lr ∈ [1.5e-6, 5e-6]`, cosine decay to `0.1×`) under symmetric Multi-Exit cross-entropy:
     $$\mathcal{L} = \frac{\mathcal{L}_{\text{CE}}(h_{\text{final}}, y) + \lambda_{\text{p1}} \mathcal{L}_{\text{CE}}(h_{\text{p1}}, y)}{1 + \lambda_{\text{p1}}}, \qquad \lambda_{\text{p1}} = 0.35$$
5. **Zero-Extra-Cost Export**: Discard `GhostLoopModule` completely and export `model.save_pretrained(..., dtype=bfloat16)` as a 100% standard HuggingFace checkpoint.

### 1.2 Measured Memory Footprint & Hybrid Mamba-2 Systems Optimizations
- **Checkpointed Chunked Dual-Exit CE (`chunk_size=256`)**: Eliminates peak `[N, V]` FP32 logit retention so 1.5B full-parameter FP32+AdamW training fits comfortably on a 40 GB A100 without OOM. **Measured peak VRAM on `NVIDIA A100-SXM4-40GB` (`Qwen2.5-1.5B-Instruct`, `1.54B` params, FP32 master weights + standard `AdamW` + BF16 autocast + gradient checkpointing)**:
  - Phase-1 frozen warmup (`B=16, T=576`): `14.95 GiB` allocated / `15.12 GiB` reserved.
  - Phase-2 unfrozen full-parameter `GhostLoop` (`B=16, T=576`, incl. `optimizer.step()`): **`28.91 GiB` allocated / `29.29 GiB` reserved** (vs. `Pure` SFT `28.84 / 29.33 GiB` — GhostLoop adds only **`+0.07 GiB`** over standard full-parameter SFT).
  - Toy full-parameter `GhostLoop` (`B=4, T=256`, incl. `optimizer.step()`): `28.80 GiB` allocated / `29.40 GiB` reserved (dominated by `~23 GiB` FP32 weights + grads + AdamW `m, v` states).
  - `--mode lora` (`r=16, B=16, T=576`, BF16 frozen base): `17.80 GiB` allocated / `18.53 GiB` reserved.
- **Exact Tensor-Core Einsum Mamba-2 SSD (`patch_granite_mamba2_einsum`)**: HuggingFace's fallback PyTorch Mamba-2 path (`GraniteMoeHybrid`) broadcasts a 6D `(B, C, 256, 256, 48, 128)` tensor (~60 GiB OOM without `mamba_ssm`). Replacing it with exact `torch.einsum` (`chunk_size=64`) plus µP scaling (`embedding_multiplier`, `residual_multiplier`, `logits_scaling`) reduces Mamba-2 activation memory by ~1000× while matching HF's exact output (`mean |diff| = 1.87e-6`, Step-0 identity `0.000e+00`).

---

## 2. Pillar 1 — Hybrid Linear-Attention / SSM Validation

<p align="center">
  <img src="./assets/pillar1_ssm_and_anchor.svg" alt="GhostLoop Pillar 1 Hybrid SSM Monotonic Depth Gains and Cross-Architecture Tail-Layer Anchor Effect" width="960">
</p>

### 2.1 `Qwen3.5-0.8B` (24L Hybrid GDN, 3×3 Paired Seeds — Pilot Study)
> **Reproducibility Tier**: **Pilot summary only** (conducted on a separate prototype branch with native GDN `linear_attn` and a sealed private test set; not reproducible from `v0.1.0` alone).

- **Setup**: `r2-unified-sft-v2` (10K Chinese math, `Step-0 val_ce = 1.3957`, `lr=3e-6`, 3 paired seeds, all arms converge to matched `val_ce_p1 = 0.0325–0.0330`, standard 24L export).
- **Results**:
  - Sealed `ElemMath-v2 (100q, private)`: `Base 27` → `Pure24L 30.0 ± 2.7` → `Adapter24L 33.7 ± 3.2` → **`GhostLoop 36.7 ± 4.0`** (`+6.7` vs `Pure` 3/3 wins, $t=3.78$; **`+3.0` vs `Adapter` 3/3 wins, $t=5.20, p=0.035$**).
  - Public `MGSM-zh (250q)`: `Base 27.60%` → `Pure24L 28.53%` → `Adapter24L 29.07%` → **`GhostLoop 30.40%`** (`+1.87 pp` vs `Pure`, 3/3 wins).

### 2.2 Non-Qwen Replication: `IBM Granite-4.0-H-1B` (40L: 36 Mamba-2 + 4 Attn, 1.46B)
> **Reproducibility Tier**: **Requires external `--eval-file`** for synthetic `Dual-420`; all machine-verified JSONs are archived in `results/published_runs/granite4-h-1b-dual420-s42/`.

To rule out a Qwen3.5-specific coincidence, we tested a 100% non-Qwen hybrid SSM (`IBM Granite-4.0-H-1B`, `Dual-420` 9K algorithmic reasoning, `Step-0 val_ce = 1.2142`, `lr=3e-6`, `seed=42`, standard 40L export). All values below match the raw archived JSONs (`eval_dual420_4arm.json`, `eval_public_vllm_4arm.json`, `eval_nonmath_granite4_4arm.json`, `audit_mechanistic_granite4_s42.json`):

| Arm (`Granite-4.0-H-1B`, 40L Standard Export) | `Dual-420` (420q) | `Extreme` (Hardest) | `Graph` | `CSP` | OOD Math (3,069q) | Non-Math (4,377q) | `KL(MATH-500)` | `KL(ARC-C)` | Tail Drift (`L32..39`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `105` (`25.00%`) | `12.50%` | `16.67%` | `20.67%` | `57.00%` | `61.75%` | `—` | `—` | `—` |
| `Pure40L` | `321` (`76.43%`) | `58.33%` | `76.67%` | `65.33%` | `54.62%` | `60.56%` | `0.8327` | `0.1710` | `0.390e-3` |
| `Adapter40L` *(param-matched)* | `325` (`77.38%`, `+4`) | `59.17%` | `76.00%` | `66.00%` | `52.07%` | `59.66%` | `0.4954` | `0.1729` | `0.363e-3` |
| **`TailLoop-v1` (GhostLoop)** | **`329` (`78.33%`, `+8` / `+4` vs Adp)** | **`62.50%` (`+4.17 pp`)** | **`78.67%`** | **`66.67%`** | `53.21%` | `59.86%` | **`0.4335` (`-47.9%`)** | **`0.1551`** | **`0.359e-3`** |

**Conclusion**: Identical monotonic staircase `Base → Pure → Adapter → GhostLoop` on a non-Qwen Mamba-2 model confirms architectural affinity between GhostLoop and fixed-state linear-attention/SSM layers, with `TailLoop-v1` cutting `KL(MATH-500)` by `47.9%` vs. `Pure` and beating `Adapter` on OOD Math (`+1.14 pp`) and `KL(MATH-500)`, while transparently trading `-1.41 pp` on OOD Math (`53.21%` vs. `Pure`'s `54.62%`) and `-0.70 pp` on Non-Math (`59.86%` vs. `60.56%`).

---

## 3. Pillar 2 — Full-Attention Transformers & Mechanistic Anchor Effect

### 3.1 `Qwen2.5-1.5B` (Base + Instruct, Pooled $n=8$ Seeds) & `Qwen3-1.7B` on `Dual-420`
> **Reproducibility Tier**: **Requires external `--eval-file`** for synthetic `Dual-420`; all machine-verified JSONs are archived in `results/published_runs/` (`instruct_5seed_and_pool8_stats_20261130.json`, `audit_mechanistic_instruct_5seed.json`, `qwen3-1.7b-dual420-s42/`). Error bars report **sample standard deviation (SD, ddof=1)**.

| Suite & Arm (Standard 28L Export) | `Dual-420` (420q) | OOD Math (3,069q) | `GSM8K` | `MATH-500` | Non-Math (4,377q) | `KL(MATH-500)` | Tail Drift (`L20..27`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B-Instruct` (`n=5` seeds)** | *(Base 118)* | *(Base 53.14%)* | *(59.14%)* | *(34.00%)* | *(Base 73.96%)* | — | — |
| `Pure28L` | `325.40 ± 8.08` | `48.62 ± 0.91%` | `51.48%` | `30.16%` | `74.05%` | `1.0985 ± 0.032` | `2.022e-3` |
| `Adapter28L` | `326.20 ± 5.45` | `48.53 ± 1.87%` | `51.34%` | `30.32%` | `73.81%` | `0.9321 ± 0.044` | `1.813e-3` |
| **`TailLoop-v1` (GhostLoop)** | **`326.40 ± 6.43`** | **`49.83 ± 0.86%`** *(4/5 vs Pure/Adp)* | **`53.55%`** | **`31.48%`** | `74.04%` | **`0.9067 ± 0.038`** *(`-17.5%`, $p=1.8\times 10^{-5}$)* | **`1.769e-3`** *(`-12.5%` vs Pure; $t=-13.71, p=0.00016$ vs Adp)* |
| **`Qwen2.5-1.5B` Pooled (`n=8`: 5 Inst + 3 Base)** | — | — | — | — | — | — | — |
| `Pure28L` | `323.13` | `49.42 ± 1.63%` | `53.23%` | `30.80%` | `74.07%` | — | — |
| `Adapter28L` | `325.25` | `49.77 ± 2.32%` | `54.02%` | `30.83%` | `73.96%` | — | — |
| **`TailLoop-v1` (GhostLoop)** | `324.88` | **`50.13 ± 0.83%`** *(half var)* | **`55.12%`** *($p=0.052$)* | **`31.45%`** | **`74.22%`** *(6/8 vs Adp, $p=0.050$)* | — | — |
| **`Qwen3-1.7B` (28L QK-Norm, `val_ce=2.34`, `s42`)** | *(Base 82)* | — | — | — | — | — | — |
| `Pure28L` | **`343`** | `60.70%` | `65.81%` | `46.80%` | — | `1.3515` | `0.709e-3` |
| `Adapter28L` | `336` (`-7`) | `60.01%` | `65.13%` | `46.20%` | — | **`0.9857`** | `0.656e-3` |
| **`TailLoop-v1` (GhostLoop)** | `341` *(`CSP 70.7% #1`, `+5` vs Adp)* | `60.58%` | **`66.11%`** | **`47.40%`** | — | `1.0492` *(`-22.4%` vs Pure)* | **`0.608e-3` (`-14.2%` vs Pure / `-7.3%` vs Adp)** |

**The GhostLoop Anchor Effect**: Across all 5 Instruct seeds AND Qwen3-1.7B AND Granite-4.0-H-1B, sharing `L_{N-8}..L_{N-1}` across Pass-1 and Loop passes constrains tail-layer parameter movement significantly tighter than *even* an identically-budgeted 80-step frozen `Adapter` ($t=-13.71, p=0.00016$).

---

## 4. Surgical Fine-Tuning & Four-Level Granularity Study

*(All tables below use explicit `lr=` notation; archived JSON records retain compact internal IDs such as `pure_1.5e6`.)*

### 4.1 Experiment 1 — 10-Arm Pareto Frontier Control on Pure Format-Conversion SFT
> **Reproducibility Tier**: **Public end-to-end reproducible** via `benchmarks/build_pure_format_json.py`, `ghostloop/trainer.py`, and `benchmarks/eval_pure_format_vllm.py`. Source JSON: `results/surgical_20261130/pareto_summary_10arm.json`.

<p align="center">
  <img src="./assets/pareto_10arm_and_granite_l3.svg" alt="GhostLoop Experiment 1 10-Arm Pure-Format Pareto Control and Experiment 4 IBM Granite-4.0-H L3 Audit" width="960">
</p>

To eliminate knowledge confounds, we generated 6,416 unfiltered English `gsm8k_train` solutions from `Qwen2.5-1.5B-Instruct` itself and reformatted them verbatim into minified compact JSON v2 (`{"v":"2.0","n":...,"t":[{"k":1,"x":"..."}],"a":"..."}`, bare prompt `Question: ...\nAnswer:\n`, `Step-0 val_ce = 1.3490`). Crucially, we ran a **10-arm Pareto control sweep** to test whether lower spillover was merely equivalent to using a smaller LR on `Pure` or using `LoRA`.

| Arm (`Qwen2.5-1.5B-Instruct`, `s42`) | `valCE` | GSM8K JSON / Strict / Acc | SVAMP Strict / Acc | ZH Spillover (`MGSM-zh`) | `KL_ZH` | Native Math (3,069q) | Non-Math (4,377q) | `KL_M5` / `KL_ARC` | Total `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `—` | `0.0 / 0.0 / 0.00` | `0.0 / 0.00` | `0.0%` | `—` | `—` | `73.96%` | `—` | `—` |
| `Pure (lr=1.5e-6)` | `0.0795` | `98.2 / 84.9 / 55.19` | `95.2 / 71.60` | `41.2%` | `0.94` | **`54.62%`** | `74.15%` | `0.178 / 0.024` | `1.18` |
| **`TailLoop-v1 (lr=2.5e-6)`** | `0.0763` | `95.2 / 81.7 / 54.89` | `97.0 / 69.90` | **`26.4%`** | **`0.83`** | `53.83%` | `74.24%` | `0.214 / 0.054` | `1.54` |
| `Pure (lr=3e-6)` | `0.0734` | `94.7 / 84.1 / 56.25` | `98.0 / 70.10` | `66.0%` | `1.70` | `50.85%` | `73.77%` | `0.276 / 0.183` | `1.88` |
| **`TailLoop-v1 (lr=5e-6)`** | `0.0753` | `97.2 / 87.6 / 55.34` | `98.3 / 69.20` | `66.8%` | `1.68` | `52.42%` | **`74.28%`** | `0.412 / 0.192` | `2.69` |
| `Pure (lr=5e-6)` | `0.0735` | `97.3 / 86.8 / 57.54` | `98.4 / 70.60` | `92.8%` | `3.54` | `51.68%` | `73.22%` | `0.490 / 0.333` | `2.79` |
| `Adapter (lr=5e-6)` | `0.0735` | `96.8 / 86.0 / 57.09` | `98.0 / 71.20` | `92.8%` | `3.54` | `50.64%` | `73.91%` | `0.422 / 0.172` | `2.67` |
| `LoRA (r=32, lr=5e-5)` | `0.0731` | `97.9 / 88.9 / 54.21` | `98.3 / 70.70` | `49.2%` | `1.73` | `52.35%` | `73.43%` | `0.514 / 0.227` | `4.75` |
| `LoRA (r=16, lr=1e-4)` | `0.0713` | `97.0 / 82.6 / 55.80` | `97.6 / 70.30` | `49.6%` | `1.75` | `52.24%` | `73.67%` | `0.635 / 0.330` | `6.39` |
| `TailLoop-v1 (lr=7e-6)` | `0.0782` | `96.6 / 87.4 / 55.88` | `98.5 / 69.40` | `88.4%` | `2.46` | `51.31%` | `73.40%` | `0.471 / 0.403` | `3.59` |
| `TailLoop-v1 (lr=5e-6, 1.5ep)` | `0.0794` | `95.2 / 87.7 / 53.45` | `96.7 / 69.30` | `91.2%` | `3.68` | `52.35%` | `74.14%` | `0.561 / 0.227` | `3.16` |

**Honest Findings**:
1. On this easy syntax task, `Pure (lr=1.5e-6)` already works very well (`41.2%` spillover, `54.62%` NatM), and pushing `TailLoop-v1` to `7e-6` or `1.5ep` breaks cross-lingual isolation (`88–91%` spillover) and increases Pass-1 export gap (`valCE` `0.078–0.079`).
2. **Non-trivial geometric locality is nonetheless proven**:
   - `TailLoop-v1 (lr=2.5e-6)` has a **30% larger weight norm** (`L2=1.54` vs `Pure (lr=1.5e-6)`'s `1.18`) and **lower `valCE`** (`0.0763 < 0.0795`), yet achieves **`14.8 pp` LOWER Chinese spillover (`26.4% vs 41.2%`)** and lower `KL_ZH` (`0.83 vs 0.94`).
   - At matched `L2` (`2.69 vs 2.67`), `TailLoop-v1 (lr=5e-6)` halves `KL_ZH` vs `Adapter (lr=5e-6)` (`1.68 vs 3.54`), cuts spillover by `26.0 pp`, and improves Native Math by `+1.78 pp`.

### 4.2 Experiment 2 — L3 Non-Math Surgical Tool-Calling & 4-Ring Concentric Granularity (`Qwen2.5-1.5B-Instruct`)
> **Reproducibility Tier**: **Public end-to-end reproducible** via `scripts/repro_l3_toolcall.sh`. Source JSONs: `results/surgical_20261130/exp2_toolcall_summary.json`, `results/surgical_20261130/audit_mechanistic_6arm.json`, `results/surgical_20261130/audit_mechanistic_closure.json`.

<p align="center">
  <img src="./assets/surgical_pareto_l3.svg" alt="GhostLoop L3 Surgical Tool-Calling Pareto Frontier and L4 Zero-Replay Continual SFT Retention" width="960">
</p>

Built from `glaiveai/glaive-function-calling-v2` with strict API-function-disjoint train/val/test splits (`4,437` positive calls across `374` APIs; `600` unseen-API test calls across `161` APIs; custom `<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>` envelope; `Step-0 val_ce = 3.2154`; **ZERO negative examples in training**).

| Arm (`Qwen2.5-1.5B-Instruct`) | `valCE` | R0: RPC / Fn / **Exact / Multi** | R1: Irrel `[TOOLS]` FP | R2: No-Tool Chat FP (`KL_R2`) | R2.5: ZH Chat FP (`ZH Acc`) | NatMath / **NonMath** | `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `—` | `0.0 / 0.0 / 0.0 / 0.0` | `0.0%` | `0.0%` (`—`) | `0.0%` (`48.0%`) | `52.92 / 73.96` | `—` |
| `Pure (lr=1.5e-6)` | `0.0184` | `99.8 / 99.8 / 87.3 / 89.0` | `100.0%` | `4.0%` (`0.32`) | `0.0%` (`48.0%`) | `54.01 / 74.06` | `1.04` |
| **`TailLoop-v1 (lr=1.5e-6)`** | `0.0191` | `99.8 / 99.8 /` **`88.0 / 90.2`** | `99.8%` | **`0.5%`** (`0.23`) | **`0.0%`** (`48.0%`) | `54.06 / 73.92` | `0.98` |
| `Pure (lr=3e-6)` | `0.0162` | `99.7 / 99.7 / 88.2 / 90.8` | `100.0%` | `57.0%` (`2.22`) | `0.0%` (`45.2%`) | `54.93 / 73.93` | `1.71` |
| **`TailLoop-v1 (lr=3e-6)`** | `0.0167` | **`100.0 / 100.0 / 88.5 / 91.9`** | `100.0%` | **`53.2%`** (`1.72`) | **`0.0%`** (`38.8%`) | `55.01 /` **`74.35`** | `1.64` |
| `Pure (lr=5e-6)` | `0.0176` | `99.8 / 99.8 / 88.7 / 90.8` | `100.0%` | `87.5%` (`6.23`) | `62.8%` (`15.2%`) | `55.29 / 73.81` | `2.55` |
| `Adapter (lr=5e-6)` | `0.0174` | `99.8 / 99.8 / 88.0 / 91.3` | `100.0%` | `86.0%` (`5.33`) | `35.6%` (`18.8%`) | `54.10 / 73.88` | `2.44` |
| **`TailLoop-v1 (lr=5e-6)`** | `0.0170` | `99.7 / 99.7 /` **`88.7 / 90.8`** | `100.0%` | **`77.8%`** (`4.56`) | **`6.4%`** (`31.2%`) | `54.28 / 73.75` | `2.48` |
| `LoRA (r=16, lr=1e-4)` | `0.0175` | `100.0 / 100.0 / 87.8 / 90.2` | `100.0%` | **`92.8%`** (`9.23`) | **`73.6%`** (`11.2%`) | `52.22 / 74.29` | `5.79` |

**Key Result**: `TailLoop-v1` strictly Pareto-dominates `Pure` across **all 3 matched learning rates (`1.5e-6`, `3e-6`, `5e-6`)** on **Target Exact / Multi-Tool vs. Ring-2 Chat Spillover (`KL_R2`)** and decisively beats `LoRA` (which suffers `L2=5.79`, `92.8%` English chat pollution, and `73.6%` Chinese pollution). Note transparently that at `3e-6` Ring-2.5 `ZH Acc` dips `-6.4 pp` (`38.8%` vs `Pure`'s `45.2%`) and at `5e-6` `NatMath` is `54.28%` vs `Pure`'s `55.29%`—making `lr=1.5e-6` the cleanest low-spillover operating point. Meanwhile, Ring 1 (`99.8%–100%` FP across all methods) cleanly pinpoints the physical granularity boundary of zero-negative training.

### 4.3 Experiment 3 — L4 Zero-Replay Sequential Continual Multi-Skill Stacking (`A: JSON Math → B: RPC2 Tool-Calling`)
> **Reproducibility Tier**: **Public end-to-end reproducible** via `scripts/repro_l4_continual.sh`. Source JSONs: `results/surgical_20261130/exp3_l4_summary.json`, `results/surgical_20261130/audit_mechanistic_l4_vs_A.json`.

Starting from the identical Skill-A checkpoint (`Pure(A)`), plus an end-to-end two-stage `TailLoop(A) → TailLoop(B)` chain, all Stage-B runs train on `toolcall_rpc_v1` with **zero replay of Skill A**.

| Sequential Arm (`A → B`, Zero Replay) | A: GSM8K JSON / Strict / **Acc** | A: SVAMP Strict / **Acc** | B: RPC / **Exact / Multi** | NatMath / **NonMath** | `KL_M5` (vs A) / `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Ref `SkillA (Pure, lr=5e-6)`* | *`97.3 / 86.8 / 57.54`* | *`98.4 / 70.60`* | *`0.0 / 0.0 / 0.0`* | *`51.68 / 73.22`* | *`—`* |
| *Ref `SkillA (TailLoop, lr=5e-6)`* | *`97.2 / 87.6 / 55.34`* | *`98.3 / 69.20`* | *`0.0 / 0.0 / 0.0`* | *`52.42 / 74.28`* | *`—`* |
| `A → Pure (lr=1.5e-6)` | `97.3 / 89.1 / 56.56` | `98.9 / 69.10` | `99.5 / 87.2 / 89.6` | `50.17 / 73.02` | `0.109 / 1.03` |
| `A → Pure (lr=3e-6)` | `98.0 / 89.3 / 57.47` | `98.3 / 69.20` | `99.5 / 88.0 / 90.2` | `50.60 / 72.68` | `0.218 / 1.67` |
| **`A → TailLoop-v1 (lr=3e-6)`** | **`98.1 / 90.7`** `/ 56.10` | **`98.8 / 69.90`** | `99.3 / 88.0 /` **`91.3`** | `50.41 /` **`73.34`** | **`0.168`** `/ 1.62` |
| `A → Pure (lr=5e-6)` | `89.7 / 85.7 / 48.98` | `82.9 / 57.50` | `99.5 / 88.3 / 91.3` | `46.64 / 72.94` | `0.445 / 2.49` |
| `A → Adapter (lr=5e-6)` | `95.2 / 88.9 / 55.04` | `95.8 / 68.70` | `99.7 / 88.2 / 90.8` | `46.60 / 72.53` | `0.337 / 2.40` |
| **`A → TailLoop-v1 (lr=5e-6)`** | `93.9 / 87.7 /` **`54.36`** | `90.8 /` **`64.80`** | `99.7 /` **`88.7 / 91.3`** | **`50.66`** `/ 72.62` | **`0.216`** `/ 2.45` |
| `A → LoRA (r=16, lr=1e-4)` | **`40.5 / 37.5 / 24.03`** | **`27.2 / 17.40`** | `99.7 / 87.3 / 89.0` | **`38.64 / 72.08`** | `1.340 / 5.66` |
| **`TailLoop(A) → TailLoop(B) (lr=5e-6)`** | **`97.7 / 94.3 / 54.59`** | **`95.7 / 67.20`** | **`99.8`** `/ 88.2 /` **`91.3`** | **`51.42 / 73.46`** | `—` |

**Trade-Off & Negative Spillover Boundary**: While two-stage `TailLoop(A) → TailLoop(B)` ranks #1 across all 8 L4 arms on Native Math (`51.42%`) and Non-Math (`73.46%`) and retains `98.6%` relative GSM8K Skill-A accuracy, note two explicit caveats: (1) at shared start `lr=5e-6`, `Adapter` edges raw Skill-A JSON acc (`55.04 / 68.70` vs. `54.36 / 64.80`), while its Native Math (`46.60%`) is `-4.06 pp` below `TailLoop-v1 (lr=5e-6)` (`50.66%`)—a `-5.08 pp` drop from its Stage-A start (`51.68%`); (2) on Ring-2 English chat and Ring-2.5 Chinese near-template probes, the `lr=5e-6` two-stage chain (`TailLoop(A) → TailLoop(B)`) still saturates to **`100%` false RPC triggers** (matching `Pure (lr=5e-6)`, `Adapter (lr=5e-6)`, and `LoRA`). Low chat spillover requires low LR (`1.5e-6`) or explicit negative chat samples.

### 4.4 Experiment 4 — Cross-Architecture L3 Contrast on `IBM Granite-4.0-H-1B` (Mamba-2 Hybrid)
> **Reproducibility Tier**: **Public end-to-end reproducible** via `scripts/repro_l3_toolcall.sh ibm-granite/granite-4.0-h-1b ...`. Source JSONs: `results/surgical_20261130/exp4_granite_summary.json`, `results/surgical_20261130/audit_mechanistic_granite.json` (`Step-0 val_ce = 2.7555`).

| Arm (`Granite-4.0-H-1B`, 36 Mamba-2 + 4 Attn) | `valCE` | R0: Exact / **Multi** | R1 FP | R2 FP (`KL_R2`) | R2.5 ZH FP (`ZH Acc` / `KL_ZH`) | **NatMath / NonMath** | `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Granite-Base` | `—` | `0.0 / 0.0` | `0.0%` | `0.0%` (`—`) | `0.0%` (`37.6% / —`) | `57.00 / 61.75` | `—` |
| `Pure (lr=1.5e-6)` | `0.0131` | `90.3 / 92.5` | `100.0%` | `96.2%` (`5.66`) | `0.8%` (`20.0% / 0.25`) | `56.35 / 60.99` | `0.82` |
| **`TailLoop-v1 (lr=1.5e-6)`** | `0.0140` | `90.0 / 91.9` | `100.0%` | **`94.0%`** (`5.38`) | `0.8%` (**`25.2%`** `/ 0.22`) | `56.23 /` **`61.43`** | `0.78` |
| `Pure (lr=4e-6)` | `0.0167` | `90.2 / 90.8` | `100.0%` | `100.0%` (`16.31`) | `100.0%` (`1.2% / 4.16`) | `54.84 / 61.61` | `1.83` |
| `Adapter (lr=4e-6)` | `0.0152` | `91.2 / 91.3` | `100.0%` | `100.0%` (`14.48`) | `100.0%` (`1.2% / 2.79`) | `55.12 / 60.86` | `1.80` |
| **`TailLoop-v1 (lr=4e-6)`** | `0.0172` | `90.5 /` **`91.9`** | `100.0%` | `100.0%` (**`13.36`**) | `100.0%` (`1.2% /` **`2.67`**) | **`55.99`** `/ 60.77` | `1.78` |
| `LoRA (r=16, lr=1e-4)` | `0.0131` | `90.5 / 91.3` | `100.0%` | `100.0%` (`14.57`) | `100.0%` (`1.2% / 2.19`) | `56.24 / 60.80` | `4.87` |

**Architectural Contrast**: Fixed-size Mamba-2 states bind shared `User:/Assistant:` priors much more aggressively than Full Attention (`Pure (lr=1.5e-6)` already spills `96.2%` on Ring 2 vs `4.0%` on Qwen2.5), saturating binary Ring-2 triggers at `4e-6`. Even so, GhostLoop reproduces the exact same mechanistic pattern (`embed` absorbs local syntax while `early/mid/tail` layers stay quietest), cutting `KL_R2` (`-18%`), `KL_ZH` (`-36%`), `KL_M500` (`-25.5%`), lifting `1.5e-6` Chinese reasoning (`+5.2 pp`) & Non-Math (`+0.44 pp`), and lifting `4e-6` Multi-Tool Exact (`+1.1 pp`) & Native Math (`+1.15 pp`).

---

## 5. Complete Record of Negative Results & Eliminated Ablations

To prevent wasted effort and preserve full scientific honesty, we document every failed or bounded experiment:

1. **Low-Shock In-Distribution SFT (`Qwen2.5-1.5B-Base + NuminaMath-CoT 10K`, `Step-0 val_ce = 0.5837`)**:
   - Standard `Pure` outperformed scaffolding on OOD Chinese `MGSM-zh` (`52.4%` vs `49.2%`) and Non-Math (`72.63%` vs `71.79%`), though GhostLoop edged English GSM8K (`70.13%` vs `69.52%`) and SVAMP (`84.0%` vs `83.6%`). **Takeaway**: Do not add shock-absorbing scaffolding when initial shock is already low (`val_ce < 0.8`).
2. **Asymmetric Winner-Gated Loss + Winner KL Distillation (`GhostLoop-v2`, `kd=0.20`)**:
   - Degraded `MATH-500` to `42.2%` and Non-Math to `70.67%` on `Numina10K`. **Eliminated.**
3. **Full-Context + RMS Scaling + Progressive Dismantling (`GhostLoop-v3`)**:
   - Recovered `MATH-500` to `45.0%` on `Numina10K` but offered no systematic gain over simpler `TailLoop-v1` in high-shock regimes. Kept only as optional ablation flags; **`TailLoop-v1` is the default**.
4. **Mid-Layer Looping (`MidLoop L12..L19` on 28L `Qwen2.5-1.5B`)**:
   - Looked strong on a single seed (`s42`: `332/420`), but 6-seed testing revealed higher variance and statistically significant OOD math regressions (`Instruct GSM8K -1.97 pp, p=0.0019`; `Base MATH-500 -2.00 pp, p=0.0099`). Keeping `MidLoop` enabled at inference also degraded accuracy (`326 → 316/310`). **Eliminated.**
5. **Below-Capability SFT (`Qwen2.5-1.5B-Base + r2-sft-v2`)**:
   - `Pure` degraded below untouched `Base` (`38 < 41`); `TailLoop-v1` held `41/100` (anti-degradation only, not counted as positive learning evidence).
6. **Zero-Negative Ring-1 Semantic Isolation & High-LR L4 Near-Template Spillover**:
   - Across both Qwen2.5 and Granite-4.0-H, all methods (`Pure`, `Adapter`, `LoRA`, `GhostLoop`) hit `99.8%–100%` false triggers on Ring 1 when `[TOOLS]` is present with zero negative examples. Likewise, in L4 two-stage stacking at `lr=5e-6`, Ring-2 English chat and Ring-2.5 Chinese spillover both saturate to `100%` across all high-LR arms. Negative training samples remain necessary for intra-template semantic refusal and high-LR chat suppression.

---

## 6. Reproducibility & Verification Artifacts

All numeric claims for `Qwen2.5-1.5B`, `Qwen3-1.7B`, and `IBM Granite-4.0-H-1B` in Sections 2.2–5 map directly to machine-generated JSON summaries archived under `results/published_runs/` and `results/surgical_20261130/` (pilot `Qwen3.5-0.8B` GDN scores in §2.1 were produced on a separate prototype branch). Every training run exports 100% standard HuggingFace safetensors weights evaluated under deterministic greedy (`temperature=0.0`) decoding or single-pass log-probability scoring.
