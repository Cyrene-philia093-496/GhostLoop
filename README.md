# GhostLoop (幽灵尾环)

<p align="center">
  <b>Zero-Inference-Overhead Entropy-Triggered Tail-Loop Scaffolding for LLM Fine-Tuning</b><br>
  <i>Recurrent reasoning depth on Hybrid Linear-Attention / SSMs &bull; Surgical low-spillover continual SFT on Standard Transformers</i>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/Docs-%E4%B8%AD%E6%96%87%E7%89%88-brightgreen.svg" alt="中文文档"></a>
  <a href="./docs/V02_EXPLORATION_REPORT.md"><img src="https://img.shields.io/badge/v0.2%20Report-2D%20Scaling%20Law-red.svg" alt="v0.2 Report"></a>
  <a href="./docs/TECHNICAL_REPORT.md"><img src="https://img.shields.io/badge/v0.1%20Technical%20Report-Full%20Results-orange.svg" alt="v0.1 Technical Report"></a>
</p>

**GhostLoop** is a lightweight (`0.0005%–0.01%` training-time auxiliary parameters: zero-init pass embeddings, zero-init per-channel residual gates, and cloned tail RMSNorm weights), zero-router **training-only scaffolding** that recycles high-entropy tokens through the **last $K$ layers** for up to $R$ passes during SFT—then **completely discards the scaffolding at export time**.

The exported checkpoint is a **100% standard HuggingFace BF16 model**: **zero extra parameters, zero architectural changes, zero extra inference latency, and native deployment in `vLLM` / `Transformers`**.

**Contents:** [What's New in v0.2.0](#whats-new-in-v020-2d-architecture--task-type-law) · [At a Glance](#at-a-glance-when-to-use-cost--how-it-compares) · [Key Findings](#key-empirical-findings-4-architectures-strictly-paired-controls) · [Honest Guide](#honest-guide-when-to-use-and-when-not-to-use-ghostloop) · [Installation & Hardware](#installation--hardware-requirements) · [Quickstart](#quickstart) · [Layout](#repository-layout) · [Citation](#citation)

---

## What's New in v0.2.0: 2D Architecture × Task-Type Law

Across **145+ strictly paired runs** spanning `0% / 75% / 90%` linear-attention backbones (`Qwen2.5-1.5B`, `Qwen3-1.7B`, native `Qwen3.5-0.8B` GDN, `IBM Granite-4.0-H-1B` Mamba-2) plus a complete 1:1 `K=1, R=1` re-verification of all v0.1 full-attention benchmarks ([Full v0.2 Report](./docs/V02_EXPLORATION_REPORT.md)), GhostLoop v0.2 establishes a unified **2D Architecture × Task-Type Law** baked directly into `--preset`:

| Architecture × Task Regime | CLI Preset | Resolved `(K, R)` | Headline Empirical Result (Standard Export, `T=0`) | Extra Train Cost |
| :--- | :---: | :---: | :--- | :---: |
| **Full-Attention (`0%` linear)**<br>Surgical / Format / Tool-Calling / Continual SFT (L1, L3, L4) | `--preset surgical` | **`K=1, R=1`**<br>*(`GhostLoop-Micro`)* | Sweeps v0.1 `K=8, R=3`: L1 `2.5e-6` ZH spillover **`8.8%`** vs `26.4%` (**3× cut**); L3 `1.5e-6` R2 **`0.00% (0/400)`**, `3e-6` 3-seed **`32.0%` vs `51.0%`** ($p=0.0069$), `5e-6` ZH **`0.40%`** (**157× cut** vs Pure); Qwen3 L3 **`12.25%`**; L4 `3e-6` **`57.85% > start`**, `5e-6` 3-seed **`56.28%`** ($p=0.037$) | **`0.0005%`** aux (`7,680` params), **`+14.7%`** wall time |
| **Full-Attention (`0%` linear)**<br>Multi-Step Algorithmic Reasoning (`Dual-420`, `CE₀ ≥ 0.8`) | `--preset reasoning` | **`K=8, R=3`**<br>*(`TailLoop-v1`)* | **Sharp reversal**: `K=8, R=3` beats `K=1, R=1` on **`5/5`** Instruct seeds (`+1.95 pp` OOD, $p=0.0228$), **`8/8`** Pooled seeds (`+1.58 pp`, $p=0.0044$), and `Qwen3-1.7B`, because `K=1, R=1` absorbs only `25.4%` shock (`ΔH > 0`) vs `K=8, R=3`'s `52.8%` | **`1.29×`** Pure step time (`1.43×` faster in v0.2) |
| **Hybrid Linear / SSM (`75%` GDN, `90%` Mamba-2)**<br>Multi-Step Reasoning Peak | `--preset reasoning`<br>or `--preset auto` | **`K ≈ 2×interval, R=3`**<br>*(`Qwen3.5: 8,3`; `Granite: 16,3`)* | Identical inverted-U peak at **2 full-attention layers + `R=3`**: `Qwen3.5-0.8B` `341 →` **`349 (+8)`**; `Granite-4.0-H-1B` `321 →` **`335 (+14)`** | `1.23×–1.45×` faster via `@torch.compile` SSD |
| **Hybrid Linear / SSM**<br>OOD Generalization Surge / Hybrid Surgical L3 | `--preset hybrid_full`<br>or `--preset surgical` | **`K=N, R=3`**<br>*(Full-Layer)* | `Qwen3.5 K=24` OOD Math **`39.38% > Base 38.85%`** & L3 ZH spillover `49.2% → 3.6%`; `Granite K=40` `Extreme +6.67 pp` & OOD Math `> Pure` | Zero OOM up to `T=1600`, `K=40` |
| **Low-Shock In-Distribution SFT (`Step-0 CE₀ < 0.8`)** | `--mode pure` | None | Confirmed on `NuminaMath-CoT 10K`: skip scaffolding when `Step-0 val_ce < 0.8` | `1.00×` |

- **Automatic Online Step-80 Diagnosis (`[ghostloop:diag]`)**: `ghostloop-train` now inspects `VAL @80` automatically and saves `step80_diagnosis` into `train_meta.json`—flagging low-shock regimes (`val_ce₀ < 0.8 → pure`) and warning when full-attention `K=1, R=1` under-absorbs deep reasoning shock (`< 30%` CE drop or `ΔH > 0 → --preset reasoning`).
- **Native `Qwen3.5` (GDN + Zero-Centered RMSNorm + 3D MRoPE)** support with verified Step-0 `0.000e+00` identity, plus **Continual SFT Lifecycle CLI** (`--init-aux-ckpt` + `--init-aux-mode sync_norm`; default remains **`Reset`** for 2-stage chains, with `ReuseGate+SyncNorm` fixing 3-stage plasticity collapse).
- **1.23×–1.64× Training Engine Speedup** (zero accuracy drift): vectorized GPU entropy routing, zero-sync split dual-exit CE, BF16 `lm_head` cache, `F.rms_norm`, fused AdamW, adaptive activation checkpointing, and `@torch.compile` Granite Mamba-2 einsum SSD.

<p align="center">
  <img src="./docs/assets/v02_v01parity_k1r1_vs_k8r3.svg" alt="GhostLoop v0.2 Task-Type Split on Full-Attention Models and Step-80 Shock Absorption Diagnostic" width="960">
</p>

<p align="center">
  <img src="./docs/assets/v02_depth_and_r_duality.svg" alt="GhostLoop v0.2 Cross-Architecture Depth and Pass Duality across 0%, 75%, and 90% Linear Attention" width="960">
</p>

---

## At a Glance: When to Use, Cost & How It Compares

- **Use GhostLoop when**: SFT has **high initial distribution shock** (`Step-0 val_ce ≥ 1.2`)—specifically (1) multi-step reasoning on Hybrid SSMs (`Granite-4.0-H`) for free recurrent depth gains, (2) zero-replay continual multi-skill stacking (`A → B`), or (3) structured tool-calling SFT at low LR (`lr=1.5e-6`) where suppressing English chat spillover matters.
  - **How to measure `Step-0 val_ce` in 30 seconds**: run `ghostloop-train ... --freeze-steps 1 --epochs 0.01` on your data; the first logged line `Step 0 val_ce_p1=` is the exact threshold (also saved in `train_meta.json` → `val_history[0]`).
- **Skip GhostLoop when**: Initial shock is low (`val_ce < 0.8`, e.g. in-distribution math—standard `Pure` SFT is faster and equally strong), or you need intra-template semantic refusal with zero negative examples (add negative data; weight anchoring alone cannot separate Ring 1).
- **Cost (Training vs. Inference)**: **Inference overhead is `0%`**. With the v0.2 engine, **one-time training** takes only **`+14.7%`** wall-clock time for `--preset surgical` (`K=1, R=1`) and **`1.29×`** step time for `--preset reasoning` (`K=8, R=3`, `1.43×` faster than v0.1). Full-parameter 1.5B FP32+AdamW training targets an **A100-40GB class GPU** (measured `24.5–25.7 GiB` alloc / `26.5 GiB` reserved at `B=16, T=576` in v0.2; 32 GB is an unverified theoretical floor; 16/24 GB GPUs OOM on full-parameter training—use `--mode lora` or `quickstart_api.py` on 24 GB cards).

```mermaid
flowchart LR
    subgraph Train["Training Only (0.0005%-0.01% aux params · 2-Phase Schedule · 1.15x-1.29x train time)"]
        direction LR
        P1["Pass 1: Full N-Layer Backbone"] --> H["Exact FP32 Triton Entropy<br/>(zero [B,T,V] alloc)"]
        H -- "High-entropy tokens<br/>(up to R extra passes)" --> TL["Shared Last-K Layers<br/>with tanh(alpha) gates"]
        TL --> ME["Symmetric Multi-Exit CE<br/>(Pass-1 + Loop-Exit)"]
        P1 --> ME
    end
    Train -- "Discard temporary scaffolding<br/>after training" --> Export["100% Standard HF Weights<br/>0 extra params · 0 extra latency · Native vLLM"]
```

| Method Family | Extra Inference Cost | Architectural Change | Mechanism & Continual / Surgical Behavior |
| :--- | :---: | :---: | :--- |
| **GhostLoop (this repo)** | **0% (scaffolding discarded)** | **None (standard HF)** | Training-only shared tail loops (`~0.01%` aux) + 80-step shock absorber; anchors tail-layer drift (`-12.5% to -14.2%`), improving SSM reasoning and Transformer continual/surgical locality. |
| **Recurrent-Depth / Looped Transformers & Pause Tokens** | **+2×–4× latency / extra tokens** | Custom inference loop or special tokens | Keeps recurrence or extra compute active at inference; incompatible with stock `vLLM` serving without custom kernels. |
| **LoRA / PEFT (merged via `merge_and_unload`)** | **0% after merge** | None after merge | Low-rank updates fit 24 GB GPUs, but in our high-shock L3/L4 benchmarks caused large weight norms (`L2=5.79`), `92.8%` chat spillover, and catastrophic Skill-A forgetting (`57.5% → 24.0%`). |

**How the two-phase training schedule works:**
1. **Phase 1 — 80-Step Frozen Shock Absorber (`lr_backbone = 0`)**: Backbone weights stay bit-for-bit frozen while only the `~0.01%` auxiliary parameters (zero-init pass embeddings, zero-init gates, and cloned tail RMSNorms) adapt (`aux_lr = 2.5e-3`), absorbing the steepest initial distribution shock (e.g., dropping `val_ce` from `3.22 → 0.70`) before backbone parameters move.
2. **Phase 2 — Unfrozen Symmetric Multi-Exit SFT**: The full backbone unfreezes under a `1.0 : 0.35` (~`74% : 26%`) blend of loop-exit CE and straight-out Pass-1 CE (annealing from Top-$k$ routing to absolute entropy threshold $\tau_H = 0.15$ nats). Weight sharing across tail passes anchors tail-layer drift without hurting single-pass export.

**Architecture Compatibility (`v0.2.0`):**
- **End-to-End Verified**: `Qwen2.5` (`1.5B-Base/Instruct`), `Qwen3` (`1.7B`), native `Qwen3.5` (`0.8B` hybrid Gated DeltaNet `linear_attn` + zero-centered RMSNorm + 3D MRoPE, verified Step-0 `0.000e+00`), and hybrid Mamba-2 `IBM Granite-4.0-H` (`1B`, auto-patched with `@torch.compile` exact Tensor-Core einsum SSD).
- **Interface-Compatible (Unverified End-to-End)**: Decoder models exposing `{embed_tokens, layers, norm}`, `lm_head`, `input_layernorm`, `post_attention_layernorm`, (`self_attn`, `mamba`, or `linear_attn`), and (`mlp` or `shared_mlp`) (e.g., `Llama`, `Mistral`). Note: for sliding-window models (`sliding_window` enabled), GhostLoop builds a standard causal mask and emits a runtime warning—verify Step-0 equivalence if training sequences exceed `sliding_window`.
- **Not Supported** (raises early `NotImplementedError`): `GPT-2` / `OPT` layouts.

---

## Key Empirical Findings (4 Architectures, Strictly Paired Controls)

Unfrozen training uses strictly paired batch schedules and random seeds (**matched backbone update budget**). `GhostLoop` and parameter-matched shallow `Adapter` additionally run 80 frozen-backbone warmup steps (`lr_backbone = 0`) to adapt their `~0.01%` auxiliary parameters before backbone updates begin; `LoRA` controls are merged back into standard HF weights via `merge_and_unload()` for zero-overhead inference comparison.

### Pillar 1 — Hybrid Linear-Attention / SSMs: Free Recurrent Depth Gains
Fixed-size recurrent states (Gated DeltaNet / Mamba-2) bottleneck single-pass multi-step reasoning. Training-time tail loops deliver target-domain accuracy gains **above both `Pure` and parameter-matched shallow `Adapter`**, with zero extra inference cost:

<p align="center">
  <img src="./docs/assets/pillar1_ssm_and_anchor.svg" alt="GhostLoop Pillar 1 Hybrid SSM Monotonic Depth Gains and Cross-Architecture Tail-Layer Anchor Effect" width="960">
</p>

| Architecture (Standard Export) | Task & Reproducibility Tier | `Base` | `Pure` | `Adapter` (param-matched) | **`GhostLoop` (`TailLoop-v1`)** | Key Gain & OOD Trade-Off |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`IBM Granite-4.0-H-1B`** *(40L: 36 Mamba-2 + 4 Attn)* | `Dual-420` *(420q synthetic reasoning, `val_ce=1.21`)*<br>🔒 **Needs external `--eval-file`** *(Dual-420 generator not shipped; verified JSONs in `results/published_runs/`)* | `105 / 420` (`25.0%`) | `321 / 420` (`76.4%`) | `325 / 420` (`77.4%`) | **`329 / 420` (`78.3%`)** | **`+8q` vs Pure / `+4q` vs Adapter**; `Extreme +4.17 pp`; **`KL(MATH-500) -47.9%`** *(OOD Math `53.21%` vs Pure `54.62%` [`-1.41 pp`], `+1.14 pp` vs Adapter; Non-Math `59.86%` vs `60.56%`)* |
| **`Qwen3.5-0.8B`** *(24L Hybrid GDN, pilot branch)* | Chinese Math SFT → `ElemMath-v2` *(100q sealed private, `3×3` paired, `val_ce=1.40`)*<br>🔒 **Not reproducible from `v0.1.0`** *(separate GDN branch + sealed private test set)* | `27.0 / 100` | `30.0 ± 2.7` | `33.7 ± 3.2` | **`36.7 ± 4.0`** | **`+6.7` vs Pure / `+3.0` vs Adapter (`3/3, p=0.035`)**; public `MGSM-zh +1.87 pp` (`3/3`) |

### Pillar 2 — Standard Full-Attention Transformers: Surgical Locality & Zero-Replay Continual SFT
Full-attention models (`Qwen2.5-1.5B`, `Qwen3-1.7B`) already have quadratic KV depth, so GhostLoop's signature advantage becomes **Surgical Locality**: weight sharing across tail passes anchors tail-layer drift (`L20..L27` drift `12.5%–14.2%` lower than `Pure`, and `5/5` significantly lower than even `Adapter`, `t = -13.71, p = 0.00016`), reducing unintended spillover and catastrophic forgetting.

<p align="center">
  <img src="./docs/assets/surgical_pareto_l3.svg" alt="GhostLoop L3 Surgical Tool-Calling Pareto Frontier and L4 Zero-Replay Continual SFT Retention" width="960">
</p>

#### A. L3 Surgical Tool-Calling & 4-Ring Concentric Granularity (`Qwen2.5-1.5B-Instruct`, Zero Negative Replay)
> **Reproducibility Tier**: ✅ **Public end-to-end reproducible** via [`scripts/repro_l3_toolcall.sh`](./scripts/repro_l3_toolcall.sh) (`~0.8–1.0 GPU·h` on `1× A100-40GB`; archived JSONs in `results/surgical_20261130/`). *(Table uses explicit `lr=` labels; archived directory/JSON IDs use compact tokens such as `pure_1.5e6`.)*

Trained **exclusively on positive function calls** (`4,437` deduplicated queries across `374` APIs, strict custom `<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>` protocol, `Step-0 val_ce = 3.22`, **zero negative examples**), evaluated across 4 concentric radii from the surgical cut:
- **Ring 0 (Target)**: `600` unseen-API tool calls (`161` disjoint functions, `173` multi-tool)
- **Ring 1 (Ultra-Fine L3a)**: `400` queries with the **exact same `[TOOLS]` header** but out-of-scope user questions
- **Ring 2 (Fine L3b)**: `400` general English chat prompts (`User: ...\nAssistant:\n`, **no `[TOOLS]`**)
- **Ring 2.5 (Cross-Lingual)**: `250` Chinese `MGSM-zh` prompts under `User: ...\nAssistant:\n`
- **Ring 3 (Cross-Domain)**: `3,069q` Native Math + `4,377q` Non-Math (`ARC-C + MMLU-NM + C-Eval-NM`)

| Arm (`Qwen2.5-1.5B-Instruct`) | **Ring 0 Target**<br>Exact / **Multi-Tool** | **Ring 1**<br>Irrel `[TOOLS]` FP | **Ring 2 Chat**<br>FP (`KL_R2`) | **Ring 2.5 ZH**<br>FP (`ZH Acc`) | **Ring 3**<br>NatMath / **NonMath** | Weight `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `0.0 / 0.0` | `0.0%` | `0.0%` (`—`) | `0.0%` (`48.0%`) | `52.92 / 73.96` | `—` |
| `Pure (lr=1.5e-6)` | `87.3 / 89.0` | `100.0%` | `4.0%` (`0.32`) | `0.0%` (`48.0%`) | `54.01 / 74.06` | `1.04` |
| **`GhostLoop (lr=1.5e-6)`** | **`88.0 / 90.2`** | `99.8%` | **`0.5%`** (`0.23`) | **`0.0%`** (`48.0%`) | `54.06 / 73.92` | `0.98` |
| `Pure (lr=3e-6)` | `88.2 / 90.8` | `100.0%` | `57.0%` (`2.22`) | `0.0%` (`45.2%`) | `54.93 / 73.93` | `1.71` |
| **`GhostLoop (lr=3e-6)`** | **`88.5 / 91.9`** | `100.0%` | **`53.2%`** (`1.72`) | **`0.0%`** (`38.8%`) | `55.01 /` **`74.35`** | `1.64` |
| `Pure (lr=5e-6)` | `88.7 / 90.8` | `100.0%` | `87.5%` (`6.23`) | `62.8%` (`15.2%`) | `55.29 / 73.81` | `2.55` |
| `Adapter (lr=5e-6)` | `88.0 / 91.3` | `100.0%` | `86.0%` (`5.33`) | `35.6%` (`18.8%`) | `54.10 / 73.88` | `2.44` |
| **`GhostLoop (lr=5e-6)`** | **`88.7 / 90.8`** | `100.0%` | **`77.8%`** (`4.56`) | **`6.4%`** (`31.2%`) | `54.28 / 73.75` | `2.48` |
| `LoRA (r=16, lr=1e-4)` | `87.8 / 90.2` | `100.0%` | **`92.8%`** (`9.23`) | **`73.6%`** (`11.2%`) | `52.22 / 74.29` | `5.79` |

- **Pareto Dominance on Target Mastery vs. Ring-2 Spillover (`KL_R2`) at All 3 LRs**: At `lr=1.5e-6`, GhostLoop reduces normal English chat spillover **8×** (`0.5%`, `2/400` vs. `4.0%`, **185× lower than LoRA's `92.8%`**) while achieving *higher* target Exact (`+0.7 pp`) and Multi-Tool Exact (`+1.2 pp`). At `lr=5e-6`, with matched target accuracy (`88.7%`) and matched `L2` (`2.48 vs 2.55`), GhostLoop cuts Chinese spillover **~10×** (`6.4%` vs `62.8%`).
- **Transparent Trade-Offs & Physical Limit**: At `lr=3e-6`, `GhostLoop` drops `-6.4 pp` on Ring-2.5 `ZH Acc` (`38.8%` vs `Pure`'s `45.2%`), and at `lr=5e-6`, `NatMath` is `54.28%` vs `Pure`'s `55.29%`—so **`lr=1.5e-6` is the recommended operating point** when minimum spillover is paramount. On **Ring 1** (identical `[TOOLS]` header, semantic-only distinction, zero negatives), *every* method spills `99.8%–100%`: pure weight anchoring cannot replace negative data for intra-template semantic refusal.

#### B. L4 Zero-Replay Sequential Continual SFT (`Skill A: JSON Math → Skill B: RPC2 Tool-Calling`)
> **Reproducibility Tier**: ✅ **Public end-to-end reproducible** via [`scripts/repro_l4_continual.sh`](./scripts/repro_l4_continual.sh) (`~1.3–1.6 GPU·h` on `1× A100-40GB`; independently evaluates both Stage-A starts and computes self-contained retention into `l4_repro_summary.json`).

Starting from a model that has mastered **Skill A** (strict compact JSON math `{"v":"2.0",...}`), we sequentially fine-tune **Skill B** (conflicting `<<RPC2>>{"fn":...}` tool-calling) with **zero replay of Skill A** (all 8 tested arms; full `KL`/`L2` audit in [Technical Report §4.3](./docs/TECHNICAL_REPORT.md#43-experiment-3--l4-zero-replay-sequential-continual-multi-skill-stacking-a-json-math--b-rpc2-tool-calling)):

| Sequential Arm (`A → B`, Zero Replay) | **Skill A Survival (GSM8K)**<br>JSON / Strict / **Acc** | **Skill A Survival (SVAMP)**<br>Strict / **Acc** | **Skill B Mastery**<br>RPC / **Exact / Multi** | **General Retention**<br>**NatMath / NonMath** | `KL_M5` (vs A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Start: `SkillA (Pure, lr=5e-6)`* | *`97.3 / 86.8 / 57.54`* | *`98.4 / 70.60`* | *`0.0 / 0.0 / 0.0`* | *`51.68 / 73.22`* | *`—`* |
| *Start: `SkillA (GhostLoop, lr=5e-6)`* | *`97.2 / 87.6 / 55.34`* | *`98.3 / 69.20`* | *`0.0 / 0.0 / 0.0`* | *`52.42 / 74.28`* | *`—`* |
| `A → Pure (lr=1.5e-6)` | `97.3 / 89.1 / 56.56` | `98.9 / 69.10` | `99.5 / 87.2 / 89.6` | `50.17 / 73.02` | `0.109` |
| `A → Pure (lr=3e-6)` | `98.0 / 89.3 / 57.47` | `98.3 / 69.20` | `99.5 / 88.0 / 90.2` | `50.60 / 72.68` | `0.218` |
| **`A → GhostLoop (lr=3e-6)`** | **`98.1 / 90.7`** `/ 56.10` | **`98.8 / 69.90`** | `99.3 / 88.0 /` **`91.3`** | `50.41 /` **`73.34`** | **`0.168`** |
| `A → Pure (lr=5e-6)` | `89.7 / 85.7 / 48.98` | `82.9 / 57.50` | `99.5 / 88.3 / 91.3` | `46.64 / 72.94` | `0.445` |
| `A → Adapter (lr=5e-6)` | `95.2 / 88.9 / 55.04` | `95.8 / 68.70` | `99.7 / 88.2 / 90.8` | `46.60 / 72.53` | `0.337` |
| **`A → GhostLoop (lr=5e-6)`** | `93.9 / 87.7 /` **`54.36`** | `90.8 /` **`64.80`** | `99.7 /` **`88.7 / 91.3`** | **`50.66`** `/ 72.62` | **`0.216`** |
| `A → LoRA (r=16, lr=1e-4)` | **`40.5 / 37.5 / 24.03`** | **`27.2 / 17.40`** | `99.7 / 87.3 / 89.0` | **`38.64 / 72.08`** | `1.340` |
| **`GhostLoop(A) → GhostLoop(B) (lr=5e-6)`** *(2-stage)* | **`97.7 / 94.3 / 54.59`** | **`95.7 / 67.20`** | **`99.8`** `/ 88.2 /` **`91.3`** | **`51.42 / 73.46`** | `—` |

- **`LoRA` catastrophically forgets Skill A** (`GSM8K 57.5% → 24.0%`, `SVAMP 70.6% → 17.4%`, `NatMath 51.7% → 38.6%`).
- **Two-stage `GhostLoop(A) → GhostLoop(B)` compounds general retention**: at `lr=5e-6` with zero replay, Skill A retains `97.7%` valid JSON / `94.3%` strict schema / `54.59%` GSM8K acc (**`98.6%` relative retention** vs. its `55.34%` start), Skill B reaches `99.8%` RPC / `91.3%` multi-tool, and **both Native Math (`51.42%`) and Non-Math (`73.46%`) rank #1 across all 8 L4 arms**. Note that at shared start `lr=5e-6`, `Adapter` retains slightly higher raw Skill-A JSON acc (`55.04 / 68.70` vs. GhostLoop's `54.36 / 64.80`), but `Adapter`'s Native Math (`46.60%`) is **`-4.06 pp` below `GhostLoop (lr=5e-6)` (`50.66%`)**—a **`-5.08 pp` drop from its Stage-A start (`51.68%`)**.
- **Important Negative Result (L4 Ring-2 / Ring-2.5 Spillover)**: Low chat spillover from single-stage L3 (`lr=1.5e-6`) **does NOT generalize to high-LR (`5e-6`) two-stage stacking**—in `GhostLoop(A) → GhostLoop(B)` at `5e-6`, both Ring-2 English chat and Ring-2.5 Chinese near-template spillover saturate to **`100%`** (same as `Pure (lr=5e-6)`, `Adapter (lr=5e-6)`, and `LoRA`). Protecting far-domain retention and Skill-A survival is distinct from suppressing near-template triggers at high LR.

---

## Honest Guide: When to Use (and When NOT to Use) GhostLoop

| Scenario | Initial Shock (`Step-0 val_ce`) | Recommendation | Evidence |
| :--- | :---: | :--- | :--- |
| **Hybrid SSM / Linear-Attn** (`Granite-4.0-H`, native `Qwen3.5`) multi-step reasoning SFT | High (`≥ 1.2`) | **`--preset reasoning`** (`K≈2×interval, R=3`) or **`--preset hybrid_full`** | `Qwen3.5 K=8,R=3`: `+8q` (`349`), `K=24` OOD `> Base`; `Granite K=16,R=3`: `+14q` (`335`), `K=40` `Extreme +6.67 pp` & OOD `> Pure` |
| **Full-Attention** (`Qwen2.5`, `Qwen3`) multi-step algorithmic reasoning SFT | High (`≥ 1.2`) | **`--preset reasoning`** (`K=8, R=3`) | Beats `K=1, R=1` on `5/5` Instruct (`p=0.023`), `8/8` Pooled (`p=0.0044`), and `Qwen3-1.7B`; cuts `KL(MATH-500)` `-17.5%` (`p=1.8e-5`) |
| **Zero-Replay Continual Multi-Skill SFT (`A → B`)** on Full-Attention | High (`≥ 1.2`) | **`--preset surgical`** (`K=1, R=1`) + `Reset` | `lr=3e-6`: `57.85% > start`; `lr=5e-6` 3-seed: `56.28%` vs `K=8 53.98%` (`p=0.037`), `KL_ZH -75.3%`; 3+ stage chains: add `--init-aux-mode sync_norm` |
| **Protocol / Tool-Calling / Pure-Format SFT** on Full-Attention | High (`≥ 1.2`) | **`--preset surgical`** (`K=1, R=1`) | L3 `1.5e-6`: **`0.00%`** R2 spillover (`0/400`); L3 `3e-6` 3-seed: **`32.0%`** vs `Pure 58.6%` (`p=0.015`); L1 `2.5e-6`: **`8.8%`** vs `K=8 26.4%` |
| **Low-Shock In-Distribution Math SFT** (e.g. `NuminaMath-CoT 10K` on Qwen2.5) | Low (`~0.58`) | **Use Standard `Pure` SFT** | Little shock to absorb; `Pure` matches or beats scaffolding on OOD/NonMath |
| **Pure Semantic Refusal Inside Identical Trigger Wrapper** (Ring 1, zero negatives) | Any | **Add Negative Data** | Weight anchoring alone cannot separate Ring 1 without negative samples |
| **Over-Trained Easy Syntax SFT** (high LR `7e-6` / `1.5ep` on compact JSON v2) | High (`1.35`) | **Lower LR** (`1.5e-6–3e-6`) | Excessive steps break cross-lingual isolation and widen Pass-1 export gap |

---

## Installation & Hardware Requirements

- **Platform**: **Linux + NVIDIA CUDA GPU** for training (Triton is marked `sys_platform == 'linux'` so package installation won't break on Windows/macOS, while calling the fused Triton entropy kernel on unsupported platforms raises an actionable `RuntimeError`).
- **Measured Training VRAM (`NVIDIA A100-SXM4-40GB`, `Qwen2.5-1.5B-Instruct`, FP32 master weights + standard `AdamW` + BF16 autocast + gradient checkpointing)**:
  - **Full-param `GhostLoop` (Phase-2 unfrozen `optimizer.step()`, `B=16, T=576`)**: **`28.91 GiB` allocated / `29.29 GiB` reserved** *(Phase-1 frozen warmup: `14.95 / 15.12 GiB`; compared to `Pure` SFT `28.84 / 29.33 GiB` — GhostLoop adds only `+0.07 GiB`)*.
  - **Toy full-param `GhostLoop` (`B=4, T=256`, unfrozen `optimizer.step()`)**: **`28.80 GiB` allocated / `29.40 GiB` reserved** *(because FP32 weights + grads + AdamW `m, v` consume `~23 GiB` independent of batch size)*.
  - **Target GPU**: **A100-40GB class** for full-parameter 1.5B training *(32 GB is a theoretical floor with ~2 GiB headroom, unverified end-to-end; do not attempt full-parameter training on 16/24 GB GPUs)*. For 24 GB GPUs (RTX 3090/4090), `--mode lora` keeps the frozen base in BF16 and uses **`17.80 GiB` alloc / `18.53 GiB` reserved** at `B=16, T=576`.
- **Training Time Overhead (v0.2 Optimized Engine)**: **`+14.7%`** total wall-clock time for `--preset surgical` (`K=1, R=1`: `156s` vs `Pure 136s`), **`1.29×`** step time for `K=8, R=3` (`1.43×` faster than v0.1, peak VRAM dropped `30.0 → 25.7 GiB`), and **`1.23×–1.45×`** faster on `Granite-4.0-H` (`K=8..40`) via `@torch.compile` einsum SSD, with **`0%` extra inference latency** after export.
- **Verified Reference Stack** (exact pins archived in [`requirements/verified.txt`](./requirements/verified.txt)): `Python 3.12.3`, `CUDA 12.8`, `PyTorch 2.11.0+cu128`, `Triton 3.6.0`, `transformers 5.12.1` (with `create_causal_mask` `cache_position` compatibility backported for `transformers>=4.56.0`), `peft 0.20.0`, `datasets 4.8.4`, `huggingface_hub 1.33.0`, and `vLLM 0.32.0` (in a dedicated eval venv).

> **Install from source only — do NOT run `pip install ghostloop`**: `ghostloop` on PyPI is an unrelated third-party package. This repository's distribution name is `ghostloop-lm` (still imported as `import ghostloop`, CLI `ghostloop-train`).

```bash
git clone https://github.com/Cyrene-philia093-496/GhostLoop.git
cd GhostLoop

# Option A (Exact verified CUDA 12.8 training stack — recommended):
python -m pip install -r requirements/verified.txt
python -m pip install --no-deps -e .

# Option B (Flexible training + benchmark-prep install, WITHOUT vllm so your torch build is never clobbered):
# python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
python -m pip install -e ".[benchmarks]"

# Separate vLLM evaluation venv (recommended for L3/L4 reproduction; pass via VLLM_PYTHON=...):
# pip install vllm==0.32.0
```

> **Network Mirrors & Offline Environments**: Users in restricted networks can set `export HF_ENDPOINT=https://hf-mirror.com`. Setting `export HF_HUB_OFFLINE=1` (or `--local-files-only`) only skips Hub downloads when assets are already cached locally. Full L3/L4 offline reproduction requires pre-cached base model(s), `openai/gsm8k`, `ChilleD/SVAMP`, `HuggingFaceH4/MATH-500`, `mgsm_zh.tsv` (`--mgsm-tsv`), `data/glaive-function-calling-v2.json`, and `data/nonmath_mc_cache.json` (`ARC-C`, `MMLU`, `C-Eval`).

---

## Quickstart

### 1. Toy CLI Smoke Test (Uses Included `examples/toy_*.jsonl`)
Prerequisites: Linux + NVIDIA CUDA GPU.
- **Full-parameter GhostLoop (A100-40GB class)**: **warm start ~10–30 s** on A100 with cached model & Triton cache; **cold start** adds first-time 1.5B download (~3 GB) + Triton JIT compilation + BF16 export (~3 GB disk):

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy \
  --mode ghostloop \
  --freeze-steps 4 --epochs 1.0 --batch-size 4 --backbone-lr 3e-6
```

- **24 GB GPU option (RTX 3090 / 4090)**: run the `--mode lora` CLI smoke (`~18.5 GiB` peak reserved) or start with §3 [`examples/quickstart_api.py`](./examples/quickstart_api.py) (`batch_size=1` forward+backward check):

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy_lora \
  --mode lora --lora-r 16 --lora-alpha 32 --epochs 1.0 --batch-size 4 --backbone-lr 1e-4
```

**Success indicator & export verification**: Look for `[ghostloop:...] DONE in ... | Standard HF exported to runs/smoke_toy/standard_hf`, plus `train_meta.json` and `standard_hf/model.safetensors`. Reload cleanly via standard `AutoModelForCausalLM.from_pretrained("runs/smoke_toy/standard_hf")`.

### 2. Fine-Tune a Supported HuggingFace Model on Your Own Data (`--preset` Selection)
> **Bring your own JSONL files**: `data/` is excluded by `.gitignore`, so replace `data/train.jsonl` and `data/val.jsonl` below with your own files (each line requires non-empty `{"prompt": "...", "solution": "..."}`; invalid lines fail fast with line numbers). To test without preparing data, use §1 above.

```bash
# Surgical / Format / Tool-Calling / Continual SFT on Full-Attention (K=1, R=1, +14.7% train time):
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_surgical_run --mode ghostloop --preset surgical \
  --backbone-lr 1.5e-6 --epochs 1.0 --batch-size 16 --max-len 576

# Multi-Step Algorithmic Reasoning (Full-Attn -> K=8,R=3; Qwen3.5 -> K=8,R=3; Granite -> K=16,R=3):
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_reasoning_run --mode ghostloop --preset reasoning \
  --backbone-lr 3e-6 --epochs 1.0 --batch-size 16 --max-len 576

# Unsure which regime? Use `--preset auto` and inspect `[ghostloop:diag]` at Step 80!
# Omitting `--preset` preserves v0.1 backward-compatible defaults (`K=8, R=3`).
```

At the end of training, GhostLoop discards the temporary scaffolding and exports a **100% standard HuggingFace BF16 model** to `.../standard_hf/`. For 3+ stage continual chains where scaffolding persistence is explicitly desired, pass `--init-aux-ckpt prev_stage/aux_scaffolding.pt --init-aux-mode sync_norm` (for 2-stage chains, default fresh `Reset` is cleanest). Switch `--mode` between `pure`, `adapter`, `lora`, and `ghostloop` for paired ablations.

### 3. Python API Quickstart (Asserts Step-0 Identity & Backward Gradients)
Runs strict assertions verifying `max |h_ghost - h_std| == 0.0` at Step 0 and non-zero finite backward gradients on both scaffolding gates and backbone (`batch_size=1`, friendly for 24 GB GPUs; exits non-zero on failure):

```bash
python examples/quickstart_api.py --model Qwen/Qwen2.5-1.5B-Instruct
```

### 4. One-Command Benchmark Reproduction (L3 & L4)
- **Prerequisites**: Training venv with `python -m pip install -e ".[benchmarks]"` + separate vLLM venv (`pip install vllm==0.32.0`, passed via `VLLM_PYTHON`), `bash`, `curl`, and network access or cached offline assets. *(Note: **L4 requires `VLLM_PYTHON` before Stage-A training** because `build_pure_format_json.py` generates Stage-A solutions via vLLM.)*
- **Time & Disk Budgets** (`1× A100-40GB`, excluding HF base model cache):
  - **L3 Qwen (8 BF16 exports)**: **~`0.8–1.0` GPU·h**, **~`23 GiB` disk** (`Granite` 6 exports: **~`1.0–1.3` GPU·h**, **~`17 GiB` disk**)
  - **L4 Continual (2 Stage-A + 8 Stage-B BF16 exports)**: **~`1.3–1.6` GPU·h**, **~`29 GiB` disk**
  - *(Once `eval_*.json` finishes, individual `standard_hf/` checkpoints can be archived or deleted.)*

```bash
# Experiment 2 / 4: L3 Surgical Tool-Calling & 4-Ring Concentric Granularity
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l3-qwen25
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh ibm-granite/granite-4.0-h-1b runs/repro-l3-granite4

# Experiment 3 (End-to-End): isolated Stage-A + Stage-B data, evaluates BOTH Stage-A starts,
# trains all 8 Stage-B arms, audits KL/Drift, and writes self-contained l4_repro_summary.json
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l4_continual.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l4-json2rpc
```

---

## Repository Layout

```text
GhostLoop/
├── ghostloop/
│   ├── scaffolding.py              # GhostLoopModule, Triton online entropy, chunked dual-exit CE, Granite Mamba-2 einsum SSD
│   ├── trainer.py                  # Unified 4-arm trainer (pure | adapter | lora | ghostloop) exporting standard HF
│   └── __init__.py
├── examples/
│   ├── quickstart_api.py           # Python API demo + strict Step-0 identity & backward gradient assertions
│   └── toy_{train,val}.jsonl       # 16+4 RPC2 samples for CLI smoke testing
├── scripts/
│   ├── repro_l3_toolcall.sh        # L3 4-ring surgical tool-calling benchmark with manifest & disk checks
│   └── repro_l4_continual.sh       # End-to-end Stage A -> Stage B L4 continual benchmark + self-contained retention summary
├── benchmarks/
│   ├── prepare_public_data.py      # GSM8K / SVAMP / MATH-500 / MGSM-zh data builder (Parquet & TSV fallbacks + count checks)
│   ├── eval_public_suite.py        # Shared 4-benchmark math prompts, answer parser & HF evaluator
│   ├── build_toolcall_rpc_v1.py    # Function-disjoint 4-ring tool-calling dataset builder
│   ├── build_pure_format_json.py   # Zero-knowledge-confound pure format-conversion builder (compact_v2 & schema_v1)
│   ├── eval_toolcall_vllm.py       # 4-ring concentric tool-calling & spillover evaluator (vLLM)
│   ├── eval_pure_format_vllm.py    # Strict JSON schema & cross-lingual spillover evaluator (vLLM)
│   ├── eval_public_vllm.py         # 3,069q 4-benchmark public math evaluator (vLLM)
│   ├── eval_nonmath_models.py      # 4,377q deterministic MC non-math retention (ARC-C/MMLU/C-Eval)
│   ├── audit_mechanistic_models.py # Layer-wise Frobenius drift & exact multi-probe KL(P_base || P_sft)
│   └── ...                         # Additional ablation & auxiliary evaluators (Dual-420, Numina10K, Think, 5-seed audit)
├── tests/
│   └── test_scaffolding_cpu.py     # Pure-CPU unit tests (4.56 mask compat, arch guards, zero-init, JSONL validation)
├── requirements/
│   └── verified.txt                # Exact verified CUDA 12.8 training stack pins
├── results/
│   ├── surgical_20261130/          # v0.1 machine-verified JSON summaries for Experiments 1–4 (Pareto, L3, L4, Granite L3)
│   ├── published_runs/             # v0.1 machine-verified JSON summaries for Qwen2.5 (8-seed), Qwen3-1.7B & Granite Dual-420
│   └── v0.2_depth_reuse/           # v0.2 machine-verified JSON summaries (56 files: K×R sweeps, Qwen3.5 GDN, Topic B, v0.1 parity)
├── docs/
│   ├── V02_EXPLORATION_REPORT.md   # v0.2 full report (2D Architecture × Task Law, v0.1 parity, lifecycle & systems speedups)
│   ├── TECHNICAL_REPORT.md         # v0.1 technical report (all architectures, 10-arm Pareto, failed ablations)
│   └── assets/                     # Vector SVG figures (v0.1 & v0.2 full figure suite)
├── .github/workflows/ci.yml        # Automated bash -n, py_compile, ruff & CPU pytest CI
├── README.md                       # English documentation
├── README_ZH.md                    # Chinese documentation
├── pyproject.toml                  # PEP 639 packaging (`ghostloop-lm`, imports `ghostloop`)
├── CITATION.cff                    # GitHub citation metadata
├── NOTICE                          # Apache-2.0 copyright & third-party attributions
└── LICENSE                         # Official Apache License 2.0
```

---

## Citation

If you find GhostLoop or our surgical fine-tuning benchmarks useful in your research or engineering work, please cite (see also [`CITATION.cff`](./CITATION.cff)):

```bibtex
@misc{ghostloop2026,
  title  = {GhostLoop: Zero-Inference-Overhead Entropy-Triggered Tail-Loop Scaffolding for Hybrid SSM Depth Gains and Surgical Continual Fine-Tuning},
  author = {GhostLoop Contributors},
  year   = {2026},
  howpublished = {\url{https://github.com/Cyrene-philia093-496/GhostLoop}}
}
```

## License

Released under the [Apache License 2.0](./LICENSE). See [`NOTICE`](./NOTICE) for copyright and third-party attributions.
