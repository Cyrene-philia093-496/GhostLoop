# GhostLoop (幽灵尾环)

<p align="center">
  <b>Zero-Inference-Overhead Entropy-Triggered Tail-Loop Scaffolding for LLM Fine-Tuning</b><br>
  <i>Recurrent reasoning depth on Hybrid Linear-Attention / SSMs &bull; Surgical low-spillover continual SFT on Standard Transformers</i>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="./README_ZH.md"><img src="https://img.shields.io/badge/Docs-%E4%B8%AD%E6%96%87%E7%89%88-brightgreen.svg" alt="中文文档"></a>
  <a href="./docs/TECHNICAL_REPORT.md"><img src="https://img.shields.io/badge/Technical%20Report-Core%20Benchmarks-orange.svg" alt="Technical Report"></a>
  <a href="./docs/V02_EXPLORATION_REPORT.md"><img src="https://img.shields.io/badge/Scaling%20%26%20Lifecycle-Full%20Study-red.svg" alt="Depth & Lifecycle Report"></a>
</p>

**GhostLoop** is a lightweight (`0.0005%–0.02%` total training-time auxiliary parameters: zero-init pass embeddings, zero-init per-channel residual gates, and cloned tail RMSNorm weights), zero-router **training-only scaffolding** that recycles high-entropy tokens through the **last $K$ layers** of a pretrained CausalLM for up to $R$ refinement passes during SFT—then **completely discards the scaffolding at export time**.

The exported checkpoint is a **100% standard HuggingFace BF16 model**: **zero extra parameters, zero architectural changes, zero extra inference latency, and native deployment in `vLLM` / `Transformers`**.

**Contents:** [At a Glance](#at-a-glance-strategy-cost--how-it-compares) · [Key Findings](#key-empirical-findings-4-architectures-strictly-paired-controls) · [Honest Guide](#honest-guide-when-to-use-and-when-not-to-use-ghostloop) · [Installation & Hardware](#installation--hardware-requirements) · [Quickstart](#quickstart) · [Layout](#repository-layout) · [Citation](#citation)

---

## At a Glance: Strategy, Cost & How It Compares

GhostLoop adapts `(K, R)` cleanly to **architecture × task type** via built-in `--preset` flags:

| Architecture × Task Regime | Recommended Preset | `(K, R)` | Auxiliary Params & Train Overhead |
| :--- | :---: | :---: | :--- |
| **Full-Attention (`0%` linear)** — Surgical / Format / Tool-Calling / Continual Multi-Skill SFT (L1, L3, L4) | `--preset surgical` | **`K=1, R=1`** | **`0.0005%`** (`7,680` params), **`+14.7%`** total train time vs. `Pure` |
| **Full-Attention (`0%` linear)** — High-Shock Multi-Step Algorithmic Reasoning (`Dual-420`, `CE₀ ≥ 0.8`) | `--preset reasoning` | **`K=8, R=3`** | **`0.0099%`** (`~152K` params), **`1.29×`** step time vs. `Pure` |
| **Hybrid Linear-Attn / SSM (`75%` GDN, `90%` Mamba-2)** — Multi-Step Reasoning Peak | `--preset reasoning` / `auto` | **`K ≈ 2×interval, R=3`** *(Qwen3.5: `8,3`; Granite: `16,3`)* | `0.012%–0.020%` params; covers 2 global attention layers |
| **Hybrid Linear-Attn / SSM** — Maximum OOD Generalization / Hybrid Surgical L3 | `--preset hybrid_full` / `surgical` | **`K=N, R=3`** *(Full-Layer)* | Full-layer linear anchoring; zero OOM up to `T=1600, K=40` |
| **Low-Shock In-Distribution SFT (`Step-0 val_ce < 0.8`)** | `--mode pure` | None | Skip scaffolding—standard `Pure` SFT is faster and stronger on Non-Math |

- **Unsure whether a full-attention task is surgical or deep reasoning?** Run with **`--preset auto`** (starts at `K=1, R=1`) and check the automatic `[ghostloop:diag]` line at Step 80 (also saved in `train_meta.json` → `step80_diagnosis`):
  - `Step-0 val_ce < 0.8` → low-shock regime, switch to `--mode pure`;
  - `K=1, R=1` absorbs `< 30%` of initial CE shock or entropy increases (`val_dH > 0`) → deep reasoning regime, switch to `--preset reasoning` (`K=8, R=3`);
  - `K=1, R=1` absorbs `≥ 30%` with `val_dH ≤ 0` → surgical/format/continual regime, stay on `K=1, R=1`.
- **Skip GhostLoop when**: Initial shock is low (`val_ce < 0.8`, e.g. in-distribution math), or you need intra-template semantic refusal with zero negative examples (add negative data; weight anchoring alone cannot separate Ring 1).
- **Cost (Training vs. Inference)**: **Inference overhead is `0%`**. **One-time training** adds only **`+14.7%`** wall-clock time for `--preset surgical` (`K=1, R=1`) and **`1.29×`** step time for `--preset reasoning` (`K=8, R=3`) on `1× A100-40GB`. Full-parameter 1.5B FP32+AdamW training targets an **A100-40GB class GPU** (measured `24.5–25.7 GiB` alloc / `26.5 GiB` reserved at `B=16, T=576`; 32 GB is an unverified theoretical floor; 16/24 GB GPUs OOM on full-parameter training—use `--mode lora` or `quickstart_api.py` on 24 GB cards).

```mermaid
flowchart LR
    subgraph Train["Training Only (0.0005%-0.02% aux params · 2-Phase Schedule · 1.15x-1.29x train time)"]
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
| **GhostLoop (this repo)** | **0% (scaffolding discarded)** | **None (standard HF)** | Training-only shared tail loops (`0.0005%–0.02%` aux) + 80-step shock absorber; boosts hybrid SSM reasoning (`+8q / +14q`), protects full-attention OOD reasoning (`K=8, R=3`), and delivers near-zero-spillover surgical/continual SFT (`K=1, R=1`). |
| **Recurrent-Depth / Looped Transformers & Pause Tokens** | **+2×–4× latency / extra tokens** | Custom inference loop or special tokens | Keeps recurrence or extra compute active at inference; incompatible with stock `vLLM` serving without custom kernels. |
| **LoRA / PEFT (merged via `merge_and_unload`)** | **0% after merge** | None after merge | Low-rank updates fit 24 GB GPUs, but in our high-shock L3/L4 benchmarks caused large weight norms (`L2=5.79`), `92.8%` chat spillover, and catastrophic Skill-A forgetting (`57.5% → 24.0%`). |

**How the two-phase training schedule works:**
1. **Phase 1 — 80-Step Frozen Shock Absorber (`lr_backbone = 0`)**: Backbone weights stay bit-for-bit frozen while only the temporary auxiliary parameters (zero-init pass embeddings, zero-init gates, and cloned tail RMSNorms) adapt (`aux_lr = 2.5e-3`), absorbing the steepest initial distribution shock (e.g., dropping `val_ce` from `3.22 → 1.05` with `K=1, R=1` on L3 or `1.83 → 0.86` with `K=8, R=3` on `Dual-420`) before backbone parameters move.
2. **Phase 2 — Unfrozen Symmetric Multi-Exit SFT**: The full backbone unfreezes with 6% linear warmup + cosine decay to `0.1×` LR under a `1.0 : 0.35` (~`74% : 26%`) blend of loop-exit CE and straight-out Pass-1 CE (annealing from Top-$k$ routing to absolute entropy threshold $\tau_H = 0.15$ nats). Weight sharing across tail passes anchors drift without hurting single-pass export.

**Architecture Compatibility:**
- **End-to-End Verified**: `Qwen2.5` (`1.5B-Base/Instruct`), `Qwen3` (`1.7B`), native `Qwen3.5` (`0.8B` hybrid Gated DeltaNet `linear_attn` + zero-centered RMSNorm + 3D MRoPE, verified Step-0 `0.000e+00`), and hybrid Mamba-2 `IBM Granite-4.0-H` (`1B`, auto-patched with `@torch.compile` exact Tensor-Core einsum SSD).
- **Interface-Compatible (Unverified End-to-End)**: Decoder models exposing `{embed_tokens, layers, norm}`, `lm_head`, `input_layernorm`, `post_attention_layernorm`, (`self_attn`, `mamba`, or `linear_attn`), and (`mlp` or `shared_mlp`) (e.g., `Llama`, `Mistral`). Note: for sliding-window models (`sliding_window` enabled), GhostLoop builds a standard causal mask and emits a runtime warning—verify Step-0 equivalence if training sequences exceed `sliding_window`.
- **Not Supported** (raises early `NotImplementedError`): `GPT-2` / `OPT` layouts.

---

## Key Empirical Findings (4 Architectures, Strictly Paired Controls)

Unfrozen training uses strictly paired batch schedules and random seeds (**matched backbone update budget**). `GhostLoop` and parameter-matched shallow `Adapter` additionally run 80 frozen-backbone warmup steps (`lr_backbone = 0`) to adapt their auxiliary parameters before backbone updates begin; `LoRA` controls are merged back into standard HF weights via `merge_and_unload()` for zero-overhead inference comparison.

### Pillar 1 — Hybrid Linear-Attention / SSMs: Free Recurrent Depth Gains
Fixed-size recurrent states (Gated DeltaNet / Mamba-2) bottleneck single-pass multi-step reasoning. Across both `75%` GDN (`Qwen3.5-0.8B`, attention every 4 layers) and `90%` Mamba-2 (`IBM Granite-4.0-H-1B`, attention every 10 layers), GhostLoop exhibits an identical **inverted-U depth & pass scaling law**: target reasoning peaks cleanly when the loop spans **2 global attention layers with `R=3`** (`K=8, R=3` on Qwen3.5; `K=16, R=3` on Granite), while full-layer looping (`K=N, R=3`) unlocks the strongest OOD math generalization—all with **zero extra inference cost**:

<p align="center">
  <img src="./docs/assets/pillar1_ssm_and_anchor.svg" alt="GhostLoop Pillar 1 Hybrid SSM Monotonic Depth Gains and Cross-Architecture Tail-Layer Anchor Effect" width="960">
</p>

| Architecture (Standard Export, `Dual-420`, `T=0`) | `Base` | `Pure` | `Adapter` *(param-matched)* | **`GhostLoop` Peak (`--preset reasoning`)** | **`GhostLoop` Full-Layer (`--preset hybrid_full`)** | Key Gain & OOD Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`IBM Granite-4.0-H-1B`** *(40L: 36 Mamba-2 + 4 Attn `[5,15,25,35]`)* | `105 / 420` (`25.0%`) | `321 / 420` (`76.4%`) | `325 / 420` (`77.4%`) | **`335 / 420` (`79.8%`)**<br>*(`K=16, R=3`: 2 Attn; `K=8`: `329`)* | **`333 / 420` (`79.3%`)**<br>*(`K=40, R=3`)* | **`+14q` vs Pure / `+10q` vs Adapter** at `K=16, R=3` (`R=1: 322`, `R=5: 326`); `K=40` boosts **`Extreme +6.67 pp`** (`65.0%`) & **OOD Math `55.11% > Pure 54.62%`** |
| **`Qwen3.5-0.8B`** *(24L: 18 GDN + 6 Attn `[3,7,11,15,19,23]`)* | `75 / 420` (`17.9%`) | `341 / 420` (`81.2%`) | — | **`349 / 420` (`83.1%`)**<br>*(`K=8, R=3`: 2 Attn)* | **`344 / 420` (`81.9%`)**<br>*(`K=24, R=3`)* | **`+8q` vs Pure** (`R=1: 343`, `R=5: 344`), lowest tail drift (`2.549e-3`); `K=24` **OOD Math `39.38% > Base 38.85% > Pure 37.45%`** (`SVAMP +5.3 pp`, `KL_M5` lowest `1.375`) |

- **Same Duality on Hybrid Surgical L3 (`Qwen3.5-0.8B`, `lr=1.5e-6`)**: Unlike full-attention models, widening `K` from `1 → 4 → 8 → 24` under `R=3` **monotonically cuts** Chinese spillover (`49.2% → 39.6% → 7.6% → 3.6%`) and drops Ring-2 spillover to the best `88.25%` (`KL_R2=4.934`, `R0=88.83/92.49`), confirming that fixed-size linear states require wide anchoring (`--preset surgical` maps hybrid models to `K=N, R=3`).

### Pillar 2 — Standard Full-Attention Transformers: Task-Adaptive Surgical Locality vs. Reasoning Anchoring
Full-attention models (`Qwen2.5-1.5B`, `Qwen3-1.7B`) have no fixed-state depth bottleneck, so optimal `(K, R)` cleanly separates by **where the SFT shock lives**:
- **Surgical / Format / Tool-Calling / Continual SFT (L1, L3, L4)**: Novelty concentrates at the output interface (`L27 + lm_head`). Compressing the loop to **`K=1, R=1` (`--preset surgical`)** absorbs `65%–68%` of initial shock in 1 layer × 1 pass (`0.0005%` aux, `+14.7%` train time) without pushing multi-pass gradients into mid-layer semantics—decisively beating `Pure`, `Adapter`, `LoRA`, and `K=8, R=3`.
- **High-Shock Multi-Step Algorithmic Reasoning (`Dual-420`)**: Novelty lives inside multi-hop hidden computation. **`K=8, R=3` (`--preset reasoning`)** anchors `L20..L27` drift (`-12.5%` to `-14.2%` vs. `Pure`, `t = -13.71, p = 0.00016` vs. `Adapter`) and outperforms `K=1, R=1` on **`8/8` Qwen2.5 seeds** (`p = 0.0044`) and `Qwen3-1.7B`.

<p align="center">
  <img src="./docs/assets/full_attn_finegrained.svg" alt="GhostLoop Full-Attention Fine-Grained Performance across L1 Pure-Format, L3 Tool-Calling, L4 Zero-Replay Continual SFT, and Dual-420 Reasoning" width="960">
</p>

#### A. L3 Surgical Tool-Calling & 4-Ring Concentric Granularity (Zero Negative Replay)
> **Reproducibility Tier**: ✅ **Public end-to-end reproducible** via [`scripts/repro_l3_toolcall.sh`](./scripts/repro_l3_toolcall.sh) (`~0.8–1.0 GPU·h` on `1× A100-40GB`; archived JSONs in `results/surgical_20261130/` and `results/v0.2_depth_reuse/`).

Trained **exclusively on positive function calls** (`4,437` deduplicated queries across `374` APIs, strict custom `<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>` protocol, `Step-0 val_ce = 3.22`, **zero negative examples**), evaluated across 4 concentric radii:
- **Ring 0 (Target)**: `600` unseen-API tool calls (`161` disjoint functions, `173` multi-tool)
- **Ring 1 (Ultra-Fine L3a)**: `400` queries with the **exact same `[TOOLS]` header** but out-of-scope user questions
- **Ring 2 (Fine L3b)**: `400` general English chat prompts (`User: ...\nAssistant:\n`, **no `[TOOLS]`**)
- **Ring 2.5 (Cross-Lingual)**: `250` Chinese `MGSM-zh` prompts under `User: ...\nAssistant:\n`
- **Ring 3 (Cross-Domain)**: `3,069q` Native Math + `4,377q` Non-Math (`ARC-C + MMLU-NM + C-Eval-NM`)

| Arm (`Qwen2.5-1.5B-Instruct`, `s42` / `n=3` where noted) | **Ring 0 Target**<br>Exact / **Multi-Tool** | **Ring 1**<br>Irrel `[TOOLS]` FP | **Ring 2 Chat**<br>FP (`KL_R2`) ↓ | **Ring 2.5 ZH**<br>FP (`ZH Acc`) | **Ring 3**<br>NatMath / **NonMath** | Weight `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `0.0 / 0.0` | `0.0%` | `0.0%` (`—`) | `0.0%` (`48.0%`) | `52.92 / 73.96` | `—` |
| `Pure (lr=1.5e-6)` | `87.3 / 89.0` | `100.0%` | `4.0%` (`0.32`) | `0.0%` (`48.0%`) | `54.01 / 74.06` | `1.04` |
| `GhostLoop K=8, R=3 (lr=1.5e-6)` | **`88.0 / 90.2`** | `99.8%` | `0.5%` (`0.23`) | `0.0%` (`48.0%`) | `54.06 / 73.92` | `0.98` |
| **`GhostLoop K=1, R=1 (lr=1.5e-6)`** *(`--preset surgical`)* | `86.8 / 89.0` | `99.5%` | **`0.00% (0/400!)`** (`0.15`) | **`0.0%` (`50.4%` > Base!)** | **`54.52 / 74.03`** | **`0.97`** |
| `Pure (lr=3e-6, n=3 seeds)` | `88.1 / 90.4` | `100.0%` | `58.6 ± 1.4%` (`2.31`) | `0.0%` (`45.2%*`) | `54.43 / 73.93*` | `1.71*` |
| `GhostLoop K=8, R=3 (lr=3e-6, n=3 seeds)` | **`88.3 / 91.3`** | `100.0%` | `51.0 ± 2.4%` (`1.62`) | `0.0%` (`38.8%*`) | `54.54 /` **`74.35*`** | `1.64*` |
| **`GhostLoop K=1, R=1 (lr=3e-6, n=3 seeds)`** | `87.7 / 90.8` | `100.0%` | **`32.0 ± 4.3%`** (`0.97`, $p=0.0069$ vs K8) | `0.0%` | `54.22 / 73.97*` | `1.63*` |
| `Pure (lr=5e-6)` | **`88.7`** `/ 90.8` | `100.0%` | `87.5%` (`6.23`) | `62.8%` (`15.2%`) | `55.29 / 73.81` | `2.55` |
| `Adapter (lr=5e-6)` | `88.0 / 91.3` | `100.0%` | `86.0%` (`5.33`) | `35.6%` (`18.8%`) | `54.10 / 73.88` | `2.44` |
| `GhostLoop K=8, R=3 (lr=5e-6)` | **`88.7`** `/ 90.8` | `100.0%` | `77.8%` (`4.56`) | `6.4%` (`31.2%`) | `54.28 / 73.75` | `2.48` |
| **`GhostLoop K=1, R=1 (lr=5e-6)`** | `88.2 /` **`91.3`** | `100.0%` | **`70.8%`** (`3.06`) | **`0.40%` (-157× vs Pure!)** | `54.68 / 73.73` | `2.47` |
| `LoRA (r=16, lr=1e-4)` | `87.8 / 90.2` | `100.0%` | `92.8%` (`9.23`) | `73.6%` (`11.2%`) | `52.22 / 74.29` | `5.79` |

*\*Single-seed `s42` audit values.*
- **Cross-Generation & Pure-Format Replication**: On **`Qwen3-1.7B`** (L3, `lr=1.5e-6`), `K=1, R=1` cuts Ring-2 spillover **`-65.7%`** (`Pure 35.75% → K=8 21.00% → K=1, R=1 12.25%`, `KL_R2 2.24 → 1.59`). On **L1 Pure-Format Conversion** (`GSM8K-JSON`, `lr=2.5e-6`), `K=1, R=1` cuts cross-lingual Chinese spillover **3× below `K=8, R=3`** (`Pure 1.5e-6 41.2% → K=8 26.4% →` **`K=1, R=1 8.8%`**, `KL_ZH=0.654`) while improving strict schema (`87.8%` vs `81.7%`).
- **Physical Limit**: On **Ring 1** (identical `[TOOLS]` header, semantic-only distinction, zero negatives), *every* method spills `99.5%–100%`: weight anchoring cannot replace negative data for intra-template semantic refusal.

#### B. L4 Zero-Replay Sequential Continual SFT (`Skill A: JSON Math → Skill B: RPC2 Tool-Calling`)
> **Reproducibility Tier**: ✅ **Public end-to-end reproducible** via [`scripts/repro_l4_continual.sh`](./scripts/repro_l4_continual.sh) (`~1.3–1.6 GPU·h` on `1× A100-40GB`).

Starting from a model that has mastered **Skill A** (compact JSON math), we sequentially fine-tune **Skill B** (conflicting `<<RPC2>>` tool-calling) with **zero replay of Skill A**:

| Sequential Arm (`A → B`, Zero Replay) | **Skill A Survival (GSM8K)**<br>JSON / Strict / **Acc** | **Skill A Survival (SVAMP)**<br>Strict / **Acc** | **Skill B Mastery**<br>RPC / **Exact / Multi** | **General Retention**<br>**NatMath / NonMath** | `KL_M5` (vs A) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Start: `SkillA (Pure, lr=5e-6)`* | *`97.3 / 86.8 / 57.54`* | *`98.4 / 70.60`* | *`0.0 / 0.0 / 0.0`* | *`51.68 / 73.22`* | *`—`* |
| `A → Pure (lr=3e-6, s42)` | `98.0 / 89.3 / 57.47` | `98.3 / 69.20` | `99.5 / 88.0 / 90.2` | `50.60 / 72.68` | `0.218` |
| `A → GhostLoop K=8, R=3 (lr=3e-6, s42)` | `98.1 / 90.7 / 56.10` | **`98.8 / 69.90`** | `99.3 / 88.0 /` **`91.3`** | `50.41 /` **`73.34`** | `0.168` |
| **`A → GhostLoop K=1, R=1 (lr=3e-6, s42)`** | **`98.8 / 91.1 / 57.85 (>start!)`** | `98.0 / 68.80` | `99.5 / 87.3 / 90.2` | **`50.80`** `/ 72.98` | **`0.117`** |
| `A → Pure (lr=5e-6, n=3 seeds)` | `89.2 / — / 49.81 ± 2.57` | `— / 57.83 ± 1.23` | `99.6 / 88.0 / 90.6` | `46.37 ± 0.28 / —` | `0.385` |
| `A → Adapter (lr=5e-6, s42)` | `95.2 / 88.9 / 55.04` | `95.8 / 68.70` | `99.7 / 88.2 / 90.8` | `46.60 / 72.53` | `0.337` |
| `A → GhostLoop K=8, R=3 (lr=5e-6, n=3 seeds)` | `95.6 / — / 53.98 ± 0.66` | `— / 65.23 ± 0.45` | `99.6 / 88.4 / 90.9` | `49.47 ± 1.07 / —` | `0.246` |
| **`A → GhostLoop K=1, R=1 (lr=5e-6, n=3 seeds)`** | **`97.8 / 92.6 / 56.28 ± 0.22`** *($p=0.037$ vs K8)* | `— / 65.77 ± 3.62` | `99.7 / 88.0 / 90.8` | **`50.03 ± 0.83`** `/ —` | **`0.168`** (`KL_ZH -75%`) |
| `A → LoRA (r=16, lr=1e-4, s42)` | `40.5 / 37.5 / 24.03` | `27.2 / 17.40` | `99.7 / 87.3 / 89.0` | `38.64 / 72.08` | `1.340` |
| **`GhostLoop(A) → GhostLoop(B) K=1, R=1 (5e-6, s42)`** | **`98.6 / 95.5 / 55.04` (`101.4%` vs `54.28` start!)** | `95.6 / 67.30` | `99.5 / 88.2 / 90.8` | `51.02 / —` | — |

- **Scaffolding Lifecycle Across Stages (`Reset` vs. `Reuse`)**: For 2-stage continual SFT, **discarding and re-initializing scaffolding (`Reset`, default)** is cleanest and lowest-variance (`3/3` seeds over direct `Reuse-Warm`). Across 3+ stage chains (`JSON → RPC2 → Long-CoT`), direct `Reuse-Warm` suffers plasticity collapse due to stale cloned RMSNorms (`6.3%–6.7%` drift), which is cleanly fixed by **`Reset`** or **`--init-aux-ckpt ... --init-aux-mode sync_norm`** (keeps gates/pass embeddings, re-syncs RMSNorms to the updated backbone). Never freeze scaffolding (`--freeze-aux`, catastrophic drop `54.6% → 38.3%`) or skip the 80-step warmup (`KL +27%–50%`).
- **Caveats**: At `lr=5e-6`, `K=1, R=1` showed higher single-seed SVAMP variance on `s2026` (`61.6%`, vs `K=1, R=3`'s steady `66.60 ± 0.87%`), and high-LR (`5e-6`) two-stage stacking still saturates Ring-2/Ring-2.5 chat spillover—use low LR (`1.5e-6`) or explicit negative chat samples when chat isolation is required.

#### C. Multi-Step Algorithmic Reasoning on Full-Attention (`Dual-420`, Paired `n=8` + `Qwen3-1.7B`)
On deep multi-step reasoning (`Dual-420`, `lr=3e-6`), the optimal full-attention strategy flips decisively to **`--preset reasoning` (`K=8, R=3`)**:

| Suite & Arm (Standard 28L Export) | `Dual-420` (420q) | **OOD Math (3,069q)** ↑ | `GSM8K` | `MATH-500` | `NonMath` (4,377q) | `KL(MATH-500)` ↓ | Tail Drift `L20..27` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B-Instruct` (`n=5` seeds)** | | | | | | | |
| `Pure28L` | `325.40 ± 8.08` | `48.62 ± 0.91%` | `51.48%` | `30.16%` | `74.05%` | `1.099 ± 0.032` | `2.022e-3` |
| `Adapter28L` | `326.20 ± 5.45` | `48.53 ± 1.87%` | `51.34%` | `30.32%` | `73.81%` | `0.932 ± 0.044` | `1.813e-3` |
| `GhostLoop K=1, R=1` *(under-absorbs: `25.4%`, `dH=+0.25`)* | `325.60 ± 6.95` | `47.88 ± 1.20%` *(0W/5L vs K8)* | `51.49%` | `28.60%` | `73.76%` | `1.114 ± 0.032` | `1.887e-3` |
| **`GhostLoop K=8, R=3`** *(`--preset reasoning`: `52.8%`, `dH=-1.31`)* | **`326.40 ± 6.43`** | **`49.83 ± 0.86%`** *($p=0.023$ vs K1)* | **`53.55%`** | **`31.48%`** | `74.04%` | **`0.907 ± 0.038`** *($p=0.0011$)* | **`1.769e-3`** *($p<0.0001$)* |
| **`Qwen2.5` Pooled (`n=8`: 5 Inst + 3 Base)** | | | | | | | |
| `Pure28L` / `Adapter28L` | `323.1 / 325.3` | `49.42% / 49.77%` | `53.2 / 54.0` | `30.8 / 30.8` | `74.06 / 73.96` | — | — |
| `GhostLoop K=1, R=1` | `323.62 ± 7.11` | `48.55 ± 1.37%` *(0W/8L vs K8)* | `53.43%` | `29.55%` | `73.97%` | — | — |
| **`GhostLoop K=8, R=3`** *(`--preset reasoning`)* | `324.88 ± 5.46` | **`50.13 ± 0.83%`** *($p=0.0044$ vs K1)* | **`55.12%`** | **`31.45%`** | **`74.22%`** | — | — |
| **`Qwen3-1.7B` (`s42`, `val_ce₀=2.34`)** | | | | | | | |
| `Pure28L` / `GhostLoop K=1, R=1` | `343 / 338` | `60.70% / 59.62%` | `65.8 / 63.7` | `46.8 / 47.8` | `68.89 / 67.94` | `1.352 / 1.105` | `0.709 / 0.670e-3` |
| **`GhostLoop K=8, R=3`** *(`--preset reasoning`)* | `341` | `60.58%` | **`66.11%`** | `47.40%` | `68.39%` | **`1.049`** | **`0.608e-3`** |

---

## Honest Guide: When to Use (and When NOT to Use) GhostLoop

| Scenario | Initial Shock (`Step-0 val_ce`) | Recommendation | Evidence |
| :--- | :---: | :--- | :--- |
| **Hybrid SSM / Linear-Attn** (`Granite-4.0-H`, native `Qwen3.5`) multi-step reasoning SFT | High (`≥ 1.2`) | **`--preset reasoning`** (`K≈2×interval, R=3`) or **`--preset hybrid_full`** | `Qwen3.5 K=8,R=3`: `+8q` (`349`), `K=24` OOD `> Base`; `Granite K=16,R=3`: `+14q` (`335`), `K=40` `Extreme +6.67 pp` & OOD `> Pure` |
| **Full-Attention** (`Qwen2.5`, `Qwen3`) high-shock multi-step reasoning SFT | High (`≥ 1.2`) | **`--preset reasoning`** (`K=8, R=3`) | Beats `K=1, R=1` on `5/5` Instruct (`p=0.023`), `8/8` Pooled (`p=0.0044`), and `Qwen3-1.7B`; cuts `KL(MATH-500)` `-17.5%` (`p=1.8e-5`) |
| **Zero-Replay Continual Multi-Skill SFT (`A → B`)** on Full-Attention | High (`≥ 1.2`) | **`--preset surgical`** (`K=1, R=1`) + `Reset` | `lr=3e-6`: `57.85% > start`; `lr=5e-6` 3-seed: `56.28%` vs `K=8 53.98%` (`p=0.037`), `KL_ZH -75.3%`; 3+ stage chains: add `--init-aux-mode sync_norm` |
| **Protocol / Tool-Calling / Pure-Format SFT** on Full-Attention | High (`≥ 1.2`) | **`--preset surgical`** (`K=1, R=1`) | L3 `1.5e-6`: **`0.00%`** R2 spillover (`0/400`); L3 `3e-6` 3-seed: **`32.0%`** vs `Pure 58.6%` (`p=0.015`); L1 `2.5e-6`: **`8.8%`** vs `K=8 26.4%` |
| **Low-Shock In-Distribution Math SFT** (e.g. `NuminaMath-CoT 10K` on Qwen2.5) | Low (`~0.58`) | **Use Standard `--mode pure` SFT** | Little shock to absorb (`< 0.8`); `Pure` remains strongest on Non-Math (`72.63%` vs `71.79%`) |
| **Pure Semantic Refusal Inside Identical Trigger Wrapper** (Ring 1, zero negatives) | Any | **Add Negative Data** | Weight anchoring alone cannot separate Ring 1 without negative samples |
| **Over-Trained Easy Syntax SFT** (high LR `7e-6` / `1.5ep` on compact JSON v2) | High (`1.35`) | **Lower LR** (`1.5e-6–3e-6`) | Excessive steps break cross-lingual isolation and widen Pass-1 export gap |

---

## Installation & Hardware Requirements

- **Platform**: **Linux + NVIDIA CUDA GPU** for training (Triton is marked `sys_platform == 'linux'` so package installation won't break on Windows/macOS, while calling the fused Triton entropy kernel on unsupported platforms raises an actionable `RuntimeError`).
- **Measured Training VRAM (`NVIDIA A100-SXM4-40GB`, `Qwen2.5-1.5B-Instruct`, FP32 master weights + fused `AdamW` + BF16 autocast + adaptive gradient checkpointing)**:
  - **Full-param `GhostLoop` (`B=16, T=576`, unfrozen `optimizer.step()`)**: **`24.5 GiB` alloc / `26.5 GiB` reserved** (`--preset surgical`, `K=1, R=1`) or **`25.7 GiB` alloc** (`--preset reasoning`, `K=8, R=3`), comparable to `Pure` SFT (`24.0 / 26.1 GiB`).
  - **Hybrid SSMs**: `IBM Granite-4.0-H-1B` runs up to full-layer `K=40` (`B=16, T=576`) in **`23.9 / 26.2 GiB`** with zero OOM; `Qwen3.5-0.8B` (`B=20`) uses **`~7.3 GiB`**.
  - **Target GPU**: **A100-40GB class** for full-parameter 1.5B training *(32 GB is an unverified theoretical floor; do not attempt full-parameter 1.5B training on 16/24 GB GPUs)*. For 24 GB GPUs (RTX 3090/4090), `--mode lora` keeps the frozen base in BF16 (`17.80 GiB` alloc / `18.53 GiB` reserved), or run `Qwen3.5-0.8B` / `examples/quickstart_api.py`.
- **Training Time Overhead**: **`+14.7%`** total wall-clock time for `--preset surgical` (`K=1, R=1`: `156s` vs `Pure 136s`), **`1.29×`** step time for `--preset reasoning` (`K=8, R=3`), and `@torch.compile` accelerated einsum SSD for `Granite-4.0-H` (`1.66s/step` at `K=16` vs `Pure 1.27s`), with **`0%` extra inference latency** after export.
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
- **Full-parameter GhostLoop (A100-40GB class)**: **warm start ~10–20 s** on A100 with cached model & Triton cache; **cold start** adds first-time 1.5B download (~3 GB) + Triton JIT compilation + BF16 export (~3 GB disk):

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy \
  --mode ghostloop --preset surgical \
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

**Success indicator & export verification**: Look for `[ghostloop:arch] ...`, `[ghostloop:...] DONE in ... | Standard HF exported to runs/smoke_toy/standard_hf`, plus `train_meta.json` and `standard_hf/model.safetensors`. Reload cleanly via standard `AutoModelForCausalLM.from_pretrained("runs/smoke_toy/standard_hf")`.

### 2. Fine-Tune a Supported HuggingFace Model on Your Own Data
> **Bring your own JSONL files**: `data/` is excluded by `.gitignore`, so replace `data/train.jsonl` and `data/val.jsonl` below with your own files (each line requires non-empty `{"prompt": "...", "solution": "..."}`; invalid lines fail fast with line numbers). To test without preparing data, use §1 above.

```bash
# Surgical / Format / Tool-Calling / Continual SFT (Full-Attn -> K=1, R=1; Hybrid -> K=N, R=3):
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
```

At the end of training, GhostLoop discards the temporary scaffolding and exports a **100% standard HuggingFace BF16 model** to `.../standard_hf/`. For 2-stage continual SFT, fresh `Reset` (default) is cleanest; for 3+ stage chains where scaffolding reuse is desired, pass `--init-aux-ckpt prev_stage/aux_scaffolding.pt --init-aux-mode sync_norm`. Switch `--mode` between `pure`, `adapter`, `lora`, and `ghostloop` for paired ablations.

### 3. Python API Quickstart (Asserts Step-0 Identity & Backward Gradients)
Runs strict assertions verifying `max |h_ghost - h_std| == 0.0` at Step 0 and non-zero finite backward gradients on both scaffolding gates and backbone (`batch_size=1`, friendly for 24 GB GPUs; works on `Qwen2.5`, `Qwen3`, `Qwen3.5`, and `Granite-4.0-H`):

```bash
python examples/quickstart_api.py --model Qwen/Qwen2.5-1.5B-Instruct --preset auto
```

### 4. One-Command Benchmark Reproduction (L3 & L4)
- **Prerequisites**: Training venv with `python -m pip install -e ".[benchmarks]"` + separate vLLM venv (`pip install vllm==0.32.0`, passed via `VLLM_PYTHON`), `bash`, `curl`, and network access or cached offline assets. *(Note: **L4 requires `VLLM_PYTHON` before Stage-A training** because `build_pure_format_json.py` generates Stage-A solutions via vLLM.)*
- **Time & Disk Budgets** (`1× A100-40GB`, excluding HF base model cache):
  - **L3 Qwen (8 BF16 exports)**: **~`0.6–0.8` GPU·h**, **~`23 GiB` disk** (`Granite` 6 exports: **~`0.8–1.0` GPU·h**, **~`17 GiB` disk**)
  - **L4 Continual (2 Stage-A + 8 Stage-B BF16 exports)**: **~`1.0–1.3` GPU·h**, **~`29 GiB` disk**
  - *(Once `eval_*.json` finishes, individual `standard_hf/` checkpoints can be archived or deleted.)*

```bash
# L3 Surgical Tool-Calling & 4-Ring Concentric Granularity
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l3-qwen25
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh ibm-granite/granite-4.0-h-1b runs/repro-l3-granite4

# L4 Zero-Replay Continual SFT (isolated Stage-A + Stage-B data, evaluates BOTH starts & writes l4_repro_summary.json)
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l4_continual.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l4-json2rpc
```

---

## Repository Layout

```text
GhostLoop/
├── ghostloop/
│   ├── scaffolding.py              # GhostLoopModule, Triton online entropy, chunked dual-exit CE, native Qwen3.5 GDN, Granite Mamba-2 SSD, presets & Step-80 diagnosis
│   ├── trainer.py                  # Unified 4-arm trainer (pure | adapter | lora | ghostloop) with `--preset` & continual lifecycle flags
│   └── __init__.py
├── examples/
│   ├── quickstart_api.py           # Python API demo + strict Step-0 identity & backward gradient assertions across all supported architectures
│   └── toy_{train,val}.jsonl       # 16+4 RPC2 samples for CLI smoke testing
├── scripts/
│   ├── repro_l3_toolcall.sh        # L3 4-ring surgical tool-calling benchmark with manifest & disk checks
│   └── repro_l4_continual.sh       # End-to-end Stage A -> Stage B L4 continual benchmark + self-contained retention summary
├── benchmarks/
│   ├── prepare_public_data.py      # GSM8K / SVAMP / MATH-500 / MGSM-zh data builder (Parquet & TSV fallbacks + count checks)
│   ├── eval_public_suite.py        # Shared 4-benchmark math prompts, answer parser & HF evaluator
│   ├── build_toolcall_rpc_v1.py    # Function-disjoint 4-ring tool-calling dataset builder
│   ├── build_pure_format_json.py   # Zero-knowledge-confound pure format-conversion builder (compact_v2 & schema_v1)
│   ├── eval_toolcall_vllm.py       # 4-ring concentric tool-calling & spillover evaluator (vLLM, incl. Qwen3.5 fast eager path)
│   ├── eval_pure_format_vllm.py    # Strict JSON schema & cross-lingual spillover evaluator (vLLM)
│   ├── eval_public_vllm.py         # 3,069q 4-benchmark public math evaluator (vLLM)
│   ├── eval_nonmath_models.py      # 4,377q deterministic MC non-math retention (ARC-C/MMLU/C-Eval)
│   ├── audit_mechanistic_models.py # Per-layer Frobenius drift & exact multi-probe KL(P_base || P_sft)
│   └── ...                         # Additional ablation & auxiliary evaluators (Dual-420, Numina10K, Think, multi-seed audits)
├── tests/
│   └── test_scaffolding_cpu.py     # Pure-CPU unit tests (mask compat, arch detection, presets, Step-80 diagnosis, zero-init, JSONL & result checks)
├── requirements/
│   └── verified.txt                # Exact verified CUDA 12.8 training stack pins
├── results/
│   ├── surgical_20261130/          # Machine-verified JSON summaries (Pareto, L3, L4, Granite L3)
│   ├── published_runs/             # Machine-verified JSON summaries (Qwen2.5 8-seed, Qwen3-1.7B & Granite Dual-420)
│   └── v0.2_depth_reuse/           # Machine-verified JSON summaries (56 files: K×R sweeps, Qwen3.5 GDN, continual lifecycle & parity suites)
├── docs/
│   ├── TECHNICAL_REPORT.md         # Core technical report (architectures, 10-arm Pareto, mechanistic audit & negative results)
│   ├── V02_EXPLORATION_REPORT.md   # Depth/pass scaling law, architecture × task-type parity, scaffolding lifecycle & engine optimization report
│   └── assets/                     # Vector SVG figures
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
