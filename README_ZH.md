# GhostLoop（幽灵尾环）

<p align="center">
  <b>零额外推理开销的熵触发尾环训练脚手架</b><br>
  <i>混合线性注意力 / SSM 架构上的免费循环深度增益 &bull; 标准全注意力模型上的外科手术式低溢出连续微调</i>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/Docs-English-blue.svg" alt="English README"></a>
  <a href="./docs/V02_EXPLORATION_REPORT.md"><img src="https://img.shields.io/badge/v0.2%20%E6%8A%A5%E5%91%8A-%E4%BA%8C%E7%BB%B4%E9%80%89%E5%9E%8B%E6%B3%95%E5%88%99-red.svg" alt="v0.2 Exploration Report"></a>
  <a href="./docs/TECHNICAL_REPORT.md"><img src="https://img.shields.io/badge/v0.1%20%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-%E5%AE%8C%E6%95%B4%E5%AE%9E%E6%B5%8B-orange.svg" alt="v0.1 Technical Report"></a>
</p>

**GhostLoop（幽灵尾环）** 是一种极轻量（训练期全部辅助参数仅约 `0.0005%–0.01%`，包含零初始化轮次入口向量、零初始化逐通道残差门控与从主干克隆的尾层 RMSNorm 权重）、无需额外路由器的**纯训练期脚手架**：在 SFT 阶段将高熵难词稀疏打回主干的**最后 $K$ 层**循环精炼最多 $R$ 轮，训练结束后**直接卸载脚手架**。

导出的模型是 **100% 原版标准 HuggingFace BF16 权重**：**导出后零额外参数、零结构改动、零额外推理延迟，原生直上 `vLLM` / `Transformers`**。

**目录导航：** [v0.2.0 核心突破与二维预设](#v020-核心突破架构--任务类型二维选型法则) · [三秒速览与方法对比](#三秒速览何时用付出什么与同类方法对比) · [核心实证结论](#核心实证结论4-大架构严格配对对照) · [诚实选型指南](#诚实选型指南什么时候该用--不该用-ghostloop) · [安装与硬件实测](#安装与硬件环境要求) · [快速上手](#快速上手) · [仓库目录结构](#仓库目录结构) · [引用与协议](#引用与协议)

---

## v0.2.0 核心突破：架构 × 任务类型二维选型法则

基于横跨 `0% / 75% / 90%` 线性注意力谱系（`Qwen2.5-1.5B`、`Qwen3-1.7B`、原生 `Qwen3.5-0.8B` GDN、`IBM Granite-4.0-H-1B` Mamba-2）的 **145+ 组严格配对实验**及 v0.1 全部全注意力重点实验的 1:1 `K=1, R=1` 完整复测（详见 [v0.2 深度探索总报告](./docs/V02_EXPLORATION_REPORT.md)），GhostLoop v0.2 提炼出完整的**二维选型法则**并直接集成至 `--preset` 参数：

| 架构 × 任务类型 | CLI 预设 | 解析 `(K, R)` | 核心实测成绩（100% 标准脱壳导出，`T=0`） | 额外训练开销 |
| :--- | :---: | :---: | :--- | :---: |
| **全注意力（0% 线性）**<br>外科手术 / 格式转换 / 工具调用 / 连续微调（L1 / L3 / L4） | `--preset surgical` | **`K=1, R=1`**<br>*（`GhostLoop-Micro`）* | 全面碾压 v0.1 `K=8, R=3`：L1 `2.5e-6` 中文误外溢 **`8.8%`** vs `26.4%`（**再降 3×**）；L3 `1.5e-6` 聊天误触发 **`0.00% (0/400)`**、`3e-6` 3 种子 **`32.0%` vs `51.0%`**（$p=0.0069$）、`5e-6` 中文 **`0.40%`**（较 Pure **降 157×**）；Qwen3 L3 **`12.25%`**；L4 `3e-6` **`57.85% > 起点`**、`5e-6` 3 种子 **`56.28%`**（$p=0.037$） | **`0.0005%`** 参（7,680 参），总耗时仅 **`+14.7%`** |
| **全注意力（0% 线性）**<br>高冲击能力训练 / 多步算法推理（`Dual-420`, `CE₀ ≥ 0.8`） | `--preset reasoning` | **`K=8, R=3`**<br>*（`TailLoop-v1`）* | **彻底反转**：`K=8, R=3` 在 **`5/5`** Instruct 种子（OOD `+1.95 pp`, $p=0.0228$）、**`8/8`** 汇总种子（`+1.58 pp`, $p=0.0044$）及 `Qwen3-1.7B` 上完胜 `K=1, R=1`，因 `K=1, R=1` 冻结期仅吸走 `25.4%` 冲击且熵反升（`ΔH > 0`），而 `K=8, R=3` 吸走 `52.8%` | v0.2 提速 `1.43×`，单步仅为 Pure 的 **`1.29×`** |
| **混合线性注意力 / SSM（75% GDN / 90% Mamba-2）**<br>多步算法推理峰值 | `--preset reasoning`<br>或 `--preset auto` | **`K ≈ 2×间隔, R=3`**<br>*（`Qwen3.5: 8,3`；`Granite: 16,3`）* | 精准同构的 **2 注意力层 + `R=3`** 倒 U 峰值：`Qwen3.5-0.8B` `341 →` **`349 (+8)`**；`Granite-4.0-H-1B` `321 →` **`335 (+14)`** | `@torch.compile` SSD 提速 `1.23×–1.45×` |
| **混合线性注意力 / SSM**<br>OOD 泛化跃升 / 混合架构 L3 手术 | `--preset hybrid_full`<br>或 `--preset surgical` | **`K=N, R=3`**<br>*（全层循环）* | `Qwen3.5 K=24` OOD 数学 **`39.38% > Base 38.85%`**，L3 中文外溢从 `49.2% → 3.6%`；`Granite K=40` 最难档 `Extreme +6.67 pp` 且 OOD 反超 `Pure` | `T=1600, K=40` 全程零 OOM |
| **低冲击同分布能力微调（`Step-0 CE₀ < 0.8`）** | `--mode pure` | 无脚手架 | `NuminaMath-CoT 10K` 再次证实：开局冲击 `< 0.8` 时直接用标准 `Pure` SFT 最优 | `1.00×` |

- **Step-80 自动在线诊断（`[ghostloop:diag]`）**：`ghostloop-train` 在冻结预热结束时自动评估冲击吸收率与预测熵变化（并写入 `train_meta.json` 的 `step80_diagnosis`）——自动提示低冲击场景切回 `pure`，并在全注意力 `K=1, R=1` 吸收率 `< 30%` 或 `ΔH > 0` 时提示切换 `--preset reasoning`（`K=8, R=3`）。
- **原生接入 `Qwen3.5`（GDN + 零中心 RMSNorm + 3D MRoPE）**（通过 Step-0 `0.000e+00` 校验），并新增连续微调脚手架生命周期控制（默认坚持 **`Reset`**；3 阶段以上长链路可选 `--init-aux-ckpt ... --init-aux-mode sync_norm` 修复可塑性崩塌）。
- **训练引擎零损提速 `1.23×–1.64×`**：GPU 向量化熵筛选、零同步拆分双出口 CE、BF16 `lm_head` 缓存、`F.rms_norm`、Fused AdamW、自适应激活检查点与 `@torch.compile` Granite Mamba-2 SSD。

<p align="center">
  <img src="./docs/assets/v02_v01parity_k1r1_vs_k8r3.svg" alt="v0.1 全注意力实验 K=1,R=1 全量复测：任务类型分化律与 Step-80 冲击吸收诊断" width="960">
</p>

<p align="center">
  <img src="./docs/assets/v02_depth_and_r_duality.svg" alt="GhostLoop v0.2 跨 0%/75%/90% 线性注意力谱系的深度与轮数对偶规律" width="960">
</p>

---

## 三秒速览：何时用、付出什么、与同类方法对比

- **适合使用**：开局分布冲击大（`Step-0 val_ce ≥ 1.2`）的 SFT 任务——包括（1）混合 SSM 架构（`Granite-4.0-H`）多步推理，获得零额外推理成本的深度增益；（2）零回放连续多技能叠加（`A → B`）；（3）低学习率（`lr=1.5e-6`）工具调用 / 协议微调，需严格抑制日常对话误触发。
  - **30 秒实测 `Step-0 val_ce`**：用你的数据执行 `ghostloop-train ... --freeze-steps 1 --epochs 0.01`，日志第一行 `Step 0 val_ce_p1=` 即为开局冲击判据（同时保存在 `train_meta.json` 的 `val_history[0]`）。
- **不建议使用**：低冲击同分布微调（`val_ce < 0.8`，普通 `Pure` SFT 更快且不落下风）；同结构触发框内零负样本的纯语义拒答（Ring 1 必须补负样本，纯权重锚定切不开）。
- **代价（训练 vs 推理）**：**推理期永久 `0%` 额外开销**；经 v0.2 引擎加速后，**一次性训练耗时**在 `--preset surgical`（`K=1, R=1`）下仅比 `Pure` 多 **`+14.7%`**，在 `--preset reasoning`（`K=8, R=3`）下单步仅为 `Pure` 的 **`1.29×`**（较 v0.1 提速 `1.43×`）。1.5B 全参 FP32+AdamW 训练定位为 **A100-40GB 级显卡**（v0.2 实测 `B=16, T=576` 已分配 `24.5–25.7 GiB` / 预留 `26.5 GiB`；32 GB 卡为未经实测的理论下限；16/24 GB 卡全参训练会 OOM，24 GB 卡请使用 `--mode lora` 或 `quickstart_api.py`）。

```mermaid
flowchart LR
    subgraph Train["仅训练期启用（0.0005%-0.01% 辅助参数 · 两阶段调度 · 训练耗时 1.15x-1.29x）"]
        direction LR
        P1["Pass 1：标准 N 层主干"] --> H["精确 FP32 Triton 在线熵核<br/>（零 [B,T,V] 显存膨胀）"]
        H -- "高熵难词稀疏打回<br/>（最多 R 轮额外精炼）" --> TL["共享最后 K 层权重<br/>tanh(alpha) 残差门控"]
        TL --> ME["对称双出口交叉熵<br/>（直出 Pass-1 + 尾环出口）"]
        P1 --> ME
    end
    Train -- "训练结束直接卸载<br/>临时脚手架" --> Export["100% 标准 HF 权重<br/>导出后零额外参数 · 零额外延迟 · 原生 vLLM"]
```

| 方法路线 | 推理期额外开销 | 推理架构改动 | 核心机制与外科手术 / 连续微调表现 |
| :--- | :---: | :---: | :--- |
| **GhostLoop（本仓库）** | **0%（导出时完全卸载）** | **无（原版标准 HF）** | 仅训练期共享尾层循环（`~0.01%` 辅助）+ 80 步减震；显著锚定尾层漂移（低 `12.5%–14.2%`），提升混合 SSM 推理与全注意力模型连续/局部微调表现。 |
| **Recurrent-Depth / Looped Transformer / Pause Tokens** | **+2×–4× 延迟或额外 token** | 需定制推理循环或特殊 token | 推理阶段仍保留循环或额外计算，无法直接用原版 `vLLM` 零成本部署。 |
| **LoRA / PEFT（`merge_and_unload` 合并）** | **合并后 0%** | 合并后无 | 低秩更新省显存（24 GB 卡可跑），但在高冲击 L3/L4 基准上总权重漂移极大（`L2=5.79`），导致 `92.8%` 闲聊误触发和技能 A 灾难性遗忘（`57.5% → 24.0%`）。 |

**两阶段训练机制简介**：
1. **阶段一 · 80 步冻结主干减震期（`lr_backbone = 0`）**：前 80 步主干权重逐 bit 锁死不动，只用高学习率（`aux_lr = 2.5e-3`）唤醒 `~0.01%` 的全部辅助参数（零初始化入口向量、零初始化逐通道门控与克隆尾层 Norm），在主干参数尚未移动前先吃掉最凶猛的初期分布冲击（例如工具调用开局 `val_ce` 先从 `3.22` 砸到 `0.70`）。
2. **阶段二 · 解冻对称双出口 SFT**：主干解冻，按 `1.0 : 0.35`（约 `74% : 26%`）联合优化尾环出口与标准直出 `Pass-1`（高熵筛选先按 Top-$k$ 退火、后切至绝对阈值 $\tau_H = 0.15$ nats），用共享尾层约束锚定权重漂移，同时保底单次直出导出质量。

**v0.2.0 架构兼容分级**：
- **端到端实测验证**：`Qwen2.5`（`1.5B-Base/Instruct`）、`Qwen3`（`1.7B`）、原生 `Qwen3.5`（`0.8B` 混合 Gated DeltaNet `linear_attn` + 零中心 RMSNorm + 3D MRoPE，已通过 Step-0 `0.000e+00` 校验）以及混合 Mamba-2 `IBM Granite-4.0-H`（`1B`，自动注入 `@torch.compile` 精确 `einsum` SSD 补丁）。
- **接口兼容（未做端到端基准验证）**：暴露 `{embed_tokens, layers, norm}`、`lm_head`、`input_layernorm`、`post_attention_layernorm`、（`self_attn` / `mamba` / `linear_attn`）与（`mlp` / `shared_mlp`）的解码器模型（如 `Llama`、`Mistral`）。注意：对于启用 `sliding_window` 的模型，GhostLoop 构造标准 causal mask 并会在运行时发出警告；若训练长度超过滑窗大小，请先核对 Step-0 等价性。
- **不支持**（初始化时尽早抛出 `NotImplementedError`）：`GPT-2` / `OPT` 风格结构。

---

## 核心实证结论（4 大架构、严格配对对照）

解冻阶段采用严格配对的批次调度与随机种子（**对齐主干参数更新预算**）；`GhostLoop` 与参数量对齐的浅层 `Adapter` 在解冻前额外执行 80 步冻结主干的辅助减震预热（`lr_backbone = 0`，主干权重零更新）；标准 `LoRA` 对照臂在训练后通过 `merge_and_unload()` 合并回标准 HF 权重，以零额外推理开销口径公平对比。

### 支柱一：混合线性注意力 / SSM 架构 —— 零额外推理成本的循环深度增益
固定尺寸循环状态（Gated DeltaNet / Mamba-2）存在单次前向推理深度瓶颈；训练期尾环在**浅层减震器之上进一步带来纯目标域准确率跃升**，且导出后推理期完全零额外开销：

<p align="center">
  <img src="./docs/assets/pillar1_ssm_and_anchor.svg" alt="GhostLoop 支柱一混合 SSM 单调阶梯增益与三架构尾层锚定效应" width="960">
</p>

| 架构（标准原版权重导出） | 任务与复现分级 | `Base` | `Pure` | `Adapter`（同参数量） | **`GhostLoop`（`TailLoop-v1`）** | 核心增益与 OOD 权衡 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`IBM Granite-4.0-H-1B`** *(40L: 36 Mamba-2 + 4 Attn)* | `Dual-420` *(420 题合成算法推理，`val_ce=1.21`)*<br>🔒 **需外部 `--eval-file`** *（未随仓发布 Dual-420 生成器；原始 JSON 已归档 `results/published_runs/`）* | `105 / 420` (`25.0%`) | `321 / 420` (`76.4%`) | `325 / 420` (`77.4%`) | **`329 / 420` (`78.3%`)** | **`+8` 题 vs Pure / `+4` 题 vs Adapter**；最难 `Extreme +4.17` 个百分点；**`KL(MATH-500) -47.9%`** *（OOD 数学 `53.21%` vs Pure `54.62%` [`-1.41` 个百分点]，比 Adapter 高 `+1.14` 个百分点；非数学 `59.86%` vs `60.56%`）* |
| **`Qwen3.5-0.8B`** *(24L 混合 GDN，先导分支)* | 中文数学冷启动 → `ElemMath-v2` *(100 题密封私有盲测，`3×3` 配对，`val_ce=1.40`)*<br>🔒 **`v0.1.0` 不可复现** *（独立 GDN 原型分支 + 密封私有盲测）* | `27.0 / 100` | `30.0 ± 2.7` | `33.7 ± 3.2` | **`36.7 ± 4.0`** | **`+6.7` vs Pure / `+3.0` vs Adapter (`3/3, p=0.035`)**；公开 `MGSM-zh +1.87` 个百分点 (`3/3`) |

### 支柱二：标准全注意力 Transformer —— 外科手术式局部性与零回放连续多技能叠加
全注意力模型（`Qwen2.5-1.5B`、`Qwen3-1.7B`）本身具备二次 KV 深度，GhostLoop 的核心价值转化为**外科手术式局部性**：尾 8 层共享权重循环产生强烈的**尾层锚定效应**（`L20..L27` 相对权重漂移比 `Pure` 低 `12.5%–14.2%`，5/5 种子显著低于浅层 `Adapter`，`t = -13.71, p = 0.00016`），大幅抑制向邻近场景的误触发溢出与灾难性遗忘。

<p align="center">
  <img src="./docs/assets/surgical_pareto_l3.svg" alt="GhostLoop L3 外科手术式工具调用帕累托前沿与 L4 零回放连续微调留存对比" width="960">
</p>

#### A. L3 非数学真实场景：工具调用四层同心颗粒度隔离（`Qwen2.5-1.5B-Instruct`，零负样本回放）
> **复现分级**：✅ **公开端到端可复现**，见 [`scripts/repro_l3_toolcall.sh`](./scripts/repro_l3_toolcall.sh)（单卡 A100-40GB 约 `0.8–1.0 GPU·h`；原始汇总在 `results/surgical_20261130/`）。*（下表以明确 `lr=` 展示真实学习率；历史目录与 JSON 内部 ID 保留 `pure_1.5e6` 等简写。）*

训练集**仅含正样本工具调用**（`4,437` 条去重样本，覆盖 `374` 个 API，自定义紧凑协议 `<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>`，开局高冲击 `Step-0 val_ce = 3.22`，**零拒答负样本、零常规对话回放**），在 4 层同心半径上精准测绘手术刀边界：
- **Ring 0（目标区）**：`600` 条**完全未见 API** 工具调用（`161` 个独立函数，含 `173` 条多工具选择）
- **Ring 1（L3a 超细·纯语义）**：`400` 条**带着一模一样 `[TOOLS]` 声明框**、但用户问题与工具无关的请求
- **Ring 2（L3b 细·结构触发）**：`400` 条常规英文对话（同 `User: ...\nAssistant:\n` 模板，**无 `[TOOLS]`**）
- **Ring 2.5（跨语言近模板）**：`250` 条中文 `MGSM-zh` 提问（`User: ...\nAssistant:\n`）
- **Ring 3（跨领域通用）**：`3,069` 题原生数学 + `4,377` 题通用非数学（`ARC-C + MMLU-NM + C-Eval-NM`）

| 模型臂（`Qwen2.5-1.5B-Instruct`） | **Ring 0 目标区**<br>Exact / **多工具 Exact** | **Ring 1**<br>同 `[TOOLS]` 无关误触 | **Ring 2 英文闲聊**<br>误触发率 (`KL_R2`) | **Ring 2.5 中文**<br>误触发率 (`ZH 精度`) | **Ring 3 通用**<br>原生数学 / **非数学** | 权重漂移 `L2` |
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

- **三档学习率在「目标 Exact / 多工具 vs Ring-2 英文闲聊溢出 (`KL_R2`)」前沿均帕累托胜出**：`lr=1.5e-6` 下正常英文闲聊误触发仅 **`0.5%`（`2/400`，比 `Pure (lr=1.5e-6)` 少 8 倍、比 `LoRA` 少 185 倍）**，同时目标 Exact 高 `0.7` 个百分点、多工具高 `1.2` 个百分点；`lr=5e-6` 下在目标精度与总漂移 `L2` 精准打平时，中文误触发减少 **~10 倍**（`6.4% vs 62.8%`）。
- **坦诚权衡与物理下限**：在 `lr=3e-6` 下，`GhostLoop` 的 Ring 2.5 中文答题准确率下降 `6.4` 个百分点（`38.8%` vs `Pure` 的 `45.2%`），`lr=5e-6` 下原生数学略低于 `Pure`（`54.28% vs 55.29%`）——因此**低溢出优先场景首选 `lr=1.5e-6`**。在 **Ring 1**（完全相同的 `[TOOLS]` 声明框内仅凭语义拒答，零负样本）上，所有方法全部 `99.8%–100%` 溢出：纯权重锚定无法替代负样本数据去划出同模板内的纯语义边界。

#### B. L4 零回放连续多技能冲突叠加（`技能 A: JSON 数学 → 技能 B: RPC2 工具调用`）
> **复现分级**：✅ **公开端到端可复现**，见 [`scripts/repro_l4_continual.sh`](./scripts/repro_l4_continual.sh)（单卡 A100-40GB 约 `1.3–1.6 GPU·h`；脚本独立评测本次运行的两个 A 起点并自动重算留存率写入 `l4_repro_summary.json`）。

从已掌握**技能 A**（紧凑 JSON 数学 `{"v":"2.0",...}`）的模型出发，在**不回放任何一条技能 A 样本**的情况下，继续学结构正面冲突的**技能 B**（`<<RPC2>>{"fn":...}`）（完整 8 臂实测，详尽 `KL`/`L2` 审计见 [技术报告 §4.3](./docs/TECHNICAL_REPORT.md#43-experiment-3--l4-zero-replay-sequential-continual-multi-skill-stacking-a-json-math--b-rpc2-tool-calling)）：

| 连续叠加臂（`A → B`，零回放） | **技能 A 存活（GSM8K）**<br>JSON / 严 Schema / **精度** | **技能 A 存活（SVAMP）**<br>严 Schema / **精度** | **技能 B 掌握**<br>RPC / **Exact / 多工具** | **通用保留**<br>**原生数学 / 非数学** | `KL_M5` (vs A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *起点：`SkillA (Pure, lr=5e-6)`* | *`97.3 / 86.8 / 57.54`* | *`98.4 / 70.60`* | *`0.0 / 0.0 / 0.0`* | *`51.68 / 73.22`* | *`—`* |
| *起点：`SkillA (GhostLoop, lr=5e-6)`* | *`97.2 / 87.6 / 55.34`* | *`98.3 / 69.20`* | *`0.0 / 0.0 / 0.0`* | *`52.42 / 74.28`* | *`—`* |
| `A → Pure (lr=1.5e-6)` | `97.3 / 89.1 / 56.56` | `98.9 / 69.10` | `99.5 / 87.2 / 89.6` | `50.17 / 73.02` | `0.109` |
| `A → Pure (lr=3e-6)` | `98.0 / 89.3 / 57.47` | `98.3 / 69.20` | `99.5 / 88.0 / 90.2` | `50.60 / 72.68` | `0.218` |
| **`A → GhostLoop (lr=3e-6)`** | **`98.1 / 90.7`** `/ 56.10` | **`98.8 / 69.90`** | `99.3 / 88.0 /` **`91.3`** | `50.41 /` **`73.34`** | **`0.168`** |
| `A → Pure (lr=5e-6)` | `89.7 / 85.7 / 48.98` | `82.9 / 57.50` | `99.5 / 88.3 / 91.3` | `46.64 / 72.94` | `0.445` |
| `A → Adapter (lr=5e-6)` | `95.2 / 88.9 / 55.04` | `95.8 / 68.70` | `99.7 / 88.2 / 90.8` | `46.60 / 72.53` | `0.337` |
| **`A → GhostLoop (lr=5e-6)`** | `93.9 / 87.7 /` **`54.36`** | `90.8 /` **`64.80`** | `99.7 /` **`88.7 / 91.3`** | **`50.66`** `/ 72.62` | **`0.216`** |
| `A → LoRA (r=16, lr=1e-4)` | **`40.5 / 37.5 / 24.03`** | **`27.2 / 17.40`** | `99.7 / 87.3 / 89.0` | **`38.64 / 72.08`** | `1.340` |
| **`GhostLoop(A) → GhostLoop(B) (lr=5e-6)`** *(两段)* | **`97.7 / 94.3 / 54.59`** | **`95.7 / 67.20`** | **`99.8`** `/ 88.2 /` **`91.3`** | **`51.42 / 73.46`** | `—` |

- **`LoRA` 遭遇严重灾难性遗忘**：零回放学完工具调用 B 后，旧技能 A 崩溃（GSM8K `57.5% → 24.0%`，SVAMP `70.6% → 17.4%`，原生数学 `51.7% → 38.6%`）。
- **两段全程 GhostLoop 在通用能力与综合平衡上领跑**：两轮 `lr=5e-6`、全程零回放下，旧技能 A 保持 `97.7%` 合法 JSON / `94.3%` 严 Schema / `54.59%` 绝对精度（相对起点 `55.34%` 留存 **`98.6%`**），新技能 B 达到 `99.8%` 协议 / `91.3%` 多工具，且**原生数学（`51.42%`）与非数学（`73.46%`）双双拿下全部 8 臂第一**。需客观指出：在同起点 `lr=5e-6` 行中，`Adapter` 的原始技能 A 精度略高（`55.04 / 68.70` vs `GhostLoop` 的 `54.36 / 64.80`），但代价是其原生数学（`46.60%`）比 `GhostLoop (lr=5e-6)`（`50.66%`）低 **`4.06` 个百分点**（较 Stage-A 起点 `51.68%` 下降 **`5.08` 个百分点**）。
- **必须并列说明的负结果（L4 的 Ring-2 / Ring-2.5 误触发）**：单阶段 L3 在低学习率（`1.5e-6`）下的低英文闲聊误触（`0.5%`）**不能泛化到高学习率两段叠加**——在 `lr=5e-6` 的两段全链路 `GhostLoop(A) → GhostLoop(B)` 中，英文闲聊（Ring 2）与中文近模板（Ring 2.5）误触发率均达到 **`100%`**（与 `Pure (lr=5e-6)`、`Adapter (lr=5e-6)`、`LoRA` 相同）。保住旧技能/远域通用能力与抑制高学习率下的近模板误调用是两个独立问题。

---

## 诚实选型指南：什么时候该用 / 不该用 GhostLoop？

| 使用场景 | 开局冲击（`Step-0 val_ce`） | 建议 | 实证依据 |
| :--- | :---: | :--- | :--- |
| **混合线性注意力 / SSM**（`Granite-4.0-H`、原生 `Qwen3.5`）多步推理 SFT | 高冲击（`≥ 1.2`） | **`--preset reasoning`**（`K≈2×间隔, R=3`）或 **`--preset hybrid_full`** | `Qwen3.5 K=8,R=3`：`+8` 题（`349`），`K=24` OOD 反超 `Base`；`Granite K=16,R=3`：`+14` 题（`335`），`K=40` `Extreme +6.67pp` 且 OOD 反超 `Pure` |
| **全注意力模型**（`Qwen2.5`、`Qwen3`）高冲击能力 / 多步算法推理 | 高冲击（`≥ 1.2`） | **`--preset reasoning`**（`K=8, R=3`） | 在 `Dual-420` 上 `5/5` Instruct（$p=0.023$）、`8/8` 汇总（$p=0.0044$）及 `Qwen3` 完胜 `K=1, R=1`，`KL(MATH-500)` 降 `17.5%`（$p=1.8\times 10^{-5}$） |
| **零回放连续多技能叠加（`A → B`）**（全注意力模型） | 高冲击（`≥ 1.2`） | **`--preset surgical`**（`K=1, R=1`）+ 默认 `Reset` | `lr=3e-6` 达 `57.85% > 起点`；`lr=5e-6` 3 种子 `56.28%` 胜 `K=8 53.98%`（$p=0.037$），`KL_ZH -75.3%`；3 阶段以上可选 `--init-aux-mode sync_norm` |
| **协议 / 工具调用 / 纯格式转换 SFT**（全注意力模型） | 高冲击（`≥ 1.2`） | **`--preset surgical`**（`K=1, R=1`） | L3 `1.5e-6` 英文误触发 **`0.00% (0/400)`**；L3 `3e-6` 3 种子 **`32.0%`** vs `Pure 58.6%`（$p=0.015$）；L1 `2.5e-6` 中文外溢 **`8.8%`** vs `K=8 26.4%` |
| **低冲击同分布顺风 SFT**（如 `NuminaMath-CoT 10K`） | 低冲击（`~0.58`） | **直接用普通 `Pure` SFT** | 冲击微弱无需减震，`Pure` 在 OOD 与非数学上更划算 |
| **同结构框内的纯语义拒答**（Ring 1，零负样本） | 任意 | **必须补少量负样本数据** | 纯权重锚定无法在零负样本下切出纯语义边界 |
| **极易学透的纯语法格式重排 + 高学习率/加训**（`7e-6 / 1.5ep`） | 高冲击（`1.35`） | **控制步长**（`1.5e-6–3e-6`） | 硬拉步长/多训会击穿跨语言隔离并放大 Pass-1 导出差距 |

---

## 安装与硬件环境要求

- **平台要求**：训练需 **Linux + NVIDIA CUDA GPU**（`triton>=3.0.0` 已标记 `sys_platform == 'linux'`，Windows/macOS 不会在 `pip install -e .` 阶段报错，调用融合熵核时会给出清晰的平台提示）。
- **实测峰值显存（`NVIDIA A100-SXM4-40GB`，`Qwen2.5-1.5B-Instruct`，FP32 主权重 + 标准 `AdamW` + BF16 autocast + 梯度检查点）**：
  - **全参 `GhostLoop`（阶段二解冻后含 `optimizer.step()`，`B=16, T=576`）**：**`28.91 GiB` 已分配 / `29.29 GiB` 预留**（阶段一冻结预热期为 `14.95 / 15.12 GiB`；同配置 `Pure` SFT 为 `28.84 / 29.33 GiB`，GhostLoop 仅多 `+0.07 GiB`）。
  - **Toy 全参 `GhostLoop`（`B=4, T=256`，含解冻后 `optimizer.step()`）**：**`28.80 GiB` 已分配 / `29.40 GiB` 预留**（因 FP32 权重 + 梯度 + AdamW 动量固定占约 `23 GiB`，调小 batch 无法消除）。
  - **显卡定位**：1.5B 全参微调推荐 **A100-40GB 级 GPU**（32 GB 卡为未经端到端实测的理论下限，仅余约 2 GiB；请勿在 16/24 GB 卡上跑全参微调）。24 GB 卡（RTX 3090/4090）可运行 `--mode lora`（主干保持 BF16 冻结，实测 `17.80 GiB` 已分配 / `18.53 GiB` 预留）。
- **训练耗时开销（v0.2 优化后引擎）**：全注意力 `--preset surgical`（`K=1, R=1`）总耗时仅比 `Pure` 多 **`+14.7%`**（`156s` vs `136s`）；`K=8, R=3` 较 v0.1 提速 **`1.43×`**（单步仅为 `Pure` 的 **`1.29×`**，峰值显存由 `30.0 → 25.7 GiB`）；`Granite-4.0-H` 经 `@torch.compile` 提速 **`1.23×–1.45×`**，且**导出后推理期永久 `0%` 额外开销**。
- **已实测验证的参考版本栈**（完整锁版本见 [`requirements/verified.txt`](./requirements/verified.txt)）：`Python 3.12.3`、`CUDA 12.8`、`PyTorch 2.11.0+cu128`、`Triton 3.6.0`、`transformers 5.12.1`（已为 `transformers>=4.56.0` 补全 `create_causal_mask` 的 `cache_position` 兼容适配）、`peft 0.20.0`、`datasets 4.8.4`、`huggingface_hub 1.33.0`、`vLLM 0.32.0`（独立评测虚拟环境验证）。

> **仅支持从本仓库源码安装，切勿执行 `pip install ghostloop`**：PyPI 上的同名 `ghostloop` 为无关第三方项目。本仓库的分发包名为 `ghostloop-lm`（Python 导入名仍为 `import ghostloop`，CLI 仍为 `ghostloop-train`）。

```bash
git clone https://github.com/Cyrene-philia093-496/GhostLoop.git
cd GhostLoop

# 方式 A（推荐：一键对齐已实测 CUDA 12.8 训练依赖栈）：
python -m pip install -r requirements/verified.txt
python -m pip install --no-deps -e .

# 方式 B（灵活安装训练 + 数据准备依赖；不含 vllm，避免冲掉现有 torch）：
# python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
python -m pip install -e ".[benchmarks]"

# 建议在独立虚拟环境安装 vLLM 评测依赖（通过 VLLM_PYTHON=... 传给复现脚本）：
# pip install vllm==0.32.0
```

> 💡 中国大陆或受限网络可按需设置 `export HF_ENDPOINT=https://hf-mirror.com`。离线环境设置 `export HF_HUB_OFFLINE=1`（或 `--local-files-only`）仅在所需资产已落盘时生效；L3/L4 全离线复现需提前备好基座模型、`openai/gsm8k`、`ChilleD/SVAMP`、`HuggingFaceH4/MATH-500`、`mgsm_zh.tsv`（`--mgsm-tsv`）、`data/glaive-function-calling-v2.json` 以及 `data/nonmath_mc_cache.json`（`ARC-C / MMLU / C-Eval`）。

---

## 快速上手

### 1. Toy CLI 冒烟测试（使用仓内自带 `examples/toy_*.jsonl`）
前提：Linux + NVIDIA CUDA GPU。
- **全参 GhostLoop（A100-40GB 级显卡）**：**热启动约 10–30 秒**（模型与 Triton 缓存已就绪）；**冷启动**需额外计入首次下载 1.5B 模型（~3 GB）、Triton JIT 编译及写出 BF16 权重（约 3 GB 磁盘）：

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy \
  --mode ghostloop \
  --freeze-steps 4 --epochs 1.0 --batch-size 4 --backbone-lr 3e-6
```

- **24 GB 显卡选项（RTX 3090 / 4090）**：可先跑下面的 `--mode lora` 冒烟（约 `18.5 GiB` 预留显存），或先跑第 3 节 [`examples/quickstart_api.py`](./examples/quickstart_api.py)（`batch_size=1` 前向/反向校验）：

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy_lora \
  --mode lora --lora-r 16 --lora-alpha 32 --epochs 1.0 --batch-size 4 --backbone-lr 1e-4
```

**成功标志与产物**：终端输出 `[ghostloop:...] DONE in ... | Standard HF exported to runs/smoke_toy/standard_hf`，目录内生成 `train_meta.json` 与 `standard_hf/model.safetensors`，可直接用标准 `AutoModelForCausalLM.from_pretrained("runs/smoke_toy/standard_hf")` 重新加载。

### 2. 在自己的数据集上微调受支持的 HuggingFace 模型（使用 v0.2 `--preset` 预设）
> **请替换为你自己的 JSONL 路径**：项目 `.gitignore` 排除了 `data/`，请准备你自己的 `train.jsonl` / `val.jsonl`（每行需包含非空字符串字段 `{"prompt": "...", "solution": "..."}`，格式错误会在读入时立刻报行号）；首次体验无需准备数据，直接跑第 1 节 toy 冒烟即可。

```bash
# 全注意力外科手术 / 格式 / 工具调用 / 连续微调（自动选用 K=1, R=1，总耗时仅 +14.7%）：
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_surgical_run --mode ghostloop --preset surgical \
  --backbone-lr 1.5e-6 --epochs 1.0 --batch-size 16 --max-len 576

# 多步算法推理 / 能力微调（全注意力 -> K=8,R=3；Qwen3.5 -> K=8,R=3；Granite -> K=16,R=3）：
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_reasoning_run --mode ghostloop --preset reasoning \
  --backbone-lr 3e-6 --epochs 1.0 --batch-size 16 --max-len 576

# 拿不准任务类型？用 `--preset auto` 并在第 80 步看 `[ghostloop:diag]` 自动诊断提示！
# 不传 `--preset` 时保持 v0.1 向后兼容默认（K=8, R=3）。
```

训练完成后自动卸载临时脚手架，将 **100% 标准 HuggingFace BF16 权重**导出到 `.../standard_hf/`。两阶段连续微调推荐默认的每阶段 `Reset`；若需跨 3 阶段以上持久化脚手架，可加 `--init-aux-ckpt prev_stage/aux_scaffolding.pt --init-aux-mode sync_norm`。切换 `--mode pure | adapter | lora | ghostloop` 即可做严格配对消融。

### 3. Python API 最小示例（含 Step-0 恒等断言与反向梯度校验）
脚本以严格断言核验 Step-0 `max |h_ghost - h_std| == 0.0` 及单步前向/反向传播后门控与主干均获得非零有限梯度（`batch_size=1`，24 GB 显卡友好；失败返回非零退出码）：

```bash
python examples/quickstart_api.py --model Qwen/Qwen2.5-1.5B-Instruct
```

### 4. 一键复现 L3 / L4 外科手术式微调基准
- **前置要求**：训练环境安装 `python -m pip install -e ".[benchmarks]"`，独立评测环境安装 `vllm==0.32.0`（通过 `VLLM_PYTHON` 传入），具备 `bash`、`curl` 以及网络或预缓存离线资产。*（注意：**L4 在开始 Stage-A 训练之前就需要 `VLLM_PYTHON`**，因为 Stage-A 数据需调用 vLLM 生成。）*
- **时间与磁盘预算**（单卡 A100-40GB 实测，不含基座 HF 缓存）：
  - **L3 Qwen（8 份 BF16 导出）**：约 **`0.8–1.0` GPU·h**，磁盘约 **`23 GiB`**（Granite 6 份导出约 **`1.0–1.3` GPU·h**，磁盘约 **`17 GiB`**）
  - **L4 连续微调（2 份 A 起点 + 8 份 B 后模型）**：约 **`1.3–1.6` GPU·h**，磁盘约 **`29 GiB`**
  - *（评测产出 `eval_*.json` 后，各臂 `standard_hf/` 权重可安全归档或清理。）*

```bash
# 实验 2 / 4：L3 工具调用四层同心隔离（自动按模型选择 Qwen 三档 LR 或 Granite 1.5e-6/4e-6）
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l3-qwen25
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh ibm-granite/granite-4.0-h-1b runs/repro-l3-granite4

# 实验 3（端到端全自动）：在独立目录生成 A/B 数据，先评两个 A 起点，跑完 8 臂 Stage B + KL 审计并写出 l4_repro_summary.json
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l4_continual.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l4-json2rpc
```

---

## 仓库目录结构

```text
GhostLoop/
├── ghostloop/
│   ├── scaffolding.py              # GhostLoopModule、Triton 在线熵核、分块双出口 CE、Granite Mamba-2 einsum SSD
│   ├── trainer.py                  # 统一四臂训练器（pure | adapter | lora | ghostloop），导出标准 HF 权重
│   └── __init__.py
├── examples/
│   ├── quickstart_api.py           # Python API 示例 + Step-0 零误差恒等断言与反向梯度校验
│   └── toy_{train,val}.jsonl       # 16+4 条极简 RPC2 样本，用于 CLI 冒烟测试
├── scripts/
│   ├── repro_l3_toolcall.sh        # L3 四层同心工具调用复现脚本（含清单、磁盘与完整产物校验）
│   └── repro_l4_continual.sh       # 端到端 L4 零回放连续微调复现脚本（含 A 起点独立评测与自算留存汇总）
├── benchmarks/
│   ├── prepare_public_data.py      # GSM8K / SVAMP / MATH-500 / MGSM-zh 公开集准备（Parquet/TSV 回退 + 条数断言）
│   ├── eval_public_suite.py        # 公共四榜数学 prompt、答案解析与标准 HF 评测模块
│   ├── build_toolcall_rpc_v1.py    # 严格按 API 函数隔离的四层同心工具调用数据集构造器
│   ├── build_pure_format_json.py   # 零知识混杂纯格式转换数据集构造器（默认 compact_v2 + 兼容 schema_v1）
│   ├── eval_toolcall_vllm.py       # 四层同心工具调用与误触发溢出评测（vLLM）
│   ├── eval_pure_format_vllm.py    # 严格 JSON Schema 与跨语言溢出评测（vLLM）
│   ├── eval_public_vllm.py         # 3,069 题四榜公开数学评测（vLLM）
│   ├── eval_nonmath_models.py      # 4,377 题确定性 MC 非数学能力留存评测（ARC-C / MMLU / C-Eval）
│   ├── audit_mechanistic_models.py # 逐层 Frobenius 权重漂移与多路精确 KL(P_base || P_sft) 审计
│   └── ...                         # 其余消融与辅助评测脚本（Dual-420、Numina10K、Think、5 种子审计等）
├── tests/
│   └── test_scaffolding_cpu.py     # 纯 CPU 单元测试（4.56 mask 兼容、架构早停校验、零初始化与 JSONL 校验）
├── requirements/
│   └── verified.txt                # 已实测 CUDA 12.8 训练依赖精确锁版本
├── results/
│   ├── surgical_20261130/          # v0.1 实验 1–4 原始机器核验汇总 JSON（帕累托、L3、L4、Granite L3）
│   ├── published_runs/             # v0.1 Qwen2.5（8 种子）、Qwen3-1.7B 与 Granite Dual-420 原始汇总 JSON
│   └── v0.2_depth_reuse/           # v0.2 原始汇总 JSON（56 份：K×R 扫描、Qwen3.5 GDN、课题 B 与 v0.1 全量复测）
├── docs/
│   ├── V02_EXPLORATION_REPORT.md   # v0.2 完整深度探索报告（二维选型法则、v0.1 复测、生命周期与系统加速）
│   ├── TECHNICAL_REPORT.md         # v0.1 完整技术报告（全部架构、10 臂帕累托、机制审计与淘汰消融记录）
│   └── assets/                     # 实验矢量 SVG 图集（v0.1 & v0.2 完整图谱）
├── .github/workflows/ci.yml        # 最小自动化 CI（bash -n、py_compile、ruff 与 CPU pytest）
├── README.md                       # 英文主文档
├── README_ZH.md                    # 中文文档
├── pyproject.toml                  # PEP 639 打包配置（分发名 ghostloop-lm，导入名 ghostloop）
├── CITATION.cff                    # GitHub 标准引用元数据
├── NOTICE                          # Apache-2.0 版权声明与第三方样例归属
└── LICENSE                         # 官方 Apache License 2.0 原文
```

---

## 引用与协议

如果 GhostLoop 或本仓库的外科手术式微调基准对你的研究或工程有帮助，欢迎引用（亦可直接使用 [`CITATION.cff`](./CITATION.cff)）：

```bibtex
@misc{ghostloop2026,
  title  = {GhostLoop: Zero-Inference-Overhead Entropy-Triggered Tail-Loop Scaffolding for Hybrid SSM Depth Gains and Surgical Continual Fine-Tuning},
  author = {GhostLoop Contributors},
  year   = {2026},
  howpublished = {\url{https://github.com/Cyrene-philia093-496/GhostLoop}}
}
```

本项目采用 [Apache License 2.0](./LICENSE) 开源，版权声明与第三方归属见 [`NOTICE`](./NOTICE)。完整技术细节与全部负结果记录请见 [docs/TECHNICAL_REPORT.md](./docs/TECHNICAL_REPORT.md)。
