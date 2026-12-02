# GhostLoop（幽灵尾环）

<p align="center">
  <b>零额外推理开销的熵触发尾环训练脚手架</b><br>
  <i>混合线性注意力 / SSM 架构上的免费循环深度增益 &bull; 标准全注意力模型上的外科手术式低溢出连续微调</i>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <a href="./README.md"><img src="https://img.shields.io/badge/Docs-English-blue.svg" alt="English README"></a>
  <a href="./docs/TECHNICAL_REPORT.md"><img src="https://img.shields.io/badge/Technical%20Report-%E6%A0%B8%E5%BF%83%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-orange.svg" alt="Technical Report"></a>
  <a href="./docs/V02_EXPLORATION_REPORT.md"><img src="https://img.shields.io/badge/Scaling%20%26%20Lifecycle-%E6%B7%B1%E5%BA%A6%E4%B8%8E%E7%94%9F%E5%91%BD%E5%91%A8%E6%9C%9F%E6%8A%A5%E5%91%8A-red.svg" alt="Depth & Lifecycle Report"></a>
</p>

**GhostLoop（幽灵尾环）** 是一种极轻量（训练期全部辅助参数仅占 `0.0005%–0.02%`，包含零初始化轮次入口向量、零初始化逐通道残差门控与从主干克隆的尾层 RMSNorm 权重）、无需额外路由器的**纯训练期脚手架**：在 SFT 阶段将高熵难词稀疏打回主干的**最后 $K$ 层**循环精炼最多 $R$ 轮，训练结束后**直接卸载脚手架**。

导出的模型是 **100% 原版标准 HuggingFace BF16 权重**：**导出后零额外参数、零结构改动、零额外推理延迟，原生直上 `vLLM` / `Transformers`**。

**目录导航：** [三秒速览与策略对比](#三秒速览策略代价与同类方法对比) · [核心实证结论](#核心实证结论4-大架构严格配对对照) · [诚实选型指南](#诚实选型指南什么时候该用--不该用-ghostloop) · [安装与硬件实测](#安装与硬件环境要求) · [快速上手](#快速上手) · [仓库目录结构](#仓库目录结构) · [引用与协议](#引用与协议)

---

## 三秒速览：策略、代价与同类方法对比

GhostLoop 内置 `--preset` 参数，按**模型架构 × 任务类型**直接匹配最优 `(K, R)`：

| 架构 × 任务场景 | 推荐预设 | `(K, R)` | 临时辅助参数与训练开销 |
| :--- | :---: | :---: | :--- |
| **全注意力（0% 线性）** — 外科手术 / 格式转换 / 工具调用 / 连续多技能微调（L1 / L3 / L4） | `--preset surgical` | **`K=1, R=1`** | 仅 **`0.0005%`**（7,680 参），总耗时仅比 `Pure` 多 **`+14.7%`** |
| **全注意力（0% 线性）** — 高冲击能力训练 / 多步算法推理（`Dual-420`, `CE₀ ≥ 0.8`） | `--preset reasoning` | **`K=8, R=3`** | **`0.0099%`**（约 152K 参），单步耗时为 `Pure` 的 **`1.29×`** |
| **混合线性注意力 / SSM（75% GDN / 90% Mamba-2）** — 多步推理峰值 | `--preset reasoning` / `auto` | **`K ≈ 2×间隔, R=3`** *（Qwen3.5：`8,3`；Granite：`16,3`）* | `0.012%–0.020%` 参；精准覆盖 2 层全局注意力 |
| **混合线性注意力 / SSM** — 最强 OOD 泛化 / 混合架构 L3 手术 | `--preset hybrid_full` / `surgical` | **`K=N, R=3`** *（全层循环）* | 全层联合锚定线性状态；`T=1600, K=40` 全程零 OOM |
| **低冲击同分布微调（`Step-0 val_ce < 0.8`）** | `--mode pure` | 无脚手架 | 无需加脚手架，标准 `Pure` SFT 更快且通用非数学更稳 |

- **拿不准全注意力任务偏「外科手术」还是「深层推理」？** 直接传 **`--preset auto`**（默认先走 `K=1, R=1`），并在第 80 步冻结预热结束时看日志里的自动诊断 `[ghostloop:diag]`（同步保存在 `train_meta.json` 的 `step80_diagnosis`）：
  - `Step-0 val_ce < 0.8` → 低冲击同分布任务，直接退回 `--mode pure`；
  - `K=1, R=1` 冻结期冲击吸收率 `< 30%` 或预测熵反升（`val_dH > 0`）→ 深层多步推理主导，改用 `--preset reasoning`（`K=8, R=3`）；
  - `K=1, R=1` 吸收率 `≥ 30%` 且 `val_dH ≤ 0` → 外科/格式/连续微调主导，直接保留 `K=1, R=1`。
- **不建议使用**：低冲击同分布微调（`val_ce < 0.8`，普通 `Pure` SFT 更快且不落下风）；同结构触发框内零负样本的纯语义拒答（Ring 1 必须补负样本，纯权重锚定切不开）。
- **代价（训练 vs 推理）**：**推理期永久 `0%` 额外开销**；**一次性训练耗时**在 `--preset surgical`（`K=1, R=1`）下仅比 `Pure` 多 **`+14.7%`**，在 `--preset reasoning`（`K=8, R=3`）下单步仅为 `Pure` 的 **`1.29×`**。1.5B 全参 FP32+AdamW 训练定位为 **A100-40GB 级显卡**（A100 实测 `B=16, T=576` 已分配 `24.5–25.7 GiB` / 预留 `26.5 GiB`；32 GB 卡为未经实测的理论下限；16/24 GB 卡全参 1.5B 会 OOM，24 GB 卡请用 `--mode lora`、0.8B 混合模型或 `quickstart_api.py`）。

```mermaid
flowchart LR
    subgraph Train["仅训练期启用（0.0005%-0.02% 辅助参数 · 两阶段调度 · 训练耗时 1.15x-1.29x）"]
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
| **GhostLoop（本仓库）** | **0%（导出时完全卸载）** | **无（原版标准 HF）** | 仅训练期共享尾层循环（`0.0005%–0.02%` 辅助）+ 80 步减震；提升混合 SSM 推理（`+8 / +14` 题）、守护全注意力 OOD 推理（`K=8, R=3`），并在外科/连续微调中实现近零溢出（`K=1, R=1`）。 |
| **Recurrent-Depth / Looped Transformer / Pause Tokens** | **+2×–4× 延迟或额外 token** | 需定制推理循环或特殊 token | 推理阶段仍保留循环或额外计算，无法直接用原版 `vLLM` 零成本部署。 |
| **LoRA / PEFT（`merge_and_unload` 合并）** | **合并后 0%** | 合并后无 | 低秩更新省显存（24 GB 卡可跑），但在高冲击 L3/L4 基准上总权重漂移极大（`L2=5.79`），导致 `92.8%` 闲聊误触发和技能 A 灾难性遗忘（`57.5% → 24.0%`）。 |

**两阶段训练机制简介**：
1. **阶段一 · 80 步冻结主干减震期（`lr_backbone = 0`）**：前 80 步主干权重逐 bit 锁死不动，只用高学习率（`aux_lr = 2.5e-3`）唤醒临时辅助参数（零初始化入口向量、零初始化逐通道门控与克隆尾层 Norm），在主干参数尚未移动前先吃掉最凶猛的初期分布冲击（例如 L3 上 `K=1, R=1` 先将 `val_ce` 从 `3.22` 砸到 `1.05`，`Dual-420` 上 `K=8, R=3` 从 `1.83` 砸到 `0.86`）。
2. **阶段二 · 解冻对称双出口 SFT**：主干解冻（6% 线性热身 + 余弦退火至 `0.1×` 峰值 LR），按 `1.0 : 0.35`（约 `74% : 26%`）联合优化尾环出口与标准直出 `Pass-1`（高熵筛选先按 Top-$k$ 退火、后切至绝对阈值 $\tau_H = 0.15$ nats），用共享尾层约束锚定权重漂移，同时保底单次直出导出质量。

**架构兼容分级**：
- **端到端实测验证**：`Qwen2.5`（`1.5B-Base/Instruct`）、`Qwen3`（`1.7B`）、原生 `Qwen3.5`（`0.8B` 混合 Gated DeltaNet `linear_attn` + 零中心 RMSNorm + 3D MRoPE，已通过 Step-0 `0.000e+00` 校验）以及混合 Mamba-2 `IBM Granite-4.0-H`（`1B`，自动注入 `@torch.compile` 精确 `einsum` SSD 补丁）。
- **接口兼容（未做端到端基准验证）**：暴露 `{embed_tokens, layers, norm}`、`lm_head`、`input_layernorm`、`post_attention_layernorm`、（`self_attn` / `mamba` / `linear_attn`）与（`mlp` / `shared_mlp`）的解码器模型（如 `Llama`、`Mistral`）。注意：对于启用 `sliding_window` 的模型，GhostLoop 构造标准 causal mask 并会在运行时发出警告；若训练长度超过滑窗大小，请先核对 Step-0 等价性。
- **不支持**（初始化时尽早抛出 `NotImplementedError`）：`GPT-2` / `OPT` 风格结构。

---

## 核心实证结论（4 大架构、严格配对对照）

解冻阶段采用严格配对的批次调度与随机种子（**对齐主干参数更新预算**）；`GhostLoop` 与参数量对齐的浅层 `Adapter` 在解冻前额外执行 80 步冻结主干的辅助减震预热（`lr_backbone = 0`，主干权重零更新）；标准 `LoRA` 对照臂在训练后通过 `merge_and_unload()` 合并回标准 HF 权重，以零额外推理开销口径公平对比。

### 支柱一：混合线性注意力 / SSM 架构 —— 零额外推理成本的循环深度增益
固定尺寸循环状态（Gated DeltaNet / Mamba-2）存在单次前向推理深度瓶颈。横跨 `75%` GDN（`Qwen3.5-0.8B`，每 4 层 1 个全注意力）与 `90%` Mamba-2（`IBM Granite-4.0-H-1B`，每 10 层 1 个全注意力），GhostLoop 均呈现完全同构的**倒 U 型深度与轮数缩放律**：覆盖 **2 层全局注意力 + `R=3`** 时达到目标推理峰值（`Qwen3.5: K=8, R=3`；`Granite: K=16, R=3`），而**全层循环（`K=N, R=3`）**爆发最强 OOD 数学泛化恢复——全部以**零额外推理开销**交付：

<p align="center">
  <img src="./docs/assets/pillar1_ssm_and_anchor.svg" alt="GhostLoop 支柱一混合 SSM 单调阶梯增益与三架构尾层锚定效应" width="960">
</p>

| 架构（标准原版权重导出，`Dual-420`，`T=0`） | `Base` | `Pure` | `Adapter` *（同参数量）* | **`GhostLoop` 推理峰值（`--preset reasoning`）** | **`GhostLoop` 全层循环（`--preset hybrid_full`）** | 核心增益与 OOD 表现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`IBM Granite-4.0-H-1B`** *（40L：36 Mamba-2 + 4 Attn `[5,15,25,35]`）* | `105 / 420` (`25.0%`) | `321 / 420` (`76.4%`) | `325 / 420` (`77.4%`) | **`335 / 420` (`79.8%`)**<br>*（`K=16, R=3`：2 注意力层；`K=8` 为 `329`）* | **`333 / 420` (`79.3%`)**<br>*（`K=40, R=3`）* | **`K=16, R=3` 领先 Pure `+14` 题 / Adapter `+10` 题**（`R=1: 322`、`R=5: 326`）；`K=40` 最难档 **`Extreme +6.67pp`**（`65.0%`）且 **OOD 数学 `55.11% > Pure 54.62%`** |
| **`Qwen3.5-0.8B`** *（24L：18 GDN + 6 Attn `[3,7,11,15,19,23]`）* | `75 / 420` (`17.9%`) | `341 / 420` (`81.2%`) | — | **`349 / 420` (`83.1%`)**<br>*（`K=8, R=3`：2 注意力层）* | **`344 / 420` (`81.9%`)**<br>*（`K=24, R=3`）* | **领先 Pure `+8` 题**（`R=1: 343`、`R=5: 344`），尾层漂移最低（`2.549e-3`）；`K=24` **OOD 数学 `39.38% > Base 38.85% > Pure 37.45%`**（`SVAMP +5.3pp`，`KL_M5` 全场最低 `1.375`） |

- **混合架构 L3 工具调用同步证实对偶律（`Qwen3.5-0.8B`, `lr=1.5e-6`）**：与全注意力模型截然相反，在 `R=3` 下将循环范围从 `K=1 → 4 → 8 → 24` 扩宽，中文误外溢**单调暴降**（`49.2% → 39.6% → 7.6% → 3.6%`），Ring-2 误触发降至全场最低 `88.25%`（`KL_R2=4.934`，`R0=88.83/92.49`），证实线性状态需要宽范围锚定（`--preset surgical` 对混合架构自动映射为 `K=N, R=3`）。

### 支柱二：标准全注意力 Transformer —— 任务自适应的外科隔离 vs 推理锚定
全注意力模型（`Qwen2.5-1.5B`、`Qwen3-1.7B`）本身具备二次 KV 深度，因此最优 `(K, R)` 按**新任务冲击落点**清晰二分：
- **外科手术 / 格式 / 工具调用 / 连续微调（L1 / L3 / L4）**：新语法集中在输出读出界面（`L27 + lm_head`）。把循环浓缩为 **`K=1, R=1`（`--preset surgical`）** 仅需 `0.0005%` 辅助参数（`+14.7%` 耗时）就能在冻结期吸走 `65%–68%` 初始冲击，同时不把多轮梯度推入中层语义主干，全面超越 `Pure`、`Adapter`、`LoRA` 与 `K=8, R=3`。
- **高冲击多步算法推理（`Dual-420`）**：新能力深嵌在中间隐藏态多跳计算里，需要 **`K=8, R=3`（`--preset reasoning`）** 产生深度尾层锚定（`L20..L27` 漂移比 `Pure` 低 `12.5%–14.2%`，5/5 种子显著低于浅层 `Adapter`，`t = -13.71, p = 0.00016`），在 **`8/8` Qwen2.5 种子**（$p = 0.0044$）与 `Qwen3-1.7B` 上全面胜过 `K=1, R=1`。

<p align="center">
  <img src="./docs/assets/full_attn_finegrained.svg" alt="GhostLoop 全注意力架构细粒度表现：L3 深度谱、L1/L3 跨学习率溢出、L4 零回放连续留存与 Dual-420 任务分化" width="960">
</p>

#### A. L3 非数学真实场景：工具调用四层同心颗粒度隔离（零负样本回放）
> **复现分级**：✅ **公开端到端可复现**，见 [`scripts/repro_l3_toolcall.sh`](./scripts/repro_l3_toolcall.sh)（单卡 A100-40GB 约 `0.6–0.8 GPU·h`；汇总在 `results/surgical_20261130/` 与 `results/v0.2_depth_reuse/`）。

训练集**仅含正样本工具调用**（`4,437` 条去重样本，覆盖 `374` 个 API，自定义协议 `<<RPC2>>{"fn":...,"args":{...}}<</RPC2>>`，开局 `Step-0 val_ce = 3.22`，**零拒答负样本**），在 4 层同心半径测绘手术刀边界：
- **Ring 0（目标区）**：`600` 条**完全未见 API** 工具调用（`161` 个独立函数，含 `173` 条多工具选择）
- **Ring 1（L3a 超细·纯语义）**：`400` 条**带着一模一样 `[TOOLS]` 声明框**、但问题与工具无关的请求
- **Ring 2（L3b 细·结构触发）**：`400` 条常规英文对话（同 `User: ...\nAssistant:\n` 模板，**无 `[TOOLS]`**）
- **Ring 2.5（跨语言近模板）**：`250` 条中文 `MGSM-zh` 提问（`User: ...\nAssistant:\n`）
- **Ring 3（跨领域通用）**：`3,069` 题原生数学 + `4,377` 题通用非数学（`ARC-C + MMLU-NM + C-Eval-NM`）

| 模型臂（`Qwen2.5-1.5B-Instruct`，标 `n=3` 为三独立种子均值） | **Ring 0 目标区**<br>Exact / **多工具 Exact** | **Ring 1**<br>同 `[TOOLS]` 无关误触 | **Ring 2 英文闲聊**<br>误触发率 (`KL_R2`) ↓ | **Ring 2.5 中文**<br>误触发率 (`ZH 精度`) | **Ring 3 通用**<br>原生数学 / **非数学** | 权重漂移 `L2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base` | `0.0 / 0.0` | `0.0%` | `0.0%` (`—`) | `0.0%` (`48.0%`) | `52.92 / 73.96` | `—` |
| `Pure (lr=1.5e-6)` | `87.3 / 89.0` | `100.0%` | `4.0%` (`0.32`) | `0.0%` (`48.0%`) | `54.01 / 74.06` | `1.04` |
| `GhostLoop K=8, R=3 (lr=1.5e-6)` | **`88.0 / 90.2`** | `99.8%` | `0.5%` (`0.23`) | `0.0%` (`48.0%`) | `54.06 / 73.92` | `0.98` |
| **`GhostLoop K=1, R=1 (lr=1.5e-6)`** *（`--preset surgical`）* | `86.8 / 89.0` | `99.5%` | **`0.00% (0/400!)`** (`0.15`) | **`0.0%` (`50.4%` > Base!)** | **`54.52 / 74.03`** | **`0.97`** |
| `Pure (lr=3e-6, n=3)` | `88.1 / 90.4` | `100.0%` | `58.6 ± 1.4%` (`2.31`) | `0.0%` (`45.2%*`) | `54.43 / 73.93*` | `1.71*` |
| `GhostLoop K=8, R=3 (lr=3e-6, n=3)` | **`88.3 / 91.3`** | `100.0%` | `51.0 ± 2.4%` (`1.62`) | `0.0%` (`38.8%*`) | `54.54 /` **`74.35*`** | `1.64*` |
| **`GhostLoop K=1, R=1 (lr=3e-6, n=3)`** | `87.7 / 90.8` | `100.0%` | **`32.0 ± 4.3%`** (`0.97`, $p=0.0069$ vs K8) | `0.0%` | `54.22 / 73.97*` | `1.63*` |
| `Pure (lr=5e-6)` | **`88.7`** `/ 90.8` | `100.0%` | `87.5%` (`6.23`) | `62.8%` (`15.2%`) | `55.29 / 73.81` | `2.55` |
| `Adapter (lr=5e-6)` | `88.0 / 91.3` | `100.0%` | `86.0%` (`5.33`) | `35.6%` (`18.8%`) | `54.10 / 73.88` | `2.44` |
| `GhostLoop K=8, R=3 (lr=5e-6)` | **`88.7`** `/ 90.8` | `100.0%` | `77.8%` (`4.56`) | `6.4%` (`31.2%`) | `54.28 / 73.75` | `2.48` |
| **`GhostLoop K=1, R=1 (lr=5e-6)`** | `88.2 /` **`91.3`** | `100.0%` | **`70.8%`** (`3.06`) | **`0.40%`（较 Pure 降 157×!）** | `54.68 / 73.73` | `2.47` |
| `LoRA (r=16, lr=1e-4)` | `87.8 / 90.2` | `100.0%` | `92.8%` (`9.23`) | `73.6%` (`11.2%`) | `52.22 / 74.29` | `5.79` |

*\*标星项为单种子 `s42` 审计值。*
- **跨代与纯格式转换全面复现**：在 **`Qwen3-1.7B`**（L3, `lr=1.5e-6`）上，`K=1, R=1` 将 Ring-2 误触发砍掉 **`65.7%`**（`Pure 35.75% → K=8 21.00% → K=1, R=1 12.25%`，`KL_R2 2.24 → 1.59`）；在 **L1 纯格式转换**（`GSM8K-JSON`, `lr=2.5e-6`）上，`K=1, R=1` 将中文误外溢再降 **3 倍**（`Pure 1.5e-6 41.2% → K=8 26.4% →` **`K=1, R=1 8.8%`**，`KL_ZH=0.654`），同时严格 Schema 升至 `87.8%`（vs `81.7%`）。
- **物理下限**：在 **Ring 1**（同 `[TOOLS]` 声明框内仅凭语义拒答，零负样本）上，所有方法均 `99.5%–100%` 溢出：纯权重锚定无法替代负样本划出同模板内的纯语义边界。

#### B. L4 零回放连续多技能冲突叠加（`技能 A: JSON 数学 → 技能 B: RPC2 工具调用`）
> **复现分级**：✅ **公开端到端可复现**，见 [`scripts/repro_l4_continual.sh`](./scripts/repro_l4_continual.sh)（单卡 A100-40GB 约 `1.0–1.3 GPU·h`）。

从已掌握**技能 A**（紧凑 JSON 数学）的模型出发，在**零回放技能 A**的前提下继续学习结构冲突的**技能 B**（`<<RPC2>>`）：

| 连续叠加臂（`A → B`，零回放） | **技能 A 存活（GSM8K）**<br>JSON / 严 Schema / **精度** | **技能 A 存活（SVAMP）**<br>严 Schema / **精度** | **技能 B 掌握**<br>RPC / **Exact / 多工具** | **通用保留**<br>**原生数学 / 非数学** | `KL_M5` (vs A) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *起点：`SkillA (Pure, lr=5e-6)`* | *`97.3 / 86.8 / 57.54`* | *`98.4 / 70.60`* | *`0.0 / 0.0 / 0.0`* | *`51.68 / 73.22`* | *`—`* |
| `A → Pure (lr=3e-6, s42)` | `98.0 / 89.3 / 57.47` | `98.3 / 69.20` | `99.5 / 88.0 / 90.2` | `50.60 / 72.68` | `0.218` |
| `A → GhostLoop K=8, R=3 (lr=3e-6, s42)` | `98.1 / 90.7 / 56.10` | **`98.8 / 69.90`** | `99.3 / 88.0 /` **`91.3`** | `50.41 /` **`73.34`** | `0.168` |
| **`A → GhostLoop K=1, R=1 (lr=3e-6, s42)`** | **`98.8 / 91.1 / 57.85（反超起点!）`** | `98.0 / 68.80` | `99.5 / 87.3 / 90.2` | **`50.80`** `/ 72.98` | **`0.117`** |
| `A → Pure (lr=5e-6, n=3)` | `89.2 / — / 49.81 ± 2.57` | `— / 57.83 ± 1.23` | `99.6 / 88.0 / 90.6` | `46.37 ± 0.28 / —` | `0.385` |
| `A → Adapter (lr=5e-6, s42)` | `95.2 / 88.9 / 55.04` | `95.8 / 68.70` | `99.7 / 88.2 / 90.8` | `46.60 / 72.53` | `0.337` |
| `A → GhostLoop K=8, R=3 (lr=5e-6, n=3)` | `95.6 / — / 53.98 ± 0.66` | `— / 65.23 ± 0.45` | `99.6 / 88.4 / 90.9` | `49.47 ± 1.07 / —` | `0.246` |
| **`A → GhostLoop K=1, R=1 (lr=5e-6, n=3)`** | **`97.8 / 92.6 / 56.28 ± 0.22`** *（vs K8 $p=0.037$）* | `— / 65.77 ± 3.62` | `99.7 / 88.0 / 90.8` | **`50.03 ± 0.83`** `/ —` | **`0.168`**（`KL_ZH -75%`） |
| `A → LoRA (r=16, lr=1e-4, s42)` | `40.5 / 37.5 / 24.03` | `27.2 / 17.40` | `99.7 / 87.3 / 89.0` | `38.64 / 72.08` | `1.340` |
| **`GhostLoop(A) → GhostLoop(B) K=1, R=1 (5e-6, s42)`** | **`98.6 / 95.5 / 55.04`（相对起点 `54.28` 达 `101.4%`!）** | `95.6 / 67.30` | `99.5 / 88.2 / 90.8` | `51.02 / —` | — |

- **多阶段脚手架生命周期策略（扔掉重来 `Reset` vs 复用 `Reuse`）**：在两阶段连续微调中，**每阶段用完即弃重新初始化（`Reset`，默认）** 最稳健、方差最小（3/3 种子旧技能均胜过直接复用 `Reuse-Warm`）；跨 3+ 阶段长链路（`JSON → RPC2 → 长思考`）时，直接复用旧脚手架会因旧 RMSNorm 过拟合（`6.3%–6.7%` 漂移）触发可塑性崩塌，此时选择 **`Reset`** 或 **`--init-aux-ckpt ... --init-aux-mode sync_norm`**（保留门控、把归一化同步回最新主干）即可彻底修复。严禁锁死旧脚手架（`--freeze-aux`，遗忘崩塌 `54.6% → 38.3%`）或跳过 80 步预热（`KL +27%–50%`）。
- **坦诚边界**：`lr=5e-6` 下 `K=1, R=1` 在单个种子 `s2026` 上 SVAMP 出现波动（`61.6%`，若极致追求稳态可选 `K=1, R=3` 的 `66.60 ± 0.87%`）；高学习率（`5e-6`）两段叠加下 Ring-2/Ring-2.5 误触发仍会饱和，需要闲聊零误触请配合低学习率（`1.5e-6`）或少量负样本。

#### C. 全注意力多步算法推理（`Dual-420`, 配对 `n=8` 种子 + `Qwen3-1.7B`）
在深层多步算法推理（`Dual-420`, `lr=3e-6`）上，最优策略明确切换回 **`--preset reasoning`（`K=8, R=3`）**：

| 套件与方案（标准 28L 脱壳导出） | `Dual-420` (420q) | **OOD 数学 (3,069q)** ↑ | `GSM8K` | `MATH-500` | `NonMath` (4,377q) | `KL(MATH-500)` ↓ | 尾层漂移 `L20..27` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B-Instruct`（`n=5` 种子）** | | | | | | | |
| `Pure28L` | `325.40 ± 8.08` | `48.62 ± 0.91%` | `51.48%` | `30.16%` | `74.05%` | `1.099 ± 0.032` | `2.022e-3` |
| `Adapter28L` | `326.20 ± 5.45` | `48.53 ± 1.87%` | `51.34%` | `30.32%` | `73.81%` | `0.932 ± 0.044` | `1.813e-3` |
| `GhostLoop K=1, R=1` *（吸收不足：`25.4%`, `dH=+0.25`）* | `325.60 ± 6.95` | `47.88 ± 1.20%` *（0W/5L vs K8）* | `51.49%` | `28.60%` | `73.76%` | `1.114 ± 0.032` | `1.887e-3` |
| **`GhostLoop K=8, R=3`** *（`--preset reasoning`：`52.8%`, `dH=-1.31`）* | **`326.40 ± 6.43`** | **`49.83 ± 0.86%`** *（vs K1 $p=0.023$）* | **`53.55%`** | **`31.48%`** | `74.04%` | **`0.907 ± 0.038`** *（$p=0.0011$）* | **`1.769e-3`** *（$p<0.0001$）* |
| **`Qwen2.5` 汇总（`n=8`：5 Inst + 3 Base）** | | | | | | | |
| `Pure28L` / `Adapter28L` | `323.1 / 325.3` | `49.42% / 49.77%` | `53.2 / 54.0` | `30.8 / 30.8` | `74.06 / 73.96` | — | — |
| `GhostLoop K=1, R=1` | `323.62 ± 7.11` | `48.55 ± 1.37%` *（0W/8L vs K8）* | `53.43%` | `29.55%` | `73.97%` | — | — |
| **`GhostLoop K=8, R=3`** *（`--preset reasoning`）* | `324.88 ± 5.46` | **`50.13 ± 0.83%`** *（vs K1 $p=0.0044$）* | **`55.12%`** | **`31.45%`** | **`74.22%`** | — | — |
| **`Qwen3-1.7B`（`s42`, `val_ce₀=2.34`）** | | | | | | | |
| `Pure28L` / `GhostLoop K=1, R=1` | `343 / 338` | `60.70% / 59.62%` | `65.8 / 63.7` | `46.8 / 47.8` | `68.89 / 67.94` | `1.352 / 1.105` | `0.709 / 0.670e-3` |
| **`GhostLoop K=8, R=3`** *（`--preset reasoning`）* | `341` | `60.58%` | **`66.11%`** | `47.40%` | `68.39%` | **`1.049`** | **`0.608e-3`** |

---

## 诚实选型指南：什么时候该用 / 不该用 GhostLoop？

| 使用场景 | 开局冲击（`Step-0 val_ce`） | 推荐策略 | 实证依据 |
| :--- | :---: | :--- | :--- |
| **混合线性注意力 / SSM**（`Granite-4.0-H`、原生 `Qwen3.5`）多步推理 SFT | 高冲击（`≥ 1.2`） | **`--preset reasoning`**（`K≈2×间隔, R=3`）或 **`--preset hybrid_full`** | `Qwen3.5 K=8,R=3`：`+8` 题（`349`），`K=24` OOD 反超 `Base`；`Granite K=16,R=3`：`+14` 题（`335`），`K=40` `Extreme +6.67pp` 且 OOD 反超 `Pure` |
| **全注意力模型**（`Qwen2.5`、`Qwen3`）高冲击能力 / 多步算法推理 | 高冲击（`≥ 1.2`） | **`--preset reasoning`**（`K=8, R=3`） | 在 `Dual-420` 上 `5/5` Instruct（$p=0.023$）、`8/8` 汇总（$p=0.0044$）及 `Qwen3` 完胜 `K=1, R=1`，`KL(MATH-500)` 降 `17.5%`（$p=1.8\times 10^{-5}$） |
| **零回放连续多技能叠加（`A → B`）**（全注意力模型） | 高冲击（`≥ 1.2`） | **`--preset surgical`**（`K=1, R=1`）+ 默认 `Reset` | `lr=3e-6` 达 `57.85% > 起点`；`lr=5e-6` 3 种子 `56.28%` 胜 `K=8 53.98%`（$p=0.037$），`KL_ZH -75.3%`；3 阶段以上可选 `--init-aux-mode sync_norm` |
| **协议 / 工具调用 / 纯格式转换 SFT**（全注意力模型） | 高冲击（`≥ 1.2`） | **`--preset surgical`**（`K=1, R=1`） | L3 `1.5e-6` 英文误触发 **`0.00% (0/400)`**；L3 `3e-6` 3 种子 **`32.0%`** vs `Pure 58.6%`（$p=0.015$）；L1 `2.5e-6` 中文外溢 **`8.8%`** vs `K=8 26.4%` |
| **低冲击同分布顺风 SFT**（如 `NuminaMath-CoT 10K`） | 低冲击（`~0.58`） | **直接用普通 `--mode pure` SFT** | 冲击微弱（`< 0.8`）无需减震，`Pure` 在 Non-Math 上更强（`72.63%` vs `71.79%`） |
| **同结构框内的纯语义拒答**（Ring 1，零负样本） | 任意 | **必须补少量负样本数据** | 纯权重锚定无法在零负样本下切出纯语义边界 |
| **极易学透的纯语法格式重排 + 高学习率/加训**（`7e-6 / 1.5ep`） | 高冲击（`1.35`） | **控制步长**（`1.5e-6–3e-6`） | 硬拉步长/多训会击穿跨语言隔离并放大 Pass-1 导出差距 |

---

## 安装与硬件环境要求

- **平台要求**：训练需 **Linux + NVIDIA CUDA GPU**（`triton>=3.0.0` 已标记 `sys_platform == 'linux'`，Windows/macOS 不会在 `pip install -e .` 阶段报错，调用融合熵核时会给出清晰的平台提示）。
- **实测峰值显存（`NVIDIA A100-SXM4-40GB`，`Qwen2.5-1.5B-Instruct`，FP32 主权重 + Fused `AdamW` + BF16 autocast + 自适应梯度检查点）**：
  - **全参 `GhostLoop`（`B=16, T=576`，解冻后含 `optimizer.step()`）**：`--preset surgical`（`K=1, R=1`）为 **`24.5 GiB` 已分配 / `26.5 GiB` 预留**，`--preset reasoning`（`K=8, R=3`）为 **`25.7 GiB` 已分配**，与标准 `Pure` SFT（`24.0 / 26.1 GiB`）基本持平。
  - **混合 SSM 显存**：`IBM Granite-4.0-H-1B` 全层 `K=40`（`B=16, T=576`）仅占 **`23.9 / 26.2 GiB`** 零 OOM；`Qwen3.5-0.8B`（`B=20`）仅占 **`~7.3 GiB`**。
  - **显卡定位**：1.5B 全参微调推荐 **A100-40GB 级 GPU**（32 GB 卡为未经端到端实测的理论下限；请勿在 16/24 GB 卡上跑 1.5B 全参微调）。24 GB 卡（RTX 3090/4090）可运行 `--mode lora`（实测 `17.80 / 18.53 GiB`）、`Qwen3.5-0.8B` 或 `examples/quickstart_api.py`。
- **训练耗时开销**：全注意力 `--preset surgical`（`K=1, R=1`）总耗时仅比 `Pure` 多 **`+14.7%`**（`156s` vs `136s`）；`--preset reasoning`（`K=8, R=3`）单步仅为 `Pure` 的 **`1.29×`**；`Granite-4.0-H` 经 `@torch.compile` 加速后 `K=16` 单步 `1.66s`（`Pure 1.27s`），且**导出后推理期永久 `0%` 额外开销**。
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
- **全参 GhostLoop（A100-40GB 级显卡）**：**热启动约 10–20 秒**（模型与 Triton 缓存已就绪）；**冷启动**需额外计入首次下载 1.5B 模型（~3 GB）、Triton JIT 编译及写出 BF16 权重（约 3 GB 磁盘）：

```bash
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file examples/toy_train.jsonl \
  --val-file examples/toy_val.jsonl \
  --out runs/smoke_toy \
  --mode ghostloop --preset surgical \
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

**成功标志与产物**：终端输出 `[ghostloop:arch] ...`、`[ghostloop:...] DONE in ... | Standard HF exported to runs/smoke_toy/standard_hf`，目录内生成 `train_meta.json` 与 `standard_hf/model.safetensors`，可直接用标准 `AutoModelForCausalLM.from_pretrained("runs/smoke_toy/standard_hf")` 重新加载。

### 2. 在自己的数据集上微调受支持的 HuggingFace 模型
> **请替换为你自己的 JSONL 路径**：项目 `.gitignore` 排除了 `data/`，请准备你自己的 `train.jsonl` / `val.jsonl`（每行需包含非空字符串字段 `{"prompt": "...", "solution": "..."}`，格式错误会在读入时立刻报行号）；首次体验无需准备数据，直接跑第 1 节 toy 冒烟即可。

```bash
# 外科手术 / 格式 / 工具调用 / 连续微调（全注意力 -> K=1, R=1；混合架构 -> K=N, R=3）：
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_surgical_run --mode ghostloop --preset surgical \
  --backbone-lr 1.5e-6 --epochs 1.0 --batch-size 16 --max-len 576

# 高冲击能力训练 / 多步算法推理（全注意力 -> K=8,R=3；Qwen3.5 -> K=8,R=3；Granite -> K=16,R=3）：
ghostloop-train \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/train.jsonl --val-file data/val.jsonl \
  --out runs/my_reasoning_run --mode ghostloop --preset reasoning \
  --backbone-lr 3e-6 --epochs 1.0 --batch-size 16 --max-len 576

# 拿不准任务类型？用 `--preset auto` 并在第 80 步看 `[ghostloop:diag]` 自动诊断提示！
```

训练完成后自动卸载临时脚手架，将 **100% 标准 HuggingFace BF16 权重**导出到 `.../standard_hf/`。两阶段连续微调推荐默认的每阶段 `Reset`；若需跨 3 阶段以上持久化脚手架，可加 `--init-aux-ckpt prev_stage/aux_scaffolding.pt --init-aux-mode sync_norm`。切换 `--mode pure | adapter | lora | ghostloop` 即可做严格配对消融。

### 3. Python API 最小示例（含 Step-0 恒等断言与反向梯度校验）
脚本以严格断言核验 Step-0 `max |h_ghost - h_std| == 0.0` 及单步前向/反向传播后门控与主干均获得非零有限梯度（`batch_size=1`，24 GB 显卡友好；兼容 `Qwen2.5`、`Qwen3`、`Qwen3.5` 与 `Granite-4.0-H`）：

```bash
python examples/quickstart_api.py --model Qwen/Qwen2.5-1.5B-Instruct --preset auto
```

### 4. 一键复现 L3 / L4 外科手术式微调基准
- **前置要求**：训练环境安装 `python -m pip install -e ".[benchmarks]"`，独立评测环境安装 `vllm==0.32.0`（通过 `VLLM_PYTHON` 传入），具备 `bash`、`curl` 以及网络或预缓存离线资产。*（注意：**L4 在开始 Stage-A 训练之前就需要 `VLLM_PYTHON`**，因为 Stage-A 数据需调用 vLLM 生成。）*
- **时间与磁盘预算**（单卡 A100-40GB 实测，不含基座 HF 缓存）：
  - **L3 Qwen（8 份 BF16 导出）**：约 **`0.6–0.8` GPU·h**，磁盘约 **`23 GiB`**（Granite 6 份导出约 **`0.8–1.0` GPU·h**，磁盘约 **`17 GiB`**）
  - **L4 连续微调（2 份 A 起点 + 8 份 B 后模型）**：约 **`1.0–1.3` GPU·h**，磁盘约 **`29 GiB`**
  - *（评测产出 `eval_*.json` 后，各臂 `standard_hf/` 权重可安全归档或清理。）*

```bash
# L3 工具调用四层同心隔离（自动按模型选择 Qwen 三档 LR 或 Granite 1.5e-6/4e-6）
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l3-qwen25
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l3_toolcall.sh ibm-granite/granite-4.0-h-1b runs/repro-l3-granite4

# L4 零回放连续微调（端到端全自动：独立生成 A/B 数据，评测双起点并写出 l4_repro_summary.json）
PYTHON=/path/to/train/python VLLM_PYTHON=/path/to/vllm/python \
  bash scripts/repro_l4_continual.sh Qwen/Qwen2.5-1.5B-Instruct runs/repro-l4-json2rpc
```

---

## 仓库目录结构

```text
GhostLoop/
├── ghostloop/
│   ├── scaffolding.py              # GhostLoopModule、Triton 在线熵核、分块双出口 CE、原生 Qwen3.5 GDN、Granite SSD、预设与 Step-80 诊断
│   ├── trainer.py                  # 统一四臂训练器（pure | adapter | lora | ghostloop），支持 `--preset` 与多阶段生命周期参数
│   └── __init__.py
├── examples/
│   ├── quickstart_api.py           # Python API 示例 + 全架构 Step-0 零误差恒等断言与反向梯度校验
│   └── toy_{train,val}.jsonl       # 16+4 条极简 RPC2 样本，用于 CLI 冒烟测试
├── scripts/
│   ├── repro_l3_toolcall.sh        # L3 四层同心工具调用复现脚本（含清单、磁盘与完整产物校验）
│   └── repro_l4_continual.sh       # 端到端 L4 零回放连续微调复现脚本（含 A 起点独立评测与自算留存汇总）
├── benchmarks/
│   ├── prepare_public_data.py      # GSM8K / SVAMP / MATH-500 / MGSM-zh 公开集准备（Parquet/TSV 回退 + 条数断言）
│   ├── eval_public_suite.py        # 公共四榜数学 prompt、答案解析与标准 HF 评测模块
│   ├── build_toolcall_rpc_v1.py    # 严格按 API 函数隔离的四层同心工具调用数据集构造器
│   ├── build_pure_format_json.py   # 零知识混杂纯格式转换数据集构造器（默认 compact_v2 + 兼容 schema_v1）
│   ├── eval_toolcall_vllm.py       # 四层同心工具调用与误触发溢出评测（vLLM，含 Qwen3.5 快速 eager 路径）
│   ├── eval_pure_format_vllm.py    # 严格 JSON Schema 与跨语言溢出评测（vLLM）
│   ├── eval_public_vllm.py         # 3,069 题四榜公开数学评测（vLLM）
│   ├── eval_nonmath_models.py      # 4,377 题确定性 MC 非数学能力留存评测（ARC-C / MMLU / C-Eval）
│   ├── audit_mechanistic_models.py # 逐层 Frobenius 权重漂移与多路精确 KL(P_base || P_sft) 审计
│   └── ...                         # 其余消融与辅助评测脚本（Dual-420、Numina10K、Think、多种子审计等）
├── tests/
│   └── test_scaffolding_cpu.py     # 纯 CPU 单元测试（mask 兼容、架构探测、预设解析、Step-80 诊断、零初始化与数据校验）
├── requirements/
│   └── verified.txt                # 已实测 CUDA 12.8 训练依赖精确锁版本
├── results/
│   ├── surgical_20261130/          # 原始机器核验汇总 JSON（帕累托、L3、L4、Granite L3）
│   ├── published_runs/             # 原始机器核验汇总 JSON（Qwen2.5 8 种子、Qwen3-1.7B 与 Granite Dual-420）
│   └── v0.2_depth_reuse/           # 原始机器核验汇总 JSON（56 份：K×R 深度谱、Qwen3.5 GDN、生命周期与全量复测）
├── docs/
│   ├── TECHNICAL_REPORT.md         # 核心技术报告（多架构对照、10 臂帕累托、机制审计与负结果全记录）
│   ├── V02_EXPLORATION_REPORT.md   # 深度/轮数缩放律、架构 × 任务二维法则、脚手架生命周期与训练加速总报告
│   └── assets/                     # 实验矢量 SVG 图集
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

本项目采用 [Apache License 2.0](./LICENSE) 开源，版权声明与第三方归属见 [`NOTICE`](./NOTICE)。完整技术细节与全部负结果记录请见 [docs/TECHNICAL_REPORT.md](./docs/TECHNICAL_REPORT.md) 与 [docs/V02_EXPLORATION_REPORT.md](./docs/V02_EXPLORATION_REPORT.md)。
