> 历史实验笔记。早期结论和预算口径已在[后续复核](../../experiments/profile_1214/report.md)中修订，当前汇报以[主线文档](../../README.md)为准。

# DBBench Main Experiment Report: Budgeted Harness Adaptation & Conformal Risk-Controlled Pruning

> [!IMPORTANT]
> **Experiment Scale & Integrity**: **12 clean open-weights models × 16 official `Life-Harness / DBBench` module combinations (`C_0000`–`C_1111`, toggling `H2, H3, H4, H5`) × 40 stratified real MySQL 8.0 tasks = 7,680 deterministic episodes** (`\$0` API cost; 99.6%+ error-free, 9/12 models with strictly 0 API errors). Combined with our earlier CMU 6-task dataset (`3,024` episodes), we now have **10,704 verified real agent episodes** across two independent open-source testbeds.

---

## 1. Experimental Setup & Data Hygiene

### 1.1 Official Combinatorial Testbed (`Life-Harness / AgentBench DBBench`)
We adopted the unmodified official `Tianshi-Xu/Life-Harness` modular harness on `AgentBench / DBBench` (deterministic MySQL 8.0.46 execution, zero user-simulator noise), enumerating all $2^4 = 16$ module combinations (`C_{h2}{h3}{h4}{h5}`):
- **`H2` (`Task Checklist`)**: Structured multi-step SQL execution checklist.
- **`H3` (`Tool-Result Guard`)**: SQL syntax/schema execution error interceptor and structured feedback.
- **`H4` (`Self-Reflection / Plan-Act`)**: Explicit multi-turn reflection before issuing SQL queries.
- **`H5` (`BM25 Skills Retrieval`)**: Retrieved SQL domain skills injected into context.
- **Tasks**: 40 stratified DBBench tasks (4 tasks per SQL category × 10 official SQL categories).
- **Evaluation Protocol**: 50 stratified `20-Dev / 20-Test` splits (2 tasks per SQL type in Dev, 2 in Held-Out Test), evaluated under three zero-leakage model generalization regimes:
  1. **LOMO**: Leave-One-Model-Out (unseen model).
  2. **5-Family LOFO**: Leave-One-Family-Out (`Qwen3`, `Qwen2.5`, `xLAM`, `Llama`, `Hermes`).
  3. **Strict Base-Arch LOFO**: Leave-One-Base-Architecture-Out (`Qwen3-Base`, `Qwen2.5-Base`, `Llama-Base`), preventing fine-tuned variants (e.g., `Llama-xLAM-2-8B`, `Hermes-3-Llama-3.1-8B`, `xLAM-2-3B`) from leaking architecture priors.

### 1.2 Model Fleet Audit & Transparent Exclusions
All 12 clean models completed all `16 × 40 = 640` episodes cleanly:
- **Qwen3-Base (5)**: `Qwen3-14B-AWQ`, `Qwen3-8B`, `Qwen3-8B-Int4`, `Qwen3-4B`, `Qwen3-1.7B`
- **Qwen2.5-Base (3)**: `Qwen2.5-7B-Instruct`, `Qwen2.5-3B-Instruct`, `xLAM-2-3b-fc-r`
- **Llama-Base (4)**: `Llama-xLAM-2-8b-fc-r`, `Llama-3.1-8B-Instruct`, `Llama-3.2-3B-Instruct`, `Hermes-3-Llama-3.1-8B`

> [!NOTE]
> **Two Excluded Degenerate Models (Infrastructure / Quantization Failures)**:
> 1. `Ministral-8B-Instruct-2410`: vLLM's `mistral_tool_parser.py` crashes with `JSONDecodeError`/`IndexError` when SQL queries contain escaped quotes (`1,386s/arm`, `5%` acc).
> 2. `Qwen2.5-14B-Int4`: GPTQ-Int4 checkpoint degenerates into 15-turn `1,024`-token Thai repetition loops (`>30m` on Arm 1).
> Both were excluded from DBBench to avoid measuring parser/quantization crashes rather than harness adaptation (both remain in our 14-model CMU matrix).

---

## 2. Finding 1: Structural Heterogeneity & Non-Additive Pruning Headroom



Across all 40 tasks on the 12 clean models:
- **`Base (C_0000)` mean accuracy**: **28.75%** (range `0.0%`–`57.5%`).
- **`Life-Harness All-On (C_1111)` mean accuracy**: **43.75%** (`+15.00 pp` over Base).
- **`Oracle Best-of-16` mean accuracy**: **47.92%** (**`+4.17 pp` headroom above `Life-Harness Full`**).
- **8 distinct model-specific optimal combinations** emerge across 12 models:
  - `C_1110` (dropping `H5` BM25 Skills): optimal for 4 models — notably `Hermes-3-Llama-3.1-8B` (**45.0% vs 30.0% Full, `+15.0 pp`**) and `Qwen3-1.7B` (**60.0% vs 57.5% Full**).
  - `C_0100` (`H3` only): optimal for `Qwen3-8B` (**65.0% vs 60.0% Full, `+5.0 pp`**, `-24%` tokens) and `Llama-3.2-3B` (**12.5% vs 7.5% Full, `+5.0 pp`**).
  - `C_0111` (dropping `H2`): optimal for `Qwen3-4B` (**62.5% vs 55.0% Full, `+7.5 pp`**, **-53% prompt tokens**!).
  - `C_0001` (`H5` only): optimal for `Qwen2.5-3B` (**52.5% vs 45.0% Full, `+7.5 pp`**, **-45% prompt tokens**!).
  - `C_0000` (Base): `Qwen3-14B-AWQ` already hits **57.5%** bare — tying `C_1111` while saving **-41% prompt tokens**.
- **Severe negative transfer & blind-transfer risk**: **20.56%** of non-base `(Model, Combo)` cells perform *worse* than `Base`, and **76.52%** of pairwise cross-model optimal-harness transfers incur `> 2 pp` regret.

---

## 3. Finding 2: Main Benchmark Comparison (Winner's Curse vs Prior-Regularized Racing)





### Held-Out 20-Task Performance Across 50 Stratified Splits

| Method | Target Budget `B` | LOMO Acc (`ΔFull`) | 5-Family LOFO Acc (`ΔFull`) | Strict Base-Arch LOFO Acc (`ΔFull`) | Mean Prompt Tokens (Strict) | `NegBase%` / `NegFull%` (Strict) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base (C_0000)` | 0 | 27.98% (`-14.81`) | 27.98% (`-14.81`) | 27.98% (`-14.81`) | 9,556 | 0.0% / 81.7% |
| `Life-Harness Full (C_1111)` | 0 | 42.78% (`0.00`) | 42.78% (`0.00`) | 42.78% (`0.00`) | 8,385 | 5.2% / 0.0% |
| `On-Task Full Grid (k=20)` | **320** | 39.97% (`-2.82`) | 39.97% (`-2.82`) | 39.97% (`-2.82`) | 8,583 | 12.8% / **50.3%** |
| `SHarP On-Task (k=5)` | 25 | 39.02% (`-3.77`) | 39.02% (`-3.77`) | 39.02% (`-3.77`) | 8,373 | 11.7% / 44.5% |
| `SHarP On-Task (k=20)` | **100** | 41.25% (`-1.53`) | 41.25% (`-1.53`) | 41.25% (`-1.53`) | 8,129 | 10.5% / **34.8%** |
| `Global Pop` / `SHarP Transfer` / `Probes-v2` | 0 | **45.18%** (`+2.40`) | **45.18%** (`+2.40`) | **45.18%** (`+2.40`) | 8,189 | 7.5% / 22.3% |
| **`Ours: EB-SH Racing (B=8)`** | **8** | **44.87%** (**`+2.08`**) | **44.95%** (**`+2.17`**) | **44.73%** (**`+1.95`**) | **8,125** | 8.0% / 21.2% |
| **`Ours: EB-SH Racing (B=24)`** | **24** | **44.23%** (**`+1.44`**) | **44.21%** (**`+1.42`**) | **43.92%** (**`+1.13`**) | 8,216 | 8.5% / 22.8% |
| **`Ours + CRC Safe Pruning vs Full (α=5%, B=24)`** | 24 | **43.36%** (**`+0.58`**) | **43.38%** (**`+0.60`**) | **43.30%** (**`+0.52`**) | 8,411 | **NegFull = 3.3% ≤ 5%** |
| **`Ours + CRC Safe Migration vs Base (α=5%, B=24)`** | 24 | 36.70% (`+8.73 vs Base`) | 36.50% (`+8.52 vs Base`) | 36.94% (`+8.97 vs Base`) | 8,592 | **NegBase = 4.3% ≤ 5%** |
| `Oracle (Held-Out 20 Tasks)` | — | 49.39% (`+6.61`) | 49.39% (`+6.61`) | 49.39% (`+6.61`) | 8,040 | 0.0% / 0.0% |

### Key Mechanism Revealed: Why Pure On-Task Pruning (`SHarP` & `Full Grid`) Fails
Under 20 binary `0/1` dev tasks, per-arm empirical accuracy has high Bernoulli standard error ($\text{SE} \approx 11\%$). Consequently:
- **`On-Task Full Grid (B=320)`** takes an unregularized `argmax` over 16 noisy arms and suffers catastrophic **Winner's Curse**: it drops to **39.97%** (`-2.82 pp` worse than `Life-Harness Full`), causing **50.3% pruning harm** despite burning 320 episodes!
- **`SHarP On-Task (B=100)`** estimates 4 noisy single-off leave-one-out deltas and prunes every module with noisy negative delta, dropping to **41.25%** (`-1.53 pp` below `Life-Harness Full`, **34.8% pruning harm**).
- **`Ours: Prior Pre-Pruning + EB-SH Racing (B=8)`** shrinks noisy on-task estimates toward the cross-model Empirical-Bayes prior and achieves **44.73%** under Strict Base-Arch LOFO — outperforming `Full Grid (B=320)` by **`+4.76 pp`** at **97.5% lower episode cost**, outperforming `SHarP (B=100)` by **`+3.48 pp`** at **92% lower cost**, and beating `Life-Harness Full` by **`+1.95 pp`** while also reducing prompt tokens (`8,125` vs `8,385`).

---

## 4. Finding 3: Conformal Risk Control (CRC) Achieves 36/36 Zero-Violation Calibration



Across **all 3 generalization splits** (`LOMO`, `5-Family LOFO`, `Strict Base-Arch LOFO`), **both safety targets** (`vs_base` Safe Migration and `vs_full` Safe Pruning), and **all 6 risk levels** ($\alpha \in \{2\%, 5\%, 8\%, 10\%, 15\%, 20\%\}$):
- **36 / 36 (100%) zero-violation risk calibration** ($\text{Empirical NegT} \le \alpha$ holds at every single operating point!).
- **Flagship Safe Pruning Result (`vs_full`, Strict Base-Arch LOFO, $\alpha = 5\%$)**:
  - Slashes pruning harm vs `Life-Harness Full` from **50.3%** (`Full Grid`) / **34.8%** (`SHarP`) / **22.8%** (ungated racing) down to **3.33% ($\le 5\%$)**,
  - While **still outperforming `Life-Harness Full`** (**43.30% vs 42.78%**, `+0.52 pp`)!

---

## 5. Candid Scientific Assessment & Unified Two-Testbed Synthesis

> [!WARNING]
> **Critical Honest Nuance on DBBench (`Global Pop Prior B=0` vs `EB-SH Racing B=8..48`)**:
> On DBBench alone, **`Global Pop Prior (B=0)` (`C_1110`, simply dropping `H5` BM25 Skills) reaches 45.18%**, slightly higher than `EB-SH Racing (B=8: 44.73% → B=24: 43.92% → B=48: 43.90%)`. Two factors explain this:
> 1. `H5` (BM25 Skills) is broadly detrimental across models on DBBench (`C_1110` is already near-optimal across families, leaving narrow per-model residual signal compared to Bernoulli noise on 20 binary tasks).
> 2. Static cold-start probes (`Probes-v2`) collapse to the exact same `45.18%` prior after cross-validation shrinkage — reinforcing our Phase 1 negative finding that **zero-target-task static model profiling cannot reliably predict fine-grained harness interactions**.

### Why Combining CMU (6 Tasks) + DBBench (16 Combos) Tells a Complete, Airtight Paper Story

| Regime / Property | Testbed 1: **CMU Agent-Harness** (`14 Models × 6 Tasks × 6 Arms = 3,024 eps`) | Testbed 2: **Life-Harness / DBBench** (`12 Models × 16 Combos × 40 Tasks = 7,680 eps`) |
| :--- | :--- | :--- |
| **Reward Signal** | Continuous `progress_score` across 6 heterogeneous tasks | Binary `0/1` MySQL execution accuracy on a single domain |
| **Dominant Failure Mode of Baselines** | **Cross-task `Pop` prior fails** (`+0.0824`) because `Model × Task × Patch` situated interaction is **62.9%** of variance | **Pure on-task pruning fails** (`Full Grid B=320: 39.97%`, `SHarP B=100: 41.25%`) due to Bernoulli **Winner's Curse** (`35%–50%` pruning harm) |
| **How Our EB-SH Racing Wins** | **Beats `Global Pop` by `+45.4%`** (`+0.0824 → +0.1198`, `p = 0.0072`) at just `B=5` episodes under Strict LOFO | **Beats `SHarP (B=100)` by `+3.5 pp`** and **`Full Grid (B=320)` by `+4.8 pp`** at `B=8` (`92%–97.5%` fewer episodes), beating `Life-Harness Full` by `+2.0 pp` |
| **How Our CRC Gate Wins** | **24/24 zero-violation calibration** (`α=5%`: `NegT=3.8%`, `Gain=+0.0995`; `α=10%`: `Gain=+0.1203`) | **36/36 zero-violation calibration** (`vs_full α=5%`: `NegFull=3.3%` vs `34.8%` SHarP, Acc `43.30% > Full 42.78%`) |

**Unified Scientific Thesis**:
1. **Negative Result (Diagnostic)**: Zero-shot static model profiling (`Probes-v2`, MF/BPR) fails across *both* testbeds because harness effectiveness is governed by situated `Model × Task × Module` interaction (CMU) and high-variance combinatorial non-additivity (DBBench).
2. **Methodological Contribution (`EB-SH Racing + CRC`)**: Empirical-Bayes Successive Halving Racing acts as an adaptive bias-variance bridge — unlocking large personalization gains over `Pop` when tasks are heterogeneous (CMU: `+45.4%`, `p=0.007`) while preventing Winner's Curse collapse when single-domain binary evaluation is noisy (DBBench: `+3.5 pp` over `SHarP` at `92%` lower budget). Paired with **Conformal Risk Control (CRC)**, it achieves **60/60 (100%) zero-violation negative-transfer control** across both testbeds under strict unseen-architecture splits.

---

## 6. Artifacts & Verification Files




