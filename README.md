# LLM_DFT: 人-AI 协同决策仿真项目

本项目实现完整可运行流程：
- 幸福度 CSV 读取与预处理
- 5维属性映射（health/social/achievement/emotion/resource）
- DFT + AI 扩展动态迭代
- 全量日志记录（宽表 + 长表 + LLM审计）
- 结果保存、约束校验、可视化查看

---

## 1. 项目结构

```text
F:\AIWork\LLM_DFT
├─ main.py                      # 只负责跑仿真并产出结果
├─ vis_main.py                  # 只负责可视化查看
├─ README.md
├─ requirements.txt
├─ .env.sample
├─ data_source/
│  └─ Wellbeing_and_lifestyle_data_Kaggle_sorted.csv
├─ dft_ai_sim/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data_processing.py
│  ├─ mapping.py
│  ├─ ai_module.py
│  ├─ dynamics.py
│  ├─ simulation.py
│  ├─ io_utils.py
│  ├─ visualization_viewer.py
│  └─ prompts/
│     ├─ attribute_salience_prompt.md
│     ├─ option_scores_prompt.md
│     └─ confidence_prompt.md
└─ outputs/                     # 自动生成
```

---

## 2. 输出目录规则

运行 `main.py` 时：
- 输出根目录固定为 `outputs/`
- 每次运行自动创建新子目录：`output1`、`output2`、`output3` ...

每个 `outputN` 内关键文件：

```text
outputN/
├─ config_used.json
├─ final_results/final_results.csv
├─ trajectory_logs/trajectory_logs.csv
├─ trajectory_logs/trajectory_logs_long.csv
├─ ai_logs/ai_logs.csv
├─ ai_logs/llm_audit_logs.csv
├─ validation/step_validation.csv
├─ validation/validation_summary.csv
├─ analysis/ablation_summary.csv
└─ visualization_data/*.csv
```

---

## 3. 依赖环境（uv）

建议 Python 3.10+。

```bash
uv venv .venv
```

Windows 下若遇到 uv 默认缓存目录权限问题：

```bash
$env:UV_CACHE_DIR="$PWD\.uv_cache"
```

安装依赖：

```bash
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

说明：
- 文件夹选择器使用 `tkinter`（Python 标准库）
- `.env.sample` 复制为 `.env` 后填写真实密钥

---

## 4. 启动方式（可直接复制命令）

### 4.1 先说结论

- 不填任何 `.env` key：可以跑（默认 `rule` 模式）。
- 只有在 `--ai-mode llm` 时才需要 AI key。
- `llm` 模式下 key 选择策略：
  - 有 `DEEPSEEK_API_KEY`：用 DeepSeek（即使同时有 MiniMax）。
  - 无 DeepSeek 且有 MiniMax key：用 MiniMax。
  - 两者都没有：终端提示需要 AI key，并停止 llm 运行。

### 4.2 仿真运行入口（main.py）

规则模式（默认，不需要任何 key）：

```bash
.\.venv\Scripts\python main.py
```

显式规则模式（不需要 key）：

```bash
.\.venv\Scripts\python main.py --ai-mode rule
```

LLM 模式（自动按 `.env` key 选择 provider）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm
```

LLM 模式（希望走 DeepSeek）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider deepseek
```

LLM 模式（希望走 MiniMax OpenAI 兼容）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider minimax_openai
```

说明：当 `--llm-provider` 与 key 优先策略冲突时，代码会按 key 策略重选并在终端提示。

常用完整参数示例：

```bash
.\.venv\Scripts\python main.py \
  --env-file .env \
  --input-csv "F:\AIWork\LLM_DFT\data_source\Wellbeing_and_lifestyle_data_Kaggle_sorted.csv" \
  --max-subjects 200 \
  --max-rounds 25 \
  --decision-threshold 0.85 \
  --prompt-version v1
```

### 4.3 可视化入口（vis_main.py）

交互选择某次运行：

```bash
.\.venv\Scripts\python vis_main.py
```

直接指定：

```bash
.\.venv\Scripts\python vis_main.py --run-folder output2 --subject-id 1
```

图窗交互功能（新版）：
- 启动后会显示总样本数与当前样本位置（例如 `Sample Index: 3 / 100`）。
- 顶部提供模式按钮：
  - `Subject View`：单样本核心机制图（5张）
    - Preference Trajectory（含 threshold/decision round）
    - Attention Shift（stacked area）
    - AI Confidence Trace
    - Final Evaluation Heatmap
    - Narrative Decision Path
  - `Global View`：总体分布图（3张）+ 对比预留接口
    - Final Choice Distribution
    - Decision Round Distribution
    - Average Attention Shift
    - Rule vs LLM Comparison（预留，检测到成对实验后自动显示）
- 底部提供按钮：`First / Prev / Next / Last / Random`。
- 支持输入后跳转：
  - `Sample #` + `Go#`：按第几个样本跳转（1..N）
  - `subject_id` + `GoID`：按被试ID跳转
- 在输入框按回车也可直接触发跳转。
- 键盘快捷键：
  - `Right / D / N`：下一样本
  - `Left / A / P`：上一样本
  - `Home / End`：首末样本
  - `S`：切到 `Subject View`
  - `G`：切到 `Global View`

### 4.4 .env 准备（仅 llm 需要）

复制模板：

```bash
copy .env.sample .env
```

只跑 `rule` 模式时，可以不创建 `.env`，或创建但不填 key。

---

## 5. LLM 与 DFT 的分工

- LLM 只负责 AI 信号生成：
  - 属性强调
  - 方案评分参考
  - 单一 AI 置信度 `Q_t_ai`（语义：模拟谨慎审核者对本轮 AI 输出的可采信程度）
- DFT 负责动态更新系统：
  - attention / evaluation / uncertainty / feedback / noise / valence / preference

即：
- `LLM = AI信号生成器`
- `DFT = 决策动态系统`

论文对齐的核心更新公式：

- `P_{t+1} = S_t P_t + V_t`
- `V_t = C @ (M_t @ W_t) + epsilon_t`

说明：
- 当前实现仅保留单一置信变量 `Q_t_ai`，不再使用 `Cred_t_ai` 与 `Q_eff_t`。
- `resource` 属性仅由 `SUFFICIENT_INCOME + AGE_RESOURCE` 构成，`WORK_LIFE_BALANCE_SCORE` 保留为外部结果变量，不进入属性映射。

---

## 5.1 Prompt 在哪里改（LLM 评估提示词）

如果你要改“让 AI 怎么评估”的提示词，直接修改下面 3 个文件：

```text
dft_ai_sim/prompts/attribute_salience_prompt.md
dft_ai_sim/prompts/option_scores_prompt.md
dft_ai_sim/prompts/confidence_prompt.md
```

对应关系：
- `attribute_salience_prompt.md`：生成 `A_t_ai`（属性强调）
- `option_scores_prompt.md`：生成 `M_t_ai`（方案评分参考）
- `confidence_prompt.md`：生成 `Q_t_ai`（单一可采信度置信分）

加载逻辑位置：
- `dft_ai_sim/ai_module.py` 中 `_load_prompt_template()` 会从 `dft_ai_sim/prompts/` 读取模板。
- LLM 模式下每轮会自动填充占位符：
  - `{subject_profile}`
  - `{options_text}`
  - `{A_t_ai}`
  - `{M_t_ai}`

注意：
- 只要使用 `--ai-mode llm`，修改后的 prompt 会立即生效（无需改核心算法代码）。
- `--prompt-version vX` 只是日志标记，方便你区分实验批次，不会自动切换到别的 prompt 文件。

示例（修改 prompt 后直接运行）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm --prompt-version v2
```

建议：
- 保持“只输出 JSON”的约束不变，避免解析失败。
- 如果改了 option 命名（例如不是 `Option_A/B/C`），`option_scores_prompt.md` 里建议也同步改成与当前场景一致的命名风格。

---

## 6. 常见流程（推荐）

1. 仅跑规则模式（最快起步，不需要 key）

```bash
.\.venv\Scripts\python main.py --ai-mode rule
```

2. 跑 LLM 模式（需要先准备 `.env` key）

```bash
copy .env.sample .env
```

填写 `.env` 后运行：

```bash
.\.venv\Scripts\python main.py --ai-mode llm
```

3. 查看可视化

```bash
.\.venv\Scripts\python vis_main.py
```

4. 查看指定一次运行（例如 `output2`）

```bash
.\.venv\Scripts\python vis_main.py --run-folder output1
```

5. 常见失败提示

```text
AI mode is 'llm' but no AI key found...
```

表示你启用了 `--ai-mode llm`，但 `.env` 中没有可用的 DeepSeek/MiniMax key。


一些方法：
```bash
运行失败可能数值太大则启动：--max-subjects 样本量 --max-rounds 轮次
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 100 --max-rounds 500

```
