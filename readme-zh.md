# LLM_DFT: 人-AI 协同决策仿真项目

## 新电脑安装与启动

安装 Git 和 Python 3.11 至 3.13。Windows 可双击 setup.bat，也可在 PowerShell 执行：

    git clone https://github.com/LinJohn8/LLM-DFT.git
    cd LLM-DFT
    ./setup.bat
    ./configure_models.bat
    ./start_research.bat

Linux 和 macOS 依次运行 sh setup.sh、sh start_research.sh setup configure-models、
sh start_research.sh。脚本创建独立的 .venv 并检查依赖，保留已有本地配置。
Linux 若提示缺少 ensurepip，请安装发行版提供的 Python venv 包。

### 计划、预算与恢复

    ./start_research.bat config validate --config configs/experiments/pilot/e6.json
    ./start_research.bat budget estimate --config configs/experiments/pilot/e6.json --model model_01
    ./start_research.bat experiments run --config configs/experiments/examples/mock_capture.json --output outputs/mock-demo --execute --non-interactive
    ./start_research.bat recovery plan --output outputs/mock-demo
    ./start_research.bat recovery resume --output outputs/mock-demo --execute
    ./start_research.bat usage summarize --output outputs/mock-demo

启动器展示请求、Token、磁盘空间估算及 Checkpoint 间隔。真实 Pilot 和 E6 还需
--allow-live。更换模型、任务或数学配置时，请使用新目录。预算耗尽后可更新预算配置，
再用原目录和 --resume 继续。分析和制图可用启动菜单，或执行 analyze --output RUN、
plot --output RUN。

### 留档、跨电脑迁移与排错

所有归档模式默认逐轮保存到 round_checkpoints/<job_id>/。个体结果位于 trajectories/，
完整归档还会保存每轮数值及状态，并在 artifacts/llm_requests/ 保存原始回复。
request_usage.jsonl 保存请求状态、已接受信号和 Token 账单。Ctrl+C 或运行目录内的
.stop_run 可请求停止，续跑前移除停止文件。

迁移时先停止原电脑运行，复制整个运行目录和外部 Signal Bank、输入 CSV、归一化文件及
历史参考，保证字节与路径映射一致。新电脑单独配置凭据，先用 recovery inspect --output RUN
检查，再用 recovery resume --output RUN --old-root 原项目绝对路径 --execute 续跑。项目目录
以外的路径可用 --config 提供兼容配置。只在一台电脑继续写入该运行。
常见故障见[恢复说明](docs/research_extensions.md#checkpoints-and-portability)。

## 研究实验

研究 CLI 复用原始 DFT。注意权重和方案评价决定即时效价，反馈矩阵把偏好带入下一轮。历史四组实验仍可使用原入口。E0—E6 的条件、五模型配置、信号复用、预算和分析见[研究协议](docs/research_extensions.md#experiment-protocols)。

    python -m dft_ai_sim.cli experiments list
    python -m dft_ai_sim.cli experiments batch-plan --manifest configs/experiments/research/batch-plan.json --example-models
    python -m dft_ai_sim.cli config validate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli budget estimate --config configs/experiments/pilot/e6.json
    python -m dft_ai_sim.cli signals capture --config configs/experiments/examples/mock_capture.json --execute
    python -m dft_ai_sim.cli signals validate --bank outputs/signal_banks/mock.jsonl --rounds 3
    python -m unittest discover -s tests -v

在 `configs/models.research.example.json` 填写模型 ID、端点和推理参数，通过环境变量注入 API Key。联网验证使用 Pilot，执行需要 `--execute` 和 `--allow-live`。`task_only` 使用中性状态，`synthetic_closed_loop` 使用合成个体的当前状态，`local_closed_loop` 需要显式授权和回环端点。Replay 复用指定信号库，Rule-based 和 Mock 均可离线运行。

使用 `--resume` 续跑同一配置，允许更新预算。`budget_exhausted` 表示预算停止，`provider_failure` 表示请求或信号校验失败，`max_rounds_reached` 表示达到观测上限而右删失。历史 E0 仍需原始配置、任务、随机种子、信号和参考结果。厂商兼容性需真实 Pilot 验证。

### 五模型运行与本地归档

model_01 至 model_05 依次对应 Claude、GPT、DeepSeek、Grok 和 Qwen。
向导将模型 ID、端点和 JSON 输出能力写入 configs/models.local.json，密钥保存于 .env。
使用研究模板的实验会自动读取本地配置，显式 --models-file 优先。模型能力需另行 Pilot。
本地 Qwen 可参考 configs/models.qwen-local.example.json，并预先启动兼容的回环服务。

    python -m dft_ai_sim.cli experiments batch-plan --manifest configs/experiments/stages/batch-plan.json
    python -m dft_ai_sim.cli experiments plan --config configs/experiments/pilot/e6.json --model model_01
    python -m dft_ai_sim.cli usage summarize --output outputs --model model_01
    python -m dft_ai_sim.cli archive inspect --output outputs/pilot/e6 --model model_01 --round 1

默认完整归档。--archive signals_only 保留数值信号，--archive minimal 保留预算和恢复记录，
但无法导出完整回放库。已知 Token、未知用量、历史 Replay 和缓存复用分别统计。
真实厂商兼容性等待小规模 Pilot。归档和验收报告保存在本地忽略目录。

E4 已包含这一机制对照。evaluation_only 是固定人类注意力、动态 AI 评价。
新增的 dynamic_attention_fixed_evaluation 让 AI 注意力逐轮变化，同时固定第一轮
AI 评价矩阵。原始逐轮 AI 评价仍单独留档，便于区分人类向同一个固定参照靠近与向
变化参照靠近的机械性部分。

[English README](README.md)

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
├─ readme-zh.md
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
- 每次运行自动创建新子目录：`outputN_模型标签`
  - 例如：`output1_rule`、`output2_llm-deepseek`、`output3_llm-minimax_openai`

每个 `outputN` 内关键文件：

```text
outputN/
├─ config_used.json
├─ run_profile.txt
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

机制拆分实验（不改 DFT 主方程）：

```bash
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode human_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode attention_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode evaluation_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

LLM 模式（自动按 `.env` key 选择 provider）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm
```

LLM 模式（希望走 DeepSeek）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider deepseek
```

DeepSeek 默认配置已改为：
- `DEEPSEEK_MODEL=deepseek-v4-flash`
- `DEEPSEEK_THINKING_TYPE=disabled`（非思考模式）

LLM 模式（希望走 MiniMax OpenAI 兼容）：

```bash
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider minimax_openai
```

说明：当 `--llm-provider` 与 key 优先策略冲突时，代码会按 key 策略重选并在终端提示。
运行时终端会显示按样本数统计的进度条（done/total、速度、ETA）。
`llm` 模式会显示心跳状态（`running/queued/active_ids`），即使某些样本长时间未完成，也能看到当前正在执行哪些样本。
`llm` 模式下进度条下方还会输出每次 LLM 调用状态行（`success/retry_wait/failed/parse_error`），并附带该次返回文本或错误摘要（截断展示）。
样本级并行线程 `NUM_WORKERS` 默认是 `2`，可在 `.env` 中修改，或用 `--num-workers` 临时覆盖。
运行中支持“优雅中断并保存已完成数据”：`Ctrl+C` 或 Stop File（见下文）。

常用完整参数示例：

```bash
.\.venv\Scripts\python main.py \
  --env-file .env \
  --input-csv "F:\AIWork\LLM_DFT\data_source\Wellbeing_and_lifestyle_data_Kaggle_sorted.csv" \
  --max-subjects 200 \
  --num-workers 4 \
  --stop-file .stop_run \
  --max-rounds 25 \
  --decision-threshold 0.85 \
  --prompt-version v1
```

### 4.2.1 中途停止并保存（Graceful Stop）

方式 A：`Ctrl + C`
- 在主终端按 `Ctrl + C`，程序会停止继续提交新样本，并保存已完成样本的中间结果。

方式 B：Stop File（推荐）
- 在 `.env` 中设置（默认）：

```text
STOP_SIGNAL_FILE=.stop_run
```

- 运行过程中，另开一个终端在项目目录创建该文件：

```powershell
Set-Content -Path .stop_run -Value "stop"
```

- 主程序检测到后会进入 graceful stop，并保存部分结果。
- 下次运行前删除 stop 文件：

```powershell
Remove-Item -LiteralPath .stop_run
```

### 4.2.2 LLM 并发等待机制（防止并发超限）

当你样本线程较多（如 `NUM_WORKERS=8`），但 LLM 供应商允许并发较低（如 `5`）时，配置：

```text
LLM_MAX_CONCURRENCY=5
LLM_RATE_LIMIT_WAIT_SEC=8.0
```

机制说明：
- 同一 provider 的 LLM 请求共享并发令牌，超过上限会自动等待排队。
- 对 `429` / `rate limit` / `concurrency` / `too many requests` 等错误，会自动等待后重试。
- 对 JSON 解析/格式类错误，会给出明确报错（便于定位 prompt 或输出格式问题）。

### 4.3 可视化入口（vis_main.py）

交互选择某次运行：

```bash
.\.venv\Scripts\python vis_main.py
```

直接指定：

```bash
.\.venv\Scripts\python vis_main.py --run-folder output2_rule --subject-id 1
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

### 4.3.1 可选网页前端控制台

原来的命令行用法全部保留不变。例如，下面这些仍然是默认运行方式：

```bash
.\.venv\Scripts\python main.py --ai-mode rule
.\.venv\Scripts\python main.py --ai-mode llm --llm-provider deepseek
.\.venv\Scripts\python vis_main.py
```

如果希望通过浏览器完成操作，可以使用项目新增的本地网页前端控制台。它会启动一个本地后端服务并自动打开网页；在网页中仍然可以启动 `main.py` 仿真、8组正式实验、extended 可视化分析，并浏览生成的图片结果。

推荐启动方式：

```bash
.\start_front.bat
```

或者：

```bash
.\.venv\Scripts\python main.py --front
```

也可以使用专用 Python 入口：

```bash
.\.venv\Scripts\python start_front.py
```

启动后会自动打开：

```text
http://127.0.0.1:8765/
```

常用变体：

```bash
.\.venv\Scripts\python main.py --front --front-port 8777
.\.venv\Scripts\python main.py --front --front-no-browser
```

网页前端支持：
- 启动单次 `main.py` 仿真实验；
- 启动 low/high conflict × 四种机制条件的 8 组批量实验；
- 启动 `vis_analysis/run_vis_analysis_extended.py` 生成论文图表；
- 预览 `outputs/` 下生成的 PNG 图片；
- 仅列出 PDF、CSV、JSON、MD、TXT 文件，不在页面中展开；
- 查看后台任务状态和实时命令日志。

EXE 打包方式和更多说明见 `front/README.md`。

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

4. 查看指定一次运行（例如 `output2_rule`）

```bash
.\.venv\Scripts\python vis_main.py --run-folder output1_rule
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

---

## 7. 稳健性分析（Sensitivity Analysis）

该入口执行“单参数逐一扫描（one-parameter-at-a-time）”，不是自动调参寻优。

扫描参数：
- `gamma_h`
- `lambda_h`
- `beta_0`
- `decision_threshold`

运行示例：

```bash
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --max-subjects 20
```

可加机制模式：

```bash
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --experiment-mode full_ai --max-subjects 20
```

输出：
- `outputs/outputN_.../analysis/sensitivity/sensitivity_summary.csv`
- 每个参数值的子运行结果在：
  - `outputs/outputN_.../analysis/sensitivity/runs/<parameter>_<value>/`

---

## 8. 使用许可与权限说明

本仓库属于论文/学术研究项目，不作为开源项目发布。

除非作者另行提供书面许可，项目保留所有权利。允许为论文评审、同行评议、非商业学术复现目的查看、运行和检查本项目，但不得重新分发、再授权、重新发布、商业使用，或基于本项目发布衍生作品。

完整说明见 [LICENSE](LICENSE)。
