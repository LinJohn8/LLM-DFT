# Quick Use Guide（快速使用指南）

本文档用于快速启动当前 LLM-DFT 项目：安装环境、运行不同实验、查看输出、启动可视化，以及使用二次对齐新增的 `paper feedback`、`paper_aligned uncertainty`、`high_conflict scenario` 和 `prior group` 分析。

---

## 1. 环境安装

在项目根目录运行：

```powershell
cd F:\AIWork\LLM_DFT
uv venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

如果只跑 `rule` 模式，不需要填写任何 API key。

如果要跑 `llm` 模式，需要准备 `.env`：

```powershell
Copy-Item .env.sample .env -Force
```

然后在 `.env` 中填写 DeepSeek 或 MiniMax 的 key。

---

## 2. 运行前清理 Stop File

如果项目根目录存在 `.stop_run`，程序会提前进入“优雅停止”，只保存部分结果。

运行前建议先执行：

```powershell
Remove-Item -LiteralPath .stop_run -ErrorAction SilentlyContinue
```

---

## 3. 最小可运行实验

推荐先跑 10 个样本测试（env中进行设置轮数）：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

跑 10 个样本测试，最大轮数5

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10 --max-rounds 5
```


输出目录会自动生成：

```text
outputs/outputN_rule/
```

其中 `N` 会自动递增。

---

## 4. 机制拆分实验

用于区分 AI 影响来自 attention、evaluation，还是两者共同作用。

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode human_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode attention_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode evaluation_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

建议重点比较：

```text
analysis/mechanism_metrics.csv
```

关键字段：

```text
attention_shift
evaluation_revision
preference_margin
final_alignment_to_ai
decision_stability
```

---

## 5. 二次对齐实验参数

### 5.1 Paper Feedback Matrix

默认稳定模式仍是：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --feedback-mode engineering
```

论文同构反馈矩阵：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --feedback-mode paper
```

### 5.2 Paper-Aligned Uncertainty

默认稳定模式：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --uncertainty-mode legacy
```

收紧 `Q_t_ai` 作用边界的模式：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --uncertainty-mode paper_aligned
```

### 5.3 Paper Feedback + Paper-Aligned Uncertainty

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --feedback-mode paper --uncertainty-mode paper_aligned
```

---

## 6. High-Conflict Scenario

用于观察方案更接近、更模糊、更难区分时，AI reference 是否更明显影响判断。

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --scenario-name wellbeing_high_conflict
```

可与 paper 模式组合：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --max-subjects 10 --max-rounds 5 --scenario-name wellbeing_high_conflict --feedback-mode paper --uncertainty-mode paper_aligned
```

---

## 7. LLM 模式

填写 `.env` 后运行：

```powershell
.\.venv\Scripts\python main.py --ai-mode llm --experiment-mode full_ai --subject-start 1 --max-subjects 100
```

后续分段运行时，只需把 `--subject-start` 改为 `101`、`201`、`301` ...（每次仍保持 `--max-subjects 100`）。

当前 provider 选择策略：

```text
有 DEEPSEEK_API_KEY -> 使用 DeepSeek
没有 DeepSeek 但有 MiniMax key -> 使用 MiniMax
都没有 -> 停止并提示需要 AI key
```

如果你想只跑 MiniMax，需要确保 `.env` 中 `DEEPSEEK_API_KEY` 为空。

---

## 8. 稳健性分析

单参数逐一扫描，不是自动调参。

```powershell
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --experiment-mode full_ai --max-subjects 20
```

输出位置：

```text
outputs/outputN_sensitivity-rule-full_ai/analysis/sensitivity/sensitivity_summary.csv
```

---

## 9. 可视化启动

交互选择某次运行：

```powershell
.\.venv\Scripts\python vis_main.py
```

直接指定某次运行：

```powershell
.\.venv\Scripts\python vis_main.py --run-folder output7_rule
```

指定样本：

```powershell
.\.venv\Scripts\python vis_main.py --run-folder output7_rule --subject-id 1
```

---

## 10. 新版可视化看什么

### Subject View

用于看单个被试的完整机制路径：

```text
Preference Trajectory
Attention Shift
AI Confidence Trace
Final Evaluation Heatmap
Narrative Decision Path
Mechanism Metrics
```

其中 `Mechanism Metrics` 会展示：

```text
attention_shift
evaluation_revision
preference_margin
final_alignment_to_ai
prior_certainty_score
```

### Global View

用于看整体样本分布：

```text
Final Choice Distribution
Decision Round Distribution
Average Attention Shift
Rule vs LLM Comparison
Mechanism Metrics by Prior Group
Prior Group Distribution
```

新版可视化支持窗口自适应排版：

```text
宽屏：三列布局
窄屏或小窗口：自动切换两列布局
调整窗口大小时自动重排图表、色条和按钮
```

---

## 11. 输出文件速查

每次普通仿真主要看：

```text
final_results/final_results.csv
trajectory_logs/trajectory_logs.csv
trajectory_logs/trajectory_logs_long.csv
ai_logs/ai_logs.csv
analysis/mechanism_metrics.csv
analysis/ablation_summary.csv
validation/validation_summary.csv
visualization_data/
```

二次对齐新增重点字段：

```text
prior_certainty_score
prior_group
feedback_mode
uncertainty_mode
```

其中：

```text
prior_certainty_score / prior_group
```

会写入：

```text
final_results/final_results.csv
trajectory_logs/trajectory_logs.csv
trajectory_logs/trajectory_logs_long.csv
analysis/mechanism_metrics.csv
```

---

## 12. 常见问题

### 为什么不同样本轮数不一样？

因为停止规则是：

```text
达到 decision_threshold 就提前停止
否则运行到 max_rounds
```

### 为什么只保存了部分样本？

通常是触发了优雅停止：

```text
按了 Ctrl+C
或项目根目录存在 .stop_run
```

### 为什么 LLM 明明想跑 MiniMax，却显示 provider=deepseek？

当前策略是 DeepSeek key 优先。

如果 `.env` 中 `DEEPSEEK_API_KEY` 不为空，就会优先 DeepSeek。

### 可视化报 EmptyDataError 怎么办？

通常是读取了中途中断且 CSV 为空的输出目录。优先选择完整跑完的 `outputN`。
