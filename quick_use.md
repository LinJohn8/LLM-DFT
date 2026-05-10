# Quick Use Guide（快速上手）

本文件给你一条最短可复现实验路径：  
从环境安装 -> 运行不同模式 -> 看不同输出 -> 做可视化 -> 做稳健性分析。

---

## 1. 环境安装

在项目根目录 `F:\AIWork\LLM_DFT` 执行：

```powershell
uv venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

可选：准备 `.env`

```powershell
Copy-Item .env.sample .env -Force
```

如果只跑 `rule` 模式，不填 key 也能跑。  
如果跑 `llm` 模式，需在 `.env` 填写至少一个 provider 的 key。

---

## 2. 先跑一个最小可用实验（推荐）

先删除可能导致“提前停止”的 stop 文件：

```powershell
Remove-Item -LiteralPath .stop_run -ErrorAction SilentlyContinue
```

跑 10 个样本、rule 模式、完整 AI 路径：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

输出会生成到：

```text
outputs/outputN_rule/
```

---

## 3. 不同实验模式（机制拆分）

这 4 个命令用于比较 AI 通过哪条路径影响决策：

```powershell
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode human_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode attention_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode evaluation_only --max-subjects 10
.\.venv\Scripts\python main.py --ai-mode rule --experiment-mode full_ai --max-subjects 10
```

### 你会看到的结果差异（重点看）

- `human_only`：`attention_shift` 和 `evaluation_revision` 通常更小（AI 不进入更新）。
- `attention_only`：`attention_shift` 增大更明显。
- `evaluation_only`：`evaluation_revision` 增大更明显。
- `full_ai`：两条路径叠加，通常变化最完整。

建议优先查看：

```text
analysis/mechanism_metrics.csv
```

---

## 4. LLM 模式运行

填写 `.env` 后运行：

```powershell
.\.venv\Scripts\python main.py --ai-mode llm --experiment-mode full_ai --max-subjects 10
```

当前 provider 选择策略：

1. 有 `DEEPSEEK_API_KEY` 和 MiniMax key：用 DeepSeek  
2. 只有 `DEEPSEEK_API_KEY`：用 DeepSeek  
3. 只有 MiniMax key：用 MiniMax  
4. 都没有：停止并提示需要 AI key

---

## 5. 可视化（看效果）

交互选择输出目录：

```powershell
.\.venv\Scripts\python vis_main.py
```

或直接指定某次运行：

```powershell
.\.venv\Scripts\python vis_main.py --run-folder output10_sensitivity-rule-full_ai
```

建议先看：

1. `Subject View`：单样本轨迹  
2. `Global View`：全体分布  

重点图对应文件：

- 偏好轨迹：`visualization_data/preference_trajectory.csv`
- 注意力轨迹：`visualization_data/attention_trajectory.csv`
- 置信度轨迹：`visualization_data/confidence_trace.csv`
- 评价热力图数据：`visualization_data/evaluation_heatmap_long.csv`
- 最终选择分布：`visualization_data/final_choice_distribution.csv`

---

## 6. 稳健性分析（Sensitivity）

执行单参数逐一扫描：

```powershell
.\.venv\Scripts\python sensitivity_main.py --ai-mode rule --experiment-mode full_ai --max-subjects 20
```

输出：

```text
outputs/outputN_sensitivity-rule-full_ai/analysis/sensitivity/sensitivity_summary.csv
```

这个文件用于看参数变化是否改变结论趋势，属于稳健性分析，不是自动调参。

---

## 7. 核心结果看哪里

每次运行建议至少看这 4 个文件：

1. `final_results/final_results.csv`  
2. `analysis/mechanism_metrics.csv`  
3. `analysis/ablation_summary.csv`  
4. `visualization_data/visualization_ready.csv`  

如果是 sensitivity 运行，再加：

5. `analysis/sensitivity/sensitivity_summary.csv`

---

## 8. 常见问题

### Q1. 为什么有人 25 轮停止，有人 50 轮停止？
因为停止规则是“达到阈值就提前停；否则到 max_rounds 才停”。

### Q2. 为什么运行中突然只保存了部分样本？
通常是触发了优雅停止：
- 你按了 `Ctrl + C`
- 或存在 `.stop_run` 文件

### Q3. 可视化读某个输出报 `EmptyDataError`？
该输出可能是中途中断且某些 CSV 为空。优先用完整跑完的 `outputN` 查看。

