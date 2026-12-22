from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.widgets import Button, TextBox


def _configure_matplotlib_fonts() -> None:
    """
    Prefer CJK-capable fonts so bilingual labels render correctly on Windows.
    """
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["font.family"] = "sans-serif"
            break
    plt.rcParams["axes.unicode_minus"] = False


_configure_matplotlib_fonts()


_VIZ_TABLE_SCHEMAS: Dict[str, List[str]] = {
    "preference": ["subject_id", "round_t", "option", "preference"],
    "attention": ["subject_id", "round_t", "attribute", "attention", "baseline_attention", "attention_shift"],
    "attention_alignment": ["subject_id", "round_t", "attribute", "W0_h", "W_t_h", "A_t_ai"],
    "evaluation": ["subject_id", "round_t", "option", "attribute", "evaluation"],
    "evaluation_alignment": ["subject_id", "round_t", "option", "attribute", "M_h", "M_ai", "difference"],
    "confidence": ["subject_id", "round_t", "Q_t_ai"],
    "choice_dist": ["final_choice", "count"],
    "round_dist": ["decision_round", "count"],
    "dominance": ["subject_id", "round_t", "human_strength", "ai_strength", "dominance_label"],
    "viz_ready": [
        "subject_id",
        "round_t",
        "winner_option",
        "max_preference_current",
        "Q_t_ai",
        "human_strength",
        "ai_strength",
    ],
    "attention_shift": ["attribute", "attention_shift"],
    "mechanism": [
        "subject_id",
        "experiment_mode",
        "prior_certainty_score",
        "prior_group",
        "final_choice",
        "decision_round",
        "attention_shift",
        "cumulative_attention_shift",
        "evaluation_revision",
        "cumulative_evaluation_revision",
        "preference_margin",
        "final_alignment_to_ai",
        "decision_stability",
        "top_option_switch_count_last_n",
    ],
}


def _safe_read_csv(path: Path, columns: List[str]) -> pd.DataFrame:
    """
    读取 CSV 的容错包装：
    - 文件缺失/空文件/解析失败 -> 返回带标准列名的空表
    - 列缺失 -> 自动补齐缺失列
    """
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, UnicodeDecodeError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)
    except Exception:
        return pd.DataFrame(columns=columns)

    for col in columns:
        if col not in df.columns:
            df[col] = np.nan
    return df


def _pick_directory_via_dialog(initial_dir: Optional[Path] = None) -> Optional[Path]:
    """
    功能说明:
    弹出系统目录选择器，让用户选择输出目录。
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    root = tk.Tk()
    root.withdraw()
    selected = filedialog.askdirectory(
        initialdir=str(initial_dir or Path.cwd()),
        title="请选择某次运行目录（例如 outputs/output2）或 visualization_data 目录",
    )
    root.destroy()

    if not selected:
        return None
    return Path(selected)


def _resolve_visualization_dir(selected_dir: Path) -> Path:
    """
    功能说明:
    解析可视化目录路径。
    """
    if not selected_dir.exists():
        raise FileNotFoundError(f"Directory not found: {selected_dir}")

    if selected_dir.name == "visualization_data":
        return selected_dir

    direct_viz = selected_dir / "visualization_data"
    if direct_viz.exists():
        return direct_viz

    if selected_dir.name == "outputs":
        raise ValueError(
            "Please choose a specific run folder such as outputs/output1, not the outputs root directory."
        )

    raise FileNotFoundError(f"Cannot find visualization_data directory under: {selected_dir}")


def _load_viz_tables(viz_dir: Path) -> Dict[str, pd.DataFrame]:
    """
    功能说明:
    读取可视化相关 CSV 数据。
    """
    required_files = {
        "preference": "preference_trajectory.csv",
        "attention": "attention_trajectory.csv",
        "evaluation": "evaluation_heatmap_long.csv",
        "attention_alignment": "attention_alignment_long.csv",
        "evaluation_alignment": "evaluation_alignment_long.csv",
        "confidence": "confidence_trace.csv",
        "choice_dist": "final_choice_distribution.csv",
        "round_dist": "decision_round_distribution.csv",
        "dominance": "dominance_trace.csv",
        "viz_ready": "visualization_ready.csv",
    }

    tables: Dict[str, pd.DataFrame] = {}
    for key, filename in required_files.items():
        path = viz_dir / filename
        schema_cols = _VIZ_TABLE_SCHEMAS.get(key, [])
        tables[key] = _safe_read_csv(path, schema_cols)

    return tables


def _choose_subject_id(preference_df: pd.DataFrame, preferred_subject_id: Optional[int] = None) -> int:
    """
    功能说明:
    选择需要展示的被试 ID。
    """
    if preference_df.empty:
        raise ValueError("preference_trajectory.csv is empty.")

    available = sorted(preference_df["subject_id"].dropna().astype(int).unique().tolist())
    if not available:
        raise ValueError("No subject_id found in preference trajectory.")

    if preferred_subject_id is not None and preferred_subject_id in available:
        return preferred_subject_id

    return available[0]


def _extract_available_subject_ids(preference_df: pd.DataFrame) -> List[int]:
    if preference_df.empty or "subject_id" not in preference_df.columns:
        return []
    values = pd.to_numeric(preference_df["subject_id"], errors="coerce").dropna().astype(int).unique().tolist()
    return sorted(values)


def _build_subject_tables(tables: Dict[str, pd.DataFrame], sid: int) -> Dict[str, pd.DataFrame]:
    """
    功能说明:
    提取某个被试ID对应的子表，便于缓存复用。
    """
    return {
        "pref": tables["preference"][tables["preference"]["subject_id"] == sid].copy(),
        "att": tables["attention"][tables["attention"]["subject_id"] == sid].copy(),
        "eval": tables["evaluation"][tables["evaluation"]["subject_id"] == sid].copy(),
        "att_align": tables["attention_alignment"][tables["attention_alignment"]["subject_id"] == sid].copy(),
        "eval_align": tables["evaluation_alignment"][tables["evaluation_alignment"]["subject_id"] == sid].copy(),
        "conf": tables["confidence"][tables["confidence"]["subject_id"] == sid].copy(),
        "dom": tables["dominance"][tables["dominance"]["subject_id"] == sid].copy(),
    }


def _plot_series_by_group(
    ax,
    df: pd.DataFrame,
    group_col: str,
    x_col: str,
    y_col: str,
    marker_threshold: int = 80,
) -> None:
    """
    功能说明:
    按分组画多条序列，长序列自动去 marker 提升渲染性能。
    """
    for name, grp in df.groupby(group_col):
        grp = grp.sort_values(x_col)
        use_marker = "o" if len(grp) <= marker_threshold else None
        ax.plot(grp[x_col], grp[y_col], marker=use_marker, linewidth=1.6, label=str(name))


def _try_load_final_results(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "final_results" / "final_results.csv"
    if not path.exists():
        return pd.DataFrame(columns=["subject_id", "final_choice", "decision_round", "decision_reason", "max_preference"])
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=["subject_id", "final_choice", "decision_round", "decision_reason", "max_preference"])


def _try_load_decision_threshold(run_dir: Path, default_value: float = 0.85) -> float:
    config_path = run_dir / "config_used.json"
    if not config_path.exists():
        return float(default_value)
    try:
        with config_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return float(payload.get("config", {}).get("decision_threshold", default_value))
    except Exception:
        return float(default_value)


def _extract_output_index(path: Path) -> int:
    match = re.match(r"^output(\d+)(?:_.*)?$", path.name)
    if not match:
        return -1
    return int(match.group(1))


def _try_load_run_profile_text(run_dir: Path) -> str:
    path = run_dir / "run_profile.txt"
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8-sig").strip()
    except Exception:
        return ""


def _try_load_mechanism_metrics(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "analysis" / "mechanism_metrics.csv"
    return _safe_read_csv(path, _VIZ_TABLE_SCHEMAS["mechanism"])


_RUN_PROFILE_KEY_ZH = {
    "run_profile_version": "运行配置版本",
    "model_tag": "模型标签",
    "ai_mode": "AI模式",
    "llm_provider": "LLM服务商",
    "deepseek_model": "DeepSeek模型",
    "deepseek_thinking_type": "DeepSeek思考模式",
    "minimax_model": "MiniMax模型",
    "minimax_base_url": "MiniMax接口地址",
    "scenario_name": "场景名称",
    "scenario_difficulty": "场景难度",
    "experiment_mode": "实验模式",
    "feedback_mode": "反馈矩阵模式",
    "uncertainty_mode": "不确定性模式",
    "mapping_profile_version": "属性映射版本",
    "llm_generation_mode": "LLM生成模式",
    "ai_signal_stability_mode": "AI信号稳定性模式",
    "option_names": "候选方案名称",
    "decision_threshold": "决策阈值",
    "max_rounds": "最大轮数",
    "max_subjects": "最大样本数",
    "num_workers": "并发线程数",
    "random_seed": "随机种子",
    "prompt_version": "Prompt版本",
    "llm_temperature": "LLM温度",
    "llm_max_concurrency": "LLM最大并发",
    "llm_rate_limit_wait_sec": "限流等待秒数",
    "llm_timeout_sec": "LLM超时秒数",
    "llm_max_retries": "LLM最大重试次数",
    "llm_retry_backoff_sec": "LLM重试退避秒数",
    "stop_signal_file": "停止信号文件路径",
    "gamma_h": "人类注意回归强度",
    "lambda_h": "AI注意拉动强度",
    "beta_0": "评价更新基准强度",
    "phi_h": "反馈/竞争参数",
    "alpha_h": "论文反馈自延续参数",
    "delta_h": "论文反馈距离衰减参数",
    "theta_h": "不确定性距离敏感度",
    "noise_scale": "噪声尺度",
    "uncertainty_conf_weight": "置信度不确定性弱权重",
    "uncertainty_disagreement_weight": "评价分歧权重",
    "uncertainty_history_weight": "历史波动权重",
    "uncertainty_ambiguity_weight": "模糊性权重",
    "prior_certainty_threshold": "先验确定性分组阈值",
}


_RUN_PROFILE_VALUE_ZH = {
    "rule": "规则模式",
    "llm": "大模型模式",
    "deepseek": "DeepSeek",
    "minimax_openai": "MiniMax OpenAI兼容接口",
    "minimax_anthropic": "MiniMax Anthropic兼容接口",
    "disabled": "关闭",
    "enabled": "开启",
    "wellbeing_default": "默认幸福度场景",
    "wellbeing_high_conflict": "高冲突幸福度场景",
    "low_conflict": "低冲突",
    "high_conflict": "高冲突",
    "human_only": "人类基线",
    "attention_only": "仅注意力路径",
    "evaluation_only": "仅评价修正路径",
    "dynamic_attention_fixed_evaluation": "动态注意力＋固定AI评价",
    "full_ai": "完整AI路径",
    "engineering": "工程稳定版",
    "paper": "论文同构版",
    "legacy": "旧版稳定实现",
    "paper_aligned": "论文对齐实现",
    "equal_weight": "等权映射",
    "theory_weighted": "理论加权映射",
    "resource_light": "资源弱化映射",
    "split_calls": "三次分开调用",
    "unified_call": "单次统一调用",
    "stable": "稳定信号",
    "volatile": "波动信号",
}


def _translate_run_profile_line(line: str) -> str:
    """
    功能说明:
    给 run_profile.txt 的英文配置字段补充中文释义，仅影响可视化显示。

    核心逻辑:
    - 原始文件保持不变，便于机器读取。
    - 可视化面板显示为 key（中文）: value（中文）。
    """
    if ":" not in line:
        return line
    key, value = line.split(":", 1)
    key_clean = key.strip()
    value_clean = value.strip()
    key_zh = _RUN_PROFILE_KEY_ZH.get(key_clean)
    value_zh = _RUN_PROFILE_VALUE_ZH.get(value_clean)

    display_key = f"{key_clean}（{key_zh}）" if key_zh else key_clean
    display_value = f"{value_clean}（{value_zh}）" if value_zh else value_clean
    return f"{display_key}: {display_value}"


def _format_run_profile_preview(raw_text: str, max_lines: int = 10, max_chars: int = 700) -> str:
    if not raw_text:
        return "Run Profile（运行配置）: N/A"
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    sliced = [_translate_run_profile_line(ln) for ln in lines[:max_lines]]
    out = "\n".join(sliced)
    if len(lines) > max_lines:
        out += "\n...（还有更多配置，可用鼠标滚轮继续查看）"
    if len(out) > max_chars:
        out = out[:max_chars] + "...（已截断）"
    return out


def _format_path_for_panel(path: Path, max_chars: int = 58) -> str:
    text = str(path)
    if len(text) <= max_chars:
        return text
    return "..." + text[-max_chars + 3 :]


def _draw_summary_panel(ax, text: str, scroll_offset: int = 0, max_lines: int = 12) -> int:
    ax.clear()
    ax.axis("off")
    lines = text.splitlines()
    if not lines:
        lines = ["N/A"]
    max_lines = max(4, int(max_lines))
    max_offset = max(0, len(lines) - max_lines)
    scroll_offset = int(np.clip(scroll_offset, 0, max_offset))
    visible = lines[scroll_offset : scroll_offset + max_lines]
    footer = ""
    if max_offset > 0:
        footer = f"\n\n[mouse wheel（鼠标滚轮）: {scroll_offset + 1}-{scroll_offset + len(visible)} / {len(lines)}]"
    display_text = "\n".join(visible) + footer
    ax.text(
        0.02,
        0.98,
        display_text,
        va="top",
        ha="left",
        fontsize=8.8,
        linespacing=1.18,
        transform=ax.transAxes,
        clip_on=True,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#FAFAFA", "edgecolor": "#D0D3D4"},
    )
    return max_offset


def _try_build_rule_llm_comparison(output_root: Path) -> Optional[pd.DataFrame]:
    """
    功能说明:
    预留 Rule vs LLM 对比接口。

    逻辑:
    - 扫描 outputs/outputN/analysis/ablation_summary.csv
    - 取最新 rule 与最新 llm 各一条
    - 生成可直接画图的长表
    """
    if not output_root.exists():
        return None

    rows = []
    for child in output_root.iterdir():
        if not child.is_dir():
            continue
        idx = _extract_output_index(child)
        if idx < 0:
            continue

        ablation_path = child / "analysis" / "ablation_summary.csv"
        if not ablation_path.exists():
            continue

        try:
            df = pd.read_csv(ablation_path)
            if df.empty:
                continue
            row = df.iloc[0].to_dict()
            mode = str(row.get("ai_mode", "")).strip().lower()
            if mode not in {"rule", "llm"}:
                continue
            rows.append(
                {
                    "run_dir": str(child),
                    "run_idx": idx,
                    "ai_mode": mode,
                    "mean_decision_round": float(row.get("mean_decision_round", np.nan)),
                    "threshold_hit_rate": float(row.get("threshold_hit_rate", np.nan)),
                    "avg_final_max_preference": float(row.get("avg_final_max_preference", np.nan)),
                }
            )
        except Exception:
            continue

    if not rows:
        return None

    tmp = pd.DataFrame(rows).sort_values("run_idx")
    latest_rows = []
    for mode in ["rule", "llm"]:
        part = tmp[tmp["ai_mode"] == mode]
        if not part.empty:
            latest_rows.append(part.iloc[-1].to_dict())

    if len(latest_rows) < 2:
        return None

    latest_df = pd.DataFrame(latest_rows)
    metrics = [
        ("mean_decision_round", "Mean Decision Round"),
        ("threshold_hit_rate", "Threshold Hit Rate"),
        ("avg_final_max_preference", "Avg Final Max Preference"),
    ]

    out = []
    for _, r in latest_df.iterrows():
        mode = str(r["ai_mode"]).upper()
        for key, label in metrics:
            out.append({"mode": mode, "metric": label, "value": float(r[key])})

    return pd.DataFrame(out)


def _plot_subject_preference(
    ax,
    pref_sub: pd.DataFrame,
    decision_round: Optional[int],
    decision_threshold: float,
    winner_option: Optional[str],
) -> None:
    _plot_series_by_group(ax, pref_sub, "option", "round_t", "preference")
    ax.axhline(decision_threshold, color="#C0392B", linestyle="--", linewidth=1.3, label="Decision Threshold")
    if decision_round is not None and decision_round > 0:
        ax.axvline(decision_round, color="#7F8C8D", linestyle=":", linewidth=1.4, label="Decision Round")
    title_tail = f" | Winner: {winner_option}" if winner_option else ""
    ax.set_title(f"Preference Trajectory{title_tail}")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Preference Strength")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _plot_subject_attention(ax, att_sub: pd.DataFrame) -> None:
    """
    单样本注意力图优先使用 stacked area，直观看重心转移。
    """
    if att_sub.empty:
        ax.set_title("Attention Shift (no data)")
        return

    pivot = att_sub.pivot_table(index="round_t", columns="attribute", values="attention", aggfunc="mean").fillna(0.0)
    pivot = pivot.sort_index()

    rounds = pivot.index.to_numpy()
    attrs = list(pivot.columns)
    values = [pivot[c].to_numpy() for c in attrs]
    ax.stackplot(rounds, values, labels=attrs, alpha=0.85)
    ax.set_title("Attention Shift (Stacked Area)")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Attention Weight")
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2)


def _plot_subject_attention_alignment(ax, att_align_sub: pd.DataFrame) -> None:
    ax.clear()
    ax.set_title("A_AI vs W0 vs W_t（注意力重塑）")
    needed = {"round_t", "attribute", "W0_h", "W_t_h", "A_t_ai"}
    if att_align_sub.empty or not needed.issubset(att_align_sub.columns):
        ax.axis("off")
        ax.text(0.02, 0.9, "attention_alignment_long.csv not found", va="top", fontsize=9.5)
        return

    last_round = int(pd.to_numeric(att_align_sub["round_t"], errors="coerce").max())
    df = att_align_sub[pd.to_numeric(att_align_sub["round_t"], errors="coerce") == last_round].copy()
    attrs = df["attribute"].astype(str).tolist()
    x = np.arange(len(attrs))
    width = 0.25
    for col in ["W0_h", "W_t_h", "A_t_ai"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    ax.bar(x - width, df["W0_h"], width=width, label="W0_h（初始注意）", color="#9E9E9E")
    ax.bar(x, df["W_t_h"], width=width, label="W_t_h（当前/最终注意）", color="#4C78A8")
    ax.bar(x + width, df["A_t_ai"], width=width, label="A_t_ai（AI强调）", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(attrs, rotation=20, ha="right")
    max_val = float(np.nanmax(df[["W0_h", "W_t_h", "A_t_ai"]].to_numpy())) if not df.empty else 0.4
    ax.set_ylim(0, max(0.45, max_val * 1.2))
    ax.set_ylabel("Weight（权重）")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.22)


def _plot_subject_confidence(ax, conf_sub: pd.DataFrame, decision_round: Optional[int]) -> None:
    if not conf_sub.empty:
        conf_sub = conf_sub.sort_values("round_t")
        use_marker = "o" if len(conf_sub) <= 80 else None
        ax.plot(conf_sub["round_t"], conf_sub["Q_t_ai"], marker=use_marker, linewidth=1.7, label="Q_t_ai")

    if decision_round is not None and decision_round > 0:
        ax.axvline(decision_round, color="#7F8C8D", linestyle=":", linewidth=1.4, label="Decision Round")

    ax.set_title("AI Confidence Trace")
    ax.set_xlabel("Round t")
    ax.set_ylabel("Q_t_ai")
    ax.set_ylim(0.0, 1.05)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.25)


def _plot_subject_evaluation_heatmap(ax, eval_sub: pd.DataFrame):
    if eval_sub.empty:
        ax.set_title("Evaluation Heatmap (no data)")
        return None, None

    last_round = int(eval_sub["round_t"].max())
    eval_last = eval_sub[eval_sub["round_t"] == last_round]
    pivot = eval_last.pivot(index="option", columns="attribute", values="evaluation")
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns), rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))
    ax.set_title(f"Final Evaluation Heatmap (round {last_round})")
    return im, pivot


def _plot_subject_evaluation_alignment(ax, eval_align_sub: pd.DataFrame):
    ax.clear()
    ax.set_title("M_H vs M_AI Difference（评价差异）")
    needed = {"round_t", "option", "attribute", "difference"}
    if eval_align_sub.empty or not needed.issubset(eval_align_sub.columns):
        ax.axis("off")
        ax.text(0.02, 0.9, "evaluation_alignment_long.csv not found", va="top", fontsize=9.5)
        return None

    last_round = int(pd.to_numeric(eval_align_sub["round_t"], errors="coerce").max())
    df = eval_align_sub[pd.to_numeric(eval_align_sub["round_t"], errors="coerce") == last_round].copy()
    pivot = df.pivot(index="option", columns="attribute", values="difference")
    im = ax.imshow(pivot.to_numpy(dtype=float), aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > 0.45 else "black",
                )
    return im


def _plot_subject_narrative(
    ax,
    sid: int,
    pref_sub: pd.DataFrame,
    att_sub: pd.DataFrame,
    conf_sub: pd.DataFrame,
    eval_sub: pd.DataFrame,
    winner_option: Optional[str],
    decision_round: Optional[int],
    decision_reason: Optional[str],
) -> None:
    """
    Narrative Decision Path:
    AI signal -> Attention shift -> Evaluation update -> Preference accumulation -> Final decision
    """
    ax.clear()
    ax.axis("off")
    ax.set_title("Narrative Decision Path")

    q_mean = float(conf_sub["Q_t_ai"].mean()) if not conf_sub.empty else np.nan

    att_shift_text = "N/A"
    if not att_sub.empty:
        att_pivot = att_sub.pivot_table(index="round_t", columns="attribute", values="attention", aggfunc="mean").sort_index()
        if len(att_pivot) >= 2:
            delta = (att_pivot.iloc[-1] - att_pivot.iloc[0]).sort_values(ascending=False)
            top_inc = delta.index[0]
            top_dec = delta.index[-1]
            att_shift_text = f"{top_inc}↑ ({delta.iloc[0]:+.3f}), {top_dec}↓ ({delta.iloc[-1]:+.3f})"

    eval_text = "N/A"
    if winner_option and not eval_sub.empty:
        winner_eval = eval_sub[eval_sub["option"] == winner_option]
        if not winner_eval.empty:
            first_r = int(winner_eval["round_t"].min())
            last_r = int(winner_eval["round_t"].max())
            first_mean = float(winner_eval[winner_eval["round_t"] == first_r]["evaluation"].mean())
            last_mean = float(winner_eval[winner_eval["round_t"] == last_r]["evaluation"].mean())
            eval_text = f"{winner_option} mean eval: {first_mean:.3f} -> {last_mean:.3f}"

    pref_text = "N/A"
    if winner_option and not pref_sub.empty:
        winner_pref = pref_sub[pref_sub["option"] == winner_option].sort_values("round_t")
        if not winner_pref.empty:
            p0 = float(winner_pref.iloc[0]["preference"])
            p1 = float(winner_pref.iloc[-1]["preference"])
            pref_text = f"{winner_option} preference: {p0:.3f} -> {p1:.3f}"

    final_text = f"choice={winner_option or 'N/A'}, round={decision_round or 'N/A'}, reason={decision_reason or 'N/A'}"

    steps = [
        ("1) AI Signal", f"Mean Q_t_ai={q_mean:.3f}" if not np.isnan(q_mean) else "Mean Q_t_ai=N/A"),
        ("2) Attention Shift", att_shift_text),
        ("3) Evaluation Update", eval_text),
        ("4) Preference Accumulation", pref_text),
        ("5) Final Decision", final_text),
    ]

    ys = np.linspace(0.88, 0.12, len(steps))
    for i, ((title, body), y) in enumerate(zip(steps, ys)):
        ax.text(
            0.08,
            y,
            f"{title}\n{body}",
            va="center",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#BDC3C7"},
        )
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.11, ys[i + 1] + 0.06),
                xytext=(0.11, y - 0.06),
                arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#7F8C8D"},
            )


def _plot_population_final_choice(ax, choice_df: pd.DataFrame) -> None:
    ax.clear()
    if not choice_df.empty:
        ax.bar(choice_df["final_choice"].astype(str), choice_df["count"].astype(float), color="#2E86AB")
    ax.set_title("Final Choice Distribution")
    ax.set_xlabel("Option")
    ax.set_ylabel("Count")


def _plot_population_decision_round(ax, rd_df: pd.DataFrame) -> None:
    ax.clear()
    if not rd_df.empty:
        ax.bar(rd_df["decision_round"].astype(str), rd_df["count"].astype(float), color="#6A994E")
    ax.set_title("Decision Round Distribution")
    ax.set_xlabel("Decision Round")
    ax.set_ylabel("Count")


def _plot_population_attention_shift(ax, shift_df: pd.DataFrame) -> None:
    ax.clear()
    if not shift_df.empty:
        ax.bar(shift_df["attribute"].astype(str), shift_df["attention_shift"].astype(float), color="#F18F01")
    ax.set_title("Average Attention Shift")
    ax.set_xlabel("Attribute")
    ax.set_ylabel("W_final - W0")
    ax.tick_params(axis="x", rotation=25)


def _plot_rule_llm_comparison(ax, cmp_df: Optional[pd.DataFrame]) -> None:
    ax.clear()
    ax.set_title("Rule vs LLM Comparison (Reserved)")

    if cmp_df is None or cmp_df.empty:
        ax.axis("off")
        ax.text(
            0.02,
            0.9,
            "No paired Rule/LLM runs found.\n\n"
            "To enable this panel:\n"
            "1) run at least one RULE experiment\n"
            "2) run at least one LLM experiment\n"
            "3) keep outputs under same outputs/ root",
            va="top",
            fontsize=9.5,
        )
        return

    pivot = cmp_df.pivot(index="metric", columns="mode", values="value")
    metric_order = ["Mean Decision Round", "Threshold Hit Rate", "Avg Final Max Preference"]
    pivot = pivot.reindex(metric_order)

    x = np.arange(len(pivot.index))
    width = 0.35

    rule_vals = pivot["RULE"].to_numpy() if "RULE" in pivot.columns else np.zeros(len(x))
    llm_vals = pivot["LLM"].to_numpy() if "LLM" in pivot.columns else np.zeros(len(x))

    ax.bar(x - width / 2, rule_vals, width=width, label="RULE", color="#4C78A8")
    ax.bar(x + width / 2, llm_vals, width=width, label="LLM", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=20, ha="right")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def _plot_subject_mechanism_metrics(ax, mechanism_df: pd.DataFrame, sid: int) -> None:
    ax.clear()
    ax.set_title("Mechanism Metrics")
    if mechanism_df.empty or "subject_id" not in mechanism_df.columns:
        ax.axis("off")
        ax.text(0.02, 0.9, "mechanism_metrics.csv not found", va="top", fontsize=9.5)
        return

    row = mechanism_df[pd.to_numeric(mechanism_df["subject_id"], errors="coerce") == int(sid)]
    if row.empty:
        ax.axis("off")
        ax.text(0.02, 0.9, f"No mechanism metrics for subject_id={sid}", va="top", fontsize=9.5)
        return

    r = row.iloc[0]
    metrics = [
        ("attention_shift", "Attn Shift"),
        ("evaluation_revision", "Eval Rev"),
        ("preference_margin", "Pref Margin"),
        ("final_alignment_to_ai", "AI Align"),
        ("prior_certainty_score", "Prior Cert"),
    ]
    labels = [label for _, label in metrics]
    vals = [float(pd.to_numeric(pd.Series([r.get(key)]), errors="coerce").iloc[0]) for key, _ in metrics]
    vals = [0.0 if np.isnan(v) else v for v in vals]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    ax.bar(labels, vals, color=colors)
    ax.set_ylim(0.0, max(1.0, max(vals) * 1.15 if vals else 1.0))
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)

    prior_group = str(r.get("prior_group", ""))
    stability = r.get("decision_stability", np.nan)
    ax.text(
        0.02,
        0.96,
        f"prior_group={prior_group or 'N/A'} | decision_stability={stability}",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
    )


def _plot_population_mechanism_by_prior(ax, mechanism_df: pd.DataFrame) -> None:
    ax.clear()
    ax.set_title("Mechanism Metrics by Prior Group")
    needed = {"prior_group", "attention_shift", "evaluation_revision", "preference_margin"}
    if mechanism_df.empty or not needed.issubset(set(mechanism_df.columns)):
        ax.axis("off")
        ax.text(0.02, 0.9, "No prior-group mechanism data", va="top", fontsize=9.5)
        return

    df = mechanism_df.copy()
    df = df[df["prior_group"].notna()]
    if df.empty:
        ax.axis("off")
        ax.text(0.02, 0.9, "No prior_group values found", va="top", fontsize=9.5)
        return

    metric_keys = ["attention_shift", "evaluation_revision", "preference_margin"]
    for key in metric_keys:
        df[key] = pd.to_numeric(df[key], errors="coerce")
    summary = df.groupby("prior_group")[metric_keys].mean().reset_index()
    x = np.arange(len(summary["prior_group"]))
    width = 0.24
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for idx, key in enumerate(metric_keys):
        ax.bar(x + (idx - 1) * width, summary[key], width=width, label=key, color=colors[idx])
    ax.set_xticks(x)
    ax.set_xticklabels(summary["prior_group"].astype(str), rotation=10)
    ax.set_ylabel("Mean Value")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def _plot_population_prior_counts(ax, mechanism_df: pd.DataFrame) -> None:
    ax.clear()
    ax.set_title("Prior Group Distribution")
    if mechanism_df.empty or "prior_group" not in mechanism_df.columns:
        ax.axis("off")
        ax.text(0.02, 0.9, "No prior_group data", va="top", fontsize=9.5)
        return
    counts = mechanism_df["prior_group"].fillna("unknown").astype(str).value_counts().sort_index()
    ax.bar(counts.index, counts.values, color="#72B7B2")
    ax.set_ylabel("Subjects")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)


def run_visualization_workflow(output_dir: str | Path | None = None, subject_id: Optional[int] = None) -> None:
    """
    功能说明:
    启动可视化查看流程，支持两层可视化模式：
    - Subject View: 单被试机制轨迹（5张核心图）
    - Global View: 总体分布（3张核心图）+ Rule/LLM 对比预留接口
    """
    selected_dir: Optional[Path]
    if output_dir is None:
        selected_dir = _pick_directory_via_dialog(Path.cwd())
        if selected_dir is None:
            raise RuntimeError("No folder selected. Visualization cancelled.")
    else:
        selected_dir = Path(output_dir)

    viz_dir = _resolve_visualization_dir(selected_dir)
    run_dir = viz_dir.parent
    output_root = run_dir.parent

    tables = _load_viz_tables(viz_dir)
    final_results_df = _try_load_final_results(run_dir)
    mechanism_df = _try_load_mechanism_metrics(run_dir)
    decision_threshold = _try_load_decision_threshold(run_dir, default_value=0.85)
    run_profile_text = _try_load_run_profile_text(run_dir)
    run_profile_preview = _format_run_profile_preview(run_profile_text, max_lines=80, max_chars=5000)
    viz_dir_short = _format_path_for_panel(viz_dir)

    available_subjects = _extract_available_subject_ids(tables["preference"])
    has_subject_data = len(available_subjects) > 0
    if has_subject_data:
        sid = _choose_subject_id(tables["preference"], subject_id)
        current_idx = int(available_subjects.index(sid))
        total_subjects = len(available_subjects)
        print(f"Loaded {total_subjects} subjects. Initial subject_id={sid}")
    else:
        sid = -1
        current_idx = 0
        total_subjects = 0
        print("No subject trajectory data found in this run. Opening GLOBAL VIEW only.")

    choice_df = tables["choice_dist"]
    rd_df = tables["round_dist"]
    shift_path = viz_dir / "attribute_attention_shift.csv"
    shift_df = _safe_read_csv(shift_path, _VIZ_TABLE_SCHEMAS["attention_shift"])
    rule_llm_cmp_df = _try_build_rule_llm_comparison(output_root)

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])
    ax7 = fig.add_subplot(gs[2, 0])
    ax8 = fig.add_subplot(gs[2, 1])
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis("off")

    ax3_cbar = fig.add_axes([0.935, 0.64, 0.012, 0.24])

    state = {
        "idx": current_idx,
        "mode": "subject" if has_subject_data else "global",  # subject | global
        "status": "Ready",
        "updating_text": False,
        "colorbar": None,
        "render_count": 0,
        "has_subject_data": has_subject_data,
        "summary_text": "",
        "summary_scroll": 0,
        "summary_max_lines": 12,
    }
    subject_cache: Dict[int, Dict[str, pd.DataFrame]] = {}

    def _refresh_summary_panel(reset_scroll: bool = False) -> None:
        if reset_scroll:
            state["summary_scroll"] = 0
        max_offset = _draw_summary_panel(
            ax9,
            str(state.get("summary_text", "")),
            scroll_offset=int(state.get("summary_scroll", 0)),
            max_lines=int(state.get("summary_max_lines", 12)),
        )
        state["summary_scroll"] = int(np.clip(int(state.get("summary_scroll", 0)), 0, max_offset))

    def _set_axes_visibility(visible_axes: set) -> None:
        for ax in [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9]:
            ax.set_visible(ax in visible_axes)

    def _hide_colorbar() -> None:
        ax3_cbar.set_visible(False)

    def _update_colorbar(im) -> None:
        ax3_cbar.set_visible(True)
        if state["colorbar"] is None:
            state["colorbar"] = fig.colorbar(im, cax=ax3_cbar)
        else:
            state["colorbar"].update_normal(im)

    def _get_subject_tables_cached(sid_local: int) -> Dict[str, pd.DataFrame]:
        if sid_local not in subject_cache:
            subject_cache[sid_local] = _build_subject_tables(tables, sid_local)
        return subject_cache[sid_local]

    def _get_subject_meta(sid_local: int) -> Dict[str, object]:
        if final_results_df.empty:
            return {}
        row = final_results_df[final_results_df["subject_id"] == sid_local]
        if row.empty:
            return {}
        record = row.iloc[0].to_dict()
        return {
            "final_choice": str(record.get("final_choice", "")) if pd.notna(record.get("final_choice", np.nan)) else "",
            "decision_round": int(record.get("decision_round", 0)) if pd.notna(record.get("decision_round", np.nan)) else 0,
            "decision_reason": str(record.get("decision_reason", "")) if pd.notna(record.get("decision_reason", np.nan)) else "",
            "max_preference": float(record.get("max_preference", np.nan)) if pd.notna(record.get("max_preference", np.nan)) else np.nan,
            "prior_certainty_score": float(record.get("prior_certainty_score", np.nan))
            if pd.notna(record.get("prior_certainty_score", np.nan))
            else np.nan,
            "prior_group": str(record.get("prior_group", "")) if pd.notna(record.get("prior_group", np.nan)) else "",
        }

    def _render_subject() -> None:
        if not state["has_subject_data"]:
            state["status"] = "No subject trajectory data. Switched to GLOBAL VIEW."
            _set_mode("global", "Auto")
            return
        sid_local = int(available_subjects[state["idx"]])
        sub = _get_subject_tables_cached(sid_local)
        meta = _get_subject_meta(sid_local)
        if sub["pref"].empty:
            raise ValueError(f"No trajectory data for subject_id={sid_local}")

        state["render_count"] += 1
        _set_axes_visibility({ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9})

        decision_round = int(meta.get("decision_round", 0)) if meta else 0
        winner_option = str(meta.get("final_choice", "")) if meta else ""
        decision_reason = str(meta.get("decision_reason", "")) if meta else ""

        ax1.clear()
        _plot_subject_preference(
            ax1,
            pref_sub=sub["pref"],
            decision_round=decision_round if decision_round > 0 else None,
            decision_threshold=decision_threshold,
            winner_option=winner_option or None,
        )

        ax2.clear()
        _plot_subject_attention(ax2, sub["att"])

        ax3.clear()
        _plot_subject_confidence(ax3, sub["conf"], decision_round=decision_round if decision_round > 0 else None)

        ax4.clear()
        im, _ = _plot_subject_evaluation_heatmap(ax4, sub["eval"])
        if im is not None:
            _update_colorbar(im)
        else:
            _hide_colorbar()

        _plot_subject_narrative(
            ax5,
            sid=sid_local,
            pref_sub=sub["pref"],
            att_sub=sub["att"],
            conf_sub=sub["conf"],
            eval_sub=sub["eval"],
            winner_option=winner_option or None,
            decision_round=decision_round if decision_round > 0 else None,
            decision_reason=decision_reason or None,
        )

        _plot_subject_attention_alignment(ax6, sub["att_align"])
        _plot_subject_evaluation_alignment(ax7, sub["eval_align"])
        _plot_subject_mechanism_metrics(ax8, mechanism_df, sid_local)

        round_count = int(sub["pref"]["round_t"].nunique())
        prior_score = meta.get("prior_certainty_score", np.nan) if meta else np.nan
        prior_group = str(meta.get("prior_group", "")) if meta else ""
        prior_score_text = f"{prior_score:.3f}" if not np.isnan(prior_score) else "N/A"
        summary_text = (
            "SUBJECT VIEW（单样本视图）\n"
            f"Folder / Path（文件夹 / 路径）: {viz_dir_short}\n\n"
            f"Sample Index（样本序号）: {state['idx'] + 1} / {total_subjects}\n"
            f"Selected subject_id（当前被试ID）: {sid_local}\n"
            f"Decision threshold（决策阈值）: {decision_threshold:.2f}\n"
            f"Decision round（决策轮次）: {decision_round if decision_round > 0 else 'N/A'}\n"
            f"Rounds for this subject（该样本轮数）: {round_count}\n"
            f"Decision reason（停止原因）: {decision_reason or 'N/A'}\n"
            f"Prior group（先验分组）: {prior_group or 'N/A'}\n"
            f"Prior certainty（先验确定性）: {prior_score_text}\n"
            f"Status（状态）: {state['status']}\n"
            f"Render（渲染次数）: {state['render_count']} | Cache（缓存）: {len(subject_cache)}\n\n"
            "RUN PROFILE（运行配置）\n"
            f"{run_profile_preview}"
        )
        state["summary_text"] = summary_text
        _refresh_summary_panel(reset_scroll=True)

        state["updating_text"] = True
        idx_box.set_val(str(state["idx"] + 1))
        sid_box.set_val(str(sid_local))
        state["updating_text"] = False

        fig.canvas.draw_idle()

    def _render_global() -> None:
        state["render_count"] += 1
        _set_axes_visibility({ax1, ax2, ax3, ax4, ax5, ax6, ax9})
        _hide_colorbar()

        _plot_population_final_choice(ax1, choice_df)
        _plot_population_decision_round(ax2, rd_df)
        _plot_population_attention_shift(ax3, shift_df)
        _plot_rule_llm_comparison(ax4, rule_llm_cmp_df)
        _plot_population_mechanism_by_prior(ax5, mechanism_df)
        _plot_population_prior_counts(ax6, mechanism_df)

        prior_summary = "N/A"
        if not mechanism_df.empty and "prior_group" in mechanism_df.columns:
            prior_summary = ", ".join(
                f"{k}={v}" for k, v in mechanism_df["prior_group"].fillna("unknown").value_counts().to_dict().items()
        )
        summary_text = (
            "GLOBAL VIEW（全局视图）\n"
            f"Folder / Path（文件夹 / 路径）: {viz_dir_short}\n\n"
            f"Total subjects（总样本数）: {total_subjects}\n"
            f"Global max round（全局最大轮次）: {tables['viz_ready']['round_t'].max() if not tables['viz_ready'].empty else 'N/A'}\n"
            f"Current selected subject_id（当前被试ID）: "
            f"{available_subjects[state['idx']] if state['has_subject_data'] else 'N/A'}\n"
            f"Prior groups（先验分组）: {prior_summary}\n"
            f"Status（状态）: {state['status']}\n"
            f"Render（渲染次数）: {state['render_count']}\n\n"
            "RUN PROFILE（运行配置）\n"
            f"{run_profile_preview}"
        )
        state["summary_text"] = summary_text
        _refresh_summary_panel(reset_scroll=True)

        fig.canvas.draw_idle()

    def _render_current() -> None:
        if state["mode"] == "global":
            _render_global()
        else:
            _render_subject()

    def _set_mode(mode: str, source: str) -> None:
        if mode not in {"subject", "global"}:
            return
        if mode == "subject" and not state["has_subject_data"]:
            state["status"] = f"{source}: subject view unavailable (no subject trajectory data)"
            mode = "global"
        state["mode"] = mode
        state["status"] = f"{source}: switched to {mode.upper()} VIEW"
        _render_current()

    def _set_idx(new_idx: int, source: str) -> None:
        if not state["has_subject_data"]:
            state["status"] = f"{source}: no subject data to navigate."
            _render_current()
            return
        old_idx = int(state["idx"])
        state["idx"] = int(np.clip(new_idx, 0, total_subjects - 1))
        sid_local = int(available_subjects[state["idx"]])
        if state["idx"] == old_idx:
            state["status"] = f"{source}: already at sample #{state['idx'] + 1} (subject_id={sid_local})"
        else:
            state["status"] = f"{source}: moved to sample #{state['idx'] + 1} (subject_id={sid_local})"
        _render_current()

    def _go_by_index(*_args) -> None:
        if not state["has_subject_data"]:
            state["status"] = "No subject data to navigate."
            _render_current()
            return
        if state["updating_text"]:
            return
        raw = idx_box.text.strip()
        try:
            target = int(raw)
            if target < 1 or target > total_subjects:
                raise ValueError
        except Exception:
            state["status"] = f"Invalid sample index: {raw}. Valid range is 1..{total_subjects}."
            _render_current()
            return
        _set_idx(target - 1, "Go#")

    def _go_by_subject_id(*_args) -> None:
        if not state["has_subject_data"]:
            state["status"] = "No subject data to navigate."
            _render_current()
            return
        if state["updating_text"]:
            return
        raw = sid_box.text.strip()
        try:
            target_sid = int(raw)
        except Exception:
            state["status"] = f"Invalid subject_id input: {raw}."
            _render_current()
            return

        if target_sid not in available_subjects:
            state["status"] = f"subject_id={target_sid} not found."
            _render_current()
            return
        _set_idx(available_subjects.index(target_sid), "GoID")

    def _first(_event) -> None:
        _set_idx(0, "First")

    def _prev(_event) -> None:
        _set_idx(state["idx"] - 1, "Prev")

    def _next(_event) -> None:
        _set_idx(state["idx"] + 1, "Next")

    def _last(_event) -> None:
        _set_idx(total_subjects - 1, "Last")

    def _random(_event) -> None:
        if not state["has_subject_data"]:
            state["status"] = "No subject data to navigate."
            _render_current()
            return
        target = int(np.random.randint(0, total_subjects))
        _set_idx(target, "Random")

    def _mode_subject(_event) -> None:
        _set_mode("subject", "ModeBtn")

    def _mode_global(_event) -> None:
        _set_mode("global", "ModeBtn")

    def _on_key(event) -> None:
        if event.key in {"g"}:
            _set_mode("global", "Key")
        elif event.key in {"s"}:
            _set_mode("subject", "Key")
        elif event.key in {"right", "d", "n"}:
            _next(None)
        elif event.key in {"left", "a", "p"}:
            _prev(None)
        elif event.key in {"home"}:
            _first(None)
        elif event.key in {"end"}:
            _last(None)

    def _on_scroll(event) -> None:
        if event.inaxes is not ax9:
            return
        step = -int(np.sign(event.step)) if getattr(event, "step", 0) else 0
        if step == 0:
            return
        state["summary_scroll"] = int(state.get("summary_scroll", 0)) + step
        _refresh_summary_panel(reset_scroll=False)
        fig.canvas.draw_idle()

    # 顶部模式按钮
    ax_btn_mode_subject = fig.add_axes([0.06, 0.945, 0.10, 0.035])
    ax_btn_mode_global = fig.add_axes([0.17, 0.945, 0.10, 0.035])
    btn_mode_subject = Button(ax_btn_mode_subject, "Subject View")
    btn_mode_global = Button(ax_btn_mode_global, "Global View")
    btn_mode_subject.on_clicked(_mode_subject)
    btn_mode_global.on_clicked(_mode_global)

    # 底部导航控件
    ax_btn_first = fig.add_axes([0.06, 0.01, 0.07, 0.04])
    ax_btn_prev = fig.add_axes([0.14, 0.01, 0.07, 0.04])
    ax_btn_next = fig.add_axes([0.22, 0.01, 0.07, 0.04])
    ax_btn_last = fig.add_axes([0.30, 0.01, 0.07, 0.04])
    ax_btn_rand = fig.add_axes([0.38, 0.01, 0.08, 0.04])
    ax_idx_box = fig.add_axes([0.49, 0.01, 0.12, 0.04])
    ax_btn_go_idx = fig.add_axes([0.62, 0.01, 0.06, 0.04])
    ax_sid_box = fig.add_axes([0.71, 0.01, 0.12, 0.04])
    ax_btn_go_sid = fig.add_axes([0.84, 0.01, 0.08, 0.04])

    btn_first = Button(ax_btn_first, "First")
    btn_prev = Button(ax_btn_prev, "Prev")
    btn_next = Button(ax_btn_next, "Next")
    btn_last = Button(ax_btn_last, "Last")
    btn_rand = Button(ax_btn_rand, "Random")
    idx_box = TextBox(ax_idx_box, "Sample #", initial=str(current_idx + 1 if has_subject_data else 0))
    btn_go_idx = Button(ax_btn_go_idx, "Go#")
    sid_box = TextBox(ax_sid_box, "subject_id", initial=str(sid if has_subject_data else "N/A"))
    btn_go_sid = Button(ax_btn_go_sid, "GoID")

    btn_first.on_clicked(_first)
    btn_prev.on_clicked(_prev)
    btn_next.on_clicked(_next)
    btn_last.on_clicked(_last)
    btn_rand.on_clicked(_random)
    btn_go_idx.on_clicked(_go_by_index)
    btn_go_sid.on_clicked(_go_by_subject_id)
    idx_box.on_submit(_go_by_index)
    sid_box.on_submit(_go_by_subject_id)
    fig.canvas.mpl_connect("key_press_event", _on_key)
    fig.canvas.mpl_connect("scroll_event", _on_scroll)

    def _apply_adaptive_layout(_event=None) -> None:
        width, height = fig.get_size_inches()
        compact = (width / max(height, 1e-9)) < 1.35 or width < 13.0

        if compact:
            left, gap_x, col_w = 0.055, 0.045, 0.41
            xs = [left, left + col_w + gap_x]
            ys = [0.79, 0.625, 0.46, 0.295]
            h = 0.125
            state["summary_max_lines"] = 9
        else:
            left, gap_x, col_w = 0.040, 0.022, 0.215
            xs = [left, left + col_w + gap_x, left + 2 * (col_w + gap_x), left + 3 * (col_w + gap_x)]
            ys = [0.69, 0.425]
            h = 0.205
            state["summary_max_lines"] = 14

        plot_axes = [ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8]
        if compact:
            positions = [
                [xs[0], ys[0], col_w, h],
                [xs[1], ys[0], col_w, h],
                [xs[0], ys[1], col_w, h],
                [xs[1], ys[1], col_w, h],
                [xs[0], ys[2], col_w, h],
                [xs[1], ys[2], col_w, h],
                [xs[0], ys[3], col_w, h],
                [xs[1], ys[3], col_w, h],
            ]
            ax9.set_position([0.055, 0.060, 0.865, 0.205])
        else:
            positions = [
                [xs[0], ys[0], col_w, h],
                [xs[1], ys[0], col_w, h],
                [xs[2], ys[0], col_w, h],
                [xs[3], ys[0], col_w, h],
                [xs[0], ys[1], col_w, h],
                [xs[1], ys[1], col_w, h],
                [xs[2], ys[1], col_w, h],
                [xs[3], ys[1], col_w, h],
            ]
            ax9.set_position([0.045, 0.060, 0.790, 0.265])

        for ax, pos in zip(plot_axes, positions):
            ax.set_position(pos)

        if state.get("summary_text"):
            _refresh_summary_panel(reset_scroll=False)

        heatmap_box = ax4.get_position()
        ax3_cbar.set_position([heatmap_box.x1 + 0.006, heatmap_box.y0, 0.010, heatmap_box.height])

        top_y = 0.958
        ax_btn_mode_subject.set_position([0.045, top_y, 0.105, 0.030])
        ax_btn_mode_global.set_position([0.158, top_y, 0.105, 0.030])

        bottom_y = 0.012
        nav_h = 0.030
        nav_positions = [
            [0.045, bottom_y, 0.055, nav_h],
            [0.105, bottom_y, 0.055, nav_h],
            [0.165, bottom_y, 0.055, nav_h],
            [0.225, bottom_y, 0.055, nav_h],
            [0.285, bottom_y, 0.065, nav_h],
            [0.375, bottom_y, 0.110, nav_h],
            [0.495, bottom_y, 0.050, nav_h],
            [0.575, bottom_y, 0.120, nav_h],
            [0.705, bottom_y, 0.060, nav_h],
        ]
        for ctrl_ax, pos in zip(
            [
                ax_btn_first,
                ax_btn_prev,
                ax_btn_next,
                ax_btn_last,
                ax_btn_rand,
                ax_idx_box,
                ax_btn_go_idx,
                ax_sid_box,
                ax_btn_go_sid,
            ],
            nav_positions,
        ):
            ctrl_ax.set_position(pos)

        fig.subplots_adjust(left=0.04, right=0.95, bottom=0.08, top=0.92)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("resize_event", _apply_adaptive_layout)

    _apply_adaptive_layout()
    _render_current()
    fig.suptitle("DFT + AI Simulation Visualization Dashboard", fontsize=15)
    plt.show()
