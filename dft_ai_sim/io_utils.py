from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _as_json(value) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(value, ensure_ascii=False)


def _flatten_step_state(step: Dict[str, object]) -> Dict[str, object]:
    row: Dict[str, object] = {
        "subject_id": step["subject_id"],
        "experiment_mode": step.get("experiment_mode", ""),
        "scenario_name": step.get("scenario_name", ""),
        "prior_certainty_score": step.get("prior_certainty_score", np.nan),
        "prior_group": step.get("prior_group", ""),
        "round_t": step["round_t"],
        "Q_t_ai": step["Q_t_ai"],
        "decision_flag": step["decision_flag"],
        "winner_option": step["winner_option"],
        "max_preference_current": step.get("max_preference_current", np.nan),
        "human_dominance_strength": step.get("human_dominance_strength", np.nan),
        "ai_dominance_strength": step.get("ai_dominance_strength", np.nan),
        "C": _as_json(step["C"]),
        "W0_h": _as_json(step["W0_h"]),
        "M0_h": _as_json(step.get("M0_h", np.nan)),
        "W_t_h": _as_json(step["W_t_h"]),
        "M_t_h": _as_json(step["M_t_h"]),
        "P_t_h": _as_json(step["P_t_h"]),
        "U_t_h": _as_json(step["U_t_h"]),
        "A_t_ai": _as_json(step["A_t_ai"]),
        "M_t_ai": _as_json(step["M_t_ai"]),
        "S_t_h": _as_json(step["S_t_h"]),
        "V_t_h": _as_json(step["V_t_h"]),
        "epsilon_t": _as_json(step["epsilon_t"]),
    }

    attrs: List[str] = step["attribute_names"]
    options: List[str] = step["option_names"]

    w_t = np.asarray(step["W_t_h"], dtype=float)
    w0 = np.asarray(step["W0_h"], dtype=float)
    a_t = np.asarray(step["A_t_ai"], dtype=float)
    p_t = np.asarray(step["P_t_h"], dtype=float)
    m_t = np.asarray(step["M_t_h"], dtype=float)
    u_t = np.asarray(step["U_t_h"], dtype=float)

    for k, attr in enumerate(attrs):
        row[f"W_t_h_{attr}"] = float(w_t[k])
        row[f"W0_h_{attr}"] = float(w0[k])
        row[f"A_t_ai_{attr}"] = float(a_t[k])

    for i, option in enumerate(options):
        row[f"P_t_h_{option}"] = float(p_t[i])
        for k, attr in enumerate(attrs):
            row[f"M_t_h_{option}_{attr}"] = float(m_t[i, k])
            row[f"U_t_h_{option}_{attr}"] = float(u_t[i, k])

    return row


def _flatten_ai_log(log: Dict[str, object]) -> Dict[str, object]:
    row = {
        "subject_id": log["subject_id"],
        "experiment_mode": log.get("experiment_mode", ""),
        "prior_certainty_score": log.get("prior_certainty_score", np.nan),
        "prior_group": log.get("prior_group", ""),
        "round_t": log["round_t"],
        "Q_t_ai": log["Q_t_ai"],
        "A_t_ai": _as_json(log["A_t_ai"]),
        "M_t_ai": _as_json(log["M_t_ai"]),
        "provider": log.get("provider", ""),
        "model": log.get("model", ""),
        "mode": log.get("mode", ""),
        "prompt_version": log.get("prompt_version", ""),
        "fallback_used": bool(log.get("fallback_used", False)),
    }

    attrs = log["attribute_names"]
    options = log["option_names"]
    a_t = np.asarray(log["A_t_ai"], dtype=float)
    m_t = np.asarray(log["M_t_ai"], dtype=float)

    for k, attr in enumerate(attrs):
        row[f"A_t_ai_{attr}"] = float(a_t[k])

    for i, option in enumerate(options):
        for k, attr in enumerate(attrs):
            row[f"M_t_ai_{option}_{attr}"] = float(m_t[i, k])

    return row


def _build_trajectory_long_rows(trajectory_logs: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    for step in trajectory_logs:
        sid = step["subject_id"]
        mode = step.get("experiment_mode", "")
        prior_score = step.get("prior_certainty_score", np.nan)
        prior_group = step.get("prior_group", "")
        round_t = step["round_t"]
        attrs = step["attribute_names"]
        options = step["option_names"]

        w0 = np.asarray(step["W0_h"], dtype=float)
        w = np.asarray(step["W_t_h"], dtype=float)
        a = np.asarray(step["A_t_ai"], dtype=float)
        p = np.asarray(step["P_t_h"], dtype=float)
        v = np.asarray(step["V_t_h"], dtype=float)
        e = np.asarray(step["epsilon_t"], dtype=float)
        m_h = np.asarray(step["M_t_h"], dtype=float)
        m_ai = np.asarray(step["M_t_ai"], dtype=float)
        u = np.asarray(step["U_t_h"], dtype=float)

        for k, attr in enumerate(attrs):
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "attention",
                    "option": "",
                    "attribute": attr,
                    "metric": "W0_h",
                    "value": float(w0[k]),
                }
            )
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "attention",
                    "option": "",
                    "attribute": attr,
                    "metric": "W_t_h",
                    "value": float(w[k]),
                }
            )
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "ai_attention",
                    "option": "",
                    "attribute": attr,
                    "metric": "A_t_ai",
                    "value": float(a[k]),
                }
            )

        for i, opt in enumerate(options):
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "preference",
                    "option": opt,
                    "attribute": "",
                    "metric": "P_t_h",
                    "value": float(p[i]),
                }
            )
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "valence",
                    "option": opt,
                    "attribute": "",
                    "metric": "V_t_h",
                    "value": float(v[i]),
                }
            )
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "noise",
                    "option": opt,
                    "attribute": "",
                    "metric": "epsilon_t",
                    "value": float(e[i]),
                }
            )

            for k, attr in enumerate(attrs):
                rows.append(
                    {
                        "subject_id": sid,
                        "experiment_mode": mode,
                        "prior_certainty_score": prior_score,
                        "prior_group": prior_group,
                        "round_t": round_t,
                        "layer": "evaluation",
                        "option": opt,
                        "attribute": attr,
                        "metric": "M_t_h",
                        "value": float(m_h[i, k]),
                    }
                )
                rows.append(
                    {
                        "subject_id": sid,
                        "experiment_mode": mode,
                        "prior_certainty_score": prior_score,
                        "prior_group": prior_group,
                        "round_t": round_t,
                        "layer": "evaluation_ref",
                        "option": opt,
                        "attribute": attr,
                        "metric": "M_t_ai",
                        "value": float(m_ai[i, k]),
                    }
                )
                rows.append(
                    {
                        "subject_id": sid,
                        "experiment_mode": mode,
                        "prior_certainty_score": prior_score,
                        "prior_group": prior_group,
                        "round_t": round_t,
                        "layer": "uncertainty",
                        "option": opt,
                        "attribute": attr,
                        "metric": "U_t_h",
                        "value": float(u[i, k]),
                    }
                )

        for metric in ["Q_t_ai"]:
            rows.append(
                {
                    "subject_id": sid,
                    "experiment_mode": mode,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "layer": "ai_scalar",
                    "option": "",
                    "attribute": "",
                    "metric": metric,
                    "value": float(step[metric]),
                }
            )

    return rows


def log_step_state(log_buffer: List[Dict[str, object]], step_state: Dict[str, object]) -> None:
    """
    功能说明:
    将单轮状态写入内存日志缓冲区。

    输入参数说明:
    - log_buffer: list，用于累积日志。
    - step_state: 当前轮状态字典。

    输出说明:
    - 无，原地追加。

    核心逻辑说明:
    - 保留原始数组结构，后续保存阶段再扁平化。
    - 这样既保留研究可追溯性，也兼容可视化导出。
    """
    copied = {}
    for k, v in step_state.items():
        if isinstance(v, np.ndarray):
            copied[k] = v.copy()
        else:
            copied[k] = v
    log_buffer.append(copied)


def save_final_results(final_results: Iterable[Dict[str, object]], output_dir: str | Path) -> Path:
    """保存最终决策结果表 final_results.csv。"""
    target_dir = _ensure_dir(Path(output_dir) / "final_results")
    path = target_dir / "final_results.csv"
    pd.DataFrame(list(final_results)).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_trajectory_logs(trajectory_logs: Iterable[Dict[str, object]], output_dir: str | Path) -> Path:
    """保存逐轮轨迹日志宽表 trajectory_logs.csv。"""
    target_dir = _ensure_dir(Path(output_dir) / "trajectory_logs")
    path = target_dir / "trajectory_logs.csv"
    flat_rows = [_flatten_step_state(step) for step in trajectory_logs]
    pd.DataFrame(flat_rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_trajectory_logs_long(trajectory_logs: Iterable[Dict[str, object]], output_dir: str | Path) -> Path:
    """保存逐轮轨迹日志长表 trajectory_logs_long.csv。"""
    target_dir = _ensure_dir(Path(output_dir) / "trajectory_logs")
    path = target_dir / "trajectory_logs_long.csv"
    rows = _build_trajectory_long_rows(trajectory_logs)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_ai_logs(ai_logs: Iterable[Dict[str, object]], output_dir: str | Path) -> Path:
    """保存 AI 每轮输出日志 ai_logs.csv。"""
    target_dir = _ensure_dir(Path(output_dir) / "ai_logs")
    path = target_dir / "ai_logs.csv"

    flat_rows = [_flatten_ai_log(log) for log in ai_logs]
    pd.DataFrame(flat_rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_llm_audit_logs(ai_logs: Iterable[Dict[str, object]], output_dir: str | Path) -> Path:
    """保存 LLM 审计日志 llm_audit_logs.csv。"""
    target_dir = _ensure_dir(Path(output_dir) / "ai_logs")
    path = target_dir / "llm_audit_logs.csv"

    rows: List[Dict[str, object]] = []
    for log in ai_logs:
        audit = log.get("llm_audit", {})
        if not isinstance(audit, dict):
            continue

        for signal_name in ["attribute_salience", "option_scores", "confidence"]:
            item = audit.get(signal_name, {})
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "subject_id": log.get("subject_id"),
                    "round_t": log.get("round_t"),
                    "provider": log.get("provider", ""),
                    "model": log.get("model", ""),
                    "mode": log.get("mode", ""),
                    "prompt_version": log.get("prompt_version", ""),
                    "fallback_used": bool(log.get("fallback_used", False)),
                    "signal": signal_name,
                    "prompt_file": item.get("prompt_file", ""),
                    "attempt": item.get("attempt", np.nan),
                    "prompt_text": item.get("prompt_text", ""),
                    "raw_text": item.get("raw_text", ""),
                    "token_usage": _as_json(item.get("token_usage", {})),
                    "fallback_reason": audit.get("fallback_reason", ""),
                }
            )

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_validation_reports(trajectory_logs: Iterable[Dict[str, object]], output_dir: str | Path) -> Dict[str, Path]:
    """
    生成并保存约束一致性校验报告。

    报告内容：
    - step_validation.csv：每步约束检查
    - validation_summary.csv：总体通过率与违规计数
    """
    target_dir = _ensure_dir(Path(output_dir) / "validation")

    step_rows: List[Dict[str, object]] = []
    for step in trajectory_logs:
        w = np.asarray(step["W_t_h"], dtype=float)
        m = np.asarray(step["M_t_h"], dtype=float)
        u = np.asarray(step["U_t_h"], dtype=float)

        q = float(step["Q_t_ai"])

        row = {
            "subject_id": step["subject_id"],
            "round_t": step["round_t"],
            "attention_sum": float(w.sum()),
            "attention_sum_ok": abs(float(w.sum()) - 1.0) <= 1e-6,
            "attention_nonnegative_ok": bool((w >= -1e-12).all()),
            "evaluation_range_ok": bool(((m >= -1e-12) & (m <= 1.0 + 1e-12)).all()),
            "uncertainty_range_ok": bool(((u >= -1e-12) & (u <= 1.0 + 1e-12)).all()),
            "q_range_ok": bool(0.0 - 1e-12 <= q <= 1.0 + 1e-12),
        }
        row["all_checks_ok"] = bool(
            row["attention_sum_ok"]
            and row["attention_nonnegative_ok"]
            and row["evaluation_range_ok"]
            and row["uncertainty_range_ok"]
            and row["q_range_ok"]
        )
        step_rows.append(row)

    step_df = pd.DataFrame(step_rows)
    step_path = target_dir / "step_validation.csv"
    step_df.to_csv(step_path, index=False, encoding="utf-8-sig")

    if step_df.empty:
        summary_df = pd.DataFrame(
            [
                {
                    "num_steps": 0,
                    "all_checks_pass_rate": np.nan,
                    "attention_sum_fail_count": 0,
                    "attention_nonnegative_fail_count": 0,
                    "evaluation_range_fail_count": 0,
                    "uncertainty_range_fail_count": 0,
                    "q_range_fail_count": 0,
                }
            ]
        )
    else:
        summary_df = pd.DataFrame(
            [
                {
                    "num_steps": int(len(step_df)),
                    "all_checks_pass_rate": float(step_df["all_checks_ok"].mean()),
                    "attention_sum_fail_count": int((~step_df["attention_sum_ok"]).sum()),
                    "attention_nonnegative_fail_count": int((~step_df["attention_nonnegative_ok"]).sum()),
                    "evaluation_range_fail_count": int((~step_df["evaluation_range_ok"]).sum()),
                    "uncertainty_range_fail_count": int((~step_df["uncertainty_range_ok"]).sum()),
                    "q_range_fail_count": int((~step_df["q_range_ok"]).sum()),
                }
            ]
        )

    summary_path = target_dir / "validation_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return {
        "validation_step": step_path,
        "validation_summary": summary_path,
    }


def save_ablation_summary(
    final_results: Iterable[Dict[str, object]],
    trajectory_logs: Iterable[Dict[str, object]],
    ai_logs: Iterable[Dict[str, object]],
    config,
    output_dir: str | Path,
) -> Path:
    """保存本次运行的模式摘要（用于后续 rule vs llm 对照）。"""
    target_dir = _ensure_dir(Path(output_dir) / "analysis")
    path = target_dir / "ablation_summary.csv"

    final_df = pd.DataFrame(list(final_results))
    traj_df = pd.DataFrame(list(trajectory_logs))
    ai_df = pd.DataFrame(list(ai_logs))

    if final_df.empty:
        summary = {
            "ai_mode": getattr(config, "ai_mode", "rule"),
            "experiment_mode": getattr(config, "experiment_mode", "full_ai"),
            "llm_provider": getattr(config, "llm_provider", ""),
            "num_subjects": 0,
            "mean_decision_round": np.nan,
            "threshold_hit_rate": np.nan,
            "max_round_hit_rate": np.nan,
            "error_count": 0,
            "avg_final_max_preference": np.nan,
            "fallback_used_rate": np.nan,
        }
    else:
        decision_round = pd.to_numeric(final_df.get("decision_round"), errors="coerce")
        decision_reason = final_df.get("decision_reason", pd.Series([], dtype=str)).astype(str)
        summary = {
            "ai_mode": getattr(config, "ai_mode", "rule"),
            "experiment_mode": getattr(config, "experiment_mode", "full_ai"),
            "llm_provider": getattr(config, "llm_provider", ""),
            "num_subjects": int(final_df["subject_id"].nunique()),
            "mean_decision_round": float(decision_round.mean()),
            "threshold_hit_rate": float((decision_reason == "threshold_reached").mean()),
            "max_round_hit_rate": float((decision_reason == "max_rounds_reached").mean()),
            "error_count": int((final_df.get("final_choice", "") == "ERROR").sum()),
            "avg_final_max_preference": float(pd.to_numeric(final_df.get("max_preference"), errors="coerce").mean()),
            "fallback_used_rate": float(ai_df.get("fallback_used", pd.Series([], dtype=bool)).mean())
            if not ai_df.empty and "fallback_used" in ai_df.columns
            else np.nan,
            "num_round_rows": int(len(traj_df)),
        }

    pd.DataFrame([summary]).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return np.nan
    return float(np.dot(a, b) / denom)


def _compute_decision_stability(p_series: List[np.ndarray], last_n: int = 5) -> Dict[str, object]:
    if not p_series:
        return {"decision_stability": np.nan, "top_option_switch_count_last_n": np.nan}
    n = min(last_n, len(p_series))
    tail = p_series[-n:]
    tops = [int(np.argmax(np.asarray(p, dtype=float))) for p in tail]
    switch_count = 0
    for i in range(1, len(tops)):
        if tops[i] != tops[i - 1]:
            switch_count += 1
    return {
        "decision_stability": 1 if switch_count == 0 else 0,
        "top_option_switch_count_last_n": int(switch_count),
    }


def save_mechanism_metrics(
    final_results: Iterable[Dict[str, object]],
    trajectory_logs: Iterable[Dict[str, object]],
    output_dir: str | Path,
) -> Path:
    """
    保存机制解释指标：analysis/mechanism_metrics.csv
    说明：该文件属于 Auxiliary Analytics，不进入DFT主方程。
    """
    target_dir = _ensure_dir(Path(output_dir) / "analysis")
    path = target_dir / "mechanism_metrics.csv"

    final_map = {int(row.get("subject_id")): row for row in list(final_results)}
    traj_by_sid: Dict[int, List[Dict[str, object]]] = {}
    for step in trajectory_logs:
        sid = int(step["subject_id"])
        traj_by_sid.setdefault(sid, []).append(step)

    rows: List[Dict[str, object]] = []
    for sid, steps in traj_by_sid.items():
        steps = sorted(steps, key=lambda x: int(x.get("round_t", 0)))
        if not steps:
            continue
        first = steps[0]
        last = steps[-1]

        mode = str(last.get("experiment_mode", ""))
        w0 = np.asarray(first["W0_h"], dtype=float)
        w_final = np.asarray(last["W_t_h"], dtype=float)
        m0 = np.asarray(first.get("M0_h", first["M_t_h"]), dtype=float)
        m_final = np.asarray(last["M_t_h"], dtype=float)
        m_ai_final = np.asarray(last.get("M_t_ai", np.nan), dtype=float)

        attention_shift = float(np.linalg.norm(w_final - w0))
        eval_revision = float(np.linalg.norm(m_final - m0))

        cum_att = 0.0
        prev_w = w0
        for step in steps:
            cur_w = np.asarray(step["W_t_h"], dtype=float)
            cum_att += float(np.linalg.norm(cur_w - prev_w))
            prev_w = cur_w

        cum_eval = 0.0
        prev_m = m0
        for step in steps:
            cur_m = np.asarray(step["M_t_h"], dtype=float)
            cum_eval += float(np.linalg.norm(cur_m - prev_m))
            prev_m = cur_m

        p_final = np.asarray(last["P_t_h"], dtype=float)
        if len(p_final) >= 2:
            sorted_pref = np.sort(p_final)
            pref_margin = float(sorted_pref[-1] - sorted_pref[-2])
        else:
            pref_margin = float(p_final[0]) if len(p_final) == 1 else np.nan

        if mode == "human_only":
            alignment = np.nan
        else:
            alignment = _cosine_similarity(m_final, m_ai_final)

        stability = _compute_decision_stability(
            [np.asarray(step["P_t_h"], dtype=float) for step in steps],
            last_n=min(5, len(steps)),
        )

        final_row = final_map.get(sid, {})
        rows.append(
            {
                "subject_id": sid,
                "experiment_mode": mode,
                "scenario_name": last.get("scenario_name", final_row.get("scenario_name", "")),
                "prior_certainty_score": final_row.get(
                    "prior_certainty_score", last.get("prior_certainty_score", np.nan)
                ),
                "prior_group": final_row.get("prior_group", last.get("prior_group", "")),
                "final_choice": final_row.get("final_choice", ""),
                "decision_round": final_row.get("decision_round", np.nan),
                "attention_shift": attention_shift,
                "cumulative_attention_shift": cum_att,
                "evaluation_revision": eval_revision,
                "cumulative_evaluation_revision": cum_eval,
                "preference_margin": pref_margin,
                "final_alignment_to_ai": alignment,
                "decision_stability": stability["decision_stability"],
                "top_option_switch_count_last_n": stability["top_option_switch_count_last_n"],
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_autonomy_metrics(
    trajectory_logs: Iterable[Dict[str, object]],
    output_dir: str | Path,
) -> Path:
    """
    Save autonomy-compression indicators by subject-round.

    AAC/EAC/HSR are auxiliary analytics. They explain whether AI references
    align with human attention/evaluation states; they never enter DFT updates.
    """
    target_dir = _ensure_dir(Path(output_dir) / "analysis")
    path = target_dir / "autonomy_metrics.csv"
    rows: List[Dict[str, object]] = []

    for step in trajectory_logs:
        w_t = np.asarray(step["W_t_h"], dtype=float)
        a_ai = np.asarray(step.get("A_t_ai", np.nan), dtype=float)
        m_t = np.asarray(step["M_t_h"], dtype=float)
        m0 = np.asarray(step.get("M0_h", m_t), dtype=float)
        m_ai = np.asarray(step.get("M_t_ai", np.nan), dtype=float)
        rows.append(
            {
                "subject_id": step["subject_id"],
                "round_t": step["round_t"],
                "experiment_mode": step.get("experiment_mode", ""),
                "scenario_name": step.get("scenario_name", ""),
                "prior_certainty_score": step.get("prior_certainty_score", np.nan),
                "prior_group": step.get("prior_group", ""),
                "AAC": _cosine_similarity(w_t, a_ai),
                "EAC": _cosine_similarity(m_t, m_ai),
                "HSR": _cosine_similarity(m_t, m0),
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def save_path_dependence_metrics(
    final_results: Iterable[Dict[str, object]],
    trajectory_logs: Iterable[Dict[str, object]],
    output_dir: str | Path,
) -> Path:
    """
    Save path-dependence / lock-in indicators.

    These metrics are designed for ISR/OS-style mechanism interpretation:
    they quantify whether early top preferences persist into final choices.
    """
    target_dir = _ensure_dir(Path(output_dir) / "analysis")
    path = target_dir / "path_dependence_metrics.csv"
    final_map = {int(row.get("subject_id")): row for row in list(final_results)}
    traj_by_sid: Dict[int, List[Dict[str, object]]] = {}
    for step in trajectory_logs:
        sid = int(step["subject_id"])
        traj_by_sid.setdefault(sid, []).append(step)

    rows: List[Dict[str, object]] = []
    for sid, steps in traj_by_sid.items():
        steps = sorted(steps, key=lambda x: int(x.get("round_t", 0)))
        if not steps:
            continue
        option_names = list(steps[-1].get("option_names", []))
        top_indices = [int(np.argmax(np.asarray(step["P_t_h"], dtype=float))) for step in steps]
        top_options = [option_names[i] if i < len(option_names) else str(i) for i in top_indices]
        switch_count = int(sum(1 for i in range(1, len(top_options)) if top_options[i] != top_options[i - 1]))

        final_choice = str(final_map.get(sid, {}).get("final_choice", top_options[-1]))
        early_window = min(3, len(top_options))
        early_top = top_options[early_window - 1]
        early_alignment = 1 if early_top == final_choice else 0

        try:
            first_final_idx = top_options.index(final_choice)
            tail = top_options[first_final_idx:]
            lock_in_rate = float(sum(1 for opt in tail if opt == final_choice) / max(1, len(tail)))
        except ValueError:
            lock_in_rate = 0.0

        rows.append(
            {
                "subject_id": sid,
                "experiment_mode": steps[-1].get("experiment_mode", ""),
                "scenario_name": steps[-1].get("scenario_name", ""),
                "prior_certainty_score": steps[-1].get("prior_certainty_score", np.nan),
                "prior_group": steps[-1].get("prior_group", ""),
                "final_choice": final_choice,
                "early_round_top_option": early_top,
                "early_alignment_rate": early_alignment,
                "preference_lock_in_rate": lock_in_rate,
                "top_option_switch_count": switch_count,
                "total_rounds": len(steps),
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def generate_mechanism_summary_tables(
    output_dir: str | Path,
) -> Dict[str, Path]:
    """
    Generate grouped summary tables for publication-style analysis.

    Outputs:
    - experiment_mode_summary.csv
    - prior_group_summary.csv
    - scenario_summary.csv
    """
    root = Path(output_dir)
    analysis_dir = _ensure_dir(root / "analysis")
    final_path = root / "final_results" / "final_results.csv"
    mechanism_path = analysis_dir / "mechanism_metrics.csv"
    autonomy_path = analysis_dir / "autonomy_metrics.csv"
    path_dep_path = analysis_dir / "path_dependence_metrics.csv"

    final_df = pd.read_csv(final_path) if final_path.exists() else pd.DataFrame()
    mechanism_df = pd.read_csv(mechanism_path) if mechanism_path.exists() else pd.DataFrame()
    autonomy_df = pd.read_csv(autonomy_path) if autonomy_path.exists() else pd.DataFrame()
    path_df = pd.read_csv(path_dep_path) if path_dep_path.exists() else pd.DataFrame()

    if not autonomy_df.empty:
        autonomy_subject = autonomy_df.groupby("subject_id", as_index=False)[["AAC", "EAC", "HSR"]].mean()
    else:
        autonomy_subject = pd.DataFrame(columns=["subject_id", "AAC", "EAC", "HSR"])

    merged = mechanism_df.copy()
    if not merged.empty and not autonomy_subject.empty:
        merged = merged.merge(autonomy_subject, on="subject_id", how="left")
    if not merged.empty and not path_df.empty:
        merged = merged.merge(
            path_df[
                [
                    "subject_id",
                    "early_alignment_rate",
                    "preference_lock_in_rate",
                    "top_option_switch_count",
                ]
            ],
            on="subject_id",
            how="left",
        )
    if not merged.empty and "scenario_name" not in merged.columns:
        if "scenario_name" in final_df.columns:
            merged = merged.merge(final_df[["subject_id", "scenario_name"]], on="subject_id", how="left")
        else:
            merged["scenario_name"] = ""

    metric_cols = [
        "attention_shift",
        "evaluation_revision",
        "AAC",
        "EAC",
        "HSR",
        "decision_round",
        "preference_margin",
        "early_alignment_rate",
        "preference_lock_in_rate",
        "top_option_switch_count",
    ]

    def _summary(group_col: str) -> pd.DataFrame:
        if merged.empty or group_col not in merged.columns:
            return pd.DataFrame(columns=[group_col, "num_subjects"] + [f"mean_{c}" for c in metric_cols])
        valid_cols = [c for c in metric_cols if c in merged.columns]
        out = merged.groupby(group_col, dropna=False).agg(
            num_subjects=("subject_id", "nunique"),
            **{f"mean_{c}": (c, "mean") for c in valid_cols},
        )
        return out.reset_index()

    paths = {
        "experiment_mode_summary": analysis_dir / "experiment_mode_summary.csv",
        "prior_group_summary": analysis_dir / "prior_group_summary.csv",
        "scenario_summary": analysis_dir / "scenario_summary.csv",
    }
    _summary("experiment_mode").to_csv(paths["experiment_mode_summary"], index=False, encoding="utf-8-sig")
    _summary("prior_group").to_csv(paths["prior_group_summary"], index=False, encoding="utf-8-sig")
    _summary("scenario_name").to_csv(paths["scenario_summary"], index=False, encoding="utf-8-sig")
    return paths


def build_visualization_tables(
    final_results: Iterable[Dict[str, object]],
    trajectory_logs: Iterable[Dict[str, object]],
    ai_logs: Iterable[Dict[str, object]],
    output_dir: str | Path,
) -> Dict[str, Path]:
    """
    功能说明:
    构建并导出可视化数据表。

    输入参数说明:
    - final_results: 最终结果列表。
    - trajectory_logs: 轨迹日志列表。
    - ai_logs: AI日志列表。
    - output_dir: 根输出目录。

    输出说明:
    - dict，包含各可视化CSV路径。

    核心逻辑说明:
    - 输出覆盖至少8类图表需求。
    - 统一放在 outputs/visualization_data。
    """
    target_dir = _ensure_dir(Path(output_dir) / "visualization_data")
    final_df = pd.DataFrame(list(final_results))
    trajectory = list(trajectory_logs)
    ai = list(ai_logs)

    pref_records = []
    att_records = []
    attention_alignment_records = []
    eval_records = []
    evaluation_alignment_records = []
    dominance_records = []

    for step in trajectory:
        subject_id = step["subject_id"]
        mode = step.get("experiment_mode", "")
        scenario_name = step.get("scenario_name", "")
        prior_score = step.get("prior_certainty_score", np.nan)
        prior_group = step.get("prior_group", "")
        round_t = step["round_t"]
        options = step["option_names"]
        attrs = step["attribute_names"]

        p_t = np.asarray(step["P_t_h"], dtype=float)
        w_t = np.asarray(step["W_t_h"], dtype=float)
        w0 = np.asarray(step["W0_h"], dtype=float)
        m_t = np.asarray(step["M_t_h"], dtype=float)
        a_t = np.asarray(step.get("A_t_ai", np.full_like(w_t, np.nan)), dtype=float)
        m_ai = np.asarray(step.get("M_t_ai", np.full_like(m_t, np.nan)), dtype=float)

        for i, opt in enumerate(options):
            pref_records.append(
                {
                    "subject_id": subject_id,
                    "experiment_mode": mode,
                    "scenario_name": scenario_name,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "option": opt,
                    "preference": float(p_t[i]),
                }
            )

        for k, attr in enumerate(attrs):
            att_records.append(
                {
                    "subject_id": subject_id,
                    "experiment_mode": mode,
                    "scenario_name": scenario_name,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "attribute": attr,
                    "attention": float(w_t[k]),
                    "baseline_attention": float(w0[k]),
                    "attention_shift": float(w_t[k] - w0[k]),
                }
            )
            attention_alignment_records.append(
                {
                    "subject_id": subject_id,
                    "experiment_mode": mode,
                    "scenario_name": scenario_name,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                    "attribute": attr,
                    "W0_h": float(w0[k]),
                    "W_t_h": float(w_t[k]),
                    "A_t_ai": float(a_t[k]) if k < len(a_t) else np.nan,
                }
            )

        for i, opt in enumerate(options):
            for k, attr in enumerate(attrs):
                eval_records.append(
                    {
                    "subject_id": subject_id,
                    "experiment_mode": mode,
                    "scenario_name": scenario_name,
                    "prior_certainty_score": prior_score,
                    "prior_group": prior_group,
                    "round_t": round_t,
                        "option": opt,
                        "attribute": attr,
                        "evaluation": float(m_t[i, k]),
                    }
                )
                evaluation_alignment_records.append(
                    {
                        "subject_id": subject_id,
                        "experiment_mode": mode,
                        "scenario_name": scenario_name,
                        "prior_certainty_score": prior_score,
                        "prior_group": prior_group,
                        "round_t": round_t,
                        "option": opt,
                        "attribute": attr,
                        "M_h": float(m_t[i, k]),
                        "M_ai": float(m_ai[i, k]) if m_ai.shape == m_t.shape else np.nan,
                        "difference": float(abs(m_t[i, k] - m_ai[i, k])) if m_ai.shape == m_t.shape else np.nan,
                    }
                )

        dominance_records.append(
            {
                "subject_id": subject_id,
                "experiment_mode": mode,
                "scenario_name": scenario_name,
                "prior_certainty_score": prior_score,
                "prior_group": prior_group,
                "round_t": round_t,
                "human_strength": float(step.get("human_dominance_strength", np.nan)),
                "ai_strength": float(step.get("ai_dominance_strength", np.nan)),
                "dominance_label": (
                    "ai_dominant"
                    if step.get("ai_dominance_strength", 0.0) > step.get("human_dominance_strength", 0.0)
                    else "human_dominant"
                ),
            }
        )

    pref_df = pd.DataFrame(pref_records)
    att_df = pd.DataFrame(att_records)
    attention_alignment_df = pd.DataFrame(attention_alignment_records)
    eval_df = pd.DataFrame(eval_records)
    evaluation_alignment_df = pd.DataFrame(evaluation_alignment_records)
    dominance_df = pd.DataFrame(dominance_records)

    ai_df = pd.DataFrame(
        [
            {
                "subject_id": log["subject_id"],
                "experiment_mode": log.get("experiment_mode", ""),
                "scenario_name": log.get("scenario_name", ""),
                "prior_certainty_score": log.get("prior_certainty_score", np.nan),
                "prior_group": log.get("prior_group", ""),
                "round_t": log["round_t"],
                "Q_t_ai": log["Q_t_ai"],
            }
            for log in ai
        ]
    )

    choice_dist_df = (
        final_df.groupby("final_choice", as_index=False).size().rename(columns={"size": "count"})
        if not final_df.empty
        else pd.DataFrame(columns=["final_choice", "count"])
    )

    attention_shift_df = (
        att_df.groupby(["subject_id", "attribute"], as_index=False)["attention_shift"].mean()
        if not att_df.empty
        else pd.DataFrame(columns=["subject_id", "attribute", "attention_shift"])
    )
    attention_shift_summary_df = (
        attention_shift_df.groupby("attribute", as_index=False)["attention_shift"].mean()
        if not attention_shift_df.empty
        else pd.DataFrame(columns=["attribute", "attention_shift"])
    )

    decision_round_dist_df = (
        final_df.groupby("decision_round", as_index=False).size().rename(columns={"size": "count"})
        if not final_df.empty
        else pd.DataFrame(columns=["decision_round", "count"])
    )

    round_rows = []
    ai_lookup = {(r["subject_id"], r["round_t"]): r for _, r in ai_df.iterrows()} if not ai_df.empty else {}
    for step in trajectory:
        subject_id = step["subject_id"]
        mode = step.get("experiment_mode", "")
        scenario_name = step.get("scenario_name", "")
        prior_score = step.get("prior_certainty_score", np.nan)
        prior_group = step.get("prior_group", "")
        round_t = step["round_t"]
        attrs = step["attribute_names"]
        options = step["option_names"]
        w_t = np.asarray(step["W_t_h"], dtype=float)
        p_t = np.asarray(step["P_t_h"], dtype=float)

        ai_row = ai_lookup.get((subject_id, round_t), None)
        row = {
            "subject_id": subject_id,
            "experiment_mode": mode,
            "scenario_name": scenario_name,
            "prior_certainty_score": prior_score,
            "prior_group": prior_group,
            "round_t": round_t,
            "winner_option": step["winner_option"],
            "max_preference_current": float(np.max(p_t)),
            "Q_t_ai": float(ai_row["Q_t_ai"]) if ai_row is not None else np.nan,
            "human_strength": float(step.get("human_dominance_strength", np.nan)),
            "ai_strength": float(step.get("ai_dominance_strength", np.nan)),
        }

        for k, attr in enumerate(attrs):
            row[f"attention_{attr}"] = float(w_t[k])
        for i, option in enumerate(options):
            row[f"preference_{option}"] = float(p_t[i])

        round_rows.append(row)

    visualization_ready_df = pd.DataFrame(round_rows)

    paths: Dict[str, Path] = {}
    paths["preference_trajectory"] = target_dir / "preference_trajectory.csv"
    pref_df.to_csv(paths["preference_trajectory"], index=False, encoding="utf-8-sig")

    paths["attention_trajectory"] = target_dir / "attention_trajectory.csv"
    att_df.to_csv(paths["attention_trajectory"], index=False, encoding="utf-8-sig")

    paths["attention_alignment_long"] = target_dir / "attention_alignment_long.csv"
    attention_alignment_df.to_csv(paths["attention_alignment_long"], index=False, encoding="utf-8-sig")

    paths["evaluation_heatmap_long"] = target_dir / "evaluation_heatmap_long.csv"
    eval_df.to_csv(paths["evaluation_heatmap_long"], index=False, encoding="utf-8-sig")

    paths["evaluation_alignment_long"] = target_dir / "evaluation_alignment_long.csv"
    evaluation_alignment_df.to_csv(paths["evaluation_alignment_long"], index=False, encoding="utf-8-sig")

    paths["confidence_trace"] = target_dir / "confidence_trace.csv"
    ai_df.to_csv(paths["confidence_trace"], index=False, encoding="utf-8-sig")

    paths["final_choice_distribution"] = target_dir / "final_choice_distribution.csv"
    choice_dist_df.to_csv(paths["final_choice_distribution"], index=False, encoding="utf-8-sig")

    paths["attribute_attention_shift"] = target_dir / "attribute_attention_shift.csv"
    attention_shift_summary_df.to_csv(paths["attribute_attention_shift"], index=False, encoding="utf-8-sig")

    paths["decision_round_distribution"] = target_dir / "decision_round_distribution.csv"
    decision_round_dist_df.to_csv(paths["decision_round_distribution"], index=False, encoding="utf-8-sig")

    paths["dominance_trace"] = target_dir / "dominance_trace.csv"
    dominance_df.to_csv(paths["dominance_trace"], index=False, encoding="utf-8-sig")

    paths["visualization_ready"] = target_dir / "visualization_ready.csv"
    visualization_ready_df.to_csv(paths["visualization_ready"], index=False, encoding="utf-8-sig")

    return paths


def save_config_used(config_used: Dict[str, object], scenario_config: Dict[str, object], output_dir: str | Path) -> Path:
    """保存本次实验参数与场景配置到 config_used.json。"""
    target_dir = _ensure_dir(Path(output_dir))
    path = target_dir / "config_used.json"
    payload = {
        "config": config_used,
        "scenario_config": scenario_config,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def save_run_profile_txt(config, scenario_config: Dict[str, object], output_dir: str | Path) -> Path:
    """
    保存 run_profile.txt，记录本次运行采用的静态配置与模型信息。

    说明：
    - 该文件便于人工快速查看，也可被可视化模块读取展示。
    - 仅记录静态参数，不记录逐轮动态变量。
    """
    target_dir = _ensure_dir(Path(output_dir))
    path = target_dir / "run_profile.txt"

    ai_mode = str(getattr(config, "ai_mode", "rule")).strip().lower()
    llm_provider = str(getattr(config, "llm_provider", "")).strip().lower()
    if ai_mode == "llm":
        model_tag = f"llm-{llm_provider or 'unknown'}"
    else:
        model_tag = "rule"

    options = scenario_config.get("options", [])
    option_names = [str(opt.get("name", "")) for opt in options]

    lines = [
        "run_profile_version: v1",
        f"model_tag: {model_tag}",
        f"ai_mode: {ai_mode}",
        f"llm_provider: {llm_provider}",
        f"deepseek_model: {getattr(config, 'deepseek_model', '')}",
        f"deepseek_thinking_type: {getattr(config, 'deepseek_thinking_type', '')}",
        f"scenario_name: {getattr(config, 'scenario_name', '')}",
        f"scenario_difficulty: {getattr(config, 'scenario_difficulty', '')}",
        f"experiment_mode: {getattr(config, 'experiment_mode', 'full_ai')}",
        f"feedback_mode: {getattr(config, 'feedback_mode', 'engineering')}",
        f"uncertainty_mode: {getattr(config, 'uncertainty_mode', 'legacy')}",
        f"mapping_profile_version: {getattr(config, 'mapping_profile_version', 'equal_weight')}",
        f"llm_generation_mode: {getattr(config, 'llm_generation_mode', 'split_calls')}",
        f"ai_signal_stability_mode: {getattr(config, 'ai_signal_stability_mode', 'stable')}",
        f"option_names: {', '.join(option_names)}",
        f"decision_threshold: {float(getattr(config, 'decision_threshold', 0.0)):.6f}",
        f"max_rounds: {int(getattr(config, 'max_rounds', 0))}",
        f"max_subjects: {int(getattr(config, 'max_subjects', 0))}",
        f"num_workers: {int(getattr(config, 'num_workers', 2))}",
        f"random_seed: {int(getattr(config, 'random_seed', 0))}",
        f"prompt_version: {getattr(config, 'prompt_version', '')}",
        f"llm_temperature: {float(getattr(config, 'llm_temperature', 0.0)):.6f}",
        f"llm_max_concurrency: {int(getattr(config, 'llm_max_concurrency', 5))}",
        f"llm_rate_limit_wait_sec: {float(getattr(config, 'llm_rate_limit_wait_sec', 0.0)):.6f}",
        f"llm_timeout_sec: {int(getattr(config, 'llm_timeout_sec', 0))}",
        f"llm_max_retries: {int(getattr(config, 'llm_max_retries', 0))}",
        f"llm_retry_backoff_sec: {float(getattr(config, 'llm_retry_backoff_sec', 0.0)):.6f}",
        f"stop_signal_file: {getattr(config, 'stop_signal_file', '')}",
        f"gamma_h: {float(getattr(config, 'gamma_h', 0.0)):.6f}",
        f"lambda_h: {float(getattr(config, 'lambda_h', 0.0)):.6f}",
        f"beta_0: {float(getattr(config, 'beta_0', 0.0)):.6f}",
        f"phi_h: {float(getattr(config, 'phi_h', 0.0)):.6f}",
        f"alpha_h: {float(getattr(config, 'alpha_h', 0.0)):.6f}",
        f"delta_h: {float(getattr(config, 'delta_h', 0.0)):.6f}",
        f"theta_h: {float(getattr(config, 'theta_h', 0.0)):.6f}",
        f"noise_scale: {float(getattr(config, 'noise_scale', 0.0)):.6f}",
        f"prior_certainty_threshold: {float(getattr(config, 'prior_certainty_threshold', 0.0)):.6f}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return path
