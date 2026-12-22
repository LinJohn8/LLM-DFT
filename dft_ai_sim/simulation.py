from __future__ import annotations

import time
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .ai_module import build_ai_provider, clear_runtime_events, pop_runtime_events
from .config import get_scenario_matrix
from .dynamics import (
    build_comparison_matrix,
    build_feedback_matrix,
    check_stopping_rule,
    compute_local_uncertainty,
    compute_process_noise,
    compute_valence,
    process_noise_scale,
    resolve_mechanisms,
    update_cognitive_state,
    update_preference,
)
from .io_utils import (
    build_visualization_tables,
    generate_mechanism_summary_tables,
    log_step_state,
    save_ablation_summary,
    save_ai_logs,
    save_autonomy_metrics,
    save_final_results,
    save_llm_audit_logs,
    save_mechanism_metrics,
    save_path_dependence_metrics,
    save_trajectory_logs,
    save_trajectory_logs_long,
    save_validation_reports,
)
from .mapping import (
    build_initial_attention,
    build_initial_evaluation,
    build_initial_preference,
    build_initial_uncertainty,
    map_row_to_attribute_profile,
)


def _try_get_locked_prior_from_row(row: pd.Series) -> Tuple[float | None, str | None]:
    """
    Optional lock-in path:
    If input CSV already provides prior_certainty_score/prior_group, use them directly
    so cross-scenario runs keep exactly the same initial prior grouping.
    """
    score_raw = row.get("prior_certainty_score", np.nan)
    group_raw = str(row.get("prior_group", "")).strip().lower()
    valid_group = group_raw in {"weak_prior", "strong_prior"}
    score_ok = not pd.isna(score_raw)

    if not valid_group or not score_ok:
        return None, None

    score = float(np.clip(float(score_raw), 0.0, 1.0))
    return score, group_raw


def compute_prior_certainty_score(W0_h: np.ndarray, U0_h: np.ndarray, P0_h: np.ndarray, config) -> Tuple[float, str]:
    """
    Compute subject prior certainty before AI enters the dynamic loop.
    This is an analysis grouping variable, not a DFT state update term.
    """
    w0 = np.asarray(W0_h, dtype=float)
    u0 = np.asarray(U0_h, dtype=float)
    p0 = np.asarray(P0_h, dtype=float)

    max_concentration = 1.0 - (1.0 / max(1, len(w0)))
    attention_concentration = (float(np.max(w0) - np.mean(w0)) / max(1e-12, max_concentration))
    attention_concentration = float(np.clip(attention_concentration, 0.0, 1.0))

    low_uncertainty = float(np.clip(1.0 - float(np.mean(u0)), 0.0, 1.0))

    if len(p0) >= 2:
        pref_sorted = np.sort(p0)
        preference_clarity = float(pref_sorted[-1] - pref_sorted[-2])
    elif len(p0) == 1:
        preference_clarity = float(abs(p0[0]))
    else:
        preference_clarity = 0.0
    preference_clarity = float(np.clip(preference_clarity, 0.0, 1.0))

    weights = np.asarray(
        [
            float(getattr(config, "prior_attention_weight", 0.30)),
            float(getattr(config, "prior_uncertainty_weight", 0.35)),
            float(getattr(config, "prior_preference_weight", 0.35)),
        ],
        dtype=float,
    )
    weights = np.clip(weights, 0.0, None)
    if float(weights.sum()) <= 1e-12:
        weights = np.asarray([0.30, 0.35, 0.35], dtype=float)
    weights = weights / float(weights.sum())

    score = float(
        weights[0] * attention_concentration
        + weights[1] * low_uncertainty
        + weights[2] * preference_clarity
    )
    score = float(np.clip(score, 0.0, 1.0))
    threshold = float(getattr(config, "prior_certainty_threshold", 0.50))
    group = "strong_prior" if score >= threshold else "weak_prior"
    return score, group


def _build_subject_progress_line(done: int, total: int, started_at: float) -> str:
    """
    构造样本级进度条字符串。
    """
    if total <= 0:
        return "Progress: 0/0"

    ratio = min(1.0, max(0.0, float(done) / float(total)))
    bar_len = 30
    fill_len = int(round(bar_len * ratio))
    bar = "#" * fill_len + "-" * (bar_len - fill_len)

    elapsed = max(1e-9, time.time() - started_at)
    speed = done / elapsed
    remain = max(0.0, (total - done) / max(1e-9, speed))
    return (
        f"[{bar}] {done}/{total} ({ratio * 100:5.1f}%)"
        f" | {speed:.2f} subj/s | ETA {remain:6.1f}s"
    )


def run_single_subject_simulation(
    row: pd.Series,
    scenario_config: Dict[str, object],
    config,
    output_dir: str | Path,
    ai_provider,
    *,
    paired_noise=None,
    round_observer=None,
    intervention_diagnostics=False,
    extend_trajectory=False,
    validate_state=False,
    cancel_check=None,
    resume_state=None,
    checkpoint_callback=None,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    """
    功能说明:
    对单个被试执行完整的人-AI协同决策动态仿真。

    输入参数说明:
    - row: 单被试数据行（预处理后）。
    - scenario_config: 方案配置。
    - config: 仿真参数。
    - output_dir: 输出目录（接口保留，单被试函数本身不直接写盘）。
    - ai_provider: AI信号提供器（rule/llm）。

    输出说明:
    - final_result: 单被试最终结果字典。
    - trajectory_logs: 该被试逐轮轨迹日志。
    - ai_logs: 该被试逐轮AI日志（含审计字段）。

    核心逻辑说明:
    - 初始化人类状态 W0/W/M/P/U。
    - 每轮调用 AI provider 生成信号，再执行 DFT 动态更新。
    - 逐轮记录关键变量，满足停止条件后返回。
    """
    raw_id = row.get("subject_id", row.name)
    subject_id = str(raw_id) if paired_noise is not None else int(raw_id)
    option_names, attribute_names, _ = get_scenario_matrix(scenario_config)
    num_options = len(option_names)

    rng = None if paired_noise is not None else np.random.default_rng(int(config.random_seed) + subject_id)

    attribute_profile = map_row_to_attribute_profile(row, config=config)

    W0_h = build_initial_attention(attribute_profile)
    W_t_h = W0_h.copy()
    M0_h = build_initial_evaluation(attribute_profile, scenario_config)
    M_t_h = M0_h.copy()
    P_t_h = build_initial_preference(attribute_profile, scenario_config)
    U_t_h = build_initial_uncertainty(attribute_profile, scenario_config)
    initial_preference, initial_uncertainty = P_t_h.copy(), U_t_h.copy()
    locked_prior_score, locked_prior_group = _try_get_locked_prior_from_row(row)
    if locked_prior_score is not None and locked_prior_group is not None:
        prior_certainty_score, prior_group = locked_prior_score, locked_prior_group
    else:
        prior_certainty_score, prior_group = compute_prior_certainty_score(W0_h, U_t_h, P_t_h, config)

    C = build_comparison_matrix(num_options)
    experiment_mode = str(getattr(config, "experiment_mode", "full_ai")).strip().lower()
    if experiment_mode not in {"human_only", "attention_only", "evaluation_only", "full_ai"}:
        experiment_mode = "full_ai"
    mechanisms = resolve_mechanisms(config)
    use_ai_attention, use_ai_evaluation, use_ai_uncertainty = mechanisms

    trajectory_logs: List[Dict[str, object]] = []
    ai_logs: List[Dict[str, object]] = []

    m_history: List[np.ndarray] = [M_t_h.copy()]
    ai_history: List[np.ndarray] = []

    final_reason = "max_rounds_reached"
    final_round = int(config.max_rounds)
    final_preference = None
    cumulative_strength = np.zeros(2)
    feedback_enabled = getattr(config, "feedback_enabled", True)
    fixed_feedback = None
    fixed_ai_evaluation = None
    if not feedback_enabled:
        fixed_feedback = np.eye(num_options)
    elif getattr(config, "fixed_initial_feedback", False):
        fixed_feedback = build_feedback_matrix(M0_h, U_t_h, config)

    start_round = 1
    if resume_state:
        trajectory_logs, ai_logs, state = resume_state
        last = trajectory_logs[-1]
        W_t_h, M_t_h, U_t_h, P_t_h = (np.asarray(last[key], dtype=float) for key in
                                      ("W_t_h", "M_t_h", "U_t_h", "P_t_h"))
        m_history.extend(np.asarray(step["M_t_h"], dtype=float) for step in trajectory_logs)
        ai_history.extend(np.asarray(step["M_t_ai"], dtype=float) for step in ai_logs)
        final_reason, final_round = state["final_reason"], state["final_round"]
        if state["final_preference"] is not None:
            final_preference = np.asarray(state["final_preference"], dtype=float)
        cumulative_strength = np.asarray(state["cumulative_strength"], dtype=float)
        if state.get("fixed_ai_evaluation") is not None:
            fixed_ai_evaluation = np.asarray(state["fixed_ai_evaluation"], dtype=float)
        if rng is not None:
            rng.bit_generator.state = state["rng_state"]
        start_round = int(config.max_rounds) + 1 if state["done"] else last["round_t"] + 1

    for round_t in range(start_round, int(config.max_rounds) + 1):
        if cancel_check is not None and cancel_check():
            final_reason = "user_cancelled"
            final_round = round_t - 1
            break
        subject_state = {
            "subject_id": subject_id,
            "attribute_profile": attribute_profile,
            "W0_h": W0_h,
            "W_t_h": W_t_h,
            "M_t_h": M_t_h,
            "P_t_h": P_t_h,
            "U_t_h": U_t_h,
            "ai_history": ai_history,
        }

        ai_payload = ai_provider.generate_ai_signals(subject_state, round_t)
        A_t_ai = np.asarray(ai_payload["A_t_ai"], dtype=float)
        M_t_ai_model = np.asarray(ai_payload["M_t_ai"], dtype=float)
        M_t_ai = M_t_ai_model.copy()
        Q_t_ai = float(ai_payload["Q_t_ai"])
        if getattr(config, "fixed_ai_evaluation", False):
            if fixed_ai_evaluation is None:
                fixed_ai_evaluation = M_t_ai.copy()
            else:
                M_t_ai = fixed_ai_evaluation.copy()

        W_t1_h, M_t1_h, w_for_evaluation = update_cognitive_state(
            W_t_h, W0_h, M_t_h, A_t_ai, M_t_ai, Q_t_ai, config, mechanisms=mechanisms
        )

        if use_ai_uncertainty:
            uncertainty_ref = M_t_ai
            q_for_uncertainty = Q_t_ai
        else:
            # 机制隔离实验：避免AI通过uncertainty间接进入系统。
            uncertainty_ref = M_t1_h
            q_for_uncertainty = 1.0

        uncertainty_components = {} if round_observer is not None else None
        U_t1_h = compute_local_uncertainty(
            M_t1_h,
            uncertainty_ref,
            q_for_uncertainty,
            history={"M_history": m_history},
            params=config,
            diagnostics=uncertainty_components,
        )
        S_t_h = build_feedback_matrix(M_t1_h, U_t1_h, config) if fixed_feedback is None else fixed_feedback
        base_noise = paired_noise(round_t, num_options) if paired_noise is not None else None
        sigma = process_noise_scale(U_t1_h, config) if base_noise is not None else None
        epsilon_t = compute_process_noise(U_t1_h, config, rng) if base_noise is None else sigma * base_noise
        V_t_h = compute_valence(C, M_t1_h, W_t1_h, epsilon_t)
        P_t1_h = update_preference(P_t_h, S_t_h, V_t_h)
        if validate_state and not all(np.isfinite(value).all() for value in (
            W_t1_h, M_t1_h, U_t1_h, S_t_h, epsilon_t, V_t_h, P_t1_h
        )):
            raise FloatingPointError(f"Nonfinite DFT state at round {round_t}")

        decision_flag, reason, winner_idx, max_pref = check_stopping_rule(
            P_t1_h,
            threshold=config.decision_threshold,
            round_t=round_t,
            max_rounds=config.max_rounds,
        )
        winner_option = option_names[winner_idx]

        human_strength = float(np.dot(W_t1_h, W0_h))
        ai_strength = float(Q_t_ai * np.mean(np.abs(A_t_ai - W0_h))) if use_ai_attention else 0.0

        step_state = {
            "subject_id": subject_id,
            "experiment_mode": experiment_mode,
            "scenario_name": getattr(config, "scenario_name", ""),
            "prior_certainty_score": prior_certainty_score,
            "prior_group": prior_group,
            "round_t": round_t,
            "attribute_names": attribute_names,
            "option_names": option_names,
            "C": C.copy(),
            "W0_h": W0_h.copy(),
            "M0_h": M0_h.copy(),
            "P0_h": initial_preference.copy(),
            "U0_h": initial_uncertainty.copy(),
            "W_t_h": W_t1_h.copy(),
            "M_t_h": M_t1_h.copy(),
            "P_t_h": P_t1_h.copy(),
            "U_t_h": U_t1_h.copy(),
            "A_t_ai": A_t_ai.copy(),
            "M_t_ai": M_t_ai.copy(),
            "M_t_ai_model": M_t_ai_model.copy(),
            "Q_t_ai": Q_t_ai,
            "S_t_h": S_t_h.copy(),
            "V_t_h": V_t_h.copy(),
            "epsilon_t": epsilon_t.copy(),
            "decision_flag": bool(decision_flag),
            "winner_option": winner_option,
            "max_preference_current": float(max_pref),
            "human_dominance_strength": human_strength,
            "ai_dominance_strength": ai_strength,
        }
        if round_observer is not None:
            ordered = np.sort(P_t1_h)
            step_state.update(
                W_previous=W_t_h.copy(), M_previous=M_t_h.copy(),
                P_previous=P_t_h.copy(), U_previous=U_t_h.copy(), delta_M=M_t1_h - M_t_h,
                deterministic_valence=V_t_h - epsilon_t,
                preference_margin=float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else float(ordered[-1]),
                threshold_reached=bool(decision_flag and reason == "threshold_reached"),
                W_for_evaluation=w_for_evaluation.copy(), base_noise=base_noise, noise_scale=sigma,
                counterfactual_extension=final_preference is not None,
                stop_reason=reason if final_preference is None else None,
                uncertainty_components=uncertainty_components,
                feedback_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(S_t_h)))),
            )
        if intervention_diagnostics:
            from .interventions import decompose_valence, valence_perturbations

            off_attention = (False, use_ai_evaluation, use_ai_uncertainty)
            off_evaluation = (use_ai_attention, False, use_ai_uncertainty)
            diagnostic = valence_perturbations(
                W_t_h, W0_h, M_t_h, A_t_ai, M_t_ai, Q_t_ai, config, C,
                mechanisms, (off_attention, off_evaluation),
            )
            cumulative_strength += [diagnostic["attention_l2"], diagnostic["evaluation_l2"]]
            step_state["intervention_strength"] = {**diagnostic, "cumulative_l2": cumulative_strength.copy()}
            step_state["valence_decomposition"] = decompose_valence(
                C, M_t_h, W_t_h, M_t1_h, W_t1_h
            )
        log_step_state(trajectory_logs, step_state)

        ai_logs.append(
            {
                "subject_id": subject_id,
                "experiment_mode": experiment_mode,
                "scenario_name": getattr(config, "scenario_name", ""),
                "prior_certainty_score": prior_certainty_score,
                "prior_group": prior_group,
                "round_t": round_t,
                "attribute_names": attribute_names,
                "option_names": option_names,
                "A_t_ai": A_t_ai.copy(),
                "M_t_ai": M_t_ai.copy(),
                "M_t_ai_model": M_t_ai_model.copy(),
                "Q_t_ai": Q_t_ai,
                "winner_option": winner_option,
                "provider": ai_payload.get("provider", ""),
                "model": ai_payload.get("model", ""),
                "mode": ai_payload.get("mode", ""),
                "prompt_version": ai_payload.get("prompt_version", ""),
                "fallback_used": bool(ai_payload.get("fallback_used", False)),
                "llm_audit": ai_payload.get("_audit", {}),
            }
        )
        if round_observer is not None:
            round_observer(trajectory_logs[-1], ai_logs[-1])

        W_t_h = W_t1_h
        M_t_h = M_t1_h
        P_t_h = P_t1_h
        U_t_h = U_t1_h

        m_history.append(M_t1_h.copy())
        ai_history.append(M_t_ai.copy())

        if decision_flag and final_preference is None:
            final_reason = reason
            final_round = round_t
            final_preference = P_t1_h.copy()
        done = (decision_flag and not extend_trajectory) or round_t == int(config.max_rounds)
        if checkpoint_callback is not None:
            checkpoint_callback(trajectory_logs[-1], ai_logs[-1], {
                "final_reason": final_reason, "final_round": final_round, "final_preference": final_preference,
                "cumulative_strength": cumulative_strength.copy(), "done": done,
                "rng_state": None if rng is None else rng.bit_generator.state,
                "fixed_ai_evaluation": None if fixed_ai_evaluation is None else fixed_ai_evaluation.copy(),
            })
        if done:
            break

    result_preference = P_t_h if final_preference is None else final_preference
    final_choice_idx = int(np.argmax(result_preference))
    final_result = {
        "subject_id": subject_id,
        "experiment_mode": experiment_mode,
        "scenario_name": getattr(config, "scenario_name", ""),
        "prior_certainty_score": prior_certainty_score,
        "prior_group": prior_group,
        "final_choice": option_names[final_choice_idx],
        "decision_round": int(final_round),
        "decision_reason": final_reason,
        "max_preference": float(np.max(result_preference)),
    }
    return final_result, trajectory_logs, ai_logs


def run_all_subjects(
    df: pd.DataFrame,
    scenario_config: Dict[str, object],
    config,
    output_dir: str | Path,
) -> Dict[str, object]:
    """
    功能说明:
    对全部被试执行仿真、汇总结果并完成保存。

    输入参数说明:
    - df: 预处理后的全体被试 DataFrame。
    - scenario_config: 方案配置。
    - config: 仿真参数。
    - output_dir: 根输出目录。

    输出说明:
    - dict，包含结果列表与关键输出路径。

    核心逻辑说明:
    - 逐被试运行 run_single_subject_simulation。
    - 汇总 final/trajectory/ai 三类日志。
    - 导出宽表+长表+审计+校验+可视化+ablation summary。
    """
    if df.empty:
        raise ValueError("Input dataframe is empty after preprocessing.")

    output_dir = Path(output_dir)
    stop_file_raw = str(getattr(config, "stop_signal_file", "")).strip()
    stop_file_path = Path(stop_file_raw) if stop_file_raw else None
    if stop_file_path is not None and not stop_file_path.is_absolute():
        stop_file_path = Path.cwd() / stop_file_path

    def _is_stop_requested() -> bool:
        return bool(stop_file_path is not None and stop_file_path.exists())

    all_final_results: List[Dict[str, object]] = []
    all_trajectory_logs: List[Dict[str, object]] = []
    all_ai_logs: List[Dict[str, object]] = []

    rows: List[pd.Series] = [row.copy() for _, row in df.iterrows()]
    total_subjects = len(rows)
    num_workers = max(1, int(getattr(config, "num_workers", 2)))
    started_at = time.time()
    done_count = 0
    submitted_count = 0
    interrupted = False
    interrupt_reason = ""
    thread_local = threading.local()

    def _run_one(row: pd.Series) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
        # 每个线程独立持有 provider；不在线程内再开并行。
        provider = getattr(thread_local, "provider", None)
        if provider is None:
            provider = build_ai_provider(config, scenario_config)
            thread_local.provider = provider
        return run_single_subject_simulation(
            row=row,
            scenario_config=scenario_config,
            config=config,
            output_dir=output_dir,
            ai_provider=provider,
        )

    ai_mode_name = str(getattr(config, "ai_mode", "rule")).strip().lower()
    if ai_mode_name == "llm":
        clear_runtime_events()

    last_progress_line = ""

    def _drain_llm_events() -> None:
        nonlocal last_progress_line
        if ai_mode_name != "llm":
            return
        events = pop_runtime_events(max_items=120)
        if not events:
            return
        for ev in events:
            sid = ev.get("subject_id", "")
            rnd = ev.get("round_t", "")
            signal = ev.get("signal", "")
            status = ev.get("status", "")
            attempt = ev.get("attempt", "")
            provider = ev.get("provider", "")
            text = ev.get("text", "")
            detail = ev.get("detail", "")
            msg = (
                f"[LLM][{ev.get('ts', '')}] sid={sid} round={rnd} signal={signal} "
                f"status={status} attempt={attempt} provider={provider}"
            )
            if text:
                msg += f" | text={text}"
            if detail:
                msg += f" | detail={detail}"
            print("\n" + msg, end="", flush=True)
        if last_progress_line:
            print("\r" + last_progress_line, end="", flush=True)

    def _print_progress(extra: str = "") -> None:
        nonlocal last_progress_line
        last_progress_line = _build_subject_progress_line(done_count, total_subjects, started_at) + extra
        print("\r" + last_progress_line, end="", flush=True)
        _drain_llm_events()

    print(f"Running simulation with num_workers={num_workers}, total_subjects={total_subjects}")
    if stop_file_path is not None:
        print(
            f"Graceful stop enabled: create file '{stop_file_path}' to stop submitting new subjects and save partial results."
        )
    print("Press Ctrl+C for graceful stop and partial save.")

    if num_workers == 1:
        provider = build_ai_provider(config, scenario_config)
        for row in rows:
            if _is_stop_requested():
                interrupted = True
                interrupt_reason = f"stop_file_detected:{stop_file_path}"
                break

            current_sid = int(row.get("subject_id", -1))
            _print_progress(f" | current_subject_id={current_sid} | status=running")
            try:
                try:
                    final_result, trajectory_logs, ai_logs = run_single_subject_simulation(
                        row=row,
                        scenario_config=scenario_config,
                        config=config,
                        output_dir=output_dir,
                        ai_provider=provider,
                    )
                    all_final_results.append(final_result)
                    all_trajectory_logs.extend(trajectory_logs)
                    all_ai_logs.extend(ai_logs)
                except Exception as exc:
                    subject_id = int(row.get("subject_id", -1))
                    all_final_results.append(
                        {
                            "subject_id": subject_id,
                            "experiment_mode": str(getattr(config, "experiment_mode", "full_ai")),
                            "prior_certainty_score": np.nan,
                            "prior_group": "unknown",
                            "final_choice": "ERROR",
                            "decision_round": 0,
                            "decision_reason": f"simulation_failed: {exc}",
                            "max_preference": np.nan,
                        }
                    )
            except KeyboardInterrupt:
                interrupted = True
                interrupt_reason = "keyboard_interrupt"
                break

            done_count += 1
            _print_progress("")
        print()
    else:
        future_to_row: Dict[object, pd.Series] = {}
        pending: set = set()
        next_idx = 0
        executor = ThreadPoolExecutor(max_workers=num_workers)
        try:
            while next_idx < total_subjects and len(pending) < num_workers:
                row = rows[next_idx]
                future = executor.submit(_run_one, row)
                future_to_row[future] = row
                pending.add(future)
                next_idx += 1
                submitted_count += 1

            while pending:
                if _is_stop_requested():
                    interrupted = True
                    interrupt_reason = f"stop_file_detected:{stop_file_path}"

                done_set, still_pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                pending = set(still_pending)

                for future in done_set:
                    row = future_to_row[future]
                    try:
                        final_result, trajectory_logs, ai_logs = future.result()
                        all_final_results.append(final_result)
                        all_trajectory_logs.extend(trajectory_logs)
                        all_ai_logs.extend(ai_logs)
                    except Exception as exc:
                        subject_id = int(row.get("subject_id", -1))
                        all_final_results.append(
                            {
                                "subject_id": subject_id,
                                "experiment_mode": str(getattr(config, "experiment_mode", "full_ai")),
                                "prior_certainty_score": np.nan,
                                "prior_group": "unknown",
                                "final_choice": "ERROR",
                                "decision_round": 0,
                                "decision_reason": f"simulation_failed: {exc}",
                                "max_preference": np.nan,
                            }
                        )
                    done_count += 1

                if not interrupted:
                    while next_idx < total_subjects and len(pending) < num_workers:
                        row = rows[next_idx]
                        future = executor.submit(_run_one, row)
                        future_to_row[future] = row
                        pending.add(future)
                        next_idx += 1
                        submitted_count += 1

                running_ids: List[int] = []
                for future in pending:
                    if future.running():
                        row = future_to_row[future]
                        running_ids.append(int(row.get("subject_id", -1)))

                not_submitted = total_subjects - submitted_count
                extra = f" | running={len(running_ids)} queued={not_submitted}"
                if running_ids:
                    head = ",".join(str(x) for x in sorted(running_ids)[: min(3, len(running_ids))])
                    tail = "..." if len(running_ids) > 3 else ""
                    extra += f" | active_ids={head}{tail}"
                if interrupted:
                    extra += " | stopping=on"

                _print_progress(extra)

                if interrupted and not pending:
                    break
        except KeyboardInterrupt:
            interrupted = True
            interrupt_reason = "keyboard_interrupt"
            print("\nKeyboardInterrupt detected, stopping new submissions and finalizing completed tasks...")
            for future in list(pending):
                future.cancel()
            for future in list(pending):
                if future.cancelled():
                    pending.remove(future)
        finally:
            # 优雅停止：若中断则不再等待剩余任务；否则正常等待收尾。
            executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        print()

    _drain_llm_events()

    if interrupted:
        print(
            f"Simulation interrupted ({interrupt_reason}). Saving partial outputs: "
            f"completed_subjects={done_count}/{total_subjects}"
        )

    final_path = save_final_results(all_final_results, output_dir)
    trajectory_path = save_trajectory_logs(all_trajectory_logs, output_dir)
    trajectory_long_path = save_trajectory_logs_long(all_trajectory_logs, output_dir)
    ai_path = save_ai_logs(all_ai_logs, output_dir)
    llm_audit_path = save_llm_audit_logs(all_ai_logs, output_dir)
    validation_paths = save_validation_reports(all_trajectory_logs, output_dir)
    viz_paths = build_visualization_tables(
        all_final_results,
        all_trajectory_logs,
        all_ai_logs,
        output_dir,
    )
    ablation_path = save_ablation_summary(
        all_final_results,
        all_trajectory_logs,
        all_ai_logs,
        config=config,
        output_dir=output_dir,
    )
    mechanism_metrics_path = save_mechanism_metrics(
        all_final_results,
        all_trajectory_logs,
        output_dir=output_dir,
    )
    autonomy_metrics_path = save_autonomy_metrics(all_trajectory_logs, output_dir=output_dir)
    path_dependence_metrics_path = save_path_dependence_metrics(
        all_final_results,
        all_trajectory_logs,
        output_dir=output_dir,
    )
    mechanism_summary_paths = generate_mechanism_summary_tables(output_dir=output_dir)

    return {
        "final_results": all_final_results,
        "trajectory_logs": all_trajectory_logs,
        "ai_logs": all_ai_logs,
        "interrupted": bool(interrupted),
        "interrupt_reason": interrupt_reason,
        "paths": {
            "final_results": final_path,
            "trajectory_logs": trajectory_path,
            "trajectory_logs_long": trajectory_long_path,
            "ai_logs": ai_path,
            "llm_audit_logs": llm_audit_path,
            "ablation_summary": ablation_path,
            "mechanism_metrics": mechanism_metrics_path,
            "autonomy_metrics": autonomy_metrics_path,
            "path_dependence_metrics": path_dependence_metrics_path,
            **mechanism_summary_paths,
            **validation_paths,
            **viz_paths,
        },
    }
