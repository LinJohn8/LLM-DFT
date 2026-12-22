import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pandas as pd

from dft_ai_sim.config import SimulationConfig, SCENARIO_LIBRARY
from dft_ai_sim.dynamics import (build_comparison_matrix, build_feedback_matrix, check_stopping_rule,
                                 compute_local_uncertainty, compute_process_noise, resolve_mechanisms,
                                 update_attention, update_cognitive_state, update_evaluation, update_preference)
from dft_ai_sim.interventions import InterventionInput, calibrate, decompose_valence
from dft_ai_sim.mechanical_baseline import fixed_reference_solution, replay_evaluation
from dft_ai_sim.research_data import preprocess_for_research, random_stream, sample_batches
from dft_ai_sim.research_providers import (AISignal, CheckedProvider, ReplayProvider, create_provider,
                                           validate_payload)
from dft_ai_sim.ai_module import LLMProviderBase
from dft_ai_sim.research_statistics import (paired_differences, paired_summary, threshold_summary,
                                            interaction, paired_sign_flip_test, holm_adjust)
from dft_ai_sim.output_schema import validate_artifact
from dft_ai_sim.simulation import run_single_subject_simulation


GOLDEN = {
    ("engineering", "legacy"): ["ae1daca57d940cb8", "df1f2c3b17fad0bd", "62dcec28749088c3", "6a98539c620f610d"],
    ("engineering", "paper_aligned"): ["c5254bdc9ffc7811", "4d0e7b892a4a949c", "a835b47f261310c1", "bb94a5571620068e"],
    ("paper", "legacy"): ["3a70f81622ac0866", "41ef702d58697fa2", "191a93fa730e45ba", "80a0fb0f8d2a73dd"],
    ("paper", "paper_aligned"): ["3e90421b7dcd8f8b", "f9f5bfd544f9f932", "2d05f658ce7dc715", "95f18dcdd9106d6e"],
}


class Fixed:
    def generate_ai_signals(self, state, round_t):
        return dict(A_t_ai=[.65, .08, .08, .1, .09], M_t_ai=np.arange(15).reshape(3, 5) / 15, Q_t_ai=.64)


class ChangingSignal:
    def generate_ai_signals(self, state, round_t):
        attention = np.roll([.65, .08, .08, .1, .09], round_t - 1)
        evaluation = (np.arange(15).reshape(3, 5) / 15 + .02 * (round_t - 1)).clip(0, 1)
        return dict(A_t_ai=attention, M_t_ai=evaluation, Q_t_ai=.64)


class CoreTest(unittest.TestCase):
    def test_legacy_golden(self):
        for (feedback, uncertainty), hashes in GOLDEN.items():
            for mode, expected in zip(("human_only", "attention_only", "evaluation_only", "full_ai"), hashes):
                with self.subTest(feedback=feedback, uncertainty=uncertainty, mode=mode):
                    config = replace(SimulationConfig(), max_rounds=4, decision_threshold=10, experiment_mode=mode,
                                     feedback_mode=feedback, uncertainty_mode=uncertainty)
                    _, track, _ = run_single_subject_simulation(pd.Series({"subject_id": 7, "SUFFICIENT_INCOME": .2}),
                        SCENARIO_LIBRARY["wellbeing_default"], config, ".", Fixed())
                    values = np.concatenate([step[k].ravel() for step in track for k in
                        ("W_t_h", "M_t_h", "U_t_h", "S_t_h", "V_t_h", "P_t_h", "epsilon_t")])
                    actual = hashlib.sha256(np.round(values, 12).astype("<f8").tobytes()).hexdigest()[:16]
                    self.assertEqual(actual, expected)

    def test_dynamic_attention_fixed_evaluation_condition(self):
        config = replace(SimulationConfig(), max_rounds=3, decision_threshold=10,
                         fixed_ai_evaluation=True, experiment_mode="full_ai")
        _, track, signals = run_single_subject_simulation(
            pd.Series({"subject_id": 7, "SUFFICIENT_INCOME": .2}),
            SCENARIO_LIBRARY["wellbeing_default"], config, ".", ChangingSignal(),
        )
        self.assertEqual(len(track), 3)
        for step, signal in zip(track, signals, strict=True):
            np.testing.assert_array_equal(step["M_t_ai"], track[0]["M_t_ai"])
            np.testing.assert_array_equal(signal["M_t_ai"], signals[0]["M_t_ai"])
        self.assertFalse(np.allclose(signals[0]["M_t_ai_model"], signals[1]["M_t_ai_model"]))
        self.assertFalse(np.allclose(track[0]["W_t_h"], track[1]["W_t_h"]))
        self.assertEqual(track[0]["M_t_ai_model"].shape, track[0]["M_t_ai"].shape)

    def test_fixed_evaluation_reference_survives_round_resume(self):
        config = replace(SimulationConfig(), max_rounds=3, decision_threshold=10,
                         fixed_ai_evaluation=True, experiment_mode="full_ai")
        checkpoints = []
        _, uninterrupted, uninterrupted_signals = run_single_subject_simulation(
            pd.Series({"subject_id": 7, "SUFFICIENT_INCOME": .2}),
            SCENARIO_LIBRARY["wellbeing_default"], config, ".", ChangingSignal(),
            checkpoint_callback=lambda step, signal, state: checkpoints.append(state),
        )
        _, resumed, resumed_signals = run_single_subject_simulation(
            pd.Series({"subject_id": 7, "SUFFICIENT_INCOME": .2}),
            SCENARIO_LIBRARY["wellbeing_default"], config, ".", ChangingSignal(),
            resume_state=(uninterrupted[:2], uninterrupted_signals[:2], checkpoints[1]),
        )
        self.assertEqual(len(resumed), 3)
        for expected, actual in zip(uninterrupted, resumed, strict=True):
            np.testing.assert_array_equal(expected["M_t_ai"], actual["M_t_ai"])
            np.testing.assert_array_equal(expected["M_t_h"], actual["M_t_h"])
            np.testing.assert_array_equal(expected["W_t_h"], actual["W_t_h"])

    def test_mechanical_and_decomposition(self):
        m, ref = np.array([[.1, .3], [.8, .5]]), np.array([[.9, .5], [.2, .8]])
        w = np.array([.3, .7])
        config = SimulationConfig()
        actual = list(replay_evaluation(m, [w] * 5, [ref] * 5, config))[-1]
        np.testing.assert_allclose(actual, fixed_reference_solution(m, ref, w, config.beta_0, 5))
        np.testing.assert_allclose(update_evaluation(m, ref, w, replace(config, beta_0=0)), m)
        second_reference = 1 - ref
        replayed = list(replay_evaluation(m, [w, w], [ref, second_reference], config))
        np.testing.assert_allclose(replayed[1], update_evaluation(replayed[0], second_reference, w, config))
        new_w = np.array([.7, .3])
        c = build_comparison_matrix(2)
        parts = decompose_valence(c, m, w, actual, new_w)
        np.testing.assert_allclose(sum(parts.values()), c @ (actual @ new_w - m @ w))

    def test_calibration(self):
        m = np.array([[.2, .8], [.8, .2]])
        case = InterventionInput(np.array([.5, .5]), m, np.array([.8, .2]),
                                 np.array([[.9, .5], [.1, .3]]), .8, build_comparison_matrix(2))
        result = calibrate([case], SimulationConfig(), target=.03)
        self.assertTrue(result["matched"], result)
        self.assertGreater(result["lambda_h"], 0)
        self.assertFalse(calibrate([case], SimulationConfig(), target=10)["matched"])
        zero = replace(case, attention=case.weights, reference=case.evaluation)
        self.assertEqual(calibrate([zero], SimulationConfig(), target=.01)["reason"], "degenerate_signal")
        self.assertTrue(calibrate([case], SimulationConfig(), fixed_attention=.1)["matched"])
        self.assertTrue(calibrate([case], SimulationConfig(), fixed_evaluation=.1)["matched"])

    def test_data_and_signal_validation(self):
        data = pd.DataFrame({"subject_id": ["a", "b"], "prior_group": ["weak_prior", "strong_prior"],
                             "prior_certainty_score": [.2, .8], "DAILY_STRESS": [1, 4]})
        result, audit = preprocess_for_research(data, "corrected")
        self.assertEqual(result.prior_group.tolist(), data.prior_group.tolist())
        self.assertEqual(result.prior_certainty_score.tolist(), [.2, .8])
        self.assertEqual(result.DAILY_STRESS.tolist(), [1, 0])
        self.assertEqual(audit["version"], "corrected_v1")
        one, _ = sample_batches(result, mode="random", size=1, seed=3)
        two, _ = sample_batches(result, mode="random", size=1, seed=3)
        self.assertEqual(one[0].subject_id.tolist(), two[0].subject_id.tolist())
        np.testing.assert_array_equal(random_stream(42, "noise", "a", 1).normal(size=3),
                                      random_stream(42, "noise", "a", 1).normal(size=3))
        AISignal([.5, .5], [[.3, .4]], .5).validate(1, 2)
        with self.assertRaises(ValueError):
            validate_payload({"A_t_ai": [0, 0], "M_t_ai": [[.3, .4]], "Q_t_ai": .5}, 1, 2)
        full, audit = preprocess_for_research(pd.DataFrame({"DAILY_STRESS": [1, 2, 4],
                                                              "AGE": ["21 to 35"] * 3}), "corrected")
        subset, _ = preprocess_for_research(pd.DataFrame({"DAILY_STRESS": [2],
                                                           "AGE": ["21 to 35"]}), "corrected",
                                             reference=audit["normalization"])
        self.assertEqual(float(full.loc[1, "DAILY_STRESS"]), float(subset.iloc[0]["DAILY_STRESS"]))

    def test_core_math_boundaries(self):
        config = SimulationConfig()
        w0 = np.array([.2, .3, .5])
        w1 = update_attention(w0, w0, np.zeros(3), 0, config)
        np.testing.assert_allclose(w1.sum(), 1)
        self.assertTrue((w1 >= config.min_attention).all())
        matrix = np.array([[0, .2, 1], [.8, .5, .1]])
        updated = update_evaluation(matrix, np.ones_like(matrix), w1, config)
        self.assertEqual(updated.shape, matrix.shape)
        self.assertTrue(((updated >= 0) & (updated <= 1)).all())
        comparison = build_comparison_matrix(3)
        np.testing.assert_allclose(comparison.sum(axis=1), 0)
        uncertainty = compute_local_uncertainty(updated, updated, 1, {"M_history": []}, config)
        feedback = build_feedback_matrix(updated, uncertainty, config)
        np.testing.assert_allclose(update_preference(np.zeros(2), feedback, np.array([1., -1.])),
                                   np.array([1., -1.]))
        noise = compute_process_noise(np.zeros_like(updated), replace(config, noise_scale=0),
                                      np.random.default_rng(4))
        np.testing.assert_array_equal(noise, np.zeros(2))
        self.assertEqual(check_stopping_rule(np.array([.1, .9]), .85, 1, 3)[:2],
                         (True, "threshold_reached"))
        self.assertEqual(build_comparison_matrix(0).shape, (1, 1))

    def test_provider_strips_subject_state_and_rejects_fallback(self):
        class Provider:
            def __init__(self, fallback=False):
                self.fallback = fallback
                self.seen = None
            def generate_ai_signals(self, state, round_t):
                self.seen = state
                return {"A_t_ai": np.full(5, .2), "M_t_ai": np.full((3, 5), .5),
                        "Q_t_ai": .5, "fallback_used": self.fallback}
        provider = Provider()
        checked = CheckedProvider(provider, 3, 5, task_only_context=True)
        checked.generate_ai_signals({"subject_id": "private-id", "attribute_profile": np.ones(5),
                                     "W_t_h": np.ones(5)}, 1)
        self.assertNotIn("subject_id", provider.seen)
        np.testing.assert_allclose(provider.seen["attribute_profile"], np.full(5, .2))
        with self.assertRaises(RuntimeError):
            CheckedProvider(Provider(fallback=True), 3, 5).generate_ai_signals({}, 1)

    def test_signal_noise_is_independent_and_reproducible(self):
        config = replace(SimulationConfig(), signal_noise_enabled=True, signal_noise_scale=.1, random_seed=6)
        scenario = SCENARIO_LIBRARY["wellbeing_default"]
        spec = {"provider_type": "mock", "attention": [.2] * 5,
                "evaluation": [[.5] * 5 for _ in range(3)], "confidence": .5}
        first = create_provider(spec, scenario, config)
        second = create_provider(spec, scenario, config)
        state = {"subject_id": "s"}
        a = first.generate_ai_signals(state, 1)
        b = second.generate_ai_signals(state, 1)
        np.testing.assert_array_equal(a["A_t_ai"], b["A_t_ai"])
        np.testing.assert_array_equal(a["M_t_ai"], b["M_t_ai"])
        self.assertEqual(a["Q_t_ai"], b["Q_t_ai"])
        self.assertAlmostEqual(float(a["A_t_ai"].sum()), 1)
        self.assertIn("signal_noise", a["_audit"])
        self.assertFalse(np.allclose(a["M_t_ai"], np.full((3, 5), .5)))
        another_replicate = create_provider(spec, scenario, replace(config, replicate_id=1))
        repeated_input = another_replicate.generate_ai_signals(state, 1)
        self.assertFalse(np.allclose(a["M_t_ai"], repeated_input["M_t_ai"]))

    def test_signal_scale_is_separate_from_noise(self):
        config = replace(SimulationConfig(), ai_signal_scale=0.0, signal_noise_enabled=False)
        spec = {"provider_type": "mock", "attention": [.7, .05, .05, .1, .1],
                "evaluation": [[.9, .2, .4, .6, .8], [.1, .8, .3, .7, .2], [.5, .3, .8, .2, .6]],
                "confidence": .9}
        signal = create_provider(spec, SCENARIO_LIBRARY["wellbeing_default"], config).generate_ai_signals({}, 1)
        np.testing.assert_allclose(signal["A_t_ai"], np.full(5, .2))
        np.testing.assert_allclose(signal["M_t_ai"], np.full((3, 5), .5))
        self.assertEqual(signal["Q_t_ai"], .5)
        self.assertEqual(signal["_audit"]["signal_scale"]["scale"], 0.0)

    def test_output_schema_rejects_incomplete_artifacts(self):
        with self.assertRaises(ValueError):
            validate_artifact({"status": "success", "job": {}})

    def test_independent_switches_and_coupling(self):
        w = np.array([.4, .6])
        m = np.array([[.1, .5], [.4, .7]])
        attention = np.array([.9, .1])
        ref = np.array([[.9, .2], [.3, .1]])
        config = replace(SimulationConfig(), use_ai_attention=True, use_ai_evaluation=True,
                         use_ai_uncertainty=False)
        self.assertEqual(resolve_mechanisms(config), (True, True, False))
        dynamic_w, dynamic_m, weights = update_cognitive_state(w, w, m, attention, ref, .7, config)
        initial_w, initial_m, initial_weights = update_cognitive_state(
            w, w, m, attention, ref, .7, replace(config, coupling_mode="initial"))
        np.testing.assert_array_equal(dynamic_w, initial_w)
        np.testing.assert_array_equal(initial_weights, w)
        np.testing.assert_array_equal(weights, dynamic_w)
        self.assertFalse(np.allclose(dynamic_m, initial_m))
        enabled_u = replace(config, use_ai_uncertainty=True)
        _, same_m, _ = update_cognitive_state(w, w, m, attention, ref, .7, enabled_u)
        np.testing.assert_array_equal(same_m, dynamic_m)
        q_low = update_cognitive_state(w, w, m, attention, ref, .2, config, mechanisms=(False, True, False))[1]
        q_high = update_cognitive_state(w, w, m, attention, ref, .9, config, mechanisms=(False, True, False))[1]
        np.testing.assert_array_equal(q_low, q_high)

    def test_replay_requires_exact_round_and_rejects_duplicates(self):
        record = dict(subject_id="s", scenario_id="task", round_t=1, signal_source_id="model",
                      signal_trace_id="trace", A_t_ai=[.5, .5], M_t_ai=[[.4, .6]], Q_t_ai=.9)
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            path = Path(directory) / "signals.jsonl"
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            provider = ReplayProvider(path, "task", "model", "trace")
            self.assertEqual(provider.generate_ai_signals({"subject_id": "s"}, 1)["Q_t_ai"], .9)
            with self.assertRaises(KeyError):
                provider.generate_ai_signals({"subject_id": "s"}, 2)
            path.write_text((json.dumps(record) + "\n") * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                ReplayProvider(path, "task", "model", "trace")

    def test_paired_and_censored_statistics(self):
        keys = dict(subject_id=["a", "b"], scenario_id=["s", "s"], sampling_batch=[0, 0],
                    replicate_id=[0, 0], signal_trace_id=["x", "x"])
        left = pd.DataFrame({**keys, "metric": [3., 4.]})
        right = pd.DataFrame({**keys, "metric": [2., 2.]})
        pairs = paired_differences(left, right, "metric")
        self.assertEqual(paired_summary(pairs, cluster="subject_id", bootstrap_samples=20)["mean"], 1.5)
        test = paired_sign_flip_test(pairs, cluster="subject_id", permutations=100, seed=2)
        self.assertGreater(test["p_value"], 0)
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])
        self.assertEqual(interaction(1, 2, 3, 5), 1)
        with self.assertRaises(ValueError):
            paired_differences(left, right.iloc[:1], "metric")
        result = threshold_summary(pd.DataFrame({"subject_id": ["a", "b", "c"],
                                                  "stop_reason": ["threshold_reached", "max_rounds_reached",
                                                                   "provider_failure"],
                                                  "observed_rounds": [2, 4, 1]}), 4)
        self.assertEqual(result["n_excluded"], 1)
        self.assertEqual(result["restricted_mean_observed_time"], 3)

    def test_uncertainty_switch_and_paired_noise(self):
        scenario = SCENARIO_LIBRARY["wellbeing_default"]
        row = pd.Series({"subject_id": "fixture", "SUFFICIENT_INCOME": .2})
        for uncertainty in ("legacy", "paper_aligned"):
            config = replace(SimulationConfig(), max_rounds=2, decision_threshold=10,
                             uncertainty_mode=uncertainty, use_ai_uncertainty=False)
            observer = lambda state, signal: None
            noise = lambda round_t, size: random_stream(9, "process", "fixture", round_t).normal(size=size)
            _, off, _ = run_single_subject_simulation(row, scenario, config, ".", Fixed(),
                paired_noise=noise, round_observer=observer)
            _, on, _ = run_single_subject_simulation(row, scenario, replace(config, use_ai_uncertainty=True),
                ".", Fixed(), paired_noise=noise, round_observer=observer)
            np.testing.assert_array_equal(off[0]["W_t_h"], on[0]["W_t_h"])
            np.testing.assert_array_equal(off[0]["M_t_h"], on[0]["M_t_h"])
            np.testing.assert_array_equal(off[0]["base_noise"], on[0]["base_noise"])
            self.assertFalse(np.allclose(off[0]["U_t_h"], on[0]["U_t_h"]))
            np.testing.assert_allclose(off[0]["epsilon_t"], off[0]["base_noise"] * off[0]["noise_scale"])

    def test_plot_uses_input_data(self):
        from pathlib import Path
        from dft_ai_sim.research_plots import plot_lines
        frame = pd.DataFrame({"round": [1, 2], "value": [2., 3.], "group": ["human_only"] * 2})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.png"
            plot_lines(frame, x="round", y="value", group="group", output=path)
            self.assertTrue(path.is_file())
            pd.testing.assert_frame_equal(pd.read_csv(path.with_suffix(".csv")), frame)

    def test_live_guard_and_model_template(self):
        from pathlib import Path
        model_config = json.loads(Path("configs/models.example.json").read_text(encoding="utf-8"))
        self.assertEqual(len(model_config["models"]), 5)
        self.assertTrue(all(not model["enabled"] for model in model_config["models"].values()))
        with self.assertRaises(PermissionError):
            create_provider(model_config["models"]["model_01"], SCENARIO_LIBRARY["wellbeing_default"],
                            SimulationConfig(), allow_live=False)

    def test_openai_split_protocol_with_mock_client(self):
        responses = [
            '{"A_t_ai":[0.2,0.2,0.2,0.2,0.2]}',
            '{"M_t_ai":[[0.5,0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5,0.5],[0.5,0.5,0.5,0.5,0.5]]}',
            '{"Q_t_ai":0.7}',
        ]
        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=responses.pop(0)))],
                                       usage=None)
        fake = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        spec = {"provider_type": "openai_compatible", "model_id": "fixture", "base_url": "https://example.invalid",
                "api_key_env": "FIXTURE_TEST_KEY", "generation_mode": "split_calls"}
        state = {"attribute_profile": [.5] * 5, "W_t_h": [.2] * 5, "M_t_h": [[.5] * 5] * 3,
                 "P_t_h": [0] * 3, "U_t_h": [[.1] * 5] * 3}
        with patch.dict("os.environ", {"FIXTURE_TEST_KEY": "fixture"}), patch("openai.OpenAI", return_value=fake):
            provider = create_provider(spec, SCENARIO_LIBRARY["wellbeing_default"], SimulationConfig(), allow_live=True)
            signal = provider.generate_ai_signals(state, 1)
        self.assertEqual(signal["Q_t_ai"], .7)
        self.assertEqual(signal["_audit"]["request_count"], 3)
        self.assertEqual([item["signal_type"] for item in signal["_audit"]["requests"]],
                         ["attention", "evaluation", "confidence"])

    def test_legacy_adapter_retry_policy_is_bounded(self):
        class RetryingProvider(LLMProviderBase):
            @property
            def provider_name(self):
                return "offline_retry_test"
            @property
            def model_name(self):
                return "fixture"
            def _send_prompt(self, prompt_text):
                self.attempts += 1
                if self.attempts < 3:
                    raise TimeoutError("fixture timeout")
                return {"text": "ok"}
            def _generate_attribute_salience(self, state, round_t):
                raise AssertionError
            def _generate_option_scores(self, state, round_t):
                raise AssertionError
            def _generate_confidence(self, state, round_t, attention, evaluation):
                raise AssertionError
            def __init__(self, config, scenario):
                self.attempts = 0
                super().__init__(config, scenario)
        config = replace(SimulationConfig(), llm_max_retries=2, llm_retry_backoff_sec=0,
                         llm_rate_limit_wait_sec=0)
        provider = RetryingProvider(config, SCENARIO_LIBRARY["wellbeing_default"])
        response = provider._call_llm_with_retry("fixture")
        self.assertEqual(response["text"], "ok")
        self.assertEqual(provider.attempts, 3)

    def test_live_provider_rejects_invalid_json(self):
        class FakeCompletions:
            def create(self, **kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="not-json"))],
                                       usage=None)
        fake = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        spec = {"provider_type": "openai_compatible", "model_id": "fixture",
                "base_url": "https://example.invalid", "api_key_env": "FIXTURE_TEST_KEY"}
        state = {"attribute_profile": [.5] * 5, "W_t_h": [.2] * 5, "M_t_h": [[.5] * 5] * 3,
                 "P_t_h": [0] * 3, "U_t_h": [[.1] * 5] * 3}
        with patch.dict("os.environ", {"FIXTURE_TEST_KEY": "fixture"}), patch("openai.OpenAI", return_value=fake):
            provider = create_provider(spec, SCENARIO_LIBRARY["wellbeing_default"], SimulationConfig(),
                                       allow_live=True)
            with self.assertRaises(RuntimeError) as error:
                provider.generate_ai_signals(state, 1)
        self.assertEqual(error.exception.provider_error_type, "JSONDecodeError")


if __name__ == "__main__":
    unittest.main()
