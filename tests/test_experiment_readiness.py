import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from dft_ai_sim.config import SCENARIO_LIBRARY, SimulationConfig
from dft_ai_sim.experiment_analysis import analyze
from dft_ai_sim.experiment_config import E1_PAIRED, load_config, make_plan
from dft_ai_sim.experiment_runner import run_experiment
from dft_ai_sim.research_data import canonical
from dft_ai_sim.research_providers import create_provider
from dft_ai_sim.scenarios import resolve_scenario
from dft_ai_sim.signal_bank import capture, export_bank, read_bank, require_coverage
from dft_ai_sim.token_budget import normalize_usage, RequestLedger, BudgetExhausted


FIXTURE = "configs/experiments/examples/mock_capture.json"
SCENARIO = SCENARIO_LIBRARY["wellbeing_default"]
LIVE = {"provider_type": "openai_compatible", "base_url": "https://example.invalid/v1",
        "model_id": "mock-api", "api_key_env": "OFFLINE_TEST_KEY", "max_tokens": 12, "max_retries": 0,
        "capabilities": {"response_format": False}}
SIGNAL = {"A_t_ai": [.35, .1, .2, .15, .2], "Q_t_ai": .8,
          "M_t_ai": [[.8, .4, .7, .3, .8], [.7, .7, .6, .7, .7], [.6, .8, .5, .9, .5]]}


def fake_client(callback):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=callback)))


def fake_response(usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(SIGNAL)))],
                           usage=SimpleNamespace(model_dump=lambda: usage) if usage is not None else None)


class ExperimentReadinessTest(unittest.TestCase):
    def test_research_plans_use_no_provider_clients(self):
        root = Path("configs/experiments")
        entries = json.loads((root / "research/batch-plan.json").read_text())
        with patch("openai.OpenAI", side_effect=AssertionError):
            for name, config in entries.items():
                with self.subTest(name=name):
                    plan = make_plan(load_config(root / "research" / config))
                    self.assertEqual(plan["sample_size"], 100)
                    self.assertEqual(plan["max_rounds_per_trajectory"], 200)
                    self.assertEqual(plan["requires_live"], name == "e6")
                    self.assertEqual(len(plan["random_seeds"]), 3)
                    if name == "e6":
                        self.assertEqual(plan["token_budget"]["estimated_requests"], 3_600_000)
                        self.assertEqual(plan["token_budget"]["estimated_total_tokens"], 3_600_000_000)
                    if name == "e0":
                        self.assertTrue(plan["historical_reproduction_gaps"])
        self.assertEqual(len(make_plan(load_config(root / "pilot/e6.json"))["models"]), 5)

    def test_calibration_only_changes_targeted_conditions_and_keeps_unmatched_units(self):
        with tempfile.TemporaryDirectory() as folder:
            config = load_config(FIXTURE)
            config.update(output=folder, parameters={"target_strength": [.005, 1.]})
            config["calibration"].pop("target")
            config["analysis"] = {"bootstrap_samples": 8}
            run_experiment(config, execute=True)
            rows = [json.loads(path.read_text()) for path in Path(folder).glob("trajectories/*.json")]
            self.assertEqual(len(rows), 20)
            for subject in ("mock_subject_01", "mock_subject_02"):
                selected = {row["job"]["condition"]: row for row in rows
                            if row["job"]["subject_id"] == subject and row["job"]["calibration_target"] == .005}
                self.assertEqual(set(selected), set(E1_PAIRED))
                first = selected["human_only"]
                for condition, artifact in selected.items():
                    self.assertEqual(artifact["status"], "success")
                    self.assertEqual(first["job"]["signal_schedule_id"], artifact["job"]["signal_schedule_id"])
                    step, baseline = artifact["trajectory"][0], first["trajectory"][0]
                    for key in ("W0_h", "M0_h", "U0_h", "P0_h", "base_noise", "A_t_ai", "M_t_ai", "Q_t_ai"):
                        self.assertEqual(step[key], baseline[key])
                    self.assertEqual(artifact["applied_parameters"] == first["applied_parameters"],
                                     not condition.startswith("calibrated_"))
            unreachable = [row for row in rows if row["job"]["calibration_target"] == 1.]
            self.assertEqual(sum(row["status"] == "calibration_unmatched" for row in unreachable), 4)
            self.assertEqual(sum(row["status"] == "success" for row in unreachable), 6)
            analyze(folder)
            summary = pd.read_csv(Path(folder) / "analysis/calibration_summary.csv")
            self.assertEqual(int(summary["unmatched"].sum()), 2)
            self.assertEqual(int(summary["matched"].sum()), 2)
            effects = json.loads((Path(folder) / "analysis/calibration_before_after_effects.json").read_text())
            self.assertEqual({row["calibration_target"] for row in effects}, {.005})

    def test_signal_capture_resume_export_and_replay_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(FIXTURE)
            bank = root / "bank.jsonl"
            config["signals"].update(destination=str(bank), protocol="constant_reference")
            config["output"] = str(root / "run")
            with self.assertRaises(PermissionError):
                capture(config)
            captured = capture(config, execute=True)
            self.assertEqual(captured["records"], 6)
            self.assertEqual(captured["bank_hash"], capture(config, execute=True, resume=True)["bank_hash"])
            spec = {"provider_type": "replay", "path": str(bank),
                    **{key: captured[key] for key in ("signal_source_id", "signal_trace_id")}}
            config.update(provider=spec, signal_request_strategy="shared_reference")
            self.assertEqual(run_experiment(config, execute=True)["completed"], 10)
            exported = root / "export.jsonl"
            traced = export_bank(config["output"], exported, source_condition="human_only")
            self.assertEqual(traced["sequences"], 2)
            replay = create_provider({**spec, "scenario_id": "wellbeing_default"}, SCENARIO, SimulationConfig())
            for state in ({"subject_id": "mock_subject_01"}, {"subject_id": "mock_subject_01", "P_t_h": [5, 9, 1]}):
                self.assertEqual(replay.generate_ai_signals(state, 2)["Q_t_ai"], .8)
            with self.assertRaisesRegex(ValueError, "Missing 1"):
                require_coverage(read_bank(bank), spec, ["mock_subject_01"], "wellbeing_default", SCENARIO, 4)
            with self.assertRaisesRegex(ValueError, "model identity"):
                require_coverage(read_bank(bank), {**spec, "expected_model_id": "other"}, ["mock_subject_01"],
                                 "wellbeing_default", SCENARIO, 3)
            row = next(iter(read_bank(bank).values()))
            bank.write_text(canonical({**row, "Q_t_ai": .1}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_bank(bank)

    def test_context_payload_capability_and_local_boundary(self):
        state = {"subject_id": "never-in-request", "attribute_profile": [.2] * 5, "W_t_h": [.2] * 5,
                 "M_t_h": [[.5] * 5] * 3, "P_t_h": [0] * 3, "U_t_h": [[.1] * 5] * 3}
        requests = []
        def respond(**kwargs):
            requests.append(kwargs)
            return fake_response()
        with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch("openai.OpenAI", return_value=fake_client(respond)) as sdk:
            for mode in ("task_only", "synthetic_closed_loop"):
                provider = create_provider({**LIVE, "context_mode": mode}, SCENARIO, SimulationConfig(),
                                           state_source="synthetic", allow_live=True)
                provider.generate_ai_signals(state, 1)
                provider.generate_ai_signals({**state, "P_t_h": [5, 9, 1]}, 2)
                self.assertEqual(requests[-1]["messages"] == requests[-2]["messages"], mode == "task_only")
                self.assertFalse(any("never-in-request" in str(request) or "response_format" in request for request in requests))
            with self.assertRaisesRegex(ValueError, "synthetic"):
                create_provider({**LIVE, "context_mode": "synthetic_closed_loop"}, SCENARIO,
                                SimulationConfig(), allow_live=True)
            local = {**LIVE, "context_mode": "local_closed_loop", "allow_local_state": True}
            with self.assertRaisesRegex(ValueError, "loopback"):
                create_provider(local, SCENARIO, SimulationConfig(), allow_live=True)
            provider = create_provider({**local, "base_url": "http://127.0.0.1:8080/v1"},
                                       SCENARIO, SimulationConfig(), allow_live=True)
            try:
                self.assertFalse(sdk.call_args.kwargs["http_client"].follow_redirects)
                provider.generate_ai_signals(state, 1)
            finally:
                sdk.call_args.kwargs["http_client"].close()

    def test_budget_checkpoint_counts_only_dispatched_requests_across_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            config = load_config(FIXTURE)
            config.update(experiment={"id": "e6", "conditions": ["strict_dual_path"]}, output=folder,
                          provider=LIVE, budget={"max_global_requests": 1})
            config.pop("calibration")
            usage = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10,
                     "completion_tokens_details": {"reasoning_tokens": 2}}
            fake = unittest.mock.Mock(side_effect=lambda **_: fake_response(usage))
            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch("openai.OpenAI", return_value=fake_client(fake)):
                self.assertEqual(run_experiment(config, execute=True, allow_live=True)["stop_reason"], "budget_exhausted")
                self.assertEqual(run_experiment(config, execute=True, allow_live=True, resume=True)["stop_reason"], "budget_exhausted")
            self.assertEqual(fake.call_count, 1)
            actual = json.loads((Path(folder) / "budget_actual.json").read_text())
            self.assertEqual((actual["total_tokens"], actual["reasoning_tokens"], actual["unknown_usage_requests"]), (10, 2, 0))
            self.assertEqual(actual["pending_trajectories"], 2)
            ledger = RequestLedger(settings={"strict": True})
            ticket = ledger.reserve({}, LIVE, "unified", 0)
            ledger.complete(ticket, normalize_usage(None), error=TimeoutError())
            self.assertIsNone(ledger.attempts[1]["total_tokens"])
            with self.assertRaises(BudgetExhausted):
                ledger.reserve({}, LIVE, "unified", 1)

    def test_independent_conflict_dimensions(self):
        for tradeoff in ("low", "high"):
            for closeness in ("low", "high"):
                spec = {"id": f"scenario_{tradeoff}_{closeness}",
                        "attribute_tradeoff": tradeoff, "utility_closeness": closeness}
                _, scenario = resolve_scenario(spec, 40)
                metrics = scenario["generation"]["metrics"]
                self.assertEqual(metrics["attribute_tradeoff_fraction"] >= .8, tradeoff == "high")
                self.assertEqual(metrics["uniform_utility_gap"] <= .05, closeness == "high")
                self.assertEqual(scenario, resolve_scenario(spec, 40)[1])

    def test_known_dynamic_frozen_and_factorial_effects(self):
        from itertools import product
        from dft_ai_sim.experiment_runner import atomic_json
        from dft_ai_sim.mechanism_analysis import matched_contrasts
        values = dict(human_only=1, attention_only=3, evaluation_only=5, strict_dual_path=10,
                      frozen_evaluation_only=4, decoupled_dual_path=7)
        values.update({f"factor_{a}{e}{u}": 2*a + 3*e + 4*u + 6*a*e*u
                       for a, e, u in product(range(2), repeat=3)})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = pd.DataFrame([dict(subject_id="s", scenario_id="task", condition=condition,
                status="success", artifact=condition, signal_schedule_id="shared", stop_reason="max_rounds_reached",
                preference_margin=value) for condition, value in values.items()])
            matched_contrasts(rows, rows, root, atomic_json, 4)
            output = pd.read_csv(root / "mechanism_paired_differences.csv").set_index("contrast")["difference"]
            self.assertEqual(output["interaction_dynamic"], 3)
            self.assertEqual(output["interaction_frozen"], 1)
            self.assertEqual(output["interaction_difference"], 2)
            self.assertEqual(output["factorial_attention"], 3.5)
            self.assertEqual(output["factorial_attention_evaluation"], 3)
            self.assertEqual(output["factorial_attention_evaluation_uncertainty"], 6)

    def test_plot_reads_recorded_model_task_and_parameter_strata(self):
        from dft_ai_sim.research_plots import plot_experiment
        with tempfile.TemporaryDirectory() as folder:
            cfg = load_config(FIXTURE)
            cfg.pop("calibration")
            mock = cfg["provider"]
            cfg.update(output=folder, experiment={"id": "e6", "conditions": ["human_only"]},
                       provider={"provider_type": "multi", "models": {"first": mock, "second": mock}},
                       parameters={"lambda_h": [.1, .2]}, scenarios=["wellbeing_default", {"id": "other", "conflict": "high"}])
            cfg["sampling"]["size"] = 1
            cfg["simulation"]["max_rounds"] = 1
            self.assertEqual(run_experiment(cfg, execute=True)["completed"], 8)
            with patch("matplotlib.figure.Figure.savefig"):
                plot_experiment(folder, formats=("svg",))
            plots = Path(folder) / "plots"
            csvs = list(plots.glob("attention_components_*.csv"))
            self.assertEqual(len(csvs), 8)
            strata = []
            for path in csvs:
                data = pd.read_csv(path)
                self.assertEqual(len(data), 5)
                self.assertAlmostEqual(data["value"].sum(), 1.)
                self.assertEqual(len(data[["model_label", "scenario_id", "parameters"]].drop_duplicates()), 1)
                strata.append(tuple(data[["model_label", "scenario_id", "parameters"]].iloc[0]))
            self.assertEqual(len(set(strata)), 8)
