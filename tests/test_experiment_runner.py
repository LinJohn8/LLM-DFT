import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from dft_ai_sim.cli import main
from dft_ai_sim.experiment_config import load_config, make_plan
from dft_ai_sim.experiment_config import parameter_values
from dft_ai_sim.experiment_runner import run_experiment
from dft_ai_sim.experiment_analysis import analyze
from dft_ai_sim.scenarios import resolve_scenario, conflict_metrics


class ExperimentRunnerTest(unittest.TestCase):
    def test_examples_validate_and_plan(self):
        self.assertEqual(parameter_values("gamma_h", {"min": .1, "max": .25, "step": .1}),
                         [.1, .2, .25])
        for path in Path("configs/experiments").glob("*.json"):
            config = load_config(path)
            if config["provider"]["provider_type"] == "multi":
                self.assertEqual(config["experiment"]["id"], "e6")
            else:
                self.assertGreater(make_plan(config)["estimated_trajectories"], 0)
        from dft_ai_sim.cli import main
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(["config", "validate", "--config",
                                   "configs/experiments/e6_cross_llm.example.json"]), 0)
        from dft_ai_sim.experiment_config import PACKAGES
        self.assertIn("strict_dual_path_feedback_off", PACKAGES["e4"])
        self.assertIn("strict_dual_path_feedback_fixed", PACKAGES["e4"])
        self.assertIn("strict_dual_path_noise_off", PACKAGES["e4"])
        self.assertIn("dynamic_attention_fixed_evaluation", PACKAGES["e4"])
        joint = make_plan(load_config("configs/experiments/e5a_parameter_grid.json"))
        self.assertEqual(len(joint["parameter_combinations"]), 18)
        single = make_plan(load_config("configs/experiments/e5a_single_parameter.json"))
        self.assertEqual(len(single["parameter_combinations"]), 3)
        self.assertTrue(all(set(item) == {"gamma_h"} for item in single["parameter_combinations"]))

    def test_synthetic_execution_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["test-a", "test-b"], "DAILY_STRESS": [1, 3],
                          "SUFFICIENT_INCOME": [2, 4]}).to_csv(data, index=False)
            output = directory / "out"
            config = {"experiment": {"id": "e2", "conditions": ["human_only", "strict_dual_path"]},
                      "data": {"path": str(data), "mode": "corrected"},
                      "sampling": {"mode": "fixed", "size": 2},
                      "simulation": {"max_rounds": 2, "random_seed": 4},
                      "provider": {"provider_type": "rule"}, "output": str(output)}
            self.assertEqual(make_plan(config)["estimated_trajectories"], 4)
            with self.assertRaises(PermissionError):
                run_experiment(config)
            self.assertFalse(output.exists())
            first = run_experiment(config, execute=True)
            self.assertEqual(first["failed"], 0, first)
            self.assertEqual(first["completed"], 4)
            resumed = run_experiment(config, execute=True, resume=True)
            self.assertEqual(resumed["skipped"], 4)
            report = analyze(output)
            self.assertEqual(report["success"], 4)
            from dft_ai_sim.research_plots import plot_experiment
            plots = plot_experiment(output, formats=("png",))
            self.assertGreaterEqual(len(plots["generated"]), 8)
            self.assertIn("calibration", plots["unavailable"])
            files = list((output / "trajectories").glob("*.json"))
            artifact = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertIn("base_noise", artifact["trajectory"][0])
            config["simulation"]["max_rounds"] = 3
            with self.assertRaises(ValueError):
                run_experiment(config, execute=True, resume=True)

    def test_live_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e6"}, "data": {"path": str(data)},
                      "provider": {"provider_type": "openai_compatible", "model_id": "test",
                                   "base_url": "https://example.invalid", "api_key_env": "TEST_KEY"},
                      "output": str(Path(directory) / "out")}
            with self.assertRaises(PermissionError):
                run_experiment(config, execute=True)
            self.assertFalse(Path(config["output"]).exists())
            config["provider"]["context_mode"] = "synthetic_state"
            from dft_ai_sim.experiment_config import validate_config
            with self.assertRaises(ValueError):
                validate_config(config)

    def test_mechanical_replay_uses_dft_weight_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"], "DAILY_STRESS": [1]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e3"}, "data": {"path": str(data)},
                      "sampling": {"size": 1}, "simulation": {"max_rounds": 3, "decision_threshold": 10},
                      "provider": {"provider_type": "mock", "attention": [.1, .2, .3, .2, .2],
                          "evaluation": [[.8, .4, .3, .4, .5], [.2, .2, .3, .4, .5], [.4, .2, .3, .7, .5]],
                          "confidence": .8}, "output": str(Path(directory) / "out")}
            result = run_experiment(config, execute=True)
            self.assertEqual(result["failed"], 0)
            path = next((Path(config["output"]) / "trajectories").glob("*.json"))
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(all(item["b2_matches_b3"] for item in record["mechanical"]))
            report = analyze(Path(config["output"]))
            self.assertEqual(report["success"], 1)
            from dft_ai_sim.research_plots import plot_experiment
            plots = plot_experiment(Path(config["output"]), formats=("png",))
            self.assertTrue(any("mechanical_baselines" in name for name in plots["generated"]))

    def test_mechanical_replay_is_independent_of_dft_evaluation_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e3", "conditions": ["human_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 2},
                      "provider": {"provider_type": "mock", "attention": [.2] * 5,
                                   "evaluation": [[.9] * 5, [.2] * 5, [.3] * 5], "confidence": .8},
                      "output": str(directory / "out")}
            self.assertEqual(run_experiment(config, execute=True)["failed"], 0)
            path = next((directory / "out" / "trajectories").glob("*.json"))
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(record["mechanical"][0]["b2_matches_b3"])

    def test_failed_replay_is_recorded_and_resume_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data, replay = directory / "fixture.csv", directory / "signals.jsonl"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            replay.write_text("", encoding="utf-8")
            config = {"experiment": {"id": "e2", "conditions": ["human_only"]}, "data": {"path": str(data)},
                      "provider": {"provider_type": "replay", "path": str(replay), "signal_source_id": "m",
                                   "signal_trace_id": "trace"}, "output": str(directory / "out")}
            self.assertEqual(run_experiment(config, execute=True)["failed"], 1)
            record = json.loads(next((directory / "out" / "trajectories").glob("*.json")).read_text(encoding="utf-8"))
            self.assertEqual(record["stop_reason"], "provider_failure")
            self.assertEqual(run_experiment(config, execute=True, resume=True)["failed"], 1)

    def test_generated_scenario_is_reproducible(self):
        import numpy as np
        spec = {"id": "fixture-task", "conflict": "high"}
        self.assertEqual(resolve_scenario(spec, 7), resolve_scenario(spec, 7))
        name, scenario = resolve_scenario(spec, 7)
        metrics = conflict_metrics(scenario, np.array([[.2] * 5, [.1, .1, .1, .1, .6]]))
        self.assertEqual(name, "fixture-task")
        self.assertGreaterEqual(metrics["subject_mean_top_gap"], 0)

    def test_intervention_diagnostics_are_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"], "DAILY_STRESS": [1]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e4", "conditions": ["strict_dual_path"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 1},
                      "provider": {"provider_type": "mock", "attention": [.6, .1, .1, .1, .1],
                          "evaluation": [[.9, .2, .4, .6, .8], [.1, .8, .3, .7, .2], [.5, .3, .8, .2, .6]],
                          "confidence": .8},
                      "logging": {"intervention_diagnostics": True},
                      "output": str(directory / "out")}
            self.assertEqual(run_experiment(config, execute=True)["failed"], 0)
            artifact = json.loads(next((directory / "out" / "trajectories").glob("*.json")).read_text(encoding="utf-8"))
            self.assertIn("valence_decomposition", artifact["trajectory"][0])
            self.assertIn("cumulative_l2", artifact["trajectory"][0]["intervention_strength"])
            analyze(directory / "out")
            from dft_ai_sim.research_plots import plot_experiment
            plots = plot_experiment(directory / "out", formats=("svg",))
            self.assertTrue(any("intervention_strength.svg" in path for path in plots["generated"]))
            self.assertTrue(any("valence_decomposition.svg" in path for path in plots["generated"]))

    def test_user_cancellation_is_checkpointed_and_resumable(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data, stop = directory / "fixture.csv", directory / "cancel"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            stop.touch()
            config = {"experiment": {"id": "e2", "conditions": ["human_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 2,
                          "stop_signal_file": str(stop)},
                      "provider": {"provider_type": "rule"}, "output": str(directory / "out")}
            first = run_experiment(config, execute=True)
            self.assertEqual(first["cancelled"], 1)
            artifact_path = next((directory / "out" / "trajectories").glob("*.json"))
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            self.assertEqual(artifact["stop_reason"], "user_cancelled")
            stop.unlink()
            resumed = run_experiment(config, execute=True, resume=True)
            self.assertEqual(resumed["completed"], 1)

    def test_multimodel_plan_and_paired_noise(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            models = {"first": {"provider_type": "rule"}, "second": {"provider_type": "rule"}}
            config = {"experiment": {"id": "e6", "conditions": ["human_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 2},
                      "provider": {"provider_type": "multi", "models": models}, "output": str(directory / "out")}
            self.assertEqual(make_plan(config)["estimated_trajectories"], 2)
            result = run_experiment(config, execute=True)
            self.assertEqual(result["completed"], 2)
            files = list((directory / "out").glob("*/trajectories/*.json"))
            self.assertEqual(len(files), 2)
            records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            self.assertEqual(records[0]["trajectory"][0]["base_noise"], records[1]["trajectory"][0]["base_noise"])

    def test_multimodel_validation_does_not_skip_invalid_sampling(self):
        config = json.loads(Path("configs/experiments/e6_cross_llm.example.json").read_text(encoding="utf-8"))
        config["sampling"]["batches"] = 0
        from dft_ai_sim.experiment_config import validate_config
        with self.assertRaises(ValueError):
            validate_config(config)
            report = analyze(directory / "out")
            self.assertEqual(report["success"], 2)
            summary = pd.read_csv(directory / "out" / "analysis" / "cross_model_summary.csv")
            self.assertEqual(set(summary.model_label), {"first", "second"})

    def test_calibration_persists_fixed_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"], "DAILY_STRESS": [1], "SUFFICIENT_INCOME": [2]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e1", "conditions": ["attention_only", "evaluation_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 2},
                      "provider": {"provider_type": "mock", "attention": [.7, .05, .05, .1, .1],
                                   "evaluation": [[.9] * 5, [.2] * 5, [.3] * 5], "confidence": .9},
                      "calibration": {"enabled": True, "target": .005},
                      "output": str(directory / "out")}
            result = run_experiment(config, execute=True)
            self.assertEqual(result["failed"], 0, result)
            files = list((directory / "out" / "trajectories").glob("*.json"))
            records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            self.assertTrue(all(record["calibration"]["matched"] for record in records))
            self.assertEqual(records[0]["calibration"]["lambda_h"], records[1]["calibration"]["lambda_h"])
            self.assertEqual(records[0]["calibration"]["beta_0"], records[1]["calibration"]["beta_0"])

    def test_e1_runs_multiple_nonzero_calibration_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            config = {
                "experiment": {"id": "e1", "conditions": ["attention_only", "evaluation_only"]},
                "data": {"path": str(data)},
                "simulation": {"max_rounds": 2},
                "provider": {"provider_type": "mock", "attention": [.7, .05, .05, .1, .1],
                             "evaluation": [[.9] * 5, [.2] * 5, [.3] * 5], "confidence": .9},
                "calibration": {"enabled": True},
                "parameters": {"target_strength": [.005, .01]},
                "output": str(directory / "out"),
            }
            result = run_experiment(config, execute=True)
            self.assertEqual(result["completed"], 4, result)
            records = [json.loads(path.read_text(encoding="utf-8")) for path in
                       (directory / "out" / "trajectories").glob("*.json")]
            self.assertEqual({item["calibration"]["target"] for item in records}, {.005, .01})
            self.assertTrue(all(item["calibration"]["matched"] for item in records))

    def test_confidence_scan_pairs_fixed_attention_and_evaluation_signals(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["s"]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e2", "conditions": ["attention_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 2},
                      "provider": {"provider_type": "mock", "attention": [.7, .05, .05, .1, .1],
                          "evaluation": [[.9, .2, .4, .6, .8], [.1, .8, .3, .7, .2], [.5, .3, .8, .2, .6]],
                          "confidence": .6},
                      "parameters": {"confidence_override": [.2, .8]},
                      "output": str(directory / "out")}
            self.assertEqual(run_experiment(config, execute=True)["failed"], 0)
            records = [json.loads(path.read_text(encoding="utf-8")) for path in
                       (directory / "out" / "trajectories").glob("*.json")]
            self.assertEqual(records[0]["job"]["signal_trace_id"], records[1]["job"]["signal_trace_id"])
            analyze(directory / "out")
            effects = json.loads((directory / "out" / "analysis" / "confidence_scan.json").read_text(
                encoding="utf-8"))
            self.assertTrue(effects)

    def test_cumulative_calibration_and_extended_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["fixture"]}).to_csv(data, index=False)
            output = directory / "out"
            config = {
                "experiment": {"id": "e1", "conditions": ["attention_only", "evaluation_only"]},
                "data": {"path": str(data)},
                "simulation": {"max_rounds": 3, "decision_threshold": 0, "noise_scale": 0},
                "provider": {"provider_type": "mock", "attention": [.7, .05, .05, .1, .1],
                             "evaluation": [[.9] * 5, [.2] * 5, [.3] * 5], "confidence": .9},
                "calibration": {"enabled": True, "mode": "cumulative_valence_l2", "budget_rounds": 2},
                "parameters": {"target_strength": [.005, .01]},
                "analysis": {"comparison_round": 2, "include_extensions": True, "bootstrap_samples": 8},
                "output": str(output),
            }
            self.assertEqual(make_plan(config)["estimated_trajectories"], 4)
            result = run_experiment(config, execute=True)
            self.assertEqual(result["completed"], 4, result)
            for path in (output / "trajectories").glob("*.json"):
                artifact = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(artifact["result"]["observed_rounds"], 1)
                self.assertTrue(artifact["trajectory"][1]["counterfactual_extension"])
                diagnostic = artifact["calibration"]
                pathway_index = int(artifact["job"]["condition"] == "evaluation_only")
                self.assertAlmostEqual(artifact["trajectory"][1]["intervention_strength"]["cumulative_l2"][
                    pathway_index], diagnostic["target"], delta=1e-5)
            analyze(output)
            fixed = pd.read_csv(output / "analysis" / "fixed_round.csv")
            self.assertEqual(len(fixed), 4)
            self.assertTrue(fixed["used_extension"].all())

    def test_e0_legacy_preprocessing_and_noise(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": [1], "DAILY_STRESS": [1]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e0", "conditions": ["human_only"]},
                      "data": {"path": str(data), "mode": "legacy"}, "simulation": {"max_rounds": 1},
                      "provider": {"provider_type": "rule"}, "output": str(directory / "out")}
            result = run_experiment(config, execute=True)
            self.assertEqual(result["failed"], 0, result)
            record = json.loads(next((directory / "out" / "trajectories").glob("*.json")).read_text(encoding="utf-8"))
            self.assertIsNone(record["trajectory"][0]["base_noise"])
            analyze(directory / "out")
            comparison = json.loads((directory / "out" / "analysis" / "history_difference_report.json").read_text(
                encoding="utf-8"))
            self.assertFalse(comparison["reference_available"])
            self.assertIn("historical random seed", comparison["missing_reference_fields"])

    def test_volatile_rule_provider_accepts_stable_string_id(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = directory / "fixture.csv"
            pd.DataFrame({"subject_id": ["fixture-id"]}).to_csv(data, index=False)
            config = {"experiment": {"id": "e2", "conditions": ["attention_only"]},
                      "data": {"path": str(data)}, "simulation": {"max_rounds": 1,
                          "ai_signal_stability_mode": "volatile"},
                      "provider": {"provider_type": "rule"}, "output": str(directory / "out")}
            self.assertEqual(run_experiment(config, execute=True)["failed"], 0)


if __name__ == "__main__":
    unittest.main()
