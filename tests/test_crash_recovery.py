from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from dft_ai_sim.deployment import resume_configuration
from dft_ai_sim.experiment_config import load_config, resolve_paths
from dft_ai_sim.experiment_runner import run_experiment
from dft_ai_sim.recovery import RoundJournal, recover_status
from dft_ai_sim.signal_bank import capture, inspect_bank
from dft_ai_sim.token_budget import RequestLedger, request_lock
from dft_ai_sim.usage_reports import read_request_events
from test_experiment_readiness import FIXTURE, LIVE, fake_client, fake_response


USAGE = {"prompt_tokens": 17, "completion_tokens": 9, "total_tokens": 26}


def configuration(output, mode="full"):
    config = resolve_paths(load_config(FIXTURE))
    config.pop("calibration")
    config.update(output=str(output), experiment={"id": "e4", "conditions": ["strict_dual_path"]},
                  sampling={"mode": "fixed", "size": 1}, archiving=mode,
                  logging={"save_trajectory": True, "counterfactual_extension": True},
                  provider={**LIVE, "context_mode": "synthetic_state"},
                  simulation={"max_rounds": 12, "random_seed": 42, "decision_threshold": 0.01})
    return config


def offline_run(config, calls, **kwargs):
    def response(**request):
        calls.append(request)
        return fake_response(USAGE)
    with patch.dict(os.environ, {"OFFLINE_TEST_KEY": "offline-only"}), patch("openai.OpenAI", return_value=fake_client(response)):
        return run_experiment(config, execute=True, allow_live=True, **kwargs)


def artifact(output):
    return json.loads(next(Path(output).glob("**/trajectories/*.json")).read_text(encoding="utf-8"))


def crash_child(output, fault, mode):
    from dft_ai_sim import experiment_runner, recovery

    def intercept(function, selected, *, after):
        def wrapper(*args, **kwargs):
            hit = selected(*args, **kwargs)
            if hit and not after:
                os._exit(77)
            result = function(*args, **kwargs)
            if hit:
                os._exit(77)
            return result
        return wrapper

    if fault.isdigit():
        RoundJournal.stage = intercept(RoundJournal.stage, lambda self, step, *_: step["round_t"] == int(fault), after=True)
    elif fault in {"reserved", "pending", "success"}:
        RequestLedger.record = intercept(RequestLedger.record, lambda self, event: event.get("status") == fault, after=True)
    elif fault == "computed":
        RoundJournal.stage = intercept(RoundJournal.stage, lambda self, step, *_: step["round_t"] == 2, after=False)
    elif fault == "write":
        def fail_write(path, payload):
            if payload["last_completed_round"] == 2:
                path.with_name("partial-write.tmp").write_bytes(b"interrupted temp file")
                os._exit(77)
            write_gzip(path, payload)
        write_gzip = recovery.write_gzip_json
        recovery.write_gzip_json = fail_write
    elif fault in {"before_result", "after_result"}:
        experiment_runner.atomic_json = intercept(experiment_runner.atomic_json,
            lambda path, value: Path(path).parent.name == "trajectories" and value.get("status") == "success",
            after=fault == "after_result")
    offline_run(configuration(output, mode), [])


class CrashRecoveryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="dft recovery 测")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def crash(self, output, fault, mode="full"):
        script = "import sys; sys.path.insert(0, 'tests'); from test_crash_recovery import crash_child; crash_child(*sys.argv[1:])"
        child = subprocess.run([sys.executable, "-c", script, str(output), fault, mode],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        self.assertEqual(child.returncode, 77, child.stderr)

    def compare(self, expected, actual):
        self.assertEqual(expected["result"], actual["result"])
        self.assertEqual(len(expected["trajectory"]), 12)
        self.assertEqual(len(actual["trajectory"]), 12)
        excluded = {"run_id"}
        for left, right in zip(expected["trajectory"], actual["trajectory"], strict=True):
            self.assertEqual({k: v for k, v in left.items() if k not in excluded},
                             {k: v for k, v in right.items() if k not in excluded})
        self.assertTrue(any(row["counterfactual_extension"] for row in actual["trajectory"]))

    def test_hard_exit_at_rounds_one_five_and_ten(self):
        baseline = self.root / "baseline"
        reference_calls = []
        offline_run(configuration(baseline), reference_calls)
        self.assertEqual(len(reference_calls), 12)
        for round_number in (1, 5, 10):
            with self.subTest(round=round_number):
                run = self.root / str(round_number)
                self.crash(run, str(round_number))
                status = recover_status(run)
                self.assertTrue(status["interrupted"])
                self.assertEqual(status["recoverable_jobs"][0]["next_round"], round_number + 1)
                self.assertEqual(status["usage"]["request_count"], round_number)
                calls = []
                offline_run(resume_configuration(run), calls, resume=True)
                self.compare(artifact(baseline), artifact(run))
                self.assertEqual(len(calls), 12 - round_number)
                self.assertEqual(recover_status(run)["usage"]["total_tokens"], 312)

    def test_hard_exit_at_request_and_trajectory_boundaries(self):
        for fault, new_calls, round_number in (("reserved", 12, 0), ("success", 11, 0), ("computed", 10, 1),
                                                ("write", 10, 1), ("before_result", 0, 12), ("after_result", 0, 12)):
            with self.subTest(fault=fault):
                run = self.root / fault
                self.crash(run, fault, "minimal")
                self.assertEqual(recover_status(run)["progress"]["last_completed_round"], round_number)
                calls = []
                result = offline_run(resume_configuration(run), calls, resume=True)
                self.assertEqual(len(calls), new_calls)
                self.assertEqual(artifact(run)["result"]["decision_reason"], "threshold_reached")
                self.assertNotIn("trajectory", artifact(run))
                self.assertEqual(recover_status(run)["usage"]["total_tokens"], 312)
                self.assertEqual(result["completed"] + result["skipped"], 1)

    def test_unknown_request_blocks_and_preserves_usage(self):
        run = self.root / "unknown"
        self.crash(run, "pending")
        config = resume_configuration(run)
        calls = []
        first = offline_run(config, calls, resume=True)
        self.assertEqual(first["stop_reason"], "request_outcome_unknown")
        self.assertEqual(calls, [])
        status = recover_status(run)["usage"]
        self.assertEqual(status["request_outcome_unknown"], 1)
        self.assertIsNone(status["total_tokens"])
        config["recovery"] = {"unknown_request_policy": "retry_with_unknown_usage_record"}
        config["budget"] = {"max_global_tokens": 100000}
        self.assertEqual(offline_run(config, calls, resume=True)["stop_reason"], "budget_exhausted")
        self.assertEqual(calls, [])
        config["budget"] = {}
        offline_run(config, calls, resume=True)
        requests, _ = read_request_events(run)
        self.assertEqual(len(requests), 13)
        self.assertEqual(len(calls), 12)

    def test_corrupt_tail_and_portable_resume(self):
        run = self.root / "source"
        self.crash(run, "5")
        moved = self.root / "other disk location"
        shutil.copytree(run, moved)
        latest = sorted(moved.glob("**/round_checkpoints/*/*.json.gz"))[-1]
        latest.write_bytes(b"broken gzip")
        status = recover_status(moved)
        self.assertEqual(status["recoverable_jobs"][0]["last_completed_round"], 4)
        self.assertEqual(status["recoverable_jobs"][0]["damaged_tail"], latest.name)
        calls = []
        offline_run(resume_configuration(moved), calls, resume=True)
        self.assertEqual(len(calls), 7)
        self.assertEqual(recover_status(moved)["usage"]["cached_response_reuse"], 1)
        self.assertEqual(artifact(moved)["result"]["observed_rounds"], 1)
        self.assertEqual(recover_status(run)["recoverable_jobs"][0]["last_completed_round"], 5)

    def test_budget_resume_and_conflicting_writer(self):
        run = self.root / "budget"
        config = configuration(run)
        config["budget"] = {"max_global_requests": 5}
        calls = []
        self.assertEqual(offline_run(config, calls)["stop_reason"], "budget_exhausted")
        self.assertEqual(len(calls), 5)
        with request_lock(run / ".request.lock"), self.assertRaisesRegex(ValueError, "Another process"):
            offline_run(config, calls, resume=True)
        config["simulation"]["random_seed"] = 44
        with self.assertRaisesRegex(ValueError, "changed"):
            offline_run(config, calls, resume=True)
        config["simulation"]["random_seed"] = 42
        config["budget"]["max_global_requests"] = 15
        offline_run(config, calls, resume=True)
        self.assertEqual(len(calls), 12)
        self.assertEqual(recover_status(run)["usage"]["total_tokens"], 312)

    def test_keyboard_interrupt_preserves_checkpoint_and_replays_moved_bank(self):
        source = self.root / "source"
        bank = source / "signals" / "bank.jsonl"
        config = resolve_paths(load_config(FIXTURE))
        config.pop("calibration")
        config.update(output=str(source / "run"), experiment={"id": "e3", "conditions": ["strict_dual_path"]},
                      simulation={"max_rounds": 3, "random_seed": 42, "decision_threshold": 10})
        config["sampling"]["size"] = 1
        config["signals"]["destination"] = str(bank)
        captured = capture(config, execute=True)
        with bank.open("ab") as handle:
            handle.write(b'{"partial"')
        self.assertEqual(capture(config, execute=True, resume=True)["bank_hash"], captured["bank_hash"])
        config["provider"] = {"provider_type": "replay", "path": str(bank),
                              **{key: captured[key] for key in ("signal_source_id", "signal_trace_id")}}
        reference = self.root / "reference"
        run_experiment({**config, "output": str(reference)}, execute=True)
        stage = RoundJournal.stage
        def interrupt(journal, step, signal, state):
            stage(journal, step, signal, state)
            raise KeyboardInterrupt
        with patch.object(RoundJournal, "stage", interrupt):
            self.assertEqual(run_experiment(config, execute=True)["stop_reason"], "interrupted")
        moved = self.root / "moved"
        shutil.copytree(source, moved)
        moved_bank = moved / bank.relative_to(source)
        self.assertEqual(inspect_bank(moved_bank)["bank_hash"], captured["bank_hash"])
        override = {**config, "provider": {**config["provider"], "path": str(moved_bank)}}
        run_experiment(resume_configuration(moved / "run", override=override), execute=True, resume=True)
        actual, expected = artifact(moved / "run"), artifact(reference)
        self.assertEqual(actual["result"], expected["result"])
        self.assertEqual(actual["mechanical"], expected["mechanical"])
        self.assertEqual(actual["job"]["signal_trace_id"], expected["job"]["signal_trace_id"])
        self.assertEqual(recover_status(moved / "run")["usage"]["request_count"], 0)

    def test_local_model_override_precedence_and_authentication_guard(self):
        from dft_ai_sim.cli import main
        from dft_ai_sim.deployment import MODEL_TEMPLATE, PILOT, initialize
        from dft_ai_sim.experiment_config import PROJECT_ROOT

        for folder in ("configs", "data_source", "dft_ai_sim/prompts"):
            shutil.copytree(PROJECT_ROOT / folder, self.root / folder,
                            ignore=shutil.ignore_patterns("*.local.json", "balanced_sample_builds"))
        shutil.copyfile(PROJECT_ROOT / ".env.example", self.root / ".env.example")
        with (patch("dft_ai_sim.experiment_config.PROJECT_ROOT", self.root),
              patch("dft_ai_sim.deployment.PROJECT_ROOT", self.root), patch("openai.OpenAI") as openai):
            initialize()
            local = self.root / "configs/models.local.json"
            payload = json.loads(local.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["models"]), 5)
            self.assertTrue(all(not spec["enabled"] for spec in payload["models"].values()))
            config = load_config(FIXTURE)
            payload["models"]["model_05"] = {**config["provider"], "enabled": True}
            local.write_text(json.dumps(payload), encoding="utf-8")
            initialize()
            self.assertEqual(load_config(PILOT, local_models=True)["provider"]["models"]["model_05"]["provider_type"], "mock")
            actual = load_config(PILOT, models_file=MODEL_TEMPLATE, local_models=True)
            self.assertEqual(actual["provider"]["models"]["model_05"]["provider_type"], "openai_compatible")
            with redirect_stderr(StringIO()) as stderr:
                self.assertEqual(main(["experiments", "run", "--config", PILOT, "--models-file", MODEL_TEMPLATE,
                                       "--execute", "--non-interactive"]), 2)
            self.assertIn("Live requests require --allow-live", stderr.getvalue())
            openai.assert_not_called()
