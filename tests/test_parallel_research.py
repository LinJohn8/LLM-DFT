from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import patch

import httpx
from openai import APITimeoutError
import pandas as pd

from dft_ai_sim.cli import main
from dft_ai_sim.experiment_runner import run_experiment
from dft_ai_sim.rate_limit import wait_for_rate_limit
from dft_ai_sim.signal_bank import capture, inspect_bank, read_bank
from dft_ai_sim.usage_reports import read_request_events
from dft_ai_sim.token_budget import BudgetExhausted, RequestLedger, normalize_usage
from test_experiment_readiness import LIVE, fake_client, fake_response


USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
CONDITIONS = ["human_only", "attention_only", "evaluation_only", "original_full_ai",
              "strict_dual_path", "decoupled_dual_path"]


def config_for(root, subjects):
    fixture = root / "subjects.csv"
    pd.DataFrame({"subject_id": [f"subject-{i}" for i in range(subjects)]}).to_csv(fixture, index=False)
    return {
        "execution_mode": "live",
        "experiment": {"id": "e6", "conditions": ["strict_dual_path"]},
        "data": {"path": str(fixture), "synthetic": True},
        "simulation": {"max_rounds": 1, "decision_threshold": 10},
        "provider": {"provider_type": "multi", "models": {
            f"slot{i}": {**LIVE, "model_id": f"mock-{i}", "max_concurrency": 20} for i in range(5)
        }},
        "output": str(root / "run"),
        "budget": {"max_concurrency": 100, "strict": True, "max_global_requests": subjects * 5},
    }


class ParallelResearchTest(unittest.TestCase):
    def test_rate_wait_does_not_hold_the_lock_across_models(self):
        waiting, release = Event(), Event()

        def delay(_):
            waiting.set()
            if not release.wait(5):
                raise TimeoutError("Rate limiter was not released")

        with patch("dft_ai_sim.rate_limit._LAST_REQUEST", {}), patch("dft_ai_sim.rate_limit.time.sleep", side_effect=delay):
            wait_for_rate_limit("slow", 30)
            with ThreadPoolExecutor(max_workers=5) as pool:
                slow = pool.submit(wait_for_rate_limit, "slow", 30)
                try:
                    self.assertTrue(waiting.wait(5))
                    for model in range(4):
                        pool.submit(wait_for_rate_limit, f"other-{model}", 30).result(timeout=2)
                finally:
                    release.set()
                slow.result(timeout=5)

    def test_hundred_in_flight_with_durable_accounting_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = config_for(root, 20)
            config["budget"].update(max_requests_per_model=20, max_global_tokens=1_000_000)
            barrier = Barrier(100, timeout=40)
            counts = {}
            guard = Lock()

            def generate(model, **_):
                with guard:
                    counts[model] = counts.get(model, 0) + 1
                barrier.wait()
                return fake_response(USAGE)

            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch(
                    "openai.OpenAI", return_value=fake_client(generate)):
                result = run_experiment(config, execute=True, allow_live=True)
                self.assertEqual((result["completed"], result["failed"]), (100, 0), result)
                resumed = run_experiment(config, execute=True, allow_live=True, resume=True)
                self.assertEqual(resumed["skipped"], 100, resumed)
            self.assertEqual(counts, {f"mock-{i}": 20 for i in range(5)})
            requests, _ = read_request_events(root / "run")
            self.assertEqual(len(requests), 100)
            self.assertEqual(sum(event["total_tokens"] for event in requests.values()), 1000)
            self.assertEqual(len({event["attempt"] for event in requests.values()}), 100)

    def test_unknown_circuit_only_pauses_affected_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = config_for(root, 8)
            config["budget"]["max_global_tokens"] = 1_000_000
            config["recovery"] = {"max_consecutive_unknown_per_model": 2}
            config["provider"]["models"]["slot0"]["max_concurrency"] = 1

            def generate(model, **_):
                if model == "mock-0":
                    raise APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))
                return fake_response(USAGE)

            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch(
                    "openai.OpenAI", return_value=fake_client(generate)):
                result = run_experiment(config, execute=True, allow_live=True)
            self.assertEqual(result["models"]["slot0"]["stop_reason"], "model_paused")
            self.assertEqual(result["completed"], 32)
            requests, _ = read_request_events(root / "run")
            unknown = [event for event in requests.values() if event["status"] == "request_outcome_unknown"]
            self.assertEqual(len(unknown), 2)
            self.assertTrue(all(event["model_label"] == "slot0" and event["total_tokens"] is None for event in unknown))

    def test_token_reservations_wait_for_actual_usage_under_both_caps(self):
        for limit in ("max_global_tokens", "max_total_tokens_per_model"):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as folder:
                with (RequestLedger(Path(folder) / "request_usage.jsonl",
                                    {limit: 830, "max_concurrency": 100}, parallel=True) as ledger,
                      ThreadPoolExecutor(max_workers=20) as pool):
                    def request(index):
                        try:
                            ticket = ledger.reserve({"model_label": "shared"}, LIVE, "unified", index, prepare=True)
                        except BudgetExhausted as exc:
                            return exc.scope
                        ledger.complete(ledger.dispatch(ticket), normalize_usage(USAGE))
                        return "success"
                    outcomes = list(pool.map(request, range(20)))
                    self.assertEqual(outcomes.count("success"), 2)
                    self.assertEqual(ledger.totals["total_tokens"], 20)
                    self.assertEqual(ledger.totals["reserved_total_tokens"], 0)
                    self.assertEqual(set(outcomes), {"success", "global" if limit == "max_global_tokens" else "model"})

    def test_capture_manifest_resumes_and_replays_all_conditions(self):
        for protocol, expected in (("fixed_temporal_sequence", 20), ("constant_reference", 10)):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                config = config_for(root, 2)
                config["experiment"]["conditions"] = CONDITIONS
                config.update(execution_mode="signal_bank_replay", random_seeds=[42, 73], replicates=2)
                config["simulation"]["max_rounds"] = 2
                config["budget"].update(max_global_requests=expected, max_global_tokens=100_000)
                config["signals"] = {"destination": str(root / "bank.jsonl"), "protocol": protocol}
                calls = []

                def generate(**_):
                    calls.append(1)
                    return fake_response(USAGE)

                with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch(
                        "openai.OpenAI", return_value=fake_client(generate)):
                    report = capture(config, execute=True, allow_live=True)
                    again = capture(config, execute=True, allow_live=True, resume=True)
                self.assertEqual(len(calls), expected)
                self.assertEqual(again["replay_models_file"], report["replay_models_file"])
                for bank in report["models"].values():
                    self.assertEqual(bank["bank_hash"], inspect_bank(bank["bank"])["bank_hash"])
                    self.assertEqual(len(read_bank(bank["bank"])), expected // 5)
                config_path = root / "replay.json"
                config_path.write_text(json.dumps(config), encoding="utf-8")
                with patch("openai.OpenAI", side_effect=AssertionError("Replay dispatched a request")) as client:
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        code = main(["experiments", "run", "--config", str(config_path),
                                     "--models-file", report["replay_models_file"], "--execute"])
                self.assertEqual(code, 0)
                client.assert_not_called()
                artifacts = [json.loads(path.read_text(encoding="utf-8"))
                             for path in (root / "run").rglob("trajectories/*.json")]
                self.assertEqual(len(artifacts), 240)
                self.assertEqual({item["job"]["condition"] for item in artifacts}, set(CONDITIONS))
                for item in artifacts:
                    self.assertEqual(item["execution_mode"], "signal_bank_replay")
                    self.assertTrue({"W_next", "M_next", "U", "S", "V", "P"} <= item["trajectory"][0].keys())
                self.assertEqual(read_request_events(root / "run")[0], {})

    def test_capture_reports_global_request_cap_when_retries_are_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = config_for(root, 2)
            config["execution_mode"] = "signal_bank_replay"
            config["budget"]["max_global_tokens"] = 100_000
            config["signals"] = {"destination": str(root / "bank.jsonl"), "protocol": "constant_reference"}
            for spec in config["provider"]["models"].values():
                spec["format_retries"] = 1
            started = Barrier(10, timeout=15)

            def generate(**_):
                started.wait()
                response = fake_response(USAGE)
                response.choices[0].message.content = "invalid JSON"
                return response

            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "mock"}), patch(
                    "openai.OpenAI", return_value=fake_client(generate)):
                result = capture(config, execute=True, allow_live=True)
            self.assertEqual(result["stop_reason"], "budget_exhausted")
            self.assertEqual(result["budget_scope"], "global")
            self.assertEqual((result["request_count"], result["failed_request_count"]), (10, 10))
            self.assertEqual(len(result["models"]), 5)
            self.assertTrue(all(report["stop_reason"] == "budget_exhausted" for report in result["models"].values()))
            self.assertNotIn("replay_models_file", result)
            budget = json.loads((root / "bank.jsonl.budget" / "budget_actual.json").read_text(encoding="utf-8"))
            self.assertEqual(budget["stop_reason"], "budget_exhausted")
            self.assertEqual(budget["budget_scope"], "global")
