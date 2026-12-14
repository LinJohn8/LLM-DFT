import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from dft_ai_sim.config import SimulationConfig
from dft_ai_sim.experiment_config import load_config, make_plan
from dft_ai_sim.experiment_runner import run_experiment
from dft_ai_sim.research_providers import create_provider, set_request_context
from dft_ai_sim.research_plots import plot_experiment
from dft_ai_sim.research_data import preprocess_for_research
from dft_ai_sim.runtime_archive import RequestArchive, inspect_archive
from dft_ai_sim.signal_bank import capture, export_bank, read_bank, signal_plan
from dft_ai_sim.structured_signals import SignalOutputError, check_signal, decode_signal, output_parameters, signal_schema
from dft_ai_sim.token_budget import BudgetExhausted, RequestLedger, normalize_usage
from dft_ai_sim.usage_reports import summarize_usage, totals
from test_experiment_readiness import FIXTURE, LIVE, SCENARIO, SIGNAL, fake_client, fake_response


def openai_response(raw, *, finish="stop", refusal=None):
    result = fake_response({"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30,
                            "completion_tokens_details": {"reasoning_tokens": 4},
                            "prompt_tokens_details": {"cached_tokens": 5}})
    result.choices[0].message = SimpleNamespace(content=raw, refusal=refusal)
    result.choices[0].finish_reason = finish
    return result


class RuntimeContractsTest(unittest.TestCase):
    def provider(self, spec, ledger=None):
        return create_provider(spec, SCENARIO, SimulationConfig(), allow_live=True, ledger=ledger)

    def test_duplicate_rows_need_explicit_identity_policy(self):
        raw = pd.DataFrame({"FRUITS_VEGGIES": [2, 3, 2]})
        with self.assertRaisesRegex(ValueError, "unique subject IDs"):
            preprocess_for_research(raw, "corrected")
        prepared, audit = preprocess_for_research(raw, "corrected", duplicate_row_ids="source_order")
        self.assertEqual(audit["duplicate_rows"], 2)
        ids = prepared["subject_id"].tolist()
        self.assertTrue(ids[0].endswith("-1"))
        self.assertEqual(ids[0][:-1] + "2", ids[2])
        with TemporaryDirectory() as folder:
            csv = Path(folder) / "subjects.csv"
            raw.to_csv(csv, index=False)
            config = load_config(FIXTURE)
            config["data"].update(path=str(csv), duplicate_row_ids="source_order", subject_ids=[ids[2]])
            config["sampling"]["size"] = 1
            self.assertEqual(signal_plan(config)["coverage"]["subject_ids"], [ids[2]])

    def test_validation_codes_and_dynamic_schema(self):
        props = signal_schema(2, 7)["properties"]
        self.assertEqual(props["A_t_ai"]["minItems"], 7)
        self.assertEqual(props["M_t_ai"]["maxItems"], 2)
        self.assertEqual(props["M_t_ai"]["items"]["maxItems"], 7)
        for raw, code in [("{bad}", "invalid_json"), ("{}", "missing_field"),
                          ('{"Q_t_ai":0,"Q_t_ai":1}', "schema_violation"),
                          ('{"Q_t_ai":NaN}', "nonfinite_value"),
                          ('{"Q_t_ai":false}', "schema_violation"), ('{"Q_t_ai":1e999}', "nonfinite_value"),
                          ('{"Q_t_ai":1.1}', "out_of_range"), ('{"Q_t_ai":[]}', "schema_violation")]:
            with self.subTest(raw=raw), self.assertRaisesRegex(SignalOutputError, code):
                check_signal(decode_signal(raw), 2, 7, "confidence")
        for payload, code in [({"A_t_ai": [.4]}, "invalid_shape"),
                              ({"A_t_ai": [.4, .4]}, "attention_not_normalized")]:
            with self.assertRaisesRegex(SignalOutputError, code):
                check_signal(payload, 2, 2, "attention")
        accepted, report = check_signal({"A_t_ai": [.4, .4]}, 2, 2, "attention", repair=True)
        self.assertEqual(accepted["A_t_ai"], [.5, .5])
        self.assertAlmostEqual(report["repair_magnitude"], .2)

    def test_five_slots_and_vendor_transport(self):
        config = load_config("configs/experiments/pilot/e6.json")
        specs = list(config["provider"]["models"].values())
        self.assertEqual([item["model_family"] for item in specs], ["Claude", "GPT", "DeepSeek", "Grok", "Qwen"])
        for spec in specs:
            flags = {"supports_json_schema": True, "supports_strict_schema": True, "supports_json_object": True}
            mode, args = output_parameters({**spec, "capabilities": flags}, 3, 5, "unified")
            if spec["model_family"] == "Claude":
                self.assertEqual(args["extra_body"]["output_config"]["format"]["type"], "json_schema")
            elif spec["model_family"] == "DeepSeek":
                self.assertEqual(mode, "json_object")
            else:
                self.assertTrue(args["response_format"]["json_schema"]["strict"])
        local = json.loads(Path("configs/models.qwen-local.example.json").read_text())["models"]["model_05"]
        local["model_id"] = "offline-qwen"
        local["structured_output_mode"] = "local_grammar"
        local["capabilities"]["supports_local_grammar"] = True
        with patch("openai.OpenAI", return_value=fake_client(lambda **_: fake_response())) as sdk:
            transport = self.provider(local)
            try:
                self.assertEqual(transport.generate_ai_signals({}, 1)["model"], "offline-qwen")
                self.assertFalse(sdk.call_args.kwargs["http_client"].trust_env)
            finally:
                sdk.call_args.kwargs["http_client"].close()
        claude = {**LIVE, "provider_type": "anthropic_compatible", "structured_output_mode": "json_schema",
                  "capabilities": {"supports_json_schema": True, "supports_reasoning_effort": True},
                  "reasoning_settings": {"reasoning_effort": "high"}}
        response = SimpleNamespace(content=[SimpleNamespace(type="text", text=json.dumps(SIGNAL))],
                                   stop_reason="end_turn", usage=SimpleNamespace(model_dump=lambda: {
                                       "input_tokens": 5, "output_tokens": 4, "cache_read_input_tokens": 12,
                                       "cache_creation_input_tokens": 3}))
        callback = Mock(return_value=response)
        with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "fixture-credential"}), patch(
                "anthropic.Anthropic", return_value=SimpleNamespace(messages=SimpleNamespace(create=callback))) as sdk:
            self.assertEqual(self.provider(claude).generate_ai_signals({}, 1)["_audit"]["requests"][0]["total_tokens"], 24)
            self.assertEqual(callback.call_args.kwargs["extra_body"]["output_config"]["effort"], "high")
            self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)

    def test_format_retry_archive_modes_and_replication(self):
        spec = {**LIVE, "format_retries": 1, "numeric_policy": "clip_normalize"}
        changed = {**SIGNAL, "Q_t_ai": 1.2}
        credential = "fixture-secret-that-must-not-appear"
        for mode in ("full", "signals_only", "minimal"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root = Path(folder)
                raw = "Authorization: Bearer " + credential
                callback = Mock(side_effect=[openai_response(raw), openai_response(json.dumps(changed)),
                                             openai_response(json.dumps(SIGNAL))])
                with patch.dict("os.environ", {"OFFLINE_TEST_KEY": credential}), patch(
                        "openai.OpenAI", return_value=fake_client(callback)):
                    journal = root / "request_usage.jsonl"
                    with RequestLedger(journal, archive=RequestArchive(root, mode)) as ledger:
                        provider = self.provider(spec, ledger)
                        job = {"model_label": "model_02", "subject_id": "test-subject", "replicate_id": 1}
                        for replicate in (1, 1, 2):
                            set_request_context(provider, {**job, "replicate_id": replicate})
                            result = provider.generate_ai_signals({}, 1)
                            self.assertEqual(result["_audit"]["original_signal"]["Q_t_ai"], 1.2 if replicate == 1 else .8)
                        self.assertEqual(ledger.totals["total_tokens"], 90)
                        self.assertEqual(ledger.attempts[1]["error_type"], "invalid_json")
                        request_id = ledger.attempts[1]["request_id"]
                    self.assertEqual(callback.call_count, 3)
                    self.assertNotIn(credential, journal.read_text())
                    found = inspect_archive(root, request_id=request_id)
                    self.assertEqual(found["archive_files"], 0 if mode == "minimal" else 3)
                    if mode != "minimal":
                        record, = found["matches"]
                        self.assertEqual(record["validation_errors"], ["invalid_json"])
                        self.assertNotIn(credential, json.dumps(record))
                        self.assertEqual("raw_response_text" in record, mode == "full")

    def test_refusal_and_truncation_are_distinct_billed_failures(self):
        for finish, refusal, code in [("length", None, "truncated_output"), ("stop", "blocked", "model_refusal")]:
            callback = Mock(return_value=openai_response(None, finish=finish, refusal=refusal))
            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "fixture"}), patch(
                    "openai.OpenAI", return_value=fake_client(callback)):
                ledger = RequestLedger()
                with self.assertRaises(Exception) as captured:
                    self.provider(LIVE, ledger).generate_ai_signals({}, 1)
                self.assertEqual(captured.exception.code, code)
                self.assertEqual(ledger.attempts[1]["total_tokens"], 30)

    def test_interrupted_completion_recovery_and_cross_run_deduplication(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            journal = root / "run" / "request_usage.jsonl"
            archive = RequestArchive(journal.parent, "full")
            with RequestLedger(journal, archive=archive) as ledger:
                reservation = ledger.reserve({"model_label": "model_02", "cache_key": "fixture"}, LIVE, "unified", 0)
                with patch.object(ledger, "record", side_effect=OSError("interrupted after archive")):
                    with self.assertRaises(OSError):
                        ledger.complete(reservation, normalize_usage({"prompt_tokens": 4, "completion_tokens": 5}),
                                        accepted_signal=SIGNAL, details={"actual_prompt": "payload"})
                ledger.reserve({"model_label": "model_05"}, {**LIVE, "deployment_mode": "local"}, "unified", 0)
            with RequestLedger(journal, archive=archive) as restored:
                self.assertEqual(restored.totals["pending"], 2)
                restored.recover_archived_requests()
                self.assertEqual(restored.totals["pending"], 1)
                self.assertEqual(restored.cache["fixture"]["accepted_signal"], SIGNAL)
                self.assertEqual(restored.totals["total_tokens"], totals(list(restored.attempts.values()))["total_tokens"])
            backup = root / "copy" / journal.name
            backup.parent.mkdir()
            backup.write_bytes(journal.read_bytes())
            report = summarize_usage(root, root / "reports")
            self.assertEqual(report["request_count"], 2)
            self.assertEqual(report["new_cloud_api_tokens"], 9)
            self.assertEqual(report["unknown_usage_requests"], 1)
            self.assertNotIn("payload", journal.read_text())

    def test_model_request_stop_is_isolated(self):
        ledger = RequestLedger(settings={"max_requests_per_model": 1, "max_global_requests": 2})
        usage = normalize_usage({"prompt_tokens": 4, "completion_tokens": 5})
        for model in ("a", "b"):
            reservation = ledger.reserve({"model_label": model}, LIVE, "unified", 0)
            ledger.complete(reservation, usage)
            if model == "a":
                with self.assertRaises(BudgetExhausted) as exc:
                    ledger.reserve({"model_label": model}, LIVE, "unified", 0)
                self.assertEqual(exc.exception.scope, "model")
        with self.assertRaises(BudgetExhausted) as exc:
            ledger.reserve({"model_label": "c"}, LIVE, "unified", 0)
        self.assertEqual(exc.exception.scope, "global")

    def test_union_coverage_and_signals_only_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(FIXTURE)
            config.update(random_seeds=[42, 73, 109], sampling={"mode": "random", "size": 1, "batches": 2})
            config["signals"]["destination"] = str(root / "bank.jsonl")
            plan = signal_plan(config)
            self.assertEqual(plan["coverage"]["subject_ids"], ["mock_subject_01", "mock_subject_02"])
            self.assertEqual(len(plan["coverage"]["batches_by_seed"]["42"]), 2)
            bank = capture(config, execute=True)
            self.assertEqual(bank["records"], 6)
            self.assertEqual(len(read_bank(bank["bank"])), 6)
            config.pop("random_seeds")
            config.pop("calibration")
            config.update(experiment={"id": "e6", "conditions": ["strict_dual_path"]},
                          archiving="signals_only", output=str(root / "run"), sampling={"size": 1})
            self.assertEqual(run_experiment(config, execute=True)["completed"], 1)
            self.assertEqual(export_bank(config["output"], root / "export.jsonl")["sequences"], 1)
            self.assertEqual(make_plan(load_config(FIXTURE))["archiving"]["mode"], "full")

    def test_runtime_plots_and_priced_usage_use_recorded_data(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            config = load_config(FIXTURE)
            config.pop("calibration")
            config.update(experiment={"id": "e6", "conditions": ["strict_dual_path"]}, provider=LIVE,
                          output=folder, sampling={"size": 1}, simulation={"max_rounds": 1},
                          budget={"input_price_per_million": 2., "output_price_per_million": 4.,
                                  "cached_input_price_per_million": 1., "reasoning_price_per_million": 5.,
                                  "currency": "USD"})
            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "fixture"}), patch(
                    "openai.OpenAI", return_value=fake_client(lambda **_: openai_response(json.dumps(SIGNAL)))):
                self.assertEqual(run_experiment(config, execute=True, allow_live=True)["completed"], 1)
            usage = json.loads((root / "token_usage_total.json").read_text())
            self.assertEqual(usage["total_tokens"], 30)
            self.assertAlmostEqual(usage["estimated_cloud_cost_by_currency"]["USD"], 79 / 1_000_000)
            plot_experiment(root, formats=("png",))
            recorded = next(root.glob("plots/request_total_tokens_*.csv")).read_text()
            self.assertIn("wellbeing_default,strict_dual_path", recorded)
            self.assertIn(",total_tokens,30", recorded)
            self.assertTrue(list(root.glob("plots/validated_signal_distribution*.png")))

    def test_minimal_experiment_keeps_result_and_budget_without_trajectory(self):
        with TemporaryDirectory() as folder:
            config = load_config(FIXTURE)
            config.pop("calibration")
            config.update(experiment={"id": "e6", "conditions": ["strict_dual_path"]}, provider=LIVE,
                          output=folder, sampling={"size": 1}, archiving="minimal")
            with patch.dict("os.environ", {"OFFLINE_TEST_KEY": "fixture"}), patch(
                    "openai.OpenAI", return_value=fake_client(lambda **_: openai_response(json.dumps(SIGNAL)))):
                self.assertEqual(run_experiment(config, execute=True, allow_live=True)["completed"], 1)
                self.assertEqual(run_experiment(config, execute=True, allow_live=True, resume=True)["skipped"], 1)
            root = Path(folder)
            artifact = json.loads(next(root.glob("trajectories/*.json")).read_text())
            self.assertNotIn("trajectory", artifact)
            self.assertNotIn("signals", artifact)
            self.assertTrue((root / "token_usage_by_request.jsonl").stat().st_size)
            self.assertEqual(inspect_archive(root)["archive_files"], 0)
