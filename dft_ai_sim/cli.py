"""Experiment configuration, planning, execution and analysis CLI."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .experiment_config import PACKAGES, load_config, make_plan, project_path


def _select_models(config, labels):
    if not labels:
        return config
    if config["provider"].get("provider_type") != "multi":
        raise ValueError("--model requires a multi-model configuration")
    models = config["provider"]["models"]
    if any(name not in models for name in labels):
        raise ValueError("Unknown model selection")
    return {**config, "provider": {"provider_type": "multi",
            "models": {name: {**models[name], "enabled": True} for name in labels}}}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dft_ai_sim.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    experiments = commands.add_parser("experiments").add_subparsers(dest="action", required=True)
    experiments.add_parser("list")
    status = experiments.add_parser("status")
    status.add_argument("--output", required=True)
    recovery = commands.add_parser("recovery").add_subparsers(dest="action", required=True)
    for name in ("inspect", "plan", "resume"):
        child = recovery.add_parser(name)
        child.add_argument("--output", required=True)
        if name == "resume":
            for flag in ("execute", "allow-live"):
                child.add_argument("--" + flag, action="store_true")
            child.add_argument("--old-root")
            child.add_argument("--config")
    setup = commands.add_parser("setup").add_subparsers(dest="action", required=True)
    for action in ("initialize", "configure-models", "show-models", "menu"):
        setup.add_parser(action)
    batch = experiments.add_parser("batch-plan")
    batch.add_argument("--manifest", required=True)
    batch.add_argument("--package", action="append", choices=PACKAGES)
    batch.add_argument("--example-models", action="store_true",
                       help="Plan with the manifest configurations' model templates")
    for action in ("plan", "run"):
        child = experiments.add_parser(action)
        child.add_argument("--config", required=True)
        child.add_argument("--models-file")
        child.add_argument("--execution-mode", choices=("live", "signal_bank_replay"))
        child.add_argument("--model", action="append")
        child.add_argument("--scenario", action="append")
        child.add_argument("--condition", action="append")
        child.add_argument("--subject", action="append")
        if action == "run":
            child.add_argument("--execute", action="store_true")
            child.add_argument("--allow-live", action="store_true")
            child.add_argument("--resume", action="store_true")
            child.add_argument("--output")
            child.add_argument("--archive", choices=("full", "signals_only", "minimal"))
            child.add_argument("--non-interactive", action="store_true")
    budget = commands.add_parser("budget").add_subparsers(dest="action", required=True)
    estimate = budget.add_parser("estimate")
    estimate.add_argument("--config", required=True)
    estimate.add_argument("--capture", action="store_true")
    estimate.add_argument("--model", action="append")
    estimate.add_argument("--models-file")
    usage = commands.add_parser("usage").add_subparsers(dest="action", required=True).add_parser("summarize")
    usage.add_argument("--output", required=True)
    for flag in ("destination", "model", "experiment", "start", "end"):
        usage.add_argument("--" + flag)
    archive = commands.add_parser("archive").add_subparsers(dest="action", required=True).add_parser("inspect")
    archive.add_argument("--output", required=True)
    for flag in ("request-id", "model", "subject"):
        archive.add_argument("--" + flag)
    archive.add_argument("--round", type=int)
    signals = commands.add_parser("signals").add_subparsers(dest="action", required=True)
    for action in ("plan", "capture"):
        child = signals.add_parser(action)
        child.add_argument("--config", required=True)
        child.add_argument("--model", action="append")
        child.add_argument("--models-file")
        child.add_argument("--capture-protocol", choices=("fixed_temporal_sequence", "constant_reference"))
        child.add_argument("--destination")
        child.add_argument("--max-global-requests", type=int)
        if action == "capture":
            for flag in ("execute", "allow-live", "resume"):
                child.add_argument("--" + flag, action="store_true")
    for action in ("validate", "inspect"):
        child = signals.add_parser(action)
        child.add_argument("--bank", required=True)
        child.add_argument("--rounds", type=int)
    export = signals.add_parser("export")
    export.add_argument("--output", required=True)
    export.add_argument("--destination", required=True)
    export.add_argument("--condition")
    config_parser = commands.add_parser("config").add_subparsers(dest="action", required=True)
    validate = config_parser.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.add_argument("--models-file")
    for action in ("analyze", "plot"):
        child = commands.add_parser(action)
        child.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        def configured(path):
            return load_config(path, models_file=getattr(args, "models_file", None), local_models=True)
        if args.command == "setup":
            from .deployment import initialize, configure_models, show_models, menu
            result = {"initialize": initialize, "configure-models": configure_models,
                      "show-models": show_models, "menu": menu}[args.action]()
        elif args.command == "recovery" or (args.command == "experiments" and args.action == "status"):
            from .recovery import recover_status
            output = project_path(args.output)
            if args.action == "resume":
                from .experiment_runner import run_experiment
                from .deployment import resume_configuration, load_local_environment
                config = resume_configuration(output, args.old_root, configured(args.config) if args.config else None)
                load_local_environment()
                result = run_experiment(config, execute=args.execute, allow_live=args.allow_live, resume=True)
            else:
                result = recover_status(output)
        elif args.command == "experiments" and args.action == "list":
            result = PACKAGES
        elif args.command == "experiments" and args.action == "batch-plan":
            path = project_path(args.manifest)
            entries = json.loads(path.read_text(encoding="utf-8"))
            from .experiment_config import resolve_paths
            result = {name: make_plan(resolve_paths(item)) for name, location in entries.items()
                      if (item := load_config(path.parent / location, local_models=not args.example_models))
                      ["experiment"]["id"] in (args.package or PACKAGES)}
        elif args.command == "budget":
            config = _select_models(configured(args.config), args.model)
            plan = make_plan(config)
            if args.capture or (plan["execution_mode"] == "signal_bank_replay" and plan["requires_live"]):
                from .signal_bank import signal_plan
                plan = signal_plan(config)
                result = plan.get("capture_budget", plan["token_budget"])
            else:
                result = plan["token_budget"]
        elif args.command == "usage":
            from .usage_reports import summarize_usage
            result = summarize_usage(project_path(args.output), project_path(args.destination or Path(args.output) / "usage_summary"),
                                     model=args.model, experiment=args.experiment, start=args.start, end=args.end)
        elif args.command == "archive":
            from .runtime_archive import inspect_archive
            result = inspect_archive(project_path(args.output), request_id=args.request_id, model=args.model,
                                     subject=args.subject, round_t=args.round)
        elif args.command == "signals":
            from .signal_bank import capture, export_bank, inspect_bank, signal_plan
            if args.action == "export":
                result = export_bank(project_path(args.output), project_path(args.destination), source_condition=args.condition)
            elif args.action in {"validate", "inspect"}:
                result = inspect_bank(project_path(args.bank))
                gaps = any(row["missing_rounds"] or (args.rounds and row["last_round"] < args.rounds)
                           for row in result["coverage"])
                if args.action == "validate" and gaps:
                    raise ValueError("Signal Bank has missing rounds or is shorter than the requested horizon")
            else:
                config = _select_models(configured(args.config), args.model)
                if args.capture_protocol:
                    config["signals"] = {**config.get("signals", {}), "protocol": args.capture_protocol}
                if args.destination:
                    config["signals"] = {**config.get("signals", {}), "destination": str(project_path(args.destination))}
                if args.max_global_requests is not None:
                    config["budget"] = {**config.get("budget", {}), "max_global_requests": args.max_global_requests}
                if args.action == "plan":
                    result = signal_plan(config)
                else:
                    from .deployment import load_local_environment
                    load_local_environment()
                    result = capture(config, execute=args.execute, allow_live=args.allow_live, resume=args.resume)
        elif args.command == "config":
            config = configured(args.config)
            if config["provider"]["provider_type"] == "multi" and not any(
                model.get("enabled", True) for model in config["provider"]["models"].values()
            ):
                result = {"valid": True, "resolved_configuration": config, "plan": None,
                          "note": "Select and configure an E6 model before planning"}
            else:
                result = {"valid": True, "resolved_configuration": config, "plan": make_plan(config)}
        elif args.command == "experiments":
            config = _select_models(configured(args.config), args.model)
            if args.execution_mode:
                config["execution_mode"] = args.execution_mode
            if getattr(args, "archive", None):
                config["archiving"] = args.archive
            if getattr(args, "output", None):
                config["output"] = str(project_path(args.output))
            if getattr(args, "scenario", None):
                scenarios = config.get("scenarios", ["wellbeing_default"])
                selected = [item for item in scenarios if (item if isinstance(item, str) else item["id"]) in args.scenario]
                if len(selected) != len(set(args.scenario)):
                    raise ValueError("Unknown or duplicate scenario selection")
                config["scenarios"] = selected
            if getattr(args, "condition", None):
                available = config["experiment"].get("conditions", PACKAGES[config["experiment"]["id"]])
                if any(item not in available for item in args.condition):
                    raise ValueError("Unknown condition selection")
                config["experiment"]["conditions"] = args.condition
            if getattr(args, "subject", None):
                config["data"]["subject_ids"] = args.subject
                config.setdefault("sampling", {})["size"] = len(args.subject)
            if args.action == "plan":
                result = make_plan(config)
                if result["execution_mode"] == "signal_bank_replay" and result["requires_live"]:
                    from .signal_bank import signal_plan
                    result = signal_plan(config)
                    result["token_budget"] = result["capture_budget"]
            else:
                from .experiment_runner import run_experiment
                from .deployment import load_local_environment
                load_local_environment()
                if args.execute:
                    plan = make_plan(config)
                    print(json.dumps(plan, ensure_ascii=False), file=sys.stderr)
                    if plan["requires_live"] and not args.allow_live:
                        raise PermissionError("Live requests require --allow-live")
                    if config.get("stage") in {"pilot", "research"} and sys.stdin.isatty() and not args.non_interactive:
                        print("Execute the displayed plan and archive mode? [y/N] " , end="", file=sys.stderr, flush=True)
                        if sys.stdin.readline().strip().lower() not in {"y", "yes"}:
                            return 1
                result = run_experiment(config, execute=args.execute, allow_live=args.allow_live, resume=args.resume)
        elif args.command == "analyze":
            from .experiment_analysis import analyze
            result = analyze(project_path(args.output))
        else:
            from .research_plots import plot_experiment
            result = plot_experiment(project_path(args.output))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if isinstance(result, dict) and (result.get("failed", 0) or result.get("stop_reason")):
            return 1
        return 0
    except (ValueError, KeyError, OSError, PermissionError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Use recovery plan to inspect an existing run.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
