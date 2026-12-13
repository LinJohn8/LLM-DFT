"""Experiment configuration, planning, execution and analysis CLI."""
from __future__ import annotations

import argparse
import json
import sys

from .experiment_config import PACKAGES, load_config, make_plan


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m dft_ai_sim.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    experiments = commands.add_parser("experiments").add_subparsers(dest="action", required=True)
    experiments.add_parser("list")
    for action in ("plan", "run"):
        child = experiments.add_parser(action)
        child.add_argument("--config", required=True)
        if action == "run":
            child.add_argument("--execute", action="store_true")
            child.add_argument("--allow-live", action="store_true")
            child.add_argument("--resume", action="store_true")
            child.add_argument("--output")
            child.add_argument("--model", action="append")
            child.add_argument("--scenario", action="append")
            child.add_argument("--condition", action="append")
            child.add_argument("--subject", action="append")
    config_parser = commands.add_parser("config").add_subparsers(dest="action", required=True)
    validate = config_parser.add_parser("validate")
    validate.add_argument("--config", required=True)
    for action in ("analyze", "plot"):
        child = commands.add_parser(action)
        child.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "experiments" and args.action == "list":
            result = PACKAGES
        elif args.command == "config":
            config = load_config(args.config)
            if config["provider"]["provider_type"] == "multi" and not any(
                model.get("enabled", True) for model in config["provider"]["models"].values()
            ):
                result = {"valid": True, "resolved_configuration": config, "plan": None,
                          "note": "Select and configure an E6 model before planning"}
            else:
                result = {"valid": True, "resolved_configuration": config, "plan": make_plan(config)}
        elif args.command == "experiments":
            config = load_config(args.config)
            if getattr(args, "output", None):
                config["output"] = args.output
            if getattr(args, "model", None):
                if config["provider"].get("provider_type") != "multi":
                    raise ValueError("--model requires a multi-model configuration")
                models = config["provider"]["models"]
                if any(name not in models for name in args.model):
                    raise ValueError("Unknown model selection")
                config["provider"] = {"provider_type": "multi",
                                      "models": {name: {**models[name], "enabled": True} for name in args.model}}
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
            else:
                from .experiment_runner import run_experiment
                result = run_experiment(config, execute=args.execute, allow_live=args.allow_live, resume=args.resume)
        elif args.command == "analyze":
            from .experiment_analysis import analyze
            result = analyze(args.output)
        else:
            from .research_plots import plot_experiment
            result = plot_experiment(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if isinstance(result, dict) and result.get("failed", 0):
            return 1
        return 0
    except (ValueError, KeyError, OSError, PermissionError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
