"""Local configuration and portable experiment entry points."""
from __future__ import annotations

from copy import deepcopy
from getpass import getpass
import json
from pathlib import Path
import sys

from .experiment_config import PROJECT_ROOT, load_config, make_plan, project_path, resolve_paths, validate_config

PILOT = "configs/experiments/pilot/e6.json"
MOCK = "configs/experiments/examples/mock_capture.json"
LOCAL_MODELS = "configs/models.local.json"
MODEL_TEMPLATE = "configs/models.research.example.json"


def load_local_environment():
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def initialize():
    from .experiment_runner import atomic_json
    for name in ("outputs", "local_reports", "checkpoints", "migrations"):
        project_path(name).mkdir(exist_ok=True)
    local = project_path(LOCAL_MODELS)
    if not local.exists():
        payload = json.loads(project_path(MODEL_TEMPLATE).read_text(encoding="utf-8"))
        for model in payload["models"].values():
            model["enabled"] = False
        atomic_json(local, payload)
    try:
        with project_path(".env").open("xb") as handle:
            handle.write(project_path(".env.example").read_bytes())
    except FileExistsError:
        pass
    for name in ("attribute_salience", "confidence", "option_scores", "unified_signals"):
        if not project_path(f"dft_ai_sim/prompts/{name}_prompt.md").is_file():
            raise FileNotFoundError(f"Missing prompt template: {name}")
    for path in (PILOT, MOCK):
        make_plan(resolve_paths(load_config(path)))
    load_config(PILOT, local_models=True)
    return {"initialized": True, "next": "Run configure_models or start_research from this checkout."}


def show_models():
    path = project_path(LOCAL_MODELS)
    if not path.is_file():
        path = project_path(MODEL_TEMPLATE)
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    fields = ("model_family", "model_id", "enabled", "provider_type", "deployment_mode", "structured_output_mode")
    return {"file": str(path), "models": {name: {key: spec.get(key) for key in fields} for name, spec in models.items()}}


def configure_models():
    from dotenv import set_key
    from .experiment_runner import atomic_json
    if not sys.stdin.isatty():
        raise ValueError("Model configuration requires an interactive terminal")
    initialize()
    local = project_path(LOCAL_MODELS)
    models = json.loads(local.read_text(encoding="utf-8"))["models"]
    print("Model capabilities require a separate Pilot.")
    while True:
        for index, (slot, item) in enumerate(models.items(), 1):
            print(f"{index}. {slot} {item.get('model_family', '')} enabled={item.get('enabled', True)}")
        selection = input("Model number (Enter to finish): " ).strip()
        if not selection:
            return show_models()
        if not selection.isdecimal() or not 1 <= int(selection) <= len(models):
            continue
        slot = list(models)[int(selection) - 1]
        spec = deepcopy(models[slot])
        def ask(owner, key, cast=str):
            value = input(f"{key} [{owner.get(key, '')}]: " ).strip()
            if value:
                owner[key] = cast(value)
        def yes_no(value):
            return {"y": True, "n": False}[value.lower()]
        try:
            ask(spec, "enabled", yes_no)
            if spec.get("enabled", True):
                for key in ("model_id", "base_url", "deployment_mode", "structured_output_mode"):
                    ask(spec, key)
                if spec.get("deployment_mode") == "local":
                    print("Start the loopback inference service separately.")
                    spec.pop("api_key_env", None)
                else:
                    spec.setdefault("api_key_env", f"LLM_{slot.upper()}_API_KEY")
                caps = spec.setdefault("capabilities", {})
                for key in ("json_object", "json_schema", "strict_schema", "schema_constraints", "local_grammar",
                            "temperature", "top_p", "seed", "reasoning_effort", "usage_reporting", "cached_token_reporting"):
                    ask(caps, "supports_" + key, yes_no)
                for key, cast in (("temperature", float), ("max_tokens", int), ("requests_per_minute", float)):
                    ask(spec, key, cast)
                for key in ("max_requests_per_model", "max_total_tokens_per_model"):
                    ask(spec.setdefault("token_budget", {}), key, int)
            candidate = {**models, slot: spec}
            config = load_config(PILOT)
            config["provider"]["models"] = candidate
            validate_config(config)
            if spec.get("enabled", True) and spec.get("api_key_env"):
                secret = getpass("API key (Enter to keep existing): " )
                if secret:
                    set_key(str(project_path(".env")), spec["api_key_env"], secret)
            atomic_json(local, {"models": candidate})
            models = candidate
        except (ValueError, KeyError) as exc:
            print(f"Configuration rejected: {exc}", file=sys.stderr)


def resume_configuration(output, old_root=None, override=None):
    output = Path(output).resolve()
    saved = output / "run_configuration.json"
    if not saved.is_file():
        raise FileNotFoundError("Run configuration missing. Use experiments run --config ... --resume for older runs.")
    config = deepcopy(override or json.loads(saved.read_text(encoding="utf-8"))["configuration"])
    if old_root and not override:
        from pathlib import PurePosixPath, PureWindowsPath
        flavor = PureWindowsPath if PureWindowsPath(old_root).drive else PurePosixPath
        previous = flavor(old_root)
        if not previous.is_absolute():
            raise ValueError("--old-root must be the original absolute project path")
        def relocate(owner, keys):
            for key in keys:
                if owner.get(key):
                    location = flavor(owner[key])
                    if location.is_relative_to(previous):
                        owner[key] = str(Path(*location.relative_to(previous).parts))
        relocate(config["data"], ("path", "normalization_path"))
        relocate(config["experiment"], ("reference_manifest",))
        relocate(config.get("signals", {}), ("destination",))
        relocate(config.get("simulation", {}), ("stop_signal_file",))
        for model in config["provider"].get("models", {"default": config["provider"]}).values():
            relocate(model, ("path",))
    return resolve_paths({**config, "output": str(output)})


def menu():
    from .cli import _select_models, main
    from .recovery import recover_status
    from .signal_bank import signal_plan

    if not sys.stdin.isatty():
        raise ValueError("Use explicit CLI arguments for non-interactive execution")
    actions = (
        ("Check setup", "setup initialize", None),
        ("Configure models", "setup configure-models", None),
        ("Show models", "setup show-models", None),
        ("Plan and estimate tokens", "experiments plan", MOCK),
        ("Run a Pilot", "experiments run", PILOT),
        ("Run offline or Replay", "experiments run", MOCK),
        ("Capture a Signal Bank", "signals capture", MOCK),
        ("Run E6", "experiments run", "configs/experiments/research/e6.json"),
        ("Resume a run", "recovery resume", None),
        ("Inspect a run", "experiments status", None),
        ("Summarize token usage", "usage summarize", None),
        ("Analyze results", "analyze", None),
        ("Plot results", "plot", None),
    )
    while True:
        for number, (label, _, _) in enumerate(actions, 1):
            print(f"{number}. {label}")
        print("0. Exit")
        try:
            choice = input("Selection: ").strip()
        except (EOFError, KeyboardInterrupt):
            return {"closed": True}
        if choice in {"0", ""}:
            return {"closed": True}
        if not choice.isdecimal() or not 1 <= int(choice) <= len(actions):
            continue
        number = int(choice)
        _, action, default = actions[number - 1]
        command = action.split()
        try:
            config = None
            if default:
                path = input(f"Configuration [{default}]: ").strip() or default
                command += ["--config", path]
                config = load_config(path, local_models=True)
                if config["provider"]["provider_type"] == "multi":
                    selection = input("Model slots, comma-separated (Enter for enabled slots): ").strip()
                    labels = [label.strip() for label in selection.split(",")] if selection else []
                    config = _select_models(config, labels)
                    for label in labels:
                        command += ["--model", label]
            elif number >= 9:
                if number == 9:
                    for path in sorted(project_path("outputs").glob("**/run_configuration.json")):
                        print(path.parent)
                output = input("Output directory [outputs]: ").strip() or "outputs"
                command += ["--output", output]
                if number == 9:
                    print(json.dumps(recover_status(project_path(output)), ensure_ascii=False, indent=2))
                    config = resume_configuration(project_path(output))
            if number in {5, 6, 8}:
                output = input(f"Output directory [{config['output']}]: ").strip()
                if output:
                    config["output"] = str(project_path(output))
                    command += ["--output", output]
                mode = input("Archive [full/signals_only/minimal] (Enter for full): ").strip() or "full"
                config["archiving"] = mode
                command += ["--archive", mode, "--non-interactive"]
            if number in {5, 6, 7, 8, 9}:
                plan = signal_plan(config) if number == 7 else make_plan(config)
                live = plan["requires_live"]
                if number == 6 and live:
                    raise ValueError("Choose an offline provider or Replay configuration")
                print(json.dumps(plan, ensure_ascii=False, indent=2))
                prompt = "Authorize execution and live requests? [y/N] " if live else "Execute? [y/N] "
                if input(prompt).strip().lower() not in {"y", "yes"}:
                    continue
                command.append("--execute")
                if live:
                    command.append("--allow-live")
            main(command)
        except (EOFError, KeyboardInterrupt):
            return {"closed": True}
        except (OSError, KeyError, ValueError) as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
