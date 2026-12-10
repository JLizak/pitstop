"""Command line: `pitstop <command>`, run from the project root (where configs/ and runs/ are)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pitstop.adapters import get_adapter
from pitstop.config import ConfigError, ExperimentSpec, load_experiment, load_model_spec


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ConfigError, ValueError, FileNotFoundError, RuntimeError) as error:
        # expected problems (a wrong config, a failed run) get one readable line, not a traceback
        print(f"pitstop: {error}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pitstop", description="Measure what each segmentation model costs and delivers."
    )
    parser.add_argument(
        "--configs", type=Path, default=Path("configs"), help="config folder (default: configs)"
    )
    parser.add_argument(
        "--runs", type=Path, default=Path("runs"), help="folder for run outputs (default: runs)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    models = commands.add_parser("models", help="list the recipes in <configs>/models")
    models.set_defaults(handler=_models)

    check = commands.add_parser(
        "check", help="read an experiment and show what `train` would run, without running it"
    )
    check.add_argument("experiment", help="experiment name in <configs>/experiments, or a path")
    check.set_defaults(handler=_check)

    train = commands.add_parser("train", help="train an experiment, measuring its cost")
    train.add_argument("experiment", help="experiment name in <configs>/experiments, or a path")
    train.add_argument("--device", default="cuda", help="cuda (default), cuda:N or cpu")
    train.set_defaults(handler=_train)
    return parser


def _models(args: argparse.Namespace) -> int:
    paths = sorted((args.configs / "models").glob("*.yaml"))
    if not paths:
        print(f"no recipes in {args.configs / 'models'}", file=sys.stderr)
        return 1
    broken = 0
    for path in paths:
        try:
            recipe = load_model_spec(path)
        except ConfigError as error:
            print(f"{path.stem:28} BROKEN: {error}")
            broken += 1
            continue
        print(f"{recipe.name:28} {recipe.adapter:10} {recipe.description}")
    return 1 if broken else 0


def _check(args: argparse.Namespace) -> int:
    spec = _load(args)
    print(f"experiment  {spec.name}")
    print(f"model       {spec.model.name} ({spec.model.adapter}) {spec.model.params}")
    print(f"inputs      {', '.join(spec.model.inputs)}")
    print(f"data        dataset {spec.dataset}, fold {spec.fold}")
    print(f"budget      {spec.epochs} epochs, seed {spec.seed}")
    if spec.pretrained_weights is not None:
        print(f"weights     {spec.pretrained_weights}")
    print(f"run folder  {args.runs / spec.name}")
    adapter = get_adapter(spec.model.adapter)
    if hasattr(adapter, "train_command"):
        print(f"command     {' '.join(adapter.train_command(spec, resume=False))}")
    return 0


def _train(args: argparse.Namespace) -> int:
    spec = _load(args)
    try:
        from pitstop.run.runner import run_experiment
    except ImportError:
        raise RuntimeError(
            "the runner is not written yet: pitstop.run.runner.run_experiment(spec, run_dir, "
            "adapter) is missing"
        ) from None
    adapter = get_adapter(spec.model.adapter, device=args.device)
    run_experiment(spec, args.runs / spec.name, adapter)
    return 0


def _load(args: argparse.Namespace) -> ExperimentSpec:
    path = Path(args.experiment)
    if path.suffix not in (".yaml", ".yml"):
        path = args.configs / "experiments" / f"{args.experiment}.yaml"
    return load_experiment(path, args.configs / "defaults.yaml", args.configs / "models")


if __name__ == "__main__":
    sys.exit(main())
