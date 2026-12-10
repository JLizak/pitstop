"""Experiment configuration: the YAML files in configs/ after they are read and checked."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """A recipe: what to train, independent of the data (configs/models/<name>.yaml)."""

    name: str  # the file name without .yaml
    adapter: str  # key in the adapter registry, e.g. "nnunet"
    inputs: tuple[str, ...]  # channels the model expects, e.g. ("pre", "post1", "post2")
    # framework-specific settings, checked by the adapter (nnU-Net: trainer, plans, configuration)
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class ExperimentSpec:
    """One training run: a recipe applied to given data, with a given budget."""

    name: str
    model: ModelSpec
    dataset: str  # interpreted by the adapter, e.g. "503" for nnU-Net
    fold: int | str  # one fold per run; nnU-Net also accepts "all"
    epochs: int
    seed: int = 0
    # start from these weights instead of random initialisation (fine-tuning)
    pretrained_weights: Path | None = None


@dataclass(frozen=True)
class InferenceOptions:
    """How to run a trained model; the inference benchmark varies these for one model."""

    tta: bool = True  # test-time augmentation (nnU-Net: mirroring)
    step_size: float = 0.5  # sliding-window step as a fraction of the patch size


@dataclass(frozen=True)
class ModelRef:
    """Where trained weights are, whoever trained them (pitstop, by hand, or downloaded)."""

    model_dir: Path
    folds: tuple[int | str, ...]  # several folds = an ensemble at prediction time
    checkpoint: str = "checkpoint_final.safetensors"


MODELS_DIR = Path("configs/models")
DEFAULTS_FILE = Path("configs/defaults.yaml")


class ConfigError(ValueError):
    """A config file is missing, malformed or has wrong keys or values; the message names it."""


def load_model_spec(name_or_path: str | Path, models_dir: Path = MODELS_DIR) -> ModelSpec:
    """Read a recipe: a name looks in models_dir/<name>.yaml, a .yaml path is read as it is.

    The recipe's name is its file name, so there is only one place to change it. The adapter
    checks params when it uses them; here only their type is checked.
    """
    path = Path(name_or_path)
    if path.suffix not in (".yaml", ".yml"):
        path = models_dir / f"{name_or_path}.yaml"
    data = _read_yaml(path)
    _check_keys(path, data, required={"adapter", "inputs"}, optional={"params", "description"})

    adapter = data["adapter"]
    if not isinstance(adapter, str) or not adapter:
        raise ConfigError(f"{path}: adapter must be a non-empty string")
    inputs = data["inputs"]
    if not isinstance(inputs, list) or not inputs or not all(isinstance(i, str) for i in inputs):
        raise ConfigError(f"{path}: inputs must be a non-empty list of channel names")
    params = data.get("params") or {}
    if not isinstance(params, dict):
        raise ConfigError(f"{path}: params must be a mapping")
    description = data.get("description") or ""
    if not isinstance(description, str):
        raise ConfigError(f"{path}: description must be a string")

    return ModelSpec(
        name=path.stem,
        adapter=adapter,
        inputs=tuple(inputs),
        params=dict(params),
        description=description,
    )


def load_experiment(
    path: Path, defaults: Path | None = DEFAULTS_FILE, models_dir: Path = MODELS_DIR
) -> ExperimentSpec:
    """Read an experiment file on top of the defaults file (the experiment wins).

    `model: <name>` is resolved with load_model_spec; the experiment's name is its file name.
    """
    data: dict[str, Any] = {}
    if defaults is not None and defaults.exists():
        data.update(_read_yaml(defaults))
    data.update(_read_yaml(path))
    _check_keys(
        path,
        data,
        required={"model", "dataset", "fold", "epochs"},
        optional={"seed", "pretrained_weights"},
    )

    dataset = data["dataset"]
    if _is_int(dataset):  # `dataset: 503` without quotes is read as a number
        dataset = str(dataset)
    if not isinstance(dataset, str) or not dataset:
        raise ConfigError(f"{path}: dataset must be a name or an id")
    fold = data["fold"]
    if not (_is_int(fold) and fold >= 0) and fold != "all":
        raise ConfigError(f"{path}: fold must be a number >= 0 or 'all', not {fold!r}")
    epochs = data["epochs"]
    if not (_is_int(epochs) and epochs > 0):
        raise ConfigError(f"{path}: epochs must be a positive whole number, not {epochs!r}")
    seed = data.get("seed", 0)
    if not _is_int(seed):
        raise ConfigError(f"{path}: seed must be a whole number, not {seed!r}")
    weights = data.get("pretrained_weights")
    if weights is not None and not isinstance(weights, str):
        raise ConfigError(f"{path}: pretrained_weights must be a path")

    return ExperimentSpec(
        name=path.stem,
        model=load_model_spec(data["model"], models_dir),
        dataset=dataset,
        fold=fold,
        epochs=epochs,
        seed=seed,
        pretrained_weights=Path(weights) if weights is not None else None,
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    import yaml

    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"{path}: no such file") from None
    except yaml.YAMLError as error:
        raise ConfigError(f"{path}: not valid YAML ({error})") from None
    if data is None:  # an empty file
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected key: value pairs at the top level")
    return data


def _check_keys(path: Path, data: dict[str, Any], required: set[str], optional: set[str]) -> None:
    unknown = set(data) - required - optional
    if unknown:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    missing = required - set(data)
    if missing:
        raise ConfigError(f"{path}: missing keys {sorted(missing)}")


def _is_int(value: object) -> bool:
    # bool is a subclass of int in Python: `epochs: true` must not count as 1
    return isinstance(value, int) and not isinstance(value, bool)
