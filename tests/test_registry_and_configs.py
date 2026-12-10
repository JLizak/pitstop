"""The adapter registry, and the config files shipped in configs/ (run from the repository root)."""

from pathlib import Path

import pytest

from pitstop.adapters import ADAPTERS, get_adapter
from pitstop.adapters.nnunet import NnUNetAdapter, NnUNetParams
from pitstop.config import load_experiment, load_model_spec

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
RECIPES = sorted((CONFIGS / "models").glob("*.yaml"))
EXPERIMENTS = sorted((CONFIGS / "experiments").glob("*.yaml"))


def test_known_adapter_is_built_with_its_settings():
    adapter = get_adapter("nnunet", device="cpu")
    assert isinstance(adapter, NnUNetAdapter)
    assert adapter.device == "cpu"


def test_unknown_adapter_lists_the_available_ones():
    with pytest.raises(ValueError, match="nnunet"):
        get_adapter("monai")


@pytest.mark.parametrize("path", RECIPES, ids=lambda p: p.stem)
def test_every_recipe_loads_and_its_adapter_accepts_it(path):
    recipe = load_model_spec(path)
    assert recipe.adapter in ADAPTERS
    if recipe.adapter == "nnunet":
        NnUNetParams.from_model(recipe)  # raises on unknown params


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_every_experiment_loads_with_the_shipped_defaults(path):
    spec = load_experiment(path, CONFIGS / "defaults.yaml", CONFIGS / "models")
    assert spec.name == path.stem
