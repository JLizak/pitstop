"""Reading recipes and experiments: everything wrong in a file is reported before a run starts."""

from pathlib import Path

import pytest

from pitstop.config import ConfigError, load_experiment, load_model_spec

RECIPE = """\
adapter: nnunet
inputs: [pre, post1, post2]
params:
  trainer: nnUNetTrainer_PGPS
description: PGPS, Fischer et al. 2024
"""


@pytest.fixture
def models_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "models"
    directory.mkdir()
    (directory / "nnunet-plain-pgps.yaml").write_text(RECIPE)
    return directory


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_recipe_is_read_by_name_and_named_after_its_file(models_dir):
    spec = load_model_spec("nnunet-plain-pgps", models_dir)

    assert spec.name == "nnunet-plain-pgps"
    assert spec.adapter == "nnunet"
    assert spec.inputs == ("pre", "post1", "post2")
    assert spec.params == {"trainer": "nnUNetTrainer_PGPS"}


def test_recipe_can_be_given_as_a_path(models_dir):
    assert load_model_spec(models_dir / "nnunet-plain-pgps.yaml").name == "nnunet-plain-pgps"


def test_missing_recipe_names_the_file(models_dir):
    with pytest.raises(ConfigError, match="nope.yaml"):
        load_model_spec("nope", models_dir)


def test_unknown_key_in_a_recipe_is_rejected(models_dir):
    path = write(models_dir / "bad.yaml", RECIPE + "trainer: oops\n")
    with pytest.raises(ConfigError, match="unknown keys"):
        load_model_spec(path)


def test_recipe_without_inputs_is_rejected(models_dir):
    path = write(models_dir / "bad.yaml", "adapter: nnunet\n")
    with pytest.raises(ConfigError, match="missing keys"):
        load_model_spec(path)


def test_experiment_resolves_its_recipe_and_merges_defaults(tmp_path, models_dir):
    defaults = write(tmp_path / "defaults.yaml", "seed: 7\nepochs: 1000\n")
    path = write(
        tmp_path / "503-f0-pgps.yaml",
        "model: nnunet-plain-pgps\ndataset: 503\nfold: 0\nepochs: 250\n",
    )

    spec = load_experiment(path, defaults, models_dir)

    assert spec.name == "503-f0-pgps"
    assert spec.model.name == "nnunet-plain-pgps"
    assert spec.dataset == "503"  # a number in YAML becomes the id string
    assert spec.epochs == 250  # the experiment wins over the defaults
    assert spec.seed == 7  # taken from the defaults


@pytest.mark.parametrize(
    "line", ["fold: -1", "fold: two", "epochs: 0", "epochs: true", "seed: 1.5"]
)
def test_wrong_values_are_rejected(tmp_path, models_dir, line):
    base = {"model": "nnunet-plain-pgps", "dataset": "503", "fold": "0", "epochs": "1000"}
    key = line.split(":")[0]
    text = "".join(f"{k}: {v}\n" for k, v in base.items() if k != key) + line + "\n"
    with pytest.raises(ConfigError):
        load_experiment(write(tmp_path / "e.yaml", text), None, models_dir)


def test_fold_all_is_accepted(tmp_path, models_dir):
    path = write(
        tmp_path / "e.yaml", "model: nnunet-plain-pgps\ndataset: '503'\nfold: all\nepochs: 1000\n"
    )
    assert load_experiment(path, None, models_dir).fold == "all"
