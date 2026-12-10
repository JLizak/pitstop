"""NnUNetAdapter without nnU-Net installed: parameters, epochs, resuming and the command line."""

from pathlib import Path

import pytest

from pitstop.adapters.nnunet import (
    NnUNetAdapter,
    NnUNetParams,
    has_checkpoint,
    trainer_for_epochs,
)
from pitstop.config import ExperimentSpec, ModelSpec


def model(**params) -> ModelSpec:
    return ModelSpec(name="m", adapter="nnunet", inputs=("pre", "post1", "post2"), params=params)


def experiment(epochs: int = 1000, weights: str | None = None, **params) -> ExperimentSpec:
    return ExperimentSpec(
        name="exp",
        model=model(**params),
        dataset="503",
        fold=0,
        epochs=epochs,
        pretrained_weights=Path(weights) if weights else None,
    )


def test_params_default_to_nnunet_defaults():
    assert NnUNetParams.from_model(model()) == NnUNetParams(
        trainer="nnUNetTrainer", plans="nnUNetPlans", configuration="3d_fullres"
    )


def test_unknown_param_is_rejected_before_anything_runs():
    with pytest.raises(ValueError, match="trainr"):
        NnUNetParams.from_model(model(trainr="nnUNetTrainer_PGPS"))


@pytest.mark.parametrize(
    ("trainer", "epochs", "expected"),
    [
        ("nnUNetTrainer", 1000, "nnUNetTrainer"),
        ("nnUNetTrainer", 250, "nnUNetTrainer_250epochs"),
        ("nnUNetTrainer_PGPS", 2700, "nnUNetTrainer_PGPS_2700epochs"),
    ],
)
def test_epochs_select_the_trainer_class(trainer, epochs, expected):
    assert trainer_for_epochs(trainer, epochs) == expected


def test_train_command_for_a_new_run():
    command = NnUNetAdapter().train_command(
        experiment(epochs=250, trainer="nnUNetTrainer", plans="nnUNetResEncUNetLPlans"),
        resume=False,
    )
    assert command == [
        "nnUNetv2_train", "503", "3d_fullres", "0",
        "-tr", "nnUNetTrainer_250epochs", "-p", "nnUNetResEncUNetLPlans", "-device", "cuda",
    ]  # fmt: skip


def test_existing_run_is_continued():
    assert NnUNetAdapter().train_command(experiment(), resume=True)[-1] == "--c"


def test_pretrained_weights_only_when_starting_from_scratch():
    fresh = NnUNetAdapter().train_command(experiment(weights="/w/openmind.pth"), resume=False)
    resumed = NnUNetAdapter().train_command(experiment(weights="/w/openmind.pth"), resume=True)

    assert fresh[-2:] == ["-pretrained_weights", str(Path("/w/openmind.pth"))]
    assert "-pretrained_weights" not in resumed


def test_device_index_is_not_passed_to_the_cli():
    assert NnUNetAdapter(device="cuda:0").train_command(experiment(), resume=False)[-1] == "cuda"


def test_no_checkpoint_in_a_new_fold(tmp_path):
    assert not has_checkpoint(tmp_path / "fold_0")


@pytest.mark.parametrize(
    "checkpoint",
    ["checkpoint_latest.safetensors", "checkpoint_best.safetensors", "checkpoint_final.pth"],
)
def test_any_checkpoint_means_continue(tmp_path, checkpoint):
    (tmp_path / checkpoint).touch()
    assert has_checkpoint(tmp_path)
