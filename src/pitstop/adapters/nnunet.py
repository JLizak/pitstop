"""Adapter for nnU-Net v2.

nnU-Net is an optional dependency that pulls in torch, so it is imported inside the methods:
importing pitstop (for example to evaluate predictions) must work without it.

Every pitstop run trains into its own nnU-Net results folder (<workdir>/nnunet). nnU-Net names
the weights folder only by dataset, trainer, plans, configuration and fold, so two runs that
differ in anything else (seed, data split, pretrained weights) would otherwise overwrite each
other, and --c could even continue the wrong one.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, fields
from pathlib import Path

from pitstop.config import ExperimentSpec, InferenceOptions, ModelRef, ModelSpec

TRAIN_EXECUTABLE = "nnUNetv2_train"
FINAL_CHECKPOINT = "checkpoint_final.safetensors"
DEFAULT_EPOCHS = 1000
_CHECKPOINT_NAMES = ("checkpoint_latest", "checkpoint_best", "checkpoint_final")
_CHECKPOINT_SUFFIXES = (".safetensors", ".pth")


@dataclass(frozen=True)
class NnUNetParams:
    """ModelSpec.params for nnU-Net, with nnU-Net's own defaults."""

    trainer: str = "nnUNetTrainer"
    plans: str = "nnUNetPlans"
    configuration: str = "3d_fullres"

    @classmethod
    def from_model(cls, model: ModelSpec) -> NnUNetParams:
        allowed = {f.name for f in fields(cls)}
        unknown = set(model.params) - allowed
        if unknown:
            raise ValueError(f"{model.name}: unknown nnU-Net params {sorted(unknown)}")
        return cls(**model.params)


def trainer_for_epochs(trainer: str, epochs: int) -> str:
    """nnU-Net has no epochs option: the number of epochs is part of the trainer class name.

    nnUNetTrainer trains for 1000 epochs, nnUNetTrainer_250epochs for 250. If no class with the
    resulting name exists, nnUNetv2_train stops at once and says so.
    """
    return trainer if epochs == DEFAULT_EPOCHS else f"{trainer}_{epochs}epochs"


def has_checkpoint(fold_dir: Path) -> bool:
    """True if nnU-Net has saved any checkpoint for this fold, so --c can continue from it.

    checkpoint_best counts too: a run that stops before the first checkpoint_latest (saved every
    50 epochs) may already have one, and starting over would overwrite it.
    """
    return any(
        (fold_dir / f"{name}{suffix}").exists()
        for name in _CHECKPOINT_NAMES
        for suffix in _CHECKPOINT_SUFFIXES
    )


class NnUNetAdapter:
    """Trains with the nnU-Net CLI and predicts with nnUNetPredictor.

    ModelSpec.params: trainer (default nnUNetTrainer), plans (default nnUNetPlans),
    configuration (default 3d_fullres). nnU-Net has no seed option, so ExperimentSpec.seed only
    tells repeated runs apart.
    """

    def __init__(
        self,
        device: str = "cuda",
        num_processes_preprocessing: int = 3,
        num_processes_export: int = 3,
    ) -> None:
        # environment settings only; the model comes with each call
        self.device = device
        self.num_processes_preprocessing = num_processes_preprocessing
        self.num_processes_export = num_processes_export

    def model_ref(self, spec: ExperimentSpec, results_dir: Path) -> ModelRef:
        """Where the weights of spec are (or will be) under the nnU-Net results folder results_dir.

        For a pitstop run results_dir is <workdir>/nnunet; for a model trained by hand it is the
        nnUNet_results folder it was trained into. Needs nnUNet_raw or nnUNet_preprocessed set to
        turn a dataset id such as "503" into its name.
        """
        params = NnUNetParams.from_model(spec.model)
        from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
        from nnunetv2.utilities.file_path_utilities import (
            convert_trainer_plans_config_to_identifier,
        )

        trainer = trainer_for_epochs(params.trainer, spec.epochs)
        model_dir = (
            results_dir
            / maybe_convert_to_dataset_name(spec.dataset)
            / convert_trainer_plans_config_to_identifier(
                trainer, params.plans, params.configuration
            )
        )
        return ModelRef(model_dir=model_dir, folds=(spec.fold,), checkpoint=FINAL_CHECKPOINT)

    def predict(
        self, model: ModelRef, images: Path, out_dir: Path, options: InferenceOptions
    ) -> None:
        """See Predictable.predict. Scripts that call this need `if __name__ == "__main__":`,
        because nnU-Net's worker processes import the calling script again."""
        if not images.is_dir() or not any(images.glob("*.nii.gz")):
            raise FileNotFoundError(f"no .nii.gz images in {images}")
        if not model.model_dir.is_dir():
            raise FileNotFoundError(f"no trained model in {model.model_dir}")

        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        predictor = nnUNetPredictor(
            tile_step_size=options.step_size,
            use_mirroring=options.tta,
            device=torch.device(self.device),
            # moving whole volumes to the GPU is only possible when the model runs there
            perform_everything_on_device=self.device.startswith("cuda"),
        )
        predictor.initialize_from_trained_model_folder(
            str(model.model_dir), use_folds=model.folds, checkpoint_name=model.checkpoint
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        predictor.predict_from_files(
            str(images),
            str(out_dir),
            save_probabilities=False,
            overwrite=True,
            num_processes_preprocessing=self.num_processes_preprocessing,
            num_processes_segmentation_export=self.num_processes_export,
        )

    def train(self, spec: ExperimentSpec, workdir: Path) -> ModelRef:
        """Run nnUNetv2_train into <workdir>/nnunet; its output goes to <workdir>/train.log.

        A fold with any checkpoint is continued (--c): nnU-Net resumes an interrupted run and, for
        a finished one, only runs the validation if it is missing. Pretrained weights are loaded
        only when the fold starts from scratch, since nnU-Net refuses both at once.
        """
        if shutil.which(TRAIN_EXECUTABLE) is None:
            raise RuntimeError(f"{TRAIN_EXECUTABLE} is not on PATH: activate the nnU-Net venv")
        results_dir = workdir / "nnunet"
        ref = self.model_ref(spec, results_dir)
        command = self.train_command(
            spec, resume=has_checkpoint(ref.model_dir / f"fold_{spec.fold}")
        )
        env = {
            **os.environ,  # keeps PATH, nnUNet_raw and nnUNet_preprocessed
            "nnUNet_results": str(results_dir),
            # without this Python writes its output to the log in large blocks, minutes late
            "PYTHONUNBUFFERED": "1",
        }

        results_dir.mkdir(parents=True, exist_ok=True)
        log_path = workdir / "train.log"
        with log_path.open("a") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, env=env, check=False
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"{spec.name}: {TRAIN_EXECUTABLE} exited with {result.returncode}, see {log_path}"
            )
        return ref

    def train_command(self, spec: ExperimentSpec, *, resume: bool) -> list[str]:
        """The nnUNetv2_train command line for spec (separate from train() so it can be tested)."""
        params = NnUNetParams.from_model(spec.model)
        command = [
            TRAIN_EXECUTABLE,
            spec.dataset,
            params.configuration,
            str(spec.fold),
            "-tr",
            trainer_for_epochs(params.trainer, spec.epochs),
            "-p",
            params.plans,
            "-device",
            self.device.split(":")[0],
        ]
        if resume:
            command.append("--c")
        elif spec.pretrained_weights is not None:
            command += ["-pretrained_weights", str(spec.pretrained_weights)]
        return command
