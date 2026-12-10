"""What pitstop needs from a framework.

Adapters satisfy these protocols by having the methods; they do not inherit from them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pitstop.config import ExperimentSpec, InferenceOptions, ModelRef


class Trainable(Protocol):
    def train(self, spec: ExperimentSpec, workdir: Path) -> ModelRef:
        """Train the model described by spec and return where its weights are.

        An interrupted run is resumed; a finished one returns its ModelRef without training again.
        Raises RuntimeError if training fails.
        """
        ...


class Predictable(Protocol):
    def predict(
        self, model: ModelRef, images: Path, out_dir: Path, options: InferenceOptions
    ) -> None:
        """Segment every case in images and write the results to out_dir.

        images holds one file per case and channel: <case>_0000.nii.gz, <case>_0001.nii.gz, ...
        Each case gives exactly one <case>.nii.gz in out_dir, with the geometry (spacing, origin,
        direction) of its input image and labels 0 (background) and 1 (tumour).
        """
        ...
