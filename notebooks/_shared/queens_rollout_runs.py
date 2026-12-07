"""Named rollout configurations and their dataset-scoped checkpoints."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import torch

from .queens_rollout import INITIAL_QUEEN_PROBABILITY, ROLLOUT_PASSES, QueensRolloutRun, validate_activation


@dataclass(frozen=True)
class RolloutConfig:
    name: str
    epochs: int = 4200
    seed: int = 17
    batch_size: int = 128
    samples_per_epoch: int = 4096
    validation_puzzles: int = 1024
    test_puzzles: int = 256
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    base_channels: int = 64
    passes: int = ROLLOUT_PASSES
    initial_queen_probability: float = INITIAL_QUEEN_PROBABILITY
    sinkhorn_iterations: int = 0
    activation: str = "sigmoid"

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}", self.name):
            raise ValueError("Use a short name with letters, numbers, underscores or dashes.")
        counts = (self.epochs, self.batch_size, self.samples_per_epoch, self.validation_puzzles,
                  self.test_puzzles, self.base_channels, self.passes)
        if any(type(value) is not int or value < 1 for value in counts) or self.base_channels % 8:
            raise ValueError("Counts must be positive integers and base_channels a multiple of eight.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Seed must be a nonnegative 63-bit integer.")
        if type(self.sinkhorn_iterations) is not int or self.sinkhorn_iterations < 0:
            raise ValueError("sinkhorn_iterations must be a nonnegative integer.")
        validate_activation(self.activation, self.sinkhorn_iterations)
        if not 0 <= self.initial_queen_probability <= 1:
            raise ValueError("Initial queen probability must be between zero and one.")
        if (not math.isfinite(self.learning_rate) or self.learning_rate <= 0
                or not math.isfinite(self.weight_decay) or self.weight_decay < 0):
            raise ValueError("Use a positive learning rate and nonnegative weight decay.")

    def run_kwargs(self):
        values = asdict(self)
        del values["name"]
        return values

    def key(self, split_seed):
        values = asdict(self)
        del values["epochs"]
        # Sigmoid is implicit in the checkpoint keys of the default runs.
        if self.activation == "sigmoid":
            del values["activation"]
        return hashlib.sha256(json.dumps(dict(values, split_seed=split_seed), sort_keys=True).encode()).hexdigest()


class RolloutRuns:
    """Manage only checkpoint files owned by this configuration list."""

    def __init__(self, puzzles, directory, configs, *, device, split_seed=17):
        self.configs = tuple(configs)
        if not self.configs or len({config.name for config in self.configs}) != len(self.configs):
            raise ValueError("Configure at least one run and use unique names.")
        self.puzzles, self.device, self.split_seed = puzzles, device, split_seed
        digest = puzzles["metadata"]["data_sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Expected a SHA-256 dataset identity.")
        self.directory = Path(directory) / digest

    def checkpoint(self, config):
        return self.directory / f"run-{config.key(self.split_seed)}.pt"

    def prepare(self, *, legacy_checkpoint=None, previous_directory=None):
        """Migrate saved runs and remove inactive managed checkpoints."""
        if previous_directory is not None and not self.directory.parent.exists():
            previous_root = Path(previous_directory)
            if previous_root.is_dir():
                previous_root.rename(self.directory.parent)
        self.directory.mkdir(parents=True, exist_ok=True)
        baseline = RolloutConfig("plain")
        legacy = Path(legacy_checkpoint) if legacy_checkpoint is not None else None
        baseline_path = self.checkpoint(baseline)
        if legacy is not None and legacy.is_file() and self.split_seed == 17 and not baseline_path.exists():
            saved = self._read(legacy)
            if (saved["dataset_sha256"] == self.puzzles["metadata"]["data_sha256"]
                    and saved["format_version"] == QueensRolloutRun.checkpoint_format):
                del saved
                QueensRolloutRun(
                    self.puzzles, legacy, device="cpu", split_seed=self.split_seed,
                    **baseline.run_kwargs(),
                )
                legacy.rename(baseline_path)
        active = {self.checkpoint(config).name for config in self.configs}
        for path in self.directory.iterdir():
            if re.fullmatch(r"run-[a-f0-9]{64}\.pt(?:\.tmp)?", path.name) and path.name not in active:
                path.unlink()

    def _read(self, path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def history(self, config):
        path = self.checkpoint(config)
        return self._read(path)["history"] if path.is_file() else None

    def open(self, config):
        return QueensRolloutRun(
            self.puzzles, self.checkpoint(config), device=self.device,
            split_seed=self.split_seed, **config.run_kwargs(),
        )
