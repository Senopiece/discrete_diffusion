"""Train one initial-state-only Queens DFM with resumable checkpoints."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .queens_data import (
    BOARD_SIZE, EMPTY, DEFAULT_TEST_PUZZLES, DEFAULT_VALIDATION_PUZZLES,
    fixed_evaluation_splits, split_puzzles,
)
from .queens_dfm_inference import CHECKPOINT_FORMAT, QueensDFM


class _QueensViews(Dataset):
    def __init__(self, puzzles, indices, augment):
        self.puzzles, self.indices, self.augment = puzzles, np.asarray(indices), augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])
        board = torch.from_numpy(self.puzzles["regions"][index].astype(np.int64))
        columns = torch.from_numpy(self.puzzles["queen_columns"][index].astype(np.int64))
        queens = torch.zeros((BOARD_SIZE, BOARD_SIZE), dtype=torch.bool)
        queens[torch.arange(BOARD_SIZE), columns] = True
        if self.augment:
            turns = int(torch.randint(4, ()).item())
            board, queens = torch.rot90(board, turns), torch.rot90(queens, turns)
            if bool(torch.randint(2, ()).item()):
                board, queens = board.flip(-1), queens.flip(-1)
            board = torch.randperm(BOARD_SIZE)[board]
        return board.contiguous(), torch.where(queens, board, EMPTY).contiguous()


def _path(source, target, times, generator=None):
    switches = torch.rand(source.shape, device=source.device, generator=generator)
    return torch.where(switches < times[:, None, None], target, source)


def erasure_bce_loss(logits, state, endpoint):
    """Mean grid BCE for endpoint erasure; absorbing EMPTY cells contribute zero."""
    targets = (endpoint == EMPTY).to(dtype=logits.dtype)
    losses = F.binary_cross_entropy_with_logits(logits.squeeze(1), targets, reduction="none")
    return (losses * (state != EMPTY)).mean()


def epoch_loss_history(history, *, samples_per_epoch, batch_size):
    """Aggregate completed epochs, weighting each batch by its sample count."""
    steps_per_epoch = math.ceil(samples_per_epoch / batch_size)
    completed = len(history["train_bce"]) // steps_per_epoch
    losses = np.asarray(history["train_bce"][:completed * steps_per_epoch], dtype=float)
    weights = np.minimum(batch_size, samples_per_epoch - np.arange(steps_per_epoch) * batch_size)
    means = losses.reshape(completed, steps_per_epoch) @ weights / samples_per_epoch
    return dict(
        epoch=np.arange(1, completed + 1), train_bce=means,
        validation_epoch=np.asarray(history["validation_step"], dtype=float) / steps_per_epoch,
        validation_bce=np.asarray(history["validation_bce"], dtype=float),
    )


class QueensDFMRun:
    """One model, one synthetic dataset, and an explicit optimizer-update budget."""

    checkpoint_format = CHECKPOINT_FORMAT
    conditioning_mode = QueensDFM.conditioning_mode

    def __init__(self, puzzles, checkpoint_path, *, device="cpu", seed=17,
                 batch_size=128, samples_per_epoch=4096, epochs=440,
                 learning_rate=2e-4, weight_decay=1e-4, use_time_conditioning=True, resume=True,
                 validation_puzzles=DEFAULT_VALIDATION_PUZZLES, test_puzzles=DEFAULT_TEST_PUZZLES,
                 split_seed=None, base_channels=64):
        self.puzzles = puzzles
        self.checkpoint_path = Path(checkpoint_path)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.cuda_devices = list(range(torch.cuda.device_count())) if self.device.type == "cuda" else []
        self.batch_size, self.samples_per_epoch = int(batch_size), int(samples_per_epoch)
        if self.batch_size < 1 or self.samples_per_epoch < 1 or epochs < 1:
            raise ValueError("Batch size, epoch budget and samples per epoch must be positive.")
        self.steps_per_epoch = math.ceil(self.samples_per_epoch / self.batch_size)
        self.target_steps = int(epochs) * self.steps_per_epoch
        self.model_config = dict(board_size=BOARD_SIZE, base_channels=base_channels)
        if use_time_conditioning:
            self.model_config.update(time_dim=128, time_embedding_scale=100.0)
        else:
            self.model_config["use_time_conditioning"] = False
        self.splits = split_puzzles(len(puzzles["regions"]), seed=self.seed if split_seed is None else split_seed)
        self.evaluation_config = dict(validation_puzzles=int(validation_puzzles), test_puzzles=int(test_puzzles))
        self.evaluation_splits = fixed_evaluation_splits(self.splits, **self.evaluation_config)
        self.learning_rate, self.weight_decay = float(learning_rate), float(weight_decay)
        self.history = dict(step=[], train_bce=[], validation_step=[], validation_bce=[],
                            epochs_completed=0)
        self.global_step = 0
        self.resumed = False
        with torch.random.fork_rng(devices=self.cuda_devices):
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(self.seed).get_state())
            if self.cuda_devices:
                torch.cuda.manual_seed_all(self.seed)
            self.model = self._build_model().to(self.device)
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay,
            )
            self._capture_rng()
        self.model.eval()
        if resume and self.checkpoint_path.exists():
            self.load()

    def _build_model(self):
        return QueensDFM(**self.model_config)

    def _capture_rng(self):
        self.cpu_rng = torch.get_rng_state().clone()
        self.cuda_rng = torch.cuda.get_rng_state_all() if self.cuda_devices else []

    def _training_config(self):
        return dict(batch_size=self.batch_size, samples_per_epoch=self.samples_per_epoch,
                    learning_rate=self.learning_rate, weight_decay=self.weight_decay,
                    validation_seed=self.seed + 401, loss="erasure_bce_colored_grid_mean")

    def save(self):
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint_path.with_suffix(".pt.tmp")
        torch.save(dict(
            format_version=self.checkpoint_format, model_state_dict=self.model.state_dict(),
            optimizer_state_dict=self.optimizer.state_dict(), model_config=self.model_config,
            history=self.history, global_step=self.global_step,
            seed=self.seed,
            dataset_sha256=self.puzzles["metadata"]["data_sha256"],
            splits={name: torch.as_tensor(indices.copy()) for name, indices in self.splits.items()},
            torch_rng_state=self.cpu_rng, cuda_rng_state_all=self.cuda_rng,
            training_config=self._training_config(), conditioning_mode=self.conditioning_mode,
            evaluation_config=self.evaluation_config,
            target_optimizer_steps=self.target_steps,
        ), temporary)
        temporary.replace(self.checkpoint_path)

    def load(self):
        saved = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if (
            saved.get("format_version") != self.checkpoint_format
            or saved.get("conditioning_mode") != self.conditioning_mode
            or saved.get("dataset_sha256") != self.puzzles["metadata"]["data_sha256"]
            or int(saved["seed"]) != self.seed
            or saved["model_config"] != self.model_config
            or saved.get("training_config") != self._training_config()
            or any(not np.array_equal(saved["splits"][name].cpu().numpy(), values)
                   for name, values in self.splits.items())
        ):
            raise ValueError("Checkpoint/settings differ; use the matching settings or a new path.")
        self.model.load_state_dict(saved["model_state_dict"])
        self.optimizer.load_state_dict(saved["optimizer_state_dict"])
        self.history, self.global_step = saved["history"], int(saved["global_step"])
        previous_size = saved.get("evaluation_config", {}).get("validation_puzzles", len(self.splits["validation"]))
        if not np.array_equal(self.splits["validation"][:previous_size], self.evaluation_splits["validation"]):
            self.history["validation_step"] = []
            self.history["validation_bce"] = []
        self.cpu_rng = saved["torch_rng_state"].clone()
        self.cuda_rng = saved["cuda_rng_state_all"] if self.cuda_devices else []
        if self.cuda_devices and len(self.cuda_rng) != len(self.cuda_devices):
            raise ValueError("CUDA RNG state/device count differs from the saved run.")
        self.model.eval()
        self.resumed = True

    def _train_batch_loss(self, coloring, endpoint):
        times = torch.rand(len(coloring), device=self.device)
        state = _path(coloring, endpoint, times)
        logits = self.model(state, times) if self.model.use_time_conditioning else self.model(state)
        return erasure_bce_loss(logits, state, endpoint)

    def _validation_batch_loss(self, coloring, endpoint, generator):
        losses = []
        for time in (0.0, 0.2, 0.4, 0.6, 0.8, 0.95):
            times = torch.full((len(coloring),), time, device=self.device)
            state = _path(coloring, endpoint, times, generator)
            logits = self.model(state, times) if self.model.use_time_conditioning else self.model(state)
            losses.append(erasure_bce_loss(logits, state, endpoint).item())
        return sum(losses) / len(losses)

    @torch.no_grad()
    def _validate(self, loader):
        was_training = self.model.training
        self.model.eval()
        generator = torch.Generator(device=self.device).manual_seed(self.seed + 401)
        total, count = 0.0, 0
        try:
            for coloring, target in loader:
                coloring, target = coloring.to(self.device), target.to(self.device)
                total += self._validation_batch_loss(coloring, target, generator) * len(coloring)
                count += len(coloring)
            return total / count
        finally:
            self.model.train(was_training)

    def train(self, *, target_steps=None, checkpoint_every_epochs=20, progress=None):
        """Continue up to a total update budget; auto-save at intervals/end/interruption."""
        target = self.target_steps if target_steps is None else int(target_steps)
        if target < 1 or checkpoint_every_epochs < 0:
            raise ValueError("Use positive target steps and nonnegative save interval.")
        self.target_steps = target
        training = _QueensViews(self.puzzles, self.splits["train"], True)
        validation = _QueensViews(self.puzzles, self.evaluation_splits["validation"], False)
        validation_loader = DataLoader(validation, batch_size=self.batch_size, shuffle=False, num_workers=0)
        if self.global_step >= target:
            if progress:
                progress(self, "complete", target)
            return
        with torch.random.fork_rng(devices=self.cuda_devices):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_devices:
                torch.cuda.set_rng_state_all(self.cuda_rng)
            try:
                while self.global_step < target:
                    remaining = self.samples_per_epoch - (self.global_step % self.steps_per_epoch) * self.batch_size
                    train_loader = DataLoader(
                        training, batch_size=self.batch_size,
                        sampler=RandomSampler(training, replacement=True, num_samples=remaining),
                        num_workers=0, pin_memory=self.device.type == "cuda",
                    )
                    self.model.train()
                    for coloring, endpoint in train_loader:
                        if self.global_step >= target:
                            break
                        coloring, endpoint = coloring.to(self.device), endpoint.to(self.device)
                        self.optimizer.zero_grad(set_to_none=True)
                        loss = self._train_batch_loss(coloring, endpoint)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.optimizer.step()
                        self.global_step += 1
                        self.history["step"].append(self.global_step)
                        self.history["train_bce"].append(float(loss.item()))
                        if progress:
                            progress(self, "step", target)
                        if self.global_step % self.steps_per_epoch == 0:
                            val_bce = self._validate(validation_loader)
                            self.history["validation_step"].append(self.global_step)
                            self.history["validation_bce"].append(val_bce)
                            self.history["epochs_completed"] = self.global_step // self.steps_per_epoch
                            if progress:
                                progress(self, "validation", target)
                            if checkpoint_every_epochs and self.history["epochs_completed"] % checkpoint_every_epochs == 0:
                                self._capture_rng()
                                self.save()
            finally:
                self._capture_rng()
                self.model.eval()
                self.save()
        if progress:
            progress(self, "complete", target)
