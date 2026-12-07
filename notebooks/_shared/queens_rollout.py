"""Supervised queen prediction with detached feedback through a shared U-Net."""

import torch
from torch.nn import functional as F

from .queens_data import BOARD_SIZE, EMPTY
from .queens_dfm_inference import QueensDFM
from .queens_dfm_training import QueensDFMRun


ROLLOUT_PASSES = 8
INITIAL_QUEEN_PROBABILITY = 0.5


class QueensRolloutModel(QueensDFM):
    """Predict queen logits from the fixed coloring and current queen probabilities."""

    conditioning_mode = "fixed_region_coloring"

    def __init__(self, board_size=BOARD_SIZE, base_channels=64):
        super().__init__(board_size=board_size, base_channels=base_channels, use_time_conditioning=False)

    def forward(self, region_channels, queen_probabilities):
        inputs = torch.cat((region_channels, queen_probabilities), dim=1)
        return self.forward_channels(inputs)


def validate_activation(activation, sinkhorn_iterations):
    if activation not in ("sigmoid", "relu", "exp"):
        raise ValueError("activation must be 'sigmoid', 'relu', or 'exp'.")
    if activation != "sigmoid" and sinkhorn_iterations < 1:
        raise ValueError(f"{activation} requires at least one Sinkhorn iteration.")


def _normalize_queen_logits(logits, iterations, activation):
    """Alternate row and column normalization of positive scores in log space."""
    scores = logits.float()
    if activation == "exp":
        log_probs = scores
    elif activation == "relu":
        # A positive floor keeps zero rows and columns normalizable.
        log_probs = scores.relu().clamp_min(torch.finfo(scores.dtype).eps).log()
    else:
        log_probs = F.logsigmoid(scores)
    for _ in range(iterations):
        log_probs = log_probs - log_probs.logsumexp(dim=-1, keepdim=True)
        log_probs = log_probs - log_probs.logsumexp(dim=-2, keepdim=True)
    log_probs = log_probs.clamp_max(-torch.finfo(log_probs.dtype).eps)
    return log_probs - (-torch.expm1(log_probs)).log()


def rollout_logits(model, coloring, *, passes=ROLLOUT_PASSES, predictions=None,
                      sinkhorn_iterations=0, activation="sigmoid",
                      initial_queen_probability=INITIAL_QUEEN_PROBABILITY):
    """Return final queen logits after detached probability updates.

    Coloring has shape (B,N,N). An optional list collects the logits from
    every pass. Only the final call tracks gradients.
    """
    if not isinstance(passes, int) or passes < 1:
        raise ValueError("passes must be a positive integer.")
    validate_activation(activation, sinkhorn_iterations)
    region_channels = F.one_hot(coloring.long(), model.board_size).permute(0, 3, 1, 2).float()
    queen_probabilities = torch.full_like(region_channels[:, :1], initial_queen_probability)
    with torch.no_grad():
        for _ in range(passes - 1):
            logits = model(region_channels, queen_probabilities)
            if sinkhorn_iterations:
                logits = _normalize_queen_logits(logits, sinkhorn_iterations, activation)
            if predictions is not None:
                predictions.append(logits[:, 0])
            queen_probabilities = logits.sigmoid()
    logits = model(region_channels, queen_probabilities)[:, 0]
    if sinkhorn_iterations:
        logits = _normalize_queen_logits(logits, sinkhorn_iterations, activation)
    if predictions is not None:
        predictions.append(logits)
    return logits


def decode_queens(coloring, logits):
    """Keep the original color of the top N cells and fill the rest with EMPTY."""
    flat_colors = coloring.flatten(-2)
    queen_cells = logits.flatten(-2).topk(coloring.size(-1), dim=-1).indices
    tokens = torch.full_like(flat_colors, EMPTY)
    tokens.scatter_(-1, queen_cells, flat_colors.gather(-1, queen_cells))
    return tokens.reshape_as(coloring)


class QueensRolloutRun(QueensDFMRun):
    """Train the final pass on full-board queen labels and checkpoint the run."""

    # Keep the serialized format and configuration keys stable across runs.
    checkpoint_format = "queens8_conditioned_refinement_v2"
    conditioning_mode = QueensRolloutModel.conditioning_mode

    def __init__(self, puzzles, checkpoint_path, *, passes=ROLLOUT_PASSES, sinkhorn_iterations=0,
                 activation="sigmoid",
                 initial_queen_probability=INITIAL_QUEEN_PROBABILITY, **kwargs):
        if not isinstance(passes, int) or passes < 1:
            raise ValueError("passes must be a positive integer.")
        if not isinstance(sinkhorn_iterations, int) or sinkhorn_iterations < 0:
            raise ValueError("sinkhorn_iterations must be a nonnegative integer.")
        validate_activation(activation, sinkhorn_iterations)
        if not 0 <= initial_queen_probability <= 1:
            raise ValueError("initial_queen_probability must be between zero and one.")
        self.passes = passes
        self.sinkhorn_iterations = sinkhorn_iterations
        self.activation = activation
        self.initial_queen_probability = initial_queen_probability
        super().__init__(puzzles, checkpoint_path, use_time_conditioning=False, **kwargs)

    def _build_model(self):
        return QueensRolloutModel(
            board_size=self.model_config["board_size"], base_channels=self.model_config["base_channels"],
        )

    def _training_config(self):
        config = super()._training_config()
        config.pop("validation_seed")
        config.update(loss="queen_bce_full_grid", refinement_passes=self.passes,
                      initial_queen_probability=self.initial_queen_probability)
        if self.sinkhorn_iterations:
            config["sinkhorn_iterations"] = self.sinkhorn_iterations
        if self.activation != "sigmoid":
            config["activation"] = self.activation
        return config

    def predict(self, coloring, *, passes=None, predictions=None):
        return rollout_logits(
            self.model, coloring, passes=self.passes if passes is None else passes,
            predictions=predictions, sinkhorn_iterations=self.sinkhorn_iterations, activation=self.activation,
            initial_queen_probability=self.initial_queen_probability,
        )

    def _train_batch_loss(self, coloring, endpoint):
        logits = self.predict(coloring)
        targets = (endpoint != EMPTY).to(dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, targets)

    def _validation_batch_loss(self, coloring, endpoint, generator):
        return self._train_batch_loss(coloring, endpoint).item()
