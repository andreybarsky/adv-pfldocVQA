"""Constraints for implementing the attack."""

import torch
from secmlt.models.data_processing.data_processing import DataProcessing
from secmlt.optimization.constraints import QuantizationConstraint


class MeanStdDataProcessing(DataProcessing):
    """MeanStd data processing."""

    def __init__(self, mean=0.0, std=1.0) -> None:
        self.mean = mean
        self.std = std
        super().__init__()

    def _process(self, x: torch.Tensor) -> torch.Tensor:
        x -= self.mean
        x /= self.std
        return x

    def invert(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x *= self.std
        x += self.mean
        return x


class QuantizationConstraintWithMask(QuantizationConstraint):
    """
    Quantization constraint with masked components (that will not be quantized).

    Required, e.g., to not quantize the position encoding.
    """

    def __init__(self, preprocessing=None, levels=255, mask=None) -> None:
        self.mask = mask
        super().__init__(preprocessing=preprocessing, levels=levels)

    def _apply_constraint(self, x: torch.Tensor) -> torch.Tensor:
        # modified to dodge CUDA out of memory error
        idx = torch.bucketize(x, self.levels)
        idx_clamped = idx.clamp(1, len(self.levels) - 1)
        left = self.levels[idx_clamped - 1]
        right = self.levels[idx_clamped]
        return torch.where(x - left <= right - x, left, right)

    def __call__(self, x):
        """Apply the quantization."""
        transformed_x = x.detach().clone()
        if self.mask is None:
            # Match x's shape exactly — do NOT unsqueeze, which would add an
            # extra batch dim and cause torch.where to broadcast to a larger shape.
            self.mask = torch.ones_like(x).bool()

        transformed_x = super().__call__(transformed_x)
        return torch.where(self.mask, transformed_x, x)
