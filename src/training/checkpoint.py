"""Model weight checkpoints for inference and model selection."""

from pathlib import Path

import torch
from torch import nn

__all__ = ["load_checkpoint", "save_checkpoint"]


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Save a plain state dictionary compatible with earlier experiment runs."""
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: str | Path, device: torch.device) -> None:
    """Load a matching state dictionary without changing the model's training mode."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
