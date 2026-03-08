"""Configurable Multi-Layer Perceptron for MNIST classification.

Supports varying:
- Number and width of hidden layers
- Activation function (ReLU, GELU)
- Batch normalisation (on/off, before/after activation)
- Dropout probability
"""

from dataclasses import dataclass, field
from typing import List

import torch.nn as nn


@dataclass
class MLPConfig:
    """Configuration dataclass for :class:`MLP`.

    Attributes:
        input_size: Dimensionality of the flattened input (default 784 for MNIST 28×28).
        hidden_sizes: List of hidden-layer widths, e.g. ``[512, 256, 128]``.
        num_classes: Number of output classes.
        activation: ``"relu"`` or ``"gelu"``.
        use_batchnorm: Whether to include ``BatchNorm1d`` layers.
        bn_before_act: If ``True``, BN is placed **before** the activation; otherwise **after**.
        dropout: Dropout probability (0.0 disables dropout).
    """

    input_size: int = 784
    hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    num_classes: int = 10
    activation: str = "relu"
    use_batchnorm: bool = False
    bn_before_act: bool = True
    dropout: float = 0.0


def _get_activation(name: str) -> nn.Module:
    """Return an activation module by name.

    Args:
        name: One of ``"relu"`` or ``"gelu"``.

    Returns:
        The corresponding ``nn.Module``.

    Raises:
        ValueError: If *name* is not recognised.
    """
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name!r}. Choose 'relu' or 'gelu'.")


class MLP(nn.Module):
    """Configurable Multi-Layer Perceptron.

    Each hidden layer is built as::

        Linear → [BatchNorm] → Activation → [Dropout]   (bn_before_act=True)
        Linear → Activation → [BatchNorm] → [Dropout]   (bn_before_act=False)

    The final layer is a plain ``Linear`` producing class logits.

    Args:
        cfg: An :class:`MLPConfig` instance with all hyper-parameters.
    """

    def __init__(self, cfg: MLPConfig) -> None:
        super().__init__()
        layers = nn.ModuleList([nn.Flatten()])
        in_dim = cfg.input_size

        for h in cfg.hidden_sizes:
            layers.append(nn.Linear(in_dim, h))

            if cfg.use_batchnorm and cfg.bn_before_act:
                layers.append(nn.BatchNorm1d(h))

            layers.append(_get_activation(cfg.activation))

            if cfg.use_batchnorm and not cfg.bn_before_act:
                layers.append(nn.BatchNorm1d(h))

            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))

            in_dim = h

        layers.append(nn.Linear(in_dim, cfg.num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass.

        Args:
            x: Input tensor of shape ``(B, 1, 28, 28)`` or ``(B, 784)``.

        Returns:
            Logits tensor of shape ``(B, num_classes)``.
        """
        return self.net(x)
