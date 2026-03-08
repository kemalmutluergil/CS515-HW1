"""Command-line argument parsing and default configurations for CS515 HW1a.

Provides :func:`get_args` for CLI parsing, along with
:func:`default_model_cfg` and :func:`default_train_cfg` that return the
baseline dataclass instances used by the sweep runner.
"""

import argparse
from typing import List

from models.MLP import MLPConfig
from train import TrainConfig

# All available sweep names — kept here so the CLI and registry stay in sync.
SWEEP_NAMES: List[str] = [
    "A_training",
    "B_architecture",
    "C_activations",
    "D_dropout",
    "E_batchnorm",
    "F_regularization",
]


def get_args() -> argparse.Namespace:
    """Parse command-line arguments for the sweep runner.

    Returns:
        Parsed :class:`argparse.Namespace` with ``sweep``, ``epochs``,
        and ``output`` attributes.
    """
    parser = argparse.ArgumentParser(
        description="CS515 HW1a – MNIST MLP Hyperparameter Sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Available sweeps: " + ", ".join(SWEEP_NAMES) + ", all",
    )
    parser.add_argument(
        "--sweep",
        type=str,
        default="all",
        choices=SWEEP_NAMES + ["all"],
        help="Which sweep to run (default: all).",
    )
    parser.add_argument(
        "--epochs", type=int, default=50,
        help="Max training epochs per configuration (default: 50).",
    )
    parser.add_argument(
        "--output", type=str, default="sweep_results.csv",
        help="Output CSV path (default: sweep_results.csv).",
    )
    return parser.parse_args()


def default_model_cfg() -> MLPConfig:
    """Return the **baseline** model configuration.

    Baseline: 2 hidden layers of width 128, ReLU, no BN, no dropout.

    Returns:
        :class:`MLPConfig` with the baseline architecture.
    """
    return MLPConfig(
        input_size=784,
        hidden_sizes=[128, 128],
        num_classes=10,
        activation="relu",
        use_batchnorm=False,
        bn_before_act=True,
        dropout=0.0,
    )


def default_train_cfg(epochs: int = 50) -> TrainConfig:
    """Return the **baseline** training configuration.

    Baseline: Adam, lr=1e-3, no scheduler, no regularisation,
    early stopping with patience=5 monitoring validation loss.

    Args:
        epochs: Maximum number of training epochs.

    Returns:
        :class:`TrainConfig` with the baseline training hyper-parameters.
    """
    return TrainConfig(
        data_dir="./data",
        num_workers=2,
        batch_size=64,
        epochs=epochs,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="none",
        reg_type="none",
        reg_coeff=0.0,
        patience=5,
        save_path="best_model.pth",
        log_interval=100,
        seed=42,
    )