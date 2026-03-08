"""CS515 HW1a – MNIST MLP Hyperparameter Sweep Runner.

Six experiments (A–F), each isolating one research question. All
experiments start from the Baseline Configuration and change only the
specified parameters.

Usage examples::

    python main.py --sweep A_training --epochs 50
    python main.py --sweep B_architecture
    python main.py --sweep all
"""

import argparse
import csv
import random
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch

from models.MLP import MLP, MLPConfig
from parameters import get_args, default_model_cfg, default_train_cfg
from train import TrainConfig, run_training
from test import run_test


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Detect the best available device.

    Returns:
        ``torch.device`` for CUDA, MPS, or CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_single_experiment(
    label: str,
    model_cfg: MLPConfig,
    train_cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Train and test a single configuration, returning a result dict.

    Args:
        label: Human-readable description for this experiment.
        model_cfg: Model hyper-parameters.
        train_cfg: Training hyper-parameters.
        device: Torch device.

    Returns:
        Dict with ``label``, ``param_count``, ``best_val_acc``,
        ``test_acc``, ``per_class_acc``, and ``history``.
    """
    print(f"\n{'='*70}")
    print(f"  Experiment: {label}")
    print(f"{'='*70}")

    set_seed(train_cfg.seed)

    model: torch.nn.Module = MLP(model_cfg).to(device)
    print(model)
    param_count: int = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {param_count:,}")

    history: Dict[str, Any] = run_training(model, train_cfg, device)
    test_acc: float
    per_class: List[float]
    test_acc, per_class = run_test(
        model, device,
        data_dir=train_cfg.data_dir,
        batch_size=train_cfg.batch_size,
        num_workers=train_cfg.num_workers,
        num_classes=model_cfg.num_classes,
    )

    return {
        "label": label,
        "param_count": param_count,
        "best_val_acc": history["best_val_acc"],
        "test_acc": test_acc,
        "per_class_acc": per_class,
        "history": history,
    }


def _print_summary_table(results: List[Dict[str, Any]], sweep_name: str) -> None:
    """Pretty-print a summary table for one sweep.

    Args:
        results: List of result dicts from :func:`_run_single_experiment`.
        sweep_name: Name of the sweep for the header.
    """
    print(f"\n{'='*70}")
    print(f"  Summary – {sweep_name}")
    print(f"{'='*70}")
    print(f"  {'Label':<45} {'Params':>10} {'ValAcc':>8} {'TestAcc':>8}")
    print(f"  {'-'*45} {'-'*10} {'-'*8} {'-'*8}")
    for r in results:
        print(f"  {r['label']:<45} {r['param_count']:>10,} "
              f"{r['best_val_acc']:>8.4f} {r['test_acc']:>8.4f}")
    print()


# ===================================================================
# Experiment A – Hyperparameter Tuning (Training Framework)
# ===================================================================
# Sweep: LR × Scheduler
#   LR:        [0.01, 0.001, 0.0001]
#   Scheduler: [None, StepLR, ReduceLROnPlateau]
# ===================================================================

def sweep_A_training(epochs: int = 50,
                     device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment A: Tune learning rate and LR scheduler.

    Sweeps a grid of LR ∈ {0.01, 0.001, 0.0001} × scheduler ∈
    {none, step, reduce_on_plateau}. All other parameters are baseline.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    mcfg: MLPConfig = default_model_cfg()

    results: List[Dict[str, Any]] = []
    for lr in [0.01, 0.001, 0.0001]:
        for sched in ["none", "step", "reduce_on_plateau"]:
            label: str = f"lr={lr} sched={sched}"
            tcfg: TrainConfig = replace(
                default_train_cfg(epochs),
                learning_rate=lr, scheduler=sched,
            )
            results.append(_run_single_experiment(label, mcfg, tcfg, device))

    _print_summary_table(results, "Experiment A – Training Framework")
    return results


# ===================================================================
# Experiment B – MLP Architecture Sweep
# ===================================================================
# Sweep grid: depth × width
#   Depth: [1, 2, 3, 5]
#   Width: [64, 128, 256, 512]
# ===================================================================

def sweep_B_architecture(epochs: int = 50,
                         device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment B: Analyse the impact of depth and width.

    Tests a full grid of #layers ∈ {1, 2, 3, 5} × width ∈
    {64, 128, 256, 512}.  All layers in a given experiment share the
    same width.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    tcfg: TrainConfig = default_train_cfg(epochs)

    depths: List[int] = [1, 2, 3, 5]
    widths: List[int] = [64, 128, 256, 512]

    results: List[Dict[str, Any]] = []
    for d in depths:
        for w in widths:
            hidden: List[int] = [w] * d
            label: str = f"depth={d} width={w}"
            mcfg: MLPConfig = replace(default_model_cfg(), hidden_sizes=hidden)
            results.append(_run_single_experiment(label, mcfg, tcfg, device))

    _print_summary_table(results, "Experiment B – Architecture (depth × width)")
    return results


# ===================================================================
# Experiment C – Activation Functions
# ===================================================================
# Compare: ReLU vs GELU
# ===================================================================

def sweep_C_activations(epochs: int = 50,
                        device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment C: Compare ReLU and GELU activation functions.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    tcfg: TrainConfig = default_train_cfg(epochs)

    results: List[Dict[str, Any]] = []
    for act in ["relu", "gelu"]:
        mcfg: MLPConfig = replace(default_model_cfg(), activation=act)
        results.append(_run_single_experiment(f"activation={act}", mcfg, tcfg, device))

    _print_summary_table(results, "Experiment C – Activation Functions")
    return results


# ===================================================================
# Experiment D – Dropout Regularisation
# ===================================================================
# Dropout ratio: [0.0, 0.2, 0.5]
# ===================================================================

def sweep_D_dropout(epochs: int = 50,
                    device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment D: Analyse the impact of dropout ratio.

    Tests dropout ∈ {0.0, 0.2, 0.5}. Dropout layers are placed after
    each activation function.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    tcfg: TrainConfig = default_train_cfg(epochs)

    results: List[Dict[str, Any]] = []
    for drop in [0.0, 0.2, 0.5]:
        mcfg: MLPConfig = replace(default_model_cfg(), dropout=drop)
        results.append(_run_single_experiment(f"dropout={drop}", mcfg, tcfg, device))

    _print_summary_table(results, "Experiment D – Dropout")
    return results


# ===================================================================
# Experiment E – Batch Normalisation
# ===================================================================
# Compare: No BN / BN before activation / BN after activation
# ===================================================================

def sweep_E_batchnorm(epochs: int = 50,
                      device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment E: Analyse BN and its placement (before vs after activation).

    Three setups:
    1. No BN (baseline).
    2. BN before activation (Linear → BN → ReLU).
    3. BN after activation (Linear → ReLU → BN).

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    tcfg: TrainConfig = default_train_cfg(epochs)

    bn_configs: List[tuple] = [
        ("no_BN",         False, True),
        ("BN_before_act", True,  True),
        ("BN_after_act",  True,  False),
    ]

    results: List[Dict[str, Any]] = []
    for label, use_bn, bn_before in bn_configs:
        mcfg: MLPConfig = replace(
            default_model_cfg(),
            use_batchnorm=use_bn, bn_before_act=bn_before,
        )
        results.append(_run_single_experiment(label, mcfg, tcfg, device))

    _print_summary_table(results, "Experiment E – Batch Normalisation")
    return results


# ===================================================================
# Experiment F – L1 / L2 Regularisation
# ===================================================================
# Regulariser: [L1, L2]  ×  Coefficient: [1e-3, 1e-4, 1e-5]
# ===================================================================

def sweep_F_regularization(epochs: int = 50,
                           device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Experiment F: Analyse L1/L2 regularisation and coefficient.

    Tests a grid of type ∈ {L1, L2} × coeff ∈ {1e-3, 1e-4, 1e-5},
    plus a no-regularisation baseline.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        List of result dicts.
    """
    device = device or get_device()
    mcfg: MLPConfig = default_model_cfg()

    reg_configs: List[tuple] = [("reg=none coeff=0", "none", 0.0)]
    for rtype in ["l1", "l2"]:
        for coeff in [1e-3, 1e-4, 1e-5]:
            reg_configs.append((f"reg={rtype} coeff={coeff}", rtype, coeff))

    results: List[Dict[str, Any]] = []
    for label, rtype, coeff in reg_configs:
        tcfg: TrainConfig = replace(
            default_train_cfg(epochs), reg_type=rtype, reg_coeff=coeff,
        )
        results.append(_run_single_experiment(label, mcfg, tcfg, device))

    _print_summary_table(results, "Experiment F – Regularisation")
    return results


# ---------------------------------------------------------------------------
# Registry & aggregator
# ---------------------------------------------------------------------------

SWEEP_REGISTRY: Dict[str, Callable] = {
    "A_training":        sweep_A_training,
    "B_architecture":    sweep_B_architecture,
    "C_activations":     sweep_C_activations,
    "D_dropout":         sweep_D_dropout,
    "E_batchnorm":       sweep_E_batchnorm,
    "F_regularization":  sweep_F_regularization,
}


def run_all_sweeps(epochs: int = 50,
                   device: Optional[torch.device] = None) -> List[Dict[str, Any]]:
    """Execute every registered sweep and return combined results.

    Args:
        epochs: Maximum training epochs per configuration.
        device: Torch device (auto-detected if ``None``).

    Returns:
        Flat list of all result dicts.
    """
    device = device or get_device()
    all_results: List[Dict[str, Any]] = []
    for name, sweep_fn in SWEEP_REGISTRY.items():
        results: List[Dict[str, Any]] = sweep_fn(epochs=epochs, device=device)
        for r in results:
            r["sweep"] = name
        all_results.extend(results)
    return all_results


def save_results_csv(results: List[Dict[str, Any]],
                     path: str = "sweep_results.csv") -> None:
    """Write sweep results to a CSV file.

    Args:
        results: List of result dicts from sweeps.
        path: Output file path.
    """
    fieldnames: List[str] = ["sweep", "label", "param_count", "best_val_acc", "test_acc"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)
    print(f"\nResults saved to {path}")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse command-line arguments and dispatch the requested sweep(s)."""
    args: argparse.Namespace = get_args()

    device: torch.device = get_device()
    print(f"Device: {device}")

    if args.sweep == "all":
        results: List[Dict[str, Any]] = run_all_sweeps(
            epochs=args.epochs, device=device,
        )
    else:
        sweep_fn: Callable = SWEEP_REGISTRY[args.sweep]
        results = sweep_fn(epochs=args.epochs, device=device)
        for r in results:
            r["sweep"] = args.sweep

    save_results_csv(results, args.output)


if __name__ == "__main__":
    main()