"""Training loop with configurable optimizer, scheduler, regularisation, and early stopping.

This module provides :func:`run_training` which trains a model on MNIST
and returns the full training history so that sweep runners can collect
metrics without parsing stdout.
"""

import copy
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple
from torch.utils.data import random_split

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass
class TrainConfig:
    """All training-related hyper-parameters.

    Attributes:
        data_dir: Root directory for MNIST download.
        num_workers: DataLoader workers.
        batch_size: Mini-batch size.
        epochs: Maximum training epochs.
        learning_rate: Initial learning rate.
        optimizer: ``"adam"`` or ``"sgd"``.
        scheduler: ``"step"``, ``"cosine"``, or ``"none"``.
        reg_type: ``"none"``, ``"l1"``, or ``"l2"``.
        reg_coeff: Regularisation coefficient.
        patience: Early-stopping patience (0 = disabled).
        save_path: Where to save the best checkpoint.
        log_interval: Print every *N* batches.
        seed: Random seed (used in file naming only).
    """

    data_dir: str = "./data"
    num_workers: int = 2
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    optimizer: Literal["adam", "sgd"] = "adam"
    scheduler: Literal["step", "reduce_on_plateau", "none"] = "none"
    reg_type: Literal["none", "l1", "l2"] = "none"
    reg_coeff: float = 0.0
    patience: int = 5
    save_path: str = "best_model.pth"
    log_interval: int = 100
    seed: int = 42


def get_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    """Build MNIST train / validation data loaders.

    Args:
        cfg: Training configuration.

    Returns:
        ``(train_loader, val_loader)`` tuple.
    """
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    full_train_ds = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=tf)

    # Split into 54k train, 6k val
    train_size = int(0.9 * len(full_train_ds))
    val_size = len(full_train_ds) - train_size
    train_ds, val_ds = random_split(full_train_ds, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True,  num_workers=cfg.num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers)
    return train_loader, val_loader


def _l1_penalty(model: nn.Module) -> torch.Tensor:
    """Compute L1 norm of all parameters for regularisation."""
    return sum(p.abs().sum() for p in model.parameters())


def _build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Instantiate the optimizer specified by *cfg*.

    L2 regularisation (weight decay) is applied here when ``cfg.reg_type == "l2"``.
    """
    wd = cfg.reg_coeff if cfg.reg_type == "l2" else 0.0
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=wd)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.learning_rate,
                               momentum=0.9, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {cfg.optimizer!r}")


def _build_scheduler(optimizer: torch.optim.Optimizer,
                     cfg: TrainConfig) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """Instantiate the LR scheduler specified by *cfg*.

    Returns ``None`` when ``cfg.scheduler == "none"``.
    """
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    if cfg.scheduler == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )
    if cfg.scheduler == "none":
        return None
    raise ValueError(f"Unknown scheduler: {cfg.scheduler!r}")


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: torch.optim.Optimizer, criterion: nn.Module,
                    device: torch.device, cfg: TrainConfig) -> Tuple[float, float]:
    """Train for a single epoch.

    Args:
        model: The network.
        loader: Training data loader.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: Torch device.
        cfg: Training config (used for L1 reg and log interval).

    Returns:
        ``(avg_loss, accuracy)`` over the epoch.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)

        # L1 regularisation is added explicitly to the loss
        if cfg.reg_type == "l1":
            loss = loss + cfg.reg_coeff * _l1_penalty(model)

        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * imgs.size(0)
        correct += out.argmax(1).eq(labels).sum().item()
        n += imgs.size(0)

        if (batch_idx + 1) % cfg.log_interval == 0:
            print(f"  [{batch_idx+1}/{len(loader)}] "
                  f"loss: {total_loss/n:.4f}  acc: {correct/n:.4f}")

    return total_loss / n, correct / n


def validate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """Evaluate on validation / test set.

    Args:
        model: The network.
        loader: Validation data loader.
        criterion: Loss function.
        device: Torch device.

    Returns:
        ``(avg_loss, accuracy)`` over the data.
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.detach().item() * imgs.size(0)
            correct += out.argmax(1).eq(labels).sum().item()
            n += imgs.size(0)
    return total_loss / n, correct / n


def run_training(model: nn.Module, cfg: TrainConfig,
                 device: torch.device) -> Dict[str, object]:
    """Full training loop with validation, early stopping, and LR scheduling.

    Args:
        model: The network (already on *device*).
        cfg: Training configuration.
        device: Torch device.

    Returns:
        A dict with keys ``train_loss``, ``train_acc``, ``val_loss``,
        ``val_acc`` (each a list of floats, one per epoch) and
        ``best_val_acc`` (float).
    """
    train_loader, val_loader = get_loaders(cfg)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    history: Dict[str, List[float]] = {
        "train_loss": [], "train_acc": [],
        "val_loss": [],   "val_acc": [],
    }

    best_acc = 0.0
    best_weights = None
    epochs_no_improve = 0
    best_val_loss = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.epochs}")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer,
                                          criterion, device, cfg)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        if scheduler is not None:
            # ReduceLROnPlateau requires the monitored metric
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Train loss: {tr_loss:.4f}  acc: {tr_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc

        # Early stopping based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_weights = copy.deepcopy(model.state_dict())
            print(f"  ✓ Saved best model (val_acc={best_acc:.4f})")
        else:
            epochs_no_improve += 1

        if cfg.patience > 0 and epochs_no_improve >= cfg.patience:
            print(f"  ⏹ Early stopping at epoch {epoch} (patience={cfg.patience})")
            break

    # Restore best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
    print(f"\nTraining done. Best val accuracy: {best_acc:.4f}")

    history["best_val_acc"] = best_acc
    return history