"""
Training and Evaluation Routines
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Run one training epoch; return loss, accuracy, and mean gradient norm."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    grad_norms: List[float] = []

    for data, target in loader:
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()

        # Gradient norm
        gn = sum(
            p.grad.data.norm(2).item() ** 2
            for p in model.parameters()
            if p.grad is not None
        ) ** 0.5
        grad_norms.append(gn)

        optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

    return {
        "loss": total_loss / len(loader),
        "accuracy": correct / total,
        "grad_norm": float(np.mean(grad_norms)),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model; return loss and accuracy."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            total_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)

    return {
        "loss": total_loss / len(loader),
        "accuracy": correct / total,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-3,
) -> Dict[str, List]:
    """
    Full training loop with per-epoch metric logging and LR scheduling.

    Returns a history dict with keys:
        train_loss, val_loss, train_acc, val_acc,
        gradient_norms, parameter_norms, learning_rates, convergence_metrics
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)

    history: Dict[str, List] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "gradient_norms": [],
        "parameter_norms": [],
        "learning_rates": [],
        "convergence_metrics": [],
    }

    for epoch in range(epochs):
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)

        param_norms = model.get_parameter_norms()

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["gradient_norms"].append(train_metrics["grad_norm"])
        history["parameter_norms"].append(param_norms["l2_norm"])
        history["learning_rates"].append(optimizer.param_groups[0]["lr"])

        # Convergence metric: absolute change in train loss
        if epoch > 0:
            conv = abs(history["train_loss"][-1] - history["train_loss"][-2])
        else:
            conv = float("inf")
        history["convergence_metrics"].append(conv)

        scheduler.step(val_metrics["loss"])

        print(
            f"  Epoch {epoch + 1:02d}/{epochs} | "
            f"train_loss={train_metrics['loss']:.4f}  acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f}  acc={val_metrics['accuracy']:.4f} | "
            f"grad_norm={train_metrics['grad_norm']:.4f}"
        )

    return history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_detailed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Return accuracy, precision, recall, and F1 on the given loader."""
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for data, target in loader:
            data = data.to(device)
            pred = model(data).argmax(dim=1)
            preds_all.extend(pred.cpu().numpy())
            targets_all.extend(target.numpy())

    return {
        "accuracy": sum(p == t for p, t in zip(preds_all, targets_all)) / len(targets_all),
        "precision": precision_score(targets_all, preds_all, average="weighted", zero_division=0),
        "recall": recall_score(targets_all, preds_all, average="weighted", zero_division=0),
        "f1_score": f1_score(targets_all, preds_all, average="weighted", zero_division=0),
    }
