
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import NpzDigitDataset
from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    correct = 0
    count = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        count += y.size(0)

    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--augment", action="store_true")

    args = parser.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)
    print("Loading datasets...")

    data_path = Path(args.data)

    train_ds = NpzDigitDataset(
        data_path / "train.npz",
        augment=args.augment
    )

    val_ds = NpzDigitDataset(data_path / "val.npz", augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    if args.model == "cnn":
        model = CustomCNN()
    else:
        model = build_resnet18(pretrained=not args.no_pretrained)

    model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)

    suffix = "_augmented" if args.augment else ""
    checkpoint_path = artifacts / f"{args.model}{suffix}_best.pth"
    history_path = artifacts / f"{args.model}{suffix}_history.json"

    best_acc = -1
    history = []

    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc

            torch.save({
                "model_name": args.model,
                "state_dict": model.state_dict(),
                "best_val_accuracy": best_acc,
                "seed": args.seed,
                "augmentation": args.augment
            }, checkpoint_path)

    elapsed = time.perf_counter() - start

    with open(history_path, "w") as file:
        json.dump({
            "history": history,
            "training_seconds": elapsed
        }, file, indent=2)

    print("\nTraining completed!")
    print("Best Validation Accuracy:", f"{best_acc:.4f}")
    print("Training Time:", f"{elapsed:.2f} seconds")
    print("Saved model:", checkpoint_path)


if __name__ == "__main__":
    main()
