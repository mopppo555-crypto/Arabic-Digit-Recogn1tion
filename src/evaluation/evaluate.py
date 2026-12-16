
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from src.data.dataset import NpzDigitDataset
from src.models.cnn import CustomCNN
from src.models.resnet import build_resnet18


def calculate_metrics(y_true, y_pred):
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)

    accuracy = np.trace(cm) / np.sum(cm)
    class_metrics = {}

    for i in range(10):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        class_metrics[str(i)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        }

    return cm, {
        "accuracy": float(accuracy),
        "macro_precision": float(np.mean(
            [m["precision"] for m in class_metrics.values()]
        )),
        "macro_recall": float(np.mean(
            [m["recall"] for m in class_metrics.values()]
        )),
        "macro_f1_score": float(np.mean(
            [m["f1_score"] for m in class_metrics.values()]
        )),
        "per_class": class_metrics
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["cnn", "cnn_augmented", "resnet18"],
        required=True
    )

    parser.add_argument(
        "--data",
        default="data/processed/test.npz"
    )

    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Loading test dataset...")

    ds = NpzDigitDataset(args.data)

    loader = DataLoader(
        ds,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    print("Test samples:", len(ds))

    if args.model in ["cnn", "cnn_augmented"]:
        model = CustomCNN()
    else:
        model = build_resnet18(pretrained=False)

    checkpoint_path = (
        args.checkpoint
        or f"artifacts/{args.model}_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    predictions = []
    actual_labels = []

    start = time.perf_counter()

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.numpy())

    elapsed = time.perf_counter() - start

    y_true = np.array(actual_labels)
    y_pred = np.array(predictions)

    cm, metrics = calculate_metrics(y_true, y_pred)

    inference_ms = 1000 * elapsed / len(ds)

    results = {
        "model": args.model,
        "test_samples": len(ds),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1_score": metrics["macro_f1_score"],
        "per_class": metrics["per_class"],
        "inference_seconds": elapsed,
        "inference_ms_per_image": inference_ms
    }

    artifacts = Path("artifacts")
    artifacts.mkdir(exist_ok=True)

    with open(
        artifacts / f"{args.model}_test_metrics.json",
        "w"
    ) as file:
        json.dump(results, file, indent=2)

    plt.figure(figsize=(9, 7))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(f"{args.model.upper()} - Test Confusion Matrix")
    plt.colorbar()

    plt.xticks(range(10), range(10))
    plt.yticks(range(10), range(10))
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(10):
        for j in range(10):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center", va="center"
            )

    plt.tight_layout()

    plt.savefig(
        artifacts / f"{args.model}_confusion_matrix.png",
        dpi=160
    )

    plt.close()

    print("\nFinal Test Results")
    print("------------------")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['macro_precision']:.4f}")
    print(f"Recall:    {metrics['macro_recall']:.4f}")
    print(f"F1-Score:  {metrics['macro_f1_score']:.4f}")
    print(f"Inference Time: {inference_ms:.3f} ms/image")
    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()
