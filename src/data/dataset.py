
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np


class DigitFolderDataset(Dataset):
    def __init__(self, root, train=False):
        self.root = Path(root)
        self.samples = []

        for class_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            try:
                label = int(class_dir.name)
            except ValueError:
                from .labels import normalize_label
                label = normalize_label(class_dir.name)

            if label not in range(10):
                continue

            for path in class_dir.rglob("*"):
                if path.suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
                }:
                    self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(f"No labeled images found under {self.root}")

        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("L")
        return self.transform(image), label


class NpzDigitDataset(Dataset):
    def __init__(self, file_path, augment=False):
        data = np.load(file_path)

        self.images = data["X"]
        self.labels = data["y"]
        self.augment = augment

        self.augmentation = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomAffine(
                degrees=10,
                translate=(0.08, 0.08),
                scale=(0.90, 1.10),
                fill=0
            ),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index].astype("float32") / 255.0

        image = torch.from_numpy(image).unsqueeze(0)

        if self.augment:
            image = self.augmentation(image)

        image = (image - 0.5) / 0.5

        label = int(self.labels[index])

        return image, label
