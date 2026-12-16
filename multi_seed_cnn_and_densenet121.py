#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galaxy10 DECaLS: Multi-Seed Benchmark Script (Baseline CNN vs DenseNet-121)
-------------------------------------------------------------------------
Description:
  Executes multi-seed experiments for both Baseline Simple CNN and DenseNet-121.
  Calculates Mean +/- Std on both Validation and Sealed Test sets.
  - Reproducible pipeline with fixed random seeds (CPU, CUDA, and DataLoader)
  - Loads dataset directly via h5py with automatic Zenodo download fallback
  - Dynamically adapts CPU threads and DataLoader workers for portability
"""

import argparse
import logging
import os
import random
import shutil
import urllib.request

import cv2
import h5py
import numpy as np
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import torchvision.transforms.functional as TF

# Prevent OpenCV multi-threading from competing with PyTorch DataLoader workers
cv2.setNumThreads(0)

# ==============================================================================
# 0. Directory & Logging Setup
# ==============================================================================
CPU_COUNT = os.cpu_count() or 2
NUM_WORKERS = min(4, CPU_COUNT) if os.name != "nt" else 0
torch.set_num_threads(min(8, CPU_COUNT))

DATA_DIR = os.path.join(".", "data")
OUTPUT_DIR = os.path.join(".", "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUTPUT_DIR, "multi_seed_experiments.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_PIN_MEMORY = (device.type == "cuda")


# ==============================================================================
# 1. Seed Control & Direct HDF5 Dataset Loader
# ==============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_galaxy10_dataset():
    default_h5_path = os.path.join(DATA_DIR, "Galaxy10_DECals.h5")
    astronn_dir = os.path.expanduser("~/.astroNN/datasets")

    possible_paths = [
        default_h5_path,
        os.path.join(DATA_DIR, "Galaxy10.h5"),
        "Galaxy10_DECals.h5",
        "Galaxy10.h5",
        os.path.join(astronn_dir, "Galaxy10_DECals.h5"),
        os.path.join(astronn_dir, "Galaxy10.h5"),
    ]

    for path in possible_paths:
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            logger.info(f"Loading dataset from local HDF5 path: {path}")
            with h5py.File(path, "r") as f:
                images = np.array(f["images"])
                labels = np.array(f["ans"])
            logger.info(f"Loaded successfully! Images shape: {images.shape}, Labels count: {len(labels)}")
            return images, labels

    url = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"
    logger.info(f"Local dataset not found. Downloading Galaxy10_DECals.h5 to {default_h5_path}...")

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
    with urllib.request.urlopen(req) as response, open(default_h5_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)

    logger.info("Download completed! Loading dataset...")
    with h5py.File(default_h5_path, "r") as f:
        images = np.array(f["images"])
        labels = np.array(f["ans"])
    return images, labels


# ==============================================================================
# 2. Morphological Preprocessing & PyTorch Datasets
# ==============================================================================
def preprocess_all_images_morphology(images_np, kernel_size=3):
    logger.info("Starting one-time Morphological Opening preprocessing on RAM...")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    cleaned_imgs = np.zeros_like(images_np)
    for i in range(len(images_np)):
        for c in range(3):
            cleaned_imgs[i, :, :, c] = cv2.morphologyEx(
                images_np[i, :, :, c], cv2.MORPH_OPEN, kernel
            )
    logger.info("Morphological Opening preprocessed successfully!")
    return cleaned_imgs


class Galaxy10Dataset(Dataset):
    """Dataset for Baseline Simple CNN"""

    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        img_tensor = torch.tensor(img, dtype=torch.float32) / 255.0
        img_tensor = img_tensor.permute(2, 0, 1)
        return img_tensor, torch.tensor(label, dtype=torch.long)


class Galaxy10DenseNetDataset(Dataset):
    """Dataset for DenseNet-121 with Dynamic Augmentations"""

    def __init__(self, images_cleaned, labels, is_train=True):
        self.images = images_cleaned
        self.labels = labels
        self.is_train = is_train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx]).permute(2, 0, 1).float() / 255.0

        if self.is_train:
            angle = float(torch.empty(1).uniform_(0, 360).item())
            img = TF.rotate(img, angle)
            img = TF.center_crop(img, (224, 224))
            tx = int(torch.randint(-33, 34, (1,)).item())
            ty = int(torch.randint(-33, 34, (1,)).item())
            img = TF.affine(img, angle=0, translate=[tx, ty], scale=1.0, shear=0)
            contrast_factor = float(torch.empty(1).uniform_(0.8, 1.2).item())
            img = TF.adjust_contrast(img, contrast_factor)
            if torch.rand(1).item() > 0.5:
                img = TF.hflip(img)
            if torch.rand(1).item() > 0.5:
                img = TF.vflip(img)
        else:
            img = TF.center_crop(img, (224, 224))

        img = img * 2.0 - 1.0
        return img, torch.tensor(self.labels[idx], dtype=torch.long)


# ==============================================================================
# 3. Baseline Simple CNN Architecture & Evaluator
# ==============================================================================
class BaselineCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def evaluate_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, batch_labels in loader:
            inputs, batch_labels = inputs.to(device), batch_labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
    return (correct / total) * 100.0


# ==============================================================================
# 4. Single Seed Runners
# ==============================================================================
def run_baseline_cnn_seed(images, labels, seed, epochs=10, batch_size=32):
    set_seed(seed)
    train_val_imgs, test_imgs, train_val_lbls, test_lbls = train_test_split(
        images, labels, test_size=0.15, random_state=seed, stratify=labels
    )
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        train_val_imgs,
        train_val_lbls,
        test_size=(0.15 / 0.85),
        random_state=seed,
        stratify=train_val_lbls,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        Galaxy10Dataset(train_imgs, train_lbls),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        Galaxy10Dataset(val_imgs, val_lbls),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )
    test_loader = DataLoader(
        Galaxy10Dataset(test_imgs, test_lbls),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )

    model = BaselineCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_val_acc = 0.0
    save_path = os.path.join(OUTPUT_DIR, f"baseline_cnn_seed{seed}_best.pth")

    for epoch in range(epochs):
        model.train()
        for inputs, labels_b in train_loader:
            inputs, labels_b = inputs.to(device), labels_b.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels_b)
            loss.backward()
            optimizer.step()

        val_acc = evaluate_model(model, val_loader)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    test_acc = evaluate_model(model, test_loader)

    logger.info(
        f"Baseline CNN Seed {seed:3d} Complete | Best Val: {best_val_acc:.2f}% | Test: {test_acc:.2f}%"
    )
    return best_val_acc, test_acc


def run_densenet_seed(images_cleaned, labels, seed, epochs=30, batch_size=32):
    set_seed(seed)
    train_val_imgs, test_imgs, train_val_lbls, test_lbls = train_test_split(
        images_cleaned, labels, test_size=0.15, random_state=seed, stratify=labels
    )
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        train_val_imgs,
        train_val_lbls,
        test_size=(0.15 / 0.85),
        random_state=seed,
        stratify=train_val_lbls,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        Galaxy10DenseNetDataset(train_imgs, train_lbls, is_train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        Galaxy10DenseNetDataset(val_imgs, val_lbls, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )
    test_loader = DataLoader(
        Galaxy10DenseNetDataset(test_imgs, test_lbls, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )

    densenet_model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    densenet_model.classifier = nn.Linear(densenet_model.classifier.in_features, 10)
    densenet_model = densenet_model.to(device)

    counts = np.bincount(train_lbls, minlength=10)
    class_weights = torch.tensor(len(train_lbls) / (10.0 * counts), dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(densenet_model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_val_acc = 0.0
    save_path = os.path.join(OUTPUT_DIR, f"densenet121_seed{seed}_best.pth")

    for epoch in range(epochs):
        densenet_model.train()
        for inputs, labels_b in train_loader:
            inputs, labels_b = inputs.to(device), labels_b.to(device)
            optimizer.zero_grad()
            outputs = densenet_model(inputs)
            loss = criterion(outputs, labels_b)
            loss.backward()
            optimizer.step()

        epoch_val_acc = evaluate_model(densenet_model, val_loader)
        scheduler.step()

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(densenet_model.state_dict(), save_path)

    densenet_model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    test_acc = evaluate_model(densenet_model, test_loader)

    logger.info(
        f"DenseNet-121 Seed {seed:3d} Complete | Best Val: {best_val_acc:.2f}% | Test: {test_acc:.2f}%\n"
    )
    return best_val_acc, test_acc


# ==============================================================================
# 5. Main Controller
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Multi-Seed Benchmark for Galaxy10 DECaLS")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 999], help="Random seeds to evaluate")
    parser.add_argument("--epochs_cnn", type=int, default=10, help="Epochs for Baseline CNN")
    parser.add_argument("--epochs_dn", type=int, default=30, help="Epochs for DenseNet-121")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for DataLoader")
    args = parser.parse_args()

    logger.info(f"Device: {device} | DataLoader workers: {NUM_WORKERS} | Seeds: {args.seeds}")
    images_raw, labels = load_galaxy10_dataset()

    # 1. Baseline Simple CNN Multi-Seed Benchmark
    logger.info("\n" + "=" * 50)
    logger.info("Starting Baseline Simple CNN Multi-Seed Benchmark...")
    logger.info("=" * 50)
    cnn_val_results, cnn_test_results = [], []
    for s in args.seeds:
        val_a, test_a = run_baseline_cnn_seed(
            images_raw, labels, seed=s, epochs=args.epochs_cnn, batch_size=args.batch_size
        )
        cnn_val_results.append(val_a)
        cnn_test_results.append(test_a)

    cnn_val_mean, cnn_val_std = np.mean(cnn_val_results), np.std(cnn_val_results)
    cnn_test_mean, cnn_test_std = np.mean(cnn_test_results), np.std(cnn_test_results)

    # 2. One-time Morphological Preprocessing (for DenseNet-121)
    images_cleaned = preprocess_all_images_morphology(images_raw)

    # 3. DenseNet-121 Multi-Seed Benchmark
    logger.info("\n" + "=" * 50)
    logger.info("Starting DenseNet-121 Multi-Seed Benchmark...")
    logger.info("=" * 50)
    dn_val_results, dn_test_results = [], []
    for s in args.seeds:
        val_a, test_a = run_densenet_seed(
            images_cleaned, labels, seed=s, epochs=args.epochs_dn, batch_size=args.batch_size
        )
        dn_val_results.append(val_a)
        dn_test_results.append(test_a)

    dn_val_mean, dn_val_std = np.mean(dn_val_results), np.std(dn_val_results)
    dn_test_mean, dn_test_std = np.mean(dn_test_results), np.std(dn_test_results)

    diff_test = dn_test_mean - cnn_test_mean

    # 4. Formatted Benchmark Report
    summary = f"""
================================================================================
Multi-Seed Benchmark Final Report (Mean +/- Std)
================================================================================
Seeds Evaluated: {args.seeds}

| Model               | Val Accuracy (Mean +/- Std) | Test Accuracy (Mean +/- Std) | Delta vs Baseline (Test) |
|---------------------|-----------------------------|------------------------------|--------------------------|
| Baseline Simple CNN | {cnn_val_mean:.2f}% +/- {cnn_val_std:.2f}%       | {cnn_test_mean:.2f}% +/- {cnn_test_std:.2f}%        | -                        |
| DenseNet-121 (Ours) | {dn_val_mean:.2f}% +/- {dn_val_std:.2f}%       | {dn_test_mean:.2f}% +/- {dn_test_std:.2f}%        | +{diff_test:.2f}%                  |

Detailed Breakdown:
- Baseline CNN Val Accs : {[round(x, 2) for x in cnn_val_results]}
- Baseline CNN Test Accs: {[round(x, 2) for x in cnn_test_results]}
- DenseNet-121 Val Accs : {[round(x, 2) for x in dn_val_results]}
- DenseNet-121 Test Accs: {[round(x, 2) for x in dn_test_results]}
================================================================================
"""
    logger.info(summary)


if __name__ == "__main__":
    main()