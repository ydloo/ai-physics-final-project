#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galaxy10 DECaLS: Multi-Seed Benchmark for DenseNet-121 Multi-Scale Feature Aggregation
------------------------------------------------------------------------------------
Extension Model: Multi-Scale Feature Aggregation + StepLR Scheduler
Combines Block 3 (1024 channels, 14x14) and Block 4 (1024 channels, 7x7) features.
Total concatenated dimension: 2048.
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import torchvision.transforms.functional as TF

# Prevent OpenCV multi-threading from competing with PyTorch DataLoader workers
cv2.setNumThreads(0)

# ==============================================================================
# 0. Directory, Hardware & Logging Setup
# ==============================================================================
CPU_COUNT = os.cpu_count() or 2
NUM_WORKERS = min(4, CPU_COUNT) if os.name != "nt" else 0
torch.set_num_threads(min(8, CPU_COUNT))

DATA_DIR = os.path.join(".", "data")
OUTPUT_DIR = os.path.join(".", "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

LOG_PATH = os.path.join(OUTPUT_DIR, "multi_scale_experiments.log")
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
            logger.info(
                f"Loaded successfully! Images shape: {images.shape}, Labels count: {len(labels)}"
            )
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
# 2. Morphological Preprocessing & PyTorch Dataset
# ==============================================================================
def preprocess_all_images_morphology(images_np, kernel_size=3):
    logger.info("Starting one-time OpenCV Morphological Opening preprocessing on RAM...")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    cleaned_imgs = np.zeros_like(images_np)

    for i in range(len(images_np)):
        for c in range(3):
            cleaned_imgs[i, :, :, c] = cv2.morphologyEx(
                images_np[i, :, :, c], cv2.MORPH_OPEN, kernel
            )
        if (i + 1) % 5000 == 0 or (i + 1) == len(images_np):
            logger.info(f"Preprocessed [{i + 1}/{len(images_np)}] images...")

    logger.info("Morphological Opening completed successfully!")
    return cleaned_imgs


class Galaxy10DenseNetDataset(Dataset):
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
            tx = int(torch.randint(-11, 12, (1,)).item())
            ty = int(torch.randint(-11, 12, (1,)).item())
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
# 3. Multi-Scale Feature Aggregation Architecture & Evaluator
# ==============================================================================
class DenseNet121_MultiScale(nn.Module):
    def __init__(self, num_classes=10):
        super(DenseNet121_MultiScale, self).__init__()
        base_model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

        # Block 3 Feature Extractor: Output [B, 1024, 14, 14]
        self.features_block3 = nn.Sequential(
            base_model.features.conv0,
            base_model.features.norm0,
            base_model.features.relu0,
            base_model.features.pool0,
            base_model.features.denseblock1,
            base_model.features.transition1,
            base_model.features.denseblock2,
            base_model.features.transition2,
            base_model.features.denseblock3,
        )

        # Block 4 Feature Extractor: Output [B, 1024, 7, 7]
        self.features_block4 = nn.Sequential(
            base_model.features.transition3,
            base_model.features.denseblock4,
            base_model.features.norm5,
        )

        # Multi-Scale Classifier Head: 1024 + 1024 = 2048 dims
        self.classifier = nn.Linear(1024 + 1024, num_classes)

    def forward(self, x):
        feat3 = self.features_block3(x)       # [B, 1024, 14, 14]
        feat4 = self.features_block4(feat3)   # [B, 1024, 7, 7]

        p3 = F.adaptive_avg_pool2d(feat3, (1, 1)).flatten(1)  # [B, 1024]
        p4 = F.adaptive_avg_pool2d(feat4, (1, 1)).flatten(1)  # [B, 1024]

        concat_feat = torch.cat([p3, p4], dim=1)              # [B, 2048]
        out = self.classifier(concat_feat)
        return out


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
# 4. Single Seed Runner for Multi-Scale Model
# ==============================================================================
def run_multiscale_seed(images_cleaned, labels, seed, epochs=30, batch_size=32):
    set_seed(seed)
    logger.info(f"--- Running DenseNet-121 Multi-Scale Seed {seed:3d} ---")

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

    model = DenseNet121_MultiScale(num_classes=10).to(device)

    counts = np.bincount(train_lbls, minlength=10)
    class_weights = torch.tensor(
        len(train_lbls) / (10.0 * counts), dtype=torch.float32
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    best_val_acc = 0.0
    save_path = os.path.join(OUTPUT_DIR, f"densenet121_multiscale_seed{seed}_best.pth")

    for epoch in range(epochs):
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0
        for inputs, labels_b in train_loader:
            inputs, labels_b = inputs.to(device), labels_b.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels_b)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += labels_b.size(0)
            correct_train += (predicted == labels_b).sum().item()

        epoch_val_acc = evaluate_model(model, val_loader)
        scheduler.step()

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            logger.info(
                f"Multi-Scale Seed {seed:3d} | Epoch [{epoch + 1:02d}/{epochs:02d}] | "
                f"Val Acc: {epoch_val_acc:.2f}% (Best: {best_val_acc:.2f}%)"
            )

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    test_acc = evaluate_model(model, test_loader)

    logger.info(
        f"Multi-Scale Seed {seed:3d} Complete | Best Val Acc: {best_val_acc:.2f}% | "
        f"Test Acc: {test_acc:.2f}%\n"
    )
    return best_val_acc, test_acc


# ==============================================================================
# 5. Main Controller
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Multi-Seed Benchmark for DenseNet-121 Multi-Scale Feature Aggregation"
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 123, 999], help="Random seeds to evaluate"
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Epochs for DenseNet-121 Multi-Scale"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for DataLoader"
    )
    args = parser.parse_args()

    logger.info(f"Device: {device} | DataLoader workers: {NUM_WORKERS} | Seeds: {args.seeds}")
    images_raw, labels = load_galaxy10_dataset()

    images_cleaned = preprocess_all_images_morphology(images_raw)

    logger.info("\n" + "=" * 50)
    logger.info("Starting DenseNet-121 Multi-Scale Multi-Seed Benchmark...")
    logger.info("=" * 50)

    ms_val_results, ms_test_results = [], []
    for s in args.seeds:
        val_a, test_a = run_multiscale_seed(
            images_cleaned, labels, seed=s, epochs=args.epochs, batch_size=args.batch_size
        )
        ms_val_results.append(val_a)
        ms_test_results.append(test_a)

    ms_val_mean, ms_val_std = np.mean(ms_val_results), np.std(ms_val_results)
    ms_test_mean, ms_test_std = np.mean(ms_test_results), np.std(ms_test_results)

    summary = f"""
================================================================================
DenseNet-121 Multi-Scale Multi-Seed Benchmark Report (Mean +/- Std)
================================================================================
Seeds Evaluated: {args.seeds}

| Model                           | Val Accuracy (Mean +/- Std) | Test Accuracy (Mean +/- Std) |
|---------------------------------|-----------------------------|------------------------------|
| DenseNet-121 Multi-Scale (Ours) | {ms_val_mean:.2f}% +/- {ms_val_std:.2f}%       | {ms_test_mean:.2f}% +/- {ms_test_std:.2f}%        |

Detailed Breakdown per Seed:
- Individual Val Accuracies : {[round(x, 2) for x in ms_val_results]}
- Individual Test Accuracies: {[round(x, 2) for x in ms_test_results]}
================================================================================
"""
    logger.info(summary)


if __name__ == "__main__":
    main()