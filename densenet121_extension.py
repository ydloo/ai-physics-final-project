#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Galaxy10 DECaLS: Single-Seed Experiment (DenseNet-121 Multi-Scale)
------------------------------------------------------------------
Highlights:
- Dual-Block Feature Concatenation: Block 3 (14x14) + Block 4 (7x7) -> 2048-dim
- Controlled LR Scheduler: StepLR (step_size=10, gamma=0.1)
- Morphological Opening (3x3) & Class-Weighted Cross-Entropy Loss
- Reproducible pipeline with fixed random seeds (CPU, CUDA, and DataLoader)
- Loads dataset directly via h5py with automatic Zenodo download fallback
- Outputs saved to ./outputs/:
  1. densenet121_multiscale_loss_acc_curves.png
  2. densenet121_multiscale_confusion_matrix.png
  3. densenet121_multiscale_seed{seed}_best.pth
  4. single_seed_multiscale.log
"""

import argparse
import logging
import os
import random
import shutil
import urllib.request

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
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

LOG_PATH = os.path.join(OUTPUT_DIR, "single_seed_multiscale.log")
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

GALAXY10_CLASSES = [
    "Disturbed",
    "Merging",
    "Round Smooth",
    "In-between Smooth",
    "Cigar Smooth",
    "Barred Spiral",
    "Unbarred Spiral",
    "Edge-on w/ Bulge",
    "Edge-on w/o Bulge",
    "Central Bulge",
]


# ==============================================================================
# 1. Seed Control & Direct HDF5 Dataset Loader
# ==============================================================================
def set_seed(seed=42):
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
            logger.info(f"Loading dataset from local path: {path}")
            with h5py.File(path, "r") as f:
                images = np.array(f["images"])
                labels = np.array(f["ans"])
            logger.info(
                f"Loaded successfully! Images shape: {images.shape}, Labels count: {len(labels)}"
            )
            return images, labels

    url = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"
    logger.info(f"Local dataset not found. Downloading dataset to {default_h5_path}...")

    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
    )
    with urllib.request.urlopen(req) as response, open(default_h5_path, "wb") as out_file:
        shutil.copyfileobj(response, out_file)

    logger.info("Download completed! Loading dataset...")
    with h5py.File(default_h5_path, "r") as f:
        images = np.array(f["images"])
        labels = np.array(f["ans"])
    return images, labels


# ==============================================================================
# 2. Morphological Opening Preprocessing & PyTorch Dataset
# ==============================================================================
def preprocess_all_images_morphology(images_np, kernel_size=3):
    logger.info("Performing OpenCV Morphological Opening preprocessing on RAM...")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    cleaned_imgs = np.zeros_like(images_np)

    for i in range(len(images_np)):
        for c in range(3):
            cleaned_imgs[i, :, :, c] = cv2.morphologyEx(
                images_np[i, :, :, c], cv2.MORPH_OPEN, kernel
            )
        if (i + 1) % 5000 == 0 or (i + 1) == len(images_np):
            logger.info(f"Preprocessed [{i + 1}/{len(images_np)}] images...")

    logger.info("Morphological Opening completed!")
    return cleaned_imgs


class Galaxy10Dataset(Dataset):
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
# 3. DenseNet-121 Multi-Scale Model (Block 3 + Block 4 Concat)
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
        feat3 = self.features_block3(x)  # [B, 1024, 14, 14]
        feat4 = self.features_block4(feat3)  # [B, 1024, 7, 7]

        p3 = F.adaptive_avg_pool2d(feat3, (1, 1)).flatten(1)  # [B, 1024]
        p4 = F.adaptive_avg_pool2d(feat4, (1, 1)).flatten(1)  # [B, 1024]

        concat_feat = torch.cat([p3, p4], dim=1)  # [B, 2048]
        out = self.classifier(concat_feat)
        return out


# ==============================================================================
# 4. Plotting Helpers
# ==============================================================================
def plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_path):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_losses, "o-", color="#1f77b4", linewidth=2, label="Train Loss")
    ax1.plot(epochs, val_losses, "s-", color="#ff7f0e", linewidth=2, label="Val Loss")
    ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("CrossEntropy Loss", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=11)

    ax2.plot(epochs, train_accs, "o-", color="#1f77b4", linewidth=2, label="Train Acc")
    ax2.plot(epochs, val_accs, "s-", color="#2ca02c", linewidth=2, label="Val Acc")
    ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Learning curves saved successfully to {save_path}")


def plot_confusion_matrix_raw(y_true, y_pred, class_names, save_path):
    class_labels_with_num = [f"{i}: {name}" for i, name in enumerate(class_names)]
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(11, 9))
    cax = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    cbar = fig.colorbar(cax)
    cbar.set_label("Number of Samples (Raw Counts)", fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
            )

    ax.set_xticks(range(len(class_labels_with_num)))
    ax.set_yticks(range(len(class_labels_with_num)))
    ax.set_xticklabels(class_labels_with_num, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(class_labels_with_num, fontsize=10)

    plt.title(
        "DenseNet-121 Multi-Scale Test Set Confusion Matrix (Raw Counts)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Confusion matrix saved successfully to {save_path}")


# ==============================================================================
# 5. Main Execution Pipeline
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="DenseNet-121 Multi-Scale Single-Seed Experiment"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for experiment")
    parser.add_argument("--epochs", type=int, default=30, help="Total training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for DataLoader")
    args = parser.parse_args()

    set_seed(args.seed)
    logger.info(
        f"--- Starting Single-Seed Experiment (Seed: {args.seed}, Epochs: {args.epochs}, "
        f"Device: {device}, Workers: {NUM_WORKERS}) ---"
    )

    # 1. Data Loading & Preprocessing
    images_raw, labels = load_galaxy10_dataset()
    images_cleaned = preprocess_all_images_morphology(images_raw)

    # 2. Stratified Splitting (Train: 70%, Val: 15%, Test: 15%)
    train_val_imgs, test_imgs, train_val_lbls, test_lbls = train_test_split(
        images_cleaned,
        labels,
        test_size=0.15,
        random_state=args.seed,
        stratify=labels,
    )
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        train_val_imgs,
        train_val_lbls,
        test_size=(0.15 / 0.85),
        random_state=args.seed,
        stratify=train_val_lbls,
    )

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        Galaxy10Dataset(train_imgs, train_lbls, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        Galaxy10Dataset(val_imgs, val_lbls, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )
    test_loader = DataLoader(
        Galaxy10Dataset(test_imgs, test_lbls, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=USE_PIN_MEMORY,
    )

    # 3. Model, Loss & Optimizer (StepLR matched to Baseline)
    model = DenseNet121_MultiScale(num_classes=10).to(device)

    counts = np.bincount(train_lbls, minlength=10)
    class_weights = torch.tensor(
        len(train_lbls) / (10.0 * counts), dtype=torch.float32
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # 4. Training & Validation Loop
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    best_val_acc = 0.0
    best_model_path = os.path.join(
        OUTPUT_DIR, f"densenet121_multiscale_seed{args.seed}_best.pth"
    )

    for epoch in range(args.epochs):
        # Train Phase
        model.train()
        running_train_loss, correct_train, total_train = 0.0, 0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += targets.size(0)
            correct_train += (predicted == targets).sum().item()

        epoch_train_loss = running_train_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100.0

        # Validation Phase
        model.eval()
        running_val_loss, correct_val, total_val = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += targets.size(0)
                correct_val += (predicted == targets).sum().item()

        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100.0
        scheduler.step()

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)

        logger.info(
            f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] | Train Loss: {epoch_train_loss:.4f}, "
            f"Train Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f}, "
            f"Val Acc: {epoch_val_acc:.2f}% (Best: {best_val_acc:.2f}%)"
        )

    # 5. Plot & Save Learning Curves
    curves_path = os.path.join(OUTPUT_DIR, "densenet121_multiscale_loss_acc_curves.png")
    plot_learning_curves(train_losses, val_losses, train_accs, val_accs, save_path=curves_path)

    # 6. Test Set Evaluation
    logger.info("\nEvaluating Best Model Weights on Sealed Test Set...")
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())

    test_acc = (np.array(all_preds) == np.array(all_targets)).mean() * 100.0

    # 7. Plot Confusion Matrix & Generate Report
    cm_path = os.path.join(OUTPUT_DIR, "densenet121_multiscale_confusion_matrix.png")
    plot_confusion_matrix_raw(all_targets, all_preds, GALAXY10_CLASSES, save_path=cm_path)

    report_str = classification_report(
        all_targets, all_preds, target_names=GALAXY10_CLASSES, digits=4
    )

    summary_report = f"""
================================================================================
Single-Seed Experiment Summary (Seed {args.seed})
================================================================================
Best Validation Accuracy : {best_val_acc:.2f}%
Sealed Test Accuracy     : {test_acc:.2f}%

Classification Report on Test Set:
{report_str}
================================================================================
Saved Artifacts:
- Learning Curves Image : {curves_path}
- Confusion Matrix Image: {cm_path}
- Best Model Weights    : {best_model_path}
- Log File              : {LOG_PATH}
================================================================================
"""
    logger.info(summary_report)


if __name__ == "__main__":
    main()