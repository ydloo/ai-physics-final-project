#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Baseline Simple CNN for Galaxy10 DECaLS Classification
- Reproducible pipeline with fixed random seeds
- Loads dataset directly via h5py (no TensorFlow / astroNN dependency)
- Automatically downloads from Zenodo if not found locally
- Dynamically adapts CPU threads and DataLoader workers for portability
- Generates EDA plots, training/validation learning curves, and test evaluation
"""

import os
import random
import time
import shutil
import urllib.request
import numpy as np
import h5py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


# ==========================================
# 0. Reproducibility & Hardware Setup
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


SEED = 42
set_seed(SEED)

# Dynamically adapt CPU threads and workers for different machines (Server / Colab / Laptop)
CPU_COUNT = os.cpu_count() or 2
NUM_WORKERS = min(4, CPU_COUNT) if os.name != 'nt' else 0
torch.set_num_threads(min(8, CPU_COUNT))

DATA_DIR = os.path.join(".", "data")
OUTPUT_DIR = os.path.join(".", "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 1. Direct Galaxy10 Data Loader (h5py)
# ==========================================
def load_galaxy10_direct():
    default_h5_path = os.path.join(DATA_DIR, "Galaxy10_DECals.h5")
    astronn_dir = os.path.expanduser("~/.astroNN/datasets")

    possible_paths = [
        default_h5_path,
        os.path.join(DATA_DIR, "Galaxy10.h5"),
        "Galaxy10_DECals.h5",
        os.path.join(astronn_dir, "Galaxy10_DECals.h5"),
        os.path.join(astronn_dir, "Galaxy10.h5"),
    ]

    actual_file = None
    for path in possible_paths:
        if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
            actual_file = path
            break

    if actual_file is None:
        print(f"[DataLoader] Downloading Galaxy10_DECals.h5 from Zenodo to {default_h5_path}...")
        url = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"}
        )
        with urllib.request.urlopen(req) as response, open(default_h5_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        print("[DataLoader] Download complete!")
        actual_file = default_h5_path
    else:
        print(f"[DataLoader] Found existing dataset file at: {actual_file}")

    with h5py.File(actual_file, "r") as f:
        images = np.array(f["images"])
        labels = np.array(f["ans"])
    return images, labels


# ==========================================
# 2. Exploratory Data Analysis (EDA) & Learning Curve Plots
# ==========================================
def generate_eda_plots(images, labels):
    class_names = [
        "Disturbed", "Merging", "Round Smooth", "In-between Smooth",
        "Cigar Shaped Smooth", "Barred Spiral", "Unbarred Tight Spiral",
        "Unbarred Loose Spiral", "Edge-on without Bulge", "Edge-on with Bulge"
    ]

    unique_labels, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(13, 6))
    bars = plt.bar(unique_labels, counts, color="#4C72B0", edgecolor="black", alpha=0.85)

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 80,
            f"n={count}",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    plt.xlabel("Galaxy Morphology Class", fontsize=12, fontweight="bold")
    plt.ylabel("Number of Images (n)", fontsize=12, fontweight="bold")
    plt.title("Galaxy10 DECaLS Class Distribution (EDA)", fontsize=14, fontweight="bold")
    plt.xticks(
        unique_labels,
        [f"{i}: {name}" for i, name in enumerate(class_names)],
        rotation=25, ha="right", fontsize=10
    )
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "galaxy10_class_distribution.png"), dpi=300)
    plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(15, 7.5))
    axes = axes.ravel()
    rng = np.random.default_rng(SEED)

    for class_id in range(10):
        idx_list = np.where(labels == class_id)[0]
        sample_idx = rng.choice(idx_list)
        img = images[sample_idx]
        img_disp = img / 255.0 if img.max() > 1.0 else img

        axes[class_id].imshow(img_disp)
        axes[class_id].set_title(
            f"Class {class_id}\n{class_names[class_id]}",
            fontsize=10, fontweight="bold", pad=8
        )
        axes[class_id].axis("off")

    plt.suptitle("Galaxy10 DECaLS: Representative Galaxy Images for Each Class", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.4, top=0.88)
    plt.savefig(os.path.join(OUTPUT_DIR, "galaxy10_representative_images.png"), dpi=300)
    plt.close()
    print(f"Saved EDA plots to {OUTPUT_DIR}/")


def plot_learning_curves(train_losses, val_losses, train_accs, val_accs):
    epochs_range = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs_range, train_losses, marker="o", label="Train Loss", linewidth=2)
    ax1.plot(epochs_range, val_losses, marker="s", label="Val Loss", linewidth=2)
    ax1.set_title("Baseline CNN: Training & Validation Loss", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.set_xticks(list(epochs_range))
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    # Accuracy curve
    ax2.plot(epochs_range, [a * 100 for a in train_accs], marker="o", label="Train Acc", linewidth=2)
    ax2.plot(epochs_range, [a * 100 for a in val_accs], marker="s", label="Val Acc", linewidth=2)
    ax2.set_title("Baseline CNN: Training & Validation Accuracy", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.set_xticks(list(epochs_range))
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "baseline_cnn_learning_curves.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Learning curves saved to {save_path}")


# ==========================================
# 3. Dataset & Model Definition
# ==========================================
class Galaxy10Dataset(Dataset):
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
        label_tensor = torch.tensor(label, dtype=torch.long)
        return img_tensor, label_tensor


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
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)

            total_loss += loss.item() * batch_images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()

    return total_loss / total, correct / total


# ==========================================
# 4. Main Execution Pipeline
# ==========================================
def main():
    print("[1/6] Loading Galaxy10 DECaLS dataset directly via h5py...")
    images, labels = load_galaxy10_direct()
    print(f"Dataset loaded! Images shape: {images.shape}, Labels count: {len(labels)}")

    print("[2/6] Generating EDA plots...")
    generate_eda_plots(images, labels)

    print("[3/6] Splitting dataset (60% Train / 20% Val / 20% Test)...")
    train_val_imgs, test_imgs, train_val_lbls, test_lbls = train_test_split(
        images, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        train_val_imgs, train_val_lbls, test_size=0.25, random_state=SEED, stratify=train_val_lbls
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin_memory = (device.type == "cuda")
    batch_size = 32

    train_loader = DataLoader(
        Galaxy10Dataset(train_imgs, train_lbls),
        batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    val_loader = DataLoader(
        Galaxy10Dataset(val_imgs, val_lbls),
        batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )
    test_loader = DataLoader(
        Galaxy10Dataset(test_imgs, test_lbls),
        batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=use_pin_memory
    )

    print("[4/6] Initializing Baseline Simple CNN Model...")
    print(f"Using device: {device} | DataLoader workers: {NUM_WORKERS}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    model = BaselineCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    best_val_acc = 0.0
    best_model_path = os.path.join(OUTPUT_DIR, "baseline_cnn_best.pth")

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"[5/6] Starting Training for {epochs} Epochs...")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for batch_images, batch_labels in train_loader:
            batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)

            optimizer.zero_grad()
            outputs = model(batch_images)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_images.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += batch_labels.size(0)
            correct_train += (predicted == batch_labels).sum().item()

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        epoch_val_loss, epoch_val_acc = evaluate(model, val_loader, criterion, device)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        train_accs.append(epoch_train_acc)
        val_accs.append(epoch_val_acc)

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)

        print(
            f"Epoch [{epoch+1:02d}/{epochs:02d}] | "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%"
        )

    total_time = time.time() - start_time
    print(f"Training completed in {total_time/60:.2f} minutes! Best Val Acc: {best_val_acc*100:.2f}%")

    plot_learning_curves(train_losses, val_losses, train_accs, val_accs)

    print("[6/6] Evaluating best model on Test Set...")
    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")
    print(f"Best model weights saved to {best_model_path}")


if __name__ == "__main__":
    main()