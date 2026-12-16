#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
DenseNet-121 Baseline for Galaxy10 DECaLS Classification
- Reproducible pipeline with fixed random seeds (CPU, CUDA, and DataLoader)
- Loads dataset directly via h5py with automatic Zenodo download fallback
- Applies OpenCV morphological opening (3x3) and training data augmentation
- Uses inverse-frequency class weights in CrossEntropyLoss and StepLR scheduler
- Generates learning curves, validation/test confusion matrices, and classification reports
"""

import os
import random
import shutil
import time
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
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import torchvision.transforms.functional as TF

# Prevent OpenCV multi-threading from competing with PyTorch DataLoader workers
cv2.setNumThreads(0)


# ==============================================================================
# 0. Reproducibility & Directory Setup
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


SEED = 42
set_seed(SEED)

CPU_COUNT = os.cpu_count() or 2
NUM_WORKERS = min(4, CPU_COUNT) if os.name != "nt" else 0
torch.set_num_threads(min(8, CPU_COUNT))

DATA_DIR = os.path.join(".", "data")
OUTPUT_DIR = os.path.join(".", "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# 1. Direct Galaxy10 Data Loader (h5py)
# ==============================================================================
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
        print(f"[DataLoader] Downloading Galaxy10_DECals.h5 from Zenodo to {default_h5_path}...", flush=True)
        url = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"},
        )
        with urllib.request.urlopen(req) as response, open(default_h5_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        print("[DataLoader] Download complete!", flush=True)
        actual_file = default_h5_path
    else:
        print(f"[DataLoader] Found existing dataset file at: {actual_file}", flush=True)

    with h5py.File(actual_file, "r") as f:
        images = np.array(f["images"])
        labels = np.array(f["ans"])
    return images, labels


# ==============================================================================
# 2. Morphological Preprocessing & Dataset Definition
# ==============================================================================
def preprocess_all_images_morphology(images_np, kernel_size=3):
    print("Starting one-time OpenCV Morphological Opening preprocessing on RAM...", flush=True)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    cleaned_imgs = np.zeros_like(images_np)

    for i in range(len(images_np)):
        for c in range(3):
            cleaned_imgs[i, :, :, c] = cv2.morphologyEx(
                images_np[i, :, :, c], cv2.MORPH_OPEN, kernel
            )
        if (i + 1) % 5000 == 0 or (i + 1) == len(images_np):
            print(f"Preprocessed [{i + 1}/{len(images_np)}] images...", flush=True)

    print("Preprocessing completed successfully!", flush=True)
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
# 3. Plotting & Evaluation Helpers
# ==============================================================================
def plot_learning_curves(train_loss_list, val_loss_list, train_acc_list, val_acc_list, epochs):
    print("\nPlotting Learning and Validation Curves...", flush=True)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), train_loss_list, label="Train Loss", color="blue")
    plt.plot(range(1, epochs + 1), val_loss_list, label="Val Loss", color="orange")
    plt.title("Training and Validation Loss", fontsize=12, pad=10)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), train_acc_list, label="Train Acc", color="blue")
    plt.plot(range(1, epochs + 1), val_acc_list, label="Val Acc", color="orange")
    plt.title("Training and Validation Accuracy", fontsize=12, pad=10)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "densenet121_learning_curve.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved Learning Curve image to {save_path}", flush=True)


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="left")
    ax.set_yticklabels(class_names)

    threshold = cm.max() / 2.0
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm[i, j]
            color = "white" if val > threshold else "black"
            ax.text(
                j,
                i,
                f"{val:d}",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
                fontweight="bold" if i == j else "normal",
            )

    plt.title(title, fontsize=12, pad=20)
    plt.xlabel("Predicted Class", fontsize=11, fontweight="bold")
    plt.ylabel("True Class", fontsize=11, fontweight="bold")
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix image to {save_path}", flush=True)


# ==============================================================================
# 4. Main Execution Pipeline
# ==============================================================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_pin_memory = (device.type == "cuda")
    print(f"[Setup] Using device: {device} | DataLoader workers: {NUM_WORKERS}", flush=True)
    if torch.cuda.is_available():
        print(f"[Setup] GPU Name: {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load & preprocess dataset
    images, labels = load_galaxy10_direct()
    print(f"Loaded successfully! Images: {images.shape}, Labels: {labels.shape}", flush=True)
    images_cleaned = preprocess_all_images_morphology(images, kernel_size=3)

    # 2. Stratified split: 70% Train / 15% Val / 15% Test
    train_imgs, test_imgs, train_lbls, test_lbls = train_test_split(
        images_cleaned, labels, test_size=0.30, random_state=SEED, stratify=labels
    )
    val_imgs, test_imgs, val_lbls, test_lbls = train_test_split(
        test_imgs, test_lbls, test_size=0.50, random_state=SEED, stratify=test_lbls
    )
    print(
        f"Data split: Train={len(train_imgs)}, Val={len(val_imgs)}, Test(Sealed)={len(test_imgs)}",
        flush=True,
    )

    g = torch.Generator()
    g.manual_seed(SEED)

    batch_size = 32
    train_loader_dn = DataLoader(
        Galaxy10DenseNetDataset(train_imgs, train_lbls, is_train=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_pin_memory,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader_dn = DataLoader(
        Galaxy10DenseNetDataset(val_imgs, val_lbls, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_pin_memory,
    )
    test_loader_dn = DataLoader(
        Galaxy10DenseNetDataset(test_imgs, test_lbls, is_train=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_pin_memory,
    )

    # 3. Class weights & DenseNet-121 setup
    class_counts = np.bincount(train_lbls)
    total_train_samples = len(train_lbls)
    class_weights = total_train_samples / (10.0 * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

    print("\nComputed Training Class Weights:", flush=True)
    for i, w in enumerate(class_weights):
        print(f"  Class {i}: count={class_counts[i]}, weight={w:.4f}", flush=True)

    model_dn = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    num_ftrs = model_dn.classifier.in_features
    model_dn.classifier = nn.Linear(num_ftrs, 10)
    model_dn = model_dn.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model_dn.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    # 4. Training loop
    epochs = 30
    best_val_acc = 0.0
    model_save_path = os.path.join(OUTPUT_DIR, "densenet121_best_val.pth")

    train_loss_list, train_acc_list = [], []
    val_loss_list, val_acc_list = [], []

    print("\nStart training DenseNet-121 Baseline (Weighted Cross Entropy)...", flush=True)
    start_time = time.time()

    for epoch in range(epochs):
        model_dn.train()
        running_loss, correct_train, total_train = 0.0, 0, 0

        for inputs, batch_labels in train_loader_dn:
            inputs, batch_labels = inputs.to(device), batch_labels.to(device)
            optimizer.zero_grad()
            outputs = model_dn(inputs)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += batch_labels.size(0)
            correct_train += (predicted == batch_labels).sum().item()

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100

        model_dn.eval()
        val_loss, correct_val, total_val = 0.0, 0, 0

        with torch.no_grad():
            for inputs, batch_labels in val_loader_dn:
                inputs, batch_labels = inputs.to(device), batch_labels.to(device)
                outputs = model_dn(inputs)
                loss = criterion(outputs, batch_labels)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += batch_labels.size(0)
                correct_val += (predicted == batch_labels).sum().item()

        epoch_val_loss = val_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100

        train_loss_list.append(epoch_train_loss)
        train_acc_list.append(epoch_train_acc)
        val_loss_list.append(epoch_val_loss)
        val_acc_list.append(epoch_val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} (LR={current_lr:.6f}) | "
            f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%",
            flush=True,
        )

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model_dn.state_dict(), model_save_path)

    total_time = time.time() - start_time
    print(
        f"\nTraining Completed in {total_time / 60:.2f} minutes! "
        f"Best Val Acc: {best_val_acc:.2f}% (Saved to {model_save_path})",
        flush=True,
    )

    # 5. Learning curves
    plot_learning_curves(train_loss_list, val_loss_list, train_acc_list, val_acc_list, epochs)

    # 6. Validation set evaluation
    print(
        "\nLoading best model weights for Validation Set Confusion Matrix and Classification Report...",
        flush=True,
    )
    model_dn.load_state_dict(torch.load(model_save_path, map_location=device, weights_only=True))
    model_dn.eval()

    class_names = [
        "0: Disturbed",
        "1: Merging",
        "2: Round Smooth",
        "3: In-between Smooth",
        "4: Cigar Smooth",
        "5: Barred Spiral",
        "6: Tight Spiral",
        "7: Loose Spiral",
        "8: Edge-on no Bulge",
        "9: Edge-on w/ Bulge",
    ]

    val_preds, val_true = [], []
    with torch.no_grad():
        for inputs, batch_labels in val_loader_dn:
            inputs = inputs.to(device)
            outputs = model_dn(inputs)
            _, predicted = torch.max(outputs, 1)
            val_preds.extend(predicted.cpu().numpy())
            val_true.extend(batch_labels.numpy())

    plot_confusion_matrix(
        val_true,
        val_preds,
        class_names,
        "DenseNet-121 Baseline Validation Confusion Matrix (Counts)",
        os.path.join(OUTPUT_DIR, "densenet121_baseline_confusion_matrix.png"),
    )

    print("\nValidation Classification Report:", flush=True)
    print(classification_report(val_true, val_preds, target_names=class_names, digits=4), flush=True)

    # 7. Sealed test set evaluation
    print(
        "\nEvaluating best model weights on SEALED TEST SET...",
        flush=True,
    )
    test_preds, test_true = [], []
    with torch.no_grad():
        for inputs, batch_labels in test_loader_dn:
            inputs = inputs.to(device)
            outputs = model_dn(inputs)
            _, predicted = torch.max(outputs, 1)
            test_preds.extend(predicted.cpu().numpy())
            test_true.extend(batch_labels.numpy())

    plot_confusion_matrix(
        test_true,
        test_preds,
        class_names,
        "DenseNet-121 Baseline Test Set Confusion Matrix (Counts)",
        os.path.join(OUTPUT_DIR, "densenet121_test_confusion_matrix.png"),
    )

    print("\n==========================================", flush=True)
    print("Final Test Set Classification Report:", flush=True)
    print(classification_report(test_true, test_preds, target_names=class_names, digits=4), flush=True)
    print("==========================================", flush=True)


if __name__ == "__main__":
    main()