## Group 4 - Galaxy10 DECaLS Galaxy Morphology Classification: Baseline CNN, DenseNet-121, and Extension of DenseNet-121

Course: (Artificial Intelligence (AI) for Physical Sciences)  
羅岳德 (114022534), 陳郁朋 (115593239)
## 1. Project Overview
This project conducts a galaxy morphology classification study on the 10 galaxy morphology classes and 17736 galaxy images of the Galaxy10 DECaLS dataset.
We use a Baseline three-layer CNN and a standard DenseNet121 model for galaxy morphology classification, and we also propose an extension model derived from the DenseNet121 architecture for galaxy morphology classification.
In our extended model architecture, we also extract the feature map from the second-to-last dense_block to perform global pooling together, then concatenate it along the channel dimension with the feature map output by the last dense_block (2048,1,1), and feed it into a fully connected layer to ensure that richer features can be captured.
Our primary evaluation metric is test accuracy.



## 2. Project File Structure

```text
├── baseline_cnn.py                      # Includes exploratory data analysis (EDA) and a single-seed 3-layer CNN
├── densenet121.py                       # Single-seed DenseNet-121 (with morphological preprocessing and class weights)
├── densenet121_extension.py             # Single-seed densenet121_extension
├── multi_seed_cnn_and_densenet121.py    # Multi-seed benchmark: compares Baseline CNN and DenseNet-121
├── multi_seed_densenet121_extension.py  # Multi-seed benchmark: densenet121_extension
├── requirements.txt                     # Python package dependencies
└── .gitignore                           # Excludes ./data/, ./outputs/, *.h5, and *.pth files
```

## 3. Environment Setup & Reproducibility
Prerequisites
Python 3.10+
CUDA-capable GPU recommended (automatically falls back to CPU if unavailable)
# Installation
pip install -r requirements.txt

Dataset (Automatic Download)
All scripts load Galaxy10_DECals.h5 directly via h5py (no TensorFlow or astroNN runtime dependency required).
If the file is not found in ./data/ or ~/.astroNN/datasets/, the script automatically downloads it from the official Zenodo record (https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5).


## 4. How to Run (Top-to-Bottom Reproducible)

All scripts fix random seeds (`random`, `numpy`, `torch`, `cudnn`, and `DataLoader` workers) and save generated figures, model checkpoints (`.pth`), and logs into `./outputs/`.

Step 1: Baseline Simple CNN & EDA
Generates class distribution and representative sample plots, trains the Baseline CNN (10 epochs), and evaluates on the test set:
# Baseline CNN
```bash
python baseline_cnn.py
```

Step 2: DenseNet-121 Baseline (Single Seed)
Applies 3x3 OpenCV morphological opening, training-time augmentations, class-weighted CrossEntropyLoss, and StepLR (30 epochs):
# DenseNet-121
```bash
python densenet121.py
```

Step 3: DenseNet-121 Extension Model (Single Seed)
Runs our extension architecture combining the second-to-last and last dense blocks (denseblock3 + denseblock4), and saves learning curves and the test confusion matrix:

# DenseNet-121 Extension Model
```bash
python densenet121_extension.py --seed 42 --epochs 30 --batch_size 32
```

Step 4: Multi-Seed Benchmarks (Mean ± Std)
To reproduce the multi-seed benchmark table across seeds 42, 123, and 999:
# Baseline CNN and DenseNet-121
```bash
python multi_seed_cnn_and_densenet121.py --seeds 42 123 999
```

# DenseNet-121 Extension Model
```bash
python multi_seed_densenet121_extension.py --seeds 42 123 999
```




## 5. Summary of Results
| Model | Val Accuracy (Mean ± Std) | Test Accuracy (Mean ± Std) | Notes |
| :--- | :--- | :--- | :--- |
| Baseline Simple CNN | `[53.61% ± 1.11%]` | `[53.59% ± 0.88%]` | 10 epochs, raw images |
| DenseNet-121 (Baseline) | `[86.40% ± 0.06%]` | `[85.52% ± 0.52%]` | 30 epochs, morphology + class weights |
| DenseNet-121 Multi-Scale (Ours) | `[86.83% ± 0.69%]` | `[86.45% ± 0.21%]` | concatenating the second-to-last block and the last block `2048-dim` |


## 6. AI Tool Usage Disclosure
In accordance with course guidelines on transparent AI-assisted research:
Tools Used: Gemini Notebook (AI assistant) was used during code refactoring and documentation preparation.
Scope of Assistance:
Refactoring standalone server scripts into portable, GitHub-ready Python modules with relative paths (./data/, ./outputs/), cross-platform DataLoader worker settings, and comprehensive random seed locking.
Debugging file encoding issues and missing CLI defaults.
Drafting this README.md structure and requirements.txt.
Verification: All model architectures, preprocessing logic, experimental hyperparameters, and final numerical results were designed, executed, and verified directly by the team on our training server. 

