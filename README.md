##Group 4 - Galaxy10 DECaLS 星系型態分類：基準 CNN 與 DenseNet-121 與DenseNet-121的延伸模型

課程：物理人工智慧（Artificial Intelligence (AI) for Physical Sciences）  
羅岳德 (114022534), 陳郁朋 (115593239)

## 1. 專案簡介
本專案針對 Galaxy10 DECaLS 資料集的10種星系型態類別、17736萬張星系影像，進行星系型態分類研究。
我們使用Baseline 三層CNN與標準DenseNet121模型進行星系型態分類，且我們還有提出從DenseNet121架構延伸出的模型進行星系型態分類。
我們所延伸的模型架構是把倒數第二個dense_block的特徵圖也取出來一起做全域池化，再跟最後一個dense_block輸出的特徵圖在通道維度上做串接(2048,1,1)，再送入全連接層，以確保能捕捉到更豐富的特徵。
我們的主要評估指標是測試準確率。



## 2. 專案檔案結構

```text
├── baseline_cnn.py                      # 包含探索性資料分析（EDA）與單一隨機種子的三層cnn
├── densenet121.py                       # 單一隨機種子的 DenseNet-121 (含型態前處理與類別權重）
├── densenet121_extension.py             # 單一隨機種子的 densenet121_extension
├── multi_seed_cnn_and_densenet121.py    # 多隨機種子測試：比較 Baseline CNN 與 DenseNet-121
├── multi_seed_densenet121_extension.py  # 多隨機種子測試 : densenet121_extension
├── requirements.txt                     # Python 套件相依清單
└── .gitignore                           # 排除 ./data/、./outputs/、*.h5 與 *.pth 等檔案
```


## 3.Environment Setup & Reproducibility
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
python baseline_cnn.py

Step 2: DenseNet-121 Baseline (Single Seed)
Applies 3x3 OpenCV morphological opening, training-time augmentations, class-weighted CrossEntropyLoss, and StepLR (30 epochs):
# DenseNet-121
python densenet121.py

Step 3: DenseNet-121 Extension Model (Single Seed)
Runs our extension architecture combining the second-to-last and last dense blocks (denseblock3 + denseblock4), and saves learning curves and the test confusion matrix:

# DenseNet-121 Extension Model
python densenet121_extension.py --seed 42 --epochs 30 --batch_size 32

Step 4: Multi-Seed Benchmarks (Mean ± Std)
To reproduce the multi-seed benchmark table across seeds 42, 123, and 999:
# Baseline CNN and DenseNet-121
python multi_seed_cnn_and_densenet121.py --seeds 42 123 999

# DenseNet-121 Extension Model
python multi_seed_densenet121_extension.py --seeds 42 123 999




## 5. Summary of Results
| Model | Val Accuracy (Mean ± Std) | Test Accuracy (Mean ± Std) | Notes |
| :--- | :--- | :--- | :--- |
| Baseline Simple CNN | `[53.61% ± 1.11%]` | `[53.59% ± 0.88%]` | 10 epochs, raw images |
| DenseNet-121 (Baseline) | `[86.40% ± 0.06%]` | `[85.52% ± 0.52%]` | 30 epochs, morphology + class weights |
| DenseNet-121 Multi-Scale (Ours) | `[86.83% ± 0.69%]` | `[86.45% ± 0.21%]` | Block 3 + Block 4 `2048-dim` |


## 6. AI Tool Usage Disclosure
In accordance with course guidelines on transparent AI-assisted research:
Tools Used: Gemini Notebook (AI assistant) was used during code refactoring and documentation preparation.
Scope of Assistance:
Refactoring standalone server scripts into portable, GitHub-ready Python modules with relative paths (./data/, ./outputs/), cross-platform DataLoader worker settings, and comprehensive random seed locking.
Debugging file encoding issues and missing CLI defaults.
Drafting this README.md structure and requirements.txt.
Verification: All model architectures, preprocessing logic, experimental hyperparameters, and final numerical results were designed, executed, and verified directly by the team on our training server. 

