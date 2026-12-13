# Deep Code-by-Code & Results Guide: Trilingual Car Review Sentiment Analysis

> **Scope:** Complete cell-by-cell and line-by-line technical walkthrough of [`newest_carsentimental_taglish.ipynb`](newest_carsentimental_taglish.ipynb) (**Cells 0–37**), plus companion production modules ([`eval_utils.py`](eval_utils.py), [`trilingual_ensemble_package.py`](trilingual_ensemble_package.py), [`car_sentiment_tkinter_app.py`](car_sentiment_tkinter_app.py)). Every design choice is explained from first principles, and every result is tied back to the exact metrics recorded in [`runs/newest_carsentimental_taglish_results.json`](runs/newest_carsentimental_taglish_results.json), [`runs/transformer_learning_histories.json`](runs/transformer_learning_histories.json), and [`runs/xlnet_training_summary.json`](runs/xlnet_training_summary.json).

---

## 0. Big-Picture Architecture & End-to-End Pipeline

Before diving into individual lines of code, here is how data, models, evaluation benchmarks, and packaging connect across all 38 cells:

```mermaid
flowchart TD
    D1["car_reviews_10000_balanced_trilingual.csv<br/>10,000 rows (1/3 EN, 1/3 TL, 1/3 Taglish)"] --> S1["Phase 1.3: Source-Disjoint Split<br/>Train 7,000 | Val 1,500 (v3) | Test 1,500 (v3)"]
    D2["gold_set_180_trilingual.csv<br/>180 zero-template real-world reviews"] --> E1["Phase 4 & 4B: Multi-Benchmark Evaluation"]
    S1 --> F1["Phase 1.4: Train-Only Vocab (3,549)<br/>+ 5-Fold OOF Lexicon (2,481) + 103 Key Phrases"]
    F1 --> M0["Phase 3 Step 2A–2C<br/>Models 0–9 (Rule-Guided Scratch DL, 3 Seeds)"]
    S1 --> M10["Phase 3 Step 3<br/>Model 10: XLM-R Transfer (2-Stage Warmup+Cosine)"]
    S1 --> M11["Phase 3 Step 3B<br/>Model 11: XLNet-Base (English Baseline)<br/>Model 12: XLNet-Tagalog (scaredmeow)"]
    D1 --> HOS["Phase 3 Step 4: Held-Out Negation Split<br/>Train Direct (6,077) -> Test Unseen Negation (2,850)"]
    M0 --> E1
    M10 --> E1
    M11 --> E1
    HOS --> E1
    E1 --> P5A["Phase 5A: Offline Package<br/>packaged_newest_trilingual/ (13 Models + 4 Ensembles)"]
    P5A --> GUI["Phase 5B & 5C: Live Inference & Tkinter Desktop GUI"]
```

### Why There Are Three Completely Different Benchmarks
A central theme of this project is **scientific honesty** — refusing to trust a single high accuracy number:
1. **Unseen-v3 Test (`n = 1,500`):** Tests generalization to an unseen data generation batch (`generated_v3`, only `1.45%` masked sentence overlap with `train_df`). Good for checking basic learning and calibration.
2. **Zero-Template Gold-180 (`n = 180`, 60 EN / 60 TL / 60 Taglish):** Hand-crafted, completely outside the dataset's phrasing distribution (`0.00%` sentence overlap), packed with subtle negation (`"Not a single squeak..."`, `"Hindi ako binigo..."`) and concessive turns (`"Pogi nga..., pero puro sira..."`). **This is where weak models collapse and strong semantic architectures separate.**
3. **Held-Out Negation Split (`n = 2,850`):** Models are trained *only* on direct reviews (`direct_* + original_*`, zero negation examples) and then tested on 2,850 unseen negation reviews. Tests whether a model genuinely understands negation syntax from pretraining vs. memorizing surface sentiment words.

---

## Phase 1 — Environment, EDA, Leak-Free Splitting & Rule-Guided Features (Cells 0–8)

### Cell 0 & Cell 1 (Markdown) — Project Framing & Reproducible Setup
- **What they do:** Document the course syllabus mapping (Weeks 2–8), dataset composition (3,334 EN / 3,334 TL / 3,332 Taglish, strict 50/50 sentiment balance), and reproducible setup via `conda` (`tf_gpu`), `venv`, [`requirements_dl_course.txt`](requirements_dl_course.txt), and [`Dockerfile`](Dockerfile).
- **Why it matters:** Pinning dependencies (`torch>=2.4.0`, `transformers>=4.45.0`, `sentencepiece>=0.2.0`) and documenting the exact kernel (`tf_gpu`) ensures that anyone (including offline inference in Tkinter) reproduces identical preprocessing and tensor behavior.

---

### Cell 2 (Code) — Phase 1.1: Imports, Determinism & Hardware/GPU Audit

#### Code (Cell 2)
```python
# ==============================================================================
# PHASE 1.1 (WEEKS 2 & 3): Environment Imports, Reproducibility & GPU Audit
# ==============================================================================
import copy
import json
import math
import os
import random
import re
import time
import warnings
from collections import Counter
from pathlib import Path

# [SYLLABUS - Week 2: Core Scientific Computing & Visualization Imports]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# [SYLLABUS - Week 3: Deep Learning Framework (PyTorch) & Statistical Eval Utilities]
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import eval_utils

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})

SEED = 42
SEED_LIST = [42, 123, 2026]  # 3 independent seeds for honest mean +/- std reporting

# PURPOSE: Lock Python, NumPy, PyTorch CPU, and CUDA random seeds so every training run is reproducible.
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# [SYLLABUS - Week 3: Verify GPU Acceleration — CUDA, cuDNN & Tensor Cores]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cuda_avail = torch.cuda.is_available()
cudnn_avail = torch.backends.cudnn.is_available()
cudnn_ver = torch.backends.cudnn.version() if cudnn_avail else None

print("=== Hardware & GPU Acceleration Audit ===")
print(f"PyTorch Version    : {torch.__version__}")
print(f"CUDA Available     : {cuda_avail} (CUDA runtime: {torch.version.cuda})")
print(f"cuDNN Available    : {cudnn_avail} (cuDNN version: {cudnn_ver})")

if cuda_avail:
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    has_tensor_cores = cc_major >= 7
    # [SYLLABUS - Week 3: Enable Tensor Core Accelerated Matrix Math (TF32 / BF16)]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU Device         : {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print(f"Compute Capability : sm_{cc_major}{cc_minor} | Tensor Cores: {has_tensor_cores} | AMP Dtype: {AMP_DTYPE}")

    a_cpu, b_cpu = torch.randn(1024, 1024), torch.randn(1024, 1024)
    t0 = time.perf_counter()
    _ = a_cpu @ b_cpu
    cpu_ms = (time.perf_counter() - t0) * 1000.0

    a_gpu, b_gpu = a_cpu.to(DEVICE, dtype=AMP_DTYPE), b_cpu.to(DEVICE, dtype=AMP_DTYPE)
    torch.cuda.synchronize()
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t1) * 1000.0
    print(f"1024x1024 MatMul   : CPU = {cpu_ms:.2f} ms | GPU Tensor Core = {gpu_ms:.2f} ms ({cpu_ms / max(gpu_ms, 1e-6):.1f}x speedup)")
else:
    AMP_DTYPE = torch.float32

CKPT_DIR = Path("checkpoints_dl_course")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = Path("learning_curves")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
```

#### Line-by-Line Walkthrough
- **Lines 4–32 (Imports):**
  - Standard library (`copy`, `json`, `math`, `os`, `random`, `re`, `time`, `warnings`, `Counter`, `Path`) handles deep-copying best checkpoints (`copy.deepcopy(model.state_dict())`), regex NLP cleaning, and cross-platform file paths.
  - Scientific stack (`matplotlib`, `numpy`, `pandas`, `seaborn`, `scipy.optimize.minimize`, `sklearn`) handles EDA, BFGS ensemble weight optimization, Gradient Boosting stacking, and metrics.
  - PyTorch (`torch`, `nn`, `F`, `DataLoader`, `Dataset`), HuggingFace (`AutoModelForSequenceClassification`, `AutoTokenizer`), and custom [`eval_utils.py`](eval_utils.py) power model training and statistical testing.
- **Lines 34–35 (Plot hygiene):** Silences harmless deprecation warnings and sets `figure.dpi=110` with subtle gridlines (`alpha=0.25`) globally for all Matplotlib figures.
- **Lines 37–47 (`SEED`, `SEED_LIST`, `set_seed`):**
  - `SEED = 42` is the primary seed; `SEED_LIST = [42, 123, 2026]` trains every scratch model across 3 independent random initializations so we can report **mean ± std** rather than cherry-picking one lucky run.
  - `set_seed()` locks Python's `random`, NumPy's `np.random`, PyTorch CPU (`torch.manual_seed`), and all CUDA GPUs (`torch.cuda.manual_seed_all`).
- **Lines 50–88 (CUDA / cuDNN / Tensor Core Audit & Benchmark):**
  - `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")` automatically targets the GPU.
  - `allow_tf32 = True` enables TensorFloat-32 on Ampere/Ada/Blackwell Tensor Cores (19-bit mantissa precision at FP16-class speed).
  - `cudnn.benchmark = True` lets cuDNN auto-tune the fastest convolution/RNN kernel for our batch shapes.
  - `AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16`: **Why `bfloat16` over `float16`?** `bfloat16` keeps the *same 8-bit exponent range as FP32* (`±3.4e38`), so mixed-precision Transformer training never overflows or needs a `GradScaler`!
  - **Lines 73–86 (Live MatMul Speedup Proof):** Multiplies two `1024×1024` matrices on CPU vs. GPU. Note `torch.cuda.synchronize()` before and after timing — because CUDA launches kernels asynchronously, omitting `synchronize()` would measure Python dispatch time instead of actual GPU execution time! The first GPU matmul (Line 80) is a warm-up so cuBLAS initialization cost isn't counted.
- **Lines 90–95 (Output directories):** Creates `checkpoints_dl_course/`, `runs/`, and `learning_curves/` idempotently (`exist_ok=True`).

#### What the Actual Results Say
```text
PyTorch Version    : 2.12.0.dev20260408+cu128 (CUDA 12.8, cuDNN 92000)
GPU Device         : NVIDIA GeForce RTX 5060 Laptop GPU (7.58 GB VRAM), sm_120 (Blackwell)
AMP Dtype          : torch.bfloat16
1024x1024 MatMul   : CPU = 10.64 ms | GPU Tensor Core = 0.15 ms (72.9x speedup)
```
- **Takeaway:** You have `7.58 GB` VRAM with native `bfloat16` Tensor Cores giving a **72.9× speedup** — plenty to train all 10 scratch models, XLM-R (`278M` params), and both XLNet models (`117M` params each), and even hold all 13 models simultaneously in VRAM during offline inference (~2.1 GB total).

---

### Cell 3 & Cell 4 (Code) — Phase 1.2: Dataset Loading, Cleaning & EDA

#### Code (Cell 4)
```python
# CELL PURPOSE: Load the 10k trilingual & Gold-180 CSVs, remove missing/duplicate rows, inspect language/class balance, justify MAX_LEN=80, and save the 3-panel EDA plot.
# ==============================================================================
# PHASE 1.2 (WEEK 2): Dataset Loading, Cleaning & Exploratory Data Analysis
# ==============================================================================
DATASET_PATH = "car_reviews_10000_balanced_trilingual.csv"
GOLD_PATH = "gold_set_180_trilingual.csv"

# [SYLLABUS - Week 2: Load Dataset with Pandas (read_csv, head, info)]
df_raw = pd.read_csv(DATASET_PATH)
gold_df = pd.read_csv(GOLD_PATH)
print(f"Loaded `{DATASET_PATH}` | Raw shape: {df_raw.shape}")
print(f"Loaded `{GOLD_PATH}`    | Gold shape: {gold_df.shape} (Zero-Template Real-World Evaluation Set)")
print("\n--- DataFrame info() ---")
df_raw.info()
print("\n--- First 5 Rows (head) ---")
display(df_raw.head(5))

# [SYLLABUS - Week 2: Clean Missing and Duplicate Rows (dropna, drop_duplicates)]
df = df_raw.dropna(subset=["review_text", "label", "sentiment"]).copy()
df["review_text"] = df["review_text"].astype(str).str.strip()
df = df[df["review_text"].str.len() > 0].drop_duplicates(subset=["review_text"]).reset_index(drop=True)
df["label"] = df["label"].astype(int)
df["word_count"] = df["review_text"].str.split().str.len()

gold_df["review_text"] = gold_df["review_text"].astype(str).str.strip()
gold_df["label"] = gold_df["label"].astype(int)
gold_df["word_count"] = gold_df["review_text"].str.split().str.len()

print(f"\nAfter cleaning (dropna + drop_duplicates): {len(df):,} unique rows | Missing values: {int(df.isna().sum().sum())}")
print("\n--- Main 10k: Language x Sentiment Cross-Tab ---")
display(pd.crosstab(df["language"], df["sentiment"], margins=True))
print("\n--- Gold-180 Zero-Template Set: Language x Sentiment Cross-Tab ---")
display(pd.crosstab(gold_df["language"], gold_df["sentiment"], margins=True))

p95 = int(np.percentile(df["word_count"], 95))
p99 = int(np.percentile(df["word_count"], 99))
max_wc = int(df["word_count"].max())
MAX_LEN = 80
print(f"Word count stats -> min={df['word_count'].min()}, median={int(df['word_count'].median())}, "
      f"p95={p95}, p99={p99}, max={max_wc} | Chosen MAX_LEN={MAX_LEN}")

# [SYLLABUS - Week 2: Matplotlib EDA Plots — Class Balance, Text-Length Histogram & Heatmap]
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.0))

ct_plot = pd.crosstab(df["language"], df["sentiment"])[["Negative", "Positive"]]
ct_plot.plot(kind="bar", ax=axes[0], color=["#dc2626", "#16a34a"], edgecolor="#1e293b", width=0.68)
axes[0].set_title("Class Balance Across Languages\n(Even 1/3 EN, 1/3 TL, 1/3 Taglish)", fontweight="bold")
axes[0].set_xlabel("Language Partition")
axes[0].set_ylabel("Number of Reviews")
axes[0].tick_params(axis="x", rotation=0)
for container in axes[0].containers:
    axes[0].bar_label(container, fontsize=8.5, padding=2)

axes[1].hist(df["word_count"], bins=30, color="#2563eb", alpha=0.82, edgecolor="#0f172a")
axes[1].axvline(p99, color="#f59e0b", linestyle="--", linewidth=2.0, label=f"99th pct ({p99} words)")
axes[1].axvline(MAX_LEN, color="#dc2626", linestyle="-", linewidth=2.2, label=f"Chosen MAX_LEN={MAX_LEN}")
axes[1].set_title("Review Text-Length Histogram\n(Justifying Max Sequence Length)", fontweight="bold")
axes[1].set_xlabel("Word Count per Review")
axes[1].set_ylabel("Frequency")
axes[1].legend(loc="upper right")

heat_df = pd.crosstab(df["review_style"], df["language"])
sns.heatmap(heat_df, annot=True, fmt="d", cmap="YlGnBu", cbar=True, ax=axes[2], linewidths=0.5)
axes[2].set_title("Review Style x Language Heatmap\n(Stratified Coverage Audit)", fontweight="bold")
axes[2].set_xlabel("Language")
axes[2].set_ylabel("Review Style")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_eda_overview.png", dpi=120, bbox_inches="tight")
plt.show()

print("\n--- Summary Table: Mean Word Count by Language x Sentiment ---")
display(df.pivot_table(index="language", columns="sentiment", values="word_count", aggfunc=["count", "mean"]).round(2))
```

#### Visual Output
![Phase 1.2 EDA Overview](learning_curves/01_eda_overview.png)

#### Line-by-Line Walkthrough
- **Lines 4–15:** Loads `car_reviews_10000_balanced_trilingual.csv` (`10,000 × 11`) and `gold_set_180_trilingual.csv` (`180 × 5`), inspecting column dtypes and sample rows via `info()` and `head(5)`.
- **Lines 18–26 (Cleaning):**
  - `dropna(subset=["review_text", "label", "sentiment"])`: Drops any incomplete rows before touching text.
  - `.astype(str).str.strip()` removes stray leading/trailing whitespace.
  - `df[df["review_text"].str.len() > 0].drop_duplicates(subset=["review_text"]).reset_index(drop=True)`: Removes empty reviews and exact duplicate strings (preventing train/test duplicate leakage) and resets indices cleanly so `.loc`/`.at` indexing matches positional indices.
  - Computes `word_count = review_text.str.split().str.len()` to empirically choose the sequence length cap.
- **Lines 34–39 (`MAX_LEN = 80` justification):** Computes `p95`, `p99`, and `max` word counts. Choosing `MAX_LEN = 80` covers **>99% of all reviews completely** without wasting padding memory.
- **Lines 42–72 (3-Panel EDA Plot + Pivot Table):**
  - Panel 0 (`ct_plot`): Grouped bar chart verifying class balance per language.
  - Panel 1 (`hist`): Word-count histogram with vertical lines at `p99=66` and `MAX_LEN=80`.
  - Panel 2 (`sns.heatmap`): `review_style × language` matrix confirming every review style (`direct`, `negation`, `original`) is evenly represented across English, Tagalog, and Taglish. Saves to [`learning_curves/01_eda_overview.png`](learning_curves/01_eda_overview.png).

#### What the Actual Results Say
- **Zero data defects:** `10,000` unique rows, `0` missing values, exact 50/50 split (`5,000 Negative / 5,000 Positive`) and near-exact 1/3 language balance (`3,334 EN`, `3,334 TL`, `3,332 Taglish`).
- **Gold-180 balance:** Exact `30 Negative / 30 Positive` inside every single language (`60 EN`, `60 TL`, `60 Taglish`).
- **Length distribution:** `min=10`, `median=42`, `p95=60`, `p99=66`, `max=84`. Notice **Taglish reviews are longest on average** (`48.84` neg / `47.71` pos words) vs. Tagalog (`43.0`) vs. English (`37.3`), because code-switched Filipino expressions use multi-word markers (`"para sa buong pamilya"`, `"hindi worth it"`). `MAX_LEN = 80` captures 99%+ of every review with almost zero truncation.

---

### Cell 5 & Cell 6 (Code) — Phase 1.3: Split First (Source-Disjoint 70/15/15), NLP Cleaning, Train-Only Vocabulary & Augmentation

#### Code (Cell 6)
```python
# ==============================================================================
# PHASE 1.3 (WEEKS 7 & 8): Split FIRST -> Bilingual-Safe NLP Pipeline & Aug
# ==============================================================================
# [SYLLABUS - Week 7: Split FIRST (Source-Disjoint 70% Train / 15% Val / 15% Test — 1.11% Overlap)]
train_df = df[df["source"] != "generated_v3"].reset_index(drop=True)
v3_df = df[df["source"] == "generated_v3"].reset_index(drop=True)
v3_strat = v3_df["language"].astype(str) + "_" + v3_df["label"].astype(str) + "_" + v3_df["review_style"].astype(str)
val_df, test_df = train_test_split(v3_df, test_size=0.50, random_state=SEED, stratify=v3_strat)

val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

assert len(train_df) == 7000 and len(val_df) == 1500 and len(test_df) == 1500
assert len(set(train_df["review_text"]) & set(val_df["review_text"])) == 0, "Train/Val leakage!"
assert len(set(train_df["review_text"]) & set(test_df["review_text"])) == 0, "Train/Test leakage!"
assert len(set(val_df["review_text"]) & set(test_df["review_text"])) == 0, "Val/Test leakage!"
assert len(set(train_df["review_text"]) & set(gold_df["review_text"])) == 0, "Train/Gold leakage!"

print(f"Source-Disjoint Leak-Free Split Verified -> Train: {len(train_df):,} | Val (unseen v3): {len(val_df):,} | Test (unseen v3): {len(test_df):,} | Gold-180: {len(gold_df)}")
for name, part in [("Train   ", train_df), ("Val     ", val_df), ("Test    ", test_df), ("Gold-180", gold_df)]:
    print(f"  {name}: Pos={part['label'].mean()*100:.2f}% | Languages={part['language'].value_counts().to_dict()}")

# [SYLLABUS - Week 8: Online Text Cleaning]
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
ELONG_RE = re.compile(r"(.)\1{2,}")

# PURPOSE: Strip URLs, HTML tags, and noisy symbols while preserving contractions (e.g., isn't) and hyphens, then lowercase.
def clean_online_text(text: str) -> str:
    t = str(text).strip()
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " - ").replace("\u2013", " - ")
    t = re.sub(r"[^a-zA-Z0-9'\-\s]", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip().lower()

# [SYLLABUS - Week 8: Bilingual-Safe Spell Correction / Normalization]
CURATED_TYPO_MAP = {
    "reccomend": "recommend", "recomend": "recommend", "rekomend": "recommend",
    "comfartable": "comfortable", "komportablee": "komportable", "reliabel": "reliable",
    "dissapointed": "disappointed", "disapointed": "disappointed", "disapointing": "disappointing",
    "maintenence": "maintenance", "milage": "mileage", "steerng": "steering",
    "suspention": "suspension", "exellent": "excellent", "terible": "terrible",
    "hnd": "hindi", "hndi": "hindi", "dko": "hindi ko", "wla": "wala", "wlang": "walang",
    "sbrang": "sobrang", "sulittt": "sulit", "panget": "pangit",
}

# PURPOSE: Collapse elongated spellings (e.g., 'sobranggg' -> 'sobrang') and map common English/Tagalog SMS typos safely.
def spell_normalize_token(tok: str) -> str:
    norm = ELONG_RE.sub(r"\1", tok)
    return CURATED_TYPO_MAP.get(norm, norm)

# [SYLLABUS - Week 8: Optional Lightweight Bilingual Stemming/Lemmatization]
USE_STEMMING = False

# PURPOSE: Strip common English word endings (demo only; disabled by default so Tagalog words like 'galing' are not mangled).
def light_stem(tok: str) -> str:
    if len(tok) <= 4:
        return tok
    for suf in ("ingly", "edly", "ness", "ment", "able", "ible", "ing", "ied", "ies", "ed", "ly"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return (tok[:-3] + "y") if suf in ("ied", "ies") else tok[:-len(suf)]
    return tok

# [SYLLABUS - Week 8: Tokenization Pipeline]
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# PURPOSE: Run full cleaning, typo normalization, and contraction-preserving regex tokenization on one review.
def preprocess_and_tokenize(text: str, use_stemming: bool = USE_STEMMING) -> list[str]:
    cleaned = clean_online_text(text)
    toks = [spell_normalize_token(t) for t in TOKEN_RE.findall(cleaned)]
    return [light_stem(t) for t in toks] if use_stemming else toks

demo_text = "Sobranggg sulit!! Isn't it reccomended for daily driving? Hndi ka magsisisi https://example.com"
print("\nPreprocessing Demo:")
print("  Raw        :", demo_text)
print("  Tokenized  :", preprocess_and_tokenize(demo_text, use_stemming=False))
print("  + Stemming :", preprocess_and_tokenize(demo_text, use_stemming=True))

# [SYLLABUS - Week 8: Fit Vocabulary Strictly on Training Set Only (Zero Leakage)]
PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
PAD_IDX, UNK_IDX = 0, 1

# PURPOSE: Word-to-index dictionary fitted strictly on training reviews (zero val/test leakage) with <PAD>=0 and <UNK>=1.
class TrainOnlyVocabulary:
    # PURPOSE: Initialize vocabulary thresholds (min_freq, max_size) and reserve special <PAD> and <UNK> token IDs.
    def __init__(self, min_freq: int = 2, max_size: int = 12000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.itos = [PAD_TOKEN, UNK_TOKEN]
        self.stoi = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}

    # PURPOSE: Count token frequencies on training texts only and assign integer IDs to words meeting min_freq.
    def fit(self, texts: list[str]) -> "TrainOnlyVocabulary":
        counts = Counter()
        for t in texts:
            counts.update(preprocess_and_tokenize(t))
        for word, freq in counts.most_common(self.max_size):
            if freq >= self.min_freq and word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)
        return self

    # PURPOSE: Convert a list of word tokens into fixed-cap integer IDs (mapping unseen words to <UNK>).
    def encode_tokens(self, tokens: list[str], max_len: int = MAX_LEN) -> list[int]:
        return [self.stoi.get(t, UNK_IDX) for t in tokens[:max_len]]

    # PURPOSE: Return the total number of tokens in the fitted vocabulary (used to size nn.Embedding).
    def __len__(self) -> int:
        return len(self.itos)

vocab = TrainOnlyVocabulary(min_freq=2, max_size=12000).fit(train_df["review_text"].tolist())
print(f"\nTrain-Only Vocabulary Size (min_freq=2): {len(vocab):,} tokens")

# [SYLLABUS - Week 7: Train-Only Text Data Augmentation (Negation & Polarity Safe)]
PROTECTED_AUG_TOKENS = {
    "not", "no", "never", "neither", "nothing", "nowhere", "cannot", "hardly", "without", "zero",
    "isn't", "aren't", "don't", "didn't", "won't", "haven't", "hasn't", "doesn't", "wouldn't", "couldn't",
    "hindi", "di", "'di", "wala", "walang", "huwag", "wag", "ni",
    "but", "yet", "however", "although", "though", "despite", "pero", "kaso", "ngunit", "subalit", "kahit",
}

# PURPOSE: Apply mild token dropout and adjacent word swaps during training while protecting negation and contrast words.
def augment_tokens_train_only(tokens: list[str], rng: random.Random, drop_p: float = 0.08, swap_p: float = 0.15) -> list[str]:
    '''Apply mild, negation-safe token dropout and adjacent swap on training reviews ONLY.'''
    if len(tokens) < 6:
        return tokens
    kept = [t for t in tokens if (t in PROTECTED_AUG_TOKENS or rng.random() > drop_p)]
    if len(kept) < 4:
        kept = list(tokens)
    if len(kept) >= 6 and rng.random() < swap_p:
        cands = [i for i in range(len(kept) - 1) if kept[i] not in PROTECTED_AUG_TOKENS and kept[i + 1] not in PROTECTED_AUG_TOKENS]
        if cands:
            i = rng.choice(cands)
            kept[i], kept[i + 1] = kept[i + 1], kept[i]
    return kept
```

#### Line-by-Line Walkthrough
- **Lines 5–17 (Source-Disjoint Split + Hard Leakage Assertions):**
  - `train_df = df[df["source"] != "generated_v3"]` (`7,000` rows: `original_csv` + `generated` + `generated_v2`).
  - `v3_df = df[df["source"] == "generated_v3"]` (`3,000` rows) is split 50/50 into `val_df` (`1,500`) and `test_df` (`1,500`), stratified jointly on `language + label + review_style` (`v3_strat`) so every combination has identical proportions in Val and Test!
  - Five explicit `assert` statements mathematically prove zero exact string overlap across `train`/`val`/`test`/`gold`.
  - **Why Source-Disjoint instead of random `train_test_split`?** A random split across synthetic batches shares `64.24%` of masked sentence templates between train and test, making even a trivial linear model look like `99.8%`! Holding out the entire `generated_v3` batch drops sentence overlap to **`~1.4%`**, producing an honest evaluation split.
- **Lines 24–34 (`clean_online_text`):**
  - Strips URLs (`URL_RE`), HTML tags (`HTML_RE`), converts curly apostrophes (`\u2019`/`\u2018`) to ASCII `'`, turns em/en-dashes into `" - "`, removes punctuation *except* apostrophes and hyphens (so `"isn't"` and `"trouble-free"` survive!), collapses multi-spaces, and lowercases.
- **Lines 37–49 (`CURATED_TYPO_MAP` & `spell_normalize_token`):**
  - `ELONG_RE = re.compile(r"(.)\1{2,}")` collapses 3+ repeated characters (`"sobranggg"` → `"sobrang"`, `"sulittt"` → `"sulit"`), while preserving valid 2-letter doubles (`"good"`, `"smooth"`, `"maaasahan"`).
  - Then normalizes common English + Tagalog SMS/slang abbreviations (`"hnd"`/`"hndi"` → `"hindi"`, `"wlang"` → `"walang"`, `"panget"` → `"pangit"`).
  - **Why not use an off-the-shelf English spellchecker (like `pyspellchecker`)?** An English-only spellchecker destroys Tagalog words (turning `"sulit"` into `"suit"`, `"mahal"` into `"canal"`, `"hindi"` into `"hind"`)! A curated bilingual map is 100% Tagalog-safe.
- **Lines 52–60 (`USE_STEMMING = False`, `light_stem`):**
  - Implemented to demonstrate suffix stripping (`-ing`, `-ed`, `-ly`, `-ness`) in the demo, but kept `False` by default because English suffix rules can mangle Tagalog words ending in `-ing` (e.g., `"galing"`, `"laging"`).
- **Lines 63–68 (`TOKEN_RE`, `preprocess_and_tokenize`):**
  - `r"[a-z0-9]+(?:'[a-z]+)?"` keeps contractions intact as single tokens (`"isn't"`, `"don't"`, `"won't"`) — crucial because splitting `"isn't"` into `"isn"` + `"t"` destroys negation!
- **Lines 77–104 (`TrainOnlyVocabulary`):**
  - Reserves index `0 = <PAD>` (for batch padding) and `1 = <UNK>` (for unseen words at test time).
  - Fits word frequencies **strictly on `train_df` only** (`min_freq=2`, `max_size=12000`). Why? Counting words on `val_df` or `test_df` leaks test vocabulary statistics into the model. Words occurring only once (`freq=1`) are mapped to `<UNK>` so the `<UNK>` embedding actually gets trained during training!
- **Lines 107–126 (`PROTECTED_AUG_TOKENS`, `augment_tokens_train_only`):**
  - Applies mild token dropout (`drop_p=0.08`) and adjacent word swaps (`swap_p=0.15`) **ONLY during training** (`is_train=True`).
  - **Crucial NLP safety check:** Protects all English & Tagalog negation cues (`"not"`, `"hindi"`, `"walang"`, `"never"`) and contrast words (`"but"`, `"pero"`, `"kaso"`, `"kahit"`) from ever being dropped or swapped — because dropping `"hindi"` from `"hindi sulit"` flips the ground-truth label from Negative to Positive!

#### What the Actual Results Say
- Exact split confirmed: `Train=7,000` (50.0% Pos), `Val=1,500` (500/500/500 EN/TL/Taglish), `Test=1,500` (500/500/500), `Gold-180=180` (60/60/60).
- **Vocabulary size:** `3,549` tokens (`min_freq=2`).
- Demo confirms `"Sobranggg sulit!! Isn't it reccomended ... Hndi ka magsisisi https://example.com"` cleanly becomes `['sobrang', 'sulit', "isn't", 'it', 'reccomended', 'for', 'daily', 'driving', 'hindi', 'ka', 'magsisisi']`.

---

### Cell 7 & Cell 8 (Code) — Phase 1.4: Rule-Guided Features (Option 1), 5-Fold OOF Lexicon & PyTorch DataLoaders

#### Code (Cell 8)
```python
# ==============================================================================
# PHASE 1.4 (OPTION 1 — RULE-GUIDED): Trilingual Lexicon, Key Phrases & Loaders
# ==============================================================================
# [RULE-GUIDED: Explicit Negation & Contrast/Concessive Trigger Sets (EN / TL / Taglish)]
NEGATION_CUES = {
    "not", "no", "never", "neither", "nothing", "nowhere", "cannot", "hardly", "without", "zero",
    "isn't", "aren't", "don't", "didn't", "won't", "haven't", "hasn't", "doesn't", "wouldn't", "couldn't",
    "hindi", "di", "'di", "wala", "walang", "huwag", "wag", "ni", "kailanman",
}

CONTRAST_WORDS = {
    "but", "yet", "however", "although", "though", "despite", "whereas", "while",
    "pero", "kaso", "ngunit", "subalit", "kahit", "bagaman", "gayunpaman",
}

# [RULE-GUIDED: Curated EN / TL / Taglish Domain Key Phrases (SENTIMENT_KEY_PHRASES)]
SENTIMENT_KEY_PHRASES: dict[str, float] = {
    # Positive English key phrases
    "worth every cent": 3.4, "worth every penny": 3.4, "highly recommend": 3.2,
    "trouble free": 3.0, "trouble-free": 3.0, "not bad": 2.0, "no complaints": 3.0,
    "never failed": 3.0, "zero stress": 2.8, "breath of fresh air": 3.0,
    "earned my trust": 3.0, "exceeds all expectations": 3.4, "best vehicle": 3.0,
    "handles like a dream": 3.2, "top performer": 2.8, "so far so good": 2.2,
    "smooth and natural": 2.6, "five star": 3.2, "five-star": 3.2, "zero creaks": 2.6,
    "nothing to complain": 2.8, "would gladly pick": 3.0, "earned every bit": 2.6,
    # Positive Tagalog key phrases
    "walang problema": 3.2, "hindi masama": 2.2, "hindi ka magsisisi": 3.2,
    "sobrang sulit": 3.4, "napakakomportable": 3.0, "lubos kong inirerekomenda": 3.4,
    "walang reklamo": 3.0, "sulit ang bayad": 3.2, "hindi nagkaproblema": 3.2,
    "tahimik ang biyahe": 2.8, "napakahusay": 3.0, "hindi ako binigo": 3.0,
    "walang sakit ng ulo": 3.2, "tunay na maaasahan": 3.2, "pipiliin ko ulit": 3.0,
    "sulit bawat sentimo": 3.4, "walang stress": 2.8, "magandang karanasan": 2.8,
    # Positive Taglish key phrases
    "super sulit": 3.4, "very reliable": 3.2, "zero sakit ng ulo": 3.2,
    "walang hassle": 3.0, "hindi nakakapagsisi": 3.0, "solid ang handling": 2.8,
    "smooth ng ride": 2.8, "worth it talaga": 3.2, "hindi nakaka-stress": 2.8,
    "best car": 3.0, "tahimik ang cabin": 2.8, "sulit ang fuel economy": 2.8,
    # Negative English key phrases
    "not worth": -3.4, "never buy again": -3.6, "complete letdown": -3.5,
    "waste of money": -3.6, "money pit": -3.6, "cannot recommend": -3.4,
    "save your money": -3.4, "anything but helpful": -3.0, "nowhere near enjoyable": -3.4,
    "ruined my trust": -3.5, "not dependable": -3.4, "not reliable": -3.4,
    "look elsewhere": -3.0, "overpriced disappointment": -3.5, "falls far short": -3.2,
    "not a smart buy": -3.2, "expensive lesson": -3.0, "regret this purchase": -3.5,
    "never buy from this brand": -3.6, "cheap hard plastics": -2.8, "too many defects": -3.4,
    # Negative Tagalog key phrases
    "hindi sulit": -3.4, "hindi maaasahan": -3.4, "sayang ang pera": -3.6,
    "hindi ko mairerekomenda": -3.5, "nakakadismaya talaga": -3.5, "puro sira": -3.5,
    "hindi komportable": -2.8, "sobrang maingay": -2.8, "hindi nagtagal": -3.0,
    "laging nasisira": -3.5, "hindi maganda": -2.8, "nagsisisi ako": -3.4,
    "malaking pagkabigo": -3.5, "hindi karapat-dapat": -3.4, "sirang tiwala": -3.4,
    "huwag bilhin": -3.5, "sayang sa pera": -3.6, "hindi kailanman bibili": -3.6,
    # Negative Taglish key phrases
    "hindi worth it": -3.4, "nakaka-disappoint": -3.4, "laging nasa casa": -3.4,
    "sayang sa budget": -3.4, "hindi reliable": -3.4, "ang bilis masira": -3.4,
    "sobrang hassle": -3.2, "never again": -3.5, "not recommended": -3.4,
    "hindi dependable": -3.4, "hindi sulit ang maintenance": -3.2,
}

COMPILED_PHRASES = [
    (phrase, weight, re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE))
    for phrase, weight in sorted(SENTIMENT_KEY_PHRASES.items(), key=lambda kv: len(kv[0]), reverse=True)
]

car_brand_tokens = set()
for cm in df["car_model"].unique():
    car_brand_tokens.update(re.findall(r"[a-z]+", str(cm).lower()))

EXCLUDE_TERMS = car_brand_tokens | NEGATION_CUES | CONTRAST_WORDS | {
    "a", "an", "the", "and", "or", "if", "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did", "i", "it", "its",
    "my", "me", "this", "that", "these", "those", "all", "both", "every", "ever", "car", "vehicle", "model",
    "drive", "driving", "miles", "months", "year", "years", "day", "days", "week", "weeks", "hour", "hours",
    "road", "roads", "highway", "city", "fuel", "economy", "mileage", "gas", "engine", "seat", "seats",
    "cabin", "interior", "exterior", "door", "doors", "trunk", "cargo", "screen", "dealer", "dealership",
    "warranty", "service", "maintenance", "price", "money", "suspension", "steering", "transmission", "brakes",
    "ang", "ng", "sa", "na", "mga", "ay", "ko", "ako", "ito", "iyan", "iyon", "at", "o", "para", "may",
    "mayroon", "aking", "kong", "nito", "nang", "isang", "mula", "hanggang", "mas", "din", "rin", "lang",
    "lamang", "bilang", "bawat", "lahat", "sasakyan", "kotse", "biyahe", "pagmamaneho", "kalsada", "loob",
    "upuan", "presyo", "pera", "buwan", "taon", "araw", "oras", "makina", "gulong", "gasolina", "pinto",
    "serbisyo", "garantiya", "kabina", "tablero", "trapiko", "trapik", "klima", "sistema", "bahagi", "modelo",
}

MANUAL_REFINEMENTS = {
    "excellent": 3.2, "amazing": 3.0, "incredible": 3.0, "reliable": 2.8, "dependable": 2.8,
    "comfortable": 2.4, "smooth": 2.2, "enjoyable": 2.4, "impressed": 2.6, "impressive": 2.6,
    "effortless": 2.4, "generous": 2.0, "plush": 2.2, "quiet": 2.0, "affordable": 2.2, "love": 2.8,
    "disappointed": -3.2, "disappointment": -3.2, "terrible": -3.4, "awful": -3.4, "bad": -3.2,
    "problematic": -3.0, "defects": -3.2, "rattles": -2.6, "overpriced": -3.0, "regret": -3.2,
    "sloppy": -2.8, "harsh": -2.4, "cramped": -2.4, "flimsy": -2.6, "misfire": -2.8, "leak": -2.8,
    "aggravating": -3.2, "poorly": -3.0, "unacceptable": -3.2, "worst": -3.5, "letdown": -3.2,
    "sulit": 3.0, "swabe": 2.6, "maganda": 2.4, "napakaganda": 3.0, "mahusay": 2.8, "napakahusay": 3.2,
    "maaasahan": 2.8, "komportable": 2.4, "tahimik": 2.2, "matipid": 2.6, "tipid": 2.5, "solid": 2.5,
    "worth": 2.2, "kamangha": 2.8, "kasiya": 2.5, "maluwag": 2.2, "maayos": 2.3, "panalo": 2.8,
    "pangit": -3.2, "sira": -3.2, "sirain": -3.4, "nakakadismaya": -3.5, "dismayado": -3.2,
    "maingay": -2.4, "sayang": -2.8, "hassle": -2.8, "palpak": -3.4, "masama": -3.0, "malala": -3.0,
    "mahal": -2.0, "masikip": -2.4, "kalawang": -2.8, "pagkabigo": -3.2, "nakakainis": -3.0,
}

# [RULE-GUIDED: Train-Split-Only Trilingual HYBRID_LEXICON Builder (Reusable for Main & Held-Out Splits)]
# PURPOSE: Compute Laplace-smoothed log-odds sentiment weights per word from training reviews only, then overlay domain refinements.
def build_train_only_lexicon(tr_df: pd.DataFrame) -> dict[str, float]:
    pos_c, neg_c = Counter(), Counter()
    for txt, lbl in zip(tr_df["review_text"], tr_df["label"]):
        toks = [t for t in preprocess_and_tokenize(txt) if t.isalpha() and len(t) >= 3 and t not in EXCLUDE_TERMS]
        if int(lbl) == 1:
            pos_c.update(toks)
        else:
            neg_c.update(toks)
    tot_p, tot_n = sum(pos_c.values()), sum(neg_c.values())
    all_w = set(pos_c.keys()) | set(neg_c.keys())
    v_n = len(all_w)
    lex = {}
    for w in all_w:
        if pos_c[w] + neg_c[w] < 5:
            continue
        lo = math.log((pos_c[w] + 1.0) / (tot_p + v_n)) - math.log((neg_c[w] + 1.0) / (tot_n + v_n))
        if abs(lo) >= 0.45:
            lex[w] = round(float(np.clip(lo * 1.4, -3.5, 3.5)), 3)
    lex.update(MANUAL_REFINEMENTS)
    return lex

HYBRID_LEXICON = build_train_only_lexicon(train_df)
pos_lex_n = sum(1 for v in HYBRID_LEXICON.values() if v > 0)
neg_lex_n = sum(1 for v in HYBRID_LEXICON.values() if v < 0)
print(f"Full Train-Only HYBRID_LEXICON: {len(HYBRID_LEXICON):,} words (Pos={pos_lex_n}, Neg={neg_lex_n}) | Key Phrases: {len(SENTIMENT_KEY_PHRASES)}")

# [RULE-GUIDED: 5-Fold Out-of-Fold (OOF) Lexicon on train_df — Eliminates In-Fold Target Leakage!]
# PURPOSE: Build 5-fold out-of-fold lexicons for train_df so no training review's own label leaks into its lexicon features.
def build_oof_row_lexicons(tr_df: pd.DataFrame, n_splits: int = 5, seed: int = SEED) -> list[dict[str, float]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    row_lexs: list[dict[str, float]] = [None] * len(tr_df)
    strat_y = tr_df["language"].astype(str) + "_" + tr_df["label"].astype(str)
    for fold_tr_idx, fold_oof_idx in skf.split(tr_df, strat_y):
        fold_lex = build_train_only_lexicon(tr_df.iloc[fold_tr_idx].reset_index(drop=True))
        for idx in fold_oof_idx:
            row_lexs[idx] = fold_lex
    return row_lexs

TRAIN_OOF_LEXICONS = build_oof_row_lexicons(train_df, n_splits=5, seed=SEED)
print(f"Built 5-Fold Out-of-Fold (OOF) Lexicons for all {len(TRAIN_OOF_LEXICONS):,} training rows (zero in-fold target leakage).")

# [RULE-GUIDED: Unified Rule-Based (5 dims) + Sentiment-Type (6 dims) + Per-Token (L x 4) Extractor]
NEUTRAL_THRESHOLD = 0.50

# PURPOSE: Extract per-token rule channels (L x 4) and review-level rule + sentiment-type features (11-dim) for one review.
def extract_rule_and_sentiment_features(text: str, tokens: list[str] | None = None, lexicon: dict[str, float] | None = None) -> dict:
    '''
    Extracts BOTH feature sets required for Option 1 (Rule-Guided Mode):
      1) Rule-Based Features (5 dims): negation count, contrast count, has_negation,
         positive domain key-phrase count, negative domain key-phrase count.
      2) Sentiment-Type Features (6 dims): rule-derived Sentiment Type one-hot
         [Negative, Neutral, Positive] + tanh-scaled [pos_total, neg_total, net_total].
      3) Per-Token Rule Channel (L x 4): [lex_weight, phrase_weight, is_negation, is_contrast].
    '''
    lex = HYBRID_LEXICON if lexicon is None else lexicon
    cleaned = clean_online_text(text)
    if tokens is None:
        tokens = preprocess_and_tokenize(text)

    matched_phrases = []
    phrase_token_scores: dict[str, float] = {}
    pos_phrase_hits, neg_phrase_hits = 0, 0
    pos_phrase_sum, neg_phrase_sum = 0.0, 0.0

    for phrase, w, pat in COMPILED_PHRASES:
        if pat.search(cleaned):
            matched_phrases.append((phrase, w))
            if w > 0:
                pos_phrase_hits += 1
                pos_phrase_sum += w
            else:
                neg_phrase_hits += 1
                neg_phrase_sum += w
            for pt in TOKEN_RE.findall(phrase):
                if pt not in phrase_token_scores or abs(w) > abs(phrase_token_scores[pt]):
                    phrase_token_scores[pt] = w

    matched_words = {}
    pos_word_sum, neg_word_sum = 0.0, 0.0
    neg_cnt, contrast_cnt = 0, 0
    token_rules = []

    for tok in tokens[:MAX_LEN]:
        w_lex = float(lex.get(tok, 0.0))
        if w_lex > 0:
            pos_word_sum += w_lex
            matched_words[tok] = w_lex
        elif w_lex < 0:
            neg_word_sum += w_lex
            matched_words[tok] = w_lex

        is_neg = 1.0 if tok in NEGATION_CUES else 0.0
        is_con = 1.0 if tok in CONTRAST_WORDS else 0.0
        neg_cnt += int(is_neg)
        contrast_cnt += int(is_con)

        w_phr = float(phrase_token_scores.get(tok, 0.0))
        token_rules.append([math.tanh(w_lex / 3.0), math.tanh(w_phr / 3.0), is_neg, is_con])

    pos_total = pos_word_sum + pos_phrase_sum
    neg_total = neg_word_sum + neg_phrase_sum
    net_total = pos_total + neg_total

    if net_total < -NEUTRAL_THRESHOLD:
        sent_type, type_onehot = "Negative", [1.0, 0.0, 0.0]
    elif net_total > NEUTRAL_THRESHOLD:
        sent_type, type_onehot = "Positive", [0.0, 0.0, 1.0]
    else:
        sent_type, type_onehot = "Neutral", [0.0, 1.0, 0.0]

    rule_based_5d = [
        min(neg_cnt, 5) / 5.0,
        min(contrast_cnt, 5) / 5.0,
        1.0 if neg_cnt > 0 else 0.0,
        min(pos_phrase_hits, 5) / 5.0,
        min(neg_phrase_hits, 5) / 5.0,
    ]
    sentiment_type_6d = type_onehot + [
        math.tanh(pos_total / 3.0),
        math.tanh(neg_total / 3.0),
        math.tanh(net_total / 3.0),
    ]
    return {
        "token_rules": token_rules,
        "review_rule_vec": rule_based_5d + sentiment_type_6d,  # 11 dims
        "sentiment_type": sent_type,
        "net_score": round(net_total, 3),
        "matched_phrases": matched_phrases,
        "matched_words": matched_words,
        "neg_cnt": neg_cnt,
        "contrast_cnt": contrast_cnt,
    }

sanity_examples = [
    "The car is not bad at all and worth every cent.",
    "Hindi masama ang takbo ng Toyota Vios, walang problema at sobrang sulit!",
    "Looks sleek on the outside, pero hindi worth it at laging nasa casa.",
    "The car arrived on Tuesday for standard inspection.",
]
print("\n=== Rule-Based & Sentiment-Type Sanity Checks ===")
for s in sanity_examples:
    feat = extract_rule_and_sentiment_features(s)
    print(f"  Text       : {s}")
    print(f"    Rule Type: {feat['sentiment_type']:8s} | NetScore={feat['net_score']:+.2f} | NegCues={feat['neg_cnt']} | Contrast={feat['contrast_cnt']}")
    print(f"    Phrases  : {feat['matched_phrases']} | Words={list(feat['matched_words'].items())[:6]}")

# [SYLLABUS - Week 8: Embedding-Ready PyTorch Dataset & DataLoader]
REVIEW_RULE_DIM = 11
TOKEN_RULE_DIM = 4

# PURPOSE: PyTorch Dataset bundling token IDs, per-token rule channels, review-level rule features, and labels (with optional train augmentation).
class RuleGuidedReviewDataset(Dataset):
    # PURPOSE: Pre-tokenize all reviews and precompute baseline rule features once for fast DataLoader iteration.
    def __init__(
        self,
        df_split: pd.DataFrame,
        vocab_obj: TrainOnlyVocabulary,
        lexicon: dict[str, float] | None = None,
        row_lexicons: list[dict[str, float]] | None = None,
        is_train: bool = False,
        zero_rules: bool = False,
        seed: int = SEED,
    ):
        self.texts = df_split["review_text"].tolist()
        self.labels = df_split["label"].astype(int).tolist()
        self.vocab = vocab_obj
        self.lexicon = HYBRID_LEXICON if lexicon is None else lexicon
        self.row_lexicons = row_lexicons  # 5-fold OOF per-row lexicons for train_df!
        self.is_train = is_train
        self.zero_rules = zero_rules
        self.rng = random.Random(seed)

        self.base_tokens = [preprocess_and_tokenize(t) for t in self.texts]
        self.base_feats = [
            extract_rule_and_sentiment_features(
                t, toks, lexicon=(self.row_lexicons[i] if self.row_lexicons is not None else self.lexicon)
            )
            for i, (t, toks) in enumerate(zip(self.texts, self.base_tokens))
        ]

    # PURPOSE: Return the total number of reviews in this dataset split.
    def __len__(self) -> int:
        return len(self.texts)

    # PURPOSE: Fetch one review's tensors, optionally applying negation-safe augmentation during training or zeroing rules for ablation.
    def __getitem__(self, idx: int) -> dict:
        toks = self.base_tokens[idx]
        if self.is_train and self.rng.random() < 0.40:
            toks = augment_tokens_train_only(toks, self.rng)
            row_lex = self.row_lexicons[idx] if self.row_lexicons is not None else self.lexicon
            feat = extract_rule_and_sentiment_features(self.texts[idx], toks, lexicon=row_lex)
        else:
            feat = self.base_feats[idx]

        ids = self.vocab.encode_tokens(toks, max_len=MAX_LEN)
        if not ids:
            ids = [UNK_IDX]
            tok_r = [[0.0] * TOKEN_RULE_DIM]
        else:
            tok_r = feat["token_rules"][: len(ids)]
            while len(tok_r) < len(ids):
                tok_r.append([0.0] * TOKEN_RULE_DIM)

        rev_r = [0.0] * REVIEW_RULE_DIM if self.zero_rules else feat["review_rule_vec"]
        if self.zero_rules:
            tok_r = [[0.0] * TOKEN_RULE_DIM for _ in range(len(ids))]

        return {
            "input_ids": ids,
            "length": len(ids),
            "token_rules": tok_r,
            "review_rules": rev_r,
            "label": self.labels[idx],
        }

# PURPOSE: Dynamically pad a batch of variable-length reviews to the longest sequence in that batch and stack tensors.
def collate_rule_guided(batch: list[dict]) -> dict:
    max_l = max(item["length"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_l), PAD_IDX, dtype=torch.long)
    token_rules = torch.zeros((bsz, max_l, TOKEN_RULE_DIM), dtype=torch.float32)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    review_rules = torch.tensor([item["review_rules"] for item in batch], dtype=torch.float32)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    for i, item in enumerate(batch):
        L = item["length"]
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        token_rules[i, :L] = torch.tensor(item["token_rules"], dtype=torch.float32)
    return {
        "input_ids": input_ids, "lengths": lengths,
        "token_rules": token_rules, "review_rules": review_rules, "labels": labels,
    }

BATCH_SIZE = 128  # ~55 low-variance gradient updates/epoch for smooth, gradual convergence
train_ds = RuleGuidedReviewDataset(train_df, vocab, row_lexicons=TRAIN_OOF_LEXICONS, is_train=True, seed=SEED)
# [MEASUREMENT FIX #1: Non-Augmented Train-Eval Loader (OOF Lexicon) for Apple-to-Apple Learning Curves]
train_eval_ds = RuleGuidedReviewDataset(train_df, vocab, row_lexicons=TRAIN_OOF_LEXICONS, is_train=False, seed=SEED)
val_ds = RuleGuidedReviewDataset(val_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, seed=SEED)
test_ds = RuleGuidedReviewDataset(test_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, seed=SEED)
gold_ds = RuleGuidedReviewDataset(gold_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, seed=SEED)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_rule_guided)
train_eval_loader = DataLoader(train_eval_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
gold_loader = DataLoader(gold_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)

sb_check = next(iter(train_loader))
print(f"\nDataLoaders Ready -> input_ids={tuple(sb_check['input_ids'].shape)}, "
      f"token_rules={tuple(sb_check['token_rules'].shape)}, review_rules={tuple(sb_check['review_rules'].shape)}")
```

#### Line-by-Line Walkthrough
- **Lines 5–14 (`NEGATION_CUES`, `CONTRAST_WORDS`):** 29 English + Tagalog negation triggers and 15 contrast/concessive triggers.
- **Lines 17–63 (`SENTIMENT_KEY_PHRASES`, `COMPILED_PHRASES`):**
  - 103 curated domain multi-word expressions across EN, TL, and Taglish with signed weights (`+2.0` to `+3.4` positive, `-2.8` to `-3.6` negative) — explicitly capturing negated-positive idioms (`"not bad": +2.0`, `"walang problema": +3.2`, `"hindi ako binigo": +3.0`, `"walang hassle": +3.0`) and negated-negative idioms (`"hindi worth it": -3.4`, `"laging nasa casa": -3.4`).
  - Compiled with word boundaries `\b...\b` sorted longest-first (`key=lambda kv: len(kv[0]), reverse=True`).
- **Lines 65–98 (`EXCLUDE_TERMS`, `MANUAL_REFINEMENTS`):**
  - Strips car brand/model names (`car_brand_tokens`), generic car nouns (`engine`, `cabin`, `makina`, `gulong`), stopwords, and negation/contrast words from the statistical lexicon so a brand like `"Toyota"` or `"Audi"` can never accidentally acquire a spurious positive/negative lexicon score!
  - `MANUAL_REFINEMENTS` pins 80 high-signal EN/TL/Taglish sentiment words to clean domain weights.
- **Lines 101–125 (`build_train_only_lexicon`):**
  - Counts each eligible word's frequency in positive vs. negative training reviews (`pos_c`, `neg_c`), ignores rare words (`count < 5`), and computes **Laplace-smoothed log-odds**:
    $$\text{lo}(w) = \ln\left(\frac{\text{pos\_c}[w] + 1}{\text{tot\_p} + V}\right) - \ln\left(\frac{\text{neg\_c}[w] + 1}{\text{tot\_n} + V}\right)$$
  - Keeps words with $|\text{lo}(w)| \ge 0.45$, scales by `1.4`, clips to `[-3.5, +3.5]`, and overlays `MANUAL_REFINEMENTS`.
- **Lines 128–139 (`build_oof_row_lexicons` — Anti-Leakage Masterstroke!):**
  - **Why 5-Fold Out-of-Fold (OOF) Lexicons on `train_df`?** Suppose you compute `HYBRID_LEXICON` on all 7,000 training rows and then feed those scores back as features for those *same* 7,000 rows. Every training row's own label influenced its own word scores (**in-fold target leakage**!), causing neural networks to trust the lexicon blindly on train and overfit on val!
  - By splitting `train_df` into 5 stratified folds and scoring each training row using a lexicon built *only* on the other 4 folds (`5,600` rows), every training row's lexicon feature is **out-of-fold** — matching the exact distribution seen on `val_df` and `test_df`!
- **Lines 144–230 (`extract_rule_and_sentiment_features`):**
  - Produces **three synchronized feature views** for every review:
    1. **Per-Token Rule Channel (`token_rules`, shape `L × 4`):** For each token $t$, `[tanh(w_lex/3), tanh(w_phr/3), is_neg, is_con]`. Notice `tanh(w / 3.0)` squashes unbounded scores smoothly into `(-1, +1)` so gradients never explode!
    2. **Rule-Based Features (`5 dims`):** `[min(neg_cnt,5)/5, min(contrast_cnt,5)/5, has_neg, min(pos_phr,5)/5, min(neg_phr,5)/5]`.
    3. **Sentiment-Type Features (`6 dims`):** 3-class one-hot (`Negative` if `net < -0.5`, `Positive` if `net > +0.5`, else `Neutral`) + `[tanh(pos_total/3), tanh(neg_total/3), tanh(net_total/3)]`.
    - Concatenated into `review_rule_vec` (`11 dims`).
- **Lines 249–343 (`RuleGuidedReviewDataset`, `collate_rule_guided`, DataLoaders):**
  - Precomputes `base_tokens` and `base_feats` once in `__init__` for fast epochs. During training (`is_train=True`), applies negation-safe augmentation with 40% probability (`rng.random() < 0.40`) and recomputes `token_rules` on the augmented sequence.
  - Supports `zero_rules=True` for our **No-Rules Ablation** in Cell 14.
  - `collate_rule_guided` dynamically pads each batch only to `max_l` of *that batch* (faster than padding every batch to 80!) using `PAD_IDX=0`.
  - **Measurement Fix #1:** Builds **both** `train_loader` (`is_train=True, shuffle=True`, augmented, used for backprop) **and** `train_eval_loader` (`is_train=False, shuffle=False`, non-augmented, used for end-of-epoch logging alongside `val_loader`).
  - `BATCH_SIZE = 128` gives `7000 / 128 ≈ 55` low-variance gradient updates per epoch for smooth scratch-model convergence.

#### What the Actual Results Say
- `HYBRID_LEXICON`: **2,481 words** (`1,229 Pos`, `1,252 Neg`) + **103 curated domain key phrases**.
- Sanity check shows why key phrases matter:
  - `"The car is not bad at all and worth every cent."` → single-word lexicon sees `bad (-3.2)`, but phrase detector catches `('not bad', +2.0)` and `('worth every cent', +3.4)` → `NetScore = +4.40 (Positive)`.
  - `"Looks sleek on the outside, pero hindi worth it at laging nasa casa."` → catches `('hindi worth it', -3.4)` and `('laging nasa casa', -3.4)` + `Contrast=1` → `NetScore = -13.84 (Negative)`.
  - `"The car arrived on Tuesday for standard inspection."` → `NetScore = 0.00 (Neutral)`.
- Batch tensor shapes verified: `input_ids=(128, 77)`, `token_rules=(128, 77, 4)`, `review_rules=(128, 11)`.

---

## Phase 2 — Shared Training Mechanics & Clean Measurement Engine (Cells 9–10)

### Cell 9 & Cell 10 (Code) — Loss Hygiene, Weight Initialization, GatedRuleFusion, Schedulers, EMA & Training Loop

#### Code (Cell 10)
```python
# ==============================================================================
# PHASE 2 (WEEKS 4 & 5): Shared Training Engine, Init, Regularization & LR Sched
# ==============================================================================
# [SYLLABUS - Week 4: Cross-Entropy Loss — Label-Smoothed for Backprop, Unsmoothed for Train/Val Logging]
CRITERION_TRAIN = nn.CrossEntropyLoss(label_smoothing=0.05)
CRITERION_EVAL = nn.CrossEntropyLoss()  # Exact same unsmoothed CE used for BOTH train_eval & val logging!

# [SYLLABUS - Week 5: Weight Initialization — He (ReLU/LeakyReLU) & Xavier (tanh/sigmoid)]
# PURPOSE: Apply He init to ReLU/Conv layers, Xavier/Orthogonal init to RNN/Attention layers, and gentle small init to output heads.
def apply_weight_init(model: nn.Module) -> None:
    '''
    Applies He (Kaiming) initialization to ReLU/LeakyReLU layers and
    Xavier (Glorot) initialization to recurrent (tanh/sigmoid), attention, and output layers.
    '''
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv1d):
            # [SYLLABUS - Week 5: He Initialization for Leaky ReLU / ReLU Conv Layers]
            nn.init.kaiming_normal_(module.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            is_final_head = any(k in name.lower() for k in ("fc_out", "classifier"))
            is_attn = "attn" in name.lower()
            if is_final_head:
                # Gentle zero-centered output head guarantees clean ~50% acc / ~0.693 loss at Epoch 0
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif is_attn:
                # [SYLLABUS - Week 5: Xavier Initialization for tanh / sigmoid / Attention Layers]
                nn.init.xavier_uniform_(module.weight)
            else:
                # [SYLLABUS - Week 5: He Initialization for Hidden ReLU / Leaky ReLU Layers]
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.RNN, nn.LSTM, nn.GRU)):
            # [SYLLABUS - Week 5: Xavier Initialization for Recurrent (tanh / sigmoid) Gates]
            for pname, param in module.named_parameters():
                if "weight_ih" in pname:
                    nn.init.xavier_uniform_(param.data)
                elif "weight_hh" in pname:
                    nn.init.orthogonal_(param.data)
                elif "bias" in pname:
                    nn.init.zeros_(param.data)
        elif isinstance(module, nn.BatchNorm1d):
            # Gentler BatchNorm running-stat momentum (0.05) reduces epoch-to-epoch eval jitter
            module.momentum = 0.05
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.08)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

# [SYLLABUS - Week 5: Early Stopping Monitoring Validation Loss]
# PURPOSE: Monitor validation loss each epoch, snapshot the best model weights, and stop training once improvement stalls.
class EarlyStopping:
    # PURPOSE: Configure patience and minimum loss delta, and initialize best-checkpoint tracking state.
    def __init__(self, patience: int = 4, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_state = None
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False

    # PURPOSE: Check whether val_loss improved; save a deep copy of best weights or increment the no-improvement counter.
    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

# [RULE-GUIDED: Anti-Shortcut GatedRuleFusion + Scaled Per-Token Rule Modality Dropout]
RULE_PROJ_DIM = 16

# PURPOSE: Project 11-dim review rule features into 16 dims with a small learnable gate and 50% modality dropout to prevent shortcut learning.
class GatedRuleFusion(nn.Module):
    '''
    Projects the 11-dim Rule-Based (5d) + Sentiment-Type (6d) vector cleanly into a 16-dim
    representation with a small learnable residual gate (init=0.10) and 50% Modality Dropout
    during training — preventing an Epoch-1 rule shortcut so text backbones learn genuine semantics!
    '''
    # PURPOSE: Build LayerNorm -> Linear -> GELU -> Dropout rule projection branch and learnable residual gate (init=0.10).
    def __init__(self, in_dim: int = REVIEW_RULE_DIM, out_dim: int = RULE_PROJ_DIM, modality_drop_p: float = 0.50):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(0.45),
        )
        self.gate = nn.Parameter(torch.tensor(0.10))
        self.modality_drop_p = modality_drop_p

    # PURPOSE: Compute gated rule embedding and randomly zero it for 50% of training samples so text backbones learn real semantics.
    def forward(self, review_rules: torch.Tensor) -> torch.Tensor:
        h = self.net(review_rules) * self.gate
        if self.training and self.modality_drop_p > 0.0:
            keep = (torch.rand(h.size(0), 1, device=h.device) >= self.modality_drop_p).float()
            h = h * keep / (1.0 - self.modality_drop_p)
        return h

# PURPOSE: Scale down per-token rule signals (x0.25) and apply 50% modality dropout during training to prevent rule shortcuts.
def scale_and_drop_token_rules(token_rules: torch.Tensor, is_training: bool, drop_p: float = 0.50, scale: float = 0.25) -> torch.Tensor:
    tr = token_rules * scale
    if is_training and drop_p > 0.0:
        keep = (torch.rand(tr.size(0), 1, 1, device=tr.device) >= drop_p).float()
        tr = tr * keep / (1.0 - drop_p)
    return tr

# [SYLLABUS - Week 5: Learning Rate Schedulers (Step, Exponential, Cosine & Warmup+Cosine)]
# PURPOSE: Create the requested learning-rate schedule (StepLR, ExponentialLR, CosineAnnealingLR, or 3-epoch Linear Warmup + Cosine).
def build_scheduler(optimizer: torch.optim.Optimizer, kind: str = "warmup_cosine", epochs: int = 18, warmup_epochs: int = 3):
    if kind == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 2), gamma=0.5)
    if kind == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.88)
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    if kind == "warmup_cosine":
        w_ep = max(1, min(warmup_epochs, epochs - 1))
        sched_w = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.08, end_factor=1.0, total_iters=w_ep)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - w_ep, 1), eta_min=1e-5)
        return torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[sched_w, sched_c], milestones=[w_ep])
    return None

fig, ax = plt.subplots(figsize=(8.0, 3.5))
for sched_kind, color, lbl in [
    ("step", "#f59e0b", "Step Decay"),
    ("exponential", "#16a34a", "Exponential Decay"),
    ("cosine", "#2563eb", "Cosine Annealing"),
    ("warmup_cosine", "#7c3aed", "3-Ep Linear Warmup + Cosine (Used in Step 2)"),
]:
    dummy_p = [torch.nn.Parameter(torch.zeros(1))]
    dummy_opt = torch.optim.Adam(dummy_p, lr=2.5e-4)
    sched = build_scheduler(dummy_opt, kind=sched_kind, epochs=18)
    lrs = []
    for _ in range(18):
        lrs.append(dummy_opt.param_groups[0]["lr"])
        dummy_opt.step()
        sched.step()
    ax.plot(range(1, 19), lrs, marker="o", linewidth=2.0, label=lbl, color=color)
ax.set_title("Phase 2: Learning Rate Scheduling Comparison (18 Epochs)", fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning Rate")
ax.legend(fontsize=8.2)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_lr_schedulers.png", dpi=120, bbox_inches="tight")
plt.show()

# PURPOSE: Evaluate a rule-guided model in eval() mode with unsmoothed Cross-Entropy and return loss, accuracy, macro-F1, and softmax probs.
@torch.no_grad()
def evaluate_rule_model(model: nn.Module, loader: DataLoader, criterion=CRITERION_EVAL) -> dict:
    model.eval()
    total_loss, total_n = 0.0, 0
    all_probs, all_preds, all_labels = [], [], []
    for batch in loader:
        ids = batch["input_ids"].to(DEVICE)
        lengths = batch["lengths"].to(DEVICE)
        tok_r = batch["token_rules"].to(DEVICE)
        rev_r = batch["review_rules"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(ids, lengths, tok_r, rev_r)
        loss = criterion(logits, y)
        # [SYLLABUS - Week 8: Softmax Probability Conversion for Evaluation & Ensemble]
        probs = torch.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        bsz = y.size(0)
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    return {
        "loss": total_loss / max(total_n, 1),
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "probs": y_prob, "preds": y_pred, "labels": y_true,
    }

# [SYLLABUS - Week 5: Exponential Moving Average (EMA) Weights for Smooth, Stable Convergence]
# PURPOSE: Maintain an Exponential Moving Average (EMA) shadow copy of model weights to smooth out mini-batch oscillation.
class ModelEMA:
    '''Maintains an exponential moving average of model weights to suppress mini-batch oscillation.'''
    # PURPOSE: Clone the model's initial state_dict as the EMA shadow weights with the given decay factor.
    def __init__(self, model: nn.Module, decay: float = 0.92):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # PURPOSE: Blend current model weights into the EMA shadow weights after each optimizer step.
    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())

    # PURPOSE: Temporarily swap EMA shadow weights into the model for smooth evaluation and return a backup of live weights.
    def apply_to(self, model: nn.Module) -> dict:
        backup = copy.deepcopy(model.state_dict())
        model.load_state_dict(self.shadow)
        return backup

# [SYLLABUS - Week 4 & 5: Explicit 5-Step Mini-Batch Gradient Descent Loop with Clean Eval-Mode + EMA Tracking]
# PURPOSE: Run the full 5-step mini-batch training loop (forward, CE loss, backprop, grad clip, AdamW/EMA, eval logging, early stopping, checkpoint save).
def train_rule_model(
    model: nn.Module,
    model_name: str,
    optimizer: torch.optim.Optimizer,
    scheduler=None,
    tr_loader: DataLoader = train_loader,
    tr_eval_loader: DataLoader = train_eval_loader,
    va_loader: DataLoader = val_loader,
    epochs: int = 15,
    patience: int = 5,
    grad_clip: float = 1.0,
    use_ema: bool = True,
    ema_decay: float = 0.92,
    log_epoch0: bool = True,
    save_ckpt: bool = True,
    verbose: bool = True,
) -> dict:
    model.to(DEVICE)
    stopper = EarlyStopping(patience=patience)
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "grad_norm": [], "lr": []}

    # Optional Epoch 0 pre-training baseline so learning curves show true convergence from random init
    if log_epoch0:
        tr0 = evaluate_rule_model(model, tr_eval_loader, criterion=CRITERION_EVAL)
        va0 = evaluate_rule_model(model, va_loader, criterion=CRITERION_EVAL)
        history["epoch"].append(0)
        history["train_loss"].append(tr0["loss"])
        history["val_loss"].append(va0["loss"])
        history["train_acc"].append(tr0["acc"])
        history["val_acc"].append(va0["acc"])
        history["grad_norm"].append(0.0)
        history["lr"].append(optimizer.param_groups[0]["lr"])

    for ep in range(1, epochs + 1):
        model.train()
        grad_norms = []

        for batch in tr_loader:
            ids = batch["input_ids"].to(DEVICE)
            lengths = batch["lengths"].to(DEVICE)
            tok_r = batch["token_rules"].to(DEVICE)
            rev_r = batch["review_rules"].to(DEVICE)
            y = batch["labels"].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            # Step 1 (Mini-Batch GD): Forward pass -> raw logits
            logits = model(ids, lengths, tok_r, rev_r)
            # Step 2 (Mini-Batch GD): Label-smoothed Cross-Entropy Loss for backprop
            loss = CRITERION_TRAIN(logits, y)
            # Step 3 (Mini-Batch GD): Backward pass (Backpropagation)
            loss.backward()
            # Step 4 (Mini-Batch GD): Gradient Clipping + Optimizer step
            # [SYLLABUS - Week 5: Gradient Clipping to Prevent Exploding Gradients]
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            grad_norms.append(float(gnorm.item()))
            optimizer.step()
            if ema is not None:
                ema.update(model)

        # Step 5 (Mini-Batch GD): Evaluate BOTH Train (non-augmented, eval mode, unsmoothed CE) and Val!
        backup_state = ema.apply_to(model) if ema is not None else None
        tr_eval = evaluate_rule_model(model, tr_eval_loader, criterion=CRITERION_EVAL)
        val_res = evaluate_rule_model(model, va_loader, criterion=CRITERION_EVAL)
        cur_lr = optimizer.param_groups[0]["lr"]

        if scheduler is not None:
            scheduler.step()

        history["epoch"].append(ep)
        history["train_loss"].append(tr_eval["loss"])
        history["val_loss"].append(val_res["loss"])
        history["train_acc"].append(tr_eval["acc"])
        history["val_acc"].append(val_res["acc"])
        history["grad_norm"].append(float(np.mean(grad_norms)))
        history["lr"].append(cur_lr)

        improved = stopper.step(val_res["loss"], model, ep)
        if backup_state is not None:
            model.load_state_dict(backup_state)

        if verbose and (ep == 1 or ep % 4 == 0 or improved or stopper.should_stop):
            star = "*" if improved else " "
            print(f"  [{model_name}] Ep {ep:2d}/{epochs} | tr_loss={tr_eval['loss']:.4f} tr_acc={tr_eval['acc']*100:.2f}% | "
                  f"val_loss={val_res['loss']:.4f} val_acc={val_res['acc']*100:.2f}% | lr={cur_lr:.1e} {star}")

        if stopper.should_stop:
            if verbose:
                print(f"  -> Early stopping at ep {ep} (best ep={stopper.best_epoch}, best val_loss={stopper.best_loss:.4f})")
            break

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    ckpt_path = CKPT_DIR / f"{model_name}.pt"
    if save_ckpt:
        torch.save(model.state_dict(), ckpt_path)

    best_val = evaluate_rule_model(model, va_loader, criterion=CRITERION_EVAL)
    b_idx = history["epoch"].index(stopper.best_epoch)
    ep1_plus_vl = [v for e, v in zip(history["epoch"], history["val_loss"]) if e >= 1]
    max_up_jump = max([ep1_plus_vl[i] - ep1_plus_vl[i - 1] for i in range(1, len(ep1_plus_vl))], default=0.0)
    return {
        "model_name": model_name,
        "best_epoch": stopper.best_epoch,
        "best_val_loss": best_val["loss"],
        "best_val_acc": best_val["acc"],
        "best_val_f1": best_val["macro_f1"],
        "val_probs": best_val["probs"],
        "train_acc_at_best": history["train_acc"][b_idx],
        "train_loss_at_best": history["train_loss"][b_idx],
        "max_val_up_jump": float(max(0.0, max_up_jump)),
        "history": history,
        "ckpt_path": str(ckpt_path),
    }

print("Phase 2 Shared Training Engine ready (eval-mode unsmoothed CE + Weight EMA + Epoch 0 tracking enabled).")
```

#### Visual Output
![Phase 2 Learning Rate Schedulers Comparison](learning_curves/02_lr_schedulers.png)

#### Line-by-Line Walkthrough
- **Lines 5–6 (`CRITERION_TRAIN` vs. `CRITERION_EVAL`):**
  - `CRITERION_TRAIN = nn.CrossEntropyLoss(label_smoothing=0.05)`: During backprop, targets are smoothed from `[0, 1]` to `[0.025, 0.975]`, preventing the network from pushing logits to `±∞` (improves calibration and reduces overfitting).
  - `CRITERION_EVAL = nn.CrossEntropyLoss()`: Unsmoothed CE used for **BOTH** `train_eval_loader` and `val_loader` in `model.eval()` mode!
  - **Why this fixes fake "Val Loss < Train Loss" curves:** If you log smoothed loss + Dropout on training batches against unsmoothed loss + no Dropout on validation batches, training loss artificially has a floor of `≈0.198` (the entropy of `[0.025, 0.975]`) while val loss can drop to `0.05` — making every curve look upside-down! Evaluating both splits identically in `eval()` mode with `CRITERION_EVAL` makes every learning curve 100% apples-to-apples.
- **Lines 9–50 (`apply_weight_init`):**
  - **Conv1d:** `kaiming_normal_(a=0.1, nonlinearity="leaky_relu")` (He init matched to `LeakyReLU(0.1)`).
  - **Final output head (`fc_out`):** `normal_(0.0, std=0.02)` + zero bias → guarantees logits start near `0`, so Epoch 0 starts cleanly at `~50%` accuracy and `ln(2) ≈ 0.693` cross-entropy loss!
  - **Attention layers:** `xavier_uniform_` (matched to `tanh` inside additive attention).
  - **Hidden Linear layers:** `kaiming_uniform_(nonlinearity="relu")` (He init for ReLU).
  - **RNN / LSTM / GRU:** `xavier_uniform_` on input-to-hidden `weight_ih`, and **`orthogonal_` on hidden-to-hidden `weight_hh`** (critical for RNNs: orthogonal matrices have singular values = 1, preventing gradients from exploding or vanishing across 80 time steps!).
  - **BatchNorm1d:** `momentum = 0.05` (gentler than PyTorch's default `0.1`, smoothing running mean/variance updates across batches and eliminating eval jitter).
  - **Embedding:** `normal_(0.0, 0.08)` with `weight[PAD_IDX]` explicitly zeroed so `<PAD>` contributes zero signal.
- **Lines 53–73 (`EarlyStopping`):** Monitors `val_loss` (not accuracy, because loss is continuous and sensitive to calibration!), deep-copies the best `state_dict` whenever `val_loss < best_loss - 1e-4`, and halts after `patience` non-improving epochs.
- **Lines 76–107 (`GatedRuleFusion` & `scale_and_drop_token_rules` — Anti-Shortcut Regularization):**
  - `review_rules` (`11d`) passes through `LayerNorm → Linear(11→16) → GELU → Dropout(0.45)`, then multiplies by a **learnable scalar `self.gate` initialized to `0.10`**.
  - During training, **50% Modality Dropout** randomly zeroes the entire rule vector (`review_rules` and `token_rules`) for half the samples in every batch (rescaling survivors by `1 / 0.5 = 2.0`, inverted dropout).
  - **Why?** Without modality dropout, a scratch neural network sees that `review_rules` already gives ~97% accuracy on Epoch 1, so it ignores the text embeddings completely (**shortcut learning**)! Zeroing rules 50% of the time forces the CNN/LSTM/BiLSTM backbone to learn real linguistic patterns from raw text while still benefiting from rules at inference time.
- **Lines 110–146 (`build_scheduler` + Scheduler Plot):**
  - Implements 4 syllabus schedulers (`step`, `exponential`, `cosine`, `warmup_cosine`), plotting all 4 over 18 epochs to [`learning_curves/02_lr_schedulers.png`](learning_curves/02_lr_schedulers.png).
  - `warmup_cosine` uses `SequentialLR`: linearly ramps LR from `8%` (`start_factor=0.08`) to `100%` over the first 3 epochs (`LinearLR`), then smoothly decays to `1e-5` via `CosineAnnealingLR`. Warmup prevents huge initial AdamW steps from destabilizing random embeddings/LSTM gates on Epochs 1–2.
- **Lines 149–181 (`evaluate_rule_model`):** Wrapped in `@torch.no_grad()` and `model.eval()`, returns weighted-average loss, accuracy, macro-F1, full `(N, 2)` softmax probability array, hard predictions, and ground-truth labels.
- **Lines 184–201 (`ModelEMA` — Exponential Moving Average of Weights):**
  - After every mini-batch step, maintains shadow weights: $\theta_{\text{EMA}} \leftarrow 0.92\,\theta_{\text{EMA}} + 0.08\,\theta_{\text{step}}$.
  - At evaluation time, temporarily swaps shadow weights into the model (`apply_to`), evaluates, and restores live weights (`model.load_state_dict(backup_state)`). This suppresses single-batch oscillation and yields dramatically smoother validation curves.
- **Lines 204–317 (`train_rule_model`):**
  - Logs **Epoch 0** before any gradient update (proving models genuinely start at random chance `~0.693` loss).
  - Executes the explicit 5-step Mini-Batch GD loop: `zero_grad(set_to_none=True)` → forward → `CRITERION_TRAIN` → `backward()` → `clip_grad_norm_(max_norm=1.0)` → `optimizer.step()` → `ema.update()`.
  - Evaluates EMA weights on both `train_eval_loader` and `val_loader`, steps `scheduler` and `EarlyStopping`, restores `best_state` at the end, saves `checkpoints_dl_course/<model_name>.pt`, and computes `max_val_up_jump` (a quantitative curve-smoothness metric!).

---

## Phase 3 — Optimizer Benchmark, Scientific Diagnostics, All 13 Models & Held-Out Negation (Cells 11–26)

### Cell 11 & Cell 12 (Code) — Phase 3, Step 1: Optimizer Comparison (`SGD`, `SGD+Momentum`, `RMSProp`, `Adam`)

#### Code (Cell 12)
```python
# ==============================================================================
# PHASE 3, STEP 1 (WEEK 5): Optimizer Comparison on Core Rule-Guided LSTM
# ==============================================================================
EMBED_DIM = 128
HIDDEN_DIM = 128

# PURPOSE: Model 5: Single-layer LSTM combining text embeddings + per-token rules, masked mean pooling, and gated review rules.
class RuleGuidedLSTM(nn.Module):
    '''Core LSTM receiving Raw Text Embeddings + Scaled Per-Token Rules + Gated Rule & Sentiment-Type Features.'''
    # PURPOSE: Define embedding, dropout, LSTM sequence encoder, BatchNorm, GatedRuleFusion, and 2-class linear head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, dropout: float = 0.45):
        super().__init__()
        # [SYLLABUS - Week 8: Embedding Layer Converting Tokens to Dense Vectors]
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        # [SYLLABUS - Week 5: Dropout Regularization (0.2-0.5)]
        self.emb_drop = nn.Dropout(0.35)
        # [SYLLABUS - Week 8: LSTM (Forget, Input, Output Gates)]
        self.lstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True)
        # [SYLLABUS - Week 5: Batch Normalization]
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.rule_fusion = GatedRuleFusion()
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Run LSTM over concatenated token embeddings + token rules, average non-PAD states, fuse review rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        # [RULE-GUIDED: Concatenate Token Embeddings with Scaled Per-Token Rule Channel (50% Modality Dropout)]
        tr_scaled = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_scaled], dim=-1)
        out, _ = self.lstm(x)
        mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        # [RULE-GUIDED: Fuse Backbone Output with Gated Rule-Based (5d) + Sentiment-Type (6d) Features]
        r_feat = self.rule_fusion(review_rules)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, r_feat], dim=-1))))
        return self.fc_out(fused)

opt_histories = {}
opt_summary = []

for opt_name in ["SGD", "SGD+Momentum", "RMSProp", "Adam"]:
    set_seed(SEED)
    m_opt = RuleGuidedLSTM(len(vocab))
    if opt_name == "SGD":
        # [SYLLABUS - Week 5: SGD Optimizer]
        opt = torch.optim.SGD(m_opt.parameters(), lr=0.015)
    elif opt_name == "SGD+Momentum":
        # [SYLLABUS - Week 5: SGD with Momentum Optimizer]
        opt = torch.optim.SGD(m_opt.parameters(), lr=0.015, momentum=0.9)
    elif opt_name == "RMSProp":
        # [SYLLABUS - Week 5: RMSProp Optimizer]
        opt = torch.optim.RMSprop(m_opt.parameters(), lr=2.5e-4, weight_decay=1e-4)
    else:
        # [SYLLABUS - Week 5: Adam Optimizer]
        opt = torch.optim.Adam(m_opt.parameters(), lr=2.5e-4, weight_decay=1e-4)

    print(f"\n--- Optimizer Benchmark: {opt_name} ---")
    res = train_rule_model(m_opt, f"opt_cmp_{opt_name}", opt, scheduler=None, epochs=12, patience=12, use_ema=False, save_ckpt=False)
    h = res["history"]
    opt_histories[opt_name] = h
    ep1_vl = [v for e, v in zip(h["epoch"], h["val_loss"]) if e >= 1]
    val_diffs = [ep1_vl[i] - ep1_vl[i - 1] for i in range(1, len(ep1_vl))]
    max_spike = max(0.0, max(val_diffs)) if val_diffs else 0.0
    opt_summary.append({
        "Optimizer": opt_name,
        "Best Epoch": res["best_epoch"],
        "Train Loss @ Best": round(res["train_loss_at_best"], 4),
        "Best Val Loss": round(res["best_val_loss"], 4),
        "Max Val-Loss Spike": round(max_spike, 4),
        "Best Val Acc (%)": round(res["best_val_acc"] * 100.0, 2),
        "Gap (pts)": round((res["train_acc_at_best"] - res["best_val_acc"]) * 100.0, 2),
    })

opt_df = pd.DataFrame(opt_summary).sort_values("Best Val Loss")
print("\n=== Optimizer Comparison Summary (Clean Eval-Mode Unsmoothed CE) ===")
display(opt_df)
# [MEASUREMENT FIX #2: Honest Step 1 <-> Step 2 Alignment]
SELECTED_OPTIMIZER = "AdamW"
print(f"\nOptimizer Chosen for Step 2: {SELECTED_OPTIMIZER} (chosen for smooth convergence stability & "
      f"competitive validation loss; any marginal single-epoch RMSProp edge is within noise with higher val-loss spikes).")

fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8))
colors = {"SGD": "#64748b", "SGD+Momentum": "#f59e0b", "RMSProp": "#16a34a", "Adam": "#2563eb"}
for opt_name, h in opt_histories.items():
    c = colors[opt_name]
    axes[0].plot(h["epoch"], h["train_loss"], linestyle=":", color=c, alpha=0.70, label=f"{opt_name} (Train)")
    axes[0].plot(h["epoch"], h["val_loss"], marker="o", linewidth=2.2, color=c, label=f"{opt_name} (Val)")
    axes[1].plot(h["epoch"], [a * 100 for a in h["train_acc"]], linestyle=":", color=c, alpha=0.70)
    axes[1].plot(h["epoch"], [a * 100 for a in h["val_acc"]], marker="o", linewidth=2.2, color=c, label=f"{opt_name} (Val)")

axes[0].set_title("Optimizer Comparison: Eval-Mode Unsmoothed CE Loss\n(Solid = Val, Dotted = Train — Same Loss Scale!)", fontweight="bold")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Unsmoothed Cross-Entropy Loss")
axes[0].legend(fontsize=7.5, ncol=2)

axes[1].set_title("Optimizer Comparison: Eval-Mode Accuracy (%)\n(Solid = Val, Dotted = Train)", fontweight="bold")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_optimizer_comparison_loss_acc.png", dpi=120, bbox_inches="tight")
plt.show()
```

#### Visual Output
![Phase 3 Step 1 Optimizer Comparison (Loss & Accuracy)](learning_curves/03_optimizer_comparison_loss_acc.png)

#### Line-by-Line Walkthrough
- **Lines 4–34 (`RuleGuidedLSTM` definition):**
  - Input tensor shapes: `input_ids: (B, L)`, `token_rules: (B, L, 4)`, `review_rules: (B, 11)`.
  - `self.embedding(input_ids)` maps each token ID to a 128-dim vector `(B, L, 128)`, passes through `Dropout(0.35)`, and concatenates with scaled/dropped `token_rules` (`(B, L, 4)`) along `dim=-1` → `(B, L, 132)`.
  - `self.lstm(x)` processes the sequence left-to-right → `out: (B, L, 128)`.
  - **Masked Mean Pooling (Lines 29–30):** `mask = (input_ids != PAD_IDX).unsqueeze(-1).float()`, then `(out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)`. Why not just `out[:, -1, :]`? Because batches are padded to `max_l`, taking the last position would grab `<PAD>` hidden states for shorter reviews! Masked mean pooling averages only real tokens.
  - Concatenates `pooled (128)` + `rule_fusion(review_rules) (16)` → `(B, 144)` → `BatchNorm1d → ReLU → Dropout(0.45) → Linear(144→2)`.
- **Lines 39–78 (Controlled 4-Optimizer Race):**
  - Resets `set_seed(SEED)` before every optimizer so all four start from the **exact same initial weights**.
  - Runs 12 epochs (`use_ema=False`, no scheduler) so we observe each optimizer's raw, unmasked behavior:
    - `SGD (lr=0.015)` vs. `SGD+Momentum (lr=0.015, momentum=0.9)` vs. `RMSProp (lr=2.5e-4, wd=1e-4)` vs. `Adam (lr=2.5e-4, wd=1e-4)`.
  - Measures **both** `Best Val Loss` AND `Max Val-Loss Spike` (`max(val_loss[t] - val_loss[t-1])`) so we don't blindly pick a noisy optimizer.
- **Lines 80–100:** Plots all 4 optimizers' Train (dotted) and Val (solid) loss & accuracy curves to [`learning_curves/03_optimizer_comparison_loss_acc.png`](learning_curves/03_optimizer_comparison_loss_acc.png).

#### What the Actual Results Say

| Optimizer | Best Epoch | Train Loss @ Best | Best Val Loss | Max Val-Loss Spike | Best Val Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSProp** | 10 | `0.0308` | `0.1061` | **`0.1018`** (noisy!) | `97.20%` |
| **Adam** | 9 | `0.0231` | `0.1129` | **`0.0416`** (2.4× smoother!) | `96.93%` |
| **SGD+Momentum** | 9 | `0.0428` | `0.1184` | `0.1207` | `97.73%` |
| **SGD** | 12 | `0.1047` | `0.1988` | `0.0000` (too slow) | `96.87%` |

- **Design decision:** Although `RMSProp` touched a `0.0068` lower single-epoch val loss (`0.1061` vs. `0.1129`), look at Epoch 12: RMSProp spiked wildly from `0.1061` up to `0.2336` (`val_acc` crashed to `90.53%`!), with a `0.1018` max spike. **Adam** stayed rock-steady (`0.0416` max spike, ending at `0.1181`), so **AdamW** (Adam with decoupled weight decay, preventing L2 penalty distortion in adaptive moments) is selected for Step 2.

---

### Cell 13 & Cell 14 (Code) — Phase 3, Diagnostic Audit: Pure-Rule, Masked Sentence-Overlap & No-Rules Ablation

#### Code (Cell 14)
```python
# ==============================================================================
# DIAGNOSTIC AUDIT: Pure-Rule Accuracy, Sentence-Overlap & No-Rules Ablation
# ==============================================================================
# 1) Pure-Rule Accuracy (Zero Neural Training: net_score >= 0 -> Positive)
print("=== 1) Pure-Rule Accuracy (Zero Neural Training: net_score >= 0) ===")
pure_rule_rows = []
for split_name, split_df, split_ds in [
    ("Train (7,000)", train_df, train_eval_ds),
    ("Val (1,500)", val_df, val_ds),
    ("In-Dist Test (1,500)", test_df, test_ds),
    ("Gold-180 (Zero-Template)", gold_df, gold_ds),
]:
    y_true = split_df["label"].to_numpy()
    preds = np.array([1 if f["net_score"] >= 0 else 0 for f in split_ds.base_feats])
    neg_m = split_df["review_style"].str.contains("negation", case=False).to_numpy()
    dir_m = split_df["review_style"].str.contains("direct|original", case=False).to_numpy()
    pure_rule_rows.append({
        "Split": split_name,
        "Overall Acc (%)": round(accuracy_score(y_true, preds) * 100.0, 2),
        "Direct Acc (%)": round(accuracy_score(y_true[dir_m], preds[dir_m]) * 100.0, 2) if dir_m.sum() else np.nan,
        "Negation Acc (%)": round(accuracy_score(y_true[neg_m], preds[neg_m]) * 100.0, 2) if neg_m.sum() else np.nan,
        "EN (%)": round(accuracy_score(y_true[split_df["language"]=="english"], preds[split_df["language"]=="english"]) * 100.0, 2),
        "TL (%)": round(accuracy_score(y_true[split_df["language"]=="tagalog"], preds[split_df["language"]=="tagalog"]) * 100.0, 2),
        "Taglish (%)": round(accuracy_score(y_true[split_df["language"]=="taglish"], preds[split_df["language"]=="taglish"]) * 100.0, 2),
    })
pure_rule_df = pd.DataFrame(pure_rule_rows)
display(pure_rule_df)

# 2) Masked Sentence-Overlap Audit (Train vs. Val / In-Dist Test / Gold-180)
# PURPOSE: Split reviews into sentences and mask car model names (<CAR>) and numbers (<NUM>) to measure template overlap across splits.
def _masked_sents(df_part: pd.DataFrame) -> set[str]:
    out = set()
    has_cm = "car_model" in df_part.columns
    for i in range(len(df_part)):
        txt = str(df_part.at[i, "review_text"]).lower()
        cm = str(df_part.at[i, "car_model"]).lower().strip() if has_cm else ""
        for s in re.split(r"(?<=[.!?])\s+", txt.strip()):
            s = s.strip()
            if len(s) < 8:
                continue
            if cm:
                s = s.replace(cm, "<CAR>")
            out.add(re.sub(r"\b\d+\b", "<NUM>", s))
    return out

tr_sents = _masked_sents(train_df)
print("\n=== 2) Masked Sentence-Overlap Audit Against Train Set ===")
for name, part in [("Val (1,500)", val_df), ("In-Dist Test (1,500)", test_df), ("Gold-180 (Zero-Template)", gold_df)]:
    s_part = _masked_sents(part)
    ov = len(tr_sents & s_part)
    pct = 100.0 * ov / max(len(s_part), 1)
    print(f"  {name:26s}: {ov:4d} / {len(s_part):4d} unique masked sentences appear in Train ({pct:.2f}% overlap)")

# 3) No-Rules Ablation: Perceptron & LSTM with BOTH token_rules & review_rules zeroed out
# PURPOSE: Lightweight Perceptron mirror used specifically in the No-Rules vs. With-Rules diagnostic ablation test.
class _AblationPerceptron(nn.Module):
    # PURPOSE: Define embedding, dropout, GatedRuleFusion, and single linear output head for the ablation check.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.fc_out = nn.Linear(embed_dim + TOKEN_RULE_DIM + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Mean-pool embeddings + token rules, concatenate gated review rules, and return 2-class logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc_out(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))

tr_nr_loader = DataLoader(RuleGuidedReviewDataset(train_df, vocab, row_lexicons=TRAIN_OOF_LEXICONS, is_train=True, zero_rules=True, seed=SEED), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_rule_guided)
tr_eval_nr_loader = DataLoader(RuleGuidedReviewDataset(train_df, vocab, row_lexicons=TRAIN_OOF_LEXICONS, is_train=False, zero_rules=True, seed=SEED), batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
va_nr_loader = DataLoader(RuleGuidedReviewDataset(val_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, zero_rules=True, seed=SEED), batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
te_nr_loader = DataLoader(RuleGuidedReviewDataset(test_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, zero_rules=True, seed=SEED), batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
gd_nr_loader = DataLoader(RuleGuidedReviewDataset(gold_df, vocab, lexicon=HYBRID_LEXICON, is_train=False, zero_rules=True, seed=SEED), batch_size=128, shuffle=False, collate_fn=collate_rule_guided)

ablation_rows = []
print("\n=== 3) No-Rules vs. With-Rules Ablation (Perceptron & LSTM) ===")
for arch_name, builder, lr_v in [
    ("Perceptron", lambda: _AblationPerceptron(len(vocab)), 3.5e-4),
    ("LSTM",       lambda: RuleGuidedLSTM(len(vocab)), 2.0e-4),
]:
    for mode, (tl, tel, vl, tel_test, gl) in [
        ("With-Rules (Option 1)", (train_loader, train_eval_loader, val_loader, test_loader, gold_loader)),
        ("No-Rules (Zeroed)",     (tr_nr_loader, tr_eval_nr_loader, va_nr_loader, te_nr_loader, gd_nr_loader)),
    ]:
        set_seed(SEED)
        m_ab = builder()
        opt_ab = torch.optim.AdamW(m_ab.parameters(), lr=lr_v, weight_decay=5e-3)
        sch_ab = build_scheduler(opt_ab, kind="warmup_cosine", epochs=15)
        _ = train_rule_model(
            m_ab, f"abl_{arch_name}_{mode[:4]}", opt_ab, scheduler=sch_ab,
            tr_loader=tl, tr_eval_loader=tel, va_loader=vl, epochs=15, patience=4, save_ckpt=False, verbose=False,
        )
        r_te = evaluate_rule_model(m_ab, tel_test)
        r_gd = evaluate_rule_model(m_ab, gl)
        ablation_rows.append({
            "Architecture": arch_name,
            "Feature Mode": mode,
            "In-Dist Test Acc (%)": round(r_te["acc"] * 100.0, 2),
            "In-Dist Test Loss": round(r_te["loss"], 4),
            "Gold-180 Acc (%)": round(r_gd["acc"] * 100.0, 2),
            "Gold-180 Loss": round(r_gd["loss"], 4),
        })

ablation_df = pd.DataFrame(ablation_rows)
display(ablation_df)
```

#### Line-by-Line Walkthrough
- **Lines 5–27 (Diagnostic 1 — Pure-Rule Accuracy, Zero Neural Training):**
  - Predicts `1` if `f["net_score"] >= 0` else `0` directly from `HYBRID_LEXICON + SENTIMENT_KEY_PHRASES` with zero neural weights! Slices accuracy by `Direct`, `Negation`, `EN`, `TL`, and `Taglish`.
- **Lines 30–51 (Diagnostic 2 — Masked Sentence-Overlap Audit):**
  - Splits every review into sentences, replaces `car_model` with `<CAR>` and digits with `<NUM>`, and measures what percentage of unique masked sentences in Val, Test, and Gold-180 also appear verbatim in `train_df`.
- **Lines 54–106 (Diagnostic 3 — No-Rules vs. With-Rules Ablation):**
  - Trains `Perceptron` and `LSTM` identically twice: once with `Option 1` rule features enabled, and once with `zero_rules=True` (both `token_rules` and `review_rules` zeroed out), comparing In-Dist Test and Gold-180 loss & accuracy.

#### What the Actual Results Say
1. **Pure-Rule Accuracy (0 Training):**
   - `Train (7,000)`: `99.47%` | `Val (1,500)`: `97.00%` | `In-Dist Test (1,500)`: `96.27%` (Direct `97.71%`, Negation `92.89%`)
   - **`Gold-180 (Zero-Template)`:** drops sharply to **`75.00%`** (`EN 76.67%`, `TL 70.00%`, `Taglish 78.33%`, `Negation 70.00%`).
   - **What this proves:** Rules alone easily handle template-adjacent reviews (~96%), but hit a hard ceiling at **75%** on real-world zero-template reviews where sentiment comes from context and phrasing rather than fixed dictionary words.
2. **Masked Sentence-Overlap Audit:**
   - `Val (1,500)`: only `20 / 1,471` (**`1.36%` overlap**!)
   - `In-Dist Test (1,500)`: only `22 / 1,517` (**`1.45%` overlap**!)
   - `Gold-180`: `0 / 180` (**`0.00%` overlap**!)
   - **What this proves:** Our source-disjoint split eliminated template leakage (`1.45%` vs. `64.24%` in a naive random split).
3. **No-Rules vs. With-Rules Ablation:**
   - `Perceptron`: Test Acc tied (`96.53%`), **but With-Rules cuts Test Loss nearly in half (`0.1581` vs. `0.2672`)** and improves Gold-180 Loss (`0.5225` vs. `0.5468`).
   - `LSTM`: With-Rules improves **both** In-Dist Test (`96.93%` / `0.1055` loss vs. `96.80%` / `0.1351`) and **Gold-180 Acc (`67.22%` vs. `65.00%`)**!
   - **Takeaway:** Option 1 rule guidance genuinely improves probability calibration and sequence generalization, without creating a destructive shortcut.

---

### Cell 15 & Cell 16 (Code) — Phase 3, Step 2A: Model 0 (`StandaloneRuleBasedClassifier`) & 3-Seed Runner

#### Code (Cell 16)
```python
# ==============================================================================
# PHASE 3, STEP 2A: Model 0 — Standalone Rule-Based Baseline (3 Seeds)
# ==============================================================================
# PURPOSE: Model 0: Rule-based neural baseline using frozen lexicon-weighted embeddings + review rules (zero sequence/CNN layers).
class StandaloneRuleBasedClassifier(nn.Module):
    '''
    [RULE-GUIDED: Model 0 — Standalone Rule-Based Baseline (Zero Sequence/Attention Layers)]
    Uses static lexicon/key-phrase weighted embeddings + 11-dim Rule-Based & Sentiment-Type features.
    '''
    # PURPOSE: Define embedding layer, BatchNorm, and small 2-layer classifier head over static rule features.
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.bn = nn.BatchNorm1d(embed_dim + REVIEW_RULE_DIM)
        self.fc1 = nn.Linear(embed_dim + REVIEW_RULE_DIM, hidden_dim)
        self.drop = nn.Dropout(0.35)
        self.fc_out = nn.Linear(hidden_dim, 2)
        apply_weight_init(self)

    # PURPOSE: Weight detached (frozen) token embeddings by signed rule scores, fuse review rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        w_signed = token_rules[:, :, 0:1] + token_rules[:, :, 1:2]
        emb = self.embedding(input_ids).detach()
        weighted = (emb * w_signed).sum(dim=1) / (w_signed.abs().sum(dim=1) + 1.0)
        # [RULE-GUIDED: Fuse Static Lexicon Pool with 11-dim Rule-Based + Sentiment-Type Vector]
        x = torch.cat([weighted, review_rules], dim=-1)
        x = self.drop(F.relu(self.fc1(self.bn(x))))
        return self.fc_out(x)

# PURPOSE: Train any scratch architecture across 3 random seeds (42, 123, 2026), save the seed-42 checkpoint, and average seed probabilities.
def run_multi_seed_scratch(key: str, disp: str, builder_fn, lr: float, epochs: int = 18, patience: int = 5) -> dict:
    seed_val_probs, seed_test_probs, seed_gold_probs = [], [], []
    seed_test_accs, seed_gold_accs, seed_val_losses, seed_gaps = [], [], [], []
    primary_model, primary_res = None, None

    for s_idx, sd in enumerate(SEED_LIST):
        set_seed(sd)
        m = builder_fn()
        # [SYLLABUS - Week 5: Winning AdamW Optimizer (Selected in Step 1 for Smooth Stability)]
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=5e-3)
        # [SYLLABUS - Week 5: 3-Epoch Linear Warmup + Cosine Annealing Learning Rate Scheduler]
        sched = build_scheduler(opt, kind="warmup_cosine", epochs=epochs, warmup_epochs=3)
        res = train_rule_model(
            m, key, opt, scheduler=sched, epochs=epochs, patience=patience,
            grad_clip=1.0, use_ema=True, ema_decay=0.92, save_ckpt=(s_idx == 0), verbose=(s_idx == 0),
        )
        te_res = evaluate_rule_model(m, test_loader)
        gd_res = evaluate_rule_model(m, gold_loader)
        seed_val_probs.append(res["val_probs"])
        seed_test_probs.append(te_res["probs"])
        seed_gold_probs.append(gd_res["probs"])
        seed_test_accs.append(te_res["acc"] * 100.0)
        seed_gold_accs.append(gd_res["acc"] * 100.0)
        seed_val_losses.append(res["best_val_loss"])
        seed_gaps.append((res["train_acc_at_best"] - res["best_val_acc"]) * 100.0)
        if s_idx == 0:
            primary_model, primary_res = m, res

    print(f"  => [{disp}] 3-Seed Summary | Unseen-v3 Test={np.mean(seed_test_accs):.2f} ± {np.std(seed_test_accs):.2f}% | "
          f"Gold-180={np.mean(seed_gold_accs):.2f} ± {np.std(seed_gold_accs):.2f}% | ValLoss={np.mean(seed_val_losses):.4f}")
    return {
        "model": primary_model,
        "primary_res": primary_res,
        "val_probs": np.mean(seed_val_probs, axis=0),
        "test_probs": np.mean(seed_test_probs, axis=0),
        "gold_probs": np.mean(seed_gold_probs, axis=0),
        "test_acc_mean": float(np.mean(seed_test_accs)),
        "test_acc_std": float(np.std(seed_test_accs)),
        "gold_acc_mean": float(np.mean(seed_gold_accs)),
        "gold_acc_std": float(np.std(seed_gold_accs)),
        "gap_mean": float(np.mean(seed_gaps)),
    }

print("=== Training Model 0: Standalone Rule-Based Baseline (3 Seeds) ===")
trained_bundles = {}
model_display_names = {"model_0_rule_based": "0. Rule-Based Baseline"}
trained_bundles["model_0_rule_based"] = run_multi_seed_scratch(
    "model_0_rule_based", "0. Rule-Based Baseline", lambda: StandaloneRuleBasedClassifier(len(vocab)), lr=3.5e-4, epochs=18, patience=5
)
```

#### Line-by-Line Walkthrough
- **Lines 4–25 (`StandaloneRuleBasedClassifier`):**
  - Deliberately has **zero sequence layers, zero convolutions, and zero attention** — it is our transparent rule-based neural baseline.
  - Line 19: `w_signed = token_rules[:, :, 0:1] + token_rules[:, :, 1:2]` sums each token's signed lexicon + phrase weight.
  - Line 20: `emb = self.embedding(input_ids).detach()` — **`.detach()` freezes the embeddings** so gradients never update word representations!
  - Line 21: `weighted = (emb * w_signed).sum(dim=1) / (w_signed.abs().sum(dim=1) + 1.0)` creates a static lexicon-weighted bag-of-words pool (`64d`).
  - Line 23–25: Concatenates `weighted (64d)` + `review_rules (11d)` → `75d` → `BatchNorm1d → Linear(75→64) → ReLU → Dropout(0.35) → Linear(64→2)`.
- **Lines 27–68 (`run_multi_seed_scratch`):**
  - Loops over `SEED_LIST = [42, 123, 2026]`, training 3 independent instances with `AdamW(weight_decay=5e-3)`, `warmup_cosine` (3-ep warmup), `grad_clip=1.0`, `ModelEMA(decay=0.92)`, `epochs=18, patience=5`.
  - Saves ONLY seed-42 (`s_idx == 0`) checkpoint to disk (`checkpoints_dl_course/<key>.pt`), while averaging softmax probabilities across all 3 seeds (`np.mean(seed_*_probs, axis=0)`) and reporting `mean ± std`!

#### What the Actual Results Say
- **Model 0 (`0. Rule-Based Baseline`):** `Best Ep=18`, `Val=96.93% (Loss=0.1103)`, `Max Val Up-Jump=0.0005` (ultra-smooth!), `Unseen-v3 Test = 96.18 ± 0.03%`, `Gold-180 = 72.22 ± 1.64%` (`74.44%` on seed-42 checkpoint). This sets the exact floor every deep learning architecture must beat!

---

### Cell 17 & Cell 18 (Code) — Phase 3, Step 2B: Defining All 9 Rule-Guided Scratch Deep Learning Architectures

#### Code (Cell 18)
```python
# ==============================================================================
# PHASE 3, STEP 2B: Implement All 9 Rule-Guided Scratch Architectures
# ==============================================================================
# PURPOSE: Average sequence hidden states across non-PAD tokens only so padding never dilutes review representations.
def masked_mean_pool(seq_out: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
    return (seq_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

# PURPOSE: Take the element-wise maximum across non-PAD tokens only (masking <PAD> to -1e4) to capture peak sentiment triggers.
def masked_max_pool(seq_out: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    mask = (input_ids == PAD_IDX).unsqueeze(-1)
    return seq_out.masked_fill(mask, -1e4).max(dim=1).values

# 1. Single-Layer Perceptron
# PURPOSE: Model 1: Single-layer linear Perceptron baseline over mean-pooled embeddings + gated rule features.
class RuleGuidedPerceptron(nn.Module):
    # [SYLLABUS - Week 4: Model 1 — Single-Layer Perceptron (Linear Baseline)]
    # PURPOSE: Define embedding, dropout, GatedRuleFusion, and a single linear classification layer.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.fc_out = nn.Linear(embed_dim + TOKEN_RULE_DIM + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Mean-pool token embeddings + token rules, concatenate gated review rules, and map directly to 2 logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        pooled = masked_mean_pool(x, input_ids)
        # [RULE-GUIDED: Fuse Linear Pooled Embeddings with Gated Rule-Based & Sentiment-Type Features]
        return self.fc_out(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))

# 2. MLP (Hidden Layers + BatchNorm + ReLU + Dropout)
# PURPOSE: Model 2: Multi-Layer Perceptron (128 -> 64 -> 2) with BatchNorm, ReLU, Dropout, and combined mean+max pooling.
class RuleGuidedMLP(nn.Module):
    # [SYLLABUS - Week 4: Model 2 — MLP (Hidden Layers + BatchNorm + ReLU + Dropout)]
    # PURPOSE: Define embedding, GatedRuleFusion, two hidden Linear+BN+Dropout blocks, and final output layer.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        in_dim = (embed_dim + TOKEN_RULE_DIM) * 2 + RULE_PROJ_DIM
        self.fc1 = nn.Linear(in_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.45)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.35)
        self.fc_out = nn.Linear(64, 2)
        apply_weight_init(self)

    # PURPOSE: Concatenate masked mean pool, masked max pool, and gated review rules, then pass through 2 hidden ReLU layers.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        h = torch.cat([masked_mean_pool(x, input_ids), masked_max_pool(x, input_ids), self.rule_fusion(review_rules)], dim=-1)
        h = self.drop1(F.relu(self.bn1(self.fc1(h))))
        h = self.drop2(F.relu(self.bn2(self.fc2(h))))
        return self.fc_out(h)

# 3. 1D CNN (Kernels, Stride, Padding, Pooling, Leaky ReLU + ResNet Skip Connection)
# PURPOSE: Model 3: 1D text CNN with multi-scale kernels (k=3, k=5), LeakyReLU, and a ResNet-style identity skip connection.
class RuleGuidedResNet1DCNN(nn.Module):
    # [SYLLABUS - Week 6: Model 3 — 1D CNN (Kernels, Stride, Padding, Pooling, Leaky ReLU + ResNet Skip Connection)]
    # PURPOSE: Define Conv1d stem, two residual Conv1d+BN layers (k=3 and k=5 with same padding), LeakyReLU, and classifier head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, channels: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        in_ch = embed_dim + TOKEN_RULE_DIM
        self.conv_stem = nn.Conv1d(in_ch, channels, kernel_size=3, stride=1, padding=1)
        self.bn_stem = nn.BatchNorm1d(channels)
        self.conv_res1 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn_res1 = nn.BatchNorm1d(channels)
        self.conv_res2 = nn.Conv1d(channels, channels, kernel_size=5, stride=1, padding=2)
        self.bn_res2 = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU(negative_slope=0.1)
        self.pool_drop = nn.Dropout(0.45)
        self.bn_fuse = nn.BatchNorm1d(channels * 2 + RULE_PROJ_DIM)
        self.fc_out = nn.Linear(channels * 2 + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Apply 1D convolutions + residual skip addition (r + residual), global max+mean pool, fuse review rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1).transpose(1, 2)
        h = self.act(self.bn_stem(self.conv_stem(x)))
        # [SYLLABUS - Week 6: ResNet-Style Skip Connection (Residual Identity Addition)]
        residual = h
        r = self.act(self.bn_res1(self.conv_res1(h)))
        r = self.bn_res2(self.conv_res2(r))
        h_seq = self.act(r + residual).transpose(1, 2)
        fused = torch.cat([masked_max_pool(h_seq, input_ids), masked_mean_pool(h_seq, input_ids), self.rule_fusion(review_rules)], dim=-1)
        return self.fc_out(self.pool_drop(self.act(self.bn_fuse(fused))))

# 4. Basic RNN (tanh Hidden State)
# PURPOSE: Model 4: Vanilla tanh RNN baseline reading token sequences sequentially and extracting the last non-PAD hidden state.
class RuleGuidedBasicRNN(nn.Module):
    # [SYLLABUS - Week 8: Model 4 — Basic RNN (tanh Hidden State, Vanishing-Gradient Baseline)]
    # PURPOSE: Define embedding, vanilla nn.RNN(tanh), BatchNorm, GatedRuleFusion, dropout, and linear head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.rnn = nn.RNN(embed_dim + TOKEN_RULE_DIM, hidden_dim, nonlinearity="tanh", batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Run vanilla RNN, gather the final real token's hidden state using review lengths, fuse rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.rnn(x)
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, out.size(-1))
        last_h = out.gather(1, idx).squeeze(1)
        fused = self.drop(torch.tanh(self.bn(torch.cat([last_h, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)

# 6. GRU (Reset & Update Gates)
# PURPOSE: Model 6: Gated Recurrent Unit (reset + update gates) offering a lighter gated alternative to LSTM.
class RuleGuidedGRU(nn.Module):
    # [SYLLABUS - Week 8: Model 6 — GRU (Reset, Update Gates)]
    # PURPOSE: Define embedding, nn.GRU encoder, BatchNorm, GatedRuleFusion, dropout, and linear output layer.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.gru = nn.GRU(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Encode sequence with GRU, masked-mean-pool hidden states, fuse gated review rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.gru(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)

# 7. Bidirectional LSTM
# PURPOSE: Model 7: Bidirectional LSTM reading reviews both left-to-right and right-to-left to capture surrounding negation/context.
class RuleGuidedBiLSTM(nn.Module):
    # [SYLLABUS - Week 8: Model 7 — Bidirectional LSTM (Forward + Backward Context)]
    # PURPOSE: Define embedding, bidirectional nn.LSTM (96x2=192 dims), BatchNorm, GatedRuleFusion, dropout, and linear head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.bilstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True, bidirectional=True)
        self.bn = nn.BatchNorm1d(hidden_dim * 2 + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim * 2 + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Encode sequence bidirectionally, average non-PAD bidirectional states, fuse review rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.bilstm(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)

# 8. Stacked LSTM (with Recurrent Dropout)
# PURPOSE: Model 8: 2-layer Stacked LSTM with inter-layer recurrent dropout (0.35) for deeper temporal composition.
class RuleGuidedStackedLSTM(nn.Module):
    # [SYLLABUS - Week 8: Model 8 — Stacked Multi-Layer LSTM (with Recurrent Dropout Between Layers)]
    # PURPOSE: Define embedding, 2-layer nn.LSTM with recurrent dropout=0.35, BatchNorm, GatedRuleFusion, and linear head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        # [SYLLABUS - Week 5: Recurrent Dropout (dropout=0.35 Between Stacked LSTM Layers)]
        self.stacked_lstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, num_layers=2, batch_first=True, dropout=0.35)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Pass sequence through 2 stacked LSTM layers, masked-mean-pool top-layer states, fuse rules, and output logits.
    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.stacked_lstm(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)

# 9. Attention-Based BiLSTM
# PURPOSE: Model 9: Bidirectional LSTM with additive Bahdanau self-attention to weight the most informative sentiment words.
class RuleGuidedAttentionBiLSTM(nn.Module):
    # [SYLLABUS - Week 8: Model 9 — Attention-Based RNN/LSTM (Additive Self-Attention Over Sentiment Words)]
    # PURPOSE: Define BiLSTM encoder, attention projection/vector layers, BatchNorm, GatedRuleFusion, dropout, and linear head.
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96, attn_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.bilstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_proj = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_vec = nn.Linear(attn_dim, 1, bias=False)
        self.bn = nn.BatchNorm1d(hidden_dim * 2 + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim * 2 + RULE_PROJ_DIM, 2)
        apply_weight_init(self)

    # PURPOSE: Compute softmax attention weights over BiLSTM states to form a context vector, fuse rules, and optionally return attention weights.
    def forward(self, input_ids, lengths, token_rules, review_rules, return_attention: bool = False):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        h, _ = self.bilstm(x)
        scores = self.attn_vec(torch.tanh(self.attn_proj(h))).squeeze(-1).masked_fill(input_ids == PAD_IDX, -1e9)
        alpha = torch.softmax(scores, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)
        fused = self.drop(F.relu(self.bn(torch.cat([context, self.rule_fusion(review_rules)], dim=-1))))
        logits = self.fc_out(fused)
        return (logits, alpha) if return_attention else logits

SCRATCH_SPECS = [
    ("model_1_perceptron",       "1. Single-Layer Perceptron", lambda v: RuleGuidedPerceptron(v),       3.5e-4),
    ("model_2_mlp",              "2. MLP (ReLU+BN+Drop)",      lambda v: RuleGuidedMLP(v),              2.5e-4),
    ("model_3_resnet_1d_cnn",    "3. 1D CNN + ResNet Skip",    lambda v: RuleGuidedResNet1DCNN(v),      2.5e-4),
    ("model_4_basic_rnn",        "4. Basic RNN (tanh)",        lambda v: RuleGuidedBasicRNN(v),         2.0e-4),
    ("model_5_lstm",             "5. LSTM",                    lambda v: RuleGuidedLSTM(v),             2.0e-4),
    ("model_6_gru",              "6. GRU",                     lambda v: RuleGuidedGRU(v),              2.0e-4),
    ("model_7_bilstm",           "7. Bidirectional LSTM",      lambda v: RuleGuidedBiLSTM(v),           2.0e-4),
    ("model_8_stacked_lstm",     "8. Stacked LSTM",            lambda v: RuleGuidedStackedLSTM(v),      2.0e-4),
    ("model_9_attention_bilstm", "9. Attention BiLSTM",        lambda v: RuleGuidedAttentionBiLSTM(v),  2.0e-4),
]

sb = next(iter(val_loader))
for key, disp, fn, _ in SCRATCH_SPECS:
    m_tmp = fn(len(vocab)).to(DEVICE).eval()
    with torch.no_grad():
        out_tmp = m_tmp(sb["input_ids"].to(DEVICE), sb["lengths"].to(DEVICE), sb["token_rules"].to(DEVICE), sb["review_rules"].to(DEVICE))
    assert out_tmp.shape == (sb["labels"].size(0), 2), f"Shape mismatch in {key}"
print("All 9 Rule-Guided Scratch Architectures passed forward-pass shape smoke test!")
```

Every model below takes `(input_ids, lengths, token_rules, review_rules)`, embeds tokens to `128d`, appends scaled/dropped `token_rules (4d)` → `(B, L, 132)`, processes text with its distinct architectural inductive bias, and fuses the result with `GatedRuleFusion(review_rules) (16d)`.

| Model | Class & Lines | Core Mechanism & Tensor Flow | Architectural Strength / Weakness |
| :--- | :--- | :--- | :--- |
| **1. Single-Layer Perceptron** | `RuleGuidedPerceptron` (L13–28) | `masked_mean_pool(x)` `(B,132)` + `rule (16)` → `Linear(148→2)` | Pure linear bag-of-words baseline. Zero word-order awareness, so immune to complex overfitting on tiny data, but cannot model `"not good"` vs `"good"`. |
| **2. MLP** | `RuleGuidedMLP` (L31–54) | Concatenates **`mean_pool (132)` + `max_pool (132)`** + `rule (16)` = `280d` → `FC(280→128)+BN+ReLU+Drop(0.45)` → `FC(128→64)+BN+ReLU+Drop(0.35)` → `FC(64→2)` | Non-linear feature interactions + max-pooling picks up peak sentiment triggers, still order-agnostic. |
| **3. 1D CNN + ResNet Skip** | `RuleGuidedResNet1DCNN` (L57–87) | Transposes to `(B, 132, L)` → `Conv1d(k=3)` stem → **Residual block**: `Conv1d(k=3) → LeakyReLU(0.1) → Conv1d(k=5)` + **`residual` identity skip (`r + residual`)** → `max+mean pool (256)` + `rule (16)` → `FC(272→2)` | Captures local 3-gram & 5-gram phrases (`"not worth it"`, `"hindi maganda"`). Skip connection prevents vanishing gradients and stabilizes training (`Max Up-Jump = 0.0000`). |
| **4. Basic RNN (`tanh`)** | `RuleGuidedBasicRNN` (L90–110) | `nn.RNN(132→128, tanh)` → **`out.gather(1, lengths-1)`** extracts true last non-pad hidden state → `cat(128+16)` → `BN → tanh → Drop → FC(144→2)` | Sequential baseline vulnerable to vanishing gradients over long reviews; yet surprisingly well-calibrated (`ValLoss = 0.0817`), earning `0.221` weight in Ensemble B! |
| **5. LSTM** | `RuleGuidedLSTM` (Cell 12, L7–34) | Single-layer `nn.LSTM(132→128)` with forget/input/output gates → `masked_mean_pool (128)` + `rule (16)` → `BN → ReLU → Drop → FC(144→2)` | Solves Basic RNN vanishing gradients via additive cell state $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$. |
| **6. GRU** | `RuleGuidedGRU` (L113–132) | `nn.GRU(132→128)` (reset + update gates, ~25% fewer params than LSTM) → `masked_mean_pool (128)` + `rule (16)` → `FC(144→2)` | Faster & lighter gated recurrence; early-stopped at Epoch 8 (`ValLoss=0.1736`), showing slightly higher sensitivity to batch variance. |
| **7. Bidirectional LSTM** | `RuleGuidedBiLSTM` (L135–154) | Bidirectional `nn.LSTM(132→96×2=192)` reading forward + backward simultaneously → `masked_mean_pool (192)` + `rule (16)` → `FC(208→2)` | Sees both left context (`"hindi"`) and right context (`"sulit"`) at every word position! |
| **8. Stacked LSTM** | `RuleGuidedStackedLSTM` (L157–177) | 2-layer `nn.LSTM(132→96, num_layers=2, dropout=0.35)` with recurrent inter-layer dropout → `masked_mean_pool (96)` + `rule (16)` → `FC(112→2)` | Deeper hierarchical temporal composition; slightly harder to optimize from scratch on 7k samples than single-layer BiLSTM. |
| **9. Attention BiLSTM** | `RuleGuidedAttentionBiLSTM` (L180–204) | `BiLSTM (192)` → **Additive Bahdanau Self-Attention**: $e_t = v^\top \tanh(W h_t)$, pad positions masked to `-1e9`, $\alpha = \text{softmax}(e)$, context $c = \sum_t \alpha_t h_t$ (`torch.bmm`) → `cat(192+16)` → `FC(208→2)` | Focuses dynamically on the highest-impact words (and returns `alpha` for interpretability!). Highest in-distribution scratch accuracy (`98.13%`), **but reveals a classic deep-learning lesson on Gold-180** (see below!). |

- **Lines 218–224 (Smoke Test):** Passes a real validation batch through all 9 models in `eval()` mode, asserting every output has exact shape `(B, 2)` before committing to multi-seed training.

---

### Cell 19 & Cell 20 (Code) — Phase 3, Step 2C: 3-Seed Training, Smoothness Audit & Attention Visualization

#### Code (Cell 20)
```python
# CELL PURPOSE: Train Models 1-9 across 3 seeds each (27 runs), audit curve smoothness, plot the 20-axis learning curve grid, and visualize Attention BiLSTM word weights.
# ==============================================================================
# PHASE 3, STEP 2C: 3-Seed Training of Models 1-9 + Clean Learning Curves
# ==============================================================================
for key, disp, fn, lr_use in SCRATCH_SPECS:
    print(f"\n=== Training {disp} ({key}) — 3 Seeds {SEED_LIST} (Warmup+Cosine LR={lr_use:.1e} + EMA) ===")
    model_display_names[key] = disp
    trained_bundles[key] = run_multi_seed_scratch(key, disp, lambda f=fn: f(len(vocab)), lr=lr_use, epochs=18, patience=5)

# Smoothness & Healthy Learning Curve Gate Audit Table across Models 0-9
all_10_keys = ["model_0_rule_based"] + [k for k, _, _, _ in SCRATCH_SPECS]
smooth_rows = []
for k in all_10_keys:
    pr = trained_bundles[k]["primary_res"]
    h = pr["history"]
    ep0_acc = h["val_acc"][0] * 100.0
    ep0_loss = h["val_loss"][0]
    ep1_loss = h["val_loss"][1] if len(h["val_loss"]) > 1 else ep0_loss
    smooth_rows.append({
        "Model": model_display_names[k],
        "Ep0 Loss": round(ep0_loss, 4),
        "Ep0 Acc (%)": round(ep0_acc, 2),
        "Ep1 Loss": round(ep1_loss, 4),
        "Best Ep": pr["best_epoch"],
        "Train Loss @ Best": round(pr["train_loss_at_best"], 4),
        "Val Loss @ Best": round(pr["best_val_loss"], 4),
        "Max Val Up-Jump": round(pr["max_val_up_jump"], 4),
        "Val Acc @ Best (%)": round(pr["best_val_acc"] * 100.0, 2),
        "Stability": "SMOOTH" if pr["max_val_up_jump"] <= 0.020 else "MILD_JITTER",
    })
print("\n=== Healthy Learning Curve & Smoothness Audit (Models 0-9, Source-Disjoint + OOF + EMA) ===")
display(pd.DataFrame(smooth_rows))

# Plot PAIRED Loss vs. Epochs (Left) AND Accuracy vs. Epochs (Right) for EVERY Model (Models 0-9)
fig, axes = plt.subplots(len(all_10_keys), 2, figsize=(15.5, 29.0))
for row_i, k in enumerate(all_10_keys):
    disp = model_display_names[k]
    p_res = trained_bundles[k]["primary_res"]
    h = p_res["history"]
    best_ep = p_res["best_epoch"]
    b_idx = h["epoch"].index(best_ep)
    b_vl = h["val_loss"][b_idx]
    b_va = h["val_acc"][b_idx] * 100.0
    g_mean = trained_bundles[k]["gold_acc_mean"]

    # Left subplot: Loss Curve (Train vs. Val, Unsmoothed CE from Epoch 0)
    ax_l = axes[row_i, 0]
    ax_l.plot(h["epoch"], h["train_loss"], "o-", color="#2563eb", linewidth=2.0, markersize=4.0, label="Train Loss (Eval CE)")
    ax_l.plot(h["epoch"], h["val_loss"], "s--", color="#dc2626", linewidth=2.0, markersize=4.0, label="Val Loss (Eval CE)")
    ax_l.axvline(best_ep, color="#16a34a", linestyle=":", linewidth=1.6)
    ax_l.scatter([best_ep], [b_vl], color="#facc15", edgecolor="#0f172a", s=110, marker="*", zorder=6, label=f"Best Ep {best_ep} (Val {b_vl:.4f})")
    ax_l.set_title(f"{disp} — Loss Learning Curve", fontweight="bold", fontsize=10.0)
    ax_l.set_xlabel("Epoch (0 = Pre-Training Init)")
    ax_l.set_ylabel("Unsmoothed CE Loss")
    ax_l.set_ylim(bottom=0.0)
    ax_l.legend(loc="upper right", fontsize=8.0)

    # Right subplot: Accuracy Learning Curve (Train vs. Val from Epoch 0)
    ax_a = axes[row_i, 1]
    ax_a.plot(h["epoch"], [a * 100.0 for a in h["train_acc"]], "o-", color="#2563eb", linewidth=2.0, markersize=4.0, label="Train Acc (%)")
    ax_a.plot(h["epoch"], [a * 100.0 for a in h["val_acc"]], "s--", color="#16a34a", linewidth=2.0, markersize=4.0, label="Val Acc (%)")
    ax_a.axvline(best_ep, color="#0f172a", linestyle=":", linewidth=1.5)
    ax_a.scatter([best_ep], [b_va], color="#facc15", edgecolor="#0f172a", s=110, marker="*", zorder=6, label=f"Best Ep {best_ep} (Val {b_va:.2f}% | Gold {g_mean:.1f}%)")
    ax_a.set_title(f"{disp} — Accuracy Learning Curve", fontweight="bold", fontsize=10.0)
    ax_a.set_xlabel("Epoch (0 = Pre-Training Init)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_ylim(45.0, 102.0)
    ax_a.legend(loc="lower right", fontsize=8.0)

plt.suptitle("Phase 3 Step 2: Paired Loss & Accuracy Learning Curves (Models 0–9 | Source-Disjoint + OOF + Warmup+Cosine + EMA)", fontsize=13.0, fontweight="bold", y=1.003)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_models_0_to_9_loss_and_acc_curves.png", dpi=120, bbox_inches="tight")
plt.show()

# Attention-BiLSTM Word-Weight Visualization on Zero-Template Gold-180 Samples
attn_model = trained_bundles["model_9_attention_bilstm"]["model"].to(DEVICE).eval()
fig, axes = plt.subplots(3, 1, figsize=(15.5, 7.2))
for row_i, lang in enumerate(["english", "tagalog", "taglish"]):
    g_cand = gold_df[(gold_df["language"] == lang) & (gold_df["review_style"].str.contains("negation|concessive"))]
    s_idx = g_cand.index[0]
    txt = gold_df.loc[s_idx, "review_text"]
    true_sent = gold_df.loc[s_idx, "sentiment"]
    toks = preprocess_and_tokenize(txt)[:24]
    feat = extract_rule_and_sentiment_features(txt, toks)
    ids_t = torch.tensor([vocab.encode_tokens(toks, MAX_LEN)], dtype=torch.long, device=DEVICE)
    len_t = torch.tensor([len(toks)], dtype=torch.long, device=DEVICE)
    tr_t = torch.tensor([feat["token_rules"][: len(toks)]], dtype=torch.float32, device=DEVICE)
    rr_t = torch.tensor([feat["review_rule_vec"]], dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        lg, alpha = attn_model(ids_t, len_t, tr_t, rr_t, return_attention=True)
        prob_pos = float(torch.softmax(lg, dim=-1)[0, 1].item())
    w_np = alpha[0, : len(toks)].cpu().numpy()
    axes[row_i].bar(range(len(toks)), w_np, color="#2563eb", alpha=0.85, edgecolor="#0f172a")
    axes[row_i].set_xticks(range(len(toks)))
    axes[row_i].set_xticklabels(toks, rotation=32, ha="right", fontsize=8.5)
    axes[row_i].set_ylabel("Attn Weight")
    axes[row_i].set_title(f"Attention-BiLSTM on Zero-Template Gold ({lang.title()}) | True={true_sent} | P(Pos)={prob_pos:.3f} | RuleType={feat['sentiment_type']}", fontweight="bold", fontsize=9.8)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_attention_bilstm_word_weights.png", dpi=120, bbox_inches="tight")
plt.show()
```

#### Visual Output
![Models 0 to 9 Loss and Accuracy Learning Curves](learning_curves/04_models_0_to_9_loss_and_acc_curves.png)
![Attention BiLSTM Word Weights on Gold-180 Reviews](learning_curves/05_attention_bilstm_word_weights.png)

#### Line-by-Line Walkthrough
- **Lines 4–7:** Trains Models 1–9 across `[42, 123, 2026]` (`27` training runs total) using `AdamW + warmup_cosine + EMA`. Notice LRs are architecture-tuned: linear `Perceptron` uses `3.5e-4`, `MLP`/`CNN` use `2.5e-4`, and recurrent `RNN`/`LSTM`/`GRU`/`BiLSTM` use `2.0e-4` (RNNs need slightly gentler LRs to avoid gradient spikes).
- **Lines 10–31 (Healthy Learning Curve & Smoothness Audit):** Logs `Ep0 Loss` (~`0.693`), `Ep0 Acc` (~`50%`), `Best Ep`, `Train Loss @ Best`, `Val Loss @ Best`, and `Max Val Up-Jump` (`SMOOTH` if `<= 0.020`).
- **Lines 34–72 (20-Axis Paired Loss & Accuracy Grid):** Plots Train vs. Val Loss (left) and Accuracy (right) for **every single model 0–9** with `Best Ep ★` stars to [`learning_curves/04_models_0_to_9_loss_and_acc_curves.png`](learning_curves/04_models_0_to_9_loss_and_acc_curves.png).
- **Lines 75–99 (Attention Word-Weight Plot):** Extracts `alpha` weights from `Model 9 (Attention BiLSTM)` on 3 real Gold-180 negation/concessive reviews (EN, TL, Taglish) and saves bar charts to [`learning_curves/05_attention_bilstm_word_weights.png`](learning_curves/05_attention_bilstm_word_weights.png).

#### What the Actual Results Say (A Huge Deep-Learning Insight!)
- **Learning Curve Health:** Models 0, 1, 2, 3 had `Max Val Up-Jump = 0.0000–0.0005` (perfect monotonic descent!); Models 4–5 had `0.007–0.018` (`SMOOTH`).
- **The Capacity vs. Domain-Shift Paradox (In-Dist vs. Gold-180):**
  - Look at `Model 9 (Attention BiLSTM)` and `Model 7 (BiLSTM)`: on **Unseen-v3 Test**, they dominate all scratch models (**`98.02%`** and **`97.69%`**!).
  - Yet on **Zero-Template Gold-180**, they drop to **`52.96%`** and **`56.11%`**, *below* the humble `Perceptron` (`74.26%`) and `Rule-Based Baseline` (`72.22%`)!
  - **Why?** Because scratch models only ever see `3,549` words from 7,000 car reviews! High-capacity BiLSTM + Attention can memorize subtle dataset-specific syntactic patterns that excel on `generated_v3` (`98.13%`), but when hit by completely unseen zero-template vocabulary & phrasing in Gold-180, those memorized sequence patterns misfire, whereas simpler linear/lexicon models rely on individual polarity words (`74%`).
  - **This is precisely why Pretrained Transformers (Models 10, 11, 12) are essential!** Pretraining on billions of tokens gives them general world + linguistic semantics that scratch models cannot learn from 7,000 rows alone.

---

### Cell 21 & Cell 22 (Code) — Phase 3, Step 3: Model 10 (`xlm-roberta-base`, Smooth Regularized Two-Stage Transfer Learning)

#### Code (Cell 22)
```python
# ==============================================================================
# PHASE 3, STEP 3 (WEEK 7): Two-Stage Transfer Learning (xlm-roberta-base)
# Smooth Warmup + Cosine Decay + Differential LR + Half-Epoch Eval Logging
# ==============================================================================
from transformers import AutoConfig, get_cosine_schedule_with_warmup

XLMR_MODEL_NAME = "xlm-roberta-base"
xlmr_tokenizer = AutoTokenizer.from_pretrained(XLMR_MODEL_NAME)

# PURPOSE: PyTorch Dataset that tokenizes raw trilingual review text with XLM-RoBERTa's multilingual SentencePiece tokenizer.
class XLMRReviewDataset(Dataset):
    # PURPOSE: Batch-tokenize all raw review strings once (padded/truncated to max_length=128) and store labels.
    def __init__(self, df_split: pd.DataFrame, max_length: int = 128):
        enc = xlmr_tokenizer(
            df_split["review_text"].tolist(), truncation=True, max_length=max_length, padding="max_length", return_tensors="pt"
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(df_split["label"].astype(int).tolist(), dtype=torch.long)

    # PURPOSE: Return the number of tokenized reviews in this XLM-R split.
    def __len__(self) -> int:
        return len(self.labels)

    # PURPOSE: Return input_ids, attention_mask, and label tensors for one review.
    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx], "labels": self.labels[idx]}

xlmr_train_ds = XLMRReviewDataset(train_df)
xlmr_train_loader = DataLoader(xlmr_train_ds, batch_size=32, shuffle=True)
xlmr_train_eval_loader = DataLoader(xlmr_train_ds, batch_size=64, shuffle=False)
xlmr_val_loader = DataLoader(XLMRReviewDataset(val_df), batch_size=64, shuffle=False)
xlmr_test_loader = DataLoader(XLMRReviewDataset(test_df), batch_size=64, shuffle=False)
xlmr_gold_loader = DataLoader(XLMRReviewDataset(gold_df), batch_size=64, shuffle=False)

# PURPOSE: Evaluate XLM-R in eval() mode using bfloat16 autocast and return FP32 unsmoothed CE loss, accuracy, macro-F1, and softmax probs.
@torch.no_grad()
def evaluate_xlmr(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    total_loss, total_n = 0.0, 0
    probs_all, preds_all, labels_all = [], [], []
    for b in loader:
        ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits
        loss = CRITERION_EVAL(logits.float(), y)
        probs = torch.softmax(logits.float(), dim=-1)
        bsz = y.size(0)
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        probs_all.append(probs.cpu().numpy())
        preds_all.append(probs.argmax(dim=-1).cpu().numpy())
        labels_all.append(y.cpu().numpy())
    y_prob = np.concatenate(probs_all, axis=0)
    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(labels_all, axis=0)
    return {"loss": total_loss / max(total_n, 1), "acc": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro"), "probs": y_prob, "preds": y_pred, "labels": y_true}

# PURPOSE: Run 2-stage XLM-R transfer learning: Stage 3A frozen feature extraction -> Stage 3B top-4 unfreeze with differential LR, warmup+cosine, and half-epoch eval.
def train_two_stage_xlmr(tr_l: DataLoader, tr_ev_l: DataLoader, va_l: DataLoader, save_path: Path | None = None, verbose: bool = True):
    set_seed(SEED)
    xlmr_cfg = AutoConfig.from_pretrained(
        XLMR_MODEL_NAME,
        num_labels=2,
        hidden_dropout_prob=0.15,
        attention_probs_dropout_prob=0.15,
        classifier_dropout=0.25,
    )
    model_x = AutoModelForSequenceClassification.from_pretrained(XLMR_MODEL_NAME, config=xlmr_cfg).to(DEVICE)
    hist = {"stage": [], "epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # PURPOSE: Record and print half-epoch train/val loss & accuracy metrics into the smooth learning history dict.
    def _log(stage_name: str, ep_f: float, tr_ev: dict, va_ev: dict, mark: str = ""):
        hist["stage"].append(stage_name)
        hist["epoch"].append(round(float(ep_f), 2))
        hist["train_loss"].append(tr_ev["loss"])
        hist["val_loss"].append(va_ev["loss"])
        hist["train_acc"].append(tr_ev["acc"])
        hist["val_acc"].append(va_ev["acc"])
        if verbose:
            print(f"  [{stage_name:11s}] Ep {ep_f:4.1f} | tr_loss={tr_ev['loss']:.4f} tr_acc={100*tr_ev['acc']:.2f}% | val_loss={va_ev['loss']:.4f} val_acc={100*va_ev['acc']:.2f}% {mark}")

    _log("Init", 0.0, evaluate_xlmr(model_x, tr_ev_l), evaluate_xlmr(model_x, va_l))

    # [SYLLABUS - Week 7: Transfer Learning Stage 1 — Frozen Pretrained Base + Step Warmup]
    for p in model_x.roberta.parameters():
        p.requires_grad = False
    for p in model_x.classifier.parameters():
        p.requires_grad = True
    steps_per_ep = len(tr_l)
    half_step = steps_per_ep // 2
    opt_s1 = torch.optim.AdamW(model_x.classifier.parameters(), lr=3e-4, weight_decay=0.02)
    sched_s1 = get_cosine_schedule_with_warmup(opt_s1, num_warmup_steps=int(0.15 * steps_per_ep * 3), num_training_steps=steps_per_ep * 3)
    if verbose:
        print("=== Sub-Stage 3A (Frozen, Step Warmup 15% + Cosine, lr=3e-4) ===")
    for ep in range(1, 4):
        model_x.train()
        for step_i, b in enumerate(tr_l, 1):
            ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            opt_s1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                loss = CRITERION_TRAIN(model_x(input_ids=ids, attention_mask=mask).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_x.parameters(), 1.0)
            opt_s1.step()
            sched_s1.step()
            if step_i == half_step:
                _log("S1_Frozen", ep - 0.5, evaluate_xlmr(model_x, tr_ev_l), evaluate_xlmr(model_x, va_l))
                model_x.train()
        _log("S1_Frozen", float(ep), evaluate_xlmr(model_x, tr_ev_l), evaluate_xlmr(model_x, va_l))

    # [SYLLABUS - Week 7: Transfer Learning Stage 2 — Top-4 Unfreeze + Differential LR + 20% Warmup]
    top_params = []
    for layer_idx in range(8, 12):
        for p in model_x.roberta.encoder.layer[layer_idx].parameters():
            p.requires_grad = True
            top_params.append(p)
    opt_s2 = torch.optim.AdamW([
        {"params": top_params, "lr": 8e-6, "weight_decay": 0.03},
        {"params": list(model_x.classifier.parameters()), "lr": 5e-5, "weight_decay": 0.02},
    ])
    sched_s2 = get_cosine_schedule_with_warmup(opt_s2, num_warmup_steps=int(0.20 * steps_per_ep * 5), num_training_steps=steps_per_ep * 5)
    stopper_x = EarlyStopping(patience=4)
    if verbose:
        print("=== Sub-Stage 3B (Top-4 Unfrozen, Step Warmup 20% + Cosine, diff LR 8e-6 / 5e-5) ===")
    for ep_rel in range(1, 6):
        ep_abs = 3 + ep_rel
        model_x.train()
        for step_i, b in enumerate(tr_l, 1):
            ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            opt_s2.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                loss = CRITERION_TRAIN(model_x(input_ids=ids, attention_mask=mask).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_x.parameters(), 1.0)
            opt_s2.step()
            sched_s2.step()
            if step_i == half_step:
                tr_ev, va_ev = evaluate_xlmr(model_x, tr_ev_l), evaluate_xlmr(model_x, va_l)
                imp = stopper_x.step(va_ev["loss"], model_x, ep_abs - 0.5)
                _log("S2_Unfrozen", ep_abs - 0.5, tr_ev, va_ev, "*" if imp else "")
                if stopper_x.should_stop:
                    break
                model_x.train()
        if stopper_x.should_stop:
            break
        tr_ev, va_ev = evaluate_xlmr(model_x, tr_ev_l), evaluate_xlmr(model_x, va_l)
        imp = stopper_x.step(va_ev["loss"], model_x, float(ep_abs))
        _log("S2_Unfrozen", float(ep_abs), tr_ev, va_ev, "*" if imp else "")
        if stopper_x.should_stop:
            break

    if stopper_x.best_state is not None:
        model_x.load_state_dict(stopper_x.best_state)
    if save_path is not None:
        torch.save(model_x.state_dict(), save_path)
    return model_x, hist, stopper_x.best_epoch

xlmr_ckpt = CKPT_DIR / "model_10_xlmr_transfer.pt"
model_xlmr, xlmr_hist, xlmr_best_ep = train_two_stage_xlmr(xlmr_train_loader, xlmr_train_eval_loader, xlmr_val_loader, save_path=xlmr_ckpt, verbose=True)

xlmr_val_res = evaluate_xlmr(model_xlmr, xlmr_val_loader)
xlmr_test_res = evaluate_xlmr(model_xlmr, xlmr_test_loader)
xlmr_gold_res = evaluate_xlmr(model_xlmr, xlmr_gold_loader)
print(f"\n=> [10. XLM-R Transfer] BestEp={xlmr_best_ep:.1f} | Val={xlmr_val_res['acc']*100:.2f}% | In-Dist Test={xlmr_test_res['acc']*100:.2f}% | Gold-180={xlmr_gold_res['acc']*100:.2f}% | ValLoss={xlmr_val_res['loss']:.4f}")

model_display_names["model_10_xlmr_transfer"] = "10. XLM-R Transfer (2-Stage)"
trained_bundles["model_10_xlmr_transfer"] = {
    "model": model_xlmr,
    "val_probs": xlmr_val_res["probs"],
    "test_probs": xlmr_test_res["probs"],
    "gold_probs": xlmr_gold_res["probs"],
    "test_acc_mean": xlmr_test_res["acc"] * 100.0,
    "test_acc_std": 0.0,
    "gold_acc_mean": xlmr_gold_res["acc"] * 100.0,
    "gold_acc_std": 0.0,
    "history": xlmr_hist,
}

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
ep_x = xlmr_hist["epoch"]
bi = ep_x.index(xlmr_best_ep)
axes[0].plot(ep_x, xlmr_hist["train_loss"], "o-", color="#2563eb", linewidth=2.0, markersize=5, label="Train CE (Eval Mode)")
axes[0].plot(ep_x, xlmr_hist["val_loss"], "s--", color="#dc2626", linewidth=2.0, markersize=5, label="Val CE (Eval Mode)")
axes[0].axvline(3.0, color="#64748b", linestyle="-.", linewidth=1.6, label="Stage 3A -> 3B Unfreeze (Ep 3.0)")
axes[0].scatter([xlmr_best_ep], [xlmr_hist["val_loss"][bi]], marker="*", s=220, color="#f59e0b", edgecolor="#0f172a", zorder=5,
                label=f"Best Ep {xlmr_best_ep:.1f} (Val {xlmr_hist['val_loss'][bi]:.4f})")
axes[0].set_title("10. XLM-R Transfer (2-Stage Warmup+Cosine): Loss Curve", fontweight="bold")
axes[0].set_xlabel("Epoch (Half-Epoch Eval Checkpoints)")
axes[0].set_ylabel("Unsmoothed CE Loss")
axes[0].legend(fontsize=8.5)

axes[1].plot(ep_x, [a * 100 for a in xlmr_hist["train_acc"]], "o-", color="#2563eb", linewidth=2.0, markersize=5, label="Train Acc (Eval Mode)")
axes[1].plot(ep_x, [a * 100 for a in xlmr_hist["val_acc"]], "s--", color="#16a34a", linewidth=2.0, markersize=5, label="Val Acc (Eval Mode)")
axes[1].axvline(3.0, color="#64748b", linestyle="-.", linewidth=1.6, label="Stage 3A -> 3B Unfreeze (Ep 3.0)")
axes[1].scatter([xlmr_best_ep], [xlmr_hist["val_acc"][bi] * 100], marker="*", s=220, color="#f59e0b", edgecolor="#0f172a", zorder=5,
                label=f"Best Ep {xlmr_best_ep:.1f} (Val {xlmr_hist['val_acc'][bi]*100:.2f}% | Gold {xlmr_gold_res['acc']*100:.1f}%)")
axes[1].set_title("10. XLM-R Transfer (2-Stage Warmup+Cosine): Accuracy Curve", fontweight="bold")
axes[1].set_xlabel("Epoch (Half-Epoch Eval Checkpoints)")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(fontsize=8.5)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_xlmr_2stage_loss_and_acc_curves.png", dpi=120, bbox_inches="tight")
plt.show()
```

#### Visual Output
![Model 10 XLM-R Two-Stage Learning Curves](learning_curves/06_xlmr_2stage_loss_and_acc_curves.png)

#### Line-by-Line Walkthrough
- **Lines 7–30 (`XLMRReviewDataset` & DataLoaders):**
  - Uses HuggingFace's SentencePiece multilingual tokenizer (`xlm-roberta-base`, `250,002` subword vocab covering 100 languages including both English and Tagalog natively!).
  - Tokenizes **raw, uncleaned review text** (`truncation=True, max_length=128, padding="max_length"`). Why raw text? Pretrained Transformers rely on capitalization, punctuation (`!`, `,`, `—`), and subword morphology that regex cleaning would strip away!
  - Uses `batch_size=32` for training (fits comfortably in 7.58 GB VRAM alongside `bfloat16` autocast) and `64` for eval.
- **Lines 33–52 (`evaluate_xlmr`):** Runs `torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE)` for fast `bfloat16` forward passes, then casts `logits.float()` back to FP32 before computing `CRITERION_EVAL` and `softmax` for numerical precision.
- **Lines 54–144 (`train_two_stage_xlmr` — Our Smoothed & Regularized Upgrade!):**
  - **Lines 56–63 (Dropout Regularization on `AutoConfig`):** Sets `hidden_dropout_prob=0.15`, `attention_probs_dropout_prob=0.15`, and `classifier_dropout=0.25` (up from default `0.10`). Why? Earlier with default `0.10` dropout and un-warmed `lr=2e-5`, XLM-R memorized training data to `99.97%` by Epoch 5 and its validation loss began rebounding at Epoch 8.
  - **Lines 76–98 (Sub-Stage 3A — Frozen Feature Extraction, Epochs 0 → 3):**
    - Freezes all `model_x.roberta.parameters()` (`0.21%` trainable — only the `592K`-param classification head trains!).
    - Uses `AdamW(lr=3e-4, weight_decay=0.02)` with **step-level `get_cosine_schedule_with_warmup(warmup=15%)`** — stepped after every mini-batch (not once per epoch!). This warms up the randomly initialized head smoothly without distorting the pretrained encoder.
    - Evaluates cleanly in `model.eval()` mode every **half epoch (`0.5, 1.0, 1.5, 2.0, 2.5, 3.0`)**.
  - **Lines 100–139 (Sub-Stage 3B — Partial Unfreeze Top-4 Layers, Epochs 3 → 8):**
    - Unfreezes ONLY `model_x.roberta.encoder.layer[8..11]` (`10.41%` of params = `28.9M`), keeping bottom layers `0..7` (universal multilingual syntax/morphology) frozen to prevent catastrophic forgetting!
    - **Differential Learning Rates (Lines 106–109):** Top-4 encoder layers get a gentle **`lr=8e-6, weight_decay=0.03`**, while the classification head gets **`lr=5e-5, weight_decay=0.02`**, both driven by **step-level `20%` linear warmup + cosine decay**.
    - `EarlyStopping(patience=4)` checks every `0.5` epoch (2 full epochs of patience), restoring the best validation-loss checkpoint and saving to `checkpoints_dl_course/model_10_xlmr_transfer.pt`.
- **Lines 164–191:** Plots the half-epoch Loss & Accuracy curves with a `Best Ep 6.0 ★` star marker to [`learning_curves/06_xlmr_2stage_loss_and_acc_curves.png`](learning_curves/06_xlmr_2stage_loss_and_acc_curves.png).

#### What the Actual Results Say
- **Learning Curve Trajectory (Smooth, Textbook Convergence):**
  - `Ep 0.0`: `tr_loss=0.7084 / val_loss=0.7082` (`50.00%` acc)
  - `Stage 3A (Ep 0.5 → 3.0)`: Smoothly climbs `65.5% → 67.9% → 72.5% → 87.8%` (`val_loss 0.671 → 0.588`).
  - `Stage 3B (Ep 3.5 → 6.0 ★)`: Smooth multi-point exponential decay `val_loss 0.2519 → 0.1102 → 0.0708 → 0.0685 → 0.0621 ★` (`val_acc 92.53% → 96.27% → 97.80% → 98.20% → 98.33% ★`), with Train Acc (`98.86%`) and Val Acc (`98.33%`) staying tightly coupled (zero overfitting rebound through Ep 8.0!).
- **Benchmark Scores:** `Val = 98.33%`, `Unseen-v3 Test = 98.20%`, **`Gold-180 = 87.22%`** (**EN `93.3%` / TL `83.3%` (+3.3% gain over unsmoothed run!) / Taglish `85.0%`**).
- **Hidden Bonus of Better Calibration:** Because XLM-R no longer overfits to `99.97%` train acc with extreme logits, its predicted probabilities are much better calibrated — which later caused **Ensemble B** to jump to an all-time high of **`88.33%` on Gold-180**!

---

### Cell 23 & Cell 24 (Code) — Phase 3, Step 3B: Model 11 (`XLNet-Base` English Baseline) & Model 12 (`scaredmeow/xlnet-tagalog-base`)

#### Code (Cell 24)
```python
# ==============================================================================
# PHASE 3, STEP 3B: Two-Stage Transfer Learning — XLNet-Base & XLNet-Tagalog
# (Standalone-Safe & Zero-Disruption: Never Modifies Models 0–10 Checkpoints!)
# ==============================================================================
import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Standalone bootstrap if run in a fresh kernel without Phases 1–3
if "SEED" not in globals():
    SEED = 42
if "set_seed" not in globals():
    # PURPOSE: Standalone fallback seed locker (defined only if Cell 24 is run independently after a kernel restart).
    def set_seed(seed: int = SEED) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
if "DEVICE" not in globals():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if "AMP_DTYPE" not in globals():
    AMP_DTYPE = (
        torch.bfloat16
        if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if DEVICE.type == "cuda" else torch.float32)
    )
if "CKPT_DIR" not in globals():
    CKPT_DIR = Path("checkpoints_dl_course")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
if "PLOTS_DIR" not in globals():
    PLOTS_DIR = Path("learning_curves")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
if "CRITERION_TRAIN" not in globals():
    CRITERION_TRAIN = nn.CrossEntropyLoss(label_smoothing=0.05)
if "CRITERION_EVAL" not in globals():
    CRITERION_EVAL = nn.CrossEntropyLoss()
if "build_scheduler" not in globals():
    # PURPOSE: Standalone fallback CosineAnnealingLR builder when running Cell 24 independently.
    def build_scheduler(optimizer, kind: str = "cosine", epochs: int = 5):
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
if "EarlyStopping" not in globals():
    # PURPOSE: Standalone fallback EarlyStopping monitor when running Cell 24 independently.
    class EarlyStopping:
        # PURPOSE: Initialize patience, min_delta, and best-loss checkpoint tracking.
        def __init__(self, patience: int = 2):
            self.patience = patience
            self.best_loss = float("inf")
            self.best_epoch = 0
            self.best_state = None
            self.bad_epochs = 0
            self.should_stop = False

        # PURPOSE: Save best weights whenever val_loss improves or trigger early stopping after patience expires.
        def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
            if val_loss < self.best_loss - 1e-5:
                self.best_loss = val_loss
                self.best_epoch = epoch
                self.best_state = copy.deepcopy(model.state_dict())
                self.bad_epochs = 0
                return True
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
            return False

if not all(k in globals() for k in ("train_df", "val_df", "test_df", "gold_df")):
    _df = pd.read_csv("car_reviews_10000_balanced_trilingual.csv")
    _df = _df.dropna(subset=["review_text", "label", "sentiment"]).copy()
    _df["review_text"] = _df["review_text"].astype(str).str.strip()
    _df = _df[_df["review_text"].str.len() > 0].drop_duplicates(subset=["review_text"]).reset_index(drop=True)
    _df["label"] = _df["label"].astype(int)
    train_df = _df[_df["source"] != "generated_v3"].reset_index(drop=True)
    _v3 = _df[_df["source"] == "generated_v3"].reset_index(drop=True)
    _v3_strat = _v3["language"].astype(str) + "_" + _v3["label"].astype(str) + "_" + _v3["review_style"].astype(str)
    val_df, test_df = train_test_split(_v3, test_size=0.50, random_state=SEED, stratify=_v3_strat)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    gold_df = pd.read_csv("gold_set_180_trilingual.csv")
    gold_df["review_text"] = gold_df["review_text"].astype(str).str.strip()
    gold_df["label"] = gold_df["label"].astype(int)

if "trained_bundles" not in globals():
    trained_bundles = {}
if "model_display_names" not in globals():
    model_display_names = {}


# PURPOSE: Tokenizer-agnostic HuggingFace Dataset shared by XLNet-Base and XLNet-Tagalog (enforcing max_length=128).
class HFTransformerReviewDataset(Dataset):
    # PURPOSE: Tokenize raw review texts with the provided HuggingFace tokenizer and store input_ids, attention_mask, and labels.
    def __init__(self, df_split: pd.DataFrame, tokenizer, max_length: int = 128):
        enc = tokenizer(
            df_split["review_text"].tolist(),
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(df_split["label"].astype(int).tolist(), dtype=torch.long)

    # PURPOSE: Return the number of reviews in this transformer dataset split.
    def __len__(self) -> int:
        return len(self.labels)

    # PURPOSE: Return input_ids, attention_mask, and label tensors for one review.
    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


# PURPOSE: Evaluate any HuggingFace sequence classifier with bfloat16 autocast and return FP32 loss, accuracy, macro-F1, and probs.
@torch.no_grad()
def evaluate_hf_transformer(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    total_loss, total_n = 0.0, 0
    probs_all, preds_all, labels_all = [], [], []
    for b in loader:
        ids = b["input_ids"].to(DEVICE)
        mask = b["attention_mask"].to(DEVICE)
        y = b["labels"].to(DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits
        loss = CRITERION_EVAL(logits.float(), y)
        probs = torch.softmax(logits.float(), dim=-1)
        bsz = y.size(0)
        total_loss += float(loss.item()) * bsz
        total_n += bsz
        probs_all.append(probs.cpu().numpy())
        preds_all.append(probs.argmax(dim=-1).cpu().numpy())
        labels_all.append(y.cpu().numpy())
    y_prob = np.concatenate(probs_all, axis=0)
    y_pred = np.concatenate(preds_all, axis=0)
    y_true = np.concatenate(labels_all, axis=0)
    return {
        "loss": total_loss / max(total_n, 1),
        "acc": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "probs": y_prob,
        "preds": y_pred,
        "labels": y_true,
    }


# PURPOSE: Re-initialize XLNet's sequence_summary and logits_proj head weights so fine-tuning starts cleanly with zero prior-task bias.
def _reset_xlnet_classifier_head(model: nn.Module) -> None:
    if hasattr(model, "sequence_summary") and hasattr(model.sequence_summary, "summary"):
        model.sequence_summary.summary.reset_parameters()
    if hasattr(model, "logits_proj"):
        model.logits_proj.reset_parameters()


# PURPOSE: Run 2-stage XLNet transfer learning: Stage 3A frozen backbone (head only) -> Stage 3B unfreeze top-4 layers (8..11) with cosine decay and early stopping.
def train_two_stage_xlnet(
    model_name: str,
    tr_l: DataLoader,
    tr_ev_l: DataLoader,
    va_l: DataLoader,
    save_path: Path | None = None,
    verbose: bool = True,
):
    set_seed(SEED)
    model_x = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True
    )
    _reset_xlnet_classifier_head(model_x)
    model_x = model_x.to(DEVICE)
    hist = {"stage": [], "epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    # Epoch 0 pre-training baseline
    tr0 = evaluate_hf_transformer(model_x, tr_ev_l)
    va0 = evaluate_hf_transformer(model_x, va_l)
    hist["stage"].append("Init")
    hist["epoch"].append(0)
    hist["train_loss"].append(tr0["loss"])
    hist["val_loss"].append(va0["loss"])
    hist["train_acc"].append(tr0["acc"])
    hist["val_acc"].append(va0["acc"])

    # Stage 3A: Freeze XLNet transformer backbone, train classification head only
    for p in model_x.transformer.parameters():
        p.requires_grad = False
    for head_attr in ("sequence_summary", "logits_proj"):
        if hasattr(model_x, head_attr):
            for p in getattr(model_x, head_attr).parameters():
                p.requires_grad = True
    n_s1 = sum(p.numel() for p in model_x.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model_x.parameters())
    if verbose:
        print(f"=== [{model_name}] Sub-Stage 3A (Frozen): Trainable = {n_s1:,} / {n_tot:,} ({100*n_s1/n_tot:.2f}%) ===")

    opt_s1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_x.parameters()), lr=5e-4, weight_decay=0.01)
    sched_s1 = build_scheduler(opt_s1, kind="cosine", epochs=3)
    for ep in range(1, 4):
        model_x.train()
        for b in tr_l:
            ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            opt_s1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                loss = CRITERION_TRAIN(model_x(input_ids=ids, attention_mask=mask).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_x.parameters(), 1.0)
            opt_s1.step()
        sched_s1.step()
        tr_ev = evaluate_hf_transformer(model_x, tr_ev_l)
        va_ev = evaluate_hf_transformer(model_x, va_l)
        hist["stage"].append("S1_Frozen")
        hist["epoch"].append(ep)
        hist["train_loss"].append(tr_ev["loss"])
        hist["val_loss"].append(va_ev["loss"])
        hist["train_acc"].append(tr_ev["acc"])
        hist["val_acc"].append(va_ev["acc"])
        if verbose:
            print(f"  [Stage 3A Frozen] Ep {ep}/3 | tr_loss={tr_ev['loss']:.4f} tr_acc={100*tr_ev['acc']:.2f}% | val_loss={va_ev['loss']:.4f} val_acc={100*va_ev['acc']:.2f}%")

    # Stage 3B: Unfreeze Top-4 XLNet layers (layers 8..11) + Low LR
    n_layers = len(model_x.transformer.layer)
    for layer_idx in range(max(0, n_layers - 4), n_layers):
        for p in model_x.transformer.layer[layer_idx].parameters():
            p.requires_grad = True
    n_s2 = sum(p.numel() for p in model_x.parameters() if p.requires_grad)
    if verbose:
        print(f"=== [{model_name}] Sub-Stage 3B (Unfreeze Top-4): Trainable = {n_s2:,} / {n_tot:,} ({100*n_s2/n_tot:.2f}%) ===")

    opt_s2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_x.parameters()), lr=2e-5, weight_decay=0.01)
    sched_s2 = build_scheduler(opt_s2, kind="cosine", epochs=5)
    stopper_x = EarlyStopping(patience=2)
    for ep in range(4, 9):
        model_x.train()
        for b in tr_l:
            ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            opt_s2.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                loss = CRITERION_TRAIN(model_x(input_ids=ids, attention_mask=mask).logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_x.parameters(), 1.0)
            opt_s2.step()
        sched_s2.step()
        tr_ev = evaluate_hf_transformer(model_x, tr_ev_l)
        va_ev = evaluate_hf_transformer(model_x, va_l)
        hist["stage"].append("S2_Unfrozen")
        hist["epoch"].append(ep)
        hist["train_loss"].append(tr_ev["loss"])
        hist["val_loss"].append(va_ev["loss"])
        hist["train_acc"].append(tr_ev["acc"])
        hist["val_acc"].append(va_ev["acc"])
        imp = stopper_x.step(va_ev["loss"], model_x, ep)
        if verbose:
            print(f"  [Stage 3B Fine-Tune] Ep {ep}/8 | tr_loss={tr_ev['loss']:.4f} tr_acc={100*tr_ev['acc']:.2f}% | val_loss={va_ev['loss']:.4f} val_acc={100*va_ev['acc']:.2f}% {'*' if imp else ''}")
        if stopper_x.should_stop:
            break

    if stopper_x.best_state is not None:
        model_x.load_state_dict(stopper_x.best_state)
    if save_path is not None:
        torch.save(model_x.state_dict(), save_path)
    return model_x, hist, stopper_x.best_epoch


XLNET_SPECS = [
    ("model_11_xlnet_base", "11. XLNet-Base (English Baseline)", "xlnet/xlnet-base-cased"),
    ("model_12_xlnet_tagalog", "12. XLNet-Tagalog (scaredmeow)", "scaredmeow/xlnet-tagalog-base"),
]

RETRAIN_XLNET = False  # Set True to force retraining even if checkpoints already exist
xlnet_tokenizers = {}
xlnet_hists = {}

for key, disp, hf_repo in XLNET_SPECS:
    tok = AutoTokenizer.from_pretrained(hf_repo)
    xlnet_tokenizers[key] = tok
    tr_ds_x = HFTransformerReviewDataset(train_df, tok, max_length=128)
    tr_l_x = DataLoader(tr_ds_x, batch_size=32, shuffle=True)
    tr_ev_l_x = DataLoader(tr_ds_x, batch_size=64, shuffle=False)
    va_l_x = DataLoader(HFTransformerReviewDataset(val_df, tok, max_length=128), batch_size=64, shuffle=False)
    te_l_x = DataLoader(HFTransformerReviewDataset(test_df, tok, max_length=128), batch_size=64, shuffle=False)
    gd_l_x = DataLoader(HFTransformerReviewDataset(gold_df, tok, max_length=128), batch_size=64, shuffle=False)

    ckpt_p = CKPT_DIR / f"{key}.pt"
    if ckpt_p.exists() and not RETRAIN_XLNET:
        print(f"Loading existing checkpoint `{ckpt_p}` (set RETRAIN_XLNET=True to retrain)...")
        m_x = AutoModelForSequenceClassification.from_pretrained(hf_repo, num_labels=2, ignore_mismatched_sizes=True)
        m_x.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
        m_x = m_x.to(DEVICE)
        hist_x = None
    else:
        m_x, hist_x, _ = train_two_stage_xlnet(hf_repo, tr_l_x, tr_ev_l_x, va_l_x, save_path=ckpt_p, verbose=True)

    va_res = evaluate_hf_transformer(m_x, va_l_x)
    te_res = evaluate_hf_transformer(m_x, te_l_x)
    gd_res = evaluate_hf_transformer(m_x, gd_l_x)
    gl = gold_df["language"].to_numpy()
    gp = gd_res["preds"]
    gy = gold_df["label"].to_numpy()
    print(
        f"=> [{disp}] Val={va_res['acc']*100:.2f}% | In-Dist Test={te_res['acc']*100:.2f}% | "
        f"Gold-180={gd_res['acc']*100:.2f}% (EN={accuracy_score(gy[gl=='english'], gp[gl=='english'])*100:.1f}% / "
        f"TL={accuracy_score(gy[gl=='tagalog'], gp[gl=='tagalog'])*100:.1f}% / "
        f"Taglish={accuracy_score(gy[gl=='taglish'], gp[gl=='taglish'])*100:.1f}%) | ValLoss={va_res['loss']:.4f}\n"
    )

    model_display_names[key] = disp
    trained_bundles[key] = {
        "val_probs": va_res["probs"],
        "test_probs": te_res["probs"],
        "gold_probs": gd_res["probs"],
        "test_acc_mean": te_res["acc"] * 100.0,
        "test_acc_std": 0.0,
        "gold_acc_mean": gd_res["acc"] * 100.0,
        "gold_acc_std": 0.0,
        "history": hist_x,
    }
    if hist_x is not None:
        xlnet_hists[disp] = hist_x

    del m_x
    torch.cuda.empty_cache()

from IPython.display import Image as IPyImage, display as ipy_display

xlnet_plot_path = PLOTS_DIR / "06b_xlnet_2stage_loss_and_acc_curves.png"
all_tf_plot_path = PLOTS_DIR / "06c_all_transformers_learning_curves.png"

if xlnet_hists:
    fig, axes = plt.subplots(len(xlnet_hists), 2, figsize=(14.5, 4.6 * len(xlnet_hists)))
    if len(xlnet_hists) == 1:
        axes = np.array([axes])
    for row_i, (disp, hx) in enumerate(xlnet_hists.items()):
        ep_x = hx["epoch"]
        col = "#0891b2" if "Base" in disp else "#d97706"
        title_lbl = (
            "Baseline Model: XLNet-Base English\n(xlnet/xlnet-base-cased)"
            if "Base" in disp
            else "Tagalog Model: XLNet-Tagalog\n(scaredmeow/xlnet-tagalog-base — Tagalog Input)"
        )
        axes[row_i, 0].plot(ep_x, hx["train_loss"], "o-", color=col, linewidth=2.0, label="Train Loss (Eval Mode)")
        axes[row_i, 0].plot(ep_x, hx["val_loss"], "s--", color="#dc2626", linewidth=2.0, label="Val Loss (Eval Mode)")
        axes[row_i, 0].axvline(3.5, color="#64748b", linestyle="-.", linewidth=1.5, label="Stage 3A -> 3B Unfreeze")
        axes[row_i, 0].set_title(f"{title_lbl} — Loss", fontweight="bold", fontsize=10.0)
        axes[row_i, 0].set_xlabel("Epoch (0 = Pre-Training Init)")
        axes[row_i, 0].set_ylabel("Unsmoothed CE Loss")
        axes[row_i, 0].legend(fontsize=8.5)

        axes[row_i, 1].plot(ep_x, [a * 100 for a in hx["train_acc"]], "o-", color=col, linewidth=2.0, label="Train Acc (Eval Mode)")
        axes[row_i, 1].plot(ep_x, [a * 100 for a in hx["val_acc"]], "s--", color="#16a34a", linewidth=2.0, label="Val Acc (Eval Mode)")
        axes[row_i, 1].axvline(3.5, color="#64748b", linestyle="-.", linewidth=1.5, label="Stage 3A -> 3B Unfreeze")
        axes[row_i, 1].set_title(f"{title_lbl} — Accuracy", fontweight="bold", fontsize=10.0)
        axes[row_i, 1].set_xlabel("Epoch (0 = Pre-Training Init)")
        axes[row_i, 1].set_ylabel("Accuracy (%)")
        axes[row_i, 1].legend(fontsize=8.5)
    plt.suptitle("XLNet Baseline Model (English) vs. XLNet-Tagalog (scaredmeow/xlnet-tagalog-base) — Learning & Accuracy Curves", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(xlnet_plot_path, dpi=120, bbox_inches="tight")
    plt.show()
elif xlnet_plot_path.exists():
    ipy_display(IPyImage(filename=str(xlnet_plot_path)))

if all_tf_plot_path.exists():
    ipy_display(IPyImage(filename=str(all_tf_plot_path)))
```

#### Visual Output
![XLNet-Base & XLNet-Tagalog Two-Stage Learning Curves](learning_curves/06b_xlnet_2stage_loss_and_acc_curves.png)
![All Transformers (XLM-R, XLNet-Base, XLNet-Tagalog) Learning Curves](learning_curves/06c_all_transformers_learning_curves.png)

#### Line-by-Line Walkthrough
- **Lines 19–91 (Standalone-Safe Bootstrap):** Checks `if "SEED" not in globals()`, `if not all(k in globals() for k in ("train_df", ...))`, etc. — so you can restart your kernel and run Cell 24 **by itself** without re-running Phases 1–3, and it rebuilds the exact same `train_df`/`val_df`/`test_df`/`gold_df` split (`random_state=42`).
- **Lines 94–147 (`HFTransformerReviewDataset`, `evaluate_hf_transformer`):** Tokenizer-agnostic Dataset and `bfloat16`-accelerated evaluator shared cleanly by both XLNet models (`max_length=128`, critical because `scaredmeow/xlnet-tagalog-base`'s `tokenizer_config.json` sets `model_max_length=1e30`!).
- **Lines 150–154 (`_reset_xlnet_classifier_head` — Critical Anti-Leakage Detail!):**
  - Unlike `xlnet/xlnet-base-cased` (which ships as `XLNetLMHeadModel`, so its classification head is freshly initialized automatically), `scaredmeow/xlnet-tagalog-base` was uploaded to HuggingFace as `XLNetForSequenceClassification` with pre-existing `sequence_summary` and `logits_proj` weights!
  - Calling `.reset_parameters()` on both `sequence_summary.summary` and `logits_proj` guarantees Stage 3A starts from a clean slate on Car Reviews with zero bias from any prior downstream task.
- **Lines 157–260 (`train_two_stage_xlnet`):**
  - Uses XLNet's exact module hierarchy (`model.transformer` with 12 layers `model.transformer.layer[0..11]`, and head `sequence_summary` + `logits_proj` — different from RoBERTa's `model.roberta` + `model.classifier`).
  - Stage 3A freezes `model.transformer` (`0.50%` trainable = `592K / 117.3M` params, 3 epochs, `lr=5e-4`).
  - Stage 3B unfreezes top-4 layers `layer[8..11]` (`26.69%` trainable = `31.3M` params, up to 5 epochs, `lr=2e-5`, `EarlyStopping(patience=2)`).
  - Saves ONLY to new files `checkpoints_dl_course/model_11_xlnet_base.pt` and `checkpoints_dl_course/model_12_xlnet_tagalog.pt` — **Models 0–10 checkpoints are never touched!**
- **Lines 268–362 (`RETRAIN_XLNET = False` + Always-Visible Charts):**
  - If checkpoints already exist and `RETRAIN_XLNET = False`, reloads them cleanly without re-running 15 minutes of GPU training, frees VRAM between models (`del m_x; torch.cuda.empty_cache()`), and always displays BOTH [`06b_xlnet_2stage_loss_and_acc_curves.png`](learning_curves/06b_xlnet_2stage_loss_and_acc_curves.png) and [`06c_all_transformers_learning_curves.png`](learning_curves/06c_all_transformers_learning_curves.png) inline via `IPython.display.Image`.

#### What the Actual Results Say (A Textbook Cross-Lingual Comparison!)

| Transformer Model | Pretraining Language | Val (`1,500`) | Test (`1,500`) | Gold-180 Overall | Gold EN / TL / Taglish | Held-Out Negation (`2,850`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **11. XLNet-Base (Baseline)** | English only | `93.73%` | `93.40%` | `69.44%` | **`86.7%`** / `58.3%` / `63.3%` | **`63.65%`** |
| **12. XLNet-Tagalog (`scaredmeow`)** | Tagalog (`spiece.model`) | `95.00%` | `93.53%` | `72.78%` | `83.3%` / `60.0%` / **`75.0%`** | `40.00%` |
| **10. XLM-R Transfer** | 100 Languages (EN+TL) | **`98.33%`** | **`98.20%`** | **`87.22%`** | **`93.3%` / `83.3%` / `85.0%`** | `63.51%` |

- **What this tells us deeply:**
  1. **Why English `XLNet-Base` is a great baseline:** It scores a strong **`86.7%` on English Gold-180** and **`63.65%` on Held-Out Negation** (slightly edging out XLM-R!) thanks to massive English permutation-LM pretraining — **but crashes to `58.3%` on Tagalog and `63.3%` on Taglish** because English SentencePiece fragments Tagalog words into meaningless pieces.
  2. **What `scaredmeow/xlnet-tagalog-base` fixes:** Its native Tagalog SentencePiece tokenizer encodes Tagalog reviews with **`0 <unk>` tokens**, boosting Validation (`95.00%` vs `93.73%`), overall Gold-180 (`+3.34 pts`), and **Taglish Gold-180 by `+11.7 pts` (`75.0%` vs `63.3%`)**! On live test `"Puro sira ang makina at laging nasa casa, nakakadismaya talaga at sayang ang pera!"`, English XLNet-Base fails (`P(Pos)=0.7237`, wrong) while **XLNet-Tagalog nails it (`P(Pos)=0.0205`, 98% Negative)**.
  3. **Why `XLM-R` still leads overall (`87.22%`):** Because our task is *trilingual* (EN + TL + code-switched Taglish), a 278M-param model pretrained jointly on 2.5 TB of English + Tagalog + 98 other languages bridges both languages in one shared embedding space, whereas each monolingual 117M XLNet specializes in one side.

---

### Cell 25 & Cell 26 (Code) — Phase 3, Step 4: Hard Evaluation #1 — Held-Out-Style Negation Stress Test (`n = 2,850`)

#### Code (Cell 26)
```python
# CELL PURPOSE: Run Hard Evaluation #1 (Held-Out Negation Stress Test): train on direct reviews only (6,077), build leak-free vocab/lexicon, and test on 2,850 unseen negation reviews.
# ==============================================================================
# PHASE 3, STEP 4 (HARD EVALUATION #1): Held-Out-Style Negation Stress Test
# ==============================================================================
hos_pool = df[~df["review_style"].str.contains("negation", case=False)].reset_index(drop=True)
hos_test_df = df[df["review_style"].str.contains("negation", case=False)].reset_index(drop=True)

hos_strat = hos_pool["language"].astype(str) + "_" + hos_pool["label"].astype(str)
hos_train_df, hos_val_df = train_test_split(hos_pool, test_size=0.15, random_state=SEED, stratify=hos_strat)
hos_train_df = hos_train_df.reset_index(drop=True)
hos_val_df = hos_val_df.reset_index(drop=True)

print(f"Held-Out-Style Split -> Train (direct+orig): {len(hos_train_df):,} | Val: {len(hos_val_df):,} | "
      f"Held-Out Test (100% Unseen Negation): {len(hos_test_df):,}")

# Fit fresh vocabulary & lexicon STRICTLY on hos_train_df (zero negation leakage)
hos_vocab = TrainOnlyVocabulary(min_freq=2, max_size=12000).fit(hos_train_df["review_text"].tolist())
hos_lexicon = build_train_only_lexicon(hos_train_df)

hos_tr_ds = RuleGuidedReviewDataset(hos_train_df, hos_vocab, lexicon=hos_lexicon, is_train=True, seed=SEED)
hos_tr_ev_ds = RuleGuidedReviewDataset(hos_train_df, hos_vocab, lexicon=hos_lexicon, is_train=False, seed=SEED)
hos_va_ds = RuleGuidedReviewDataset(hos_val_df, hos_vocab, lexicon=hos_lexicon, is_train=False, seed=SEED)
hos_te_ds = RuleGuidedReviewDataset(hos_test_df, hos_vocab, lexicon=hos_lexicon, is_train=False, seed=SEED)

hos_tr_loader = DataLoader(hos_tr_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_rule_guided)
hos_tr_ev_loader = DataLoader(hos_tr_ev_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
hos_va_loader = DataLoader(hos_va_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)
hos_te_loader = DataLoader(hos_te_ds, batch_size=128, shuffle=False, collate_fn=collate_rule_guided)

hos_test_probs = {}
hos_val_probs = {}
hos_test_accs = {}

# Pure-rule baseline on unseen negation test
hos_y_true = hos_test_df["label"].to_numpy()
hos_pure_preds = np.array([1 if f["net_score"] >= 0 else 0 for f in hos_te_ds.base_feats])
print(f"  [Pure-Rule (0 Training)] Held-Out Negation Acc = {accuracy_score(hos_y_true, hos_pure_preds)*100:.2f}%")

# Model 0 + Models 1-9 on Held-Out-Style split
hos_all_specs = [("model_0_rule_based", "0. Rule-Based Baseline", lambda v: StandaloneRuleBasedClassifier(v), 3.5e-4)] + SCRATCH_SPECS
for key, disp, fn, lr_use in hos_all_specs:
    set_seed(SEED)
    m_h = fn(len(hos_vocab))
    opt_h = torch.optim.AdamW(m_h.parameters(), lr=lr_use, weight_decay=5e-3)
    sch_h = build_scheduler(opt_h, kind="warmup_cosine", epochs=14, warmup_epochs=2)
    res_h = train_rule_model(
        m_h, f"hos_{key}", opt_h, scheduler=sch_h,
        tr_loader=hos_tr_loader, tr_eval_loader=hos_tr_ev_loader, va_loader=hos_va_loader,
        epochs=14, patience=4, save_ckpt=False, verbose=False,
    )
    te_h = evaluate_rule_model(m_h, hos_te_loader)
    hos_val_probs[key] = res_h["val_probs"]
    hos_test_probs[key] = te_h["probs"]
    hos_test_accs[key] = te_h["acc"] * 100.0
    print(f"  [{disp:28s}] Val (direct)={res_h['best_val_acc']*100:.2f}% | Held-Out Negation Test={te_h['acc']*100:.2f}% (Loss={te_h['loss']:.4f})")

# Model 10 (Two-Stage XLM-R) on Held-Out-Style split
hos_x_tr = DataLoader(XLMRReviewDataset(hos_train_df), batch_size=32, shuffle=True)
hos_x_tr_ev = DataLoader(XLMRReviewDataset(hos_train_df), batch_size=64, shuffle=False)
hos_x_va = DataLoader(XLMRReviewDataset(hos_val_df), batch_size=64, shuffle=False)
hos_x_te = DataLoader(XLMRReviewDataset(hos_test_df), batch_size=64, shuffle=False)

model_xlmr_hos, _, _ = train_two_stage_xlmr(hos_x_tr, hos_x_tr_ev, hos_x_va, save_path=None, verbose=False)
hos_x_va_res = evaluate_xlmr(model_xlmr_hos, hos_x_va)
hos_x_te_res = evaluate_xlmr(model_xlmr_hos, hos_x_te)
hos_val_probs["model_10_xlmr_transfer"] = hos_x_va_res["probs"]
hos_test_probs["model_10_xlmr_transfer"] = hos_x_te_res["probs"]
hos_test_accs["model_10_xlmr_transfer"] = hos_x_te_res["acc"] * 100.0
print(f"  [{'10. XLM-R Transfer (2-Stage)':28s}] Val (direct)={hos_x_va_res['acc']*100:.2f}% | Held-Out Negation Test={hos_x_te_res['acc']*100:.2f}% (Loss={hos_x_te_res['loss']:.4f})")
del model_xlmr_hos
torch.cuda.empty_cache()

# Models 11 & 12 (Two-Stage XLNet-Base & XLNet-Tagalog) on Held-Out-Style split
for xk, xdisp, xrepo in XLNET_SPECS:
    xtok = xlnet_tokenizers.get(xk) or AutoTokenizer.from_pretrained(xrepo)
    hos_xt_tr = DataLoader(HFTransformerReviewDataset(hos_train_df, xtok, max_length=128), batch_size=32, shuffle=True)
    hos_xt_tr_ev = DataLoader(HFTransformerReviewDataset(hos_train_df, xtok, max_length=128), batch_size=64, shuffle=False)
    hos_xt_va = DataLoader(HFTransformerReviewDataset(hos_val_df, xtok, max_length=128), batch_size=64, shuffle=False)
    hos_xt_te = DataLoader(HFTransformerReviewDataset(hos_test_df, xtok, max_length=128), batch_size=64, shuffle=False)
    m_xhos, _, _ = train_two_stage_xlnet(xrepo, hos_xt_tr, hos_xt_tr_ev, hos_xt_va, save_path=None, verbose=False)
    xva_res = evaluate_hf_transformer(m_xhos, hos_xt_va)
    xte_res = evaluate_hf_transformer(m_xhos, hos_xt_te)
    hos_val_probs[xk] = xva_res["probs"]
    hos_test_probs[xk] = xte_res["probs"]
    hos_test_accs[xk] = xte_res["acc"] * 100.0
    print(f"  [{xdisp:32s}] Val (direct)={xva_res['acc']*100:.2f}% | Held-Out Negation Test={xte_res['acc']*100:.2f}% (Loss={xte_res['loss']:.4f})")
    del m_xhos
    torch.cuda.empty_cache()

# Cache HOS probabilities so Phase 4 can reload without retraining
np.savez_compressed(
    Path("runs") / "hos_probs_cache.npz",
    **{f"val__{k}": v for k, v in hos_val_probs.items()},
    **{f"test__{k}": v for k, v in hos_test_probs.items()},
)
```

#### Line-by-Line Walkthrough
- **Lines 4–10:** Strips **every single negation review** out of the dataset into `hos_test_df` (`2,850` rows), leaving `hos_pool` (`7,150` direct + original reviews) split 85/15 into `hos_train_df` (`6,077`) and `hos_val_df` (`1,073`).
- **Lines 16–27:** Fits a **brand-new vocabulary (`hos_vocab`) and brand-new lexicon (`hos_lexicon`) strictly on `hos_train_df`** — guaranteeing zero leakage of negation words or statistics!
- **Lines 34–87:** Evaluates Pure-Rule (`0` training), Models 0–9, Model 10 (`XLM-R`), and Models 11–12 (`XLNet-Base`, `XLNet-Tagalog`), saving probabilities to `runs/hos_probs_cache.npz` (Lines 90–94).

#### What the Actual Results Say
- **Pure-Rule (0 training): `23.61%`** — *worse than a coin flip (`50%`)!* Why? Because in negation reviews (`"not bad"`, `"hindi masama"`, `"not worth it"`), naive word-polarity summing flips the label backwards (`"bad"` looks negative, `"worth"` looks positive)!
- **Models 0–9 (Scratch DL):** Even though they score `99.91%–100.00%` on direct validation, they collapse to **`24.25%–45.75%`** on unseen negation (with `1D CNN + ResNet` highest among scratch at `45.75%`, followed by `Attention BiLSTM` at `41.51%`). Without seeing negation examples during training, scratch embeddings cannot possibly guess that `"not"` or `"hindi"` inverts polarity!
- **Pretrained Transformers Break the 50% Barrier:**
  - **`11. XLNet-Base` = `63.65%`** and **`10. XLM-R Transfer` = `63.51%`** — jumping **+18 to +39 percentage points** above every scratch model despite seeing **zero negation reviews during fine-tuning**, proving that pretrained contextual self-attention carries real compositional negation understanding from pretraining!
  - **`12. XLNet-Tagalog` = `40.00%`** — its smaller pretraining corpus gives less zero-shot negation inversion when zero negation is present in training, though once negation IS included in training (main split), it jumps to `93.53%` test / `72.78%` Gold-180.

---

## Phase 4 & Phase 4B — Multi-Benchmark Ensembles, Statistical Significance & Confusion Matrices (Cells 27–31)

### Cell 27 & Cell 28 (Code) — Phase 4: 13-Model Comparison, 4 Ensembles, Bootstrap CIs & McNemar Tests

#### Code (Cell 28)
```python
# ==============================================================================
# PHASE 4 (WEEK 8): Multi-Benchmark Comparison, Test-Only Ensembles & CIs
# ==============================================================================
ordered_keys = [
    "model_0_rule_based",
    "model_1_perceptron", "model_2_mlp", "model_3_resnet_1d_cnn",
    "model_4_basic_rnn", "model_5_lstm", "model_6_gru",
    "model_7_bilstm", "model_8_stacked_lstm", "model_9_attention_bilstm",
    "model_10_xlmr_transfer",
    "model_11_xlnet_base",
    "model_12_xlnet_tagalog",
]

y_val_true = val_df["label"].to_numpy()
y_test_true = test_df["label"].to_numpy()
y_gold_true = gold_df["label"].to_numpy()
y_hos_true = hos_test_df["label"].to_numpy()
gold_langs = gold_df["language"].to_numpy()

# [SYLLABUS - Week 8: Collect Softmax Probabilities Across All 11 Models]
V_stack = np.stack([trained_bundles[k]["val_probs"] for k in ordered_keys], axis=0)
T_stack = np.stack([trained_bundles[k]["test_probs"] for k in ordered_keys], axis=0)
G_stack = np.stack([trained_bundles[k]["gold_probs"] for k in ordered_keys], axis=0)
H_stack = np.stack([hos_test_probs[k] for k in ordered_keys], axis=0)
HV_stack = np.stack([hos_val_probs[k] for k in ordered_keys], axis=0)

# [SYLLABUS - Week 8: Ensemble A — Equal-Weight Softmax Probability Averaging]
ens_a_te, ens_a_gd, ens_a_hos = T_stack.mean(axis=0), G_stack.mean(axis=0), H_stack.mean(axis=0)

# [SYLLABUS - Week 8: Ensemble B — Validation-Weighted Softmax Probability Ensemble]
# PURPOSE: Find optimal convex ensemble weights over all 13 models by minimizing validation negative log-likelihood via BFGS.
def _fit_val_weights(val_stack, y_v):
    # PURPOSE: Objective function: convert unconstrained raw weights via softmax and return blended validation log-loss.
    def _nll(raw_w):
        w = np.exp(raw_w - np.max(raw_w))
        w = w / w.sum()
        p = np.tensordot(w, val_stack, axes=(0, 0))
        return log_loss(y_v, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1])
    res_w = minimize(_nll, np.zeros(val_stack.shape[0]), method="BFGS")
    w = np.exp(res_w.x - np.max(res_w.x))
    return w / w.sum()

w_main = _fit_val_weights(V_stack, y_val_true)
w_hos = _fit_val_weights(HV_stack, hos_val_df["label"].to_numpy())
ens_b_te = np.tensordot(w_main, T_stack, axes=(0, 0))
ens_b_gd = np.tensordot(w_main, G_stack, axes=(0, 0))
ens_b_hos = np.tensordot(w_hos, H_stack, axes=(0, 0))

# [SYLLABUS - Week 8: Ensemble C — Majority Voting Ensemble]
# PURPOSE: Compute Ensemble C (Majority Voting) positive vote fraction across all 13 models' hard class predictions.
def _maj_probs(stack):
    vp = (stack.argmax(axis=-1) == 1).mean(axis=0)
    return np.stack([1.0 - vp, vp], axis=-1)

ens_c_te, ens_c_gd, ens_c_hos = _maj_probs(T_stack), _maj_probs(G_stack), _maj_probs(H_stack)

# [RULE-GUIDED: Ensemble D — Rule-Augmented GB Stacking Meta-Learner (Val-Only Fit)]
val_rmat = np.array([f["review_rule_vec"] for f in val_ds.base_feats], dtype=np.float32)
test_rmat = np.array([f["review_rule_vec"] for f in test_ds.base_feats], dtype=np.float32)
gold_rmat = np.array([f["review_rule_vec"] for f in gold_ds.base_feats], dtype=np.float32)
hos_v_rmat = np.array([f["review_rule_vec"] for f in hos_va_ds.base_feats], dtype=np.float32)
hos_t_rmat = np.array([f["review_rule_vec"] for f in hos_te_ds.base_feats], dtype=np.float32)

gb_main = GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.05, random_state=SEED)
gb_main.fit(np.hstack([V_stack[:, :, 1].T, val_rmat]), y_val_true)
ens_d_te = gb_main.predict_proba(np.hstack([T_stack[:, :, 1].T, test_rmat]))
ens_d_gd = gb_main.predict_proba(np.hstack([G_stack[:, :, 1].T, gold_rmat]))

gb_hos = GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.05, random_state=SEED)
gb_hos.fit(np.hstack([HV_stack[:, :, 1].T, hos_v_rmat]), hos_val_df["label"].to_numpy())
ens_d_hos = gb_hos.predict_proba(np.hstack([H_stack[:, :, 1].T, hos_t_rmat]))

# Build Final Honest Comparison Table (Test-Only for Ensembles + 95% Bootstrap CIs!)
# PURPOSE: Compute unified benchmark metrics (Val, Unseen-v3 Test + 95% CI, Gold-180 + EN/TL/Taglish + 95% CI, Held-Out Negation) for one summary table row.
def make_row(name: str, te_p: np.ndarray, gd_p: np.ndarray, hos_p: np.ndarray, is_ensemble: bool = False, key: str | None = None) -> dict:
    te_pred, gd_pred, hos_pred = te_p.argmax(axis=-1), gd_p.argmax(axis=-1), hos_p.argmax(axis=-1)
    te_ci = eval_utils.bootstrap_accuracy_ci(y_test_true, te_pred, seed=SEED)
    gd_ci = eval_utils.bootstrap_accuracy_ci(y_gold_true, gd_pred, seed=SEED)
    hos_ci = eval_utils.bootstrap_accuracy_ci(y_hos_true, hos_pred, seed=SEED)

    te_loss = round(log_loss(y_test_true, np.clip(te_p, 1e-7, 1.0 - 1e-7), labels=[0, 1]), 4)
    gd_loss = round(log_loss(y_gold_true, np.clip(gd_p, 1e-7, 1.0 - 1e-7), labels=[0, 1]), 4)

    if is_ensemble or key is None:
        val_acc_str = "— (val-fit)"
        te_3s_str = f"{te_ci['acc_pct']:.2f}%"
        gd_3s_str = f"{gd_ci['acc_pct']:.2f}%"
    else:
        b = trained_bundles[key]
        val_acc_str = f"{accuracy_score(y_val_true, b['val_probs'].argmax(axis=-1))*100:.2f}%"
        if key in ("model_10_xlmr_transfer", "model_11_xlnet_base", "model_12_xlnet_tagalog"):
            te_3s_str = f"{b['test_acc_mean']:.2f}% (1-seed)"
            gd_3s_str = f"{b['gold_acc_mean']:.2f}% (1-seed)"
        else:
            te_3s_str = f"{b['test_acc_mean']:.2f} ± {b['test_acc_std']:.2f}%"
            gd_3s_str = f"{b['gold_acc_mean']:.2f} ± {b['gold_acc_std']:.2f}%"

    return {
        "Model": name,
        "Val Acc": val_acc_str,
        "In-Dist Test (Mean±Std)": te_3s_str,
        "In-Dist 95% CI": eval_utils.format_acc_ci(te_ci["acc_pct"], te_ci["ci_low_pct"], te_ci["ci_high_pct"]),
        "In-Dist Loss": te_loss,
        "Gold-180 (Mean±Std)": gd_3s_str,
        "Gold-180 95% CI": eval_utils.format_acc_ci(gd_ci["acc_pct"], gd_ci["ci_low_pct"], gd_ci["ci_high_pct"]),
        "Gold-180 EN/TL/Tg": f"{accuracy_score(y_gold_true[gold_langs=='english'], gd_pred[gold_langs=='english'])*100:.1f} / "
                             f"{accuracy_score(y_gold_true[gold_langs=='tagalog'], gd_pred[gold_langs=='tagalog'])*100:.1f} / "
                             f"{accuracy_score(y_gold_true[gold_langs=='taglish'], gd_pred[gold_langs=='taglish'])*100:.1f}",
        "Gold-180 Loss": gd_loss,
        "Held-Out Negation 95% CI": eval_utils.format_acc_ci(hos_ci["acc_pct"], hos_ci["ci_low_pct"], hos_ci["ci_high_pct"]),
        "_te_acc": te_ci["acc_pct"],
        "_gd_acc": gd_ci["acc_pct"],
        "_hos_acc": hos_ci["acc_pct"],
    }

rows = []
for k in ordered_keys:
    b = trained_bundles[k]
    rows.append(make_row(model_display_names[k], b["test_probs"], b["gold_probs"], hos_test_probs[k], is_ensemble=False, key=k))

# Test-Only Ensembles (Val columns explicitly omitted since Ensembles B & D fit on val)
rows.append(make_row("Ensemble A: Equal Soft-Voting (All 11)", ens_a_te, ens_a_gd, ens_a_hos, is_ensemble=True))
rows.append(make_row("Ensemble B: Val-Weighted Soft-Voting",   ens_b_te, ens_b_gd, ens_b_hos, is_ensemble=True))
rows.append(make_row("Ensemble C: Majority Voting (All 11)",   ens_c_te, ens_c_gd, ens_c_hos, is_ensemble=True))
rows.append(make_row("Ensemble D: Rule-Augmented GB Meta",     ens_d_te, ens_d_gd, ens_d_hos, is_ensemble=True))

results_df = pd.DataFrame(rows)
display_cols = [c for c in results_df.columns if not c.startswith("_")]

# [SYLLABUS - Week 2 & 8: Final Pandas Comparison Table]
print("\n=== FINAL MULTI-BENCHMARK COMPARISON TABLE (TEST-ONLY FOR ENSEMBLES) ===")
display(results_df[display_cols])

# Paired McNemar Tests on Hard Benchmarks (Gold-180 & Held-Out Negation)
print("\n=== Paired McNemar Significance Tests on Gold-180 (Zero-Template Real-World Set) ===")
gold_sys_preds = {
    "Rule-Based": trained_bundles["model_0_rule_based"]["gold_probs"].argmax(axis=-1),
    "1D CNN+ResNet": trained_bundles["model_3_resnet_1d_cnn"]["gold_probs"].argmax(axis=-1),
    "LSTM": trained_bundles["model_5_lstm"]["gold_probs"].argmax(axis=-1),
    "Attn-BiLSTM": trained_bundles["model_9_attention_bilstm"]["gold_probs"].argmax(axis=-1),
    "XLM-R Transfer": trained_bundles["model_10_xlmr_transfer"]["gold_probs"].argmax(axis=-1),
    "XLNet-Base": trained_bundles["model_11_xlnet_base"]["gold_probs"].argmax(axis=-1),
    "XLNet-Tagalog": trained_bundles["model_12_xlnet_tagalog"]["gold_probs"].argmax(axis=-1),
    "Ensemble A (Equal)": ens_a_gd.argmax(axis=-1),
    "Ensemble B (Weighted)": ens_b_gd.argmax(axis=-1),
}
mcn_df, mcn_recs = eval_utils.paired_comparison_table(
    y_gold_true, gold_sys_preds,
    pairs=[
        ("Rule-Based", "XLM-R Transfer"),
        ("Rule-Based", "XLNet-Tagalog"),
        ("LSTM", "XLM-R Transfer"),
        ("Attn-BiLSTM", "XLM-R Transfer"),
        ("XLNet-Base", "XLNet-Tagalog"),
        ("XLNet-Base", "XLM-R Transfer"),
        ("XLNet-Tagalog", "XLM-R Transfer"),
        ("XLM-R Transfer", "Ensemble A (Equal)"),
        ("XLM-R Transfer", "Ensemble B (Weighted)"),
        ("XLNet-Tagalog", "Ensemble B (Weighted)"),
        ("Rule-Based", "Ensemble A (Equal)"),
    ],
)
display(mcn_df)

# Save full JSON results
with open(RUNS_DIR / "newest_carsentimental_taglish_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "results": results_df[display_cols].to_dict(orient="records"),
        "pure_rule_diagnostic": pure_rule_df.to_dict(orient="records"),
        "no_rules_ablation": ablation_df.to_dict(orient="records"),
        "mcnemar_gold_180": mcn_recs,
        "val_weights_main": {k: float(w) for k, w in zip(ordered_keys, w_main)},
    }, f, indent=2)

# [SYLLABUS - Week 2 & 8: Matplotlib Comparison Charts — In-Dist vs Gold-180 vs Held-Out Negation]
fig, axes = plt.subplots(1, 3, figsize=(20.0, 7.0))
names = results_df["Model"].tolist()
y_pos = np.arange(len(names))
bar_colors = ["#16a34a" if "Ensemble" in n else ("#7c3aed" if "XLM-R" in n else ("#0891b2" if "XLNet" in n else ("#f59e0b" if "Rule-Based" in n else "#2563eb"))) for n in names]

for ax_i, (col_key, title, xmin) in enumerate([
    ("_te_acc",  "Unseen-v3 Test (n=1,500)\n(Source-Disjoint: 1.1% Overlap)", 85.0),
    ("_gd_acc",  "Zero-Template Gold-180 (n=180)\n(Real-World EN/TL/Taglish Separation)", 50.0),
    ("_hos_acc", "Held-Out Negation Split (n=2,850)\n(Zero Negation Seen in Training)", 50.0),
]):
    vals = results_df[col_key].tolist()
    axes[ax_i].barh(y_pos, vals, color=bar_colors, edgecolor="#0f172a")
    axes[ax_i].set_yticks(y_pos)
    axes[ax_i].set_yticklabels(names if ax_i == 0 else [""] * len(names), fontsize=9)
    axes[ax_i].invert_yaxis()
    axes[ax_i].set_xlim(min(xmin, min(vals) - 4), 103.5)
    axes[ax_i].set_xlabel("Accuracy (%)")
    axes[ax_i].set_title(title, fontweight="bold", fontsize=10.5)
    for i, v in enumerate(vals):
        axes[ax_i].text(v + 0.4, i, f"{v:.2f}%", va="center", fontsize=8.3, fontweight="bold")

plt.suptitle("Phase 4: Honest Multi-Benchmark Architecture Comparison (Unseen-v3 Test vs. Zero-Template Gold vs. Held-Out Negation)", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_phase4_multi_benchmark_comparison.png", dpi=120, bbox_inches="tight")
plt.show()

# Confusion Matrix on Hard Gold-180 Set (Attention-BiLSTM, XLNet-Base, XLNet-Tagalog, Ensemble B)
fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
for ax, (lbl_m, pr_m) in zip(axes.ravel(), [
    ("9. Attention-BiLSTM (Gold-180)", trained_bundles["model_9_attention_bilstm"]["gold_probs"].argmax(axis=-1)),
    ("11. XLNet-Base English Baseline (Gold-180)", trained_bundles["model_11_xlnet_base"]["gold_probs"].argmax(axis=-1)),
    ("12. XLNet-Tagalog scaredmeow (Gold-180)", trained_bundles["model_12_xlnet_tagalog"]["gold_probs"].argmax(axis=-1)),
    ("Ensemble B: Val-Weighted Soft-Voting (Gold-180)", ens_b_gd.argmax(axis=-1)),
]):
    cm = confusion_matrix(y_gold_true, pr_m)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"], ax=ax)
    ax.set_title(lbl_m, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "08_gold180_confusion_matrices.png", dpi=120, bbox_inches="tight")
plt.show()

# Key-Phrase & Sentiment-Type Explainability Audit on Zero-Template Gold-180 Samples
print("\n=== Key-Phrase & Sentiment-Type Explainability Audit (Zero-Template Gold-180 Samples) ===")
audit_rows = []
for lang in ("english", "tagalog", "taglish"):
    for sty in ("negation", "concessive"):
        cand = gold_df[(gold_df["language"] == lang) & (gold_df["review_style"].str.contains(sty))]
        i = cand.index[0]
        feat = gold_ds.base_feats[i]
        ens_p = float(ens_b_gd[i, 1])
        audit_rows.append({
            "Lang": lang,
            "Style": gold_df.at[i, "review_style"],
            "True": gold_df.at[i, "sentiment"],
            "Rule Type": feat["sentiment_type"],
            "Rule Score": feat["net_score"],
            "Key Phrases": [p for p, _ in feat["matched_phrases"][:2]],
            "Ens-B P(Pos)": round(ens_p, 4),
            "Ens-B Pred": "Positive" if ens_p >= 0.5 else "Negative",
            "Review Snippet": gold_df.at[i, "review_text"][:92] + "...",
        })
display(pd.DataFrame(audit_rows))
```

#### Visual Output
![Phase 4 Multi-Benchmark Model & Ensemble Comparison](learning_curves/07_phase4_multi_benchmark_comparison.png)
![Gold-180 Confusion Matrices](learning_curves/08_gold180_confusion_matrices.png)

#### Line-by-Line Walkthrough
- **Lines 4–25 (Stacking Probability Tensors):**
  - Collects softmax probabilities `(N, 2)` from all **13 models** (`model_0`..`model_12`) into 3D stacks:
    - `V_stack`: `(13, 1500, 2)` (Validation)
    - `T_stack`: `(13, 1500, 2)` (Unseen-v3 Test)
    - `G_stack`: `(13, 180, 2)` (Gold-180)
    - `H_stack`: `(13, 2850, 2)` (Held-Out Negation)
- **Lines 28–68 (The 4 Distinct Ensemble Strategies — Strictly Test-Only Evaluation!):**
  - **Ensemble A — Equal Soft-Voting (Line 28):** `T_stack.mean(axis=0)`. Every model gets equal weight `1/13 ≈ 7.7%`. Simple, zero-parameter, but weak models dilute strong ones!
  - **Ensemble B — Validation-Weighted Soft-Voting (Lines 31–45):**
    - Parameterizes weights via softmax $w_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$ so $w_i > 0$ and $\sum_i w_i = 1$ automatically (unconstrained optimization over the probability simplex!).
    - Runs `scipy.optimize.minimize(..., method="BFGS")` minimizing **validation Negative Log-Likelihood (`log_loss`)** of $\sum_i w_i P_i(y \mid x)$ **strictly on `V_stack`** — never peeking at Test or Gold-180!
    - Computes `np.tensordot(w_main, T_stack, axes=(0, 0))` to blend all 13 probability distributions.
  - **Ensemble C — Majority Voting (Lines 48–52):** `(stack.argmax(axis=-1) == 1).mean(axis=0)`. Each model casts a hard binary vote (`0` or `1`), discarding confidence magnitude.
  - **Ensemble D — Rule-Augmented Gradient Boosting Meta-Learner (Lines 55–68):**
    - Stacks `13` model positive probabilities `P(Pos)` + `11` review-level rule features = **`24` meta-features** per review (`np.hstack([V_stack[:, :, 1].T, val_rmat])`).
    - Fits a shallow, regularized `GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.05)` strictly on validation (`y_val_true`) to learn non-linear meta-rules (e.g., *"when `has_negation == 1`, trust XLM-R over Rule-Based"*).
- **Lines 71–128 (`make_row` & Test-Only Honest Table):**
  - Notice Lines 80–83: For ensembles, `Val Acc` is explicitly shown as `"— (val-fit)"` because Ensembles B & D were fit on validation — reporting their validation accuracy would be circular/inflated!
  - Calls `eval_utils.bootstrap_accuracy_ci(...)` to compute 95% confidence intervals on every benchmark, plus exact per-language Gold-180 breakdown (`EN / TL / Taglish`).
- **Lines 131–159 (Paired McNemar Significance Tests on Gold-180):**
  - Runs exact two-sided binomial McNemar tests on 11 key model pairs (`Rule-Based vs XLM-R`, `XLNet-Base vs XLNet-Tagalog`, `XLNet-Tagalog vs XLM-R`, `XLM-R vs Ensemble B`, etc.).
- **Lines 162–169:** Exports full structured metrics to [`runs/newest_carsentimental_taglish_results.json`](runs/newest_carsentimental_taglish_results.json).
- **Lines 172–235:** Generates the 3-panel bar comparison chart ([`07_phase4_multi_benchmark_comparison.png`](learning_curves/07_phase4_multi_benchmark_comparison.png)), the 2×2 Gold-180 confusion matrix grid ([`08_gold180_confusion_matrices.png`](learning_curves/08_gold180_confusion_matrices.png)), and the **Key-Phrase & Sentiment-Type Explainability Audit** on tricky Gold-180 negation/concessive reviews.

#### What the Actual Results Say (Full 13-Model + 4-Ensemble Interpretation)

**1. Learned BFGS Validation Weights (`w_main`):**
- `10. XLM-R Transfer (2-Stage)`: **`0.6741`** (primary semantic backbone)
- `4. Basic RNN (tanh)`: **`0.2210`** (strong, well-calibrated scratch sequence complement — `ValLoss = 0.0817`)
- `9. Attention BiLSTM`: **`0.1008`** (strong bidirectional local/global attention — `ValLoss = 0.0699`)
- `0. Rule-Based Baseline`: **`0.0037`** (light lexical anchor)
- Remaining models: `~0.000` (automatically zeroed out by convex NLL minimization because their errors are correlated with or higher-loss than the top 4!).

**2. Why Ensemble B (`88.33%`) Beats Every Single Model & Every Other Ensemble on Gold-180:**
- **Ensemble B (`88.33%` Gold-180, `98.47%` Test)** beats standalone **XLM-R (`87.22%`)** by **`+1.11 pts`** (`EN 95.0% / TL 83.3% / Taglish 86.7%`)! Why? Blending calibrated XLM-R (`67.4%`) with diverse scratch sequence models (`32.2%`) resolves borderline cases where XLM-R hesitates near `0.50` while preserving XLM-R's semantic dominance.
- **Why Ensemble A (Equal, `76.11%`) and Ensemble C (Majority, `76.67%`) underperform XLM-R (`p = 0.0045`):** Giving 10 weaker scratch models `10/13 = 77%` of the vote lets them **outvote XLM-R (`1/13 = 7.7%`)** on zero-template phrasing!
- **Why Ensemble D (GB Meta, `99.47%` Test vs `74.44%` Gold-180):** Decision trees can exploit subtle validation-distribution thresholds to hit **`99.47%`** in-distribution (`generated_v3`), but those sharp axis-aligned splits overfit when moving out-of-distribution to Gold-180 (`74.44%`) and Held-Out Negation (`26.81%`). **Lesson:** Simple convex probability weighting (**Ensemble B**) generalizes far better under distribution shift than non-linear tree stacking (**Ensemble D**)!

**3. What McNemar Significance Tests Prove (`n = 180`):**
- `XLM-R` vs `Rule-Based` (`+12.78 pts`, `p = 0.0018`): **Statistically significant** (`B > A`).
- `XLM-R` vs `LSTM` (`+18.33 pts`, `p = 2.72e-5`) & vs `Attn-BiLSTM` (`+33.33 pts`, `p = 2.12e-13`): **Overwhelmingly significant**.
- `XLM-R` vs `XLNet-Base` (`+17.78 pts`, `p = 2.09e-5`) & vs `XLNet-Tagalog` (`+14.44 pts`, `p = 0.0002`): **Statistically significant**.
- `Ensemble B` vs `XLNet-Tagalog` (`+15.56 pts`, `p = 6.17e-5`): **Statistically significant**.
- `XLNet-Tagalog` (`72.78%`) vs `XLNet-Base` (`69.44%`) (`+3.33 pts`, `25` vs `31` discordant, `p = 0.5044`): Directional win overall (with a big `+11.7 pt` practical jump on Taglish!), though `n=180` is too small for a `3.3 pt` difference to reach `p < 0.05`.

---

### Cell 29, Cell 30 & Cell 31 (Code + Markdown) — Phase 4B: Full Confusion Matrices & Scientific Discussion

#### Code (Cell 30)
```python
# ==============================================================================
# PHASE 4B: Confusion Matrices on Validation (n=1,500), Test (n=1,500) & HOS (n=2,850)
# ==============================================================================
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from trilingual_ensemble_package import MODEL_DISPLAY_NAMES, ORDERED_MODEL_KEYS

plots_dir = Path("learning_curves")
plots_dir.mkdir(parents=True, exist_ok=True)

in_memory = all(
    name in globals()
    for name in ("trained_bundles", "y_val_true", "y_test_true", "V_stack", "T_stack", "w_main")
)

if in_memory:
    print("Using in-memory predictions from Phase 4 (instant)...")
    val_y = np.asarray(y_val_true, dtype=int)
    test_y = np.asarray(y_test_true, dtype=int)
    val_preds = {k: trained_bundles[k]["val_probs"].argmax(axis=-1) for k in ORDERED_MODEL_KEYS}
    test_preds = {k: trained_bundles[k]["test_probs"].argmax(axis=-1) for k in ORDERED_MODEL_KEYS}
    ens_b_val_pred = np.tensordot(w_main, V_stack, axes=(0, 0)).argmax(axis=-1)
    ens_b_test_pred = np.tensordot(w_main, T_stack, axes=(0, 0)).argmax(axis=-1)
else:
    print("Running standalone from `packaged_newest_trilingual/` (no retraining needed)...")
    from trilingual_ensemble_package import PackagedTrilingualCarSentimentAnalyzer

    df_all = pd.read_csv("car_reviews_10000_balanced_trilingual.csv")
    df_all = df_all.dropna(subset=["review_text", "label", "sentiment"]).copy()
    df_all["review_text"] = df_all["review_text"].astype(str).str.strip()
    df_all = df_all[df_all["review_text"].str.len() > 0].drop_duplicates(subset=["review_text"]).reset_index(drop=True)
    df_all["label"] = df_all["label"].astype(int)

    v3_df = df_all[df_all["source"] == "generated_v3"].reset_index(drop=True)
    v3_strat = v3_df["language"].astype(str) + "_" + v3_df["label"].astype(str) + "_" + v3_df["review_style"].astype(str)
    _val_df, _test_df = train_test_split(v3_df, test_size=0.50, random_state=42, stratify=v3_strat)
    val_y = _val_df["label"].to_numpy(dtype=int)
    test_y = _test_df["label"].to_numpy(dtype=int)

    analyzer = PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")
    val_out = analyzer.predict_batch(_val_df["review_text"].tolist(), batch_size=64)
    test_out = analyzer.predict_batch(_test_df["review_text"].tolist(), batch_size=64)

    val_preds = {
        k: np.array([1 if r["per_model_prob_pos"][MODEL_DISPLAY_NAMES[k]] >= 0.5 else 0 for r in val_out], dtype=int)
        for k in ORDERED_MODEL_KEYS
    }
    test_preds = {
        k: np.array([1 if r["per_model_prob_pos"][MODEL_DISPLAY_NAMES[k]] >= 0.5 else 0 for r in test_out], dtype=int)
        for k in ORDERED_MODEL_KEYS
    }
    ens_b_val_pred = np.array([1 if r["ensemble_weighted_prob_pos"] >= 0.5 else 0 for r in val_out], dtype=int)
    ens_b_test_pred = np.array([1 if r["ensemble_weighted_prob_pos"] >= 0.5 else 0 for r in test_out], dtype=int)


# PURPOSE: Draw a styled 2x2 confusion matrix subplot with raw counts and row-normalized percentages plus overall accuracy.
def _plot_cm(ax, y_true, y_pred, title, cmap="Blues"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    acc = accuracy_score(y_true, y_pred) * 100.0
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax,
    )
    ax.set_title(f"{title}\n(n={len(y_true):,} | Acc={acc:.2f}%)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")


# 1. Validation (n=1,500) & Unseen-v3 Test (n=1,500) Confusion Matrix Grid
fig, axes = plt.subplots(2, 4, figsize=(21.0, 9.5))

val_panels = [
    ("10. XLM-R Transfer — Validation", val_preds["model_10_xlmr_transfer"]),
    ("11. XLNet-Base — Validation", val_preds["model_11_xlnet_base"]),
    ("12. XLNet-Tagalog — Validation", val_preds["model_12_xlnet_tagalog"]),
    ("Ensemble B (Val-Weighted, val-fit) — Validation", ens_b_val_pred),
]
test_panels = [
    ("10. XLM-R Transfer — Unseen-v3 Test", test_preds["model_10_xlmr_transfer"]),
    ("11. XLNet-Base — Unseen-v3 Test", test_preds["model_11_xlnet_base"]),
    ("12. XLNet-Tagalog — Unseen-v3 Test", test_preds["model_12_xlnet_tagalog"]),
    ("Ensemble B (Val-Weighted) — Unseen-v3 Test", ens_b_test_pred),
]

for col_i, (title, preds) in enumerate(val_panels):
    _plot_cm(axes[0, col_i], val_y, preds, title, cmap="Blues")

for col_i, (title, preds) in enumerate(test_panels):
    _plot_cm(axes[1, col_i], test_y, preds, title, cmap="Greens")

plt.suptitle(
    "Confusion Matrices on Full Validation (n=1,500) and Unseen-v3 Test (n=1,500) Splits",
    fontsize=13,
    fontweight="bold",
    y=1.01,
)
plt.tight_layout()
plt.savefig(plots_dir / "09_val_test_confusion_matrices.png", dpi=120, bbox_inches="tight")
plt.show()

# 2. Full Confusion-Matrix Breakdown Table (TN / FP / FN / TP) Across All 13 Models + Ensemble B
cm_rows = []
for split_name, y_t, pred_map, ens_p in [
    ("Validation (n=1,500)", val_y, val_preds, ens_b_val_pred),
    ("Unseen-v3 Test (n=1,500)", test_y, test_preds, ens_b_test_pred),
]:
    entries = [(MODEL_DISPLAY_NAMES[k], pred_map[k]) for k in ORDERED_MODEL_KEYS]
    ens_label = (
        "Ensemble B: Val-Weighted (val-fit)"
        if split_name.startswith("Validation")
        else "Ensemble B: Val-Weighted"
    )
    entries.append((ens_label, ens_p))
    for model_name, y_p in entries:
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        cm_rows.append({
            "Split": split_name,
            "Model": model_name,
            "N": int(len(y_t)),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "Acc (%)": round(accuracy_score(y_t, y_p) * 100.0, 2),
            "Precision (%)": round(precision_score(y_t, y_p, zero_division=0) * 100.0, 2),
            "Recall (%)": round(recall_score(y_t, y_p, zero_division=0) * 100.0, 2),
            "F1 (%)": round(f1_score(y_t, y_p, zero_division=0) * 100.0, 2),
        })

cm_summary_df = pd.DataFrame(cm_rows)
print("\n=== Validation (n=1,500) Confusion-Matrix Summary (All 13 Models + Ensemble B) ===")
display(cm_summary_df[cm_summary_df["Split"] == "Validation (n=1,500)"].drop(columns=["Split"]).reset_index(drop=True))
print("\n=== Unseen-v3 Test (n=1,500) Confusion-Matrix Summary (All 13 Models + Ensemble B) ===")
display(cm_summary_df[cm_summary_df["Split"] == "Unseen-v3 Test (n=1,500)"].drop(columns=["Split"]).reset_index(drop=True))

# 3. Held-Out Negation Split (n=2,850) Confusion Matrices (when available from Phase 3/4 in-session)
if all(name in globals() for name in ("hos_test_probs", "y_hos_true", "ens_b_hos")):
    hos_y = np.asarray(y_hos_true, dtype=int)
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.7))
    hos_panels = [
        ("9. Attention-BiLSTM — Held-Out Negation", hos_test_probs["model_9_attention_bilstm"].argmax(axis=-1)),
        ("10. XLM-R Transfer — Held-Out Negation", hos_test_probs["model_10_xlmr_transfer"].argmax(axis=-1)),
        ("Ensemble B (Val-Weighted) — Held-Out Negation", ens_b_hos.argmax(axis=-1)),
    ]
    for col_i, (title, preds) in enumerate(hos_panels):
        _plot_cm(axes[col_i], hos_y, preds, title, cmap="Oranges")
    plt.suptitle(
        "Confusion Matrices on Held-Out Negation Stress Test (n=2,850 — Zero Negation in Training)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(plots_dir / "10_hos_negation_confusion_matrices.png", dpi=120, bbox_inches="tight")
    plt.show()
else:
    print("\nNote: Run Phase 3 (Held-Out Negation cell) + Phase 4 in-session to also plot the n=2,850 Held-Out Negation confusion matrices.")
```

#### Visual Output
![Validation and Unseen-v3 Test Confusion Matrices](learning_curves/09_val_test_confusion_matrices.png)

#### Line-by-Line Walkthrough (Cell 30)
- **Lines 17–60 (Dual-Mode Execution — In-Memory OR Standalone):**
  - Checks `in_memory = all(name in globals() for name in ("trained_bundles", "y_val_true", ...))`.
  - If Phase 4 ran earlier in the session, plots instantaneously from RAM; otherwise loads `PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")` and scores `val_df` + `test_df` standalone in ~15 seconds with zero retraining!
- **Lines 62–109:** Plots the 2×4 confusion matrix grid (`XLM-R`, `XLNet-Base`, `XLNet-Tagalog`, `Ensemble B`) for Validation (`n=1,500`, Blues) and Unseen-v3 Test (`n=1,500`, Greens) to [`learning_curves/09_val_test_confusion_matrices.png`](learning_curves/09_val_test_confusion_matrices.png).
- **Lines 112–144:** Extracts exact `TN / FP / FN / TP`, `Accuracy`, `Precision`, `Recall`, and `F1` across all 13 models + Ensemble B for both splits.
- **Lines 147–167:** If Held-Out Negation probabilities are in memory, also plots `10_hos_negation_confusion_matrices.png` (`n=2,850`).
- **Cell 31 (Markdown):** Summarizes the scientific discussion (dataset template saturation vs. hard benchmarks, why scratch models fail OOD negation while pretrained transformers succeed, and why eval-mode unsmoothed CE prevents misleading curves).

---

## Phase 5 — Offline Packaging, Instant Reload & Tkinter Desktop GUI (Cells 32–37)

### Cell 32 & Cell 33 (Code) — Phase 5A: Self-Contained Offline Packaging (`packaged_newest_trilingual/`)

#### Code (Cell 33)
```python
# CELL PURPOSE: Bundle all 13 trained checkpoints, train-only vocab/lexicon, BFGS weights, GB meta-learner, and 3 offline transformer tokenizers/configs into packaged_newest_trilingual/.
# ==============================================================================
# PHASE 5A: Package All 11 Trained Models + Ensembles Into Offline Bundle
# ==============================================================================
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

import trilingual_ensemble_package as pkg_mod
from trilingual_ensemble_package import (
    ORDERED_MODEL_KEYS,
    SCRATCH_CLASS_MAP,
    TRANSFORMER_MODEL_SPECS,
    clean_online_text,
    compile_phrases,
    extract_rule_and_sentiment_features,
    preprocess_and_tokenize,
    save_trilingual_package,
)

# Standalone-safe packaging: rebuilds exact train-only vocab, lexicon & val-fitted GB meta
# directly from saved artifacts + checkpoints_dl_course/ if run in a fresh kernel!
PKG_DIR = Path("packaged_newest_trilingual")
CKPT_SRC = Path("checkpoints_dl_course")
SEED = 42

df_all = pd.read_csv("car_reviews_10000_balanced_trilingual.csv")
df_all["review_text"] = df_all["review_text"].astype(str).str.strip()
df_all["label"] = df_all["label"].astype(int)

tr_df = df_all[df_all["source"] != "generated_v3"].reset_index(drop=True)
v3_df = df_all[df_all["source"] == "generated_v3"].reset_index(drop=True)
v3_strat = v3_df["language"].astype(str) + "_" + v3_df["label"].astype(str) + "_" + v3_df["review_style"].astype(str)
va_df, _ = train_test_split(v3_df, test_size=0.50, random_state=SEED, stratify=v3_strat)
va_df = va_df.reset_index(drop=True)

# 1) Rebuild exact train-only vocabulary (min_freq=2, max_size=12000)
counts = Counter()
for t in tr_df["review_text"]:
    counts.update(preprocess_and_tokenize(t))
itos = ["<PAD>", "<UNK>"]
stoi = {"<PAD>": 0, "<UNK>": 1}
for w, f in counts.most_common(12000):
    if f >= 2 and w not in stoi:
        stoi[w] = len(itos)
        itos.append(w)

# 2) Load saved key phrases & rebuild exact train-only HYBRID_LEXICON
SENTIMENT_KEY_PHRASES = {
    "worth every cent": 3.4, "worth every penny": 3.4, "highly recommend": 3.2,
    "trouble free": 3.0, "trouble-free": 3.0, "not bad": 2.0, "no complaints": 3.0,
    "never failed": 3.0, "zero stress": 2.8, "breath of fresh air": 3.0,
    "earned my trust": 3.0, "exceeds all expectations": 3.4, "best vehicle": 3.0,
    "handles like a dream": 3.2, "top performer": 2.8, "so far so good": 2.2,
    "smooth and natural": 2.6, "five star": 3.2, "five-star": 3.2, "zero creaks": 2.6,
    "nothing to complain": 2.8, "would gladly pick": 3.0, "earned every bit": 2.6,
    "walang problema": 3.2, "hindi masama": 2.2, "hindi ka magsisisi": 3.2,
    "sobrang sulit": 3.4, "napakakomportable": 3.0, "lubos kong inirerekomenda": 3.4,
    "walang reklamo": 3.0, "sulit ang bayad": 3.2, "hindi nagkaproblema": 3.2,
    "tahimik ang biyahe": 2.8, "napakahusay": 3.0, "hindi ako binigo": 3.0,
    "walang sakit ng ulo": 3.2, "tunay na maaasahan": 3.2, "pipiliin ko ulit": 3.0,
    "sulit bawat sentimo": 3.4, "walang stress": 2.8, "magandang karanasan": 2.8,
    "super sulit": 3.4, "very reliable": 3.2, "zero sakit ng ulo": 3.2,
    "walang hassle": 3.0, "hindi nakakapagsisi": 3.0, "solid ang handling": 2.8,
    "smooth ng ride": 2.8, "worth it talaga": 3.2, "hindi nakaka-stress": 2.8,
    "best car": 3.0, "tahimik ang cabin": 2.8, "sulit ang fuel economy": 2.8,
    "not worth": -3.4, "never buy again": -3.6, "complete letdown": -3.5,
    "waste of money": -3.6, "money pit": -3.6, "cannot recommend": -3.4,
    "save your money": -3.4, "anything but helpful": -3.0, "nowhere near enjoyable": -3.4,
    "ruined my trust": -3.5, "not dependable": -3.4, "not reliable": -3.4,
    "look elsewhere": -3.0, "overpriced disappointment": -3.5, "falls far short": -3.2,
    "not a smart buy": -3.2, "expensive lesson": -3.0, "regret this purchase": -3.5,
    "never buy from this brand": -3.6, "cheap hard plastics": -2.8, "too many defects": -3.4,
    "hindi sulit": -3.4, "hindi maaasahan": -3.4, "sayang ang pera": -3.6,
    "hindi ko mairerekomenda": -3.5, "nakakadismaya talaga": -3.5, "puro sira": -3.5,
    "hindi komportable": -2.8, "sobrang maingay": -2.8, "hindi nagtagal": -3.0,
    "laging nasisira": -3.5, "hindi maganda": -2.8, "nagsisisi ako": -3.4,
    "malaking pagkabigo": -3.5, "hindi karapat-dapat": -3.4, "sirang tiwala": -3.4,
    "huwag bilhin": -3.5, "sayang sa pera": -3.6, "hindi kailanman bibili": -3.6,
    "hindi worth it": -3.4, "nakaka-disappoint": -3.4, "laging nasa casa": -3.4,
    "sayang sa budget": -3.4, "hindi reliable": -3.4, "ang bilis masira": -3.4,
    "sobrang hassle": -3.2, "never again": -3.5, "not recommended": -3.4,
    "hindi dependable": -3.4, "hindi sulit ang maintenance": -3.2,
}

car_tokens = set()
for cm in df_all["car_model"].unique():
    car_tokens.update(re.findall(r"[a-z]+", str(cm).lower()))

EXCLUDE_TERMS = car_tokens | pkg_mod.NEGATION_CUES | pkg_mod.CONTRAST_WORDS | {
    "a", "an", "the", "and", "or", "if", "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did", "i", "it", "its",
    "my", "me", "this", "that", "these", "those", "all", "both", "every", "ever", "car", "vehicle", "model",
    "drive", "driving", "miles", "months", "year", "years", "day", "days", "week", "weeks", "hour", "hours",
    "road", "roads", "highway", "city", "fuel", "economy", "mileage", "gas", "engine", "seat", "seats",
    "cabin", "interior", "exterior", "door", "doors", "trunk", "cargo", "screen", "dealer", "dealership",
    "warranty", "service", "maintenance", "price", "money", "suspension", "steering", "transmission", "brakes",
    "ang", "ng", "sa", "na", "mga", "ay", "ko", "ako", "ito", "iyan", "iyon", "at", "o", "para", "may",
    "mayroon", "aking", "kong", "nito", "nang", "isang", "mula", "hanggang", "mas", "din", "rin", "lang",
    "lamang", "bilang", "bawat", "lahat", "sasakyan", "kotse", "biyahe", "pagmamaneho", "kalsada", "loob",
    "upuan", "presyo", "pera", "buwan", "taon", "araw", "oras", "makina", "gulong", "gasolina", "pinto",
    "serbisyo", "garantiya", "kabina", "tablero", "trapiko", "trapik", "klima", "sistema", "bahagi", "modelo",
}
MANUAL_REFINEMENTS = {
    "excellent": 3.2, "amazing": 3.0, "incredible": 3.0, "reliable": 2.8, "dependable": 2.8,
    "comfortable": 2.4, "smooth": 2.2, "enjoyable": 2.4, "impressed": 2.6, "impressive": 2.6,
    "effortless": 2.4, "generous": 2.0, "plush": 2.2, "quiet": 2.0, "affordable": 2.2, "love": 2.8,
    "disappointed": -3.2, "disappointment": -3.2, "terrible": -3.4, "awful": -3.4, "bad": -3.2,
    "problematic": -3.0, "defects": -3.2, "rattles": -2.6, "overpriced": -3.0, "regret": -3.2,
    "sloppy": -2.8, "harsh": -2.4, "cramped": -2.4, "flimsy": -2.6, "misfire": -2.8, "leak": -2.8,
    "aggravating": -3.2, "poorly": -3.0, "unacceptable": -3.2, "worst": -3.5, "letdown": -3.2,
    "sulit": 3.0, "swabe": 2.6, "maganda": 2.4, "napakaganda": 3.0, "mahusay": 2.8, "napakahusay": 3.2,
    "maaasahan": 2.8, "komportable": 2.4, "tahimik": 2.2, "matipid": 2.6, "tipid": 2.5, "solid": 2.5,
    "worth": 2.2, "kamangha": 2.8, "kasiya": 2.5, "maluwag": 2.2, "maayos": 2.3, "panalo": 2.8,
    "pangit": -3.2, "sira": -3.2, "sirain": -3.4, "nakakadismaya": -3.5, "dismayado": -3.2,
    "maingay": -2.4, "sayang": -2.8, "hassle": -2.8, "palpak": -3.4, "masama": -3.0, "malala": -3.0,
    "mahal": -2.0, "masikip": -2.4, "kalawang": -2.8, "pagkabigo": -3.2, "nakakainis": -3.0,
}

pos_c, neg_c = Counter(), Counter()
for txt, lbl in zip(tr_df["review_text"], tr_df["label"]):
    ws = [t for t in preprocess_and_tokenize(txt) if t.isalpha() and len(t) >= 3 and t not in EXCLUDE_TERMS]
    (pos_c if lbl == 1 else neg_c).update(ws)
tot_p, tot_n = sum(pos_c.values()), sum(neg_c.values())
all_w = set(pos_c) | set(neg_c)
v_n = len(all_w)
HYBRID_LEXICON = {}
for w in all_w:
    if pos_c[w] + neg_c[w] < 5:
        continue
    lo = math.log((pos_c[w] + 1.0) / (tot_p + v_n)) - math.log((neg_c[w] + 1.0) / (tot_n + v_n))
    if abs(lo) >= 0.45:
        HYBRID_LEXICON[w] = round(float(np.clip(lo * 1.4, -3.5, 3.5)), 3)
HYBRID_LEXICON.update(MANUAL_REFINEMENTS)

# 3) Load val_weights from saved Phase 4 JSON & fit val-only GB meta-learner cleanly
with open("runs/newest_carsentimental_taglish_results.json", encoding="utf-8") as f:
    res_json = json.load(f)
val_weights = res_json["val_weights_main"]

# Compute val predictions from the 11 saved checkpoints to fit the exact GB meta-learner
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
comp_phrases = compile_phrases(SENTIMENT_KEY_PHRASES)
va_texts = va_df["review_text"].tolist()
va_feats = [extract_rule_and_sentiment_features(t, HYBRID_LEXICON, comp_phrases) for t in va_texts]
va_ids_list = [[stoi.get(tok, 1) for tok in f["tokens"]] or [1] for f in va_feats]

transformer_toks = {}
transformer_cfgs = {}
for tk_key, tspec in TRANSFORMER_MODEL_SPECS.items():
    if (CKPT_SRC / f"{tk_key}.pt").exists():
        try:
            transformer_toks[tk_key] = AutoTokenizer.from_pretrained(tspec["hf_name"], local_files_only=True)
            transformer_cfgs[tk_key] = AutoConfig.from_pretrained(tspec["hf_name"], num_labels=2, local_files_only=True)
        except Exception:
            transformer_toks[tk_key] = AutoTokenizer.from_pretrained(tspec["hf_name"])
            transformer_cfgs[tk_key] = AutoConfig.from_pretrained(tspec["hf_name"], num_labels=2)

active_pkg_keys = [k for k in ORDERED_MODEL_KEYS if (CKPT_SRC / f"{k}.pt").exists()]

val_p_pos_cols = []
with torch.inference_mode():
    for k in active_pkg_keys:
        if k in TRANSFORMER_MODEL_SPECS:
            mx = AutoModelForSequenceClassification.from_config(transformer_cfgs[k])
            mx.load_state_dict(torch.load(CKPT_SRC / f"{k}.pt", map_location="cpu", weights_only=True))
            mx.to(device).eval()
            ps = []
            tok_use = transformer_toks[k]
            for st in range(0, len(va_texts), 64):
                enc = tok_use(va_texts[st : st + 64], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    lg = mx(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
                ps.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
            val_p_pos_cols.append(np.concatenate(ps))
            del mx
            torch.cuda.empty_cache()
        else:
            m = SCRATCH_CLASS_MAP[k](len(itos))
            m.load_state_dict(torch.load(CKPT_SRC / f"{k}.pt", map_location="cpu", weights_only=True))
            m.to(device).eval()
            ps = []
            for st in range(0, len(va_texts), 128):
                ed = min(st + 128, len(va_texts))
                b_ids = va_ids_list[st:ed]
                b_f = va_feats[st:ed]
                ml = max(len(x) for x in b_ids)
                ids_t = torch.zeros((ed - st, ml), dtype=torch.long, device=device)
                len_t = torch.tensor([len(x) for x in b_ids], dtype=torch.long, device=device)
                tr_t = torch.zeros((ed - st, ml, 4), dtype=torch.float32, device=device)
                rr_t = torch.tensor([f["review_rule_vec"] for f in b_f], dtype=torch.float32, device=device)
                for ii in range(ed - st):
                    L = len(b_ids[ii])
                    ids_t[ii, :L] = torch.tensor(b_ids[ii], dtype=torch.long, device=device)
                    tri = b_f[ii]["token_rules"][:L]
                    while len(tri) < L:
                        tri.append([0.0] * 4)
                    tr_t[ii, :L] = torch.tensor(tri, dtype=torch.float32, device=device)
                lg = m(ids_t, len_t, tr_t, rr_t)
                ps.append(torch.softmax(lg, dim=-1)[:, 1].cpu().numpy())
            val_p_pos_cols.append(np.concatenate(ps))
            del m

X_meta_val = np.hstack([np.column_stack(val_p_pos_cols), np.array([f["review_rule_vec"] for f in va_feats], dtype=np.float32)])
gb_meta_pkg = GradientBoostingClassifier(n_estimators=70, max_depth=2, learning_rate=0.05, random_state=SEED)
gb_meta_pkg.fit(X_meta_val, va_df["label"].to_numpy())

extra_transformers_pkg = {
    tk_key: (transformer_toks[tk_key], transformer_cfgs[tk_key])
    for tk_key in active_pkg_keys
    if tk_key in TRANSFORMER_MODEL_SPECS and tk_key != "model_10_xlmr_transfer"
}

# [SYLLABUS - Phase 5: Save Self-Contained Offline Model Package]
save_trilingual_package(
    package_dir=PKG_DIR,
    vocab_stoi=stoi,
    vocab_itos=itos,
    hybrid_lexicon=HYBRID_LEXICON,
    key_phrases=SENTIMENT_KEY_PHRASES,
    val_weights=val_weights,
    gb_meta_model=gb_meta_pkg,
    xlmr_tokenizer=transformer_toks["model_10_xlmr_transfer"],
    xlmr_config=transformer_cfgs["model_10_xlmr_transfer"],
    checkpoint_dir=CKPT_SRC,
    metadata={"source_notebook": "newest_carsentimental_taglish.ipynb", "split": "source_disjoint_70_15_15"},
    extra_transformers=extra_transformers_pkg,
    model_keys=active_pkg_keys,
)
```

#### Line-by-Line Walkthrough
- **Lines 29–43:** Standalone-safe reload of `car_reviews_10000_balanced_trilingual.csv` recreating the exact `tr_df` (`7,000`) and `va_df` (`1,500`) split.
- **Lines 46–142:** Deterministically rebuilds the exact train-only vocabulary (`3,549` tokens) and `HYBRID_LEXICON` (`2,481` words + `103` key phrases).
- **Lines 145–215:**
  - Loads BFGS `val_weights` from `runs/newest_carsentimental_taglish_results.json`.
  - Discovers all saved checkpoints in `checkpoints_dl_course/` matching `ORDERED_MODEL_KEYS` (`active_pkg_keys` = all 13 models!).
  - Runs `torch.inference_mode()` across all 13 checkpoints on `va_df` (`1,500` rows) to build `X_meta_val` (`1500 × 24`) and fit `gb_meta_pkg`.
- **Lines 217–238:** Calls `save_trilingual_package(...)`, bundling all 13 `.pt` checkpoints, vocab, lexicon, key phrases, BFGS weights, GB meta-learner, and **all 3 offline transformer tokenizers + configs** (`xlmr`, `xlnet_base`, `xlnet_tagalog`) into [`packaged_newest_trilingual/`](packaged_newest_trilingual/).

---

### Cell 34 & Cell 35 (Code) — Phase 5B: Instant Standalone Offline Inference (Zero Retraining!)

#### Code (Cell 35)
```python
# CELL PURPOSE: Load the self-contained offline 13-model + 4-ensemble package in one line (no retraining) and run live predictions on 5 tricky trilingual reviews.
# ==============================================================================
# PHASE 5B: Instant Standalone Offline Reload & Inference (ZERO Retraining!)
# ==============================================================================
import pandas as pd
from trilingual_ensemble_package import PackagedTrilingualCarSentimentAnalyzer

# [PACKAGED INFERENCE: Load All 11 Trained Models + Ensembles Offline in 1 Line]
analyzer = PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")
print(f"Loaded packaged analyzer `{analyzer.version}` on `{analyzer.device}` (100% offline, 0 training cells run!)")

live_reviews = [
    ("EN Positive",       "Not a single squeak or warning chime in two years; fuel economy is stellar."),
    ("TL Positive",       "Hindi ako binigo ng sasakyang ito, walang problema at sobrang sulit para sa pamilya."),
    ("Taglish Positive",  "Akala ko mabitin sa hatak paakyat ng Tagaytay, pero hindi pala hirap at walang hassle!"),
    ("Taglish Negative",  "Pogi nga ang exterior design, pero puro sira ang gearbox at laging nasa casa. Hindi worth it!"),
    ("EN Negative",       "Looks upscale parked outside, yet it is nowhere near dependable and service is not helpful."),
]

rows_live = []
for tag, txt in live_reviews:
    res = analyzer.predict(txt)
    rows_live.append({
        "Case": tag,
        "Final Verdict": res["prediction"],
        "Confidence": f"{res['confidence']*100:.1f}%",
        "Weighted P(Pos)": res["ensemble_weighted_prob_pos"],
        "Equal P(Pos)": res["ensemble_equal_prob_pos"],
        "XLM-R P(Pos)": res["per_model_prob_pos"].get("10. XLM-R Transfer (2-Stage)"),
        "XLNet-Base P(Pos)": res["per_model_prob_pos"].get("11. XLNet-Base (English Baseline)"),
        "XLNet-TL P(Pos)": res["per_model_prob_pos"].get("12. XLNet-Tagalog (scaredmeow)"),
        "Rule Type": res["rule_sentiment_type"],
        "Matched Phrases": [p for p, _ in res["matched_phrases"][:2]],
    })

display(pd.DataFrame(rows_live))
print("\nTo launch the desktop GUI app anytime without opening Jupyter, run:")
print("  conda activate tf_gpu && python car_sentiment_tkinter_app.py")
```

#### Line-by-Line Walkthrough
- **Line 8:** `analyzer = PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")` loads all **13 trained models + 4 ensembles** onto CUDA in ~3–5 seconds with **zero internet access and zero training cells run**!
- **Lines 11–35:** Scores 5 realistic, tricky trilingual test reviews (English negation positive, Tagalog negation positive, Taglish negation positive, Taglish concessive negative, English concessive negative) and prints side-by-side `Ensemble B`, `Ensemble A`, `XLM-R`, `XLNet-Base`, `XLNet-Tagalog`, `Rule Type`, and `Matched Phrases`.

---

### Cell 36 & Cell 37 (Code) — Phase 5C: One-Click Tkinter Desktop GUI Launcher

#### Code (Cell 37)
```python
# CELL PURPOSE: Reload the Tkinter GUI module, reuse the in-memory GPU analyzer if already loaded, and launch the offline Car Sentiment Desktop App.
# ==============================================================================
# PHASE 5C: 100% Standalone Tkinter Desktop GUI Cell (Runs Directly — Zero Retraining!)
# ==============================================================================
import importlib
from pathlib import Path

import car_sentiment_tkinter_app as tk_app
from trilingual_ensemble_package import PackagedTrilingualCarSentimentAnalyzer

importlib.reload(tk_app)

pkg_dir = Path("packaged_newest_trilingual").resolve()
assert (pkg_dir / "bundle_manifest.pt").exists(), (
    f"Packaged model not found at {pkg_dir}. Run Phase 5A once to build the package."
)

# Reuse already-loaded analyzer from Phase 5B if present, otherwise load directly from disk
if not isinstance(globals().get("analyzer"), PackagedTrilingualCarSentimentAnalyzer):
    analyzer = PackagedTrilingualCarSentimentAnalyzer.load(pkg_dir)

print(
    f"Loaded Trilingual Packaged Bundle on `{analyzer.device}` "
    f"| Version: {analyzer.version} | {len(analyzer.ordered_model_keys)} Models + 4 Ensembles"
)

# Launch the interactive Tkinter GUI window directly in this cell (auto-detects X11/XWayland DISPLAY)
tk_app.launch_trilingual_tkinter_gui(analyzer, pkg_dir=pkg_dir)
```

#### Line-by-Line Walkthrough
- **Line 10 (`importlib.reload(tk_app)`):** Ensures any edits made to `car_sentiment_tkinter_app.py` take effect immediately without restarting the Jupyter kernel.
- **Lines 18–19 (VRAM Reuse Guard):** `if not isinstance(globals().get("analyzer"), PackagedTrilingualCarSentimentAnalyzer): analyzer = ...` — if you already ran Phase 5B, Cell 37 reuses the exact in-memory GPU `analyzer` instead of loading a duplicate 2 GB copy!
- **Line 27:** Calls `tk_app.launch_trilingual_tkinter_gui(analyzer, pkg_dir=pkg_dir)`, auto-detecting your Hyprland XWayland `DISPLAY=:1` and opening the desktop GUI directly.

---

## Companion Python Modules — Line-by-Line Technical Breakdown

### 1. [`eval_utils.py`](eval_utils.py) — Statistical Rigor & Experiment Hygiene
- **`bootstrap_accuracy_ci` (L32–75):** Instead of allocating a massive `(2000, N)` resample index matrix, uses the exact mathematical equivalence: resampling $N$ binary indicators $\mathbb{I}[\hat{y}_i = y_i]$ with replacement $B=2000$ times has the **exact same distribution** as drawing $\text{Binomial}(N, \hat{p}) / N$! Takes microseconds and gives exact 2.5th / 97.5th percentile 95% CIs.
- **`per_slice_metrics` & `worst_slice_metric` (L89–149):** Computes accuracy, 95% CI, macro-F1, and log-loss per language or review style, and explicitly identifies the *weakest slice* so strong English performance can't mask weak Tagalog performance.
- **`mcnemar_test` & `paired_comparison_table` (L152–254):** Compares two models **on the exact same examples** by counting discordant pairs: $n_{10}$ (`A` right, `B` wrong) vs. $n_{01}$ (`A` wrong, `B` right). Under the null hypothesis that both models have equal error rates, $n_{10} \sim \text{Binomial}(n_{10}+n_{01}, 0.5)$. Computes both the exact two-sided binomial p-value (`scipy.stats.binomtest`, valid even for small $n$) and Edwards' continuity-corrected $\chi^2 = \frac{(|n_{10}-n_{01}|-1)^2}{n_{10}+n_{01}}$.
- **`compare_runs_slices` (L356–406):** Automated regression guard that compares two run JSONs across every language & style slice and flags `REGRESSION` if any slice drops by more than `1.0` percentage point.

---

### 2. [`trilingual_ensemble_package.py`](trilingual_ensemble_package.py) — Offline Deployment Engine
- **Constants & Preprocessing Parity (L37–211):** Mirrors Cell 6 and Cell 8 (`clean_online_text`, `CURATED_TYPO_MAP`, `extract_rule_and_sentiment_features`, `ORDERED_MODEL_KEYS` for all 13 models, `TRANSFORMER_MODEL_SPECS` mapping `xlmr`, `xlnet_base`, `xlnet_tagalog` to their local subfolder names).
- **Model Definitions Parity (L217–479):** Exact PyTorch class definitions for Models 0–9 (`SCRATCH_CLASS_MAP`) so `.load_state_dict(..., weights_only=True)` loads saved checkpoints safely without pickle code execution.
- **`save_trilingual_package` (L485–580):** Copies all active `.pt` checkpoints into `checkpoints/`, exports every transformer's tokenizer + `config.json` into local directories (`xlmr_tokenizer/`, `xlnet_base_tokenizer/`, `xlnet_tagalog_tokenizer/`), saves `bundle_manifest.pt` (`version: 5.1.0-trilingual-rule-guided-13model-ensemble`), and writes a human-readable [`package_info.json`](packaged_newest_trilingual/package_info.json).
- **`PackagedTrilingualCarSentimentAnalyzer` (L583–729):**
  - Loads `self.ordered_model_keys` dynamically from `bundle_manifest.pt` (backward-compatible with older 11-model bundles!).
  - Loads all 10 scratch models and all 3 transformers using `local_files_only=True` and `AutoModelForSequenceClassification.from_config(cfg)` — **zero HuggingFace Hub network requests ever happen at inference time!**
  - **`predict_batch` (L646–726):** Runs `@torch.inference_mode()` batched inference across all 10 scratch models and all 3 transformers (using `bfloat16` autocast on GPU), stacks `(13, N, 2)` probabilities, computes all 4 ensembles (`Weighted`, `Equal`, `Majority`, `GB Meta`), and returns a rich dictionary with verdict, confidence, rule breakdown, matched phrases, and every individual model's `P(Positive)`.

---

### 3. [`car_sentiment_tkinter_app.py`](car_sentiment_tkinter_app.py) — Offline Desktop GUI
- **`CarSentimentTkApp` (L56–399):** Dark-slate (`#0f172a` / `#1e293b`) `ttk` interface with:
  - 5 one-click sample presets covering English, Tagalog, Taglish Negation Positive, Taglish Concessive Negative, and English Negation Negative (`SAMPLE_REVIEWS`, L32–53).
  - Left panel: Color-coded Ensemble B verdict banner (`#16a34a` green for Positive / `#dc2626` red for Negative), confidence score, and full Option 1 Rule-Based & Sentiment-Type breakdown (Rule Type, Net Score, Negation/Contrast counts, matched key phrases, all 4 ensemble probabilities).
  - Right panel: Live 18-row `ttk.Treeview` listing all **13 individual models** (including `10. XLM-R Transfer`, `11. XLNet-Base (English Baseline)`, and `12. XLNet-Tagalog (scaredmeow)`) + divider + **4 ensembles**.
  - CSV Batch Scorer (`_on_score_csv`, L362–390): Loads any CSV containing a `review_text` column, runs `predict_batch(..., batch_size=64)`, appends `predicted_sentiment`, `prob_positive`, and `rule_sentiment_type`, and saves `<name>_scored.csv`.
  - Background model loading (`_load_model_async`, L260–270): Spawns a daemon thread when launched standalone so the GUI window appears immediately without freezing, updating widgets safely on the Tk main thread via `self.root.after(0, ...)`.
- **`_create_tk_root` (L401–435):** Linux/Wayland-aware display detector: checks `os.environ["DISPLAY"]` first, then scans `/tmp/.X11-unix/X*` sockets highest-first (so on Hyprland with `Xwayland :1`, it connects to `:1` cleanly even if `DISPLAY` wasn't exported!).

---

## Master Study & Presentation Cheat Sheet (Key Takeaways)

1. **Why did we use a Source-Disjoint split (`1.45%` overlap) instead of a random split (`64.24%` overlap)?**
   Because random splitting leaks synthetic phrasing templates across train and test, artificially inflating even simple models to `99.8%`. Holding out `generated_v3` plus evaluating on zero-template **Gold-180 (`0.00%` overlap)** and **Held-Out Negation (`n=2,850`)** reveals true generalization.
2. **Why do scratch BiLSTM / Attention-BiLSTM beat Perceptron on Unseen-v3 Test (`98.1%` vs `96.7%`) yet lose on Gold-180 (`53.9%` vs `75.0%`)?**
   High-capacity recurrent models trained from scratch on only 7,000 rows (`3,549`-word vocab) over-specialize to dataset syntax, while simple linear/rule models rely on individual polarity words. Pretrained Transformers solve this by bringing general English & Tagalog semantics learned from billions of tokens.
3. **Why did we add BOTH `xlnet/xlnet-base-cased` AND `scaredmeow/xlnet-tagalog-base`?**
   `XLNet-Base` serves as a clean English pretrained baseline (`86.7%` EN Gold-180, top `63.65%` Held-Out Negation, but only `58.3%` TL / `63.3%` Taglish). Adding `scaredmeow/xlnet-tagalog-base` gives native Tagalog SentencePiece tokenization (`0 <unk>` on Tagalog inputs), lifting Validation to `95.00%` and Taglish Gold-180 by **`+11.7 pts`** (`75.0%`), and correctly catching pure Tagalog negative complaints that English XLNet misclassifies.
4. **How did we fix XLM-R's jagged learning curve, and what surprised us afterward?**
   Replacing un-warmed `lr=2e-5` + default `0.10` dropout with **step-level linear warmup + cosine decay**, **differential LR (`8e-6` encoder / `5e-5` head)**, **higher dropout (`0.15`/`0.25`) + weight decay (`0.03`)**, and **half-epoch eval logging** eliminated the Epoch 3→4 cliff drop and `99.97%` memorization. Better probability calibration boosted XLM-R's Tagalog Gold-180 (`80.0% → 83.3%`) **and** lifted **Ensemble B to an all-time high of `88.33%` on Gold-180** (`EN 95.0% / TL 83.3% / Taglish 86.7%`).
5. **Why is Ensemble B (Val-Weighted Soft-Voting) the production verdict in the Tkinter GUI instead of Ensemble A, C, or D?**
   Equal voting (A) and majority voting (C) let 10 weaker scratch models outvote XLM-R (`~76%` Gold-180), and Gradient Boosting stacking (D) overfits validation splits (`99.47%` in-dist, but drops to `74.44%` Gold-180 / `26.81%` HOS). Convex validation-NLL weighting (**Ensemble B**) achieves the best generalization across all unseen benchmarks (**`98.47%`** Unseen-v3 Test, **`88.33%`** Gold-180, **`63.51%`** Held-Out Negation).
