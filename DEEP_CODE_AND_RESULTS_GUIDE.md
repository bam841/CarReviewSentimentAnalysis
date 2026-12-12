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

#### Line-by-Line Walkthrough
- **Line 8:** `analyzer = PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")` loads all **13 trained models + 4 ensembles** onto CUDA in ~3–5 seconds with **zero internet access and zero training cells run**!
- **Lines 11–35:** Scores 5 realistic, tricky trilingual test reviews (English negation positive, Tagalog negation positive, Taglish negation positive, Taglish concessive negative, English concessive negative) and prints side-by-side `Ensemble B`, `Ensemble A`, `XLM-R`, `XLNet-Base`, `XLNet-Tagalog`, `Rule Type`, and `Matched Phrases`.

---

### Cell 36 & Cell 37 (Code) — Phase 5C: One-Click Tkinter Desktop GUI Launcher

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
